"""Evaluate a rank-four hard-code skip on strictly nested training-person calibration."""

import argparse
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit
import torch
import yaml

import score_four_stream_decision as prior
import score_four_stream_dynamics as evaluation
import score_four_stream_lowrank_oof as rank
import train_four_stream_dynamics as trainer
from run_dual_component_tokenizer import owner_lock
from src.foundation.four_stream_rank_skip import OrderedRankFourSkip, binary_probability_pool
from src.utils.io import file_sha256


strong, targets, FIXED, decision = rank.strong, rank.targets, rank.FIXED, rank.decision
ROOT = strong.ROOT
CONFIG = strong.CONFIG.with_name("four_stream_dynamics_rank_skip_v1.yaml")
OUT = targets.RUN / "rank_skip"
POOL_CONFIG = CONFIG.with_name("four_stream_dynamics_probability_pool_v1.yaml")
TASKS = tuple(targets.TASKS)
EVENT = strong.EVENT
COMPONENTS = ("baseline", "physical", "physical_target_shuffled", "physical_phase_shuffled")
PAIRS = tuple(("physical_ordered", name) for name in (
    "physical_zero", "baseline_ordered", "physical_target_shuffled_ordered",
    "physical_phase_shuffled_ordered", "physical_scrambled", "baseline_zero", "baseline32_zero",
    "full_hard", "physical_off_ordered",
))


def contract():
    config = yaml.safe_load(CONFIG.read_text())
    if (ROOT / config["output"] != OUT or tuple(config["tasks"]) != TASKS or config["parent"] != "original"
            or config["scope"] != dict(splits=["train"], validation="forbidden", test="forbidden",
                                       protected="forbidden")
            or config["outer_folds"] != [0, 1, 2] or config["calibration_folds"] != 3
            or config["rank"] != 4 or config["strength"] != 0.5 or config["epochs"] != 2
            or config["reader_widths"] != [8, 32] or set(config["arm_contracts"]) != {8, 32}):
        raise ValueError("rank skip requires the registered train-only phase")
    return config


def load_training_panel(asset_loader=strong.d1_assets):
    """Read original D1 hard IDs and static train coordinates without opening development arrays."""
    ledger = FIXED.ledger()
    tokenizer, books, words, ids_proof, target_receipt_hash = asset_loader(ledger)
    source = FIXED.PANEL_DIR / "train.npz"
    train = ledger.loc[ledger.split.eq("train")]
    used = train.task.isin(TASKS).to_numpy()
    geometry_source = FIXED.PANEL_DIR / "panel.json"
    panel_receipt = decision.a5.read(geometry_source)
    if (panel_receipt["status"] != "completed"
            or panel_receipt["identity"] != tokenizer["reader_initialization_panel"]):
        raise ValueError("the geometry is outside the selected D1 panel")
    with np.load(source, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["events"], train.id)
        xy = saved["xy"][used]
    if xy.shape != (used.sum(), 2, 4, 2) or xy.dtype != np.float32 or not np.isfinite(xy).all():
        raise ValueError("expected finite static train coordinates")
    meta = train.loc[used].reset_index(drop=True)
    ids = np.empty((len(meta), 4, 4, 15), dtype=np.uint16)
    for task in TASKS:
        ids[meta.task.eq(task)] = words[task]
    panel = meta, ids, torch.from_numpy(xy), [books[:2], books[2:]], tokenizer
    proof = dict(ids=ids_proof, target_receipt_sha256=target_receipt_hash,
                 geometry_train_sha256=decision.a5.digest(xy), geometry_source_receipt_sha256=file_sha256(geometry_source))
    return panel, proof


def each_fold(meta, n):
    return {task: decision.full.person_folds(meta.loc[meta.task.eq(task)], n) for task in TASKS}


def compact_rank4(features, events, labels, penalty):
    y = np.where(events.condition.eq(labels[1]), 1., -1.)
    weight, bias, mean, sd = rank.ridge_primal(features[events.index], y, penalty)
    factors, _, _ = rank.factor_branches(weight, mean, sd, bias, (4,))
    left, right, intercept, energy = factors[4]
    return dict(left=left, right=right, intercept=float(intercept), weighted_energy=energy.tolist())


def native_trial(row):
    return {key: value.item() if isinstance(value, np.generic) else value for key, value in row.items()}


def fit_temperature(meta, margins, task):
    labels = decision.ordered.TASKS[task]
    margin = np.asarray(margins, dtype=np.float64)
    if (margin.shape != (len(meta),) or not np.isfinite(margin).all()
            or not meta.task.eq(task).all() or not meta.split.eq("train").all() or meta.id.duplicated().any()):
        raise ValueError("temperatures require exact OOF training identities and finite score margins")
    events = meta[EVENT + ["split"]].copy()
    events["output"] = "fused"
    events["logit_0"], events["logit_1"] = 0., margin
    events["truth"] = meta.condition.eq(labels[1]).to_numpy(dtype=np.int64)
    return evaluation.log_temperature_fit(events), events


def selected_outer_penalty(task, fold, order, held, tokenizer):
    signed, scores, trials, digest = rank.load_strong(task)
    key = "hard_ordered" if order == "ordered" else "hard_shuffled"
    row = trials.loc[trials.outer_fold.eq(fold) & trials.method.eq(key) & trials.selected_setting]
    actual = scores.loc[scores.outer_fold.eq(fold) & scores.method.eq(key)]
    if len(row) != 1 or signed["tokenizer"] != tokenizer:
        raise ValueError("the frozen hard-code penalty does not belong to this fold and tokenizer")
    expected = held[EVENT].set_index("id").sort_index()
    pd.testing.assert_frame_equal(actual[EVENT].set_index("id").sort_index(), expected)
    alpha = float(row.ridge.iloc[0])
    if not actual.ridge.eq(alpha).all():
        raise ValueError("hard OOF scores and their selected ridge disagree")
    return alpha, digest


def skip_fit(panel, outer, fold, config, *, retained=True):
    meta, ids, _, books, tokenizer = panel
    numpy_books = [b.numpy().astype(np.float64) for b in books[0] + books[1]]
    hard_source = strong.contract()[0]
    historical = strong.contract()[2]["readout"]
    n = config["calibration_folds"]
    fitted, out_of_fold, provenance = {}, [], {}
    for task, (fit_people, held_people) in outer.items():
        labels = decision.ordered.TASKS[task]
        fitting_events = meta.loc[meta.task.eq(task)].reset_index(drop=True)
        task_ids = ids[meta.task.eq(task)]
        # Local indexing matches the owning ridge's one-task feature arrays.
        fit = fitting_events.loc[fitting_events.id.isin(fit_people.id)]
        held = fitting_events.loc[fitting_events.id.isin(held_people.id)]
        calibration_meta = fit.reset_index(drop=True)
        inner = decision.full.person_folds(calibration_meta, n)
        for order in ("ordered", "scrambled"):
            words = (task_ids if order == "ordered" else
                     strong.shuffled(task_ids[..., None], fitting_events.id, hard_source["shuffle_seed"])[..., 0])
            values = np.stack([book[words[:, i]] for i, book in enumerate(numpy_books)], axis=1)
            calibration_values = values[fit.index]
            calibration_words = words[fit.index]
            inner_frames, inner_receipts = [], []
            for calibration_fold, (train, check) in enumerate(inner):
                predictions, choices = strong.capacity.fit_family(
                    calibration_meta, calibration_values, f"inner_{order}", historical, scope="held_training_person",
                    train=train.index.to_numpy(), eval_=check.index.to_numpy(),
                )
                selected = [record for record in choices if record["selected_setting"]]
                if len(selected) != 1:
                    raise ValueError("each calibration ridge needs one inner-fit-only selected penalty")
                alpha = selected[0]["ridge"]
                factor = compact_rank4(calibration_values, train, labels, alpha)
                margin = rank.infer_ids(calibration_words[check.index], numpy_books, factor["left"], factor["right"],
                                        factor["intercept"])
                full = predictions[0]
                pd.testing.assert_frame_equal(full[EVENT], check[EVENT])
                full_margin = full[f"score_{labels[1]}"].to_numpy() - full[f"score_{labels[0]}"].to_numpy()
                inner_frames.append(check.assign(skip_margin=margin, full_margin=full_margin,
                                                 calibration_fold=calibration_fold))
                inner_receipts.append(dict(
                    inner_fold=calibration_fold, inner_penalty=alpha,
                    fit_event_sha256=decision.a5.digest(train.id.to_numpy(dtype=str)),
                    held_event_sha256=decision.a5.digest(check.id.to_numpy(dtype=str)),
                    fit_people=sorted(train.subject.unique()), held_people=sorted(check.subject.unique()),
                    tuning=[native_trial(item) for item in choices],
                ))
            oof = pd.concat(inner_frames, ignore_index=True).set_index("id").loc[fit.id].reset_index()
            if not np.array_equal(oof.id, fit.id) or oof.id.duplicated().any():
                raise ValueError("each calibration event must be scored once from a disjoint model")
            temperature, scored = fit_temperature(oof, oof["skip_margin"], task)
            out_of_fold.append(scored.assign(component=f"skip_{order}", calibration_fold=oof.calibration_fold))

            outer_grid = None
            if retained:
                alpha, strong_sha = selected_outer_penalty(task, fold, order, held, tokenizer)
            else:
                full, outer_grid = strong.capacity.fit_family(
                    fitting_events, values, f"outer_{order}", historical, scope="held_training_person",
                    train=fit.index.to_numpy(), eval_=held.index.to_numpy(),
                )
                chosen = [record for record in outer_grid if record["selected_setting"]]
                if len(chosen) != 1:
                    raise ValueError("expected one independent outer grouped penalty")
                pd.testing.assert_frame_equal(full[0][EVENT], held[EVENT])
                alpha, strong_sha = chosen[0]["ridge"], None
            factor = compact_rank4(values, fit, labels, alpha)
            key = (task, order)
            fitted[key] = factor | dict(temperature=temperature["temperature"])
            provenance[f"{task}/{order}"] = dict(outer_penalty=alpha, strong_reference_sha256=strong_sha,
                                                 inner=inner_receipts, temperature=temperature,
                                                 weighted_energy=factor["weighted_energy"])
            if outer_grid is not None:
                provenance[f"{task}/{order}"]["outer_grid"] = [native_trial(item) for item in outer_grid]
            if order == "ordered":
                full_temperature, full_oof = fit_temperature(oof, oof["full_margin"], task)
                fitted[(task, "full")] = dict(temperature=full_temperature["temperature"])
                out_of_fold.append(full_oof.assign(component="full_hard", calibration_fold=oof.calibration_fold))
                provenance[f"{task}/{order}"]["full_temperature"] = full_temperature
                if retained:
                    rank_folder = rank.OUT / task
                    rank_receipt = decision.a5.read(rank_folder / "summary.json")
                    source = rank_folder / "predictions.csv.gz"
                    if (rank_receipt["status"] != "completed" or rank_receipt["strong_reference_sha256"] != strong_sha
                            or rank_receipt["outputs"][source.name] != file_sha256(source)):
                        raise ValueError("original ordered rank-four proof changed")
                    previous = pd.read_csv(source)
                    previous = previous.loc[previous.outer_fold.eq(fold) & previous.method.eq("rank4")]
                    previous = previous.set_index("id").loc[held.id, "margin"].to_numpy()
                    now = rank.infer_ids(words[held.index], numpy_books, factor["left"], factor["right"], factor["intercept"])
                    np.testing.assert_allclose(previous, now, atol=2e-11, rtol=2e-11)
                    provenance[f"{task}/{order}"]["prior_rank_sha256"] = file_sha256(rank_folder / "summary.json")
                else:
                    fitted[(task, "full")]["held_margin"] = (
                        full[0][f"score_{labels[1]}"].to_numpy() - full[0][f"score_{labels[0]}"].to_numpy()
                    )
    return fitted, pd.concat(out_of_fold, ignore_index=True), provenance


def branch_design(config, width, component):
    arm = f"{component}{width}"
    phase = config["arm_contracts"][width] if component != "baseline" else None
    cfg, training, old = trainer.contract(phase)
    design = trainer.resolve_design(cfg["arms"][arm])
    if design["width"] != width or design["dynamic_weight"] or design["pairing"] != "matched":
        raise ValueError("existing physical composition requires the matched fixed-width supervised fits")
    return arm, design, old, training


def fit_reader(panel, device_panel, config, design, old, training, fit, seed):
    ledger = panel[0]
    labels = {}
    for task, points in fit.items():
        target = pd.Categorical(points.condition, categories=decision.ordered.TASKS[task]).codes
        vector = torch.full((len(ledger),), -1, dtype=torch.int64, device=device_panel.device)
        vector[points.index.to_numpy()] = torch.as_tensor(target.astype(np.int64), device=device_panel.device)
        labels[task] = vector
    model = trainer.make_model(old, design, seed).to(device_panel.device)
    physics = trainer.fit_side_readout(model, device_panel, panel, fit, config["parent"])
    optimizer, parameters = trainer.optimizer_for(model, training)
    exposures = []
    for epoch in range(1, config["epochs"] + 1):
        torch.manual_seed(seed + epoch)
        sampled = trainer.shared.draw_counts(fit, seed, epoch)
        trainer.train_epoch(model, device_panel, optimizer, parameters, labels, sampled, None, None,
                            design, training)
        exposures.append([dict(task=task, epoch=epoch, draws=len(rows),
                               exact_draw_ids_sha256=decision.a5.digest(ledger.id.iloc[rows].to_numpy(dtype=str)))
                          for task, rows in sampled.items()])
    return model.eval(), exposures, physics


def nested_reader_temperature(panel, device_panel, outer, config, component, width, seed, *,
                              configured_reader=None, inner_panel=None):
    arm, design, old, training = configured_reader or branch_design(config, width, component)
    n = config["calibration_folds"]
    subfolds = {task: decision.full.person_folds(fit, n) for task, (fit, _) in outer.items()}
    scores, provenance = {task: [] for task in TASKS}, []
    for index in range(n):
        fit = {task: subfolds[task][index][0] for task in TASKS}
        held = {task: subfolds[task][index][1] for task in TASKS}
        fitting_panel, runtime, proof = panel, device_panel, None
        if inner_panel is not None:
            fitting_panel, proof = inner_panel(index, fit, held)
            if not fitting_panel[0].equals(panel[0]):
                raise ValueError("the inner encoded panel changed native event order or conditions")
            runtime = trainer.DevicePanel(fitting_panel, device_panel.device)
        model, exposures, physics = fit_reader(fitting_panel, runtime, config, design, old, training, fit, seed)
        for task, events in held.items():
            predicted = decision.predict(model, runtime, task, events.index.to_numpy(), training["batch"])
            fused = predicted.mean(dim=1).numpy()
            scores[task].append(events.assign(reader_margin=fused[:, 1] - fused[:, 0], calibration_fold=index))
        provenance.append(dict(
            calibration_fold=index, fit_people={task: sorted(rows.subject.unique()) for task, rows in fit.items()},
            held_people={task: sorted(rows.subject.unique()) for task, rows in held.items()},
            fits={task: decision.a5.digest(rows.id.to_numpy(dtype=str)) for task, rows in fit.items()},
            held={task: decision.a5.digest(rows.id.to_numpy(dtype=str)) for task, rows in held.items()},
            draws=exposures, physical_fit=physics,
        ))
        if proof is not None:
            provenance[-1]["inner_input"] = proof
    temperatures, oof = {}, []
    for task, frames in scores.items():
        reference = outer[task][0]
        oof_task = pd.concat(frames, ignore_index=True).set_index("id").loc[reference.id].reset_index()
        if not np.array_equal(oof_task.id, reference.id) or oof_task.id.duplicated().any():
            raise ValueError("reader calibration must cover every fitting event exactly once")
        temperatures[task], frame = fit_temperature(oof_task, oof_task["reader_margin"], task)
        oof.append(frame.assign(component=arm, calibration_fold=oof_task.calibration_fold))
    return temperatures, pd.concat(oof, ignore_index=True), provenance


def outer_reader(panel, device_panel, outer, fold, config, component, width, seed):
    arm, expected_design, old, training = branch_design(config, width, component)
    parent = config["parent"]
    epoch = config["epochs"]
    folder = trainer.fit_directory(parent, arm, seed, fold)
    receipt = trainer.get_receipt(folder)
    identity = receipt["identity"]
    checkpoint_path = folder / f"model_epoch_{epoch}.pt"
    fields = dict(panel=panel[-1], arm=arm, parent=parent, seed=seed, fold=fold,
                  scope="held_training_person", design=expected_design, local_tokenizer=None)
    if any(identity[key] != value for key, value in fields.items()) or epoch not in receipt["checkpoint_epochs"]:
        raise ValueError("outer reader identities changed")
    state = trainer.full.load_local_fit(checkpoint_path)
    if state["identity"] != identity or state["epoch"] != epoch:
        raise ValueError("outer state disagrees with its frozen reader receipt")
    model = trainer.make_model(old, expected_design, seed).to(device_panel.device)
    trainer.restore_weights(model, state)
    model.eval()
    saved = pd.read_csv(folder / "predictions.csv")
    actual, physical_off, evidence = {}, {}, {}
    for task, (fit, held) in outer.items():
        task_proof = receipt["support"][task]
        for key, rows in (("fit", fit), ("scored", held)):
            if task_proof[f"{key}_event_sha256"] != decision.a5.digest(rows.id.to_numpy(dtype=str)):
                raise ValueError(f"reader {arm} {task} {key} panel changed")
        known = saved.loc[saved.task.eq(task) & saved.epoch.eq(epoch) & saved.output.eq("fused")]
        known = known.set_index("id").loc[held.id].reset_index()
        pd.testing.assert_frame_equal(known[EVENT], held[EVENT].reset_index(drop=True))
        true_heads = decision.predict(model, device_panel, task, held.index.to_numpy(), training["batch"])
        fused = true_heads.mean(dim=1).numpy()
        expected = known[["logit_0", "logit_1"]].to_numpy()
        np.testing.assert_allclose(fused, expected, atol=6e-6, rtol=4e-5)
        expected_classes = np.asarray(decision.ordered.TASKS[task])
        np.testing.assert_array_equal(expected_classes[fused.argmax(axis=1)], known.prediction)
        actual[task] = true_heads
        evidence[task] = dict(scored_event_sha256=task_proof["scored_event_sha256"],
                              max_native_logit_error=float(np.max(np.abs(fused - expected))))
        if component == "physical":
            positions = held.index.to_numpy()
            size = training["batch"]
            with torch.inference_mode():
                native = [device_panel.scores(model, task, positions[start:start+size], apply_physical=False).cpu()
                          for start in range(0, len(positions), size)]
            physical_off[task] = torch.cat(native)
    schedule = pd.read_csv(folder / "draws.csv").query("epoch <= @epoch")
    draws = schedule[["task", "epoch", "draws", "exact_draw_ids_sha256"]].to_dict("records")
    return actual, physical_off, dict(arm=arm, fold=fold, checkpoint=str(checkpoint_path.relative_to(ROOT)),
                                      checkpoint_sha256=file_sha256(checkpoint_path),
                                      receipt_sha256=file_sha256(folder / "fit.json"), evidence=evidence, draws=draws)


def event_scores(meta, task, method, logits, reader_margin=None, skip_margin=None):
    if (logits.shape != (len(meta), 2) or not torch.isfinite(logits).all() or not meta.split.eq("train").all()
            or not meta.task.eq(task).all() or meta.id.duplicated().any()):
        raise ValueError("combined result requires identical held training events")
    labels = np.asarray(decision.ordered.TASKS[task])
    prob = logits.softmax(-1).numpy()
    truth = meta.condition.eq(labels[1]).to_numpy(dtype=np.int64)
    data = meta[EVENT + ["split"]].copy()
    data["method"] = method
    data["output"] = "fused"
    data["prediction"] = labels[logits.argmax(-1).numpy()]
    data[["logit_0", "logit_1"]] = logits.numpy()
    data[["prob_0", "prob_1"]] = prob
    data["prob_active"], data["log_prob_true"] = prob[:, 1], logits.log_softmax(-1).numpy()[np.arange(len(meta)), truth]
    data["reader_margin"] = np.nan if reader_margin is None else reader_margin
    data["rank_skip_margin"] = np.nan if skip_margin is None else skip_margin
    return data


def compose_restored(panel, outer, config, fold, outer_models, physics_off, restore):
    ids, books = panel[1], panel[3]
    books = tuple(books[0] + books[1])
    scores, mechanism = [], []
    shuffle_seed = strong.contract()[0]["shuffle_seed"]
    for task, (_, held) in outer.items():
        words = ids[held.index]
        regular = torch.tensor(words, dtype=torch.int64)
        scrambled = strong.shuffled(words[..., None], held.id, shuffle_seed)[..., 0]
        perturbed = torch.tensor(scrambled, dtype=torch.int64)
        def row(module, heads, method, selected_words, strength):
            reader = heads.mean(dim=1)
            native = (reader[:, 1] - reader[:, 0]).numpy()
            skip = module.skip_margin(selected_words, books).numpy() if strength else None
            logits = module(heads, selected_words, books, strength=strength)
            scores.append(event_scores(held, task, method, logits, native, skip))

        for key, task_heads in outer_models.items():
            heads = task_heads[task]
            t_reader = restore["temperatures"][key][task]
            for order, chosen_words in (("ordered", regular), ("scrambled", perturbed)):
                if order == "scrambled" and key != "physical":
                    continue
                factor = restore["skips"][task][order]
                fusion = OrderedRankFourSkip(factor["left"], factor["right"], factor["intercept"],
                                            t_reader, factor["temperature"])
                if order == "ordered":
                    row(fusion, heads, f"{key}_zero", chosen_words, 0.)
                    if key == "baseline32":
                        continue
                row(fusion, heads, f"{key}_{order}", chosen_words, config["strength"])
                if key == "physical" and order == "ordered":
                    row(fusion, physics_off[task], "physical_off_ordered", regular, config["strength"])

        # The calibrated full strong reference uses the inner full-ridge OOF predictions.
        _, reference, _, _ = rank.load_strong(task)
        labels = decision.ordered.TASKS[task]
        full = reference.loc[reference.outer_fold.eq(fold) & reference.method.eq("hard_ordered")]
        full = full.set_index("id").loc[held.id]
        full_margin = full[f"score_{labels[1]}"].to_numpy() - full[f"score_{labels[0]}"].to_numpy()
        calibrated = torch.as_tensor(full_margin / restore["skips"][task]["full"]["temperature"])
        scores.append(event_scores(held, task, "full_hard", torch.stack((torch.zeros_like(calibrated), calibrated), -1)))

        # Physically linked signal consumed by the actual reader before the fixed fusion.
        physical_margin = outer_models["physical"][task].mean(1).diff(dim=-1).squeeze(-1)
        baseline_margin = physics_off[task].mean(1).diff(dim=-1).squeeze(-1)
        mechanism.append(held[EVENT].assign(reader_physical_margin_delta=physical_margin.numpy()
                                            - baseline_margin.numpy()))
    return pd.concat(scores, ignore_index=True), pd.concat(mechanism, ignore_index=True)


def checkpoint_payload(fitted, temperatures):
    return dict(
        skips={task: {name: {key: value if key == "temperature" else torch.as_tensor(value, dtype=torch.float64)
                             for key, value in fitted[(task, name)].items() if key != "weighted_energy"}
                      for name in ("ordered", "scrambled", "full")} for task in TASKS},
        temperatures={k: {task: result["temperature"] for task, result in methods.items()}
                      for k, methods in temperatures.items()},
    )


def metrics(frame):
    people = []
    for (task, method), rows in frame.groupby(["task", "method"]):
        scored, _ = prior.score_variant(rows, rows[EVENT], task)
        people.append(scored.assign(task=task, method=method))
    return pd.concat(people, ignore_index=True)


def phase_decision(config, width):
    path = targets.RUN / "operations" / "round6_decision.json"
    note = decision.a5.read(path)
    if (width != 8 or note["stage"] != "round6" or note["parent"] != config["parent"]
            or note["seeds"] != config["reader_seeds"] or note["folds"] != config["outer_folds"]
            or any(file_sha256(targets.RUN / name) != digest for name, digest in note["evidence"].items())):
        raise ValueError("the width8 rank-four decision differs from its frozen evidence")
    return file_sha256(path)


def held_fit(config, width, seed, fold, device):
    started = time.monotonic()
    freeze = phase_decision(config, width)
    if seed not in config["reader_seeds"] or fold not in config["outer_folds"]:
        raise ValueError("unknown rank skip reader seed or outer fold")
    if torch.device(device).type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("nested measured reader fits use the established CUDA execution path")
    dest = OUT / f"seed_{seed}" / f"fold_{fold}"
    with owner_lock(dest):
        if (dest / "summary.json").exists():
            raise FileExistsError("completed rank skip fit is retained")
        panel, panel_proof = load_training_panel()
        data = trainer.DevicePanel(panel, device)
        groups = each_fold(panel[0], len(config["outer_folds"]))
        outer = {task: parts[fold] for task, parts in groups.items()}
        # The CPU ridge calibration is independent of reader initialization.
        fitted, rank_oof, rank_proof = skip_fit(panel, outer, fold, config)
        reader_paths = {key: (key, width) for key in COMPONENTS} | {"baseline32": ("baseline", 32)}
        outer_models, outer_proof, inner_proof, temperatures, inner_oof = {}, {}, {}, {}, [rank_oof]
        physics_off = {}
        for key, (component, selected_width) in reader_paths.items():
            replay, disabled, proof = outer_reader(panel, data, outer, fold, config, component, selected_width, seed)
            calibrator, oof, details = nested_reader_temperature(panel, data, outer, config, component,
                                                                 selected_width, seed)
            outer_models[key], outer_proof[key], inner_proof[key] = replay, proof, details
            physics_off.update(disabled)
            temperatures[key] = calibrator
            inner_oof.append(oof)
            print(f"seed={seed} fold={fold} {key} nested temperatures "
                  f"{ {task: rec['temperature'] for task, rec in calibrator.items()} }", flush=True)
        if any(rec["draws"] != outer_proof["baseline"]["draws"] for rec in outer_proof.values()):
            raise ValueError("paired retained reader exposure differs")
        for key, details in inner_proof.items():
            if [item["draws"] for item in details] != [item["draws"] for item in inner_proof["baseline"]]:
                raise ValueError(f"{key} calibration fitting schedule changed")
        payload = checkpoint_payload(fitted, temperatures)
        path = dest / "rank_skip.pt"
        trainer.ordered.fixed.checkpoint(path, payload)
        restored = torch.load(path, map_location="cpu", weights_only=True)
        outputs, physical = compose_restored(panel, outer, config, fold, outer_models, physics_off, restored)
        initial, _ = compose_restored(panel, outer, config, fold, outer_models, physics_off, payload)
        pd.testing.assert_frame_equal(initial, outputs, check_exact=True)
        files = {"predictions.csv.gz": outputs, "people.csv": metrics(outputs),
                 "calibration_oof.csv.gz": pd.concat(inner_oof, ignore_index=True),
                 "physical_reader_margin.csv.gz": physical}
        for name, frame in files.items():
            decision.full.csv_atomic(frame, dest / name)
        decision.full.json_atomic(dest / "summary.json", dict(
            status="completed", fold=fold, width=width, seed=seed, scope=config["scope"],
            experiment_id=config["experiment_id"], receipt=str((dest / "summary.json").relative_to(ROOT)),
            freeze_sha256=freeze, config_sha256=file_sha256(CONFIG), source_sha256=file_sha256(__file__),
            skip_class_sha256=file_sha256(ROOT / "src/foundation/four_stream_rank_skip.py"),
            tokenizer=panel[-1], panel=panel_proof, rank=rank_proof, temperatures=temperatures,
            outer_readers=outer_proof, calibration_readers=inner_proof,
            files={file: file_sha256(dest / file) for file in (*files, "rank_skip.pt")},
            elapsed_seconds=time.monotonic() - started, invocation=os.environ.get("INVOCATION_ID"),
            gpu=torch.cuda.get_device_name(device), peak_gpu_bytes=torch.cuda.max_memory_reserved(device),
        ))


def compare_summaries(people, comparisons):
    paired, summary = [], []
    margins = evaluation.statistics_margins()
    for (seed, task), rows in people.groupby(["seed", "task"]):
        if rows.duplicated(["method", "dataset", "subject"]).any():
            raise ValueError("outer held people must be disjoint")
        for candidate, reference in comparisons:
            person, result = evaluation.compare(rows.loc[rows.method.eq(candidate)], rows.loc[rows.method.eq(reference)],
                                                margins, dict(arm=candidate, reference=reference, task=task, seed=seed))
            paired.append(person)
            summary.append(result)
    paired = pd.concat(paired, ignore_index=True)
    repetitions, repeat_rows = evaluation.repeat_contrasts(paired, ["arm", "task", "reference"], margins)
    by_method = people.groupby(["seed", "task", "method"])[["ba", "macro_f1", "nll"]].mean().reset_index()
    return {"scores.csv": by_method, "contrasts.csv": pd.DataFrame([*summary, *repeat_rows]),
            "people.csv": people, "paired_people.csv": pd.concat([paired, *repetitions], ignore_index=True)}


def summarize(config):
    destination = OUT / "evidence"
    with owner_lock(destination):
        if (destination / "summary.json").exists():
            raise FileExistsError("completed summary is retained")
        people, sources = [], {}
        for seed in config["reader_seeds"]:
            for fold in config["outer_folds"]:
                folder = OUT / f"seed_{seed}" / f"fold_{fold}"
                path = folder / "summary.json"
                receipt = decision.a5.read(path)
                source = folder / "people.csv"
                if (receipt["status"] != "completed" or receipt["seed"] != seed or receipt["fold"] != fold
                        or receipt["freeze_sha256"] != phase_decision(config, 8)
                        or receipt["files"]["people.csv"] != file_sha256(source)):
                    raise ValueError("incomplete or mismatched rank-skip reader fit")
                people.append(pd.read_csv(source).assign(seed=seed, fold=fold))
                sources[str(path.relative_to(ROOT))] = file_sha256(path)
        files = compare_summaries(pd.concat(people, ignore_index=True), PAIRS)
        for name, frame in files.items():
            decision.full.csv_atomic(frame, destination / name)
        decision.full.json_atomic(destination / "summary.json", dict(
            status="completed", experiment_id=config["experiment_id"], scope=config["scope"],
            sources=sources, files={name: file_sha256(destination / name) for name in files},
        ))


def compare_nominal(config):
    """Evaluate previously fitted component margins without learning a weight or temperature."""
    out = OUT / "evidence" / "nominal_comparisons"
    nominal = {"baseline_zero": "baseline8_raw", "baseline32_zero": "baseline32_raw", "physical_zero": "physical8_raw"}
    addition = ("rank4_calibrated", "skip_temperature_only", "reader_temperature_only")
    people, sources = [], {}
    with owner_lock(out):
        if (out / "summary.json").exists():
            raise FileExistsError("nominal comparison is already retained")
        for seed in config["reader_seeds"]:
            for fold in config["outer_folds"]:
                location = OUT / f"seed_{seed}" / f"fold_{fold}"
                report_path = location / "summary.json"
                report = decision.a5.read(report_path)
                predictions_path = location / "predictions.csv.gz"
                if (report["status"] != "completed" or report["seed"] != seed or report["fold"] != fold
                        or report["files"]["predictions.csv.gz"] != file_sha256(predictions_path)):
                    raise ValueError("the R6 component scores differ from the completed receipt")
                sources[str(report_path.relative_to(ROOT))] = file_sha256(report_path)
                cases = pd.read_csv(predictions_path)
                options = []
                for task, task_rows in cases.groupby("task"):
                    candidate = task_rows.loc[task_rows.method.eq("physical_ordered")].set_index("id", drop=False)
                    options.append(candidate)

                    def add(name, margin):
                        raw = torch.as_tensor(margin.to_numpy(), dtype=torch.float64)
                        logits = torch.stack((torch.zeros_like(raw), raw), -1)
                        options.append(event_scores(candidate, task, name, logits))

                    for source, name in nominal.items():
                        matched = task_rows.loc[task_rows.method.eq(source)].set_index("id", drop=False).loc[candidate.id]
                        pd.testing.assert_frame_equal(matched[EVENT], candidate[EVENT])
                        add(name, matched.reader_margin)
                    r, s = candidate.reader_margin, candidate.rank_skip_margin
                    rt = report["temperatures"]["physical"][task]["temperature"]
                    st = report["rank"][f"{task}/ordered"]["temperature"]["temperature"]
                    np.testing.assert_allclose(candidate.logit_1.to_numpy(), (r / rt + s / st) / 2, atol=3e-7)
                    add("rank4_calibrated", s / st)
                    add("skip_temperature_only", (r + s / st) / 2)
                    add("reader_temperature_only", (r / rt + s) / 2)
                people.append(metrics(pd.concat(options, ignore_index=True)).assign(seed=seed, fold=fold))
        comparisons = [("physical_ordered", name) for name in (*nominal.values(), *addition)]
        files = compare_summaries(pd.concat(people, ignore_index=True), comparisons)
        for name, data in files.items():
            decision.full.csv_atomic(data, out / name)
        decision.full.json_atomic(out / "summary.json", dict(
            status="completed", scope=config["scope"], sources=sources, source_sha256=file_sha256(__file__),
            meaning="Nominal reader margins and fixed single-temperature diagnostics on the identical held people.",
            files={name: file_sha256(out / name) for name in files},
        ))


POOL_CASES = {
    "physical_pool": ("physical8", "skip_ordered", "physical_ordered", "physical", False),
    "physical_pool_both_temperatures": ("physical8", "skip_ordered", "physical_ordered", "physical", True),
    "ordinary_pool": ("baseline8", "skip_ordered", "baseline_ordered", "baseline", False),
    "target_sham_pool": ("physical_target_shuffled8", "skip_ordered", "physical_target_shuffled_ordered",
                         "physical_target_shuffled", False),
    "phase_sham_pool": ("physical_phase_shuffled8", "skip_ordered", "physical_phase_shuffled_ordered",
                        "physical_phase_shuffled", False),
    "physical_scrambled_pool": ("physical8", "skip_scrambled", "physical_scrambled", "physical", False),
}
POOL_REFERENCE_METHODS = ("baseline8_raw", "baseline32_raw", "physical8_raw", "baseline8_calibrated",
                          "baseline32_calibrated", "physical8_calibrated", "rank4_calibrated", "full_hard")


def probability_contract(r6):
    spec = yaml.safe_load(POOL_CONFIG.read_text())
    if (ROOT / spec["output"] != OUT / "evidence/probability_pool"
            or spec["parent_experiment"] != r6["experiment_id"]
            or any(spec[key] != r6[key] for key in ("scope", "tasks", "reader_seeds", "outer_folds"))
            or spec["main"] != dict(base="nominal_physical8", skip="ordered_rank4", weight="fit",
                                    weight_bounds=[0., 1.], objective="participant_and_class_balanced_nll")
            or spec["diagnostic"]["fixed_half_weight"] != .5
            or spec["diagnostic"]["high_gap_quantile"] != .8
            or spec["diagnostic"]["nominal_loss_tail_quantile"] != .9):
        raise ValueError("invalid frozen probability-pool comparison plan")
    return spec


def linear_pool_weight(points, reader_margin, skip_margin, task):
    if (not points.split.eq("train").all() or not points.task.eq(task).all() or points.id.duplicated().any()
            or reader_margin.shape != (len(points),) or skip_margin.shape != (len(points),)
            or not np.isfinite(reader_margin).all() or not np.isfinite(skip_margin).all()):
        raise ValueError("a pool weight requires finite, identical nested OOF training events")
    labels = decision.ordered.TASKS[task]
    expected = points.groupby(decision.full.PERSON).condition.agg(set)
    if not expected.map(lambda value: value == set(labels)).all():
        raise ValueError("pool calibration requires both classes for each fitting person")
    sign = np.where(points.condition.eq(labels[1]), 1., -1.)
    correct_reader, correct_skip = (expit(sign * margin) for margin in (reader_margin, skip_margin))
    weights = decision.ordered.event_probabilities(points)
    tiny = np.finfo(np.float64).tiny

    def objective(w):
        p_true = (1 - w) * correct_reader + w * correct_skip
        return float(-weights @ np.log(np.clip(p_true, tiny, 1.)))

    search = minimize_scalar(objective, bounds=(0., 1.), method="bounded", options={"xatol": 1e-10})
    if not search.success or not np.isfinite(search.fun):
        raise ValueError("convex scalar pool fitting failed")
    weight = min((0., 1., .5, float(search.x)), key=objective)
    return dict(skip_weight=weight, fit_nll=objective(weight), fit_nll_half=objective(.5),
                fit_nll_reader=objective(0.), fit_nll_skip=objective(1.), boundary=weight in (0., 1.))


def matching_scores(source, label, label_column, points, *, nested=False):
    picked = source.loc[source[label_column].eq(label)].set_index("id", drop=False)
    if (picked.index.has_duplicates or set(picked.id) != set(points.id) or not picked.split.eq("train").all()):
        raise ValueError(f"{label} differs from the exact train-person roster")
    ordered = picked.loc[points.id].reset_index(drop=True)
    pd.testing.assert_frame_equal(ordered[EVENT], points[EVENT].reset_index(drop=True))
    if nested:
        np.testing.assert_array_equal(ordered.calibration_fold, points.calibration_fold)
        truth = points.condition.eq(decision.ordered.TASKS[points.task.iloc[0]][1]).to_numpy(dtype=np.int64)
        np.testing.assert_array_equal(ordered.truth, truth)
    return ordered


def probability_replay(points, task, name, reader_margin, skip_margin, weight):
    reader = torch.as_tensor(reader_margin, dtype=torch.float64)
    skip = torch.as_tensor(skip_margin, dtype=torch.float64)
    probabilities = binary_probability_pool(reader, skip, weight)
    logits = probabilities.clamp_min(torch.finfo(torch.float64).tiny).log()
    scored = event_scores(points, task, name, logits, reader_margin, skip_margin)
    np.testing.assert_allclose(scored[["prob_0", "prob_1"]], probabilities, rtol=2e-13, atol=2e-15)
    return scored


def margin_replay(points, task, name, margin):
    score = torch.as_tensor(margin, dtype=torch.float64)
    logits = torch.stack((torch.zeros_like(score), score), -1)
    return event_scores(points, task, name, logits)


def probability_fold(spec, calibration, outcomes, receipt, fit, held, task):
    inner_fit = []
    for calibration_fold, (_, check) in enumerate(decision.full.person_folds(fit, 3)):
        inner_fit.append(check.assign(calibration_fold=calibration_fold))
    inner_fit = pd.concat(inner_fit).set_index("id", drop=False).loc[fit.id].reset_index(drop=True)
    calibration = calibration.loc[calibration.task.eq(task)]
    outcomes = outcomes.loc[outcomes.task.eq(task)]
    weights, scored, path_data, held_margins = [], [], {}, {}
    for name, (reader_key, skip_key, outer_key, temperature_key, use_t) in POOL_CASES.items():
        reader = matching_scores(calibration, reader_key, "component", inner_fit, nested=True)
        skip = matching_scores(calibration, skip_key, "component", inner_fit, nested=True)
        ordered_key = "ordered" if skip_key == "skip_ordered" else "scrambled"
        t_skip = receipt["rank"][f"{task}/{ordered_key}"]["temperature"]["temperature"]
        t_base = receipt["temperatures"][temperature_key][task]["temperature"] if use_t else 1.
        reader_score = reader.logit_1.to_numpy() / t_base
        skip_score = skip.logit_1.to_numpy() / t_skip
        fitted = linear_pool_weight(inner_fit, reader_score, skip_score, task)
        outer = matching_scores(outcomes, outer_key, "method", held)
        r, s = outer.reader_margin.to_numpy() / t_base, outer.rank_skip_margin.to_numpy() / t_skip
        scored.append(probability_replay(held, task, name, r, s, fitted["skip_weight"]))
        weights.append(dict(task=task, method=name, reader_temperature=t_base, skip_temperature=t_skip,
                            oof_events=len(inner_fit), oof_people=inner_fit.subject.nunique(), **fitted))
        path_data[name] = (reader_score, skip_score, fitted["skip_weight"])
        held_margins[name] = (r, s, t_skip)

    r, s, _ = held_margins["physical_pool"]
    main_weight = path_data["physical_pool"][2]
    r_both, _, _ = held_margins["physical_pool_both_temperatures"]
    off = matching_scores(outcomes, "physical_off_ordered", "method", held)
    np.testing.assert_array_equal(off.rank_skip_margin.to_numpy(), matching_scores(
        outcomes, "physical_ordered", "method", held,
    ).rank_skip_margin.to_numpy())
    half = spec["diagnostic"]["fixed_half_weight"]
    for name, reader_margin, w in (
        ("physical_half_probability", r, half),
        ("physical_both_same_weight", r_both, main_weight),
        ("physical_off_same_weight", off.reader_margin.to_numpy(), main_weight),
    ):
        scored.append(probability_replay(held, task, name, reader_margin, s, w))
    scored.append(margin_replay(held, task, "physical_half_logit", (r + s) * half))
    scored.append(margin_replay(held, task, "rank4_calibrated", s))
    scored.append(margin_replay(held, task, "full_hard", matching_scores(outcomes, "full_hard", "method", held)
                                .logit_1.to_numpy()))
    for source, base in (("baseline_zero", "baseline8"), ("baseline32_zero", "baseline32"),
                         ("physical_zero", "physical8")):
        event = matching_scores(outcomes, source, "method", held)
        scored.append(margin_replay(held, task, f"{base}_raw", event.reader_margin.to_numpy()))
        scored.append(margin_replay(held, task, f"{base}_calibrated", event.logit_1.to_numpy()))
    predictions = pd.concat(scored, ignore_index=True)

    # Gap cutoffs use only the original inner OOF fitting people. A held truth-based
    # loss stratum is kept for retrospective error review, independent of all fitting.
    labels = decision.ordered.TASKS[task]
    y_fit = np.where(inner_fit.condition.eq(labels[1]), 1., -1.)
    y = np.where(held.condition.eq(labels[1]), 1., -1.)
    fit_r, fit_s, _ = path_data["physical_pool"]
    gap_cut = np.quantile(np.abs(expit(fit_r) - expit(fit_s)), spec["diagnostic"]["high_gap_quantile"])
    loss_cut = np.quantile(np.logaddexp(0., -y_fit * fit_r), spec["diagnostic"]["nominal_loss_tail_quantile"])
    gap = np.abs(expit(r) - expit(s))
    disagreement = (r > 0) != (s > 0)
    groups = np.where(disagreement, np.where(gap > gap_cut, "disagree_high_gap", "disagree_lower_gap"), "agree")
    base_nll = np.logaddexp(0., -y * r)
    candidate = predictions.loc[predictions.method.eq("physical_pool")].reset_index(drop=True)
    pd.testing.assert_frame_equal(candidate[EVENT], held[EVENT].reset_index(drop=True))
    residual = held[EVENT].assign(disagreement=groups, nominal_reader_loss=base_nll,
                                  rank_loss=np.logaddexp(0., -y * s), pool_loss=-candidate.log_prob_true.to_numpy(),
                                  high_nominal_reader_loss=base_nll > loss_cut,
                                  nominal_correct=(r > 0) == (y > 0),
                                  pool_correct=candidate.prediction.to_numpy() == held.condition)
    residual["pool_minus_reader_nll"] = residual.pool_loss - residual.nominal_reader_loss
    residual["pool_minus_reader_correct"] = residual.pool_correct.astype(int) - residual.nominal_correct.astype(int)
    return predictions, weights, residual, dict(gap_cut=float(gap_cut), loss_cut=float(loss_cut))


def probability_experiment(r6):
    spec = probability_contract(r6)
    destination = ROOT / spec["output"]
    with owner_lock(destination):
        if (destination / "summary.json").exists():
            raise FileExistsError("probability pool results are already retained")
        meta = FIXED.ledger()
        train = meta.loc[meta.split.eq("train") & meta.task.isin(TASKS)]
        groups = each_fold(train, 3)
        predictions, weights, people, tail, cutoffs, sources = [], [], [], [], [], {}
        for seed in spec["reader_seeds"]:
            for fold in spec["outer_folds"]:
                folder = OUT / f"seed_{seed}" / f"fold_{fold}"
                report = folder / "summary.json"
                receipt = decision.a5.read(report)
                saved = ("calibration_oof.csv.gz", "predictions.csv.gz")
                if (receipt["status"] != "completed" or receipt["seed"] != seed or receipt["fold"] != fold
                        or receipt["experiment_id"] != r6["experiment_id"] or receipt["scope"] != spec["scope"]
                        or any(receipt["files"][name] != file_sha256(folder / name) for name in saved)):
                    raise ValueError("pool replay requires both exact completed R6 prediction archives")
                sources[str(report.relative_to(ROOT))] = file_sha256(report)
                calibration, outcomes = (pd.read_csv(folder / name) for name in saved)
                for task, roster in groups.items():
                    fit, held = roster[fold]
                    scored, fitted, sensitivity, thresholds = probability_fold(spec, calibration, outcomes, receipt,
                                                                              fit, held, task)
                    weights.extend(dict(record, seed=seed, fold=fold) for record in fitted)
                    tagged = dict(seed=seed, fold=fold)
                    predictions.append(scored.assign(**tagged))
                    people.append(metrics(scored).assign(**tagged))
                    tail.append(sensitivity.assign(**tagged))
                    cutoffs.append(dict(task=task, **tagged, **thresholds))

        comparisons = [("physical_pool", method) for method in (
            "physical_half_probability", "physical_half_logit", "physical_pool_both_temperatures",
            "physical_both_same_weight", "ordinary_pool", "target_sham_pool", "phase_sham_pool",
            "physical_scrambled_pool", "physical_off_same_weight", *POOL_REFERENCE_METHODS,
        )] + [("physical_half_probability", "physical_half_logit")]
        tables = compare_summaries(pd.concat(people, ignore_index=True), comparisons)
        cases = pd.concat(tail, ignore_index=True)
        delta = ["pool_minus_reader_nll", "pool_minus_reader_correct"]
        tails = []
        for field in ("disagreement", "high_nominal_reader_loss"):
            by_person = cases.groupby(["task", "seed", "dataset", "subject", field], as_index=False).agg(
                events=("id", "size"), **{key: (key, "mean") for key in delta},
            ).rename(columns={field: "level"})
            tails.append(by_person.assign(stratum=field))
        tail_people = pd.concat(tails, ignore_index=True)
        by_tail = tail_people.groupby(["task", "seed", "stratum", "level"], as_index=False).agg(
            people=("subject", "size"), events=("events", "sum"),
            improved_nll_people=("pool_minus_reader_nll", lambda x: int(x.lt(0).sum())),
            improved_accuracy_people=("pool_minus_reader_correct", lambda x: int(x.gt(0).sum())),
            **{key: (key, "mean") for key in delta},
        )
        tables.update({"weights.csv": pd.DataFrame(weights), "cutoffs.csv": pd.DataFrame(cutoffs),
                       "tail_people.csv": tail_people, "tails.csv": by_tail, "tail_events.csv.gz": cases,
                       "predictions.csv.gz": pd.concat(predictions, ignore_index=True)})
        for name, frame in tables.items():
            decision.full.csv_atomic(frame, destination / name)
        decision.full.json_atomic(destination / "summary.json", dict(
            status="completed", experiment_id=spec["experiment_id"], scope=spec["scope"],
            sources=sources, protocol_sha256=file_sha256(POOL_CONFIG), source_sha256=file_sha256(__file__),
            pool_inference_sha256=file_sha256(ROOT / "src/foundation/four_stream_rank_skip.py"),
            tail_weights="Equal event weight within each participant and equal participant weight across each stratum.",
            files={name: file_sha256(destination / name) for name in tables},
        ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "summarize", "nominal", "probability"))
    parser.add_argument("--width", type=int, choices=[8], default=8)
    parser.add_argument("--seed", type=int, default=1201)
    parser.add_argument("--fold", type=int, choices=[0, 1, 2])
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    config = contract()
    if args.stage == "summarize":
        return summarize(config)
    if args.stage == "nominal":
        return compare_nominal(config)
    if args.stage == "probability":
        return probability_experiment(config)
    if args.fold is None:
        parser.error("choose one outer fold")
    return held_fit(config, args.width, args.seed, args.fold, args.device)


if __name__ == "__main__":
    main()
