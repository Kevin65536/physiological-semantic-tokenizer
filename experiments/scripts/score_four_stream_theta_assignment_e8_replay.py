"""Replay exact R10 assignment controls through the frozen directed-grid e8 reader."""

import argparse
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.special import log_softmax
from sklearn.metrics import f1_score
import torch
import yaml

import score_four_stream_eeg_slots as slots
import score_four_stream_rank_skip as rank
import score_four_stream_theta_assignment as assignment
import train_four_stream_dynamics as trainer
from experiments.scripts.score_four_stream_dynamics_mechanisms import capture_path_messages, substitute_path_messages
from run_dual_component_tokenizer import owner_lock
from src.foundation.four_stream_decision import donor_indices
from src.utils.io import file_sha256


CONFIG = assignment.CONFIG.with_name("four_stream_theta_assignment_e8_replay_v1.yaml")
OUT = assignment.OUT / "e8_replay" / "train_prefix"
META = ["task", "dataset", "subject", "id", "condition"]
METRICS = ("ba", "macro_f1", "nll", "margin", "theta_nmse", "theta_rmse_db")
LOGITS = ["logit_0", "logit_1"]
DONORS = ("hb_to_eeg", "eeg_to_hb", "joint")


def contract():
    cfg = yaml.safe_load(CONFIG.read_text())
    phase = assignment.CONFIG.with_name(cfg["reader_owner"])
    reader = yaml.safe_load(phase.read_text())
    if (assignment.ROOT / cfg["output"] != OUT or cfg["scope"] != assignment.contract()["scope"]
            or cfg["assignment_owner"] != assignment.CONFIG.name
            or cfg["fit"] != dict(parent="original", folds=[0, 1, 2], reader_seeds=[1201, 1217], epoch=8)
            or cfg["reader_arm"] != "historical_baseline8" or reader["training"]["fit_arms"] != [cfg["reader_arm"]]
            or reader["training"]["assignment_tags"] != {arm: "r10-" + arm for arm in assignment.ARMS}):
        raise ValueError("e8 replay requires the exact original D1 assignment and reader design")
    return cfg, phase


def variants(grids):
    near, theta, shuffled, matched = (grids[name] for name in assignment.ARMS)
    if any(grid.shape != theta.shape or not np.array_equal(grid[:, 2:], theta[:, 2:])
           for grid in (near, shuffled, matched)):
        raise ValueError("EEG replay needs coherent grids with exact unchanged Hb")
    theta_mask = theta[:, :2] != near[:, :2]
    alternative = (theta[:, :2] != matched[:, :2]).any(1)
    if not np.array_equal(theta_mask, matched[:, :2] != near[:, :2]):
        raise ValueError("the matched control changes branch support or selected locations")
    restore_s, restore_o = theta.copy(), theta.copy()
    restore_s[:, 0], restore_o[:, 1] = near[:, 0], near[:, 1]
    return {"theta": theta, "restore_s": restore_s, "restore_o": restore_o,
            "nearest": near, "shuffled": shuffled, "matched": matched}, theta_mask, alternative


def archived(arm, seed, fold, tag, epoch, phase, expected_panel, grid_arm=None):
    folder = trainer.fit_directory("original", arm, seed, fold, tag=tag)
    receipt = trainer.get_receipt(folder)
    identity = receipt["identity"]
    expected_phase = str(phase.relative_to(assignment.ROOT))
    if (receipt["epochs"] != epoch or identity["scope"] != "held_training_person"
            or identity.get("assignment_arm") != grid_arm or identity["phase_config"] != expected_phase
            or identity["phase_config_sha256"] != file_sha256(phase) or identity["panel"] != expected_panel
            or identity["parent"] != "original" or identity["fold"] != fold or identity["seed"] != seed
            or identity["arm"] != arm or identity["tag"] != tag):
        raise ValueError("checkpoint does not bind to the requested signed grid and e8 reader")
    source = folder / "predictions.csv"
    events = pd.read_csv(source, dtype={"id": str, "subject": str})
    events = events.loc[events.epoch.eq(epoch)]
    if not events.split.eq("train").all() or not np.isfinite(events[LOGITS].to_numpy()).all():
        raise ValueError("archived R10 events must remain finite and on the training roster")
    proof = dict(receipt=str((folder / "fit.json").relative_to(assignment.RUN)),
                 receipt_sha256=file_sha256(folder / "fit.json"),
                 checkpoint_sha256=receipt["files"][f"model_epoch_{epoch}.pt"],
                 predictions_sha256=receipt["files"][source.name], draws_sha256=receipt["files"]["draws.csv"])
    return events, receipt, proof


@torch.inference_mode()
def predict_words(runtime, model, task, rows, words, batch):
    original = runtime.ids[rows].clone()
    try:
        runtime.ids[rows] = torch.as_tensor(words.astype(np.int64), device=runtime.device)
        return trainer.decision.predict(model, runtime, task, rows, batch)
    finally:
        runtime.ids[rows] = original


@torch.inference_mode()
def replay_donors(runtime, model, ledger, full_metadata, task, rows, batch):
    full_rows = pd.Index(full_metadata.id).get_indexer(ledger.id.iloc[rows])
    if (full_rows < 0).any():
        raise ValueError("the train prefix lost registered donor coordinates")
    mapped, eligible = donor_indices(full_metadata, full_rows)
    eligible = eligible.astype(bool)
    donor = pd.Index(ledger.id).get_indexer(full_metadata.id.iloc[mapped[eligible]])
    if (donor < 0).any():
        raise ValueError("donor left the exact train prefix")
    variants = {name: [] for name in ("theta", *DONORS)}
    target = model.tasks[task]
    for start in range(0, int(eligible.sum()), batch):
        block = slice(start, start + batch)
        active, source = rows[eligible][block], donor[block]

        def intact():
            return runtime.scores(model, task, active)

        true = intact()
        alternate = capture_path_messages(target, lambda: runtime.scores(model, task, active, source_rows=source))
        variants["theta"].append(true.cpu())
        for direction, modality in zip(DONORS, (0, 1, None), strict=True):
            comparison = substitute_path_messages(target, intact, modality, alternate)
            if modality is None:
                torch.testing.assert_close(comparison, runtime.scores(model, task, active, source_rows=source))
            else:
                torch.testing.assert_close(comparison[:, 1-modality], true[:, 1-modality], rtol=0, atol=0)
            variants[direction].append(comparison.cpu())
    return eligible, {key: torch.cat(value, dim=0) for key, value in variants.items()}


def archive_heads(table, held, task):
    task_data = table.loc[table.task.eq(task)]
    heads = []
    for output in trainer.decision.HEADS[:2]:
        pred = task_data.loc[task_data.output.eq(output)].reset_index(drop=True)
        pd.testing.assert_frame_equal(held[META].reset_index(drop=True), pred[META])
        heads.append(torch.from_numpy(pred[LOGITS].to_numpy(dtype=np.float32)))
    fused = task_data.loc[task_data.output.eq("fused")]
    pd.testing.assert_frame_equal(held[META].reset_index(drop=True), fused[META].reset_index(drop=True))
    values = torch.stack(heads, dim=1)
    np.testing.assert_allclose(values.mean(1).numpy(), fused[LOGITS].to_numpy(), rtol=2e-5, atol=2e-7)
    return values


def event_stats(logits, held, task):
    y = pd.Categorical(held.condition, categories=trainer.ordered.TASKS[task]).codes
    score = logits.mean(1).numpy().astype(float)
    i = np.arange(len(y))
    if (y < 0).any():
        raise ValueError("score requires native held labels")
    return held[META].reset_index(drop=True).assign(
        nll=-log_softmax(score, axis=1)[i, y], margin=score[i, y]-score[i, 1-y], truth=y,
        predicted=score.argmax(1), logit_0=score[:, 0], logit_1=score[:, 1],
    )


def person_metrics(frame, tags):
    groups = ["dataset", "subject"]
    for (dataset, subject), rows in frame.groupby(groups, sort=True):
        labels = rows.groupby("truth")
        eligible = set(labels.groups) == {0, 1}
        performance = dict(ba=None, macro_f1=None, nll=None, margin=None)
        if eligible:
            performance = dict(ba=float(labels.correct.mean().mean()),
                               macro_f1=float(f1_score(rows.truth, rows.predicted, labels=[0, 1],
                                                       average="macro", zero_division=0)),
                               nll=float(labels.nll.mean().mean()), margin=float(labels.margin.mean().mean()))
        yield dict(dataset=dataset, subject=subject, events=len(rows), both_classes=eligible, **tags, **performance,
                   theta_nmse=rows.theta_nmse.mean(), theta_rmse_db=float(np.sqrt(rows.theta_mse.mean())),
                   changed_decisions=rows.changed_decision.sum())


def centered_errors(grids, selected, fit, measured, books, device):
    fit_rows = fit.index.to_numpy()
    weight = torch.as_tensor(slots.weights(fit), device=device)
    slope = assignment.fit_centered(grids["nearest"][:, :2], books, fit_rows, measured, weight, device)
    variance = torch.einsum("n,nst->s", weight / 15, measured[fit_rows].square())
    if (variance <= 0).any() or not torch.isfinite(variance).all():
        raise ValueError("invalid fit-only native site theta variance")
    result = {}
    for name, words in grids.items():
        prediction = assignment.theta_predictions(words[selected, :2], slope, books, device)
        error = (prediction - measured[selected]).square()
        result[name] = dict(theta_nmse=(error / variance[:, None]).mean((1, 2)).cpu().numpy(),
                            theta_mse=error.mean((1, 2)).cpu().numpy())
    return result


def support_table(held, task, fold, masks, distinct):
    table = held[META].assign(
        events=1, theta_siteslots=masks.any(1).sum((1, 2)), theta_s_words=masks[:, 0].sum((1, 2)),
        theta_o_words=masks[:, 1].sum((1, 2)), matched_distinct_siteslots=distinct.sum((1, 2)),
        events_with_distinct=distinct.any((1, 2)).astype(int), fold=fold,
    )
    fields = ["events", "theta_siteslots", "theta_s_words", "theta_o_words", "matched_distinct_siteslots",
              "events_with_distinct"]
    return table.groupby(["task", "dataset", "subject", "fold"], as_index=False)[fields].sum()


def validate_dictionaries(panel):
    books = panel[3]
    names = trainer.decision.a5.STREAMS
    actual = {name: trainer.decision.a5.digest(book.cpu().numpy())
              for name, book in zip(names, sum(books, []), strict=True)}
    if actual != panel[-1]["dictionaries"]:
        raise ValueError("R10 fixed reader must use exact corrected D1 codebook for every branch")
    return actual


def paired_summary(people, spec):
    keys = ["task", "dataset", "subject", "fold"]
    pair_rows = []
    for (mode, support, case), rows in people.groupby(["mode", "support", "case"], sort=True):
        if case == "theta":
            continue
        base = people.loc[people["mode"].eq(mode) & people.support.eq(support) & people.case.eq("theta")]
        cols = [*keys, "seed", "events", "both_classes", *METRICS]
        paired = rows[cols].merge(base[cols], on=[*keys, "seed"], validate="one_to_one", suffixes=("", "_theta"))
        if (len(paired) != len(base) or len(paired) != len(rows) or not paired.events.eq(paired.events_theta).all()
                or not paired.both_classes.eq(paired.both_classes_theta).all()):
            raise ValueError("comparison changed held event or person support")
        for metric in METRICS:
            signed = paired[f"{metric}_theta"] - paired[metric]
            if metric in ("nll", "theta_nmse", "theta_rmse_db"):
                signed *= -1
            pair_rows.append(paired[[*keys, "seed", "events"]].assign(
                mode=mode, support=support, case=case, metric=metric, theta_advantage=signed
            ))
    seed_rows = pd.concat(pair_rows, ignore_index=True)
    person_keys = [*keys, "mode", "support", "case", "metric"]
    if (seed_rows.groupby(person_keys).seed.nunique().ne(len(spec["fit"]["reader_seeds"])).any()
            or seed_rows.groupby(person_keys).events.nunique().ne(1).any()):
        raise ValueError("reader seeds must reuse identical held supports")
    within = seed_rows.groupby(person_keys, as_index=False).agg(
        theta_advantage=("theta_advantage", "mean"), events=("events", "first")
    )
    groups = ["task", "mode", "support", "case", "metric"]
    table = []
    for key, part in within.groupby(groups):
        q = part.dropna(subset=["theta_advantage"])
        values = q.theta_advantage.to_numpy()
        if not len(values):
            continue
        rng = np.random.default_rng(spec["bootstrap"]["seed"])
        samples = rng.integers(len(values), size=(spec["bootstrap"]["replicates"], len(values)))
        low, high = np.quantile(values[samples].mean(1), (0.025, 0.975))
        table.append(dict(zip(groups, key, strict=True), people=len(values), planned_people=len(part),
                          events=int(q.events.sum()), theta_advantage=float(values.mean()),
                          low=float(low), high=float(high), improved=int((values > 0).sum())))
    return within, seed_rows, pd.DataFrame(table)


def add_scores(all_frames, forecasts, expected, held, task, fold, seed, errors, distinct, mode, variant):
    scores = event_stats(forecasts, held, task)
    original = event_stats(expected, held, task)
    return_frame = scores.assign(**errors, seed=seed, fold=fold, mode=mode, case=variant,
                                 matched_distinct=distinct, changed_decision=scores.predicted.ne(original.predicted),
                                 correct=scores.predicted.eq(scores.truth))
    all_frames.append(return_frame)


def restore_reader(cfg, phase, fold, seed, receipt, device):
    """Restore a signed e8 checkpoint without constructing a development-inclusive panel."""
    reader_cfg, _, old = trainer.contract(phase)
    arm, epoch = cfg["reader_arm"], cfg["fit"]["epoch"]
    design = trainer.resolve_design(reader_cfg["arms"][arm])
    if design != receipt["identity"]["design"]:
        raise ValueError("the fixed reader design changed")
    path = trainer.fit_directory("original", arm, seed, fold, tag="r10-theta") / f"model_epoch_{epoch}.pt"
    if file_sha256(path) != receipt["files"][path.name]:
        raise ValueError("the directed e8 checkpoint changed since verification")
    state = trainer.full.load_local_fit(path)
    if state["identity"] != receipt["identity"] or state["epoch"] != epoch:
        raise ValueError("the checkpoint does not belong to the signed held reader fit")
    model = trainer.make_model(old, design, seed).to(device).eval()
    trainer.restore_weights(model, state)
    return model


def training_draws_match(receipts):
    # The assignments differ; all evaluated models must receive the same sequence of target events.
    return len({item["draws_sha256"] for item in receipts.values()}) == 1


@torch.inference_mode()
def run(cfg, phase, device, batch, fold_filter=None):
    started = time.monotonic()
    output = OUT if fold_filter is None else OUT / "pilot"
    with owner_lock(output):
        if (output / "summary.json").exists():
            raise FileExistsError("the completed e8 replay is retained")
        original, prefix_proof = rank.load_training_panel()
        ledger, _, _, books, tokenizer = original
        if not ledger.split.eq("train").all():
            raise ValueError("held replay admits only the verified training array prefix")
        full_metadata = rank.FIXED.ledger()
        dictionaries = validate_dictionaries(original)
        fit_cells, support, score_frames, grid_proofs = [], [], [], {}
        epoch, arm = cfg["fit"]["epoch"], cfg["reader_arm"]
        nominal_phase = assignment.ROOT / yaml.safe_load(phase.read_text())["arms_from"]
        folds = cfg["fit"]["folds"] if fold_filter is None else [fold_filter]
        seeds = cfg["fit"]["reader_seeds"] if fold_filter is None else cfg["fit"]["reader_seeds"][:1]
        for fold in folds:
            folder = assignment.OUT / f"fold_{fold}"
            raw_grids, released, release = assignment.read_grid(folder, original, fold)
            switch_path = folder / "switches_people.csv"
            if release["files"][switch_path.name] != file_sha256(switch_path):
                raise ValueError("the R10 measured control support report changed")
            signed_switches = pd.read_csv(switch_path, dtype={"subject": str})
            rewrites, mask, distinct = variants(raw_grids)
            if not np.all(distinct <= mask.any(1)):
                raise ValueError("matched word differences escaped selected site-slots")
            train_meta = ledger.iloc[released].reset_index(drop=True)
            features, target_receipt = slots.load_training_bands(train_meta)
            if release["target_source_sha256"] != target_receipt:
                raise ValueError("measured theta target differs from the registered R10 assignment")
            measured = assignment.center_slots(torch.as_tensor(features[..., 0], device=device, dtype=torch.float64))
            position = pd.Index(released)
            panels = {name: assignment.load_assignment_panel(original, fold, name, folder)
                      for name in assignment.ARMS}
            grid_proofs[str(fold)] = dict(
                release_sha256=file_sha256(folder / "summary.json"), input_sha256=release["hard_id_sha256"],
                assignment_tensor_sha256=release["files"]["assignments.npz"], measured_sha256=target_receipt,
                matched_support_sha256=release["files"][switch_path.name],
                branch_hashes={case: {name: trainer.decision.a5.digest(grid[:, branch])
                                      for branch, name in enumerate(dictionaries)} for case, grid in rewrites.items()},
            )
            eval_data = {}
            fits, checks = trainer.split(ledger, fold)
            for task, held in checks.items():
                uniform = position.get_indexer(held.index)
                if (uniform < 0).any() or not held.split.eq("train").all():
                    raise ValueError("only held training rows may be replayed")
                fit_pos = position.get_indexer(fits[task].index)
                if (fit_pos < 0).any():
                    raise ValueError("fitting roster is outside the released fit support")
                fit = fits[task].copy()
                fit.index = fit_pos
                errs = centered_errors(rewrites, uniform, fit, measured, books[0], device)
                errs["nominal8"] = errs["nominal32"] = centered_errors(
                    {"nearest": rewrites["nearest"], "nominal": original[1][released]}, uniform,
                    fit, measured, books[0], device
                )["nominal"]
                support_rows = support_table(held, task, fold, mask[uniform], distinct[uniform])
                reported = signed_switches.loc[signed_switches.task.eq(task) & signed_switches.arm.eq("theta")]
                reported = reported.set_index("subject").loc[support_rows.subject]
                np.testing.assert_array_equal(support_rows.theta_siteslots, reported.changed_site_slots)
                np.testing.assert_array_equal(support_rows.matched_distinct_siteslots, reported.control_different_slots)
                support_rows["theta_mean_pair_distance"] = reported.selected_pair_distance.to_numpy()
                support.append(support_rows)
                eval_data[task] = (held, uniform, distinct[uniform].any((1, 2)), errs)
            for seed in seeds:
                signatures, snapshots, evidence = {}, {}, {}
                for name in (*assignment.ARMS, "nominal8", "nominal32"):
                    same_grid = name in assignment.ARMS
                    model_arm, tag = (arm, "r10-" + name) if same_grid else (
                        f"historical_baseline{name.removeprefix('nominal')}", "")
                    ref = panels[name][-1] if same_grid else tokenizer
                    snapshots[name], signatures[name], evidence[name] = archived(
                        model_arm, seed, fold, tag, epoch, phase if same_grid else nominal_phase, ref,
                        name if same_grid else None,
                    )
                if not training_draws_match(evidence) or any(item["support"] != signatures["theta"]["support"]
                                                            for item in signatures.values()):
                    raise ValueError("selected e8 reader arms differ in original task support or draws")
                model = restore_reader(cfg, phase, fold, seed, signatures["theta"], device)
                runtime = trainer.DevicePanel(panels["theta"], device)
                for task, (held, uniform, supported, errors) in eval_data.items():
                    active = held.index.to_numpy()
                    target = archive_heads(snapshots["theta"], held, task)
                    fixed = {name: predict_words(runtime, model, task, active, grid[uniform], batch)
                             for name, grid in rewrites.items()}
                    torch.testing.assert_close(fixed["theta"], target, atol=2e-6, rtol=2e-5)
                    if not torch.equal(fixed["theta"].mean(1).argmax(1), target.mean(1).argmax(1)):
                        raise ValueError("live intact θ fused decisions disagree with saved predictions")
                    for mode, logits in (("fixed", fixed), ("separate_fit", {
                                            name: archive_heads(data, held, task)
                                            for name, data in snapshots.items()})):
                        for name, forecast in logits.items():
                            add_scores(score_frames, forecast, logits["theta"], held, task, fold, seed,
                                       errors[name], supported, mode, name)
                    donor, altered = replay_donors(runtime, model, ledger, full_metadata, task, active, batch)
                    paired_errors = {key: data[donor] for key, data in errors["theta"].items()}
                    live_normal = fixed["theta"][donor]
                    torch.testing.assert_close(altered["theta"], live_normal)
                    if not torch.equal(altered["theta"].mean(1).argmax(1), live_normal.mean(1).argmax(1)):
                        raise ValueError("donor eligibility changed an intact prediction")
                    for name, logits in altered.items():
                        add_scores(score_frames, logits, altered["theta"], held.iloc[donor], task, fold, seed,
                                   paired_errors, supported[donor], "source", name)
                fit_cells.append(dict(seed=seed, fold=fold, checkpoints=evidence))
                print(f"fold {fold}, reader {seed}: exact intact replay and all comparisons complete", flush=True)
        rows = pd.concat(score_frames, ignore_index=True)
        people = []
        for (task, fold, seed, mode, case), frame in rows.groupby(["task", "fold", "seed", "mode", "case"]):
            tags = dict(task=task, fold=fold, seed=seed, mode=mode, case=case)
            alternatives = (("donor", frame),) if mode == "source" else (
                ("all", frame), ("matched_distinct_events", frame.loc[frame.matched_distinct])
            )
            for kind, data in alternatives:
                people.extend(person_metrics(data, dict(**tags, support=kind)))
        people = pd.DataFrame(people)
        pilot_spec = {**cfg, "fit": {**cfg["fit"], "reader_seeds": seeds}}
        paired, by_seed, contrasts = paired_summary(people, pilot_spec)
        outputs = {"people.csv": people, "paired_people.csv": paired, "paired_by_seed.csv": by_seed,
                   "contrasts.csv": contrasts, "switch_support.csv": pd.concat(support, ignore_index=True),
                   "predictions.csv.gz": rows}
        for name, table in outputs.items():
            trainer.full.csv_atomic(table, output / name)
        source = [CONFIG, __file__, assignment.__file__, rank.__file__, trainer.__file__]
        trainer.full.json_atomic(output / "summary.json", dict(
            status="completed", pilot=fold_filter is not None, scope=cfg["scope"], experiment_id=cfg["experiment_id"],
            dictionaries=dictionaries, original_tokenizer_sha256=tokenizer["tokenizer_sha256"],
            signed_train_prefix=prefix_proof, grids=grid_proofs,
            training_checkpoints=fit_cells, build_sources={str(Path(path).relative_to(assignment.ROOT)): file_sha256(path)
                                                         for path in source},
            files={name: file_sha256(output / name) for name in outputs}, elapsed_seconds=time.monotonic()-started,
            invocation=os.environ.get("INVOCATION_ID"), device=device,
            peak_cuda_mib=(torch.cuda.max_memory_reserved(device) / (2 ** 20)
                           if torch.device(device).type == "cuda" else None),
            signs="Positive theta advantage means higher BA/F1/margin or lower NLL/measurement error for intact theta.",
        ))
    print(contrasts.loc[contrasts.metric.isin(["ba", "nll", "theta_nmse"]) & contrasts.support.ne("matched_distinct_events")]
          .round(5).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()
    torch.set_num_threads(2)
    cfg, phase = contract()
    run(cfg, phase, args.device, args.batch, 0 if args.pilot else None)
