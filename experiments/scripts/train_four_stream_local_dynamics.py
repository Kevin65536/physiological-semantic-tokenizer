"""Update only the final EEG encoder projections and export actual four-flow hard IDs."""

import argparse
from contextlib import contextmanager
from functools import partial
import json
import os
from pathlib import Path
import resource
import time

import numpy as np
import pandas as pd
import torch
import yaml

import score_four_stream_eeg_hard_attributes as prior
import train_four_stream_decision as decision
import train_four_stream_joint_alpha as joint
from four_stream_shared_independent_panel import hb_state_hash
from run_dual_component_tokenizer import _state_refinement_loss, owner_lock
from score_single_vq_spectral_location import supported_ids
from src.analysis.dual_component_tokenizer import paired_subject_bootstrap
from src.data.four_stream_units import hb_native_scale
from src.utils.io import file_sha256, save_npz_atomic


ROOT, FIXED = decision.ROOT, joint.fixed
CONFIG = joint.CONFIG.with_name("four_stream_local_dynamics_v1.yaml")
OUT = ROOT / "experiments/runs/physiology_semantic_tokenizer/four_stream_iteration/20261202_v5/local_tokenizer"
TASKS = joint.TASKS
ARMS = ("waveform", "alpha")
PARENTS = ("original", "independent")
FOLDS = ("0", "1", "2", "all")
SELECTION = OUT / "selection.json"
KEYS = [f"nets.0.branches.{branch}.to_latent.{field}" for branch in joint.BRANCHES for field in ("weight", "bias")]
SIZES = (8192, 8192, 1024, 1024)
SOURCES = (Path(__file__), Path(joint.__file__), Path(joint.anchors.__file__),
           ROOT / "src/tokenizers/dual_component_tokenizer.py", ROOT / "src/tokenizers/ema_vector_quantizer.py")


def contract(path):
    cfg = yaml.safe_load(path.read_text())
    tr = cfg["training"]
    if (
        cfg["schema"] != "four_stream_local_dynamics_v1"
        or (ROOT / cfg["output"]).resolve() != OUT.resolve()
        or cfg["scope"] != FIXED.CFG["scope"]
        or tuple(cfg["tasks"]) != TASKS or tuple(cfg["parents"]) != PARENTS or cfg["folds"] != 3
        or cfg["shape"] != dict(sites=4, slots=15, seconds_per_slot=2, samples=[400, 40], vocabularies=list(SIZES))
        or tuple(tr["weights"]) != ARMS or tr["weights"]["waveform"] != 0 or tr["weights"]["alpha"] <= 0
        or tr["checkpoints"] != sorted(set(tr["checkpoints"]))
        or not (0 < tr["pilot_steps"] < tr["checkpoints"][0] <= tr["checkpoints"][-1] == tr["steps"])
        or min(tr[k] for k in ("crops_per_task", "learning_rate", "gradient_clip",
                               "validation_crops_per_person", "drift_weight")) <= 0
        or tuple(cfg["selection"]) != ("max_waveform_relative_increase", "alpha_nmse_equivalence")
        or min(cfg["selection"].values()) <= 0
        or cfg["attribute"]["band_hz"] != [8, 13]
        or not 0 < cfg["attribute"]["absolute_db_floor"] < 1e-6
    ):
        raise ValueError("invalid local dynamics protocol or public scope")
    return cfg


def read(path):
    return json.loads(path.read_text())


def output_folder(parent, arm, fold, *, pilot=False):
    return OUT / ("pilot" if pilot else "fits") / parent / f"fold_{fold}" / arm


def parent_model(parent, panel):
    identity = panel[-1]
    if parent == "original":
        selected = decision.a5.read(decision.a5.OUT / "selection.json")
        checkpoint = decision.a5.RUN / selected["root"] / selected["candidate"] / "weights.pt"
        model = FIXED.load_parent()
    else:
        cfg, out = joint.contract(joint.INDEPENDENT_CONFIG)
        checkpoint = out / identity["intervention"] / "weights.pt"
        model, _, _ = joint.load_parent(cfg)
    if file_sha256(checkpoint) != identity["tokenizer_sha256"]:
        raise ValueError("corrected D1 panel differs from the frozen tokenizer checkpoint")
    joint.apply_state(model, torch.load(checkpoint, map_location="cpu", weights_only=True))
    digests = {
        key: decision.a5.digest(book.numpy())
        for key, book in zip(decision.a5.STREAMS, sum(FIXED.load_books(model.nets), []), strict=True)
    }
    if digests != identity["dictionaries"] or hb_state_hash(model) != identity["Hb_model_state_sha256"]:
        raise ValueError("D1 books or its paired-color Hb state differ from the decision panel")
    return model.eval().requires_grad_(False)


def configure_projection(model):
    model.eval().requires_grad_(False)
    values = {name: p.requires_grad_(True) for name, p in model.named_parameters() if name in KEYS}
    if set(values) != set(KEYS):
        raise ValueError("expected exactly the four final EEG projection tensors")
    return values


def fixed_state(model):
    return {
        key: decision.a5.digest(value.detach().cpu().numpy())
        for key, value in model.state_dict().items() if key not in KEYS
    }


def split_people(ledger, fold):
    memberships = {}
    for task in TASKS:
        points = ledger.loc[ledger.task.eq(task) & ledger.split.eq("train")]
        fit, held = ((points, points.iloc[:0]) if fold == "all"
                     else decision.full.person_folds(points, 3)[int(fold)])
        memberships[task] = {"fit": sorted(fit.subject.unique()), "held": sorted(held.subject.unique())}
    return memberships


def anchor_partitions(parts, membership):
    output = {}
    for task, part in parts.items():
        events = part["events"]
        if set(events.subject) - set(membership[task]["fit"] + membership[task]["held"]):
            raise ValueError("G0 anchor people outside the retained training-person task roster")
        fit = np.flatnonzero(events.subject.isin(membership[task]["fit"]))
        held = np.flatnonzero(events.subject.isin(membership[task]["held"]))
        groups = {p: fit[ix] for p, ix in events.iloc[fit].groupby("subject", sort=True).indices.items()}
        if not len(fit) or len(np.intersect1d(fit, held)) or len(fit) + len(held) != len(events):
            raise ValueError("incomplete G0 anchor mapping to disjoint training people")
        output[task] = dict(fit=fit, held=held, groups=groups)
    return output


def calibration(part, indices, attribute):
    site_rows = joint.flat_sites(indices)
    wave = {key: part["wave"][key][site_rows].reshape(len(indices), 4, 15, 400) for key in ("x", "s")}
    wave["o"] = wave["x"] - wave["s"]
    scales = part["scale"][site_rows].reshape(len(indices), 4)
    alpha = joint.center_slots(joint.alpha_db(wave["x"], scales, attribute))
    people = part["events"].subject.iloc[indices].to_numpy()
    groups = [np.flatnonzero(people == name) for name in sorted(set(people))]
    weight = torch.zeros(len(indices))
    for rows in groups:
        weight[rows] = 1 / (len(groups) * len(rows))

    def person_moment(samples):
        samples = samples.reshape(len(indices), 4, -1)
        mean = (weight[:, None] * samples.mean(-1)).sum(0)
        return (weight[:, None] * (samples - mean[None, :, None]).square().mean(-1)).sum(0)

    variance = {"alpha": person_moment(alpha)}
    for key, values in wave.items():
        variance["v" + key] = person_moment(values)
        variance["dv" + key] = person_moment(values.flatten(-2).diff(dim=-1))
    if any(not torch.isfinite(value).all() or (value <= 0).any() for value in variance.values()):
        raise ValueError("invalid fit-person waveform or alpha variance")
    return variance


def batch(part, indices, variance, device):
    site_rows = joint.flat_sites(indices)
    wave = {key: part["wave"][key][site_rows].to(device) for key in ("x", "s")}
    wave["o"] = wave["x"] - wave["s"]
    wave["mask"] = torch.ones_like(wave["x"], dtype=torch.bool)
    for key, value in variance.items():
        if key.startswith("dv"):
            wave[key] = value.to(device).repeat(len(indices))[:, None]
        elif key.startswith("v"):
            wave[key] = value.to(device).repeat(len(indices))[:, None, None]
    scales = part["scale"][site_rows].to(device).reshape(len(indices), 4)
    return wave, scales


def alpha_target(wave, scales, attribute):
    return joint.center_slots(joint.alpha_db(wave.reshape(-1, 4, 15, 400), scales, attribute))


def loss_terms(net, wave, scales, variance, cfg):
    hard = joint.hard_forward(net, wave["x"])
    waveform, terms = _state_refinement_loss(hard, wave, cfg["training"]["waveform"])
    measured, decode = (alpha_target(w, scales, cfg["attribute"]) for w in (wave["x"], hard["sum"]))
    alpha = ((decode - measured).square() / variance["alpha"].to(scales.device)[None, :, None]).mean()
    return hard, dict(waveform=waveform, alpha_nmse=alpha, **terms)


def projection_drift(projections, initial):
    scale = sum(t.square().sum() for t in initial.values())
    return sum((param - initial[key]).square().sum() for key, param in projections.items()) / scale.clamp_min(1e-8)


def draw(groups, task_number, step, training):
    rng = np.random.default_rng(np.random.SeedSequence([training["seed"], task_number, step]))
    people = tuple(groups)
    return np.asarray([rng.choice(groups[people[j]]) for j in rng.integers(len(people), size=training["crops_per_task"])])


@torch.inference_mode()
def held_curve(net, parts, partition, variances, cfg, step, device):
    records = []
    limit = cfg["training"]["validation_crops_per_person"]
    for task, part in parts.items():
        held = partition[task]["held"]
        for person, offset in part["events"].iloc[held].groupby("subject", sort=True).indices.items():
            indices = held[offset]
            # The same deterministic event subset is retained across all training steps and arms.
            indices = indices[np.linspace(0, len(indices) - 1, min(limit, len(indices)), dtype=int)]
            wave, scale = batch(part, indices, variances[task], device)
            _, terms = loss_terms(net, wave, scale, variances[task], cfg)
            records.append(dict(scope="held_train", task=task, subject=person, step=step, crops=len(indices),
                                **{key: float(value) for key, value in terms.items()}))
    return records


def verify_hard(net, hard):
    with torch.no_grad():
        decoded = net.decode_ids(hard["ids"])
    for key in joint.COMPONENTS:
        torch.testing.assert_close(hard[key].detach(), decoded[key], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(decoded["sum"], decoded["S"] + decoded["O"], rtol=0, atol=0)


def fit(path, cfg, parent, arm, fold, device, pilot=False):
    folder = output_folder(parent, arm, fold, pilot=pilot)
    training = cfg["training"]
    if pilot:
        steps = training["pilot_steps"]
    elif fold == "all" or parent == "independent":
        selection = read(SELECTION)
        if selection["status"] != "completed" or selection["config_sha256"] != file_sha256(path):
            raise ValueError("full or independent fit requires the common original held-training budget")
        steps = selection["step"]
    else:
        steps = training["steps"]
    panel = decision.load_panel(parent, "candidate")
    requested = split_people(panel[0], fold)
    signature = dict(parent=panel[-1], arm=arm, fold=fold, splits=requested, steps=steps,
                     config_sha256=file_sha256(path),
                     source_sha256={str(path.relative_to(ROOT)): file_sha256(path) for path in SOURCES},
                     torch=str(torch.__version__), device=str(device))
    with owner_lock(folder):
        terminal = folder / "done.json"
        checkpoint = folder / "checkpoint.pt"
        if terminal.is_file():
            done = read(terminal)
            if done["identity"] != signature or any(
                file_sha256(folder / name) != digest for name, digest in done["files"].items()
            ):
                raise ValueError("completed local fit identity changed")
            return
        started = time.monotonic()
        model = parent_model(parent, panel).to(device)
        frozen = fixed_state(model)
        projections = configure_projection(model)
        initial = {key: p.detach().clone() for key, p in projections.items()}
        optimizer = torch.optim.AdamW(projections.values(), lr=training["learning_rate"], weight_decay=0.)
        anchor_cfg, _ = joint.anchors.config(joint.anchors.CONFIG)
        parts, plan = joint.anchors.anchors(dict(anchor_cfg, tasks=list(TASKS)), "train")
        partition = anchor_partitions(parts, requested)
        variances = {task: calibration(part, partition[task]["fit"], cfg["attribute"]) for task, part in parts.items()}
        cursor, rows, draws, elapsed, gradient_audit = 0, [], [], 0., {}
        net = model.nets[0]
        if checkpoint.is_file():
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if saved["identity"] != signature or saved["g0_plan"] != plan:
                raise ValueError("resumed local training has different data or configuration")
            model.load_state_dict(saved["weights"], strict=False)
            optimizer.load_state_dict(saved["optimizer"])
            cursor, rows, draws = (saved[key] for key in ("step", "curve", "draws"))
            elapsed, gradient_audit = saved["elapsed"], saved["gradient_audit"]
        else:
            rows = held_curve(net, parts, partition, variances, cfg, 0, device)
        for step in range(cursor + 1, steps + 1):
            optimizer.zero_grad(set_to_none=True)
            losses = []
            for t, task in enumerate(TASKS):
                part = parts[task]
                indices = draw(partition[task]["groups"], t, step, training)
                wave, scale = batch(part, indices, variances[task], device)
                hard, terms = loss_terms(net, wave, scale, variances[task], cfg)
                losses.append(terms["waveform"] + training["weights"][arm] * terms["alpha_nmse"])
                if step == 1:
                    verify_hard(net, hard)
                    gradients = torch.autograd.grad(terms["alpha_nmse"], list(projections.values()), retain_graph=True)
                    gradient_audit[task] = {key: float(g.norm()) for key, g in zip(projections, gradients, strict=True)}
                    if not all(np.isfinite(v) and v > 0 for v in gradient_audit[task].values()):
                        raise ValueError("hard-decoded alpha loss lost gradient to the local projection")
                rows.append(dict(scope="fit", task=task, step=step, crops=len(indices),
                                 **{key: float(value.detach()) for key, value in terms.items()}))
                draws.extend(part["events"].iloc[indices].assign(step=step).to_dict(orient="records"))
            drift = projection_drift(projections, initial)
            loss = torch.stack(losses).mean() + training["drift_weight"] * drift
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(projections.values(), training["gradient_clip"], error_if_nonfinite=True)
            optimizer.step()
            rows.append(dict(scope="fit_update", step=step, loss=float(loss.detach()), gradient=float(grad),
                             relative_projection_l2=float(drift.detach().sqrt())))
            if step in set(training["checkpoints"]) | {steps}:
                duration = elapsed + time.monotonic() - started
                rows.extend(held_curve(net, parts, partition, variances, cfg, step, device))
                FIXED.checkpoint(checkpoint, dict(identity=signature, g0_plan=plan, step=step, curve=rows, draws=draws,
                                                  weights={key: value.detach().cpu() for key, value in projections.items()},
                                                  optimizer=optimizer.state_dict(), elapsed=duration,
                                                  gradient_audit=gradient_audit))
                FIXED.checkpoint(folder / f"weights_step_{step}.pt",
                                 {key: value.detach().cpu() for key, value in projections.items()})
                decision.full.csv_atomic(pd.DataFrame(rows), folder / "learning_curve.csv")
                print(f"{parent} fold={fold} {arm} {step}/{steps} loss={float(loss.detach()):.5f} seconds={duration:.2f}",
                      flush=True)
        if fixed_state(model) != frozen:
            raise ValueError("a frozen parameter, decoder, Hb tensor or EMA state changed")
        changed = [key for key, value in projections.items() if not torch.equal(value, initial[key])]
        if set(changed) != set(KEYS):
            raise ValueError("both EEG final projections must update")
        final_drift = float(projection_drift(projections, initial).detach().sqrt())
        decision.full.csv_atomic(pd.DataFrame(draws), folder / "draws.csv.gz")
        weights_sha = folder / "weights.pt"
        FIXED.checkpoint(weights_sha, {key: value.detach().cpu() for key, value in projections.items()})
        saved_steps = [step for step in (*training["checkpoints"], steps) if (folder / f"weights_step_{step}.pt").is_file()]
        evidence = ("weights.pt", "draws.csv.gz", "learning_curve.csv",
                    *(f"weights_step_{step}.pt" for step in sorted(set(saved_steps))))
        decision.full.json_atomic(terminal, dict(
            status="completed", identity=signature, g0_plan=plan, weights_sha256=file_sha256(weights_sha),
            files={name: file_sha256(folder / name) for name in evidence},
            anchor_ledgers={task: file_sha256(FIXED.PARENT / f"{task}_anchors.csv") for task in TASKS},
            frozen_tensor_hashes=frozen, changed_tensors=changed, trainable_scalars=sum(p.numel() for p in projections.values()),
            draws_sha256=decision.a5.digest(pd.util.hash_pandas_object(pd.DataFrame(draws), index=False).to_numpy()),
            gradients_of_hard_alpha=gradient_audit, relative_projection_l2=final_drift,
            anchors={task: dict(fit=len(v["fit"]), held=len(v["held"]), excluded=parts[task]["excluded"])
                     for task, v in partition.items()},
            denominators={task: {key: v.tolist() for key, v in var.items()} for task, var in variances.items()},
            wall_seconds=elapsed + time.monotonic() - started, peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            cuda_peak_MiB=torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None,
        ))


def choose_step(cfg, path):
    """Choose the common exact landmark on training-person curves."""
    folders = {f"{fold}/{arm}": output_folder("original", arm, fold) for fold in FOLDS[:-1] for arm in ARMS}
    tables, evidence = [], {}
    for key, folder in folders.items():
        done = read(folder / "done.json")
        identity = done["identity"]
        if (done["status"] != "completed" or identity["config_sha256"] != file_sha256(path)
                or done["files"]["learning_curve.csv"] != file_sha256(folder / "learning_curve.csv")
                or identity["steps"] != cfg["training"]["steps"]):
            raise ValueError("completed matched held-training curves required for common step selection")
        frame = pd.read_csv(folder / "learning_curve.csv")
        tables.append(frame.loc[frame.scope.eq("held_train")].assign(arm=identity["arm"], fold=identity["fold"]))
        evidence[key] = file_sha256(folder / "done.json")
    curves = pd.concat(tables, ignore_index=True)
    counts = curves.groupby(["arm", "task", "step"]).size().unstack("step")
    steps = [0, *cfg["training"]["checkpoints"]]
    if (curves.duplicated(["arm", "task", "step", "subject"]).any() or set(counts.columns) != set(steps)
            or counts.isna().any().any() or counts.nunique(axis=1).ne(1).any()):
        raise ValueError("trained landmark coverage changes across held people")
    curves["wave_nmse"] = curves[["x", "s", "o"]].mean(axis=1)
    scores = curves.groupby(["arm", "task", "step"])[["alpha_nmse", "wave_nmse"]].mean()
    candidate = scores.loc["alpha"].groupby("step").mean().reset_index()
    baseline = candidate.loc[candidate.step.eq(0), "wave_nmse"].item()
    candidate["waveform_increase_relative"] = candidate.wave_nmse / baseline - 1
    evaluated = candidate.loc[candidate.step.ne(0)]
    rule = cfg["selection"]
    eligible = evaluated.loc[evaluated.waveform_increase_relative.le(rule["max_waveform_relative_increase"])]
    if eligible.empty:
        step = evaluated.sort_values(["waveform_increase_relative", "step"]).step.iloc[0]
    else:
        close = eligible.alpha_nmse.le(eligible.alpha_nmse.min() + rule["alpha_nmse_equivalence"])
        step = eligible.loc[close, "step"].min()
    with owner_lock(OUT, "selection"):
        result = dict(status="completed", parent="original", step=int(step), diagnostic_only=eligible.empty,
                      rule=rule, folds=evidence, landmarks=candidate.to_dict("records"),
                      config_sha256=file_sha256(path))
        if SELECTION.is_file():
            if read(SELECTION) != result:
                raise ValueError("local common step already frozen from another set of curves")
        else:
            decision.full.json_atomic(SELECTION, result)
    print(json.dumps(result, indent=2))


def selected_delta(parent, folder):
    done = read(folder / "done.json")
    selected = read(SELECTION)
    fold, arm = (done["identity"][key] for key in ("fold", "arm"))
    step = selected["step"]
    if (selected["status"] != "completed" or selected["config_sha256"] != done["identity"]["config_sha256"]
            or (parent == "original" and fold != "all"
                and selected["folds"][f"{fold}/{arm}"] != file_sha256(folder / "done.json"))):
        raise ValueError("local delta authority differs from the held-training checkpoint selection")
    weights = folder / f"weights_step_{step}.pt"
    hash_value = done["files"][weights.name]
    if file_sha256(weights) != hash_value:
        raise ValueError("the selected local projection digest changed")
    return weights, dict(done, weights_sha256=hash_value, selected_step=step, selection_sha256=file_sha256(SELECTION))


def load_adapted(parent, arm, fold, panel, folder):
    weights, done = selected_delta(parent, folder)
    identity = done["identity"]
    if (done["status"] != "completed" or identity["parent"] != panel[-1] or identity["arm"] != arm
            or identity["fold"] != fold or done["weights_sha256"] != file_sha256(weights)):
        raise ValueError("local delta and base parent differ from the completed fit")
    base = parent_model(parent, panel)
    model = parent_model(parent, panel)
    delta = torch.load(weights, map_location="cpu", weights_only=True)
    if set(delta) != set(KEYS):
        raise ValueError("scoring requires an encoder projection-only delta")
    model.load_state_dict(delta, strict=False)
    if fixed_state(model) != done["frozen_tensor_hashes"] or fixed_state(base) != done["frozen_tensor_hashes"]:
        raise ValueError("the fitted frozen model state cannot be replayed")
    return base, model, done


@torch.inference_mode()
def hard_emit(net, x):
    latent = net.encode_continuous(x)
    return {name: net.branches[name]["quantizer"](v).hard_ids for name, v in latent.items()}


def ids_to_words(ids):
    return torch.stack(tuple(ids.values()), dim=1).reshape(-1, 4, 2, 15).transpose(1, 2).cpu().numpy().astype(np.uint16)


def known_words(ids, device):
    return {name: torch.as_tensor(ids[:, i].astype(np.int64), device=device).flatten(0, 1)
            for i, name in enumerate(joint.BRANCHES)}


def restored_archive(folder, split):
    receipt = read(folder / f"{split}.json")
    path = folder / f"{split}.npz"
    if (receipt["status"] != "completed" or receipt["split"] != split
            or receipt["archive_sha256"] != file_sha256(path)):
        raise ValueError("local hard grid archive differs from its terminal receipt")
    with np.load(path, allow_pickle=False) as saved:
        arrays = {field: saved[field] for field in saved.files}
    ids = arrays["ids"]
    if (ids.shape != (len(arrays["events"]), 4, 4, 15) or ids.dtype != np.uint16
            or receipt["hard_ids_sha256"] != decision.a5.digest(ids)
            or any(ids[:, i].max() >= size for i, size in enumerate(SIZES))):
        raise ValueError("local hard grid is malformed or mismatched")
    return receipt, arrays


def panel_rows(ledger, split):
    return np.flatnonzero(ledger.split.eq(split) & ledger.task.isin(TASKS))


def assignment_loader(parent, folder):
    """Resolve the exact grid owner and its sources from the registered artifact root."""
    folder = Path(folder).resolve()
    assignment_parents = {"theta_assignment": "original", "theta_assignment_independent": "independent",
                          "theta_branch_assignment": "original", "theta_constrained_assignment": "original",
                          "theta_constrained_assignment_independent": "independent"}
    release = next((name for name in assignment_parents
                    if folder.is_relative_to((OUT.parent / name).resolve())), None)
    if release is None:
        return None, ()
    if parent != assignment_parents[release]:
        raise ValueError("theta reassignment requires its registered tokenizer parent")
    import score_four_stream_theta_assignment as assignment

    sources = (assignment.__file__, ROOT / "src/tokenizers/eeg_theta_assignment.py")
    if release == "theta_branch_assignment":
        import score_four_stream_theta_branch_assignment as branch

        return branch.load_assignment_panel, (*sources, branch.__file__, branch.one_branch.__code__.co_filename)
    if release.startswith("theta_constrained_assignment"):
        import score_four_stream_theta_constrained_assignment as constrained

        return partial(constrained.load_constrained_panel, parent=parent), (
            *sources, constrained.__file__, constrained.select_site_mix.__code__.co_filename,
        )
    return assignment.load_assignment_panel, sources


def load_local_panel(parent, role, panel, export_path, *, expected_fold=None, assignment_arm=None):
    """Attach a verified exact local integer grid to the matching v4 source tuple."""
    folder = Path(export_path)
    load_grid, _ = assignment_loader(parent, folder)
    if load_grid is not None:
        if role != "candidate" or assignment_arm is None or expected_fold is None:
            raise ValueError("theta reassignment requires its candidate role, arm and fold")
        return load_grid(panel, expected_fold, assignment_arm, folder)
    if assignment_arm is not None:
        raise ValueError("an assignment arm requires a registered theta assignment release")
    ledger, baseline, xy, books, origin = panel
    allocation = OUT.parent / "observation_allocation"
    if folder.resolve().is_relative_to(allocation.resolve()):
        from train_four_stream_observation_allocation import selected_delta as allocation_delta

        release, fit = allocation_delta(parent, folder)
    else:
        release, fit = selected_delta(parent, folder)
    if role != "candidate" or fit["identity"]["parent"] != origin or fit["status"] != "completed":
        raise ValueError("local tokenizer expected the corrected D1 alpha role")
    fold = fit["identity"]["fold"]
    if expected_fold is not None and str(expected_fold) != fold:
        raise ValueError("the local tokenizer did not exclude the reader fold’s held people")
    if file_sha256(release) != fit["weights_sha256"]:
        raise ValueError("local tokenizer delta changed")
    emitted, ids = {}, baseline.copy()
    splits = FIXED.SPLITS if fold == "all" else ("train",)
    for split in splits:
        if not (folder / f"{split}.json").is_file():
            raise ValueError(f"local reader requires completed exact {split} IDs")
        receipt, data = restored_archive(folder, split)
        rows = panel_rows(ledger, split)
        np.testing.assert_array_equal(data["events"], ledger.id.iloc[rows])
        np.testing.assert_array_equal(data["ids"][:, 2:], baseline[rows, 2:])
        if (receipt["origin"] != origin or receipt["parent"] != parent
                or receipt["tokenizer_sha256"] != fit["weights_sha256"]
                or receipt["dictionaries"] != origin["dictionaries"]
                or receipt["Hb_model_state_sha256"] != origin["Hb_model_state_sha256"]):
            raise ValueError("local tokenizer emitter and lookup do not share the same run identity")
        ids[rows] = data["ids"]
        emitted[split] = {"receipt_sha256": file_sha256(folder / f"{split}.json"), "events": len(rows),
                          "hard_ids_sha256": receipt["hard_ids_sha256"]}
    by_task = {task: {"events": int(len(rows)), "sha256": decision.a5.digest(ids[rows]),
                      "Hb_lookup_mismatches": 0}
               for task in TASKS for rows in [np.flatnonzero(ledger.task.eq(task) & ledger.split.isin(emitted))]}
    return ledger, ids, xy, books, dict(origin, origin=origin, intervention=fit["identity"]["arm"],
                                        tokenizer_sha256=fit["weights_sha256"], task_hard_ids=by_task,
                                        local_tokenizer={"published_splits": emitted, "fold": fit["identity"]["fold"],
                                                         "fit_sha256": file_sha256(folder / "done.json"),
                                                         "step": fit["selected_step"],
                                                         "selection_sha256": fit["selection_sha256"]})


def waveform_errors(measured, predicted, scale):
    """Native difference and signal variance reduced per event and site."""
    error = (predicted - measured) * scale[..., None, None]
    return error.square().mean((-1, -2)).cpu().numpy()


@torch.inference_mode()
def audit_events(base, model, part, baseline, scales, cfg, device):
    attribute = cfg["attribute"]
    outputs = {name: [] for name in ("ids", "parent_replay", "alpha_measured", "alpha_native", "alpha_code",
                                      "alpha_parent_historical", "wave_parent", "wave_local", "wave_hb")}
    for lo in range(0, len(baseline), 16):
        rows = slice(lo, lo + 16)
        parent_ids = baseline[rows]
        eeg, hb, scale = [item[rows].to(device) for item in (*part, scales)]
        eeg_ids = hard_emit(model.nets[0], eeg.flatten(0, 1))
        replay = ids_to_words(hard_emit(base.nets[0], eeg.flatten(0, 1)))
        ids = np.concatenate((ids_to_words(eeg_ids), parent_ids[:, 2:]), axis=1)
        proposed = model.nets[0].decode_ids(eeg_ids)
        assert_sum = proposed["S"] + proposed["O"]
        torch.testing.assert_close(proposed["sum"], assert_sum, rtol=0, atol=0)
        fixed = base.nets[0].decode_ids(known_words(parent_ids[:, :2], device))["sum"].reshape_as(eeg)
        update = proposed["sum"].reshape_as(eeg)
        hb_words = known_words(ids[:, 2:], device)
        hb_ref = base.nets[1].decode_ids(hb_words)
        hb_decode = model.nets[1].decode_ids(hb_words)
        for key in joint.COMPONENTS:
            torch.testing.assert_close(hb_ref[key], hb_decode[key], rtol=0, atol=0)
        torch.testing.assert_close(hb_decode["sum"], hb_decode["S"] + hb_decode["O"], rtol=0, atol=0)
        hb_colors = hb_decode["sum"].reshape_as(hb).reshape(len(hb), 4, 15, 20, 2)
        real_colors = hb.reshape_as(hb_colors)
        fields = dict(
            ids=ids, parent_replay=replay,
            wave_parent=waveform_errors(eeg, fixed, scale[:, 0]),
            wave_local=waveform_errors(eeg, update, scale[:, 0]),
            wave_hb=((hb_colors - real_colors) * scale[:, 1, :, None, None, None]).square().mean((2, 3)).cpu().numpy(),
        )
        for key, wave, volts in (("alpha_measured", eeg, scale[:, 0]),
                                  ("alpha_native", update, scale[:, 0]),
                                  ("alpha_code", update, torch.ones_like(scale[:, 0])),
                                  ("alpha_parent_historical", fixed, scale[:, 0])):
            fields[key] = alpha_target(wave, volts, attribute).cpu().numpy()
        for key, value in fields.items():
            outputs[key].append(value)
    return {key: np.concatenate(values) for key, values in outputs.items()}


def task_wave_scores(meta, arrays, variance, field):
    rows = []
    for (task, dataset, person), ix in meta.groupby(["task", "dataset", "subject"], sort=True).indices.items():
        alpha_var = np.asarray(variance[task]["alpha"])[None, :, None]
        y = arrays["alpha_measured"][ix]
        hb = arrays["wave_hb"][ix]
        for ref, waves, alpha in (("frozen_D1", "wave_parent", "alpha_parent_historical"),
                                  (field, "wave_local", "alpha_native")):
            prediction = arrays[alpha][ix]
            alpha_mse = np.mean((prediction - y)**2 / alpha_var)
            correlation = np.corrcoef(y.ravel(), prediction.ravel())[0, 1]
            rows.append(dict(task=task, dataset=dataset, subject=person, arm=ref, events=len(ix),
                             eeg_voltage_rmse_uV=float(np.sqrt(arrays[waves][ix].mean())),
                             hbo_rmse_native=float(np.sqrt(hb[..., 0].mean())),
                             hbr_rmse_native=float(np.sqrt(hb[..., 1].mean())),
                             hb_unit="relative Hb" if task == TASKS[0] else "µM",
                             alpha_nmse_own_fit_anchor_variance=float(alpha_mse),
                             alpha_pearson=float(correlation), alpha_correlation_defined=bool(np.isfinite(correlation))))
    return pd.DataFrame(rows)


def vocabulary(training_ids, training_meta, scored_ids, scored_meta, limits):
    rows = []
    for task in TASKS:
        fit = training_meta.task.eq(task).to_numpy()
        held = scored_meta.task.eq(task).to_numpy()
        people = pd.factorize(training_meta.subject.iloc[fit.nonzero()[0]], sort=True)[0]
        if not fit.any() or not held.any():
            raise ValueError("each task requires distinct fit and scored code coverage")
        for i, (size, stream) in enumerate(zip(SIZES, decision.a5.STREAMS, strict=True)):
            base = training_ids[fit, i].ravel().astype(np.int64)
            labels = scored_ids[held, i].ravel().astype(np.int64)
            counts = np.bincount(labels, minlength=size)
            probability = counts[counts > 0] / counts.sum()
            support = supported_ids(base, np.repeat(people, 60), size, limits)
            rows.append(dict(task=task, stream=stream, patches=len(labels), unique_ids=len(probability),
                             fit_people=len(set(people)), emission_fraction=len(probability) / size,
                             normalized_perplexity=float(np.exp(-(probability * np.log(probability)).sum()) / size),
                             supported_coverage=float(support[labels].mean())))
    return pd.DataFrame(rows)


def measured_panel(ledger, split):
    owner = FIXED.PANEL_DIR / "panel.json"
    receipt = read(owner)
    archive = FIXED.PANEL_DIR / f"{split}.npz"
    if receipt["status"] != "completed" or receipt["identity"] != FIXED.panel_identity():
        raise ValueError("measurement cache differs from the corrected D1 roster")
    split_rows = np.flatnonzero(ledger.split.eq(split))
    rows = panel_rows(ledger, split)
    offsets = pd.Index(split_rows).get_indexer(rows)
    with np.load(archive, allow_pickle=False) as panel:
        np.testing.assert_array_equal(panel["events"], ledger.id.iloc[split_rows])
        eeg, hb, scales = [torch.from_numpy(panel[key][offsets]) for key in ("eeg", "hb", "scale")]
    if (eeg.shape != (len(rows), 4, 15, 400) or hb.shape != (len(rows), 4, 15, 40)
            or scales.shape != (len(rows), 2, 4) or (scales <= 0).any()
            or any(not x.isfinite().all() for x in (eeg, hb, scales))):
        raise ValueError("complete finite four-site two-color measurement support required")
    show = torch.zeros(eeg.shape[:-1], dtype=torch.bool)
    observed_hb = FIXED.observed_view(hb, show, 1, torch.ones(4))
    return rows, (eeg, observed_hb), scales, {"owner_sha256": file_sha256(owner), "archive_sha256": file_sha256(archive)}


def fit_event_mask(meta, membership):
    return np.asarray([row.subject in membership[row.task]["fit"] for row in meta.itertuples()], dtype=bool)


def emit(cfg, parent, arm, fold, split, device, *, folder=None, loader=load_adapted):
    if split == "validation" and fold != "all":
        raise ValueError("public development emission requires the full training fit")
    folder = output_folder(parent, arm, fold) if folder is None else folder
    panel = decision.load_panel(parent, "candidate")
    ledger, baseline, _, _, origin = panel
    receipt = folder / f"{split}.json"
    archive = folder / f"{split}.npz"
    with owner_lock(folder, f"emit_{split}"):
        base, model, done = loader(parent, arm, fold, panel, folder)
        if receipt.is_file():
            checked, _ = restored_archive(folder, split)
            if checked["tokenizer_sha256"] != done["weights_sha256"] or checked["origin"] != origin:
                raise ValueError("this local ID release was made by another fitted encoder")
            return
        rows, part, scales, data_source = measured_panel(ledger, split)
        meta = ledger.iloc[rows].reset_index(drop=True)
        gains = read(FIXED.PANEL_DIR / "panel.json")["gains"]
        for task in TASKS:
            indices = np.flatnonzero(meta.task.eq(task))
            scales[indices, 1] = hb_native_scale(scales[indices, 1], gains[task])
        data_source["native_hb_inverted_task_gains"] = {task: gains[task] for task in TASKS}
        result = audit_events(base.to(device), model.to(device), part, baseline[rows], scales, cfg, device)
        scores = task_wave_scores(meta, result, done["denominators"], arm)
        new_ids = result["ids"]
        replay_min = np.mean(result.pop("parent_replay") == baseline[rows, :2], axis=(0, 2, 3))
        if (replay_min < cfg["identity"]["baseline_eeg_replay_minimum"]).any():
            raise ValueError(f"corrected D1 hard-grid baseline replay drift: {replay_min}")
        np.testing.assert_array_equal(new_ids[:, 2:], baseline[rows, 2:])
        membership = done["identity"]["splits"]
        if split == "train":
            fit = fit_event_mask(meta, membership)
            train_base, train_local, fit_meta = baseline[rows][fit], new_ids[fit], meta.iloc[fit]
        else:
            train_receipt, train_arrays = restored_archive(folder, "train")
            if train_receipt["tokenizer_sha256"] != done["weights_sha256"] or train_receipt["origin"] != origin:
                raise ValueError("development code coverage requires matching fit-person emission")
            train_rows = panel_rows(ledger, "train")
            fit_meta, train_base, train_local = ledger.iloc[train_rows], baseline[train_rows], train_arrays["ids"]
            fit = np.zeros(len(meta), dtype=bool)
        scored = np.ones(len(meta), dtype=bool) if fold == "all" else ~fit
        scores["scope"] = [
            ("fit_train" if row.subject in membership[row.task]["fit"] else "held_train") if split == "train" else split
            for row in scores.itertuples()
        ]
        decision.full.csv_atomic(scores, folder / f"{split}_event_people.csv")
        usage = pd.concat([
            vocabulary(trained, fit_meta, observed[scored], meta.iloc[scored], cfg["identity"]).assign(arm=name)
            for name, trained, observed in (("frozen_D1", train_base, baseline[rows]), (arm, train_local, new_ids))
        ], ignore_index=True)
        decision.full.csv_atomic(usage, folder / f"{split}_vocabulary.csv")
        counts = {}
        for task, points in meta.groupby("task", sort=True).indices.items():
            counts[task] = dict(events=len(points), people=meta.subject.iloc[points].nunique(),
                                hard_id_retention=(new_ids[points] == baseline[rows][points]).mean((0, 2, 3)).tolist())
        save_npz_atomic(archive, events=meta.id.to_numpy(dtype=str), **result)
        decision.full.json_atomic(receipt, dict(status="completed", split=split, parent=parent, origin=origin, arm=arm, fold=fold,
                                 tokenizer_sha256=done["weights_sha256"], hard_ids_sha256=decision.a5.digest(new_ids),
                                 archive_sha256=file_sha256(archive), dictionaries=origin["dictionaries"],
                                 selected_step=done["selected_step"], selection_sha256=done["selection_sha256"],
                                 Hb_model_state_sha256=origin["Hb_model_state_sha256"], data_source=data_source,
                                 hard_id_parent_replay=replay_min.tolist(), counts=counts, Hb_colors_exact=True,
                                 event_people_sha256=file_sha256(folder / f"{split}_event_people.csv"),
                                 vocabulary_sha256=file_sha256(folder / f"{split}_vocabulary.csv")))
        print(f"{parent} fold={fold} {arm} {split} emitted {len(meta)} exact four-stream events", flush=True)


def audit_anchors(cfg, parent, arm, fold, split):
    if split == "validation" and fold != "all":
        raise ValueError("public development anchor audit requires the full training fit")
    if split == "train" and fold == "all":
        raise ValueError("training component audit is held-person only")
    folder = output_folder(parent, arm, fold)
    panel = decision.load_panel(parent, "candidate")
    with owner_lock(folder, f"anchors_{split}"):
        base, model, done = load_adapted(parent, arm, fold, panel, folder)
        anchor_cfg, _ = joint.anchors.config(joint.anchors.CONFIG)
        parts, plan = joint.anchors.anchors(dict(anchor_cfg, tasks=list(TASKS)), split)
        audit = []
        for task, part in parts.items():
            if fold != "all":
                selected = anchor_partitions(parts, done["identity"]["splits"])[task]["held"]
            else:
                selected = np.arange(len(part["events"]))
            if not len(selected):
                raise ValueError("held waveform audit lost all G0 anchors for a task")
            ix = joint.flat_sites(selected)
            chosen = dict(events=part["events"].iloc[selected].reset_index(drop=True),
                          scale=part["scale"][ix], wave={key: v[ix] for key, v in part["wave"].items()})
            # Reuse the existing S/O anchor metric. Its denominators are the inherited G0 fields.
            for name, variant in (("frozen_D1", base), (arm, model)):
                audit.append(prior.score_anchors(name, variant, chosen, dict(training=dict(score_batch=32))))
        waveform = pd.concat(audit, ignore_index=True)
        by_person = waveform.groupby(["task", "dataset", "subject", "arm", "component"], as_index=False).agg(
            nmse=("nmse", "mean"), correlation=("correlation", "mean"), rmse_uV=("rmse_uv", "mean"),
            site_crops=("nmse", "size"), correlation_scored=("correlation", "count"))
        decision.full.csv_atomic(by_person, folder / f"{split}_components_people.csv")
        score = by_person.groupby(["task", "arm", "component"])[["nmse", "correlation"]].mean()
        thresholds = cfg["guardrails"]
        guards = {}
        has_vocabulary = (folder / f"{split}_vocabulary.csv").is_file()
        if has_vocabulary:
            usage = pd.read_csv(folder / f"{split}_vocabulary.csv")
        for task in TASKS:
            reference, candidate = score.loc[task, "frozen_D1"], score.loc[task, arm]
            relative = candidate.nmse / reference.nmse - 1
            macro = float(candidate.nmse.mean() / reference.nmse.mean() - 1)
            corr = candidate.correlation - reference.correlation
            if has_vocabulary:
                support = usage.loc[usage.task.eq(task)].pivot(index="stream", columns="arm", values="supported_coverage")
                ratio = support[arm] / support["frozen_D1"].replace(0, np.nan)
                coverage_available = bool(np.isfinite(ratio).all())
                coverage_pass = coverage_available and ratio.min() >= thresholds["min_supported_coverage_ratio"]
                ratios = {key: (float(value) if np.isfinite(value) else None) for key, value in ratio.items()}
            else:
                coverage_pass, ratios = False, {}
            guards[task] = dict(nmse_relative_change=relative.to_dict(), macro_nmse_relative_change=macro,
                                correlation_change=corr.to_dict(), coverage_ratio=ratios,
                                pass_all=bool(macro <= thresholds["macro_nmse_relative_increase_max"]
                                              and relative.max() <= thresholds["component_nmse_relative_increase_max"]
                                              and corr.min() >= -thresholds["component_correlation_drop_max"]
                                              and coverage_pass))
        decision.full.json_atomic(folder / f"{split}_components.json",
                   dict(status="completed", scope=split, g0_plan=plan, tokenizer_sha256=done["weights_sha256"],
                        interpretation="The inherited G0 component variance is the scoring coordinate.",
                        csv_sha256=file_sha256(folder / f"{split}_components_people.csv"),
                        exclusions={task: part["excluded"] for task, part in parts.items()}, guardrails=guards))
        print(f"{parent} fold={fold} {arm} {split} audited {len(by_person)} person-arm-component rows", flush=True)


def assess(parent, split):
    """Pair the directly decoded physiological end points over the exact retained people."""
    folds = ("0", "1", "2") if split == "train" else ("all",)
    scope = "held_train" if split == "train" else "validation"
    folder = OUT / "assessment" / parent / scope
    metrics = ("alpha_nmse_own_fit_anchor_variance", "eeg_voltage_rmse_uV", "hbo_rmse_native", "hbr_rmse_native")
    dev_or_held, receipts = [], {}
    with owner_lock(folder):
        for fold in folds:
            paired, artifact = [], {}
            for arm in ARMS:
                run = output_folder(parent, arm, fold)
                _, fit = selected_delta(parent, run)
                release = read(run / f"{split}.json")
                geo = read(run / f"{split}_components.json")
                csv = run / f"{split}_event_people.csv"
                if (any(record["status"] != "completed" for record in (fit, release, geo))
                        or fit["weights_sha256"] != release["tokenizer_sha256"]
                        or fit["weights_sha256"] != geo["tokenizer_sha256"]
                        or release["event_people_sha256"] != file_sha256(csv)):
                    raise ValueError("paired evaluation requires the completed matching tokenizer audit")
                artifact[arm] = dict(
                    fit_receipt_sha256=file_sha256(run / "done.json"),
                    evaluation_receipt_sha256=file_sha256(run / f"{split}.json"),
                    direct_data_receipt=release["archive_sha256"], guardrails=geo["guardrails"],
                    draws=fit["draws_sha256"], g0_plan=fit["g0_plan"], membership=fit["identity"]["splits"],
                    terminal_drift=fit["relative_projection_l2"], chosen_step=fit["selected_step"],
                    selection_sha256=fit["selection_sha256"], source_model=fit["identity"]["parent"],
                    denominators=fit["denominators"],
                    assignment_retention=release["counts"],
                )
                paired.append(pd.read_csv(csv).query("scope == @scope").reset_index(drop=True))
            left, right = [artifact[arm] for arm in ARMS]
            for field in ("draws", "g0_plan", "membership", "source_model", "chosen_step", "selection_sha256", "denominators"):
                if left[field] != right[field]:
                    raise ValueError(f"paired local assignments have different {field}")
            base = [frame.loc[frame.arm.eq("frozen_D1")].reset_index(drop=True) for frame in paired]
            pd.testing.assert_frame_equal(base[0], base[1])
            dev_or_held.extend([paired[0].assign(fold=fold),
                                paired[1].loc[paired[1].arm.eq("alpha")].assign(fold=fold)])
            receipts[fold] = artifact
        rows = pd.concat(dev_or_held, ignore_index=True)
        keys = ["task", "dataset", "subject"]
        if rows.duplicated(keys + ["arm"]).any() or rows.groupby(keys).events.nunique().ne(1).any():
            raise ValueError("local comparison requires exact paired people and counts")
        means = {}
        for task, group in rows.groupby("task", sort=True):
            values = group.pivot(index=keys, columns="arm", values=list(metrics))
            if values.isna().any().any() or set(values.columns.get_level_values("arm")) != {*ARMS, "frozen_D1"}:
                raise ValueError("local comparison lost a paired benchmark")
            outcomes = {}
            for ref in ("frozen_D1", "waveform"):
                direction = values[metrics[0]]["alpha"] < values[metrics[0]][ref]
                compare = paired_subject_bootstrap(group.loc[group.arm.eq("alpha")].to_dict("records"),
                                                    group.loc[group.arm.eq(ref)].to_dict("records"),
                                                    value=metrics[0], seed=1319)
                outcomes[ref] = dict(people_improved=int(direction.sum()), **compare)
            means[task] = dict(people=len(values), means=group.groupby("arm")[list(metrics)].mean().to_dict("index"),
                               alpha_vs_reference=outcomes)
        decision.full.csv_atomic(rows, folder / "people.csv")
        decision.full.json_atomic(folder / "summary.json",
                                  dict(status="completed", scope=scope, parent=parent, folds=receipts, results=means,
                                       csv_sha256=file_sha256(folder / "people.csv")))
        print(json.dumps(means, indent=2))


def synthetic(cfg):
    from src.tokenizers.dual_component_tokenizer import GlobalLatentComponentTokenizer

    torch.manual_seed(61)
    net = GlobalLatentComponentTokenizer(dict(input_dim=400, patches=15, width=12, latent_dim=6, heads=3,
                                               encoder_layers=1, decoder_layers=1), codebook_size=8).eval()
    for branch in net.branches.values():
        branch["quantizer"].initialized.fill_(True)
    model = torch.nn.Module()
    model.nets = torch.nn.ModuleList([net])
    frozen = fixed_state(model)
    projections = configure_projection(model)
    raw = torch.randn(12, 15, 400)
    part = {"events": pd.DataFrame({"subject": ["a", "a", "b"]}), "scale": torch.ones(12),
            "wave": {"x": raw, "s": 0.3 * raw}}
    ix = np.arange(3)
    variance = calibration(part, ix, cfg["attribute"])
    wave, scales = batch(part, ix, variance, torch.device("cpu"))
    hard, terms = loss_terms(net, wave, scales, variance, cfg)
    verify_hard(net, hard)
    grads = torch.autograd.grad(terms["alpha_nmse"], list(projections.values()))
    assert all(torch.isfinite(g).all() and g.norm() > 0 for g in grads)
    with torch.no_grad():
        for parameter, gradient in zip(projections.values(), grads, strict=True):
            parameter.sub_(0.001 * gradient)
    assert fixed_state(model) == frozen
    with torch.inference_mode():
        ids = hard_emit(net, wave["x"])
        repeated = hard_emit(net, wave["x"])
        assert all(torch.equal(ids[name], repeated[name]) for name in joint.BRANCHES)
    print("synthetic hard lookup equivalence, straight-through gradients, frozen-state and exact integer replay passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("dry-run", "train", "select-step", "emit", "audit-anchors", "assess"))
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--parent", choices=PARENTS, default="original")
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--fold", choices=FOLDS, default="0")
    parser.add_argument("--split", choices=FIXED.SPLITS, default="train")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    cfg = contract(args.config)
    if args.threads < 1 or (args.stage not in ("dry-run", "assess", "select-step") and args.arm is None):
        parser.error("measured work requires an arm and positive thread count")
    if args.pilot and args.stage != "train":
        parser.error("pilot applies only to training")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.mha.set_fastpath_enabled(False)
    device = torch.device(args.device)
    if args.stage == "dry-run":
        synthetic(cfg)
    elif args.stage == "train":
        fit(args.config, cfg, args.parent, args.arm, args.fold, device, args.pilot)
    elif args.stage == "select-step":
        choose_step(cfg, args.config)
    elif args.stage == "emit":
        emit(cfg, args.parent, args.arm, args.fold, args.split, device)
    elif args.stage == "audit-anchors":
        audit_anchors(cfg, args.parent, args.arm, args.fold, args.split)
    else:
        assess(args.parent, args.split)


if __name__ == "__main__":
    main()
