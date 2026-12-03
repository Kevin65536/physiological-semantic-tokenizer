"""Score the joint-alpha arms on matched hard IDs, voltage, and held-person tasks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path
import resource
import time

import numpy as np
import pandas as pd
import torch
import yaml

import evaluate_four_stream_readout_capacity as readout
import score_four_stream_eeg_hard_attributes as prior
import train_four_stream_joint_alpha as joint
from run_dual_component_tokenizer import owner_lock
from src.foundation.typed_span import observed_view
from src.utils.io import file_sha256, save_npz_atomic, write_json


ARMS = (joint.REFERENCE, *joint.ARMS)
ROOT = joint.ROOT
READOUT_CONFIG = joint.CONFIG.with_name("four_stream_readout_capacity_v2.yaml")
PHYSICAL = ("absolute_db_bias", "absolute_nmse", "within_window_nmse", "within_window_pearson",
            "across_window_nmse", "across_window_pearson")


@torch.inference_mode()
def event_codes(net, wave, batch_size, expected=None, decode=False):
    ids, vectors, voltage, agreement = [], [], [], []
    for lo in range(0, len(wave), batch_size):
        x = wave[lo:lo+batch_size]
        latent = net.encode_continuous(x.flatten(0, 1))
        hard = {name: net.branches[name]["quantizer"](v).hard_ids for name, v in latent.items()}
        replay = torch.stack(tuple(hard.values()), dim=1).reshape(len(x), 4, 2, 15).transpose(1, 2)
        if expected is not None:
            known = torch.from_numpy(expected[lo:lo+len(x)].astype(np.int64))
            agreement.append((replay == known).numpy())
            hard = {name: known[:, j].flatten(0, 1) for j, name in enumerate(joint.BRANCHES)}
            replay = known
        z = [net.branches[name]["quantizer"].get_embedding(v).reshape(len(x), 4, 15, -1)
             for name, v in hard.items()]
        ids.append(replay.numpy().astype(np.uint16))
        vectors.append(torch.stack(z, dim=1).numpy())
        if decode:
            d = net.decode_ids(hard)
            voltage.append(torch.stack([d[name].reshape_as(x) for name in joint.COMPONENTS], dim=1).numpy())
    match = np.concatenate(agreement).mean(axis=(0, 2, 3)).tolist() if agreement else None
    return np.concatenate(ids), np.concatenate(vectors), np.concatenate(voltage) if decode else None, match


def training_scale(y, people):
    within = y - y.mean(axis=2, keepdims=True)
    window = y.mean(2)
    across = np.concatenate([window[people == p] - window[people == p].mean(0) for p in np.unique(people)])
    variances = dict(absolute=y.var((0, 2)), within=within.var((0, 2)), across=across.var(0))
    if any(not np.isfinite(v).all() or (v <= 1e-6).any() for v in variances.values()):
        raise ValueError("nonpositive training attribute scale")
    return variances


def corr(a, b):
    denom = np.sqrt(np.sum(a*a) * np.sum(b*b))
    return float(np.sum(a*b) / denom) if denom > 1e-12 else np.nan


def measurements(y, p, scales):
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    within_y, within_p = [z - z.mean(2, keepdims=True) for z in (y, p)]
    across_y, across_p = [z.mean(2) - z.mean((0, 2)) for z in (y, p)]
    within_y, within_p = [z / np.sqrt(scales["within"])[None, :, None] for z in (within_y, within_p)]
    across_y, across_p = [z / np.sqrt(scales["across"])[None, :] for z in (across_y, across_p)]
    return dict(absolute_db_bias=float((p-y).mean()),
                absolute_nmse=float(((p-y)**2 / scales["absolute"][None, :, None]).mean()),
                within_window_nmse=float(np.mean((within_y-within_p)**2)),
                within_window_pearson=corr(within_y, within_p),
                within_window_sd_ratio=float(np.sqrt(np.mean(within_p**2) / np.mean(within_y**2))),
                across_window_nmse=float(np.mean((across_y-across_p)**2)),
                across_window_pearson=corr(across_y, across_p))


def affine_prediction(y, p, train, dev):
    y_mu, p_mu = (z[train].mean((0, 2), keepdims=True) for z in (y, p))
    y0, p0 = y[train] - y_mu, p[train] - p_mu
    slope = (np.mean(y0*p0, axis=(0, 2), keepdims=True)
             / np.maximum(np.mean(p0*p0, axis=(0, 2), keepdims=True), 1e-8)).clip(0.)
    return (p[dev] - p_mu) * slope + y_mu


def hard_id_alpha(y, values, train, dev):
    x = values.transpose(0, 2, 3, 1, 4).reshape(*y.shape, -1)
    x_mu = x[train].mean((0, 2), keepdims=True)
    y_mu = y[train].mean((0, 2), keepdims=True)
    z = (x[train] - x_mu).reshape(-1, x.shape[-1]).astype(np.float64)
    t = (y[train] - y_mu).ravel().astype(np.float64)
    gram = z.T @ z
    weight = np.linalg.solve(gram + np.eye(x.shape[-1]) * max(gram.trace()/len(gram) * .01, 1e-8), z.T @ t)
    return (x[dev] - x_mu) @ weight + y_mu


def score_alpha(meta, y, predictions, scales):
    rows = []
    for person, indices in meta.groupby("subject", sort=True).indices.items():
        for name, p in predictions.items():
            rows.append(dict(subject=person, method=name, events=len(indices), status="scored",
                             **measurements(y[indices], p[indices], scales)))
    result = pd.DataFrame(rows)
    if not np.isfinite(result[list(PHYSICAL)].to_numpy()).all():
        result.loc[~np.isfinite(result[list(PHYSICAL)]).all(axis=1), "status"] = "degenerate_correlation"
    return result


def task_fit(meta, values, tag, settings):
    predictions, tuning = [], []
    scores_by_mod = []
    dev = np.flatnonzero(meta.split.eq("validation"))
    labels = readout.previous.TASKS[meta.task.iloc[0]]
    columns = ["score_" + label for label in labels]
    eeg, hb = np.split(values, 2, axis=1)
    for key, z in (("fusion", values), ("eeg", eeg), ("hb", hb)):
        pred, tuning_rows = readout.fit_family(meta, z, f"{tag}_{key}", settings)
        predictions.extend(pred)
        tuning.extend(tuning_rows)
        if key != "fusion":
            scores_by_mod.append(pred[0][columns].to_numpy())
    late = np.mean(scores_by_mod, axis=0)
    predictions.append(readout.emit_rows(meta, dev, late, labels, f"{tag}_late", "people", np.nan))
    return predictions, tuning


def waveform_guards(wave, vocab, limits, arms=joint.ARMS):
    averages = wave.groupby(["arm", "subject", "component"])[["nmse", "correlation"]].mean()
    averages = averages.groupby(["arm", "component"]).mean()
    coverage = vocab.loc[vocab.split.eq("validation")].set_index(["arm", "stream"])
    base = averages.loc["parent"]
    if not np.isfinite(averages.to_numpy()).all() or (base.nmse <= 0).any():
        raise ValueError("incomplete waveform guard denominator")
    output = {}
    for arm in arms:
        cand = averages.loc[arm]
        macro = float(cand.nmse.mean() / base.nmse.mean() - 1)
        component = cand.nmse / base.nmse - 1
        corr_drop = cand.correlation - base.correlation
        candidate_vocab = coverage.loc[arm]
        ratio = candidate_vocab.supported_coverage / coverage.loc["parent"].supported_coverage
        if not np.isfinite(ratio.to_numpy()).all():
            raise ValueError("incomplete supported vocabulary denominator")
        output[arm] = dict(macro_nmse_relative_change=macro, component_nmse_relative_change=component.to_dict(),
                           component_correlation_change=corr_drop.to_dict(), supported_coverage_ratio=ratio.to_dict(),
                           passed=bool(macro <= limits["macro_nmse_relative_increase_max"]
                                       and component.max() <= limits["component_nmse_relative_increase_max"]
                                       and corr_drop.min() >= -limits["component_correlation_drop_max"]
                                       and ratio.min() >= limits["minimum_train_supported_development_coverage_ratio"]
                                       and candidate_vocab.normalized_perplexity.min() > 0))
    return output


def physical_pairs(attributes, spec, candidate="alpha",
                   references=("waveform", "parent", "parent_affine", "waveform_affine")):
    endpoints = attributes.pivot(index="subject", columns="method", values=list(PHYSICAL))
    rows = []
    for ref in references:
        left, right = [endpoints.xs(k, level="method", axis=1) for k in (ref, candidate)]
        # Positive values favor the alpha arm. Bias stays in signed dB in the individual score table.
        benefit = left.abs() - right.abs()
        for key in ("within_window_pearson", "across_window_pearson"):
            benefit[key] = right[key] - left[key]
        rows.append(benefit.assign(reference=ref).reset_index())
    per_person = pd.concat(rows, ignore_index=True)
    summary = {}
    for ref, block in per_person.groupby("reference"):
        gains = block.within_window_nmse
        count = int(gains.gt(0).sum())
        summary[ref] = dict(paired_people=len(block), primary_nmse_gain=float(gains.mean()), positive_people=count,
                            passed=bool(gains.notna().all() and gains.mean() >= spec["smallest_practical_nmse_gain"]
                                        and count / len(gains) >= spec["minimum_positive_people_fraction"]))
    return per_person, summary


def render_cases(folder, meta, y, predictions, raw, waves, units, spec, seed, *, arms=ARMS, suffix=""):
    import matplotlib.pyplot as plt

    baseline = predictions["parent"+suffix] - y
    within = baseline - baseline.mean(2, keepdims=True)
    standardized = within**2 / spec["within"][None, :, None]
    hardest = int(standardized.mean((1, 2)).argmax())
    fixed = 0
    rng = np.random.default_rng(seed)
    random = int(rng.choice(np.setdiff1d(np.arange(len(y)), [fixed, hardest])))
    picks = [fixed, random, hardest]
    colors = {"parent": "#666666", "waveform": "#177a84", "alpha": "#b64a2e", "code_alpha": "#5941a9"}
    labels = {"parent": "Parent", "waveform": "Waveform only", "alpha": "Decoder α", "code_alpha": "Code α"}
    figure, axes = plt.subplots(3, 2, figsize=(11, 8.5), layout="constrained")
    rows = []
    for row, (kind, i) in enumerate(zip(("Fixed", "Random", "Difficult"), picks, strict=True)):
        site = int(standardized[i].mean(1).argmax())
        slot = int(standardized[i, site].argmax())
        label = joint.fixed.expanded.CFG["sites"][meta.task.iloc[0]][0][site]
        ax_a, ax_v = axes[row]
        ax_a.plot(-4+2*np.arange(15), y[i, site], color="black", lw=1.7, label="Measured")
        ax_v.plot(-5+2*slot+np.arange(400)/200, raw[i, site, slot]*units[i, site],
                  color="black", lw=1.4, label="Measured")
        for arm in arms:
            name = labels[arm] if suffix else arm
            ax_a.plot(-4+2*np.arange(15), predictions[arm+suffix][i, site], color=colors[arm], label=name)
            ax_v.plot(-5+2*slot+np.arange(400)/200, waves[arm][i, 0, site, slot]*units[i, site],
                      color=colors[arm], label=name, alpha=.82)
        ax_a.axvspan(-5+2*slot, -3+2*slot, color="black", alpha=.07)
        ax_a.set(title=f"{kind} · {meta.subject.iloc[i]} · {label}", ylabel="Alpha log energy (dB re 1 µV²)")
        ax_v.set(title=f"Measured and summed hard-code voltage · slot {slot+1}", ylabel="EEG (µV)")
        rows.append(dict(type=kind.lower(), id=meta.id.iloc[i], subject=meta.subject.iloc[i], site=label,
                         slot=slot, parent_within_window_nmse=float(standardized[i].mean())))
    for ax in axes[-1]:
        ax.set_xlabel("Seconds from recorded event anchor")
    axes[0, 0].legend(loc="best", fontsize=8, ncol=2)
    if suffix:
        figure.suptitle("Alpha from independent local ridge fit · voltage from the matched hard decoder")
    figure.savefig(folder / "cases.png", dpi=190)
    plt.close(figure)
    pd.DataFrame(rows).to_csv(folder / "case_index.csv", index=False)
    save_npz_atomic(folder / "case_voltage.npz", ids=meta.id.iloc[picks].to_numpy(dtype=str),
                    observed_uv=raw[picks]*units[picks, :, None, None],
                    component_order=np.asarray(joint.COMPONENTS),
                    **{name: value[picks]*units[picks, None, :, None, None] for name, value in waves.items()})


def load_completed(cfg, root, path):
    parent, lineage, exported_ids = joint.load_parent(cfg)
    sources = {}
    reference_draws = None
    for arm in joint.ARMS:
        folder = root / arm
        done = joint.fixed.base.read(folder / "done.json")
        sig = done["identity"]
        if (done["status"] != "completed" or done["steps"] != cfg["training"]["steps"]
                or done["weights_sha256"] != file_sha256(folder / "weights.pt")
                or not joint.same_fit_identity(sig, dict(joint.signature(path, sig["fit_source"],
                                                  sig["torch_threads"], parent=lineage), arm=arm), cfg)):
            raise ValueError(f"incomplete or changed fit {arm}")
        draws = pd.read_csv(folder / "draws.csv.gz")
        if reference_draws is not None and not draws.equals(reference_draws):
            raise ValueError("joint-alpha fits saw different draws")
        reference_draws = draws
        sources[arm] = dict(identity=sig, weights_sha256=done["weights_sha256"],
                            changed_parameter_tensors=len(done["changed_tensors"]),
                            trainable_scalars=done["trainable_scalars"], ema_counts=done["dictionary_updates"],
                            seconds=done["seconds"], last_process_cpu_seconds=done["last_process_cpu_seconds"])
    return parent, sources, lineage, exported_ids


def score(path, task, threads, *, comparison=None):
    if comparison is None:
        cfg, root = joint.contract(path)
        arm_roots = {arm: root / arm for arm in joint.ARMS}
        candidate, suffix = "alpha", ""
        primary = ("parent", "waveform")
        references = ("waveform", "parent", "parent_affine", "waveform_affine")
    else:
        cfg, root = comparison["design"]
        arm_roots = comparison["arms"]
        candidate, suffix = "code_alpha", "_full_id_probe"
        primary = ("parent_full_id_probe", "waveform_full_id_probe")
        references = (*primary, "alpha_full_id_probe", "parent_affine", "waveform_affine",
                      "alpha_affine", "flat_train_mean")
    arms = ("parent", *arm_roots)
    folder = root / "evaluation" / task
    tr, spec = cfg["training"], cfg["attribute"]
    started, cpu_started = time.monotonic(), time.process_time()
    torch.set_num_threads(threads)
    with owner_lock(folder):
        if comparison is None:
            model, sources, lineage, exported_ids = load_completed(cfg, root, path)
        else:
            model, lineage, exported_ids = joint.load_parent(cfg)
            sources = comparison["sources"]
        identity = dict(parent=lineage, fits=sources, task=task,
                        score_source=file_sha256(__file__), torch_threads=threads)
        terminal = folder / "summary.json"
        if terminal.is_file():
            old = joint.fixed.base.read(terminal)["identity"]
            if (not joint.same_source_hash(old["score_source"], __file__, cfg)
                    or dict(old, score_source=identity["score_source"]) != identity):
                raise ValueError("evaluation identity changed")
            return
        fixed = joint.fixed
        panel = fixed.load_panel()
        task_indices = np.flatnonzero(panel["m"].task.eq(task))
        meta = panel["m"].iloc[task_indices].reset_index(drop=True)
        train = np.flatnonzero(meta.split.eq("train"))
        dev = np.flatnonzero(meta.split.eq("validation"))
        if set(meta.subject.iloc[train]) & set(meta.subject.iloc[dev]):
            raise ValueError("task training and evaluation overlap")
        exact = (fixed.reference_ids(json.dumps(lineage, sort_keys=True), panel)
                 if exported_ids is None else exported_ids)[task_indices]
        hidden = torch.zeros((len(meta), 4, 15), dtype=torch.bool)
        eeg, hb = [observed_view(raw[task_indices], hidden, m, panel["gain"]) for m, raw in enumerate(panel["raw"])]
        scales = panel["scale"][task_indices]
        native_eeg, native_hb = (scales[:, m, :, None, None]*w for m, w in enumerate((eeg, hb)))
        raw = torch.stack(readout.previous.raw_features(native_eeg, native_hb), dim=1).numpy()
        measured = joint.alpha_db(eeg, scales[:, 0], spec).numpy()
        variance = training_scale(measured[train], meta.subject.to_numpy()[train])
        hb_ids, hb_values, _, hb_match = event_codes(model.nets[1], hb, tr["score_events_per_batch"], expected=exact[:, 2:])
        cap = yaml.safe_load(READOUT_CONFIG.read_text())
        replay_minimum = cap.get("id_replay_min_agreement", readout.previous.CFG["id_replay_min_agreement"])
        if min(hb_match) < replay_minimum:
            raise ValueError("frozen two-color Hb replay exceeds historical encoder drift tolerance")
        # Source weights are shared by every arm. Verify both chromophores in each unchanged Hb branch.
        with torch.inference_mode():
            shape = (4, 15, 40)
            hb_check = model.nets[1].decode_ids({b: torch.as_tensor(hb_ids[0, j].astype(np.int64))
                                                for j, b in enumerate(joint.BRANCHES)})
            if any(hb_check[name].shape != shape for name in joint.COMPONENTS):
                raise ValueError("Hb branch lost paired HbO/HbR samples")
        score_cfg = dict(cap["readout"])
        aliases, tuning = task_fit(meta, raw, "raw", score_cfg)
        raw_ref_path = ROOT / cap["output"] / task / "predictions.csv.gz"
        old = pd.read_csv(raw_ref_path)
        retained_references = ("raw_ordered", "id__selected") if exported_ids is None else ("raw_ordered",)
        old = old.loc[old.scope.eq("people") & old.method.isin(retained_references)].copy()
        if set(old.method) != set(retained_references):
            raise ValueError("missing retained ordered task reference")
        for name, g in old.groupby("method"):
            np.testing.assert_array_equal(np.sort(g.id), np.sort(meta.id.iloc[dev]))
        old["method"] = "retained_" + old["method"]
        aliases.append(old)
        acfg, _ = joint.anchors.config(joint.anchors.CONFIG)
        validity, anchor_id = joint.anchors.anchors(dict(acfg, tasks=[task]), "validation")
        validity = validity[task]
        predictions, retention, wave_rows, code_rows, cases, ids_by_arm, matches = {}, {}, [], [], {}, {}, {}
        for arm in arms:
            if arm != "parent":
                weights = torch.load(arm_roots[arm] / "weights.pt", map_location="cpu", weights_only=True)
                joint.apply_state(model, weights)
            eeg_ids, eeg_values, decoded, exact_match = event_codes(model.nets[0], eeg, tr["score_events_per_batch"],
                                                                    expected=exact[:, :2] if arm == "parent" else None,
                                                                    decode=True)
            if exact_match is not None and min(exact_match) < replay_minimum:
                raise ValueError("parent EEG replay exceeds historical encoder drift tolerance")
            ids = np.concatenate([eeg_ids, hb_ids], axis=1)
            ids_by_arm[arm], matches[arm] = ids, exact_match
            code_rows.append(prior.health(ids, meta, cfg["shape"]["vocabularies"], spec["support"]).assign(arm=arm))
            combined = np.concatenate((eeg_values, hb_values), axis=1)
            results, choices = task_fit(meta, combined, arm, score_cfg)
            aliases.extend(results)
            tuning.extend(choices)
            if arm == "parent" and exported_ids is not None:
                selected, selection = readout.fit_family(meta, combined, "independent_parent_id", score_cfg, curve=True)
                aliases.extend(p for p in selected if p.method.iloc[0] == "independent_parent_id__selected")
                tuning.extend(selection)
            alpha = joint.alpha_db(torch.from_numpy(decoded[:, 0]), scales[:, 0], spec).numpy()
            predictions[arm] = alpha[dev]
            predictions[arm+"_affine"] = affine_prediction(measured, alpha, train, dev)
            predictions[arm+"_full_id_probe"] = hard_id_alpha(measured, eeg_values, train, dev)
            cases[arm] = decoded[dev]
            wave_rows.append(prior.score_anchors(arm, model, validity,
                                               dict(training=dict(score_batch=4*tr["score_events_per_batch"]))))
            retention[arm] = float((ids[dev, :2] == ids_by_arm["parent"][dev, :2]).mean())
            print(f"{task} scored {arm} through {time.monotonic()-started:.1f}s", flush=True)
        scores = score_alpha(meta.iloc[dev], measured[dev], predictions, variance)
        # This post-fit diagnostic compares with a constant in every window using only training means.
        predictions["flat_train_mean"] = np.broadcast_to(measured[train].mean((0, 2))[None, :, None],
                                                         measured[dev].shape)
        scores = pd.concat([scores, score_alpha(meta.iloc[dev], measured[dev],
                                               {"flat_train_mean": predictions["flat_train_mean"]}, variance)],
                           ignore_index=True)
        wave = pd.concat(wave_rows, ignore_index=True)
        wave_people = wave.groupby(["dataset", "subject", "arm", "component"], as_index=False).agg(
            nmse=("nmse", "mean"), correlation=("correlation", "mean"), rmse_uv=("rmse_uv", "mean"),
            site_crops=("nmse", "size"), correlation_scored=("correlation", "count"))
        vocab = pd.concat(code_rows, ignore_index=True)
        task_predictions = pd.concat(aliases, ignore_index=True)
        task_scores = readout.previous.metrics(task_predictions)
        pairs, paired = physical_pairs(scores, spec, candidate+suffix, references)
        guards = waveform_guards(wave, vocab, cfg["guards"], arm_roots)
        for name, table in (("attribute_people", scores), ("attribute_pairs", pairs), ("waveform_anchors", wave),
                            ("vocabulary", vocab), ("task_people", task_scores), ("task_folds", pd.DataFrame(tuning))):
            table.to_csv(folder / f"{name}.csv", index=False)
        wave_people.to_csv(folder / "waveform_people.csv", index=False)
        task_predictions.to_csv(folder / "task_predictions.csv.gz", index=False)
        meta.to_csv(folder / "events.csv", index=False)
        save_npz_atomic(folder / "predictions.npz", all_events=meta.id.to_numpy(dtype=str),
                        evaluated_events=meta.id.iloc[dev].to_numpy(dtype=str), measured_alpha_db=measured[dev],
                        **{name+"_ids": ids for name, ids in ids_by_arm.items()}, **predictions,
                        **{name+"_train_variance": value for name, value in variance.items()})
        g = task_scores.groupby("method")[["ba", "macro_f1"]].mean()
        ga = task_scores.pivot(index="subject", columns="method", values=["ba", "macro_f1"])
        task_pairs = pd.concat([pd.DataFrame({metric: ga[metric][f"{candidate}_fusion__full"] - ga[metric][name]
                                             for metric in ("ba", "macro_f1")}).assign(reference=name).reset_index()
                                for name in g.index], ignore_index=True)
        task_pairs.to_csv(folder / "task_pairs.csv", index=False)
        task_deltas = task_pairs.groupby("reference")[["ba", "macro_f1"]].mean().to_dict(orient="index")
        render_cases(folder, meta.iloc[dev], measured[dev], predictions, eeg[dev].numpy(), cases,
                     scales[dev, 0].numpy(), variance, tr["seed"], arms=arms, suffix=suffix)
        flat_diagnostic = scores.groupby("method")[["within_window_nmse", "within_window_sd_ratio"]].mean()
        write_json(terminal, dict(status="completed", identity=identity, analysis=cfg["interpretation"],
                                   train_people=meta.subject.iloc[train].nunique(),
                                   development_people=meta.subject.iloc[dev].nunique(), development_events=len(dev),
                                   g0_anchor_plan=anchor_id, g0_anchor_crops=len(validity["events"]),
                                   g0_anchor_exclusions=validity["excluded"], parent_eeg_id_replay=matches["parent"],
                                   parent_id_replay_hb=hb_match, hb_color_pairs_preserved=True,
                                   eeg_id_retention=retention, waveform_and_code_guards=guards, attribute_pairs=paired,
                                   post_fit_variability_diagnostic=flat_diagnostic.to_dict(orient="index"),
                                   flat_window_correlation_defined=False,
                                   alpha_repair_passed=bool(guards[candidate]["passed"] and all(
                                       paired[k]["passed"] for k in primary)),
                                   task_mean=g.to_dict(orient="index"), alpha_minus_task_reference=task_deltas,
                                   wall_seconds=time.monotonic()-started, cpu_seconds=time.process_time()-cpu_started,
                                   peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))


def summarize(path):
    import matplotlib.pyplot as plt

    cfg, root = joint.contract(path)
    summaries = {task: joint.fixed.base.read(root / "evaluation" / task / "summary.json") for task in joint.TASKS}
    curves = [pd.read_csv(root / arm / "learning_curve.csv").assign(arm=arm) for arm in joint.ARMS]
    held = pd.concat(curves).query("split == 'held_train'")
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    for arm, group in held.groupby("arm"):
        for ax, name in zip(axes, ("alpha_nmse", "waveform"), strict=True):
            y = group.pivot(index="step", columns="subject", values=name)
            ax.plot(y.index, y.mean(axis=1), label=arm)
    for ax, label in zip(axes, ("Centered alpha NMSE", "v3 waveform and teacher loss"), strict=True):
        ax.set(xlabel="Training update", ylabel=label)
        ax.legend()
    figure.savefig(root / "learning_curves.png", dpi=190)
    plt.close(figure)
    selected = summaries[joint.FIT_TASK]["alpha_repair_passed"]
    result = dict(status="completed", experiment_id=cfg["experiment_id"],
                  outcomes={task: dict(summary=f"evaluation/{task}/summary.json", passed=s["alpha_repair_passed"],
                                       primary=s["attribute_pairs"]) for task, s in summaries.items()})
    if "replication_parent" in cfg:
        result["same_people_independent_parent_repeat"] = selected
        result["interpretation"] = cfg["interpretation"]
        for task, value in summaries.items():
            result["outcomes"][task]["passes_train_affine_references"] = all(
                value["attribute_pairs"][k]["passed"] for k in ("parent_affine", "waveform_affine"))
    else:
        next_step = ("Check budget stability, matched strong task readouts and independently initialized parent."
                     if selected else "Retain both arms and inspect convergence and the failed comparison. Continue other repair routes.")
        result.update(selected_for_representation_repeat=selected, next_step=next_step)
    write_json(root / "summary.json", result)


def verify_repeat(root, arms=ARMS):
    from PIL import Image

    results = {}
    for task in joint.TASKS:
        folder = root / "evaluation" / task
        journal = pd.read_csv(folder / "events.csv")
        dev = journal.loc[journal.split.eq("validation")]
        attributes = pd.read_csv(folder / "attribute_people.csv")
        with np.load(folder / "predictions.npz", allow_pickle=False) as artifacts:
            np.testing.assert_array_equal(journal.id, artifacts["all_events"])
            np.testing.assert_array_equal(dev.id, artifacts["evaluated_events"])
            for arm in arms[1:]:
                np.testing.assert_array_equal(artifacts[arm+"_ids"][:, 2:], artifacts["parent_ids"][:, 2:])
            truth = artifacts["measured_alpha_db"].astype(np.float64)
            for person, index in dev.groupby("subject").indices.items():
                for attempt in attributes.loc[attributes.subject.eq(person)].itertuples():
                    error = artifacts[attempt.method][index] - truth[index]
                    centered = error - error.mean(axis=-1, keepdims=True)
                    expected = np.mean(centered**2 / artifacts["within_train_variance"][None, :, None])
                    np.testing.assert_allclose(attempt.within_window_nmse, expected, atol=2e-6, rtol=2e-6)
        task_scores = readout.previous.metrics(pd.read_csv(folder / "task_predictions.csv.gz"))
        pd.testing.assert_frame_equal(task_scores, pd.read_csv(folder / "task_people.csv"), atol=1e-12, rtol=1e-12)
        with np.load(folder / "case_voltage.npz", allow_pickle=False) as cases:
            np.testing.assert_array_equal(cases["ids"], pd.read_csv(folder / "case_index.csv").id)
            for arm in arms:
                np.testing.assert_allclose(cases[arm][:, 1] + cases[arm][:, 2], cases[arm][:, 0], atol=1e-5, rtol=1e-5)
        with Image.open(folder / "cases.png") as figure:
            figure.verify()
        results[task] = dict(physiology_rows=len(attributes), task_rows=len(task_scores), event_rows=len(dev),
                             paired_hb_ids_equal=True, exact_case_component_closure=True)
    with Image.open(root / "learning_curves.png") as figure:
        figure.verify()
    write_json(root / "verification.json", dict(status="passed", checks=results))


def repeat(path, threads):
    cfg, root = joint.contract(path)
    if "replication_parent" not in cfg:
        raise ValueError("the repeat command requires the independently initialized parent contract")
    with owner_lock(root, "repeat"):
        started = time.monotonic()
        try:
            with ProcessPoolExecutor(max_workers=2, mp_context=get_context("spawn")) as workers:
                fits = [workers.submit(joint.fit, path, arm, threads) for arm in joint.ARMS]
                for fit_result in fits:
                    fit_result.result()
                scores = [workers.submit(score, path, task, threads) for task in joint.TASKS]
                for score_result in scores:
                    score_result.result()
            summarize(path)
            verify_repeat(root)
        except Exception as error:
            write_json(root / f"failed_{time.time_ns()}.json",
                       dict(status="failed", error_type=type(error).__name__, message=str(error),
                            elapsed_s=time.monotonic()-started))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("score", "summarize", "repeat"))
    parser.add_argument("--config", default=joint.CONFIG, type=Path)
    parser.add_argument("--task", choices=joint.TASKS)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if args.stage == "summarize":
        summarize(args.config)
    elif args.stage == "repeat" and args.threads > 0:
        repeat(args.config, args.threads)
    elif args.task is not None and args.threads > 0:
        score(args.config, args.task, args.threads)
    else:
        parser.error("scoring requires a task and positive thread count")


if __name__ == "__main__":
    main()
