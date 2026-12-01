"""Replay real raw source substitutions and isolate their four reader messages."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
import json
import math
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score
import torch
from torch.nn import functional as F
import yaml

import train_fixed_span_reader as fixed
from evaluate_four_stream_tasks import compact, READOUT, TASKS
from run_dual_component_tokenizer import owner_lock
from score_expanded_typed_span import known_delay
from src.analysis.nback_function_screen import probe
from src.foundation.typed_span import observed_view, view_codes
from src.utils.io import file_sha256, save_npz_atomic, write_json


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "experiments/configs/physiology_semantic_tokenizer/four_stream_paths_v1.yaml"
CFG = yaml.safe_load(CONFIG.read_text())
OUT = ROOT / CFG["output"]
I = CFG["intervention"]
E = CFG["evaluation"]
NAMES = ("EEG-S→Hb-S", "EEG-S→Hb-O", "EEG-O→Hb-S", "EEG-O→Hb-O")
REVERSE_NAMES = ("Hb-S→EEG-S", "Hb-O→EEG-S", "Hb-S→EEG-O", "Hb-O→EEG-O")
PATH_NAMES = [REVERSE_NAMES, NAMES]
CONTROL = ("donor", "early", "late", "spatial")
META = ["id", "dataset", "task", "subject", "record", "condition"]


def check():
    ends = [(s + d, s + d + I["fragment_slots"]) for s in I["source_start"] for d in I["shift_slots"]]
    if (CFG["scope"] != dict(splits=["train", "validation"], test="forbidden", protected="forbidden")
            or sorted(I["site_permutation"]) != list(range(4)) or not all(0 < lo < hi < 15 for lo, hi in ends)
            or I["fragment_slots"] != 4 or tuple(I["shift_slots"]) != (-2, 2)
            or I["donor_minimum_gap_seconds"] < 30 or not 0 < I["taper_seconds"] < 4):
        raise ValueError("path control contract changed")


def planted_delays():
    """Test the same probability and lag direction summaries on separated synthetic keys."""
    rng = torch.Generator().manual_seed(CFG["seed"])
    rows = []
    source = torch.randint(64, (128, 4, 15), generator=rng)
    for direction in (0, 1):
        for lag in (0, 2, 4):
            # lag is t_Hb minus t_EEG even when the target is EEG.
            slots = torch.arange(4, 11)
            src = slots - lag if direction else slots + lag
            target = source[..., src]
            keys = torch.arange(15)
            offsets = (slots[:, None] - keys if direction else keys - slots[:, None]) * 2
            counts = F.one_hot(source, 64).float()
            true_score = 10 * (target[..., None] == source[..., None, :]).float()
            wrong_score = 10 * (target[..., None] == source.roll(1, 0)[..., None, :]).float()
            for control, observation, score in (("true", counts, true_score),
                                                ("wrong", counts.roll(1, 0), wrong_score)):
                w = F.pad(score, (0, 1)).softmax(-1)
                p = w[..., :-1] @ observation + w[..., -1:] / 64
                probability = p.gather(-1, target[..., None]).squeeze(-1)
                density = {}
                for offset in offsets.unique().tolist():
                    mask = offsets == offset
                    density[offset] = w[..., :-1][..., mask].mean().item()
                rows.append(dict(target="hb" if direction else "eeg", planted_seconds=lag * 2,
                                 control=control, peak_seconds=max(density, key=density.get),
                                 nll_bits=-probability.log2().mean().item()))
    frame = pd.DataFrame(rows)
    true = frame[frame.control.eq("true")]
    wrong = frame[frame.control.eq("wrong")]
    if not (true.planted_seconds.eq(true.peak_seconds).all() and
            (wrong.nll_bits.to_numpy() - true.nll_bits.to_numpy() > 2).all()):
        raise ValueError("synthetic probability and lag controls failed")
    return frame


def fragment_metrics(original, donor, start, mod):
    """Match every sensor and color in physical coordinates before interpolation at the seams."""
    n = I["fragment_slots"]
    colors = 1 if mod == 0 else 2
    patch = original[:, start:start+n].reshape(4, -1, colors)
    other = donor.reshape(4, -1, colors)
    a = patch.std(1, unbiased=False).clamp_min(1e-6)
    b = other.std(1, unbiased=False).clamp_min(1e-6)
    ratio = torch.maximum(a / b, b / a).max()
    pooled = torch.maximum(a, b)
    level = ((patch.mean(1) - other.mean(1)).abs() / pooled).max()
    edge = ((patch[:, [0, -1]] - other[:, [0, -1]]).abs() / pooled[:, None]).max()
    result = torch.stack((ratio, level, edge)).tolist()
    limits = [I["max_rms_ratio"], I["max_mean_gap_in_rms"], I["max_edge_gap_in_rms"]]
    return all(v <= limit for v, limit in zip(result, limits, strict=True)), result


def paste(original, donor, start, mod):
    """Insert contiguous observed data with cosine blends at both real boundaries."""
    n = I["fragment_slots"]
    sample_rate, colors = (200, 1) if mod == 0 else (10, 2)
    fade = int(I["taper_seconds"] * sample_rate)
    patch = original[:, start:start+n].reshape(4, -1, colors)
    other = donor.reshape_as(patch)
    blend = torch.ones_like(patch[:, :, :1])
    ramp = 0.5 - 0.5 * torch.cos(torch.linspace(0, math.pi, fade, dtype=other.dtype))
    blend[:, :fade, 0] = ramp
    blend[:, -fade:, 0] = ramp.flip(0)
    out = original.clone()
    out[:, start:start+n] = (patch + blend * (other - patch)).reshape_as(donor)
    return out


def sample_indices(meta, split, cap):
    rng = np.random.default_rng(CFG["seed"])
    groups = meta[meta.split.eq(split)].groupby(["task", "subject", "condition"]).groups
    return np.sort(np.concatenate([rng.choice(v, min(cap, len(v)), replace=False) for v in groups.values()]))


def controls(data, ix, source):
    raw = data["raw"][source]
    meta = data["m"]
    start = I["source_start"][source]
    n = I["fragment_slots"]
    grouping = ["dataset", "subject", "split", "task", "record", "condition"]
    groups = meta.groupby(grouping).indices
    starts = meta[["eeg_start", "hb_start"]].to_numpy()
    scale = data["scale"][:, source]
    permutation = I["site_permutation"]
    modified = {name: raw[ix].clone() for name in CONTROL}
    rows = []
    for i, j in enumerate(ix):
        orig = raw[j]
        key = tuple(meta.loc[j, grouping])
        choices = groups[key]
        choices = choices[(np.abs(starts[choices] - starts[j]) >= I["donor_minimum_gap_seconds"]).all(1)]
        candidates = []
        for k in choices:
            patch = raw[k, :, start:start+n] * (scale[k] / scale[j])[:, None, None]
            admissible, values = fragment_metrics(orig, patch, start, source)
            candidates.append((admissible, values, int(k), patch))
        donor = min(candidates, key=lambda a: (not a[0], np.log(a[1][0]) + a[1][1] + a[1][2], a[2]),
                    default=(False, [np.nan] * 3, -1, None))
        spatial = orig[permutation, start:start+n] * (scale[j, permutation] / scale[j])[:, None, None]
        for name in CONTROL:
            offset = {"early": -2, "late": 2}.get(name, 0)
            a = start + offset
            k = j
            if name == "donor":
                valid, values, k, patch = donor
            else:
                patch = spatial if name == "spatial" else orig[:, a:a+n]
                valid, values = fragment_metrics(orig, patch, start, source)
            if valid:
                modified[name][i] = paste(orig, patch, start, source)
            meta_row = meta.loc[j, META].to_dict()
            rows.append(dict(**meta_row, event_index=int(j), target=1-source, control=name,
                             status="matched" if valid else "no_candidate" if k < 0 else "unmatched_amplitude_or_edge",
                             donor=meta.id.iloc[k] if k >= 0 else None, candidate_count=len(choices) if name == "donor" else 1,
                             source_slot=start, supplied_slot=a, rms_factor=values[0],
                             mean_gap_rms=values[1], edge_gap_rms=values[2]))
    return modified, pd.DataFrame(rows)


def encode_source(net, wave):
    shape = wave.shape[:3]
    latent = net.encode_continuous(wave.flatten(0, 1))
    values, ids = [], []
    for b in "SO":
        quantizer = net.branches[b]["quantizer"]
        if quantizer.training or not bool(quantizer.initialized):
            raise ValueError("frozen initialized dictionary required")
        out = quantizer(latent[b])
        values.append(out.quantized.reshape(*shape, -1))
        ids.append(out.hard_ids.reshape(shape))
    return values, torch.stack(ids, -1), torch.stack([latent[b].reshape(*shape, -1) for b in "SO"], -2)


def capture(reader, source, target, xy, mask, mod, cross):
    """Read realized query and projected values from the same forward pass."""
    q, v = [], {}
    with ExitStack() as cleanup:
        cleanup.callback(reader.context.register_forward_hook(lambda m, a, out: q.append(out)).remove)
        for path, link in enumerate(reader.paths):
            hook = link.value.register_forward_hook(lambda m, a, out, i=path: v.update({i: out}))
            cleanup.callback(hook.remove)
        z, weights = reader.encode_target(source, target, xy, mask, mod, (0, 1) if cross else (),
                                          "joint", inspect=True)
    query = [x.reshape_as(y) for x, y in zip(q, z, strict=True)]
    messages = {p: reader.paths[p].gate * (w[..., :-1] @ v[p]) for p, w in weights.items()}
    return z, query, messages, weights


def reconstruct(net, codes, logits, hidden):
    mask = hidden.flatten(0, 1)
    filled = {b: c.clone() for b, c in zip("SO", codes, strict=True)}
    for b, scores in logits.items():
        filled["SO"[b]][hidden] = scores.argmax(-1)
    return net.decode_ids({b: x.reshape_as(mask) for b, x in filled.items()})


def attributes(wave, mod):
    if mod:
        x = wave.reshape(*wave.shape[:3], 20, 2)
        t = torch.arange(20, dtype=x.dtype) / 10 - 0.95
        return (x * t[:, None]).sum(-2) / t.square().sum()
    power = torch.fft.rfft(wave, dim=-1).abs().square()
    f = torch.fft.rfftfreq(wave.shape[-1], 1 / 200)
    bands = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 45)]
    energy = torch.stack([power[..., (f >= lo) & (f < hi)].sum(-1) for lo, hi in bands], -1)
    return torch.cat([10 * energy.clamp_min(1e-12).log10(),
                      20 * wave.square().mean(-1).clamp_min(1e-12).sqrt().log10()[..., None]], -1)


def probability(logits, y):
    logp = logits.log_softmax(-1)
    best, choice = logp.max(-1)
    at_true = logp.gather(-1, y[..., None]).squeeze(-1)
    brier = logp.mul(2).exp().sum(-1) - 2 * at_true.exp() + 1
    return logp, -at_true / math.log(2), best.exp(), choice == y, brier, choice


def event_average(x, count):
    return x.reshape(count, -1).mean(-1)


def compact_target(z, mod):
    empty = torch.zeros_like(z[0])
    streams = [empty, empty, *z] if mod else [*z, empty, empty]
    return compact(streams)[mod].numpy()


def samples_in_units(wave, scale, meta, mod, data):
    if mod:
        gain = torch.as_tensor([data["gains"][task] for task in meta.task], dtype=wave.dtype)
        scale = scale / gain[:, None]
    return wave * scale[:, :, None, None]


@torch.inference_mode()
def replay_batch(reader, cross, nets, data, ids, ix, mod, replacements=None, retain_traces=False):
    source = 1 - mod
    begin = I["source_start"][mod]
    s_begin = I["source_start"][source]
    n = I["fragment_slots"]
    target_raw = data["raw"][mod][ix]
    raw = data["raw"][source][ix]
    mask = torch.zeros_like(target_raw[..., 0], dtype=torch.bool)
    clean = mask.clone()
    mask[:, :, begin:begin+n] = True
    # Close the only route by which hidden samples could enter the own-modal encoder.
    view = observed_view(target_raw, mask, mod, data["gain"])
    target, corrupt_ids = view_codes(nets[mod], view)
    src, src_id, latent = encode_source(nets[source], observed_view(raw, clean, source, data["gain"]))
    xy = data["xy"][ix]
    z, q, messages, weights = capture(reader, src, target, xy, mask, mod, cross)
    baseline = compact_target(z, mod)
    if replacements is None or not cross:
        return baseline, {}, [], {}
    half = range(2)
    meta = data["m"].iloc[ix]
    labels = [torch.as_tensor(ids[ix, 2 * mod + b].astype(np.int64))[mask] for b in half]
    def head(b, value):
        return reader.output[2 * mod + b](value[mask])

    unaltered = {b: head(b, z[b]) for b in half}
    scores = {b: probability(unaltered[b], labels[b]) for b in half}
    scale = data["scale"][ix, mod]
    observation = samples_in_units(observed_view(target_raw, clean, mod, data["gain"]),
                                   scale, meta, mod, data)

    def decoded(logits):
        out = reconstruct(nets[mod], corrupt_ids, logits, mask)
        wave = samples_in_units(out["sum"].reshape_as(target_raw), scale, meta, mod, data)
        return wave, out

    reference, base_out = decoded(unaltered)
    truth_attr = attributes(observation, mod)
    base_attr = attributes(reference, mod)
    attr_labels = ["HbO_slope", "HbR_slope"] if mod else ["delta", "theta", "alpha", "beta", "gamma", "log_rms"]
    rows = []
    changed = {}
    trace = {}
    if retain_traces:
        trace.update(
            target_x=observation.numpy(), target_baseline=reference.numpy(),
            target_S=samples_in_units(base_out["S"].reshape_as(target_raw), scale, meta, mod, data).numpy(),
            target_O=samples_in_units(base_out["O"].reshape_as(target_raw), scale, meta, mod, data).numpy(),
            source_x=samples_in_units(raw, data["scale"][ix, source], meta, source, data).numpy(),
            source_ids=src_id.numpy(), target_mask=mask.numpy(),
            target_true_ids=ids[ix, 2 * mod:2 * mod + 2],
            target_top_prob=torch.stack([scores[b][2].reshape(len(ix), 4, n) for b in half], dim=-1).numpy(),
            target_completed_ids=torch.stack([scores[b][-1].reshape(len(ix), 4, n) for b in half], dim=-1).numpy(),
        )
    raw_diff_scale = data["scale"][ix, source].unsqueeze(-1).unsqueeze(-1)
    if source:
        raw_diff_scale /= torch.as_tensor([data["gains"][task] for task in meta.task])[:, None, None, None]
    slot_membership = torch.zeros(raw.shape[2], dtype=torch.bool)
    slot_membership[s_begin:s_begin+n] = True
    for tag, alternate in replacements.items():
        raw_rms = (raw_diff_scale * (alternate - raw)).square().mean((1, 2, 3)).sqrt()
        new, new_id, new_lat = encode_source(nets[source], observed_view(alternate, clean, source, data["gain"]))
        _, _, msg, ws = capture(reader, new, target, xy, mask, mod, cross)
        id_changed = new_id != src_id
        lat_rms = (new_lat - latent).square().mean((1, 2, 4)).sqrt()
        for p in range(4):
            a, b = (p // 2, p % 2) if mod else (p % 2, p // 2)
            other = (2 * (1-a) + b) if mod else (2 * b + 1-a)
            v = reader.norm(q[b] + messages[other] + msg[p])
            logits = head(b, v)
            lp, nll, conf, correct, brier, top = probability(logits, labels[b])
            b_lp, b_nll, b_conf, b_correct, b_brier, b_top = scores[b]
            branch_decoded, _ = decoded(unaltered | {b: logits})
            branch_attr = attributes(branch_decoded, mod)
            stream = list(z)
            stream[b] = v
            changed[tag, p] = compact_target(stream, mod)
            def avg(x):
                return event_average(x.to(torch.float32), len(ix)).numpy()

            lag_s = torch.arange(15)[None, :] - torch.arange(15)[:, None]
            lag_s = lag_s * (-2 if mod else 2)
            def profile(w):
                real = w[..., :-1]
                return avg((real @ torch.ones(15))[mask]), avg((real * lag_s).sum(-1)[mask])

            mass, lag = profile(weights[p])
            p_mass, p_lag = profile(ws[p])
            cols = dict(
                source_native_rms=raw_rms.numpy(), source_latent_rms=lat_rms[:, a].numpy(),
                source_ids_changed_in=avg(id_changed[:, :, slot_membership, a]),
                source_ids_changed_out=avg(id_changed[:, :, ~slot_membership, a]),
                attention_tv=avg(0.5 * (ws[p] - weights[p]).abs().sum(-1)[mask]),
                non_null=mass, changed_non_null=p_mass, lag_weighted_s=lag, changed_lag_weighted_s=p_lag,
                message_rms=avg(messages[p][mask].square()).astype(float) ** 0.5,
                delta_message_rms=avg((msg[p] - messages[p])[mask].square()).astype(float) ** 0.5,
                kl_true_to_control_bits=avg((b_lp.exp() * (b_lp - lp)).sum(-1) / math.log(2)),
                true_nll_bits=avg(b_nll), control_nll_bits=avg(nll), delta_nll_bits=avg(nll - b_nll),
                true_confidence=avg(b_conf), confidence=avg(conf), true_accuracy=avg(b_correct),
                accuracy=avg(correct), argmax_changed=avg(b_top != top), true_brier=avg(b_brier), brier=avg(brier),
                true_wave_rmse=avg((reference-observation)[mask].square()).astype(float) ** 0.5,
                wave_rmse=avg((branch_decoded-observation)[mask].square()).astype(float) ** 0.5,
            )
            for j, name in enumerate(attr_labels):
                cols["true_mae_" + name] = avg((base_attr - truth_attr)[..., j][mask].abs())
                cols["mae_" + name] = avg((branch_attr - truth_attr)[..., j][mask].abs())
            for normal, c, ok in ((True, b_conf, b_correct), (False, conf, correct)):
                bin_index = (c * E["calibration_bins"]).long().clamp_max(E["calibration_bins"]-1)
                for k in range(E["calibration_bins"]):
                    in_bin = bin_index == k
                    prefix = ("true_" if normal else "") + f"cal_bin_{k}_"
                    cols[prefix + "fraction"] = avg(in_bin)
                    cols[prefix + "confidence"] = avg(c * in_bin)
                    cols[prefix + "correct"] = avg(ok & in_bin)
            metrics = pd.DataFrame(dict(event_index=ix, target=mod, control=tag, path=p,
                                        path_name=PATH_NAMES[mod][p], **cols), index=meta.index)
            frame = pd.concat([meta[META], metrics], axis=1)
            rows.append(frame)
            if retain_traces:
                stem = f"{tag}_{p}_"
                trace[stem + "alternate_source"] = samples_in_units(alternate, data["scale"][ix, source],
                                                                    meta, source, data).numpy()
                trace[stem + "source_ids"] = new_id.numpy()
                trace[stem + "attention"] = ws[p].numpy()
                trace[stem + "base_attention"] = weights[p].numpy()
                trace[stem + "changed_target"] = branch_decoded.numpy()
                trace[stem + "confidence"] = conf.reshape(len(ix), 4, n).numpy()
    return baseline, changed, rows, trace


def load_reader(model, parent, fit):
    if model == "parent":
        seed = fixed.CFG["parent_seed"]
        return parent.reader, True, fixed.parent_dir(seed) / "weights.pt", seed
    config = fixed.CONFIG
    protocol = fixed.CFG
    if fit:
        config = fixed.BASE_CONFIG.with_name(f"fixed_span_reader_{fit}_v1.yaml")
        protocol = yaml.safe_load(config.read_text())
        if protocol.get(fit, {}).get("experiment") != fixed.CFG["experiment_id"]:
            raise ValueError("expected a versioned variant on the fixed panel")
    if model not in protocol["arms"]:
        raise ValueError("reader arm outside the selected training protocol")
    repeat = protocol.get("repeat", {})
    steps = repeat["steps"][model] if repeat else protocol["training"]["steps"]
    seed = repeat.get("reader_seed", protocol["training"]["seed"])
    path = ROOT / protocol["output"] / model / "checkpoint.pt"
    snapshot = torch.load(path, weights_only=True, map_location="cpu")
    expected = dict(parent=json.dumps(fixed.panel_identity(), sort_keys=True),
                    contract=file_sha256(config), arm=model, phase="training")
    if snapshot["step"] != steps or snapshot["signature"] != expected:
        raise ValueError(f"incomplete fixed-vocabulary reader checkpoint: {model}")
    reader = fixed.make_reader(model, seed=seed, template=parent.reader)
    reader.load_state_dict(snapshot["reader"])
    return reader.eval().requires_grad_(False), model != "no_cross", path, seed


def fit_readout(meta, train, dev, base, changed):
    rows = []
    for mod in range(2):
        for task, group in meta.iloc[np.r_[train, dev]].groupby("task"):
            ix = group.index.to_numpy()
            ii = np.flatnonzero(group.split.eq("train"))
            jj = np.flatnonzero(group.split.eq("validation"))
            labels = np.asarray(TASKS[task])
            classes = group.condition.map(list(labels).index).to_numpy()
            y = np.eye(len(labels))[classes]
            reference = base[mod][ix]
            for control, path in changed[mod]:
                dirty = changed[mod][control, path][ix[jj]]
                valid = np.isfinite(dirty).all((1, 2, 3))
                if not valid.any():
                    continue
                pos = jj[valid]
                clean, perturbed, alpha = probe(reference, y, group.subject.to_numpy(), ii, pos,
                                                classification=True, dirty=dirty[valid],
                                                ridge=READOUT["ridge"], folds=READOUT["person_folds"])
                true_label = classes[pos]
                a, b = clean.argmax(-1), perturbed.argmax(-1)
                rows.append(group.iloc[pos][META].assign(
                    target=mod, path=path, path_name=PATH_NAMES[mod][path], control=control,
                    ridge_alpha=alpha, true_prediction=labels[a], changed_prediction=labels[b],
                    true_correct=a == true_label, changed_correct=b == true_label,
                    label_score_delta=(perturbed - clean)[np.arange(len(pos)), true_label],
                    score_l2=np.linalg.norm(perturbed-clean, axis=-1),
                    **{f"true_score_{label}": clean[:, k] for k, label in enumerate(labels)},
                    **{f"changed_score_{label}": perturbed[:, k] for k, label in enumerate(labels)},
                ))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def person_summary(events, downstream):
    grouping = ["task", "target", "control", "path", "path_name", "subject"]
    numeric = list(events.select_dtypes(include=np.number).columns.difference(["event_index", "target", "path"]))
    n = events.groupby(grouping).size().rename("events")
    grouped = events.groupby(grouping)[numeric].mean()
    if not downstream.empty:
        per_condition = downstream.groupby(grouping + ["condition"])[["true_correct", "changed_correct"]].mean()
        balanced = per_condition.groupby(grouping).mean().rename(
            columns={"true_correct": "true_downstream_BA", "changed_correct": "changed_downstream_BA"}
        )
        classes = per_condition.groupby(grouping).size().rename("available_downstream_classes")
        grouped = grouped.join(balanced.join(classes))
    return n.to_frame().join(grouped).reset_index()


def readout_people(predictions, support):
    """Compare label-complete people and explicitly retain excluded pairs."""
    grouping = ["task", "target", "control", "subject"]
    groups = predictions.groupby([*grouping, "path"])
    rows = []
    for key, candidates in support.groupby(grouping):
        task, mod, _, _ = key
        labels = TASKS[task]
        for path, name in enumerate(PATH_NAMES[mod]):
            group = groups.get_group((*key, path)) if (*key, path) in groups.groups else predictions.iloc[:0]
            count = group.condition.value_counts()
            complete = set(count.index) == set(labels)
            status = "complete" if complete else "missing_class" if len(group) else "no_paired_events"
            metrics = {}
            if complete:
                for outcome in ("true", "changed"):
                    y = group.condition
                    prediction = group[outcome + "_prediction"]
                    metrics[outcome + "_balanced_accuracy"] = balanced_accuracy_score(y, prediction)
                    metrics[outcome + "_macro_f1"] = f1_score(y, prediction, labels=labels, average="macro",
                                                            zero_division=0)
            rows.append(dict(zip(grouping, key, strict=True)) | dict(
                path=path, path_name=name, status=status, matched_events=len(group),
                candidate_events=len(candidates), class_counts=json.dumps(count.to_dict()), **metrics,
            ))
    return pd.DataFrame(rows)


def endpoint_summary(grouped):
    rng = np.random.default_rng(CFG["seed"])
    grouping = ["task", "target", "control", "path", "path_name"]
    rows = []
    for key, g in grouped.groupby(grouping):
        nll = g.delta_nll_bits.to_numpy()
        resampled = rng.choice(nll, (E["bootstrap_people_repetitions"], len(nll)), replace=True).mean(-1)
        lo, hi = np.quantile(resampled, [0.025, 0.975])
        precision = {}
        for tag in ("true_", ""):
            error = np.zeros(len(g))
            for k in range(E["calibration_bins"]):
                prefix = tag + f"cal_bin_{k}_"
                error += (g[prefix + "correct"] - g[prefix + "confidence"]).abs().to_numpy()
            precision[tag + "mean_person_ece"] = error.mean()
        result = dict(zip(grouping, key, strict=True))
        n_positive = int((nll > 0).sum())
        rows.append(result | dict(
            people=len(g), events=int(g.events.sum()), positive_people=n_positive,
            delta_nll_bits=nll.mean(), ci95_low=lo, ci95_high=hi,
            passes_engineering_threshold=(len(g) >= 3 and n_positive / len(g) >=
                E["paired_minimum_positive_person_fraction"] and nll.mean() >= E["paired_minimum_effect_bits"]),
            mean_kl_bits=g.kl_true_to_control_bits.mean(), mean_delta_message_rms=g.delta_message_rms.mean(),
            mean_argmax_changed=g.argmax_changed.mean(), mean_ids_changed_in=g.source_ids_changed_in.mean(),
            mean_ids_changed_out=g.source_ids_changed_out.mean(),
            mean_delta_wave_rmse=(g.wave_rmse-g.true_wave_rmse).mean(),
            mean_delta_downstream_BA=(g.changed_downstream_BA-g.true_downstream_BA).mean(),
            **precision,
        ))
    return pd.DataFrame(rows)


def create_figures(folder, metrics, traces, subset):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tasks = [key for key in TASKS if metrics.task.eq(key).any()]
    grid = (1, 1) if len(tasks) == 1 else (2, 2)
    size = (9, 5) if len(tasks) == 1 else (12, 8)
    figure, axes = plt.subplots(*grid, figsize=size, sharey=True, squeeze=False, layout="constrained")
    for ax, task in zip(axes.flat, tasks, strict=True):
        part = metrics[(metrics.task == task) & metrics.control.isin(CONTROL)]
        for target, symbol, offset in ((1, "o", -0.08), (0, "^", 0.08)):
            for path, color in enumerate(("tab:blue", "tab:orange", "tab:green", "tab:purple")):
                table = part[(part.target == target) & (part.path == path)].set_index("control").reindex(CONTROL)
                pos = np.array([3, 0, 2, 4]) + offset
                ax.plot(pos, table.delta_nll_bits, linestyle="none", color=color, marker=symbol,
                        label=PATH_NAMES[target][path], alpha=0.8)
                ax.plot(np.array([0, 1, 2]) + offset,
                        [table.delta_nll_bits.iloc[1], 0, table.delta_nll_bits.iloc[2]], color=color,
                        alpha=0.45, linewidth=0.8, linestyle=":" if target else "--")
                ax.vlines(pos, table.ci95_low, table.ci95_high, color=color, alpha=0.25, linewidth=0.8)
        ax.axhline(0, color="black", lw=0.8)
        ax.axvline(2.5, color="#777777", lw=0.6, linestyle=":")
        ax.set(xticks=np.arange(5), xticklabels=["Earlier 4 s", "Same time", "Later 4 s", "Donor", "Site swap"],
               title=task.replace("_", " "), ylabel="Perturbed − true NLL (bit/ID)")
        ax.tick_params(axis="x", labelsize=8)
    axes[0, 0].legend(ncol=2, fontsize=7)
    figure.suptitle("Raw source substitutions • Person means and 95% person bootstrap intervals")
    figure.savefig(folder / "paired_shifts.png", dpi=175)
    plt.close(figure)

    for mod, (ix, entry) in traces.items():
        stem = "donor_0_"
        target = "Hb" if mod else "EEG"
        source = "EEG" if mod else "Hb"
        figure, axes = plt.subplots(3, 2, figsize=(13, 9), layout="constrained")
        a, b, w, s, d, p = axes.flat
        site = 0
        seconds = -5 + np.arange(15) * 2
        for ax, key, label in ((a, "target_x", "Measured"), (a, "target_baseline", "True-source completion"),
                               (a, stem+"changed_target", "Donor-path completion"),
                               (b, "source_x", "Measured"), (b, stem+"alternate_source", "Donor substitution")):
            is_target = ax is a
            use_hb = mod if is_target else 1-mod
            data = entry[key][0, site].reshape(-1, 2 if use_hb else 1)
            time_axis = -5 + np.arange(len(data)) / (10 if use_hb else 200)
            ax.plot(time_axis, data[:, 0], label=label + (" HbO" if use_hb else ""), lw=0.9)
            if use_hb:
                ax.plot(time_axis, data[:, 1], label=label+" HbR", lw=0.8, linestyle="--")
        for ax, label, which in ((a, target, mod), (b, source, 1-mod)):
            unit = ("µM" if subset.loc[ix, "dataset"] == "simultaneous_eeg_nirs" else "relative Hb") if which else "µV"
            start = seconds[I["source_start"][which]]
            ax.axvspan(start, start+8, alpha=0.12, color="black")
            task = subset.loc[ix, "task"]
            name = fixed.expanded.CFG["sites"][task][which][site]
            ax.set(title=f"{label} • {name}", xlabel="Marker-relative time (s)", ylabel=unit)
            ax.legend(fontsize=6, ncol=2)
        for ax, key, title in ((w, stem+"base_attention", "Actual true-source attention"),
                               (s, stem+"attention", "Actual donor-source attention")):
            heat = ax.imshow(entry[key][0, site], vmin=0, vmax=1, interpolation="nearest", aspect="auto")
            ax.set(xlabel=f"{source} slot", ylabel=f"{target} slot", title=title,
                   xticks=[0, 3, 6, 9, 12, 15], xticklabels=["0", "3", "6", "9", "12", "Null"],
                   yticks=[0, 3, 6, 9, 12, 14])
            figure.colorbar(heat, ax=ax, label="Attention probability")
        ids = entry["source_ids"][0, site]
        other = entry[stem+"source_ids"][0, site]
        d.step(seconds, (ids == other).all(-1).astype(int), where="post")
        d.set(xlabel="Source anchor relative to marker (s)", title="Both source IDs unchanged by substitution",
              yticks=[0, 1], yticklabels=["No", "Yes"])
        time_anchor = seconds[I["source_start"][mod]:I["source_start"][mod]+4]
        confidence = 100 * entry["target_top_prob"][0, site, :, 0]
        donor_confidence = 100 * entry[stem+"confidence"][0, site]
        p.plot(time_anchor, confidence, marker="o", label="True")
        p.plot(time_anchor, donor_confidence, marker="s", label="Donor path")
        upper = min(100, max(5, math.ceil(max(confidence.max(), donor_confidence.max()) / 5) * 5))
        p.set(title="Top-1 target S confidence", xlabel="Hidden target anchor relative to marker (s)",
              ylabel="Probability (%)", ylim=(0, upper))
        p.legend()
        figure.suptitle(f"{PATH_NAMES[mod][0]} • {subset.loc[ix, 'task']} • {subset.loc[ix, 'subject']} • 30 s encoding support")
        figure.savefig(folder / f"case_target_{mod}.png", dpi=175)
        plt.close(figure)


def compare_seed(folder, model, task, seed, people, metrics):
    reference = (OUT / "continuation" if model == "typed" else OUT) / model
    base_resolved = fixed.base.read(reference / "resolved.json")
    if base_resolved["panel"] != fixed.panel_identity():
        raise ValueError("paired reader seeds must share frozen tokenizers and events")
    base_seed = fixed.TRAIN["seed"]
    for mod in (0, 1):
        name = f"matching_target_{mod}.csv"
        earlier = pd.read_csv(reference / name)
        later = pd.read_csv(folder / name)
        pd.testing.assert_frame_equal(earlier[earlier.task.eq(task)].reset_index(drop=True), later)
    keys = ["task", "target", "control", "path", "path_name"]
    for name, current, index in (("people", people, [*keys, "subject"]), ("endpoints", metrics, keys)):
        earlier = pd.read_csv(reference / f"{name}.csv")
        old = earlier[earlier.task.eq(task)].set_index(index).sort_index()
        new = current.set_index(index).sort_index()
        pd.testing.assert_index_equal(old.index, new.index)
        np.testing.assert_array_equal(old.events, new.events)
        paired = old.add_suffix(f"_{base_seed}").join(new.add_suffix(f"_{seed}"))
        paired["delta_nll_change_bits"] = new.delta_nll_bits - old.delta_nll_bits
        if name == "endpoints":
            paired["passes_at_both_seeds"] = old.passes_engineering_threshold & new.passes_engineering_threshold
        paired.reset_index().to_csv(folder / f"paired_seed_{name}.csv", index=False)
    readout_file = "readout_person_complete_classes.csv"
    base_readout = pd.read_csv(reference / readout_file)
    index = [*keys, "subject"]
    old = base_readout[base_readout.task.eq(task)].set_index(index).sort_index()
    new = pd.read_csv(folder / readout_file).set_index(index).sort_index()
    score_fields = [f"{source}_{score}" for source in ("true", "changed")
                    for score in ("balanced_accuracy", "macro_f1")]
    support = old.drop(columns=score_fields)
    pd.testing.assert_frame_equal(support, new.drop(columns=score_fields))
    paired = support.join(old[score_fields].add_suffix(f"_{base_seed}"))
    paired = paired.join(new[score_fields].add_suffix(f"_{seed}"))
    paired.reset_index().to_csv(folder / "paired_seed_readout.csv", index=False)
    return {"comparison": str(reference.relative_to(ROOT)), "reference_reader_seed": base_seed,
            "replay_reader_seed": seed, "task": task}


def replay(model, *, pilot=False, fit=""):
    check()
    folder = OUT / fit / ("pilot" if pilot else model)
    with owner_lock(folder):
        start = time.monotonic()
        data = fixed.load_panel()
        parent = fixed.load_parent()
        reader, cross, checkpoint, seed = load_reader(model, parent, fit)
        meta = data["m"]
        ids = fixed.reference_ids(json.dumps(fixed.panel_identity(), sort_keys=True), data)
        train = sample_indices(meta, "train", E["train_per_person_condition"])
        dev = sample_indices(meta, "validation", E["development_per_person_condition"])
        task = CFG["repeat_focus"][model] if fit == "repeat" else None
        if task:
            train = train[meta.task.iloc[train].eq(task)]
            dev = dev[meta.task.iloc[dev].eq(task)]
        if pilot:
            train, dev = train[:24], dev[:24]
        config = dict(config=CFG, checkpoint=str(checkpoint.relative_to(ROOT)), checkpoint_sha256=file_sha256(checkpoint),
                      panel=fixed.panel_identity(), train_events=len(train), development_events=len(dev),
                      model=model, reader_seed=seed, task=task, threads=torch.get_num_threads(), pilot=pilot, fit=fit,
                      code_sha256=file_sha256(Path(__file__)), contract_sha256=file_sha256(CONFIG))
        if fit == "repeat":
            config["synthetic_reference"] = str((OUT / "parent" / "synthetic_delay.csv").relative_to(ROOT))
        write_json(folder / "resolved.json", config)
        if fit != "repeat":
            planted_delays().to_csv(folder / "synthetic_delay.csv", index=False)
            pd.DataFrame(known_delay()).to_csv(folder / "synthetic_attention.csv", index=False)
        if not cross:
            ix = dev[:E["batch"]]
            for mod in (0, 1):
                hide = torch.ones(len(ix), 4, 15, dtype=torch.bool)
                xy = data["xy"][ix]
                with torch.inference_mode():
                    source_wave = observed_view(data["raw"][1-mod][ix], ~hide, 1-mod, data["gain"])
                    target_wave = observed_view(data["raw"][mod][ix], hide, mod, data["gain"])
                    source, _ = view_codes(parent.nets[1-mod], source_wave)
                    target, _ = view_codes(parent.nets[mod], target_wave)
                    reference = reader.encode_target(source, target, xy, hide, mod, (), "joint")
                    permuted = reader.encode_target([s.roll(1, 0) for s in source], target, xy, hide, mod, (), "joint")
                    for a, b in zip(reference, permuted, strict=True):
                        torch.testing.assert_close(a, b, atol=0, rtol=0)
            write_json(folder / "summary.json", dict(
                config=config, status="completed", wall_seconds=time.monotonic()-start,
                structurally_zero_path=True,
                reason="The independently trained no-cross reader bypasses all four messages. With fixed target and other readout inputs, source dependence is exactly zero.",
            ))
            return
        policies = defaultdict(list)
        by_mod = {}
        base_features = {}
        effects = defaultdict(dict)
        traces = {}
        n_batch = E["batch"]
        for mod in (0, 1):
            features = np.empty((len(meta), 4, 15, 8), np.float32)
            features[:] = np.nan
            alternates, matching = controls(data, dev, 1-mod)
            by_mod[mod] = matching
            matching.to_csv(folder / f"matching_target_{mod}.csv", index=False)
            for tag in CONTROL:
                for path in range(4):
                    effects[mod][tag, path] = features.copy()
            first_donor = matching[(matching.control == "donor") & matching.status.eq("matched")].event_index
            example = first_donor.iloc[0] if not first_donor.empty else -1
            elapsed = time.monotonic()
            for stage, pool in (("train", train), ("validation", dev)):
                for lo in range(0, len(pool), n_batch):
                    ix = pool[lo:lo+n_batch]
                    ref, _, _, _ = replay_batch(reader, cross, parent.nets, data, ids, ix, mod)
                    features[ix] = ref
                    if stage == "validation":
                        for name, alternative in alternates.items():
                            matches = matching[(matching.control == name) & matching.event_index.isin(ix)]
                            np.testing.assert_array_equal(matches.event_index, ix)
                            valid = matches.status.eq("matched").to_numpy()
                            if not valid.any():
                                continue
                            paired = ix[valid]
                            retain = name == "donor" and example in paired
                            replacement = {name: alternative[lo:lo+n_batch][valid]}
                            _, variants, rows, trace = replay_batch(reader, cross, parent.nets, data, ids, paired, mod,
                                                                   replacement, retain)
                            for tag, var in variants.items():
                                effects[mod][tag][paired] = var
                            policies[mod].extend(rows)
                            if retain:
                                selected = np.flatnonzero(paired == example)[0]
                                traces[mod] = (example, {k: v[selected:selected+1] for k, v in trace.items()})
                    elapsed_ms = time.monotonic() - elapsed
                    if lo % (10*n_batch) == 0 or lo+n_batch >= len(pool):
                        print(f"{model} target={mod} {stage} {min(lo+n_batch,len(pool))}/{len(pool)} "
                              f"elapsed={elapsed_ms:.1f}s", flush=True)
            base_features[mod] = features
        events = pd.concat([*policies[0], *policies[1]], ignore_index=True)
        events.to_csv(folder / "matched_events.csv.gz", index=False)
        if events.empty:
            raise ValueError("raw substitution has no matched pairs")
        prediction = fit_readout(meta, train, dev, base_features, effects) if not pilot else pd.DataFrame()
        if not prediction.empty:
            prediction.to_csv(folder / "readout_predictions.csv.gz", index=False)
            readout_people(prediction, pd.concat(by_mod.values())).to_csv(
                folder / "readout_person_complete_classes.csv", index=False
            )
        people = person_summary(events, prediction)
        people.to_csv(folder / "people.csv", index=False)
        if not pilot:
            metrics = endpoint_summary(people)
            metrics.to_csv(folder / "endpoints.csv", index=False)
            create_figures(folder, metrics, traces, meta)
        counts = pd.concat(by_mod.values()).groupby(["task", "target", "control", "status"]).size().rename("events")
        counts.to_csv(folder / "matched_counts.csv")
        for mod, (idx, arrays) in traces.items():
            save_npz_atomic(folder / f"case_target_{mod}.npz", event=np.asarray(meta.loc[idx, "id"]), **arrays)
        seeded = compare_seed(folder, model, task, seed, people, metrics) if task else None
        write_json(folder / "summary.json", dict(
            config=config, status="completed", wall_seconds=time.monotonic()-start,
            evaluated_people=int(meta.iloc[dev][["task", "subject"]].drop_duplicates().shape[0]),
            matched_path_events=len(events), paired_seed=seeded,
            nondetections=dict(zero_in_fragment_id_changes=int((events.source_ids_changed_in == 0).sum()),
                               total=len(events)),
        ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("synthetic", "pilot", "replay", "render"))
    parser.add_argument("--model", choices=CFG["models"], default="parent")
    fit_choices = parser.add_mutually_exclusive_group()
    fit_choices.add_argument("--continuation", dest="fit", action="store_const", const="continuation",
                             help="Replay a registered fixed-reader continuation.")
    fit_choices.add_argument("--repeat", dest="fit", action="store_const", const="repeat",
                             help="Replay the registered new initialization on its selected task.")
    parser.set_defaults(fit="")
    args = parser.parse_args()
    if args.fit:
        arms = CFG["repeat_focus"] if args.fit == "repeat" else ("typed", "no_cross")
        if args.stage not in ("replay", "render") or args.model not in arms:
            parser.error("choose a model supported by the selected fitted variant")
    check()
    if args.stage == "synthetic":
        print(planted_delays().to_string(index=False))
        print(pd.DataFrame(known_delay()).to_string(index=False))
    elif args.stage == "render":
        folder = OUT / args.fit / args.model
        if fixed.base.read(folder / "summary.json")["status"] != "completed" or args.model == "no_cross":
            parser.error("render requires completed cross-modal replay evidence")
        meta = fixed.ledger()
        cases = {}
        for mod in (0, 1):
            with np.load(folder / f"case_target_{mod}.npz", allow_pickle=False) as case:
                event = str(case["event"].item())
                (index,) = meta.index[meta.id.eq(event)]
                cases[mod] = (index, {k: case[k] for k in case.files if k != "event"})
        export = folder / "figures_v2"
        export.mkdir(exist_ok=True)
        create_figures(export, pd.read_csv(folder / "endpoints.csv"), cases, meta)
        support = pd.concat([pd.read_csv(folder / f"matching_target_{mod}.csv") for mod in (0, 1)])
        readout = pd.read_csv(folder / "readout_predictions.csv.gz")
        readout_people(readout, support).to_csv(folder / "readout_person_complete_classes.csv", index=False)
    else:
        replay(args.model, pilot=args.stage == "pilot", fit=args.fit)


if __name__ == "__main__":
    main()
