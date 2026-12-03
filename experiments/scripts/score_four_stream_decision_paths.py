"""Measure the effects of replacing realized messages in a completed shared task reader."""

import argparse
from contextlib import ExitStack

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from experiments.scripts.run_dual_component_tokenizer import owner_lock
from src.foundation.four_stream_decision import donor_indices
from src.utils.io import file_sha256


MODALITIES = ("EEG", "Hb")
PATHS = ("SS", "SO", "OS", "OO")  # EEG branch first in either direction.
METADATA = ["id", "dataset", "subject", "task", "record", "condition"]
CONTROLS = ("donor", "early", "late", "region", "drop")
ATTRIBUTES = ("alpha_fraction", "hbo_slope", "hbr_slope")


def perturb_sources(ids, control):
    """Keep the edge slots unchanged and warp only the interior eight slots."""
    if control == "region":
        return ids[:, :, [1, 0, 3, 2]]
    offset = {"early": -2, "late": 2}[control]
    result = ids.clone()
    result[..., 4:12] = ids[..., 4 + offset:12 + offset]
    return result


def path_keys(mod):
    """List paths in the order the original reader adds them at each target branch."""
    return ((0, 1), (2, 3)) if mod == 0 else ((0, 2), (1, 3))


def capture(model, codes, xy, source_codes=None, source_xy=None):
    """Capture the actual messages after attention, null and any fitted path adapter."""
    queries, messages = {}, {}

    def record_path(path):
        def record(_layer, args, value):
            key = (int(args[2]), path)
            if key in messages:
                raise ValueError("path executed twice in a target direction")
            queries[key] = args[0]
            messages[key] = value
        return record

    with ExitStack() as hooks:
        for path, link in enumerate(model.reader.paths):
            hook = link.register_forward_hook(record_path(path))
            hooks.callback(hook.remove)
        logits = model(codes, xy, source_codes=source_codes, source_xy=source_xy)
    if set(messages) != {(m, p) for m in range(2) for p in range(4)}:
        raise ValueError("message replay requires the active four-path model in both directions")
    native_queries = [queries[mod, paths[0]] for mod in range(2) for paths in path_keys(mod)]
    return logits, native_queries, messages


def recombine(model, queries, messages, mod):
    """Replay the actual frozen task-head inputs after changing selected messages."""
    projected = []
    for branch, (first, second) in enumerate(path_keys(mod)):
        query = queries[2 * mod + branch].reshape_as(messages[mod, first])
        net = model.reader.norm(query + (messages[mod, first] + messages[mod, second]))
        projected.append(F.gelu(model.project[2 * mod + branch](net)))
    return model.ordered[mod](torch.cat(projected, dim=-1).flatten(1))


def source_families(mod):
    by_target = path_keys(mod)
    return {"source_S": tuple(p[0] for p in by_target), "source_O": tuple(p[1] for p in by_target)}


def task_margin(scores, labels):
    selected = scores.gather(-1, labels[:, None]).squeeze(-1)
    return selected - (scores.sum(-1) - selected) / (scores.shape[-1] - 1)


def score_per_event(logits, y):
    """Fusion is the inherited mean of the two raw head logits."""
    scores = torch.cat((logits, logits.mean(1, keepdim=True)), dim=1)
    logp = scores.log_softmax(-1)
    truth = logp.gather(-1, y[:, None, None].expand(-1, 3, 1)).squeeze(-1)
    confidence, decision = logp.max(-1)
    margin = torch.stack([task_margin(head, y) for head in scores.unbind(1)], dim=1)
    return torch.stack((truth, confidence.exp(), decision, margin), dim=-1)


@torch.inference_mode()
def intervention_batch(model, codes, xy, ids, donors, donor_xy, labels, lookup):
    uninstrumented = model(codes, xy)
    baseline, queries, original = capture(model, codes, xy)
    torch.testing.assert_close(baseline, uninstrumented, atol=0, rtol=0)
    replayed = torch.stack([recombine(model, queries, original, mod) for mod in range(2)], dim=1)
    torch.testing.assert_close(replayed, baseline)
    zero_change = torch.zeros(len(ids), device=ids.device)
    batches = [("true", "both", "all", score_per_event(baseline, labels), zero_change, zero_change)]
    for control in CONTROLS:
        if control == "drop":
            alternate = {key: torch.zeros_like(value) for key, value in original.items()}
        else:
            source_ids = donors if control == "donor" else perturb_sources(ids, control)
            geometry = donor_xy if control == "donor" else xy
            _, _, alternate = capture(model, codes, xy, source_codes=lookup(source_ids), source_xy=geometry)
        for mod, name in enumerate(MODALITIES):
            families = source_families(mod)
            specs = {**{path: (i,) for i, path in enumerate(PATHS)}, **families, "all": tuple(range(4))}
            fusion = {}
            for tag, paths in specs.items():
                changed = {**original, **{(mod, p): alternate[mod, p] for p in paths}}
                logits = baseline.clone()
                logits[:, mod] = recombine(model, queries, changed, mod)
                fusion[tag] = logits.mean(1)
                message_diff = torch.stack([(alternate[mod, p] - original[mod, p]).square().mean((1, 2, 3))
                                            for p in paths]).mean(0).sqrt()
                batches.append((control, name, tag, score_per_event(logits, labels), message_diff, zero_change))
            interaction = fusion["all"] - fusion["source_S"] - fusion["source_O"] + baseline.mean(1)
            # Class margin is linear in the logits. Interactions do not arise from softmax here.
            batches.append((control, name, "SO_interaction", score_per_event(baseline, labels), zero_change,
                            task_margin(interaction, labels)))
    metrics = torch.stack([row[3] for row in batches]).cpu().numpy()
    effects = torch.stack([torch.stack(row[4:]) for row in batches]).cpu().numpy()
    return [(row[:3], metric, effect) for row, metric, effect in zip(batches, metrics, effects, strict=True)]


def per_event_records(meta, labels, variants):
    frames = []
    for (control, target, path), score, (message, interaction) in variants:
        for head, info in zip((*MODALITIES, "fusion"), score.transpose(1, 0, 2), strict=True):
            if (target != "both" and head not in {target, "fusion"}) or path == "SO_interaction" and head != "fusion":
                continue
            truth, confidence, decision, margin = info.T
            frames.append(meta.assign(control=control, target=target, path=path, head=head, nll=-truth,
                                      confidence=confidence, prediction=np.asarray(labels)[decision.astype(int)],
                                      truth_margin=margin, message_change_rms=message,
                                      so_interaction_margin=interaction))
    return frames


def paired_people(events, coverage, labels):
    """Each person's altered and intact scores use the same trials and complete class support."""
    base = events.loc[events.control.eq("true"), ["id", "head", "nll", "prediction", "truth_margin"]]
    data = events.merge(base, on=["id", "head"], suffixes=("", "_true"), validate="many_to_one")
    data["correct"] = data.condition.eq(data.prediction)
    data["correct_true"] = data.condition.eq(data.prediction_true)
    data["nll_increase"] = data.nll - data.nll_true
    data["margin_decrease"] = data.truth_margin_true - data.truth_margin
    keys = ["dataset", "task", "subject", "control", "target", "path", "head"]
    result = []
    for key, rows in data.groupby(keys, sort=False):
        task = key[1]
        by_class = rows.groupby("condition")[["nll_increase", "margin_decrease", "correct", "correct_true"]].mean()
        if set(by_class.index) != set(labels[task]):
            continue
        means = by_class.mean()
        result.append(dict(zip(keys, key, strict=True), paired_events=len(rows),
                           paired_ba_decrease=means.correct_true - means.correct,
                           paired_nll_increase=means.nll_increase, paired_margin_decrease=means.margin_decrease,
                           message_change_rms=rows.message_change_rms.mean(),
                           so_interaction_margin_mean=rows.so_interaction_margin.mean(),
                           so_interaction_margin_rms=np.sqrt(rows.so_interaction_margin.pow(2).mean())))
    people = pd.DataFrame(result)
    if people.empty:
        raise ValueError("no donor-supported people with all task classes")
    return people.merge(coverage, on=["dataset", "task", "subject"], validate="many_to_one")


def measured_attributes(eeg, hb, scale, hb_gain):
    """Retained measured samples from +1 to +19 s after the common event anchor."""
    samples = eeg[:, :, 3:12].astype(np.float64)
    samples -= samples.mean(-1, keepdims=True)
    power = np.abs(np.fft.rfft(samples * np.hanning(400), axis=-1)) ** 2
    freq = np.fft.rfftfreq(400, d=1 / 200)
    alpha = power[..., (freq >= 8) & (freq < 13)].sum(-1)
    broadband = power[..., (freq >= 1) & (freq <= 45)].sum(-1)
    if (broadband <= 0).any():
        raise ValueError("structurally flat observed EEG in measured attribute panel")
    ratio = (alpha / broadband).mean(-1)
    colors = hb[:, :, 3:12].reshape(len(eeg), 4, 180, 2).astype(np.float64)
    colors *= scale[:, 1, :, None, None] / hb_gain[:, None, None, None]
    time = (np.arange(180) - 89.5) / 10
    slopes = np.einsum("nsqc,q->nsc", colors, time) / np.dot(time, time)
    result = np.concatenate((ratio[..., None], slopes), axis=-1)
    if not np.isfinite(result).all():
        raise ValueError("nonfinite retained measured attributes")
    return result


def physical_panel(trainer, ledger, output):
    """Write one measured replay for the registered public coordinates, shared across fits."""
    from src.utils.io import save_npz_atomic

    fixed = trainer.full.ordered.fixed
    fixed.validate()
    record_path = fixed.PANEL_DIR / "panel.json"
    record = fixed.base.read(record_path)
    if record["status"] != "completed" or record["identity"] != fixed.panel_identity():
        raise ValueError("retained measured public panel changed")
    np.testing.assert_array_equal(ledger.id, fixed.ledger().id)
    files = {split: fixed.PANEL_DIR / f"{split}.npz" for split in ("train", "validation")}
    path = output / "measured_attributes.npz"
    trace = output / "measured_attributes.json"
    with owner_lock(output, "measured_attributes", blocking=True):
        if trace.exists():
            info = fixed.base.read(trace)
            if (info["panel"] != record["identity"] or info["implementation_sha256"] != file_sha256(__file__)
                    or info["artifact_sha256"] != file_sha256(path)):
                raise ValueError("shared measured attribute evidence has a different identity")
            with np.load(path, allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved["events"], ledger.id)
                return saved["attributes"], info
        values = np.full((len(ledger), 4, len(ATTRIBUTES)), np.nan)
        for split, source in files.items():
            indices = np.flatnonzero(ledger.split.eq(split))
            included = np.flatnonzero(ledger.task.isin(trainer.shared.TASKS).to_numpy()[indices])
            with np.load(source, allow_pickle=False) as arrays:
                np.testing.assert_array_equal(arrays["events"], ledger.id.iloc[indices])
                eeg, hb, scale = (arrays[k] for k in ("eeg", "hb", "scale"))
                scales = ledger.task.iloc[indices[included]].map(record["gains"]).to_numpy(dtype=float)
                if not np.isfinite(scales).all() or (scales <= 0).any() or (scale[included] <= 0).any():
                    raise ValueError("invalid historical slot gains or site scales")
                for start in range(0, len(included), 64):
                    chunk = slice(start, start + 64)
                    rows = included[chunk]
                    values[indices[rows]] = measured_attributes(eeg[rows], hb[rows], scale[rows], scales[chunk])
        if not np.isfinite(values[ledger.task.isin(trainer.shared.TASKS)]).all():
            raise ValueError("measured attribute panel is incomplete")
        save_npz_atomic(path, events=ledger.id.to_numpy(dtype=str), attributes=values, names=ATTRIBUTES)
        info = dict(panel=record["identity"], artifact_sha256=file_sha256(path), implementation_sha256=file_sha256(__file__),
                    sources={k: file_sha256(v) for k, v in {**files, "panel.json": record_path}.items()},
                    slots=list(range(3, 12)), seconds_relative_to_event=[1, 19],
                    hbo_hbr_slope_units={"mental_arithmetic": "relative Hb/s", "wg": "µM/s"},
                    alpha_fraction_band_hz=[8, 13], alpha_denominator_hz=[1, 45])
        trainer.full.json_atomic(trace, info)
        return values, info


def physical_strata(ledger, attributes, tasks):
    distances = []
    for split in ("train", "validation"):
        indices = np.flatnonzero(ledger.split.eq(split) & ledger.task.isin(tasks))
        donors, eligible = donor_indices(ledger, indices)
        ix, donor = indices[eligible > 0], donors[eligible > 0]
        difference = ((attributes[ix] - attributes[donor]) ** 2).mean(1) ** 0.5
        base = ledger.iloc[ix][METADATA].assign(split=split, donor_id=ledger.id.iloc[donor].to_numpy())
        distances.extend(base.assign(attribute=name, distance=difference[:, i]) for i, name in enumerate(ATTRIBUTES))
    data = pd.concat(distances, ignore_index=True)
    groups = ["dataset", "task", "attribute"]
    cuts = data.loc[data.split.eq("train")].groupby(groups, as_index=False).distance.median()
    cuts = cuts.rename(columns={"distance": "training_median_distance"})
    dev = data.loc[data.split.eq("validation")].merge(cuts, on=groups, validate="many_to_one", how="left")
    if dev.training_median_distance.isna().any():
        raise ValueError("measured association lacks a training-only stratum threshold")
    dev["distance_stratum"] = np.where(dev.distance > dev.training_median_distance, "above_median", "at_or_below_median")
    return dev, cuts


def paired_physical_people(events, strata, labels):
    """Relate actual classification sensitivity to independently measured source differences."""
    base = events.loc[events.control.eq("true") & events['head'].eq("fusion"), ["id", "nll"]]
    changed = events.loc[events.control.eq("donor") & events['head'].eq("fusion")
                         & events.path.isin(["all", "source_S", "source_O"])]
    joined = changed.merge(base, on="id", suffixes=("", "_true"), validate="many_to_one")
    joined = joined.merge(strata[["id", "attribute", "distance_stratum", "distance"]], on="id", validate="many_to_many")
    source_hb = joined.attribute.ne("alpha_fraction")
    joined = joined.loc[joined.target.eq("EEG") == source_hb].copy()
    joined["nll_increase"] = joined.nll - joined.nll_true
    groups = ["dataset", "task", "subject", "attribute", "target", "path"]
    rows = []
    for key, person in joined.groupby(groups, sort=False):
        results = {}
        for band, subset in person.groupby("distance_stratum"):
            classes = subset.groupby("condition").nll_increase.mean()
            supported = set(classes.index) == set(labels[key[1]])
            results[band] = (len(subset), float(classes.mean()) if supported else np.nan)
        lo_count, lo = results.get("at_or_below_median", (0, np.nan))
        hi_count, hi = results.get("above_median", (0, np.nan))
        rows.append(dict(zip(groups, key, strict=True), lower_events=lo_count, higher_events=hi_count,
                         nll_lower=lo, nll_higher=hi, nll_difference_high_minus_low=hi-lo))
    return pd.DataFrame(rows)


def run(parent, role, arm, seed, device):
    import train_four_stream_decision as trainer

    if torch.device(device).type != "cuda" or not torch.cuda.is_available():
        raise ValueError("mechanism replay requires an available CUDA device")
    model, panel, _, receipt = trainer.load_fit(parent, role, arm, seed, device=device)
    model.eval().requires_grad_(False)
    ledger, raw_ids, xy, books, identity = panel
    if not set(ledger.split).issubset({"train", "validation"}):
        raise ValueError("path replay requires the retained public train/validation panel")
    tasks = trainer.shared.TASKS
    dev = np.flatnonzero(ledger.split.eq("validation") & ledger.task.isin(tasks))
    donors, counts = donor_indices(ledger, dev)
    pairs = ledger.iloc[dev][METADATA].assign(supported=counts > 0)
    pairs["donor_id"] = [ledger.id.iloc[i] if i >= 0 else "" for i in donors]
    people_support = pairs.groupby(["dataset", "task", "subject"], as_index=False).agg(
        planned_events=("id", "size"), donor_events=("supported", "sum"))
    positions = dev[counts > 0]
    donor_by_event = dict(zip(positions, donors[counts > 0], strict=True))
    labels = trainer.full.ordered.TASKS
    mechanism_root = trainer.RUN / "mechanisms"
    out = mechanism_root / parent / role / arm / f"seed_{seed}"
    book = [value.to(device) for modality in books for value in modality]

    def lookup(ids):
        streams = [values[ids[:, b]] for b, values in enumerate(book)]
        return [streams[:2], streams[2:]]

    measured, measured_identity = physical_panel(trainer, ledger, mechanism_root / "measured_v2")
    strata, cutoffs = physical_strata(ledger, measured, tasks)
    start_manifest = dict(parent=parent, role=role, arm=arm, seed=seed, measured=measured_identity,
                          tokenizer_sha256=identity["tokenizer_sha256"], checkpoint_sha256=receipt["checkpoint_sha256"],
                          replay_sha256=file_sha256(__file__), planned_events=len(dev), paired_events=len(positions),
                          donor_gap_seconds=30, time_slots_changed=list(range(4, 12)), time_offset_seconds=4,
                          region_permutation=[1, 0, 3, 2], device=torch.cuda.get_device_name(device))
    with owner_lock(out):
        path = out / "summary.json"
        if path.exists():
            previous = trainer.full.ordered.fixed.base.read(path)
            if previous["status"] != "completed" or previous["identity"] != start_manifest:
                raise ValueError("completed mechanism replay belongs to a different implementation or checkpoint")
            return
        trainer.full.csv_atomic(pairs, out / "donor_ledger.csv")
        frames = []
        for task in tasks:
            rows = positions[ledger.iloc[positions].task.eq(task)]
            if not len(rows):
                raise ValueError(f"zero matched events for {task}")
            for start in range(0, len(rows), 32):
                ix = rows[start:start + 32]
                donor = [donor_by_event[row] for row in ix]
                meta = ledger.iloc[ix][METADATA]
                y = torch.as_tensor(pd.Categorical(meta.condition, categories=labels[task]).codes.copy(),
                                    device=device, dtype=torch.long)
                ids = torch.as_tensor(raw_ids[ix].astype(np.int64), device=device)
                donor_ids = torch.as_tensor(raw_ids[donor].astype(np.int64), device=device)
                variants = intervention_batch(model.tasks[task], lookup(ids), xy[ix].to(device), ids, donor_ids,
                                              xy[donor].to(device), y, lookup)
                frames.extend(per_event_records(meta, labels[task], variants))
            print(f"{task} {len(rows)} matched development events replayed", flush=True)
        all_events = pd.concat(frames, ignore_index=True)
        people = paired_people(all_events, people_support, labels)
        physical = paired_physical_people(all_events, strata, labels)
        trainer.full.csv_atomic(all_events, out / "events.csv.gz")
        trainer.full.csv_atomic(people, out / "people.csv")
        trainer.full.csv_atomic(people_support, out / "support.csv")
        trainer.full.csv_atomic(strata, out / "measured_donor_distances.csv")
        trainer.full.csv_atomic(cutoffs, out / "measured_training_cutoffs.csv")
        trainer.full.csv_atomic(physical, out / "measured_people.csv")
        trainer.full.json_atomic(path, dict(status="completed", identity=start_manifest,
                                            people=people_support.groupby("task").size().to_dict(),
                                            all_class_paired_people=people.groupby("task").subject.nunique().to_dict(),
                                            events_sha256=file_sha256(out / "events.csv.gz"),
                                            people_sha256=file_sha256(out / "people.csv"),
                                            measured_people_sha256=file_sha256(out / "measured_people.csv")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", choices=("original", "independent"), default="original")
    parser.add_argument("--role", choices=("candidate", "control"), default="candidate")
    parser.add_argument("--arm", required=True)
    parser.add_argument("--seed", type=int, default=1201)
    parser.add_argument("--device", default="cuda")
    opts = parser.parse_args()
    run(opts.parent, opts.role, opts.arm, opts.seed, opts.device)
