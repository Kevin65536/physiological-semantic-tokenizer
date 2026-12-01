"""Screen Hb complement to missing measured EEG alpha on the public four-stream panel."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path
import subprocess
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

import train_fixed_span_reader as fixed
from run_dual_component_tokenizer import owner_lock
from score_four_stream_masked_physiology import folds, paired_ledger, slope
from src.analysis.dual_component_tokenizer import eeg_residual_band_energy
from src.foundation.typed_span import observed_view
from src.utils.io import file_sha256, save_npz_atomic


ROOT = fixed.ROOT
CONFIG = fixed.CONFIG.with_name("four_stream_reverse_physiology_v2.yaml")
CFG = yaml.safe_load(CONFIG.read_text())
OUT = ROOT / CFG["output"]
GAP = slice(*CFG["support"]["hidden_eeg_slots"])
SLOTS = CFG["support"]["slots"]
SITES = CFG["support"]["sites"]
VISIBLE = np.r_[0:GAP.start, GAP.stop:SLOTS]
HIDDEN = np.arange(GAP.start, GAP.stop)
BANDS = CFG["eeg"]["bands_hz"]
ALPHA = BANDS.index(CFG["eeg"]["primary_band_hz"])
SOURCE_TESTS = ("donor_input", "shift_minus_3", "shift_plus_3", "spatial_swap")
FIT_METHODS = ("paired", "eeg_only", "eeg_capacity", "hb_only", "donor_fit_and_input")
METHODS = ("paired", *CFG["references"])
PRIMARY = CFG["tasks"]["primary"]
TASKS = tuple(CFG["tasks"].values())
REPS = tuple(CFG["hb"]["representations"])
SEEDS = (17, 43)


def validate():
    if (CFG["scope"] != dict(splits=list(fixed.SPLITS), test="forbidden", protected="forbidden")
            or ROOT / CFG["panel"] != fixed.PANEL_DIR
            or CFG["support"] != dict(start_s=-5, slots=15, slot_seconds=2, sites=4, hidden_eeg_slots=[4, 10])
            or TASKS != ("wg", "mental_arithmetic")
            or REPS != ("raw", "latent_17", "id_17", "latent_43", "id_43")
            or CFG["nulls"]["spatial_permutation"] != [1, 0, 3, 2]
            or CFG["nulls"]["shifts_slots"] != [-3, 3]
            or set(METHODS) != {*FIT_METHODS, *SOURCE_TESTS, "linear_eeg"}
            or CFG["gate"] != dict(minimum_nmse_drop=0.02, positive_people_fraction=0.75,
                                    admission_representations=["raw", "id_17", "id_43"])):
        raise ValueError("reverse physiology physical endpoint changed")


def eeg_features(wave):
    """Read target values for scoring and compute context on separately masked EEG."""
    mask = torch.zeros(wave.shape[:-1], dtype=torch.bool, device=wave.device)
    mask[..., GAP] = True

    def bands(samples):
        return 10 * eeg_residual_band_energy(samples, BANDS).clamp_min(1e-20).log10()

    visible = observed_view(wave, mask, 0, wave.new_ones(SITES))
    context = bands(visible[:, :, VISIBLE])
    y = bands(wave[:, :, GAP])
    weight = torch.arange(1, 1 + len(HIDDEN), dtype=wave.dtype) / (len(HIDDEN) + 1)
    left = context[:, :, GAP.start - 1:GAP.start]
    right = context[:, :, GAP.start:GAP.start + 1]
    interp = left + (right - left) * weight[None, None, :, None]
    return tuple(value.numpy() for value in (context, y, interp))


def hb_features(waves):
    colors = waves.reshape(*waves.shape[:3], 20, 2)
    return torch.cat((colors.mean(-2), slope(colors, 10), colors.std(-2, correction=0)), -1).numpy()


def alternatives(x, donor):
    return {
        "paired": x,
        "donor_input": x[donor],
        "shift_minus_3": np.roll(x, -3, axis=2),
        "shift_plus_3": np.roll(x, 3, axis=2),
        "spatial_swap": x[:, CFG["nulls"]["spatial_permutation"]],
    }


def standardized(fit, *queries):
    mean, sd = fit.mean(0), fit.std(0)
    scale = np.where(sd > 1e-8, sd, 1.0)
    return [(z - mean) / scale for z in (fit, *queries)]


def linear_kernel(fit, *queries):
    gram = fit @ fit.T
    trace = max(float(gram.diagonal().mean()), 1e-12)
    return gram / trace, [(q @ fit.T) / trace for q in queries]


def rbf_kernel(fit, query):
    gram = cdist(fit, fit, metric="sqeuclidean")
    positive = gram > 1e-12
    width = np.median(gram[positive]) if positive.any() else 1.0
    return np.exp(-gram / width), np.exp(-cdist(query, fit, metric="sqeuclidean") / width)


def predict_kernel(k, cross, y, ridge):
    mean = y.mean(0)
    rhs = (y - mean).reshape(len(y), -1)
    output = []
    for strength in ridge:
        a = k.copy()
        a.flat[::len(a) + 1] += strength
        w = cho_solve(cho_factor(a, check_finite=False), rhs, check_finite=False)
        output.append((cross @ w).reshape(len(cross), *mean.shape) + mean)
    return np.stack(output)


def fit_fold(eeg, sources, y, baseline, fit, held, ridge):
    target, target_q = standardized(eeg[fit], eeg[held])
    source, donor, *queries = standardized(
        sources["paired"][fit], sources["donor_input"][fit],
        *(sources[x][held] for x in ("paired", *SOURCE_TESTS)),
    )
    ee, (qe,) = linear_kernel(target, target_q)
    expansion, qx = rbf_kernel(target, target_q)
    hb, qh = linear_kernel(source, *queries)
    wrong, (qw,) = linear_kernel(donor, queries[1])
    res = y[fit] - baseline[fit]
    offset = baseline[held]
    estimates = predict_kernel(ee + hb, np.concatenate([qe + q for q in qh]), res, ridge)
    estimates = estimates.reshape(len(ridge), len(qh), len(held), *y.shape[1:])
    return {
        **{name: estimates[:, i] + offset for i, name in enumerate(("paired", *SOURCE_TESTS))},
        "eeg_only": predict_kernel(ee, qe, res, ridge) + offset,
        "eeg_capacity": predict_kernel(ee + expansion, qe + qx, res, ridge) + offset,
        "hb_only": predict_kernel(hb, qh[0], y[fit], ridge),
        "donor_fit_and_input": predict_kernel(ee + wrong, qe + qw, res, ridge) + offset,
    }


def target_scales(y, fit):
    sd = y[fit].std(axis=(0, 1))
    if (sd <= 0).any() or not np.isfinite(sd).all():
        raise ValueError("fit EEG target variance is invalid")
    return sd


def fitting_site(meta, arrays, rep, site, include_dev):
    people = meta.subject.to_numpy()
    train = np.flatnonzero(meta.split.eq("train"))
    def sites(values):
        return values[:, site].astype(np.float64)

    eeg = sites(arrays["context"]).reshape(len(meta), -1)
    y, baseline = sites(arrays["measured"]), sites(arrays["linear"])
    sources = {name: sites(values).reshape(len(meta), -1) for name, values in
               alternatives(arrays[rep], meta.donor_index.to_numpy()).items()}
    ridge = CFG["fit"]["ridge"]
    train_folds = folds(train, people, CFG["fit"]["outer_person_folds"])
    if include_dev:
        train_folds = [(train, np.flatnonzero(meta.split.eq("validation")))]
    estimates = np.empty((len(meta), len(METHODS), *y.shape[1:]), dtype=np.float32)
    scales = np.empty((len(meta), len(BANDS)), dtype=np.float32)
    tuning = []
    for fit, held in train_folds:
        errors = {arm: [] for arm in FIT_METHODS}
        for a, b in folds(fit, people, CFG["fit"]["tuning_person_folds"]):
            inner = fit_fold(eeg, sources, y, baseline, a, b, ridge)
            scale = target_scales(y, a)[ALPHA]
            for arm in FIT_METHODS:
                loss = (((inner[arm][..., ALPHA] - y[b, :, ALPHA]) / scale) ** 2).mean(-1)
                errors[arm].extend(loss[:, people[b] == group].mean(1) for group in np.unique(people[b]))
        selected = {arm: int(np.mean(value, axis=0).argmin()) for arm, value in errors.items()}
        fitted = fit_fold(eeg, sources, y, baseline, fit, held, ridge)
        for arm, pred in fitted.items():
            tuned = "paired" if arm in SOURCE_TESTS else arm
            estimates[held, METHODS.index(arm)] = pred[selected[tuned]]
        estimates[held, METHODS.index("linear_eeg")] = baseline[held]
        scales[held] = target_scales(y, fit)
        tuning.append(dict(held_people=sorted(set(people[held])),
                           penalties={arm: ridge[i] for arm, i in selected.items()},
                           person_cv_nmse={arm: np.mean(value, axis=0).tolist() for arm, value in errors.items()}))
    target = np.flatnonzero(meta.split.eq("validation")) if include_dev else train
    if not (np.isfinite(estimates[target]).all() and np.isfinite(scales[target]).all()):
        raise ValueError("nonfinite held-person predictions")
    return rep, site, estimates[target], scales[target], tuning


def person_scores(meta, pred, measured, scale, task, rep):
    residual = pred - measured[:, None]
    normalized = (residual / scale[:, None, :, None]) ** 2
    quantities = (
        ("nmse", normalized), ("mse_db2", residual ** 2), ("bias_db", residual),
    )
    rows = []
    for person, events in meta.groupby("subject").indices.items():
        combined = {name: values[events].mean((0, 2, 3)) for name, values in quantities}
        for i, arm in enumerate(METHODS):
            for band, cutoff in enumerate(BANDS):
                row = {name: float(values[i, band]) for name, values in combined.items()}
                rows.append(dict(task=task, representation=rep, subject=person, method=arm, events=len(events),
                                 band=f"{cutoff[0]}-{cutoff[1]}", delta_nmse=row["nmse"] - combined["nmse"][0, band],
                                 **row))
    return pd.DataFrame(rows)


def compare(people):
    groups = ["task", "representation", "band", "method"]
    results = people.groupby(groups).agg(
        people=("subject", "size"), events=("events", "sum"), nmse=("nmse", "mean"),
        mean_delta_nmse=("delta_nmse", "mean"), positive_people=("delta_nmse", lambda x: int((x > 1e-12).sum())),
    ).reset_index()
    results["passes"] = (
        (results.mean_delta_nmse >= CFG["gate"]["minimum_nmse_drop"])
        & (results.positive_people / results.people >= CFG["gate"]["positive_people_fraction"])
    )
    return results


def admission(contrasts):
    band = "-".join(map(str, CFG["eeg"]["primary_band_hz"]))
    core = contrasts[contrasts.band.eq(band) & contrasts.method.ne("paired")]
    return {
        rep: bool(len(x := core[core.representation.eq(rep)]) == len(METHODS) - 1 and x.passes.all())
        for rep in REPS
    }


def partition(ledger, task, split):
    eligible = paired_ledger(ledger)
    keep = eligible[eligible.task.eq(task) & eligible.split.eq(split)].copy()
    if not len(keep):
        raise ValueError("no admissible source pairs")
    omitted = ledger[ledger.task.eq(task) & ledger.split.eq(split) & ~ledger.id.isin(keep.id)]
    keep["panel_index"] = keep.index
    keep["donor_id"] = ledger.id.iloc[keep.donor].to_numpy()
    return keep.reset_index(drop=True), omitted.copy()


@torch.inference_mode()
def materialize(split, ledger, pairs, parent_nets, gain):
    all_rows = ledger[ledger.split.eq(split)]
    idx = pd.Index(all_rows.index).get_indexer(pairs.panel_index)
    if (idx < 0).any():
        raise ValueError("event payload is outside its declared split")
    path = fixed.PANEL_DIR / f"{split}.npz"
    with np.load(path, allow_pickle=False) as raw:
        np.testing.assert_array_equal(raw["events"], all_rows.id)
        eeg, hb = [torch.from_numpy(raw[key][idx]) for key in ("eeg", "hb")]
        scale = torch.from_numpy(raw["scale"][idx])
    context, y, interpolated = eeg_features(eeg * scale[:, 0, :, None, None])
    hb = observed_view(hb, torch.zeros(hb.shape[:3], dtype=torch.bool), 1, hb.new_ones(SITES))
    arrays = {
        "context": context, "measured": y, "linear": interpolated,
        "raw": hb_features(hb * (scale[:, 1] / gain)[:, :, None, None]),
    }
    for seed, net in parent_nets.items():
        with np.load(fixed.parent_dir(seed) / "tokens.npz", allow_pickle=False) as pred:
            np.testing.assert_array_equal(pred["events"], ledger.id)
            ids = pred["ids"][pairs.panel_index.to_numpy(), 2:]
        vectors = [net.branches[branch]["quantizer"].codebook.detach() for branch in "SO"]
        keyed = fixed.code_vectors(vectors, ids)
        arrays[f"id_{seed}"] = torch.stack(keyed, dim=-2).numpy()
        continuous = []
        batch = CFG["resources"]["inference_batch"]
        for wave in hb.split(batch):
            z = net.encode_continuous(wave.flatten(0, 1))
            continuous.append(torch.stack([z[k].reshape(*wave.shape[:3], -1) for k in "SO"], dim=-2).numpy())
        arrays[f"latent_{seed}"] = np.concatenate(continuous)
        arrays[f"source_ids_{seed}"] = ids
    if not all(np.isfinite(value).all() for value in arrays.values()):
        raise ValueError("nonfinite waveform, target or source representation")
    return arrays


def init_worker(meta, arrays):
    global WORKER_INPUT
    WORKER_INPUT = (meta, arrays)


def score_job(rep, site, include_dev):
    return fitting_site(*WORKER_INPUT, rep, site, include_dev)


def plot_cases(folder, meta, arrays, predicted):
    actual = arrays["measured"]
    raw = predicted["raw"]
    candidates = np.arange(len(meta))
    fixed_idx = candidates[0]
    random_idx = np.random.default_rng(61205).choice(candidates[1:])
    squared = (raw[:, METHODS.index("paired"), ..., ALPHA] - actual[..., ALPHA]) ** 2
    worst = next(i for i in np.argsort(-squared.mean((1, 2))) if i not in (fixed_idx, random_idx))
    cases = dict(fixed=fixed_idx, random=random_idx, difficult=worst)
    fig, axes = plt.subplots(3, 2, figsize=(11, 8), sharex="col", sharey="col", layout="constrained")
    slot_time = CFG["support"]["start_s"] + 2 * np.arange(SLOTS) + 1
    site = 0
    arms = ("paired", "eeg_only", "eeg_capacity", "donor_input")
    for (category, event), (left, right) in zip(cases.items(), axes, strict=True):
        left.plot(slot_time[HIDDEN], actual[event, site, :, ALPHA], "ko-", label="Measured")
        left.plot(slot_time[VISIBLE], arrays["context"][event, site, :, ALPHA], "kx", label="Visible input")
        for arm in arms:
            left.plot(slot_time[HIDDEN], raw[event, METHODS.index(arm), site, :, ALPHA], ".--", label=arm)
        donor = int(meta.donor_index.iloc[event])
        for color, name in enumerate(CFG["hb"]["colors"]):
            line = right.plot(slot_time, arrays["raw"][event, site, :, color], label=f"Paired {name}")[0]
            right.plot(slot_time, arrays["raw"][donor, site, :, color], "--", color=line.get_color(),
                       label=f"Donor {name}")
        left.set_title(f"{category} · {meta.subject.iloc[event]} · EEG site 1")
        right.set_title(f"{meta.subject.iloc[event]} · Hb site 1")
        left.set_ylabel("EEG α band energy (dB)")
        right.set_ylabel("Hb slot mean (native scale)")
    axes[0, 0].legend(ncol=2, fontsize=8)
    axes[0, 1].legend(ncol=2, fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("Seconds relative to marker, slot center")
    fig.savefig(folder / "cases.png", dpi=180)
    plt.close(fig)
    return {name: meta.id.iloc[i] for name, i in cases.items()}


def score_task(folder, task, ledger, parent_nets, record, include_dev):
    meta_parts, data_parts, omitted_parts = [], [], []
    splits = fixed.SPLITS if include_dev else ("train",)
    for split in splits:
        pairs, omitted = partition(ledger, task, split)
        arrays = materialize(split, ledger, pairs, parent_nets, record["gains"][task])
        meta_parts.append(pairs)
        data_parts.append(arrays)
        omitted_parts.append(omitted)
    meta = pd.concat(meta_parts, ignore_index=True)
    meta["donor_index"] = pd.Index(meta.id).get_indexer(meta.donor_id)
    if (meta.donor_index < 0).any():
        raise ValueError("donor is missing from the paired event denominator")
    arrays = {name: np.concatenate([part[name] for part in data_parts]) for name in data_parts[0]}
    del data_parts
    held = meta.split.eq(splits[-1]).to_numpy()
    query_meta = meta.loc[held].reset_index(drop=True)
    query_arrays = {k: v[held] for k, v in arrays.items()}
    context = get_context("fork")
    with ProcessPoolExecutor(max_workers=CFG["resources"]["workers"], mp_context=context,
                             initializer=init_worker, initargs=(meta, arrays)) as executor:
        futures = [executor.submit(score_job, rep, site, include_dev) for rep in REPS for site in range(SITES)]
        completed = [f.result() for f in futures]
    folder.mkdir(parents=True, exist_ok=True)
    query_meta.to_csv(folder / "events.csv", index=False)
    pd.concat(omitted_parts, ignore_index=True).to_csv(folder / "missing_donor.csv", index=False)
    scores, predictions, scales, tuning = [], {}, {}, []
    for rep in REPS:
        rows = [row for row in completed if row[0] == rep]
        predictors = np.stack([row[2] for row in rows], axis=2)
        scale = np.stack([row[3] for row in rows], axis=1)
        scores.append(person_scores(query_meta, predictors, query_arrays["measured"], scale, task, rep))
        predictions[rep] = predictors
        scales[f"{rep}_scale"] = scale
        tuning.extend(dict(representation=rep, site=row[1], folds=row[4]) for row in rows)
    scores = pd.concat(scores, ignore_index=True)
    contrasts = compare(scores)
    scores.to_csv(folder / "people.csv", index=False)
    contrasts.to_csv(folder / "contrasts.csv", index=False)
    fixed.base.save(folder / "tuning.json", tuning)
    save_npz_atomic(folder / "predictions.npz", **predictions, **scales,
                    measured=query_arrays["measured"], method=np.asarray(METHODS),
                    events=query_meta.id.to_numpy(dtype=str))
    # Each evaluated split is internally contiguous in the assembled meta; make local donor indices.
    query_meta["donor_index"] = pd.Index(query_meta.id).get_indexer(query_meta.donor_id)
    cases = plot_cases(folder, query_meta, query_arrays, predictions)
    keep = pd.Index(query_meta.id).get_indexer(list(cases.values()))
    donor = query_meta.donor_index.to_numpy()[keep]
    traces = {f"{rep}_paired": query_arrays[rep][keep] for rep in REPS}
    traces.update({f"{rep}_donor": query_arrays[rep][donor] for rep in REPS})
    for seed in SEEDS:
        ids = query_arrays[f"source_ids_{seed}"]
        traces[f"ids_{seed}_paired"] = ids[keep]
        traces[f"ids_{seed}_donor"] = ids[donor]
    save_npz_atomic(folder / "cases.npz", **traces, id=np.asarray(list(cases.values())),
                    category=np.asarray(list(cases)), donor_id=query_meta.id.iloc[donor].to_numpy(dtype=str))
    result = dict(status="completed", task=task, events=len(query_meta), people=query_meta.subject.nunique(),
                  train_people=meta.loc[meta.split.eq("train"), "subject"].nunique(), admission=admission(contrasts),
                  mode="validation" if include_dev else "train_oof", cases=cases)
    fixed.base.save(folder / "done.json", result)
    return result


def synthetic():
    rng = np.random.default_rng(61205)
    n = 216
    people = np.repeat([f"p{i:02d}" for i in range(18)], 12)
    donor = np.arange(n).reshape(-1, 12)[:, np.roll(np.arange(12), 6)].ravel()
    meta = pd.DataFrame(dict(subject=people, split="train", donor_index=donor))
    contextual = rng.normal(size=(n, SITES, len(VISIBLE), len(BANDS)))
    baseline = np.repeat(contextual[:, :, 0:1] * 4, len(HIDDEN), axis=2)
    raw = rng.normal(size=(n, SITES, SLOTS, 6))
    measured = baseline + 0.05 * rng.normal(size=baseline.shape)
    measured[..., ALPHA] += 5 * raw[:, :, GAP, 0]
    arrays = dict(context=contextual, measured=measured, linear=baseline, raw=raw)
    fits = [fitting_site(meta, arrays, "raw", site, False) for site in range(SITES)]
    estimations = np.stack([x[2] for x in fits], axis=2)
    scales = np.stack([x[3] for x in fits], axis=1)
    contrasts = compare(person_scores(meta, estimations, measured, scales, "synthetic", "raw"))
    if not admission(contrasts)["raw"]:
        raise AssertionError("nested scorer missed the planted site/time source")
    cleared = {**arrays, "raw": rng.permutation(raw)}
    fits = [fitting_site(meta, cleared, "raw", site, False) for site in range(SITES)]
    null_scores = compare(person_scores(meta, np.stack([x[2] for x in fits], axis=2), measured,
                                        np.stack([x[3] for x in fits], axis=1), "synthetic_null", "raw"))
    if admission(null_scores)["raw"]:
        raise AssertionError("nested scorer gives a pass without an aligned source")
    band = "-".join(map(str, CFG["eeg"]["primary_band_hz"]))
    return dict(status="passed", positive=contrasts[contrasts.band.eq(band)].to_dict("records"),
                independent_null=null_scores[null_scores.band.eq(band)].to_dict("records"))


def identity():
    return {
        "public_panel": fixed.panel_identity(), "config_sha256": file_sha256(CONFIG),
        "head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "parent_sources": {str(seed): {name: file_sha256(fixed.parent_dir(seed) / name)
                                       for name in ("weights.pt", "tokens.npz", "done.json")} for seed in SEEDS},
        "code": {name: file_sha256(Path(__file__).with_name(name)) for name in
                 (Path(__file__).name, "train_fixed_span_reader.py", "score_four_stream_masked_physiology.py")},
    }


def run():
    with owner_lock(OUT):
        start = time.monotonic()
        terminal = OUT / "summary.json"
        provenance = identity()
        resolved = OUT / "resolved.json"
        if resolved.exists() and json.loads(resolved.read_text()) != provenance:
            raise ValueError("resume would mix changed source, contract or parent identities")
        if terminal.exists():
            if json.loads(terminal.read_text())["status"] != "completed":
                raise ValueError("invalid terminal record")
            return
        fixed.base.save(resolved, provenance)
        synthetic_path = OUT / "synthetic.json"
        if not synthetic_path.is_file() or json.loads(synthetic_path.read_text())["status"] != "passed":
            raise ValueError("the frozen scorer requires the completed synthetic check")
        ledger = fixed.ledger()
        panel_identity = fixed.panel_identity()
        record = fixed.base.read(fixed.PANEL_DIR / "panel.json")
        if record["status"] != "completed" or record["identity"] != panel_identity:
            raise ValueError("fixed public measurement panel identity changed")
        nets = {}
        for seed in SEEDS:
            lineage = fixed.base.read(fixed.parent_dir(seed) / "done.json")
            if lineage["gains"] != record["gains"]:
                raise ValueError("retained parents do not share the physical source transform")
            nets[seed] = fixed.load_parent(seed).nets[1]
        stages = {}
        for stage in ("train_oof", "validation"):
            if stage == "validation" and not all(
                stages["train_oof"][PRIMARY]["admission"][key] for key in CFG["gate"]["admission_representations"]
            ):
                break
            stages[stage] = {}
            for task in TASKS:
                folder = OUT / stage / task
                done = folder / "done.json"
                if done.exists():
                    needed = ("predictions.npz", "people.csv", "contrasts.csv", "tuning.json", "events.csv", "cases.npz")
                    if not all((folder / name).is_file() for name in needed):
                        raise ValueError("completed split references missing evidence")
                    result = json.loads(done.read_text())
                else:
                    result = score_task(folder, task, ledger, nets, record, stage == "validation")
                stages[stage][task] = result
                print(f"{stage} {task}: {result['admission']} ({time.monotonic() - start:.1f} s elapsed)", flush=True)
        fixed.base.save(terminal, dict(status="completed", stages=stages, stage_advanced="validation" in stages,
                                       scientific_verdict="screen_only", elapsed_s=time.monotonic() - start))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("synthetic", "run"))
    args = parser.parse_args()
    validate()
    torch.set_num_threads(CFG["resources"]["threads"])
    with threadpool_limits(limits=CFG["resources"]["threads"]):
        if args.stage == "synthetic":
            result = synthetic()
            OUT.mkdir(exist_ok=True, parents=True)
            fixed.base.save(OUT / "synthetic.json", result)
            print("positive and independent-source null synthetic checks passed")
        else:
            run()


if __name__ == "__main__":
    main()
