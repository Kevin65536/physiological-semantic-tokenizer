"""Evaluate held measured Hb slopes from the public four-site paired panel."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from sklearn.model_selection import GroupKFold
import torch
import yaml

import train_fixed_span_reader as fixed
from evaluate_four_stream_paths import samples_in_units
from run_dual_component_tokenizer import owner_lock
from score_four_stream_physical_pairing import BANDS, paired_ledger, slope
from src.analysis.dual_component_tokenizer import eeg_residual_band_energy
from src.foundation.typed_span import observed_view
from src.utils.io import file_sha256, save_npz_atomic, write_json


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "experiments/configs/physiology_semantic_tokenizer/four_stream_masked_physiology_v2.yaml"
CFG = yaml.safe_load(CONFIG.read_text())
OUT = ROOT / CFG["output"]
SITES = CFG["support"]["sites"]
SLOTS = CFG["support"]["slots"]
HIDDEN = slice(*CFG["support"]["hidden_hb_slots"])
SHOWN = np.delete(np.arange(SLOTS), np.arange(HIDDEN.start, HIDDEN.stop))
TARGET_SLOTS = np.arange(HIDDEN.start, HIDDEN.stop)
SHIFTS = dict(circular_minus_3=-3, circular_plus_3=3)
SWAP = CFG["interventions"]["source_site_permutation"]
COLORS = ("HbO", "HbR")
PAIR_WITNESSES = ("donor_input", *SHIFTS, "spatial_swap")
REFS = tuple(CFG["references"])
PREDICTORS = ("paired", *REFS)
DEPLOYMENTS = (
    ("hb_only", ("hb_only",)),
    ("equal_width_hb", ("equal_width_hb",)),
    ("donor_fit_and_input", ("donor_fit_and_input",)),
    ("paired", ("paired", *PAIR_WITNESSES)),
)


def validate():
    if (CFG["scope"] != dict(splits=["train", "validation"], test="forbidden", protected="forbidden")
            or CFG["support"] != dict(start_s=-5, slots=15, slot_seconds=2, sites=4, hidden_hb_slots=[4, 10])
            or CFG["parent_seed"] != fixed.CFG["parent_seed"]
            or CFG["interventions"] != dict(circular_slots=list(SHIFTS.values()),
                                             source_site_permutation=[1, 0, 3, 2], disjoint_donor_seconds=30)
            or set(REFS) != {"linear_visible_hb", *(a for _, arms in DEPLOYMENTS for a in arms if a != "paired")}
            or set(CFG["tasks"].values()) - set(fixed.TASKS)
            or not 1 <= CFG["resources"]["workers"] <= 8):
        raise ValueError("masked physiology contract changed")


def mask_hb(raw):
    hidden = torch.zeros(raw.shape[:-1], dtype=torch.bool, device=raw.device)
    hidden[..., HIDDEN] = True
    return observed_view(raw, hidden, 1, raw.new_ones(SITES)), hidden


def hb_features(raw):
    """Visible-only Hb features and interpolant, plus separately computed scoring labels."""
    shown, _ = mask_hb(raw)
    shown = shown.reshape(*shown.shape[:3], 20, 2)
    colors = raw.reshape(*raw.shape[:3], 20, 2)
    past = shown[:, :, SHOWN]
    context = torch.cat((past.mean(-2), slope(past, 10), past.std(-2, correction=0)), -1)
    earlier = shown[:, :, HIDDEN.start - 1, -1]
    later = shown[:, :, HIDDEN.stop, 0]
    duration = (20 * len(TARGET_SLOTS) + 1) / 10
    linear_slope = ((later - earlier) / duration).unsqueeze(-2).expand(-1, -1, len(TARGET_SLOTS), -1)
    target = slope(colors[:, :, HIDDEN], 10)
    return context.numpy(), target.numpy(), linear_slope.numpy()


def source_alternates(source, donor):
    """Intact mismatch, joint circular shifts, and native-site exchange at fixed coordinates."""
    return {
        "paired": source,
        "donor_input": source[donor],
        **{name: np.roll(source, shift, axis=2) for name, shift in SHIFTS.items()},
        "spatial_swap": source[:, SWAP],
    }


def panel_for_task(meta, arrays, task):
    selected = paired_ledger(meta)
    selected = selected.loc[selected.task.eq(task)].copy()
    indices = selected.index.to_numpy()
    if not len(indices):
        raise ValueError(f"no complete disjoint pairs for {task}")
    lookup = pd.Series(np.arange(len(indices)), index=indices)
    selected["donor_index"] = lookup.loc[selected.donor].to_numpy()
    selected["donor_id"] = meta.loc[selected.donor, "id"].to_numpy()
    selected["event_index"] = indices
    return selected.reset_index(drop=True), {name: value[indices] for name, value in arrays.items()}


def scale_inputs(fit, query):
    sd = fit.std(0)
    return (query - fit.mean(0)) / np.where(sd > 1e-10, sd, 1)


def projected_sources(source, train):
    """Per-branch training-only PCA fitted on local source site and slot samples."""
    if source.ndim == 3:
        return source
    result = []
    for value in np.moveaxis(source, -2, 0):
        fit = value[train].reshape(-1, value.shape[-1]).astype(np.float64)
        mean = fit.mean(0)
        fit -= mean
        _, directions = np.linalg.eigh(fit.T @ fit)
        result.append((value - mean) @ directions[:, -CFG["probe"]["pca_per_eeg_branch"]:])
    return np.concatenate(result, -1)


def designs(context, source, train):
    context = scale_inputs(context[train], context)
    values = {}
    # Shape is equal in every source arm. Standardization for interventions is
    # inherited from the matching training arm, including for a spatial swap.
    for name, value in source.items():
        columns = value.reshape(len(context), -1)
        values[name] = np.column_stack((context, scale_inputs(
            columns[train] if name == "donor_fit_and_input" else source["paired"][train].reshape(len(train), -1),
            columns,
        )))
    width = values["paired"].shape[1] - context.shape[1]
    rows, cols = np.tril_indices(context.shape[1], k=-1)
    quadratic = context ** 2
    n_products = width - context.shape[1]
    if not 0 <= n_products <= len(rows):
        raise ValueError("equal-width target context cannot be represented")
    if n_products:
        take = np.linspace(0, len(rows) - 1, n_products, dtype=int)
        quadratic = np.column_stack((quadratic, context[:, rows[take]] * context[:, cols[take]]))
    return dict(values, hb_only=context,
                equal_width_hb=np.column_stack((context, scale_inputs(quadratic[train], quadratic))))


def ridge_predictions(fitting, targets, held, penalties):
    """Shared exact ridge system for multi-output slope prediction."""
    x_mean = fitting.mean(0)
    y_mean = targets.mean(0)
    x = fitting - x_mean
    y = targets - y_mean
    if x.shape[1] <= len(x):
        gram, rhs = x.T @ x, x.T @ y
        query = held - x_mean
    else:
        gram, rhs = x @ x.T, y
        query = (held - x_mean) @ x.T
    result = []
    for penalty in penalties:
        regularized = gram.copy()
        regularized.flat[::len(gram) + 1] += penalty * len(x)
        result.append(query @ cho_solve(cho_factor(regularized, check_finite=False), rhs,
                                         check_finite=False) + y_mean)
    return np.stack(result)


def folds(indices, people, count):
    return [(indices[a], indices[b])
            for a, b in GroupKFold(count).split(indices, groups=people[indices])]


def residual_predictions(context, source, residual, train, held, site, penalties):
    parts = {name: values[:, site] for name, values in source.items()}
    # Shared local basis across source conditions ensures coordinate changes are
    # performed in source space, before any fitted transform is applied.
    if parts["paired"].ndim == 4:
        combined = np.concatenate(list(parts.values()), axis=0)
        projected = projected_sources(combined, train)
        parts = dict(zip(parts, np.split(projected, len(parts)), strict=True))
    x = designs(context, parts, train)
    fit = residual[train].reshape(len(train), -1)
    result = {}
    for fitting, querying in DEPLOYMENTS:
        values = np.concatenate([x[name][held] for name in querying])
        predicted = ridge_predictions(x[fitting][train], fit, values, penalties)
        shape = len(penalties), len(querying), len(held), len(TARGET_SLOTS), 2
        result.update(zip(querying, np.moveaxis(predicted.reshape(shape), 1, 0), strict=True))
    return result


def target_scale(target, fit):
    sd = target[fit].astype(np.float64).std(axis=(0, 1))
    if not (np.isfinite(sd) & (sd > 0)).all():
        raise ValueError("target slope variation is missing in the fit partition")
    return sd


def fit_site(meta, context, source, target, linear, site):
    people = meta.subject.to_numpy()
    train = np.flatnonzero(meta.split.eq("train"))
    dev = np.flatnonzero(meta.split.eq("validation"))
    settings = CFG["probe"]
    penalties = settings["ridge_fraction"]
    outer = folds(train, people, settings["outer_person_folds"])
    target, linear = target[:, site], linear[:, site]
    context = context[:, site].reshape(len(people), -1).astype(np.float64)
    residual = target - linear
    result = np.empty((len(meta), len(PREDICTORS), len(TARGET_SLOTS), 2), dtype=np.float32)
    scales = np.empty((len(meta), 2), dtype=np.float64)
    tuning = []
    for fold, (fit, held) in enumerate([*outer, (train, dev)]):
        checks = {arm: [] for arm, _ in DEPLOYMENTS}
        for inner_fit, inner_held in folds(fit, people, settings["inner_person_folds"]):
            pred = residual_predictions(context, source, residual, inner_fit, inner_held, site, penalties)
            sd = target_scale(target, inner_fit)
            for arm in checks:
                event_nmse = (((pred[arm] - residual[inner_held]) / sd) ** 2).mean(axis=(-1, -2))
                checks[arm].extend(event_nmse[:, people[inner_held] == person].mean(1)
                                   for person in np.unique(people[inner_held]))
        best = {arm: int(np.array(rows).mean(0).argmin()) for arm, rows in checks.items()}
        selected = sorted(set(best.values()))
        pred = residual_predictions(context, source, residual, fit, held, site, [penalties[k] for k in selected])
        for arm, test_arms in DEPLOYMENTS:
            index = selected.index(best[arm])
            for test_arm in test_arms:
                result[held, PREDICTORS.index(test_arm)] = linear[held] + pred[test_arm][index]
        result[held, PREDICTORS.index("linear_visible_hb")] = linear[held]
        scales[held] = target_scale(target, fit)
        tuning.append(dict(fold=fold if fold < len(outer) else -1, site=site,
                           penalty={arm: penalties[index] for arm, index in best.items()},
                           inner_person_nmse={arm: np.array(rows).mean(0).tolist() for arm, rows in checks.items()}))
    if not (np.isfinite(result).all() and np.isfinite(scales).all()):
        raise ValueError("nonfinite slope prediction")
    return result, scales, tuning


def evaluate_errors(meta, prediction, measured, scale, task, representation, names=REFS):
    methods = ("paired", *names)
    error = ((prediction - measured[:, None]) / scale[:, None, :, None]) ** 2
    if prediction.shape[1] != len(methods) or not np.isfinite(error).all():
        raise ValueError("unscorable measured attributes or inconsistent references")
    rows = []
    for (split, subject), group in meta.groupby(["split", "subject"], sort=True):
        take = error[group.index]
        for method, values in zip(methods, np.moveaxis(take, 1, 0), strict=True):
            for site in ["all", *range(SITES)]:
                per_color = values.mean(axis=(0, 1, 2)) if site == "all" else values[:, site].mean(axis=(0, 1))
                reference = take[:, 0].mean(axis=(0, 1, 2)) if site == "all" else take[:, 0, site].mean(axis=(0, 1))
                for color, err, base in zip((*COLORS, "both"), (*per_color, per_color.mean()),
                                            (*reference, reference.mean()), strict=True):
                    rows.append(dict(task=task, representation=representation, split=split, subject=subject,
                                     events=len(group), site=site, color=color, method=method,
                                     nmse=float(err), paired_nmse=float(base), delta_nmse=float(err - base)))
    return pd.DataFrame(rows)


def signed_errors_in_units(meta, prediction, measured, task, representation, names=REFS):
    unit = "µM/s" if task == "wg" else "relative Hb/s"
    error = prediction - measured[:, None]
    rows = []
    for (split, subject), group in meta.groupby(["split", "subject"], sort=True):
        take = error[group.index]
        for method, values in zip(("paired", *names), np.moveaxis(take, 1, 0), strict=True):
            for site in range(SITES):
                for color, residual in zip(COLORS, values[:, site].transpose(2, 0, 1), strict=True):
                    rows.append(dict(task=task, representation=representation, split=split, subject=subject,
                                     site=site, color=color, method=method, units=unit, events=len(group),
                                     signed_mean_error=float(residual.mean()),
                                     mae=float(np.abs(residual).mean()), rmse=float(np.sqrt((residual**2).mean()))))
    return pd.DataFrame(rows)


def contrasts(people):
    gate = CFG["thresholds"]
    keys = ["task", "representation", "split", "site", "color", "method"]
    result = people.groupby(keys, sort=False).agg(
        people=("subject", "size"), events=("events", "sum"), mean_nmse=("nmse", "mean"),
        mean_delta_nmse=("delta_nmse", "mean"), median_delta_nmse=("delta_nmse", "median"),
        positive_people=("delta_nmse", lambda value: int((value > 0).sum())),
    ).reset_index()
    result["passes_engineering_threshold"] = (
        result.mean_delta_nmse.ge(gate["paired_nmse_reduction"])
        & (result.positive_people / result.people).ge(gate["positive_people_fraction"])
    )
    return result


def initialize_probe(meta, arrays):
    global WORKER_PANEL
    WORKER_PANEL = meta, arrays


def fit_site_job(representation, site):
    meta, arrays = WORKER_PANEL
    variants = source_alternates(arrays[representation], meta.donor_index.to_numpy())
    variants["donor_fit_and_input"] = variants["donor_input"]
    return fit_site(meta, arrays["context"], variants, arrays["measured"], arrays["linear"], site)


@torch.inference_mode()
def materialize(data, nets, ids, indices):
    meta = data["m"].iloc[indices]
    context, measured, linear = hb_features(samples_in_units(
        data["raw"][1][indices], data["scale"][indices, 1], meta, 1, data))
    raw, latent = [], []
    batch = CFG["resources"]["batch"]
    for lo in range(0, len(indices), batch):
        take = indices[lo:lo + batch]
        eeg = data["raw"][0][take]
        eeg_native = samples_in_units(eeg, data["scale"][take, 0], data["m"].iloc[take], 0, data)
        band = 10 * eeg_residual_band_energy(eeg_native, BANDS).clamp_min(1e-20).log10()
        rms = 10 * eeg_native.square().mean(-1).clamp_min(1e-20).log10()
        raw.append(torch.cat((band, rms[..., None]), -1).numpy())
        values = nets[0].encode_continuous(eeg.flatten(0, 1))
        latent.append(torch.stack([values[b].reshape(*eeg.shape[:3], -1) for b in "SO"], -2).numpy())
    vectors = fixed.code_vectors(fixed.load_books(nets)[0], ids[indices, :2])
    return dict(context=context, measured=measured, linear=linear, raw=np.concatenate(raw),
                latent=np.concatenate(latent), id=torch.stack(vectors, dim=-2).numpy())


def audit_raw(folder, meta, arrays, predicted):
    import matplotlib.pyplot as plt

    dev = np.flatnonzero(meta.split.eq("validation"))
    rng = np.random.default_rng(61201)
    index = PREDICTORS.index("hb_only")
    loss = ((predicted[dev, index] - arrays["measured"][dev]) ** 2).mean((1, 2, 3))
    random = rng.choice(dev[1:])
    worst = next(i for i in dev[np.argsort(-loss, kind="stable")] if i not in (dev[0], random))
    cases = dict(fixed=dev[0], random=random, difficult=worst)
    m = len(cases)
    fig, axes = plt.subplots(m, 2, figsize=(10, 2.6 * m), layout="constrained")
    secs = CFG["support"]["start_s"] + 2 * TARGET_SLOTS + 1
    for row, (case, index) in enumerate(cases.items()):
        instance = meta.iloc[index]
        names = fixed.expanded.CFG["sites"][instance.task][1]
        for j, (ax, color) in enumerate(zip(axes[row], COLORS, strict=True)):
            ax.plot(secs, arrays["measured"][index, 0, :, j], "o-k", label="Measured")
            arms = [("paired", "Paired EEG", "o-", "#0072B2"),
                    ("hb_only", "Hb-only", "s--", "#E69F00"),
                    ("donor_input", "Donor EEG", "^:", "#009E73"),
                    ("linear_visible_hb", "Linear Hb", "d-.", "#CC79A7")]
            for arm, name, style, hue in arms:
                ax.plot(secs, predicted[index, PREDICTORS.index(arm), 0, :, j], style, color=hue,
                        markersize=3, label=name)
            ax.set(title=f"{case}, {instance.subject} · {names[0]} · {color}",
                   xlabel="Hidden slot center relative to event (s)", ylabel="Cache Hb units / s")
    axes[0, 0].legend(ncol=2, fontsize=8, loc="best")
    fig.savefig(folder / "raw_slope_examples.png", dpi=220)
    plt.close(fig)
    write_json(folder / "raw_slope_cases.json", {key: meta.id.iloc[index] for key, index in cases.items()})


def result_gate(table, refs):
    major = table.query("site == 'all' and color == 'both'")
    subset = major[major.method.isin(refs)]
    result = []
    for (task, representation), group in subset.groupby(["task", "representation"], sort=False):
        row = dict(task=task, representation=representation)
        for key, partition in group.groupby("split"):
            row[key] = bool(len(partition) == len(refs) and partition.passes_engineering_threshold.all())
        result.append(row)
    return result


def run_spot_probe(data, nets, ids, task, folder):
    folder.mkdir(exist_ok=True, parents=True)
    meta = data["m"]
    pairs, _ = panel_for_task(meta, {}, task)
    indices = pairs.event_index.to_numpy()
    arrays = materialize(data, nets, ids, indices)
    pairs.to_csv(folder / "events.csv", index=False)
    meta.loc[meta.task.eq(task) & ~meta.index.isin(indices)].to_csv(folder / "missing_donor.csv", index=False)
    fields = dict(measured=arrays["measured"], events=pairs.id.to_numpy(dtype=str),
                  predictors=np.asarray(PREDICTORS, dtype=str))
    people, units, tuning = [], [], []
    reps = CFG["probe"]["representations"]
    with ProcessPoolExecutor(max_workers=CFG["resources"]["workers"], mp_context=get_context("fork"),
                             initializer=initialize_probe, initargs=(pairs, arrays)) as executor:
        jobs = {(representation, site): executor.submit(fit_site_job, representation, site)
                for representation in reps for site in range(SITES)}
        for representation in reps:
            results = [jobs[representation, site].result() for site in range(SITES)]
            predicted = np.stack([value[0] for value in results], axis=2)
            scale = np.stack([value[1] for value in results], axis=1)
            fields.update({representation: predicted, f"{representation}_scale": scale})
            people.append(evaluate_errors(pairs, predicted, arrays["measured"], scale, task, representation))
            units.append(signed_errors_in_units(pairs, predicted, arrays["measured"], task, representation))
            tuning.extend(dict(representation=representation, **row) for value in results for row in value[2])
    people = pd.concat(people, ignore_index=True)
    comparison = contrasts(people)
    people.to_csv(folder / "people.csv", index=False)
    pd.concat(units, ignore_index=True).to_csv(folder / "unit_errors.csv", index=False)
    comparison.to_csv(folder / "contrasts.csv", index=False)
    save_npz_atomic(folder / "predictions.npz", **fields)
    write_json(folder / "train_tuning.json", tuning)
    audit_raw(folder, pairs, arrays, fields["raw"])
    return dict(task=task, events={key: int(value) for key, value in pairs.split.value_counts().items()},
                screen=result_gate(comparison, REFS))


def synthetic():
    """Same workflow with deliberately planted site- and time-specific source structure."""
    rng = np.random.default_rng(61201)
    n = 192
    meta = pd.DataFrame(dict(subject=np.repeat([f"p{i:02d}" for i in range(16)], 12),
                             split=np.repeat(["train", "validation"], [144, 48])))
    donor = np.arange(n).reshape(-1, 12)[:, np.roll(np.arange(12), 6)].ravel()
    raw = rng.normal(size=(n, SITES, SLOTS, len(BANDS) + 1)).astype(np.float32)
    hb = torch.from_numpy(rng.normal(size=(n, SITES, SLOTS, 40)).astype(np.float32))
    context, original, linear = hb_features(hb)
    measured = linear + 5 * raw[:, :, HIDDEN, :2] + 0.05 * original
    alternatives = source_alternates(raw, donor)
    alternatives["donor_fit_and_input"] = alternatives["donor_input"]
    cases = [fit_site(meta, context, alternatives, measured, linear, site) for site in range(SITES)]
    predictions = np.stack([value[0] for value in cases], axis=2)
    scales = np.stack([value[1] for value in cases], axis=1)
    table = contrasts(evaluate_errors(meta, predictions, measured, scales, "synthetic", "raw"))
    major = table.query("site == 'all' and color == 'both'")
    expected = result_gate(table, REFS)
    if not all(row[split] for row in expected for split in ("train", "validation")):
        raise AssertionError(f"planted site- and time-specific pairing was missed: {expected}")
    return dict(status="passed", reference_deltas=major[major.method.isin(REFS)].to_dict("records"))


def config_record():
    return dict(config=CFG, config_sha256=file_sha256(CONFIG), source_sha256=file_sha256(Path(__file__)),
                panel=fixed.panel_identity())


def load_panel():
    data = fixed.load_panel()
    parent = fixed.load_parent(CFG["parent_seed"])
    identity = json.dumps(fixed.panel_identity(), sort_keys=True)
    return data, parent.nets, fixed.reference_ids(identity, data)


def run_probe():
    folder = OUT / "probe"
    with owner_lock(folder):
        start = time.monotonic()
        resolved = folder / "resolved.json"
        identity = config_record()
        if resolved.is_file():
            if fixed.base.read(resolved) != identity:
                raise ValueError("existing measured replay has another source or contract identity")
        else:
            write_json(resolved, identity)
        data, nets, ids = load_panel()
        results = []
        for task in CFG["tasks"].values():
            evidence = folder / task
            if (evidence / "done.json").is_file():
                result = fixed.base.read(evidence / "done.json")
                if (result["identity"] != identity or not all(
                        file_sha256(evidence / name) == expected for name, expected in result["artifacts"].items())):
                    raise ValueError("existing task result has a source, contract or evidence mismatch")
            else:
                result = run_spot_probe(data, nets, ids, task, evidence)
                result["identity"] = identity
                result["artifacts"] = {name: file_sha256(evidence / name) for name in (
                    "events.csv", "people.csv", "contrasts.csv", "unit_errors.csv", "predictions.npz",
                )}
                write_json(evidence / "done.json", result)
            results.append(result)
            print(f"{task} elapsed={time.monotonic() - start:.1f}s {result['screen']}", flush=True)
        write_json(folder / "summary.json", dict(status="completed", endpoints=results,
                                                 elapsed_wall_s=time.monotonic() - start))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["synthetic", "probe"])
    args = parser.parse_args()
    validate()
    torch.set_num_threads(CFG["resources"]["torch_threads"])
    if args.stage == "synthetic":
        print(json.dumps(synthetic(), indent=2))
    else:
        run_probe()


if __name__ == "__main__":
    main()
