"""Compare paired cross-modal prediction of measured attributes on the public four-site panel."""

import argparse
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
import torch
import yaml

from src.analysis.dual_component_tokenizer import eeg_residual_band_energy
from src.foundation.typed_span import observed_view, view_codes
from src.utils.io import file_sha256, save_npz_atomic, write_json


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "experiments/configs/physiology_semantic_tokenizer/four_stream_physical_pairing_v1.yaml"
CFG = yaml.safe_load(CONFIG.read_text())
OUT = ROOT / CFG["output"]
HISTORY = slice(*CFG["windows"]["history_slots"])
SOURCE = slice(*CFG["windows"]["source_slots"])
SCORE = [slice(*w) for w in CFG["windows"]["score_slots"]]
BANDS = CFG["attributes"]["eeg_bands_hz"]
TARGET_NAMES = (
    ["band_" + "-".join(map(str, band)) + "_dB" for band in BANDS] + ["rms_dB"],
    [c + "_slope_per_s" for c in CFG["attributes"]["hb_colors"]],
)
REFERENCES = ("history", "capacity", "pair_wrong", "wrong_pair", "wrong_wrong", "pair_spatial_swap")
SWAP = [1, 0, 3, 2]


def validate():
    if (
        CFG["scope"] != dict(splits=["train", "validation"], test="forbidden", protected="forbidden")
        or CFG["shape"] != dict(sites=4, slots=15, seconds_per_slot=2, start_s=-5, samples=[400, 40])
        or CFG["parent_seed"] != 17
        or HISTORY.start != 0
        or SOURCE.start < HISTORY.start
        or SOURCE.stop != HISTORY.stop
        or not all(HISTORY.stop <= w.start < w.stop <= 15 for w in SCORE)
        or not all(w.stop - w.start == 2 for w in SCORE)
        or CFG["readout"]["source_coordinates"] != 6
        or CFG["readout"]["person_folds"] < 2
        or min(CFG["readout"]["ridge"]) <= 0
        or not 0 < CFG["engineering_gate"]["positive_people_fraction"] <= 1
    ):
        raise ValueError("physical pairing protocol changed")


def slope(values, hz):
    t = torch.arange(values.shape[-2], dtype=values.dtype) / hz
    t -= t.mean()
    return (values * t[..., None]).sum(-2) / t.square().sum()


def attributes(eeg, hb):
    """Return within-slot history features and independent two-slot target attributes."""
    bands = 10 * eeg_residual_band_energy(eeg, BANDS).clamp_min(1e-20).log10()
    rms = 10 * eeg.square().mean(-1).clamp_min(1e-20).log10()
    voltage = torch.cat((bands, rms[..., None]), -1)
    colors = hb.reshape(*hb.shape[:-1], 20, 2)
    reference = colors[..., :HISTORY.stop, :, :].flatten(-3, -2)[..., :50, :].mean(-2)
    oxygen = torch.cat((colors.mean(-2) - reference[..., None, :],
                        slope(colors, 10), colors.std(-2, correction=0)), -1)
    targets_eeg = torch.stack([voltage[:, :, w].mean(-2) for w in SCORE], dim=2)
    targets_hb = torch.stack([slope(colors[:, :, w].flatten(-3, -2), 10) for w in SCORE], dim=2)
    return (voltage, oxygen), (targets_eeg, targets_hb)


@torch.inference_mode()
def token_source(net, waves, modality):
    """Mask in waveform space before applying the full 30-second encoder."""
    hidden = torch.arange(15).expand(waves.shape[:3]) >= SOURCE.stop
    wave = observed_view(waves, hidden, modality, torch.ones(4))
    values, ids = view_codes(net, wave)
    width = CFG["readout"]["source_coordinates"]
    features = []
    for branch, value in enumerate(values):
        rng = np.random.default_rng(CFG["readout"]["projection_seed"] + 2 * modality + branch)
        basis, _ = np.linalg.qr(rng.standard_normal((value.shape[-1], width // 2)))
        features.append(value[:, :, SOURCE] @ torch.as_tensor(basis, dtype=value.dtype))
    return torch.cat(features, -1), torch.stack(ids, 1)[..., SOURCE]


@torch.inference_mode()
def materialize(data, nets, ix):
    raws = [x[ix] for x in data["raw"]]
    scale = data["scale"][ix].clone()
    scale[:, 1] /= torch.tensor([data["gains"][task] for task in data["m"].task.iloc[ix]])[:, None]
    native = [x * scale[:, j, :, None, None] for j, x in enumerate(raws)]
    measured, targets = attributes(*native)
    blocks = {}
    for j in range(2):
        tokens, ids = token_source(nets[j], raws[j], j)
        blocks.update({
            f"history_{j}": measured[j][:, :, HISTORY].numpy(),
            f"raw_{j}": measured[j][:, :, SOURCE].numpy(),
            f"hard_{j}": tokens.numpy(),
            f"ids_{j}": ids.numpy().astype(np.uint16),
            f"targets_{j}": targets[j].numpy(),
        })
    if not all(np.isfinite(values).all() for values in blocks.values()):
        raise ValueError("nonfinite measurements or token features")
    return blocks


def feature_artifact(data, nets, ix, output):
    batch = CFG["resources"]["batch"]
    blocks = [materialize(data, nets, ix[k:k + batch]) for k in range(0, len(ix), batch)]
    result = {k: np.concatenate([v[k] for v in blocks]) for k in blocks[0]}
    save_npz_atomic(output, events=data["m"].id.iloc[ix].to_numpy(dtype=str), **result)
    return result


def paired_ledger(meta):
    """Use only ledger-permuted donors that preserve both clocks, split and people."""
    if (
        list(meta.index) != list(range(len(meta)))
        or meta.id.duplicated().any()
        or set(meta.split) != set(CFG["scope"]["splits"])
        or meta.groupby(["dataset", "subject"]).split.nunique().max() != 1
    ):
        raise ValueError("unverified public ledger")
    keep = meta.donor >= 0
    pairs = meta.loc[keep].copy()
    if sorted(pairs.donor.tolist()) != pairs.index.tolist():
        raise ValueError("donor mapping must permute admitted target rows")
    donor = meta.iloc[pairs.donor]
    keys = ["dataset", "task", "split", "subject", "record", "condition"]
    clocks = ["eeg_start", "hb_start"]
    if not np.array_equal(pairs[keys].to_numpy(), donor[keys].to_numpy()):
        raise ValueError("donor crosses a subject, record, condition or partition")
    if not (np.abs(pairs[clocks].to_numpy() - donor[clocks].to_numpy()) >= 30).all():
        raise ValueError("donor overlaps the complete event")
    return pairs


def flatz(values):
    return values.reshape(len(values), -1).astype(np.float64)


def design(history, source, donor):
    """Cross-modal and squared target-history arms have identical input width."""
    base = flatz(history)
    recent = flatz(history[:, :, SOURCE])
    cross = flatz(source)
    if cross.shape != recent.shape:
        raise ValueError("same-width source and history expansion required")
    return {
        "history": base,
        "capacity": np.column_stack((base, recent)),
        "pair": np.column_stack((base, cross)),
        "wrong": np.column_stack((base, cross[donor])),
        "spatial_swap": np.column_stack((base, flatz(source[:, SWAP]))),
    }


def standardized(x, train, capacity=False):
    """Fit all transforms on the current fitting subjects only."""
    scaler = StandardScaler().fit(x[train])
    z = scaler.transform(x)
    if capacity:
        columns = 4 * (SOURCE.stop - SOURCE.start) * CFG["readout"]["source_coordinates"]
        extra = z[:, -columns:] ** 2
        z[:, -columns:] = StandardScaler().fit(extra[train]).transform(extra)
    return z


def fit_outputs(designs, targets, train, held, penalty, fit, score):
    values = standardized(designs[fit], train, fit == "capacity")
    if fit == score:
        query = values[held]
    else:
        query = StandardScaler().fit(designs[fit][train]).transform(designs[score][held])
    scale = targets[train].std(axis=0)
    if not (np.isfinite(scale) & (scale > 0)).all():
        raise ValueError("flat or invalid output variance")
    mean = targets[train].mean(axis=0)
    model = Ridge(alpha=penalty, solver="cholesky").fit(values[train], (targets[train] - mean) / scale)
    return model.predict(query) * scale + mean, scale


def person_macro(errors, people):
    return np.array([errors[people == p].mean() for p in np.unique(people)])


def discrepancy(targets, predicted, scale):
    return np.square((targets - predicted) / scale)


def fit_partition(designs, targets, train, held, folds, people):
    """Select each base learner on within-training folds, then score a held partition."""
    penalties = CFG["readout"]["ridge"]
    methods = {
        "history": ("history", "history"),
        "capacity": ("capacity", "capacity"),
        "pair_pair": ("pair", "pair"),
        "pair_wrong": ("pair", "wrong"),
        "wrong_pair": ("wrong", "pair"),
        "wrong_wrong": ("wrong", "wrong"),
        "pair_spatial_swap": ("pair", "spatial_swap"),
    }
    train_designs = dict.fromkeys(v[0] for v in methods.values())
    selection, tuning = {}, {}
    for k in train_designs:
        checks = []
        for alpha in penalties:
            fold_errors = []
            for a, b in folds:
                predicted, scale = fit_outputs(designs, targets, a, b, alpha, k, k)
                err = discrepancy(targets[b], predicted, scale)
                fold_errors.extend(person_macro(err, people[b]))
            checks.append(float(np.mean(fold_errors)))
        selection[k] = penalties[int(np.argmin(checks))]
        tuning[k] = dict(alpha=selection[k], held_person_cv_nmse=checks)
    return {
        arm: fit_outputs(designs, targets, train, held, selection[fit], fit, score)
        for arm, (fit, score) in methods.items()
    }, tuning


def grouped_folds(indices, people):
    return [
        (indices[a], indices[b])
        for a, b in GroupKFold(CFG["readout"]["person_folds"]).split(indices, groups=people[indices])
    ]


def scores_for_case(meta, features, modality, representation, sites):
    source = features[f"{representation}_{1 - modality}"]
    targets = features[f"targets_{modality}"]
    design_values = design(features[f"history_{modality}"], source, meta.donor_local.to_numpy())
    train = np.flatnonzero(meta.split == "train")
    dev = np.flatnonzero(meta.split == "validation")
    people = meta.subject.to_numpy()
    values = flatz(targets)
    folds = grouped_folds(train, people)
    predictions = []
    search = []
    for partition, fold, fitting, scoring in [
        *[("train_oof", n, a, b) for n, (a, b) in enumerate(folds)],
        ("development", -1, train, dev),
    ]:
        evaluated, tuning = fit_partition(design_values, values, fitting, scoring,
                                          grouped_folds(fitting, people), people)
        search.append(dict(partition=partition, fold=fold, tuning=tuning))
        shape = targets[scoring].shape
        for arm, (pred, scale) in evaluated.items():
            err = discrepancy(values[scoring], pred, scale)
            base = meta.iloc[scoring]
            n_site, n_window, n_attr = shape[1:]
            repeat = n_site * n_window * n_attr
            columns = {
                key: np.repeat(base[key].to_numpy(), repeat)
                for key in ["id", "dataset", "task", "subject", "record", "event", "condition", "donor_id"]
            }
            predictions.append(pd.DataFrame(dict(
                **columns, representation=representation, modality=["EEG", "Hb"][modality], partition=partition,
                fold=fold, arm=arm, site=np.tile(np.repeat(sites, n_window * n_attr), len(scoring)),
                horizon_start_s=np.tile(np.tile(np.repeat([2 * w.start - 5 for w in SCORE], n_attr), n_site),
                                        len(scoring)),
                attribute=np.tile(TARGET_NAMES[modality], len(scoring) * n_site * n_window),
                measured=values[scoring].reshape(-1), predicted=pred.reshape(-1),
                training_sd=np.tile(scale, len(scoring)), normalized_squared_error=err.reshape(-1),
            )))
    return pd.concat(predictions, ignore_index=True), search


def summarize(predictions):
    keys = ["task", "representation", "modality", "partition"]
    errors = predictions.groupby([*keys, "subject", "arm"]).agg(
        nmse=("normalized_squared_error", "mean"), events=("id", "nunique")
    ).reset_index()
    paired = errors.pivot(index=[*keys, "subject"], columns="arm", values="nmse")
    deltas = paired[list(REFERENCES)].sub(paired["pair_pair"], axis=0)
    contrasts = deltas.stack().rename("delta_nmse").rename_axis(index=[*keys, "subject", "reference"]).reset_index()
    summary = contrasts.groupby([*keys, "reference"]).agg(
        mean_delta_nmse=("delta_nmse", "mean"), people=("subject", "nunique"),
        positive_people=("delta_nmse", lambda v: int((v > 0).sum())),
    ).reset_index()
    gate = CFG["engineering_gate"]
    summary["passes_engineering_threshold"] = (
        summary.mean_delta_nmse.ge(gate["minimum_nmse_drop"])
        & (summary.positive_people / summary.people).ge(gate["positive_people_fraction"])
    )
    controls = ("history", "capacity", "pair_wrong", "wrong_wrong")
    passes = summary[summary.reference.isin(controls)].groupby(keys[:-1]).passes_engineering_threshold.all()
    return errors, contrasts, summary, passes[passes].reset_index()[keys[:-1]].to_dict("records")


def render(contrast, path):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator

    tasks = contrast.task.unique()
    refs = ["history", "capacity", "pair_wrong", "wrong_wrong", "pair_spatial_swap"]
    labels = ["Target history", "Same-width history", "Pair fit, donor input", "Donor fit and input", "Left/right swap"]
    task_names = {"mental_arithmetic": "Mental arithmetic", "motor_imagery": "Motor imagery",
                  "nback": "N-back", "wg": "Word generation"}
    fig, axes = plt.subplots(2, len(tasks), figsize=(15, 6.8), sharey=True, sharex=True, layout="constrained")
    dev = contrast[(contrast.partition == "development") & contrast.reference.isin(refs)]
    tail = dev.loc[dev.delta_nmse.abs().idxmax()]
    ticks = [-1, -.1, -.02, .02, .1, 1, 10, 100]
    for j, task in enumerate(tasks):
        for i, modality in enumerate(("EEG", "Hb")):
            ax = axes[i, j]
            part = dev[(dev.task == task) & (dev.modality == modality)]
            ax.set_xscale("symlog", linthresh=.025, linscale=1.5)
            ax.xaxis.set_major_locator(FixedLocator(ticks))
            ax.xaxis.set_major_formatter(lambda x, _: f"{x:g}")
            ax.tick_params(axis="x", labelsize=8)
            ax.axvline(0, color="#606060", lw=1, linestyle=":")
            ax.axvline(CFG["engineering_gate"]["minimum_nmse_drop"], color="#606060", lw=1, linestyle="--")
            for y, reference in enumerate(refs):
                for rep, offset, marker, color in (("raw", -.12, "o", "#0072B2"), ("hard", .12, "s", "#D55E00")):
                    dots = part[(part.reference == reference) & (part.representation == rep)].delta_nmse
                    ax.scatter(dots, y + offset + np.linspace(-.03, .03, len(dots)), marker=marker, c=color,
                               s=14, alpha=.62)
                    ax.scatter(dots.mean(), y + offset, color="#262626", marker="|", s=74)
            ax.set_yticks(range(len(labels)), labels)
            ax.grid(axis="x", alpha=.2)
            direction = {"EEG": "Hb → EEG", "Hb": "EEG → Hb"}[modality]
            ax.set_title(f"{task_names.get(task, task)} | {direction}")
            if task == tail.task and modality == tail.modality and abs(tail.delta_nmse) > 1:
                ax.annotate(f"{tail.subject}  {tail.delta_nmse:+.2f}", (tail.delta_nmse, refs.index(tail.reference)),
                            xytext=(-8, -14), textcoords="offset points", ha="right", fontsize=8)
    axes[0, 0].invert_yaxis()
    axes[0, 0].scatter([], [], marker="o", c="#0072B2", label="Measured attributes")
    axes[0, 0].scatter([], [], marker="s", c="#D55E00", label="Hard IDs")
    axes[0, 0].legend(loc="upper right", fontsize=7)
    fig.suptitle("Correct source pairing on reused development subjects | points are people, bars are means")
    fig.supxlabel("Reference minus paired NMSE (positive favors pairing)\n"
                  "Dotted at zero, dashed at +0.02 | linear within ±0.025, logarithmic outside")
    fig.savefig(path, dpi=225)
    plt.close(fig)


def synthetic():
    """Opposite signs in the two measured Hb slopes follow an EEG amplitude with a 4 s offset."""
    rng = np.random.default_rng(20261201)
    n = 192
    eeg = torch.from_numpy(rng.normal(size=(n, 4, 15, 400))).to(torch.float64)
    hb = torch.from_numpy(rng.normal(scale=.20, size=(n, 4, 15, 40))).to(torch.float64)
    drive = torch.from_numpy(rng.normal(size=(n, 4)))
    t_eeg = torch.arange(400) / 200
    eeg[:, :, 4:6] += torch.exp(drive[:, :, None, None] * .6) * torch.sin(2 * np.pi * 10 * t_eeg)
    t_hb = (torch.arange(40, dtype=torch.float64) / 10 - 1.95).reshape(1, 1, 2, 20, 1)
    hb[:, :, 6:8] += (drive[:, :, None, None, None] * t_hb * torch.tensor([1., -.7])).reshape(n, 4, 2, 40)
    raw, target = attributes(eeg, hb)
    y = target[1][:, :, 0, 0].numpy().ravel()
    # The two early driver slots repeat the same state from +3 to +7 s.
    # Mean the paired driver span for the identifiable onset comparison.
    span_corr = {}
    for w in range(3, 8):
        x = raw[0][:, :, w:w + 2, 2].mean(-1).numpy().ravel()
        start = 2 * w - 5
        span_corr[7 - start] = float(np.corrcoef(x, y)[0, 1])
    if max(span_corr, key=span_corr.get) != 4:
        raise ValueError("known generated onset lag was missed")
    source = raw[0][:, :, SOURCE].numpy()
    history = raw[1][:, :, HISTORY].numpy()
    targets = flatz(target[1].numpy())
    people = np.repeat([f"synthetic_{i}" for i in range(12)], 16)
    donor = np.roll(np.arange(n).reshape(-1, 16), 8, axis=1).ravel()
    ix = np.arange(n)
    train, held = ix[:144], ix[144:]
    evaluated, _ = fit_partition(design(history, source, donor), targets, train, held,
                                 grouped_folds(train, people), people)
    scores = {k: float(discrepancy(targets[held], p, s).mean()) for k, (p, s) in evaluated.items()}
    if min(scores[k] - scores["pair_pair"] for k in ("capacity", "pair_wrong", "wrong_wrong")) < .20:
        raise ValueError("known pairing did not beat the nulls")
    return dict(status="passed", lag_seconds=4, lag_correlation=span_corr, nmse=scores,
                observations=n, generated_people=int(len(np.unique(people))))


def run(stage):
    import train_fixed_span_reader as shared
    from run_dual_component_tokenizer import owner_lock

    start = time.monotonic()
    if ROOT / CFG["parent"] != shared.PARENT or CFG["parent_seed"] != shared.CFG["parent_seed"]:
        raise ValueError("panel and tokenizer contracts changed")
    with owner_lock(OUT):
        identity = dict(panel=shared.panel_identity(), config_sha256=file_sha256(CONFIG),
                        source_sha256=file_sha256(Path(__file__)),
                        head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip())
        checkpoint = OUT / "identity.json"
        if checkpoint.exists() and json.loads(checkpoint.read_text()) != identity:
            raise ValueError("resume would mix distinct physical pairing inputs")
        write_json(checkpoint, identity)
        (OUT / "resolved.yaml").write_text(CONFIG.read_text())
        write_json(OUT / "synthetic.json", synthetic())
        data = shared.load_panel()
        metadata = data["m"]
        accepted = paired_ledger(metadata)
        model = shared.load_parent(CFG["parent_seed"])
        if stage == "pilot":
            ids = accepted.index[accepted.split == "train"][:2 * CFG["resources"]["batch"]].to_numpy()
            start_pilot = time.monotonic()
            materialize(data, model.nets, ids)
            took = time.monotonic() - start_pilot
            write_json(OUT / "pilot.json", dict(events=len(ids), seconds=took, events_per_second=len(ids) / took))
            return
        exclusions = metadata.loc[~metadata.index.isin(accepted.index)].assign(reason="no_disjoint_same_condition_donor")
        exclusions.to_csv(OUT / "exclusions.csv", index=False)
        evidence = OUT / "features.npz"
        if evidence.exists():
            with np.load(evidence, allow_pickle=False) as artifact:
                features = dict(artifact)
            np.testing.assert_array_equal(features.pop("events"), accepted.id.to_numpy(dtype=str))
        else:
            features = feature_artifact(data, model.nets, accepted.index.to_numpy(), evidence)
        accepted["donor_id"] = metadata.id.iloc[accepted.donor].to_numpy()
        accepted.to_csv(OUT / "events.csv", index=False)
        predictions, combinations = [], []
        for task, indices in accepted.groupby("task").indices.items():
            subset = accepted.iloc[indices].copy()
            loc = pd.Series(np.arange(len(subset)), index=subset.index)
            subset["donor_local"] = loc.loc[subset.donor].to_numpy()
            for modality in range(2):
                for rep in ("raw", "hard"):
                    records, search = scores_for_case(
                        subset, {k: v[indices] for k, v in features.items()}, modality, rep,
                        shared.expanded.CFG["sites"][task][modality])
                    predictions.append(records)
                    combinations.append(dict(task=task, modality=["EEG", "Hb"][modality],
                                             representation=rep, readout_tuning=search))
            print(f"{task}: {len(subset)} paired events scored", flush=True)
        scores = pd.concat(predictions, ignore_index=True)
        scores["unit"] = np.where(scores.modality == "EEG", "dB re 1 uV²",
                                  np.where(scores.dataset == "eeg_fnirs_single_trial", "relative Hb/s", "uM/s"))
        scores.to_csv(OUT / "predictions.csv.gz", index=False)
        errors, pairing, summary, gate = summarize(scores)
        errors.to_csv(OUT / "people.csv", index=False)
        pairing.to_csv(OUT / "paired_people.csv", index=False)
        summary.to_csv(OUT / "contrasts.csv", index=False)
        render(pairing, OUT / "pairing.png")
        write_json(OUT / "tuning.json", combinations)
        write_json(OUT / "summary.json", dict(status="completed", identity=identity,
                   endpoint=CFG["primary"], evidence_scope="offline processed observations, reused public development",
                   paired_events=accepted.groupby(["task", "split"]).size().unstack().to_dict(),
                   exclusions=len(exclusions), contrasts=summary.to_dict("records"), passing=gate,
                   elapsed_s=time.monotonic() - start))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("synthetic", "pilot", "run", "plot"))
    args = parser.parse_args()
    validate()
    torch.set_num_threads(CFG["resources"]["threads"])
    if args.stage == "synthetic":
        print(json.dumps(synthetic(), indent=2))
    elif args.stage == "plot":
        summary = json.loads((OUT / "summary.json").read_text())
        if summary["status"] != "completed":
            raise ValueError("paired run is incomplete")
        render(pd.read_csv(OUT / "paired_people.csv"), OUT / "pairing_detail_v2.png")
    else:
        run(args.stage)
