"""Refit the DLR theta assay against fixed perturbations of its measured targets."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.optimize import linear_sum_assignment

import fit_open_dlr_coupling as dlr
from run_dual_component_tokenizer import owner_lock
from src.utils.io import file_sha256


CONFIG = dlr.CONFIG.with_name("open_dlr_detectability_v1.yaml")
OUT = dlr.OUT.with_name("dlr_detectability")
DRIVES = ("paired_theta", "scrambled_theta", "paired_late_short")
REFERENCES = ("history", "history_capacity", "donor")
DIAGNOSTICS = ("wrong_geometry", "early_donor_test", "early_reverse_test")
POWERS = (.02, .05, .10, .20)
SEEDS = tuple(range(26120201, 26120217))


@dataclass(frozen=True)
class Scenario:
    drive: str
    power: float
    seed: int


def config(path):
    cfg = dlr.yaml.safe_load(path.read_text())
    simulation = cfg["simulation"]
    if (
        cfg["experiment_id"] != "TK-OPEN-DLR-DETECTABILITY-v1"
        or dlr.ROOT / cfg["output"] != OUT
        or dlr.ROOT / cfg["source"] != dlr.OUT
        or CONFIG.with_name(cfg["parent_contract"]) != dlr.CONFIG
        or cfg["scope"] != dict(
            representation="retained_public_DLR_descriptors_and_out_of_fold_predictions",
            split="train", endpoint="shared_raw_long_at_S1_D1_and_S1_D6",
            participants=9, matched_events=758)
        or tuple(simulation["drives"]) != DRIVES
        or tuple(simulation["additive_powers"]) != POWERS
        or tuple(simulation["seeds"]) != SEEDS
        or simulation["envelope"] != [[.20, -.20], [.90, -.90], [1., -1.], [.55, -.55]]
        or tuple(cfg["inference"]["main_references"]) != REFERENCES
        or tuple(cfg["inference"]["secondary_references"]) != DIAGNOSTICS
    ):
        raise ValueError("DLR sensitivity requires its fixed public support and simulation grid")
    parent = dlr.configuration(dlr.CONFIG)
    for key in ("minimum_nmse_reduction", "minimum_people_fraction"):
        inherited = "minimum_nmse_gain" if key.endswith("reduction") else "positive_participant_fraction"
        if cfg["inference"][key] != parent["fitting"][inherited]:
            raise ValueError("sensitivity gate differs from the retained DLR assay")
    return cfg, parent


def source(cfg):
    """Verify the sealed exploratory parent before opening its derived arrays."""
    names = ("summary.json", "verification.json", "source_and_waveform_census.json",
             "shared_event_window_support.csv", "features.npz", "primary_waveform_predictions.npz")
    files = {name: dlr.OUT / name for name in names}
    hashes = {name: file_sha256(path) for name, path in files.items()}
    summary, checked, census = (json.loads(files[name].read_text()) for name in names[:3])
    if (
        summary["status"] != "completed" or summary["experiment_id"] != "TK-OPEN-DLR-COUPLING-v1"
        or summary["source"]["role"] != "public exploratory train only"
        or checked["status"] != "passed" or checked["summary_sha256"] != hashes["summary.json"]
        or checked["source_manifest_sha256"] != summary["identity"]["source_manifest"]
        or checked["waveform_replay_max_abs"] != 0
        or census["identity"] != summary["identity"]
        or census["ledger_sha256"] != hashes[names[3]] or census["features_sha256"] != hashes[names[4]]
        or summary["identity"]["contract"] != file_sha256(dlr.CONFIG)
        or summary["identity"]["implementation"] != file_sha256(dlr.__file__)
        or summary["primary_scored_people"] != cfg["scope"]["participants"]
        or summary["primary_matched_scored_events"] != cfg["scope"]["matched_events"]
    ):
        raise ValueError("unverified DLR parent phenotype, role, source, or populations")
    meta = pd.read_csv(files[names[3]], dtype={"subject": str})
    with np.load(files[names[4]], allow_pickle=False) as data:
        eeg, optical, common, valid = (data[key] for key in ("eeg", "optical", "common", "valid"))
    with np.load(files[names[5]], allow_pickle=False) as data:
        predictions = dict(data)
    return summary, census, meta, eeg, optical, common, valid, predictions, hashes


def scramble(meta, original, width, seed):
    """Draw a separate matched permutation on the fixed parent denominator."""
    rng = np.random.default_rng(seed)
    result = np.full(len(meta), -1, dtype=int)
    for _, frame in meta.groupby(["subject", "block", "phase"]):
        rows = frame.index.to_numpy()
        clock = frame[["eeg_time", "optical_time"]].to_numpy()
        allowed = np.abs(clock[:, None] - clock[None]).min(axis=-1) >= width
        # Avoid the fitted donor wherever a valid perfect reassignment permits it.
        costs = rng.random(allowed.shape) + (len(rows) + 1) * (original[rows, None] == rows)
        i, j = linear_sum_assignment(np.where(allowed, costs, np.inf))
        result[rows[i]] = rows[j]
    if not np.array_equal(np.sort(result), np.arange(len(meta))):
        raise ValueError("constructed driver changes the paired event denominator")
    return result


def standardized(values, fit):
    known = values[fit].astype(float)
    return (values - known.mean(axis=0)) / known.std(axis=0).clip(1e-9)


def constructed_targets(raw, frontal, late_short, fit, scenarios, assignments, envelope):
    """Keep the original response and independently construct every synthetic increment."""
    raw = raw.reshape(len(raw), -1)
    sigma = raw[fit].std(axis=0)
    if (sigma <= 1e-12).any():
        raise ValueError("the observed DLR target has a degenerate fitting-cell scale")
    front = standardized(frontal, fit)
    short = standardized(late_short, fit)
    envelope = np.asarray(envelope, dtype=float).reshape(-1)
    envelope = envelope / np.sqrt(np.mean(envelope ** 2))
    latent_bank = {}
    additions = np.zeros((len(scenarios), *raw.shape))
    for i, scenario in enumerate(scenarios[1:], start=1):
        key = (scenario.drive, scenario.seed)
        if key not in latent_bank:
            design = short if scenario.drive == "paired_late_short" else front
            if scenario.drive == "scrambled_theta":
                design = design[assignments[scenario.seed]]
            weights = np.random.default_rng(scenario.seed).normal(size=design.shape[1])
            latent_bank[key] = standardized(design @ weights, fit)
        additions[i] = (
            np.sqrt(scenario.power) * latent_bank[key][:, None] * envelope * sigma
        )
    achieved = (additions / sigma) ** 2
    centered = (raw - raw[fit].mean(axis=0)) / sigma
    product = centered * (additions / sigma)
    return raw[None, :, :] + additions, achieved.mean(axis=-1), product.mean(axis=-1)


def design(history, primary, fit, held, weight, evaluation=None):
    fitted, predicted = dlr.scale_block(history, fit, held)
    if weight > 0:
        training, evaluation_default = dlr.scale_block(primary, fit, held)
        if evaluation is None:
            evaluation = evaluation_default
        else:
            scale = primary[fit].std(axis=0, dtype=np.float64).clip(1e-9) * np.sqrt(primary.shape[1])
            evaluation = (evaluation[held] - primary[fit].mean(axis=0, dtype=np.float64)) / scale
        fitted = np.column_stack((fitted, np.sqrt(weight) * training))
        predicted = np.column_stack((predicted, np.sqrt(weight) * evaluation))
    return fitted, predicted


def predict(fitted, evaluation, outcomes, alpha):
    """Fit all independent outcomes on a common feature design in one linear solve."""
    nscenarios, nrows, ncells = outcomes.shape
    center = outcomes.mean(axis=1)
    target = (outcomes - center[:, None, :]).transpose(1, 0, 2).reshape(nrows, -1)
    system = fitted.T @ fitted + alpha * nrows * np.eye(fitted.shape[1])
    coefficients = solve(system, fitted.T @ target, assume_a="pos")
    predicted = (evaluation @ coefficients).reshape(len(evaluation), nscenarios, ncells)
    return predicted.transpose(1, 0, 2) + center[:, None, :]


def held_losses(meta, truth, predicted, fit, held):
    sigma = truth[:, fit].std(axis=1)
    if (sigma <= 1e-12).any():
        raise ValueError("constructed target has a degenerate fitting-cell scale")
    trial = (((truth[:, held] - predicted) / sigma[:, None, :]) ** 2).mean(axis=-1)
    labels = meta.subject.to_numpy()[held]
    names = np.unique(labels)
    return names, np.column_stack([trial[:, labels == name].mean(axis=1) for name in names])


def assess_path(meta, long, short, frontal, remote, nuisance, donor, scenarios, assignments, envelope,
                fitting, parent_prediction, label):
    raw = long[:, 5:].astype(float)
    late_short = short[:, 5:].reshape(len(short), -1).astype(float)
    history, extra = dlr.scalar_history(long, short, nuisance, "raw_long")
    inputs = dict(history=None, history_capacity=extra, early=frontal, wrong_geometry=remote,
                  donor=frontal[donor])
    inverted = frontal.reshape(len(frontal), 3, 2)[..., ::-1].reshape(len(frontal), -1)
    available = np.arange(len(meta))
    all_scores, choices, calibration = [], [], []
    max_replay = 0.
    for fold, (fit, held) in enumerate(dlr.partitions(meta, available, fitting["outer_folds"])):
        outer, power, cross = constructed_targets(raw, frontal, late_short, fit, scenarios, assignments, envelope)
        for indices, split in ((fit, "fit"), (held, "held")):
            calibration.extend(
                dict(path=label, fold=fold, split=split, scenario=i, drive=scenarios[i].drive,
                     designed_power=scenarios[i].power, realized_power=float(p), fit_centered_raw_product=float(c))
                for i, (p, c) in enumerate(zip(power[:, indices].mean(axis=1), cross[:, indices].mean(axis=1),
                                               strict=True))
            )
        inner = []
        for tr, ev in dlr.partitions(meta, fit, fitting["inner_folds"]):
            y, power, _ = constructed_targets(raw, frontal, late_short, tr, scenarios, assignments, envelope)
            np.testing.assert_allclose(power[:, tr].mean(axis=1), [s.power for s in scenarios],
                                       atol=1e-12, rtol=0.)
            inner.append((tr, ev, y))
        expected = [s.power for s in scenarios]
        np.testing.assert_allclose([r["realized_power"] for r in calibration if r["fold"] == fold and r["split"] == "fit"],
                                   expected, atol=1e-12, rtol=0.)
        for arm, predictors in inputs.items():
            weights = [0] if arm == "history" else fitting["kernels"]
            grid, risks = [], []
            for weight in weights:
                layouts = [(tr, ev, y, *design(history, predictors, tr, ev, weight)) for tr, ev, y in inner]
                for alpha in fitting["alpha"]:
                    loss = [held_losses(meta, y, predict(fitted, score, y[:, tr], alpha), tr, ev)[1]
                            for tr, ev, y, fitted, score in layouts]
                    risks.append(np.concatenate(loss, axis=1).mean(axis=1))
                    grid.append((alpha, weight))
            selected = np.argmin(risks, axis=0)
            choices.extend(dict(path=label, arm=arm, fold=fold, scenario=i, alpha=grid[j][0], mixing=grid[j][1],
                                inner_person_nmse=float(risks[j][i])) for i, j in enumerate(selected))
            evaluations = {arm: None}
            if arm == "early":
                evaluations.update(early_donor_test=inputs["donor"], early_reverse_test=inverted)
            for method, intervention in evaluations.items():
                for best in np.unique(selected):
                    subset = np.flatnonzero(selected == best)
                    alpha, weight = grid[best]
                    fitted, score = design(history, predictors, fit, held, weight, intervention)
                    y = outer[subset]
                    forecast = predict(fitted, score, y[:, fit], alpha)
                    people, loss = held_losses(meta, y, forecast, fit, held)
                    all_scores.extend(
                        dict(path=label, scenario=int(identifier), method=method, subject=subject,
                             nmse=float(loss[j, p]))
                        for j, identifier in enumerate(subset) for p, subject in enumerate(people)
                    )
                    if subset[0] == 0:
                        old = parent_prediction[method][held].reshape(len(held), -1)
                        max_replay = max(max_replay, float(np.max(np.abs(old - forecast[0]))))
        print(f"{label} fold {fold + 1} of {fitting['outer_folds']} complete", flush=True)
    return all_scores, choices, calibration, max_replay


def contrast_tables(scenarios, scores, fitting):
    ordered = scores.groupby(["scenario", "subject", "method"]).nmse.mean().unstack()
    gates, rows = [], []
    for i, scenario in enumerate(scenarios):
        people = ordered.loc[i]
        contrasts = people[list(REFERENCES + DIAGNOSTICS)].subtract(people.early, axis=0)
        rng = np.random.default_rng(fitting["bootstrap_seed"])
        repeat = rng.integers(len(people), size=(fitting["bootstrap_draws"], len(people)))
        support = {}
        for name in contrasts:
            diff = contrasts[name].to_numpy()
            lower, upper = np.quantile(diff[repeat].mean(axis=1), [.025, .975])
            passes = (diff.mean() >= fitting["minimum_nmse_gain"]
                      and (diff > 0).mean() >= fitting["positive_participant_fraction"])
            rows.append(dict(scenario=i, **scenario.__dict__, reference=name, people=len(people),
                             mean_gain=float(diff.mean()), lower=float(lower), upper=float(upper),
                             improved=int((diff > 0).sum()), passes=bool(passes)))
            support[name] = bool(passes)
        gates.append(dict(scenario=i, **scenario.__dict__,
                          original_gate=all(support[name] for name in REFERENCES),
                          geometry_gate=support["wrong_geometry"],
                          fixed_donor_gate=support["early_donor_test"]))
    contrasts, gates = pd.DataFrame(rows), pd.DataFrame(gates)
    sensitivity = (
        contrasts.groupby(["drive", "power", "reference"], as_index=False)
        .agg(replicates=("passes", "size"), cleared=("passes", "sum"), mean_gain=("mean_gain", "mean"),
             sd_gain=("mean_gain", "std"), mean_ci_lower=("lower", "mean"), mean_ci_upper=("upper", "mean"),
             mean_people_improved=("improved", "mean"), minimum_gain=("mean_gain", "min"),
             maximum_gain=("mean_gain", "max"))
    )
    joint = gates.groupby(["drive", "power"], as_index=False).agg(
        replicates=("original_gate", "size"), cleared=("original_gate", "sum"),
        geometry_cleared=("geometry_gate", "sum"), fixed_donor_cleared=("fixed_donor_gate", "sum"))
    return contrasts, gates, sensitivity.fillna(0), joint


def plot(sensitivity, joint):
    colors = dict(paired_theta="#197d65", scrambled_theta="#af5131", paired_late_short="#5264a0")
    labels = dict(paired_theta="Paired frontal EEG", scrambled_theta="Matched scrambled EEG",
                  paired_late_short="Paired late short Hb")
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharex=True)
    for name, ax in zip((*REFERENCES, "wrong_geometry", "early_donor_test", "joint"), axes.flat, strict=True):
        for drive, trace in joint[joint.drive.ne("unperturbed")].groupby("drive"):
            if name == "joint":
                ax.plot(trace.power, trace.cleared / trace.replicates, marker="o", color=colors[drive],
                        label=labels[drive])
                ax.set_ylim(-.05, 1.05)
                ax.set_ylabel("Fraction clearing gate")
            else:
                selected = sensitivity.loc[(sensitivity.drive == drive) & (sensitivity.reference == name)]
                ax.plot(selected.power, selected.mean_gain, marker="o", color=colors[drive], label=labels[drive])
                ax.fill_between(selected.power, selected.minimum_gain, selected.maximum_gain,
                                color=colors[drive], alpha=.12)
                ax.axhline(.02, color=".45", linestyle=":", linewidth=.8)
                ax.set_ylabel("Participant mean NMSE gain")
        ax.set_title("Original joint gate" if name == "joint" else name.replace("_", " ").title())
    for ax in axes[-1]:
        ax.set_xlabel("Planted power on fitting-cell scale")
    axes[0, 0].legend(loc="best", fontsize=8)
    fig.suptitle("DLR θ assay under perturbations of measured long Hb")
    fig.tight_layout()
    fig.savefig(OUT / "detectability.png", dpi=230)
    plt.close(fig)


def write_json(path, data):
    temporary = path.with_suffix(".pending")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def run(path):
    cfg, parent = config(path)
    with owner_lock(OUT, "fitting"):
        started = time.monotonic()
        parent_result, census, meta, eeg, optical, common, valid, prediction, hashes = source(cfg)
        identity = dict(contract=file_sha256(path), implementation=file_sha256(__file__), parent=hashes)
        receipt = OUT / "resolved.json"
        settings = dict(identity=identity, design=cfg)
        if receipt.exists() and json.loads(receipt.read_text()) != settings:
            raise ValueError("sensitivity output is sealed to its original implementation and parent")
        if (OUT / "summary.json").is_file():
            return
        write_json(receipt, settings)
        fitting, timing = parent["fitting"], parent["timing"]
        width = timing["complete_episode"][1] - timing["complete_episode"][0]
        region = census["region"]
        mapping = {int(k): v for k, v in census["local_short"].items()}
        short_id = mapping[region[0]]
        donor_map, eligible, _, qualified = dlr.make_trial(meta, common, valid, [*region, short_id],
                                                            fitting["minimum_event_pairs_per_person"], width,
                                                            fitting["minimum_people"])
        if not qualified or len(eligible) != cfg["scope"]["matched_events"] or sorted(donor_map[eligible]) != list(eligible):
            raise ValueError("constructed fits must use the exact primary matched population")
        donor = np.searchsorted(eligible, donor_map[eligible])
        block_width = meta.groupby(["subject", "block"]).ordinal.transform("max").clip(lower=1)
        meta = meta.assign(phase=meta.ordinal.gt(block_width // 2), ordinal_fraction=meta.ordinal / block_width)
        meta = meta.iloc[eligible].reset_index(drop=True)
        if meta.subject.nunique() != cfg["scope"]["participants"]:
            raise ValueError("constructed fits must retain the original participant count")
        frontal = eeg[eligible, :3].reshape(len(eligible), -1)
        remote = eeg[eligible, 3:].reshape(len(eligible), -1)
        nuisance = meta[["block", "ordinal_fraction"]].to_numpy()
        short = optical[eligible, short_id]
        scenarios = [Scenario("unperturbed", 0., SEEDS[0])]
        scenarios.extend(Scenario(drive, power, seed) for drive in DRIVES for power in POWERS for seed in SEEDS)
        assignments = {seed: scramble(meta, donor, width, seed) for seed in SEEDS}
        all_scores, choices, calibrations = [], [], []
        replay = {}
        for i in region:
            pair = census["pairs"][i]
            label = f"S{pair[0]}_D{pair[1]}"
            np.testing.assert_array_equal(prediction[f"{label}__events"], eligible)
            stored = {name: prediction[f"{label}__{name}"] for name in dlr.CONTROLS}
            person, chosen, calibration, error = assess_path(
                meta, optical[eligible, i], short, frontal, remote, nuisance, donor, scenarios, assignments,
                cfg["simulation"]["envelope"], fitting, stored, label)
            if error > 2e-12:
                raise ValueError(f"{label} unchanged waveform predictions differ by {error}")
            replay[label] = error
            all_scores.extend(person)
            choices.extend(chosen)
            calibrations.extend(calibration)
        people = pd.DataFrame(all_scores)
        contrast, gates, sensitivity, joint = contrast_tables(scenarios, people, fitting)
        archived = {row["reference"]: row["mean_nmse_reduction"] for row in parent_result["primary_effects"]}
        unperturbed = contrast.loc[contrast.scenario.eq(0)].set_index("reference")
        np.testing.assert_allclose(unperturbed.mean_gain, [archived[key] for key in unperturbed.index],
                                   atol=2e-12, rtol=0.)
        artifacts = dict(people=people, selections=pd.DataFrame(choices), calibration=pd.DataFrame(calibrations),
                         scenario_contrasts=contrast, scenario_gates=gates, contrast_sensitivity=sensitivity,
                         joint_sensitivity=joint)
        aggregate_power = (
            artifacts["calibration"].groupby(["drive", "designed_power", "split"], as_index=False)
            [["realized_power", "fit_centered_raw_product"]].mean()
        )
        for name, table in artifacts.items():
            table.to_csv(OUT / f"{name}.csv", index=False)
        plot(sensitivity, joint)
        scramble_match = [float((other == donor).mean()) for other in assignments.values()]
        actual = dict(status="completed", experiment_id=cfg["experiment_id"], identity=identity,
                      participants=int(meta.subject.nunique()), matched_events=len(meta), scenarios=len(scenarios),
                      maximum_unchanged_prediction_error=replay,
                      alternate_donor_overlap_minimum=min(scramble_match),
                      alternate_donor_overlap_maximum=max(scramble_match),
                      calibration_mean=aggregate_power.to_dict("records"),
                      original_gate=joint.to_dict("records"),
                      per_reference=sensitivity.to_dict("records"), seconds=time.monotonic() - started,
                      output_sha256={name: file_sha256(OUT / name) for name in
                                     [*(f"{key}.csv" for key in artifacts), "detectability.png"]})
        write_json(OUT / "summary.json", actual)
        print(joint.to_string(index=False), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("check", "run"))
    cli.add_argument("--config", type=Path, default=CONFIG)
    args = cli.parse_args()
    if args.action == "check":
        config(args.config)
        print("DLR sensitivity contract checked without reading retained values")
    else:
        run(args.config)
