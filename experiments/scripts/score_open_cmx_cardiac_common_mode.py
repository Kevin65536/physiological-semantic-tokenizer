"""Reproduce the CMx CAR fit and replace its actual EEG port with held donors."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import yaml

import fit_open_cmx_cardiac_records as primary
import fit_open_cmx_cardiac_transient as transient
from fetch_open_cmx import atomic_json
from run_dual_component_tokenizer import owner_lock
from src.foundation import cardiac_rate
from src.utils.io import file_sha256


CONFIG = primary.CONFIG.with_name("open_cmx_cardiac_common_mode_v1.yaml")
OUT = Path("experiments/runs/physiology_semantic_tokenizer/open_research/20261202_v6/cmx_cardiac_common_mode_v1")
EXPERIMENT = "TK-OPEN-CMX-CARDIAC-COMMON-MODE-CONTROL-v1"
KEYS = ["subject", "session", "task"]
SUPPORTS = ("full", "central")
OPTICAL = ("optical", "physical_window_optical", "physical_pooled_optical")
PARENT_PHYSICAL = "parent_physical_window_optical"
ARMS = ("fusion", *OPTICAL, "donor_eeg_fit")


def verify_inputs():
    cfg = yaml.safe_load(CONFIG.read_text())
    base_cfg = yaml.safe_load(primary.CONFIG.read_text())
    revision_cfg = yaml.safe_load(transient.CONFIG.read_text())
    base = primary.ROOT / base_cfg["output"]
    revision = primary.ROOT / revision_cfg["output"]
    paths = {
        "parent_summary_sha256": revision / "summary.json",
        "prepared_transient_sha256": revision / "prepared_transient.npz",
        "parent_preparation_sha256": base / "prepared_receipt.json",
        "parent_records_sha256": base / "records_local.csv",
        "parent_arrays_sha256": base / "prepared.npz",
    }
    identity = {key: file_sha256(path) for key, path in paths.items()}
    if (cfg["experiment_id"] != EXPERIMENT or Path(cfg["output"]) != OUT
            or any(identity[key] != cfg[key] for key in ("parent_summary_sha256", "prepared_transient_sha256"))
            or any(identity[key] != revision_cfg[key] for key in
                   ("parent_preparation_sha256", "parent_records_sha256", "parent_arrays_sha256"))):
        raise ValueError("CMx CAR comparison differs from its frozen parent artifacts")
    summary = json.loads(paths["parent_summary_sha256"].read_text())
    preparation = revision / "prepared_receipt.json"
    receipt = json.loads(preparation.read_text())
    software = dict(contract=file_sha256(transient.CONFIG), preparation=file_sha256(preparation),
                    estimation=file_sha256(primary.__file__), experiment=file_sha256(transient.__file__),
                    parent=revision_cfg["parent_result_sha256"])
    if (summary["status"] != "completed" or summary["identity"] != software or receipt["status"] != "completed"
            or receipt["technical_only"] is not False or receipt["record_rows"] != list(range(52))
            or receipt["files"]["prepared_transient.npz"] != identity["prepared_transient_sha256"]
            or receipt["identity"]["parent_records_sha256"] != identity["parent_records_sha256"]
            or receipt["identity"]["waveform_feature_sha256"] != file_sha256(cardiac_rate.__file__)):
        raise ValueError("CMx CAR requires the completed revised fit and its exact feature receipts")
    identity.update(contract_sha256=file_sha256(CONFIG), script_sha256=file_sha256(__file__),
                    parent_fit_decision_sha256=software["contract"],
                    parent_estimator_sha256=software["estimation"], parent_merge_sha256=software["experiment"])
    return base, revision, base_cfg, summary, identity


def common_mode_pack(old, new, support):
    """Use the exact fitted CAR tensor for the paired and both donor paths."""
    arrays, fallback = transient.merge_features(old, new, support, transient.SENSORS["both_revised"])
    regular = f"{support}_eeg_"
    car = f"{support}_eeg_car_"
    np.testing.assert_array_equal(arrays[regular + "available"], arrays[car + "available"])
    for name in ("available", "scores", "quality", "physical_bpm"):
        arrays[regular + name] = arrays[car + name]
    return arrays, {"eeg": fallback["eeg_car"], "optical": fallback["optical"]}


def recorded_predictions(local, method):
    return local.loc[local.method.eq(method)].set_index(KEYS)[["measured", "estimated"]].sort_index()


def verify_paired(now, prior):
    pd.testing.assert_frame_equal(recorded_predictions(now, "fusion"),
                                  recorded_predictions(prior, "fusion_common_removed"), check_exact=True)


def enumerate_donors(meta, targets, eeg_available):
    """Choose all other same-visit/task eligible sources, without either label set."""
    electrical = meta.loc[meta.split.eq("validation") & eeg_available, KEYS]
    rows = []
    for target in targets:
        record = meta.loc[target]
        if record["split"] != "validation":
            raise ValueError("exhaustive donors require held targets")
        candidates = electrical.loc[
            electrical.session.eq(record.session) & electrical.task.eq(record.task)
            & electrical.subject.ne(record.subject)
        ]
        if candidates.empty or candidates.subject.duplicated().any():
            raise ValueError("no unique same-task same-visit donor sources for a held target")
        rows.extend((target, donor) for donor in candidates.sort_values("subject").index)
    return np.asarray(rows, dtype=int).reshape(-1, 2)


def exhaustive_errors(meta, pairs, truth, paired_rate, replacement_rate):
    """Marginalize within each target and pair the same donor across its tasks."""
    target, donor = pairs.T
    sources = meta.loc[donor, "subject"].to_numpy()
    work = meta.loc[target, KEYS].reset_index(drop=True).assign(
        target=target, source=sources, measured=truth[target], paired=paired_rate[target],
        replacement=replacement_rate,
    )
    target_loss = work.assign(loss=(work.measured - work.replacement).abs()).groupby("target").loss.mean()
    target_people = primary.person(meta, target_loss.index.to_numpy(), target_loss.to_numpy())
    phase = work.pivot(index=["subject", "session", "source"], columns="task", values=["measured", "replacement"])
    phase = phase.reindex(columns=pd.MultiIndex.from_product((["measured", "replacement"], primary.TASKS))).dropna()
    a, b = primary.TASKS
    error = ((phase["measured", b] - phase["measured", a])
             - (phase["replacement", b] - phase["replacement", a])).abs()
    task_people = error.groupby(level=["subject", "session"]).mean().groupby(level="subject").mean()
    return target_people, task_people, dict(
        donor_replacements=len(work), target_records=work.target.nunique(), target_people=work.subject.nunique(),
        distinct_donor_people=work.source.nunique(), minimum_donors_per_target=int(work.groupby("target").size().min()),
        maximum_donors_per_target=int(work.groupby("target").size().max()),
        paired_task_donor_opportunities=len(phase), paired_task_target_people=len(task_people),
        donor_predictions_identical_to_paired=int(work.replacement.eq(work.paired).sum()),
    )


def summarize_comparisons(frame):
    """Report participant-paired gain with the frozen percentile bootstrap."""
    comparisons = []
    for candidate in ("fusion", "donor_eeg_fit", "exhaustive_replay"):
        for row in primary.effects(frame, candidate):
            if candidate == "fusion" or row["reference"] in (*OPTICAL, PARENT_PHYSICAL):
                comparisons.append(dict(candidate=candidate, **row))
    return dict(mae_bpm=frame.mean().to_dict(), people=frame.count().to_dict(), paired=comparisons)


def evaluate_panel(meta, old, new, cfg, support, base, revision, parent_summary, scratch, workers):
    pack, fallback = common_mode_pack(old, new, support)
    revised = revision / "both_revised"
    parent = json.loads((revised / f"{support}_result.json").read_text())
    if parent["identity"] != parent_summary["identity"]:
        raise ValueError("CMx retained CAR comparison result has another identity")
    result = primary.analyze(meta, pack, cfg, support, scratch, workers)
    if result["status"] != "completed" or result["counts"] != parent["result"]["counts"]:
        raise ValueError("common-mode fitted controls need the original comparison support")
    local = pd.read_csv(scratch / f"{support}_predictions_local.csv")
    original = pd.read_csv(revised / f"{support}_predictions_local.csv")
    verify_paired(local, original)
    pd.testing.assert_frame_equal(recorded_predictions(local, "optical"),
                                  recorded_predictions(original, "optical"), check_exact=True)
    people = pd.read_csv(scratch / f"{support}_people_local.csv").pivot(index="subject", columns="method", values="mae_bpm")
    changes = pd.read_csv(scratch / f"{support}_paired_task_changes_local.csv").pivot(
        index="subject", columns="method", values="mae_change_bpm")
    scored = pd.read_csv(scratch / f"{support}_support_local.csv", usecols=["scored_validation"]).scored_validation
    targets = np.flatnonzero(scored)
    fields = primary.features(pack, support)
    pairs = enumerate_donors(meta, targets, np.array([view is not None for view in fields["eeg"]]))
    with np.load(scratch / f"{support}_fusion_local.npz", allow_pickle=False) as fitted:
        model = cardiac_rate.CardiacRateReadout(fitted["coefficients"], bool(fitted["waveforms"].item()))
    rate = model.predict([fields["eeg"][i] for i in targets], [fields["optical"][i] for i in targets])
    np.testing.assert_array_equal(rate, local.loc[local.method.eq("fusion"), "estimated"].to_numpy())
    replacement = model.predict([fields["eeg"][i] for i in pairs[:, 1]], [fields["optical"][i] for i in pairs[:, 0]])
    paired_rate = np.full(len(meta), np.nan)
    paired_rate[targets] = rate
    truth = meta[f"{support}_target_bpm"].to_numpy()
    replay_people, replay_changes, denominators = exhaustive_errors(meta, pairs, truth, paired_rate, replacement)
    pd.testing.assert_index_equal(people.index, replay_people.index)
    pd.testing.assert_index_equal(changes.index, replay_changes.index)
    parent_people = pd.read_csv(base / f"{support}_people_local.csv").pivot(
        index="subject", columns="method", values="mae_bpm")
    parent_changes = pd.read_csv(base / f"{support}_paired_task_changes_local.csv").pivot(
        index="subject", columns="method", values="mae_change_bpm")
    comparison = people[list(ARMS)].assign(exhaustive_replay=replay_people,
        parent_physical_window_optical=parent_people.physical_window_optical)
    change_comparison = changes[list(ARMS)].assign(exhaustive_replay=replay_changes,
        parent_physical_window_optical=parent_changes.physical_window_optical)
    return dict(counts=result["counts"], fallback=fallback, exact_prior_car_prediction_matches=len(targets),
                exact_learned_optical_prediction_matches=int(np.sum(rate == local.loc[local.method.eq("optical"), "estimated"].to_numpy())),
                exact_independently_fitted_donor_prediction_matches=int(np.sum(rate == local.loc[local.method.eq("donor_eeg_fit"), "estimated"].to_numpy())),
                replay=denominators, record_mae=summarize_comparisons(comparison),
                task_change_mae=summarize_comparisons(change_comparison),
                selections=[row for row in result["selections"] if row["arm"] in ARMS], model_fits=result["model_fits"])


def run(workers):
    base, revision, cfg, parent_summary, identity = verify_inputs()
    out = primary.ROOT / OUT
    with owner_lock(out, "readout"):
        terminal = out / "summary.json"
        state = out / "run_status.json"
        if terminal.exists():
            if json.loads(terminal.read_text())["identity"] != identity:
                raise ValueError("retained CMx CAR results use another identity")
            return
        if state.exists() and json.loads(state.read_text())["identity"] != identity:
            raise ValueError("previous CMx CAR run uses another identity")
        atomic_json(state, dict(status="running", identity=identity, workers=workers))
        try:
            meta = pd.read_csv(base / "records_local.csv")
            np.testing.assert_array_equal(meta.record_row, np.arange(52))
            with np.load(base / "prepared.npz", allow_pickle=False) as old, np.load(
                    revision / "prepared_transient.npz", allow_pickle=False) as new:
                np.testing.assert_array_equal(old["bpm_grid"], new["bpm_grid"])
                supports = {}
                for support in SUPPORTS:
                    with TemporaryDirectory(prefix="cmx_car_fit_", dir=out) as tmp:
                        supports[support] = evaluate_panel(meta, old, new, cfg, support, base, revision,
                                                           parent_summary, Path(tmp), workers)
                    print(f"completed {support} support", flush=True)
            atomic_json(terminal, dict(experiment_id=EXPERIMENT, status="completed", identity=identity,
                supports=supports, unit="target participant; replay first averages all donors per target record",
                analysis="exploratory reuse of the original held people"))
            atomic_json(state, dict(status="completed", identity=identity, workers=workers))
        except BaseException as error:
            atomic_json(state, dict(status="failed", identity=identity, workers=workers,
                                    error=f"{type(error).__name__}: {error}"))
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 10), default=6)
    run(parser.parse_args().workers)
