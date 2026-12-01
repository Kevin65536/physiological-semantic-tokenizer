"""Independently replay the retained Zenodo transport tables without signals."""

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from fetch_open_cmx import atomic_json
from src.data.zenodo_record_transport import OUT
from src.utils.io import file_sha256


ROOT = Path(__file__).resolve().parents[2]
METHODS = ("population_median", "physical_eeg_voltage", "physical_eeg_energy", "physical_optical",
           "physical_fusion", "eeg", "optical", "fusion")


def table(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def check_paired_summary(person_values, retained):
    values = np.asarray(person_values, dtype=float)
    rng = np.random.default_rng(2602)
    sampling = rng.integers(len(values), size=(4000, len(values)))
    limits = np.quantile(values[sampling].mean(axis=1), [.025, .975])
    np.testing.assert_allclose([values.mean(), *limits], [retained["estimate_bpm"], *retained["ci95_bpm"]],
                               rtol=1.e-9, atol=1.e-9)


def verify(out):
    summary = json.loads((out / "summary_public.json").read_text())
    checkpoint_path, selection_path = out / "source_checkpoint_local.json", out / "selection_local.json"
    checkpoint, selection = (json.loads(path.read_text()) for path in (checkpoint_path, selection_path))
    ledgers = table(out / "record_predictions_local.csv")
    replay = table(out / "donor_predictions_local.csv")
    figures = json.loads((out / "plot_selection_local.json").read_text())
    log = (out / "supervisor.log").read_text()
    if (summary["source_checkpoint_sha256"] != file_sha256(checkpoint_path)
            or summary["external_selection_sha256"] != file_sha256(selection_path)
            or checkpoint["selection_sha256"] != file_sha256(selection_path)
            or not 0 <= log.index("no external member read") < log.index("Frozen source checkpoint")
            < log.index("External predictor files accounted for")
            or not selection_path.stat().st_mtime_ns < checkpoint_path.stat().st_mtime_ns
            < (out / "record_predictions_local.csv").stat().st_mtime_ns):
        raise ValueError("Retained source selection, freeze chronology or checkpoint identity differs")
    source = checkpoint["training_record_audit"]
    groups = [person for fold in checkpoint["source_only_folds"] for person in fold]
    if (len(source) != 36 or len(groups) != 9 or len(set(groups)) != 9
            or set(groups) != {row["subject"] for row in source}
            or any(row["split"] != "train" or not row["supported"] for row in source)):
        raise ValueError("The source training folds do not preserve the exact fitting people and records")

    keys = [(row["subject"], int(row["ordinal"])) for row in ledgers]
    if (keys != [(row["subject"], row["ordinal"]) for row in selection["records"]]
            or len(set(keys)) != 14 or len({person for person, _ in keys}) != 7
            or any(person == "anonymous-01" for person, _ in keys)
            or any(row["mat_failure"] or row["polar_failure"] for row in ledgers)):
        raise ValueError("External evaluation is missing planned days or includes the pilot participant")
    people = sorted({person for person, _ in keys})
    targets = np.asarray([float(row["target_bpm"]) for row in ledgers])
    predictions = {arm: np.asarray([float(row[arm]) for row in ledgers]) for arm in METHODS}
    errors = {arm: np.abs(values - targets) for arm, values in predictions.items()}
    by_person = defaultdict(dict)
    for index, (person, ordinal) in enumerate(keys):
        by_person[person][ordinal] = index
    local_comparison = []
    for person in people:
        first, second = (by_person[person][ordinal] for ordinal in (1, 2))
        indices = [first, second]
        row = dict(subject=person, target_date2_minus_date1_bpm=targets[second] - targets[first])
        for arm in METHODS:
            row[f"{arm}_mae_bpm"] = errors[arm][indices].mean()
            row[f"{arm}_mae_improvement_vs_population_bpm"] = (errors["population_median"] - errors[arm])[indices].mean()
            row[f"{arm}_date2_minus_date1_bpm"] = predictions[arm][second] - predictions[arm][first]
        local_comparison.append(row)
    for arm in METHODS:
        values = [row[f"{arm}_mae_bpm"] for row in local_comparison]
        check_paired_summary(values, summary["error_by_arm"][arm]["common"])
        changes = [abs(row[f"{arm}_date2_minus_date1_bpm"] - row["target_date2_minus_date1_bpm"]) for row in local_comparison]
        check_paired_summary(changes, summary["between_dates"][arm])
        if arm != "fusion":
            check_paired_summary([a - row["fusion_mae_bpm"] for a, row in zip(values, local_comparison, strict=True)],
                                 summary["paired_comparator_minus_fusion"][arm])
    check_paired_summary([abs(row["target_date2_minus_date1_bpm"]) for row in local_comparison],
                         summary["between_dates"]["no_change"])

    expected = {(i, j) for i, (person, ordinal) in enumerate(keys) for j, (other, day) in enumerate(keys)
                if person != other and ordinal == day}
    permutation = defaultdict(dict)
    for estimate in replay:
        link = (int(estimate["recipient"]), int(estimate["donor"]))
        arm = estimate["exchanged"]
        if link in permutation[arm]:
            raise ValueError("Duplicated recipient/donor exchange")
        permutation[arm][link] = float(estimate["estimate_bpm"])
    if set(permutation) != {"eeg", "optical", "both"} or any(set(links) != expected for links in permutation.values()):
        raise ValueError("Donor comparisons failed exact same-ordinal opportunities")
    for arm, mapping in permutation.items():
        residuals = np.asarray([np.mean([abs(estimate - targets[i]) for (i, _), estimate in mapping.items() if i == row])
                                for row in range(len(keys))])
        shifts = residuals - errors["fusion"]
        merged = [np.mean(shifts[list(by_person[person].values())]) for person in people]
        check_paired_summary(merged, summary["matched_donor"][arm]["donor_minus_true"])
        for person, value in zip(people, merged, strict=True):
            local_comparison[people.index(person)][f"replace_{arm}_mae_minus_true_bpm"] = value

    with (out / "participant_comparison_local.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(local_comparison[0]))
        writer.writeheader()
        writer.writerows(local_comparison)
    cases = []
    for case in figures:
        index = case["record_row"]
        row = ledgers[index]
        cases.append(dict(selection=case["selection"], record_row=index, target_bpm=targets[index],
                          optical_physical_bpm=predictions["physical_optical"][index],
                          optical_readout_bpm=predictions["optical"][index], fusion_bpm=predictions["fusion"][index],
                          fusion_absolute_error_bpm=errors["fusion"][index],
                          mat_span_s=float(row["mat_duration_s"]), polar_span_s=float(row["polar_duration_s"])))
    atomic_json(out / "verification_local.json", dict(
        status="verified_from_retained_tables", summary_sha256=file_sha256(out / "summary_public.json"),
        source_training_records=len(source), source_training_people=len(groups), external_records=len(keys),
        external_people=len(people), donor_pairs_by_arm=dict(Counter(x["exchanged"] for x in replay)),
        participant_comparison_sha256=file_sha256(out / "participant_comparison_local.csv"),
        examples=cases, sources_opened="receipts, predictions, and supervisor log only"))
    return local_comparison, cases


if __name__ == "__main__":
    _, case_set = verify(ROOT / OUT)
    print(json.dumps(case_set, indent=2))
