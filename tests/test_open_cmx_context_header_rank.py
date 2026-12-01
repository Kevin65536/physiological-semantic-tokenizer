"""Two-device exported rank has a distinct estimand from elapsed visit time."""
from datetime import datetime, timedelta
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
from audit_open_cmx_context_header_rank import TASKS, compare, export_rank


def test_export_rank_has_no_absolute_cross_device_origin_requirement():
    eeg = datetime(2024, 1, 3, 10, 1)
    nirs = datetime(2024, 1, 6, 12, 2)
    assert export_rank((eeg, nirs), (eeg + timedelta(seconds=3490), nirs + timedelta(hours=1))) == (
        "agrees_on_export_rank", True)
    assert export_rank((eeg, nirs), (eeg + timedelta(seconds=3490), nirs - timedelta(hours=1))) == (
        "discordant_or_tied_device_ranks", None)


def test_rank_orientation_trains_only_on_fit_and_matches_common_active_people():
    clocks = pd.DataFrame([
        dict(split="train", subject="sub-001", session="ses-01", rank_status="agrees_on_export_rank", combined_exported_later=False),
        dict(split="train", subject="sub-001", session="ses-02", rank_status="agrees_on_export_rank", combined_exported_later=False),
        dict(split="validation", subject="sub-007", session="ses-03", rank_status="agrees_on_export_rank", combined_exported_later=True),
        dict(split="validation", subject="sub-009", session="ses-03", rank_status="discordant_or_tied_device_ranks", combined_exported_later=None),
    ])
    active = pd.DataFrame([
        dict(split="validation", subject=person, session="ses-03", method="eeg", task=task, seed=17, correct=True)
        for person in ("sub-007", "sub-009") for task in TASKS
    ])
    people, result = compare(clocks, active)
    assert set(people.subject) == {"sub-007"}
    assert result["fit_later_rank_label"] == TASKS[0]
    assert people.set_index("method").balanced_accuracy.to_dict() == {"eeg": 1.0, "concordant_export_rank": 0.0}
