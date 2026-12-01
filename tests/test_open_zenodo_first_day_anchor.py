from pathlib import Path
import sys

import numpy as np
import pytest

from src.data import zenodo_autonomic, zenodo_first_day_anchor, zenodo_record_transport
from src.foundation import cardiac_rate, cardiac_transport

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
import score_open_zenodo_first_day_anchor as runner


def test_previous_dates_are_preserved_and_all_future_dates_preselected():
    entries = []
    for person in range(1, 9):
        for day in range(1, 7 if person == 5 else 6):
            name = f"p{person}/{day}.2.2025_c1"
            entries.extend(dict(path=f"{name}/{suffix}") for suffix in (
                "record.mat", zenodo_autonomic.POLAR_HR_NAME, "EVENT_untouched.csv"))
    previous = zenodo_record_transport.select_transport_records(entries)
    future = zenodo_first_day_anchor.select_future_records(entries, previous)
    assert len(future) == 22 and sum(row["ordinal"] <= 5 for row in future) == 21
    assert [row["ordinal"] for row in future if row["subject"] == "anonymous-05"] == [3, 4, 5, 6]
    assert all(row["ordinal"] >= 3 and row["days_since_anchor"] >= 2 for row in future)
    tampered = [dict(row) for row in previous]
    tampered[0]["mat"] = None
    with pytest.raises(ValueError, match="previously selected dates"):
        zenodo_first_day_anchor.select_future_records(entries, tampered)


def _sensor(bpm):
    unit = np.exp(-.5 * ((cardiac_rate.BPM_GRID - bpm) / 3) ** 2)
    scores = np.broadcast_to(unit[:, None], (len(unit), len(cardiac_rate.SCORE_NAMES)))
    evidence = cardiac_rate.RateEvidence(scores, np.ones(len(cardiac_rate.QUALITY_NAMES)))
    return cardiac_transport.RecordRateEvidence(evidence, bpm, 5, 5)


class DummyReader:
    def predict(self, eeg, optical):
        return np.asarray([cardiac_rate.consensus_rate(None if eeg is None else eeg[0], optical[0])])


def test_offsets_and_current_sensor_swaps_change_only_their_defined_inputs():
    metadata, features, anchors = [], [], {}
    for i in range(7):
        name, target = f"anonymous-{i + 2:02d}", 70 + 8 * i
        anchors[name] = dict(first_day_polar_bpm=target, offsets_bpm={arm: i for arm in runner.ARMS})
        for ordinal in range(3, 7 if i == 3 else 6):
            metadata.append(dict(subject=name, ordinal=ordinal, target_bpm=target + ordinal + i))
            features.append((_sensor(target + ordinal), _sensor(target + ordinal)))
    predictions, wrong, swaps = runner.make_predictions(metadata, features, anchors,
                                                         {"optical": DummyReader(), "fusion": DummyReader()})
    physical = [x for x in predictions if x["arm"] == "physical_optical"]
    assert len(physical) == 22 and len(wrong) == 22 * 6 * len(runner.ARMS)
    assert all(x["personal"] == x["uncalibrated"] + anchors[x["subject"]]["offsets_bpm"]["physical_optical"] for x in physical)
    assert all(x["ordinal"] != 6 for x in swaps) and len(swaps) == 21 * 6 * 4
    assert all(metadata[x["donor_record_row"]]["subject"] != x["subject"] for x in swaps)
    scored, _ = runner.score(metadata, predictions, wrong, swaps)
    assert scored["primary"]["all_later"]["physical_optical"]["personal"]["mean_bpm"] == 0
    assert scored["primary"]["shared_3_to_5"]["physical_optical"]["personal"]["records"] == 21
