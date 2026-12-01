import numpy as np
import pytest

from src.data import zenodo_autonomic, zenodo_record_transport
from src.foundation import cardiac_rate, cardiac_transport


def _oscillator(rate, seconds, bpm, channels):
    time = np.arange(round(rate * seconds)) / rate
    phase = np.linspace(0, .2, channels)
    return np.sin(2 * np.pi * bpm / 60 * time[:, None] + phase)


def test_channel_set_handles_native_optical_rate_and_held_export_without_wavelengths():
    source = _oscillator(10, 61, 82, 32)
    result = cardiac_transport.record_rate_evidence(source, 10, feature="optical")
    # Different device, independent longer observation, and held values on a common export grid.
    held = np.repeat(_oscillator(10, 97, 82, 16), 25, axis=0)
    external = cardiac_transport.record_rate_evidence(held, 250, feature="optical")
    assert (result.planned_windows, external.planned_windows) == (2, 3)
    assert result.pooled.available and external.pooled.available
    assert result.physical_bpm == pytest.approx(82, abs=2)
    assert external.physical_bpm == pytest.approx(82, abs=2)
    assert not np.any(result.pooled.scores[:, cardiac_rate.SCORE_NAMES.index("wavelength_agreement")])
    assert not np.any(external.pooled.scores[:, cardiac_rate.SCORE_NAMES.index("wavelength_agreement")])


def test_generic_eeg_and_source_only_readout_predict_a_different_channel_count():
    truth = [63., 82., 109., 134.]
    source = [cardiac_transport.record_rate_evidence(_oscillator(250, 60, bpm, 32), 250,
                                                    feature="eeg_voltage").pooled for bpm in truth]
    reader = cardiac_rate.fit_rate_readout(source, None, truth, ridge=.01)
    sample = _oscillator(250, 64, 106., 16)
    a = cardiac_transport.record_rate_evidence(sample, 250, feature="eeg_voltage")
    b = cardiac_transport.record_rate_evidence(sample[:, ::-1], 250, feature="eeg_voltage")
    np.testing.assert_allclose(a.pooled.scores, b.pooled.scores, atol=1e-6)
    assert reader.predict([a.pooled], None).item() == pytest.approx(106., abs=8)
    blank = cardiac_transport.record_rate_evidence(sample[:7500], 250, feature="eeg_voltage")
    assert not blank.pooled.available and blank.used_windows == blank.planned_windows == 1

    time = np.arange(60 * 250) / 250
    carrier = np.sin(2 * np.pi * 14 * time)
    scalp = (1 + .6 * _oscillator(250, 60, 93., 16)) * carrier[:, None]
    energy = cardiac_transport.record_rate_evidence(scalp, 250, feature="eeg_energy")
    assert energy.pooled.available and energy.physical_bpm == pytest.approx(93., abs=2)


def test_matched_donors_are_all_other_people_with_same_ordinal():
    keys = [(f"anonymous-{i}", ordinal) for i in range(7) for ordinal in (1, 2)]
    donors = cardiac_transport.same_ordinal_donors(keys)
    assert sum(map(len, donors)) == 84
    assert all(len(j) == 6 for j in donors)
    for recipient, matches in enumerate(donors):
        assert all(keys[donor][0] != keys[recipient][0] and keys[donor][1] == keys[recipient][1] for donor in matches)
    with pytest.raises(ValueError, match="unique"):
        cardiac_transport.same_ordinal_donors(keys + [keys[0]])


def test_transport_selection_excludes_pilot_and_does_not_replace_missing_date():
    names = []
    for person in range(1, 9):
        for date in ("3.2.2025_c1", "11.2.2025_c1", "15.2.2025_c1"):
            folder = f"p{person}/{date}"
            names.append(dict(path=f"{folder}/record.mat"))
            if (person, date) != (2, "3.2.2025_c1"):
                names.append(dict(path=f"{folder}/{zenodo_autonomic.POLAR_HR_NAME}"))
            names.append(dict(path=f"{folder}/EVENT_unused.csv"))
    plan = zenodo_record_transport.select_transport_records(names)
    assert len(plan) == 14 and len({row["subject"] for row in plan}) == 7
    assert all(row["subject"] != "anonymous-01" and "15.2.2025" not in row["mat"]["path"] for row in plan)
    assert plan[0]["ordinal"] == 1 and plan[0]["polar"] is None
    assert plan[1]["ordinal"] == 2 and plan[1]["polar"] is not None
