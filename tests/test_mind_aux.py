import numpy as np
import pandas as pd
import pytest

from src.data.mind_aux import (
    AUX_CHANNELS, TRIGGER, align_direction_markers, assess_trigger, auxiliary_descriptors,
    channel_quality, load_curry_scalp, native_window, read_curry_events, read_curry_spec, scalp_calibration,
    verify_curry_hardware_trigger,
)


def fixture(tmp_path, samples=20):
    p = tmp_path / "native"
    names = [f"Scalp{i}" for i in range(1, 65)]
    def group(suffix, count, indices, unit):
        return (f"DEVICE_PARAMETERS{suffix} START\nNumChanThisGroup={count}\nDataUnit={unit}\n"
                f"CommonOffset=0\nCommonScale=1\nDEVICE_PARAMETERS{suffix} END\n"
                f"CHAN_IN_FILE{suffix} START_LIST\t# Do not edit!\n"
                + "\n".join(str(i) for i in indices) + f"\nCHAN_IN_FILE{suffix} END_LIST\n")
    p.with_suffix(".dap").write_text(
        f"DATA_PARAMETERS START\nNumSamples={samples}\nNumChannels=69\nNumTrials=1\nSampleFreqHz=1000\n"
        "SampleTimeUsec=1000\nDataFormat=FLOAT\nDataByteOrder=INTEL\nDataSampOrder=SAMP\nDATA_PARAMETERS END\n"
        + group("", 64, [2, 1, *range(3, 65)], "uV") + group("_OTHERS", 5, range(65, 70), "unknown")
    )
    p.with_suffix(".rs3").write_text(
        "LABELS START\nIgnoredHeader=69\nLABELS END\nLABELS START_LIST\t# Do not edit!\n" + "\n".join(names)
        + "\nLABELS END_LIST\nLABELS_OTHERS START_LIST\t# Do not edit!\n"
        + "\n".join((*AUX_CHANNELS, TRIGGER)) + "\nLABELS_OTHERS END_LIST\n"
    )
    values = np.arange(samples * 69, dtype="<f4").reshape(samples, 69)
    values.tofile(p.with_suffix(".dat"))
    return p, values


def test_header_frame_and_labels_round_trip_fixture(tmp_path):
    p, raw = fixture(tmp_path)
    info = read_curry_spec(p.with_suffix(".dap"), p.with_suffix(".rs3"))
    assert info.channels[:2] == ("Scalp2", "Scalp1")
    assert info.channels[-5:] == (*AUX_CHANNELS, TRIGGER)
    assert info.units[-5:] == ("unknown",) * 5
    array = info.open_data(p.with_suffix(".dat"))
    np.testing.assert_array_equal(array[2:6, info.slot(("Scalp1", "EMG"))], raw[2:6, [1, 67]])
    p.with_suffix(".dat").write_bytes(b"partial")
    with pytest.raises(ValueError, match="frame count"):
        info.open_data(p.with_suffix(".dat"))


def test_event_order_and_trigger_validation_are_independent(tmp_path):
    p, _ = fixture(tmp_path)
    info = read_curry_spec(p.with_suffix(".dap"), p.with_suffix(".rs3"))
    p.with_suffix(".ceo").write_text("NUMBER_LIST START_LIST\t# Do not edit!\n5 0 4 -1 5 5 0 0 0 0 0\n"
                                    "15 0 5 -1 15 15 0 0 0 0 0\nNUMBER_LIST END_LIST\n")
    marks = read_curry_events(p.with_suffix(".ceo"), info)
    a, _, timing = align_direction_markers(marks, marks - np.array([1, 0]))
    assert timing["curry_minus_bids_samples"] == 1
    trigger = np.zeros(20)
    trigger[5] = 4
    trigger[15] = 5
    assert assess_trigger(trigger, a[:, 0], a[:, 1]).all()
    with pytest.raises(ValueError, match="sequences"):
        align_direction_markers(marks, marks[::-1])


def test_native_support_and_quality_and_spectral_bands():
    assert native_window(8000, 3000, (-2, 0), 1000) == slice(1000, 3000)
    with pytest.raises(ValueError, match="outside"):
        native_window(8000, 1000, (-2, 0), 1000)
    t = np.arange(3000) / 1000
    waves = np.sin(2 * np.pi * t[:, None] * np.array([2, 8, 12, 125]))
    features = auxiliary_descriptors(waves, 1000)
    assert features.shape == (4, 6)
    assert features[0, 3] > features[0, 4] + 10
    assert features[3, 5] > features[3, 4] + 10
    assert channel_quality(np.ones(8))["flat"]
    assert channel_quality([0, 0, .1, 4, 4, 4])["endpoint_plateau_fraction"] == 3 / 5


def test_scalp_comparison_checks_sample_gain_and_affine_offset():
    base = np.linspace(-2, 2, 101).reshape(-1, 1)
    r = scalp_calibration((part, 2 * part + 3) for part in np.array_split(base, 4))
    np.testing.assert_allclose(r["r"], 1)
    np.testing.assert_allclose(r["bids_per_raw_gain"], 2)
    np.testing.assert_allclose(r["offset_uv"], 3)


def test_native_curry_panel_uses_physical_register_and_bids_name_order(tmp_path):
    p, raw = fixture(tmp_path, samples=128)
    codes = np.r_[3, np.tile([4, 5], 10), 3, np.tile([6, 7], 10)]
    samples = 3 * np.arange(1, len(codes) + 1)
    events = np.column_stack((samples, codes))
    p.with_suffix(".ceo").write_text(
        "NUMBER_LIST START_LIST\n"
        + "".join(f"{sample} 0 {code} -1 {sample} {sample} 0 0 0 0 0\n" for sample, code in events)
        + "NUMBER_LIST END_LIST\n"
    )
    raw[:, -1] = 0xFF00
    raw[samples, -1] += codes
    raw.tofile(p.with_suffix(".dat"))
    assert verify_curry_hardware_trigger(raw[:, -1], events)["direction_edges_verified"] == 40
    paths = {("eeg", f"curry_{ext}"): p.with_suffix(f".{ext}") for ext in ("dap", "rs3", "ceo", "dat")}
    names = [f"Scalp{i}" for i in range(1, 65)]
    markers = pd.DataFrame(events, columns=["sample", "value"])
    eeg, valid, native, timing, auxiliary = load_curry_scalp(paths, names, markers, ["good", "bad"] + ["n/a"] * 62)
    np.testing.assert_array_equal(eeg.values[:, :2], raw[:, [1, 0]])
    np.testing.assert_array_equal(auxiliary["values"], raw[:, 64:68])
    assert tuple(eeg.auxiliary_channel_names) == AUX_CHANNELS and auxiliary["units"] == ("unknown",) * 4
    np.testing.assert_array_equal(native.to_numpy(), markers.to_numpy())
    assert valid[:, 0].all() and not valid[:, 1].any() and timing["curry_minus_bids_samples"] == 0
    raw[samples[1], -1] = 0xFF05
    with pytest.raises(ValueError, match="hardware Trigger word"):
        verify_curry_hardware_trigger(raw[:, -1], events)
