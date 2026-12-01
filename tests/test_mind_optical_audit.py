"""Known-signed waveform controls for the bounded vendor/BIDS cross-check."""
import numpy as np
import pytest

from src.data.mind_mi2d import EXTINCTION
from src.data.mind_optical_audit import color_agreement, match_absorbance_support


def test_exact_contiguous_crop_preserves_negative_absorbance_and_wavelength_order():
    rng = np.random.default_rng(34326)
    absorbance = rng.normal(size=(500, 5, 3))
    time = np.arange(len(absorbance)) / 47.62
    planned = absorbance[34:134]
    aligned, result = match_absorbance_support(time, absorbance, time[:100], planned.astype("f4"))
    assert aligned == slice(34, 134)
    assert result["max_abs_absorbance_error"] < 2.e-7
    with pytest.raises(ValueError, match="unique"):
        match_absorbance_support(time, absorbance, time[:100], planned[..., ::-1])
    with pytest.raises(ValueError, match="unique"):
        match_absorbance_support(time, absorbance, time[:100], -planned)


def test_known_mixture_recovers_both_colors_with_correct_scale_and_keeps_all_three_complete():
    rng = np.random.default_rng(564)
    vendor = rng.normal(size=(75, 3, 2))
    absorbance = vendor @ EXTINCTION.T
    absorbance[0, 0, 1] = np.nan
    values = color_agreement(absorbance, vendor)
    prahl = [part for part in values if part["transform"] == "prahl_three_wavelength"]
    assert len(prahl) == 6
    assert all(part["correlation"] > 1 - 1.e-12 for part in prahl)
    assert all(abs(part["index_over_vendor_SD"] - 1.0) < 1.e-12 for part in prahl)
    assert {part["samples"] for part in values if part["pair"] == 1} == {74}


def test_vendor_reader_preserves_explicit_channel_and_color_fields(tmp_path):
    from src.data.mind_optical_audit import read_labnirs_export

    path = tmp_path / "labnirs.TXT"
    fields = ["Time(sec)", "Task", "Mark", "Count"]
    values = np.arange(51 * 6).reshape(51, 6) - 10.
    for role in ("oxyHb", "deoxyHb", "totalHb", "Abs780nm", "Abs805nm", "Abs830nm") * 51:
        fields.append(role)
    names = [""] * 4 + [f"ch- {i}" for i in range(1, 52) for _ in range(6)]
    pairs = "".join(f"({(i-1)//3+1},{(i-1)%3+1})" for i in range(1, 52))
    rows = ["\t".join(map(str, [sample / 47.62, 0, 0, sample, *values.ravel()])) for sample in range(4)]
    path.write_text("\n".join(["Output Mode\tContinious\tTask No.\t\tData Type\tHb&abs",
                               pairs, "\t".join(names), "\t".join(fields), *rows]))
    record = read_labnirs_export(path)
    np.testing.assert_array_equal(record.absorbance[0], values[:, 3:])
    np.testing.assert_array_equal(record.hemoglobin[-1], values[:, :2])
    assert len(record.hardware_pair_ids) == len(set(record.hardware_pair_ids)) == 51
    path.write_text(path.read_text().replace("ch- 20", "ch- 30"))
    with pytest.raises(ValueError, match="channel labels"):
        read_labnirs_export(path)


def test_vendor_and_embedded_hb_compare_in_fixed_site_and_time_order():
    from src.data.mind_optical_audit import PublishedHb, VendorOptical, vendor_clock_agreement

    trace = np.arange(32.).reshape(8, 2, 2) * -.012875
    time = np.arange(len(trace)) / 47.62
    ref = VendorOptical(time, np.empty((0,)), trace, trace.sum(-1), ((1, 1), (1, 2)))
    bids = PublishedHb(time.copy(), trace.astype("f4"), (("S1", "D1"), ("S1", "D2")), (None,) * 4, (780., 805.))
    check, effects = vendor_clock_agreement(ref, bids)
    assert check["exactly_equal_after_serial_float_cast"]
    assert check["slope_sign_agreement_on_nonzero_vendor_steps"] == 1.
    assert len(effects) == 4
    broken = PublishedHb(time + .021, bids.values, bids.pair_ids, bids.data_unit_fields, bids.declared_wavelength_tags_nm)
    with pytest.raises(ValueError, match="independent local clock"):
        vendor_clock_agreement(ref, broken)
