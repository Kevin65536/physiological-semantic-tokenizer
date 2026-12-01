import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
import score_open_cmx_codec as study


def prompts(start):
    return pd.DataFrame(dict(trial_type=["start", *["target"] * 72], onset=[start - 1, *[start + 2.5 * i for i in range(72)]],
                             duration=[0.5, *[1.5] * 72]))


def test_signed_record_anchor_and_gap_do_not_shift_subsequent_windows():
    events = prompts(-5.0)
    starts = study.active_starts(events)
    np.testing.assert_array_equal(starts, -5.0 + np.arange(29) * 6)
    ticks = np.arange(-70, 1661) / 10
    ticks = ticks[ticks != -1.0]
    x = np.broadcast_to(ticks[:, None, None], (len(ticks), 8, 2)).copy()
    mask = np.ones(x.shape, bool)
    mask[ticks == 3.0, 3, 0] = False
    support, waves = study.windows(study.ASSESSMENT[0], ticks, x, mask, starts[:3])
    assert support.loc[support["clip"].eq(0), "status"].eq("missing_times_or_native_gap").all()
    assert support.status.eq("invalid_paired_optical_support").sum() == 1
    assert len(waves) == 15
    first = support[support.status.eq("scored")].iloc[0]
    assert (first["clip"], first.first_sample_s, first.start_s) == (1, 1.0, 1.0)
    assert waves[0, 0, 0] == 1.0
    assert waves[-1, -1, 0] == np.float32(12.9)
    with pytest.raises(ValueError, match="72 ordered prompts"):
        study.active_starts(events.iloc[:-1])


def test_pfc_reorders_by_name_and_rejects_other_coordinate_or_missing_site():
    ticks = np.arange(60) / 10
    values = np.broadcast_to(np.arange(8)[None, :, None], (60, 8, 2)).copy()
    mask = np.ones(values.shape, bool)
    _, aligned, aligned_mask = study.normalize_sites(ticks, values, mask, study.SITES[::-1], study.UNIT)
    np.testing.assert_array_equal(aligned[0, :, 0], np.arange(7, -1, -1))
    assert aligned_mask.all()
    with pytest.raises(ValueError, match="coordinates"):
        study.normalize_sites(ticks, values, mask, study.SITES, "uM")
    with pytest.raises(ValueError, match="site identities"):
        study.normalize_sites(ticks, values[:, :-1], mask[:, :-1], study.SITES[:-1], study.UNIT)


def test_fifty_hz_filter_reduces_alias_and_retains_native_gaps():
    native = np.arange(0, 200, 0.02)
    low = np.sin(2 * np.pi * 0.075 * native)
    taper = np.sin(np.pi * native / 200) ** 4
    signals = low + 10 * taper * np.cos(2 * np.pi * 10.075 * native)
    values = np.broadcast_to(signals[:, None, None], (len(native), 2, 2)).copy()
    mask = np.ones(values.shape, bool)
    mask[(native >= 85) & (native <= 88), 1, 1] = False
    grid, waveform, status = study.matched_grid(native, values, mask)
    _, filtered_low, _ = study.matched_grid(native, np.broadcast_to(low[:, None, None], values.shape), mask)
    assert np.allclose(np.diff(grid), 0.1)
    keep = (grid >= 50) & (grid <= 150)
    assert np.sqrt(np.mean(np.square(waveform[keep, 0, 0] - filtered_low[keep, 0, 0]))) < 0.01
    assert status[grid == 86, 0].all()
    assert not status[grid == 86, 1].any()
    assert np.isnan(waveform[grid == 86, 1]).all()


def test_affine_weights_equal_people_and_refuses_any_held_person():
    meta = pd.DataFrame(dict(subject=[*([study.CALIBRATION[0]] * 3), study.CALIBRATION[1]], session=[study.SESSION] * 4,
                             site=[study.SITES[0]] * 4, clip=[0, 1, 2, 0]))
    levels = np.array([[1, 2], [1, 2], [1, 2], [5, 10]], dtype=np.float32)
    clips = np.broadcast_to(levels[:, None], (4, 60, 2))
    scale = np.array([1.0, 8.0])
    center = np.array([10, 40])
    alpha = study.fit_affine(meta, clips, center, scale)
    np.testing.assert_allclose(alpha["external_mean"], [3, 6])
    np.testing.assert_allclose(alpha["multiplier"], [0.5, 2])
    np.testing.assert_allclose(alpha["offset"], [8.5, 28])
    with pytest.raises(ValueError, match="only admitted"):
        study.fit_affine(meta.assign(subject=study.ASSESSMENT[0]), clips, center, scale)


def test_person_pairing_equal_seed_and_color_contrast():
    rows = []
    for subject, seed, color, arm in study.product(study.ASSESSMENT[:2], (1301, 1327, 1361), study.upstream.COLORS, study.FROZEN):
        score = (1.0 if arm == "local" else 0.5) + (2.0 if color == "HbR" else 0)
        rows.append(dict(mapping="calibrated", mode=arm, seed=seed, subject=subject, color=color,
                         **dict.fromkeys(study.PERSON_METRICS, score)))
    result = study.contrasts(pd.DataFrame(rows), {"bootstrap_seed": 6, "bootstrap_draws": 30})
    primary = result.query("color == 'mean_HbO_HbR' & candidate == 'whole_residual' & metric == 'centered_nmse'").iloc[0]
    assert (primary.people, primary.people_improved, primary.local_mean, primary.mean_improvement, primary.low) == (2, 2, 2, 0.5, 0.5)


def test_guarded_reader_checks_native_recipe_and_routes_declared_split():
    time = np.arange(0, 215, 0.1)
    data = np.broadcast_to(np.sin(time)[:, None, None], (len(time), 8, 2)).copy()
    measurement = dict(wavelengths_nm=[760, 850], source_detector_distance_cm=3.0, partial_pathlength_factor=6.0,
                       output_unit=study.UNIT, producer_distance_mm={"PFC": 35},
                       baseline=dict(kind="per_record_optical_median", seconds=[20.0, 25.0]))
    optical = SimpleNamespace(pair_names=study.SITES, regions=("PFC",) * 8, timestamps_s=time,
                              values=data, valid_mask=np.ones(data.shape, bool), unit=study.UNIT, measurement=measurement)
    accesses = []

    def read(_, subject, *, split, include_eeg):
        accesses.append((subject, split, include_eeg))
        return SimpleNamespace(fnirs=optical, subject=subject, events=prompts(26.0), provenance={})

    wrapped = study.make_reader(SimpleNamespace(load_cmx_record=read))
    assert wrapped(study.CALIBRATION[0])[-1]["relative_recipe_identity"]
    assert accesses == [(study.CALIBRATION[0], "calibration", False)]
    with pytest.raises(ValueError, match="outside fixed public split"):
        wrapped("sub-008")
    optical.measurement = dict(measurement, source_detector_distance_cm=3.5)
    with pytest.raises(ValueError, match="prescore clarification"):
        wrapped(study.ASSESSMENT[0])
    assert accesses[-1] == (study.ASSESSMENT[0], "development", False)
