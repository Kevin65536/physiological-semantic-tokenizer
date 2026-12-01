from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
import fit_open_dlr_coupling as trial


def test_optical_transform_matches_repository_mbll_for_each_native_pathlength():
    config = trial.configuration(trial.CONFIG)
    density = np.full((4, 1, 2), [.02, -.01])
    pairs = [{"distance_mm": 7.3}, {"distance_mm": 26.8}]
    wavelengths = (760., 850.)
    transforms = trial.optical_transform(pairs, wavelengths, config)
    for pair, transform in zip(pairs, transforms, strict=True):
        expected, _ = trial.modified_beer_lambert(
            density, wavelengths_nm=wavelengths,
            source_detector_distance_cm=pair["distance_mm"] / 10,
            partial_pathlength_factor=config["features"]["relative_mbll_assumed_dpf"],
        )
        np.testing.assert_allclose(density @ transform.T, expected)


def test_donor_permutation_uses_same_person_block_phase_and_both_clocks():
    n = 8
    timing = np.arange(n) * 27.
    timing[2] = 70.
    data = pd.DataFrame(dict(subject="01", block=0, ordinal=np.arange(n), eeg_time=timing,
                             optical_time=timing + 11.))
    donor = trial.substitute(data, np.ones(len(data), bool), 20.25)
    matched = donor >= 0
    np.testing.assert_array_equal(np.sort(donor[matched]), np.flatnonzero(matched))
    assert (np.abs(data.eeg_time.to_numpy()[donor[matched]] - timing[matched]) >= 20.25).all()
    assert np.all((donor[matched] >= 4) == (data.ordinal.to_numpy()[matched] >= 4))


def test_early_eeg_has_strict_support_and_late_intensity_cannot_enter_history():
    cfg = trial.configuration(trial.CONFIG)
    eeg_time = np.arange(30000) / 500
    wave = np.sin(eeg_time * 6 * 2 * np.pi)[:, None] * np.ones((1, 6))
    at = 23.
    wave[(eeg_time >= at) & (eeg_time < at + 2)] *= 2
    estimate, valid = trial.eeg_window(wave, eeg_time, at, list(range(6)), cfg)
    assert valid
    np.testing.assert_allclose(estimate, np.full((6, 2), 20 * np.log10(2)), atol=1e-5)
    wave[eeg_time >= at + 2] = 20000
    np.testing.assert_array_equal(trial.eeg_window(wave, eeg_time, at, list(range(6)), cfg)[0], estimate)
    time = np.arange(1000) * .098304
    raw = np.ones((len(time), 3, 2)) * 100
    transforms = np.broadcast_to(np.eye(2), (3, 2, 2))
    unchanged, passed = trial.optical_windows(raw, time, at, transforms, cfg)
    raw[time >= at + 2.25] *= 1.1
    altered, _ = trial.optical_windows(raw, time, at, transforms, cfg)
    assert passed.all() and np.any(altered[:, 5:] != unchanged[:, 5:])
    np.testing.assert_array_equal(altered[:, :5], unchanged[:, :5])


def test_local_short_prediction_uses_only_fit_people_pre_event_bins():
    rng = np.random.default_rng(722)
    short = rng.normal(size=(40, 9, 2))
    long = short @ [[2., 0.5], [-1., 1.]]
    people = np.arange(29)
    projected, diagnostics = trial.current_outcome(long, short, people, "projected_long")
    np.testing.assert_allclose(projected, 0, atol=1e-12)
    short[29:, 5:] *= 2
    rerun, same = trial.current_outcome(long, short, people, "projected_long")
    assert diagnostics == same and np.max(np.abs(rerun[29:])) > 1
    np.testing.assert_array_equal(rerun[:29], projected[:29])


def test_grouped_planted_shared_early_source_beats_local_history_and_donors():
    config = trial.configuration(trial.CONFIG)
    rng = np.random.default_rng(13)
    n = 108
    meta = pd.DataFrame(dict(subject=np.repeat(np.arange(9), 12)))
    x = rng.normal(size=(n, 6))
    other = rng.normal(size=(n, 6))
    hb = rng.normal(size=(n, 9, 2))
    short = rng.normal(size=hb.shape)
    hb[:, 5:] = x[:, :1, None] + rng.normal(size=(n, 4, 2)) * .05
    donor = np.arange(n).reshape(9, 12)[:, ::-1].reshape(-1)
    scores, choices, arrays = trial.nested_endpoint(meta, hb, short, x, other, rng.normal(size=(n, 2)),
                                                    donor, np.arange(n), "raw_long", config)
    mean = scores.groupby("method").nmse.mean()
    assert mean["early"] < 0.05 * min(mean["history"], mean["donor"])
    assert set(arrays["predicted"]) == set(trial.CONTROLS)
    assert all(not set(x["train_people"]) & set(x["held_people"]) for x in choices)
