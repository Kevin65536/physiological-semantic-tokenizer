from dataclasses import asdict

import numpy as np
import pytest

from src.inference.hb_forecast_dispersion import (
    ForecastDispersion,
    fit_scale,
    gaussian_crps,
    gaussian_nll,
)


def test_planted_variance_predictor_recovers_signal_without_a_mean_effect():
    rng = np.random.default_rng(815)
    people = np.repeat(np.arange(32), 48)
    eeg = rng.normal(size=len(people))
    nuisance = rng.normal(size=len(people))
    features = np.column_stack((eeg, nuisance))
    reference = np.linspace(0.5, 2.0, 24).reshape(4, 3, 2)
    innovations = rng.normal(size=(len(people), 4, 3, 2))
    innovations[..., 1] = -innovations[..., 0]
    variance = np.exp(1.1 * eeg[:, None, None, None]) * reference
    errors = innovations * np.sqrt(variance)
    train = people < 20

    fitted = fit_scale(features[train], errors[train], people[train], 0.01)
    base = fit_scale(features[train, :0], errors[train], people[train], 0.01)
    output = fitted.predict(features[~train])
    permutation = rng.permutation(features[~train])
    aligned = gaussian_nll(errors[~train], output).mean()

    np.testing.assert_allclose(fitted.coefficients, [1.1 * eeg[train].std(), 0], atol=0.10)
    np.testing.assert_allclose((errors / np.sqrt(reference)).mean(axis=-1), 0, atol=2e-15)
    assert aligned < gaussian_nll(errors[~train], base.predict(features[~train, :0])).mean() - 0.23
    assert aligned < gaussian_nll(errors[~train], fitted.predict(permutation)).mean() - 0.35
    reloaded = ForecastDispersion(**asdict(fitted))
    np.testing.assert_array_equal(output, reloaded.predict(features[~train]))


def test_colored_task_nuisance_does_not_add_held_person_information():
    rng = np.random.default_rng(3986)
    people = np.repeat(np.arange(48), 64)
    stage = np.tile(np.repeat([-1.0, 1.0], 32), 48)
    previous = rng.normal(size=len(people)).reshape(48, 64)
    for time in range(1, previous.shape[1]):
        previous[:, time] = 0.8 * previous[:, time - 1] + 0.6 * previous[:, time]
    eeg = 2.0 * stage + previous.ravel()
    features = np.column_stack((stage, eeg))
    errors = rng.normal(size=(len(people), 4, 3, 2)) * np.exp(0.4 * stage[:, None, None, None])
    train = people < 32

    fitted = fit_scale(features[train], errors[train], people[train], 0.002)
    base = fit_scale(features[train, :1], errors[train], people[train], 0.002)
    estimate = gaussian_nll(errors[~train], fitted.predict(features[~train])).mean()
    reference = gaussian_nll(errors[~train], base.predict(features[~train, :1])).mean()

    assert abs(fitted.coefficients[1]) < 0.04
    assert abs(reference - estimate) < 0.005


def test_replicating_one_person_has_no_effect_on_fitting_or_scaling():
    values = np.array([0.0, 2.0, 3.0, 4.0, 8.0])
    features = np.column_stack((values, np.full(len(values), 7.25)))
    people = np.array(["a", "a", "b", "b", "c"])
    errors = np.column_stack((values + 1, np.zeros_like(values)))
    rows = np.r_[np.arange(len(values)), np.tile([0, 1], 17)]
    first = fit_scale(features, errors, people, 0.10)
    second = fit_scale(features[rows], errors[rows], people[rows], 0.10)
    base = fit_scale(features[:, :0], errors, people, 0.10)
    observed = fit_scale(features, errors[:, 0], people, 0.10)

    np.testing.assert_allclose(first.feature_center, [(1.0 + 3.5 + 8.0) / 3, 7.25])
    assert first.coefficients[1] == 0
    np.testing.assert_allclose(first.predict(features), second.predict(features), rtol=1e-10, atol=0)
    np.testing.assert_allclose(first.predict(features)[:, 0], observed.predict(features))
    np.testing.assert_allclose(base.cell_variance[:1], [(5.0 + 20.5 + 81.0) / 3])
    assert 0 < base.cell_variance[1] < 1e-100
    assert first.predict(features[:0]).shape == (0, 2)


def test_gaussian_scores_and_invalid_inputs():
    errors = np.array([0.0, 0.0])
    variance = np.array([1.0, 4.0])
    np.testing.assert_allclose(gaussian_nll(errors, variance), 0.5 * np.log(2 * np.pi * variance))
    np.testing.assert_allclose(gaussian_crps(errors, variance), np.sqrt(variance) * (np.sqrt(2) - 1) / np.sqrt(np.pi))
    assert gaussian_crps(np.array([3.0]), np.array([1.0]))[0] > 2
    with pytest.raises(ValueError, match="aligned"):
        fit_scale(np.ones((2, 2)), np.ones((3, 1)), [1, 2], 0.1)
    with pytest.raises(ValueError, match="identifier"):
        fit_scale(np.ones((2, 2)), np.ones((2, 1)), [1, None], 0.1)
    with pytest.raises(ValueError, match="finite"):
        fit_scale(np.ones((2, 2)), [np.nan, 0], [1, 2], 0.1)
    with pytest.raises(ValueError, match="penalty"):
        fit_scale(np.ones((2, 2)), [0, 0], [1, 2], -1)
    with pytest.raises(ValueError, match="positive"):
        gaussian_nll(errors, np.zeros_like(errors))
