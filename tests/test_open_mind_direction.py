from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
import train_open_mind_direction as run
from src.foundation.mind_direction import DirectionReadout, LagReadout, LearnedSpectrum


def test_exact_automatic_source_and_supported_delays(tmp_path):
    cfg = run.read_config()
    assert set(cfg["source_people"]["train"]).isdisjoint(cfg["source_people"]["validation"])
    support = cfg["support"]
    low = run.time_views(support, -.15)
    assert low.shape == (6, 3) and low[0, -1] > 1.0
    assert np.allclose(run.time_views(support, .15) - low, .30)
    cfg["source_people"]["validation"] = [2, 3, 4, 18, 22, 24]
    path = tmp_path / "invalid.yml"
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="automatic-marker"):
        run.read_config(path)


def test_native_vendor_amendment_retains_frozen_estimands_and_a_distinct_output():
    original, amendment = run.read_config(), run.read_config(run.VENDOR_CONFIG)
    for key in ("source_people", "source_runs", "labels", "support", "training", "mechanism", "utility", "scoring"):
        assert original[key] == amendment[key]
    assert amendment["source_manifest"] == run.VENDOR_MANIFEST
    assert amendment["source_schema"] == run.VENDOR_SCHEMA
    assert original["output"] != amendment["output"]


def test_native_clips_fence_both_observed_and_held_samples():
    rng = np.random.default_rng(11)
    e = rng.normal(size=(17000, 2))
    valid = np.ones_like(e, dtype=bool)
    later = e.copy()
    later[10000:] += 20000
    np.testing.assert_array_equal(run.eeg_bins(e, valid, 1000, 5, (2, 5)), run.eeg_bins(later, valid, 1000, 5, (2, 5)))
    with pytest.raises(ValueError, match="incomplete EEG start or end"):
        run.eeg_bins(e, valid, 1000, 14, (2, 5))
    rng = np.random.default_rng(23)
    t = np.arange(3000) / 47.62
    x = rng.normal(size=(len(t), 4, 2))
    valid = np.ones_like(x, dtype=bool)
    external = x.copy()
    external[t < 10.5] += 9000
    external[t >= 16.5] -= 9000
    target = run.hb_bins(t, x, valid, 5, (5.5, 11.5), 47.62)
    assert target.shape == (6, 4, 2)
    np.testing.assert_array_equal(target, run.hb_bins(t, external, valid, 5, (5.5, 11.5), 47.62))


def test_donor_is_phase_and_clock_matched_and_utility_is_label_blind():
    x = pd.DataFrame(dict(subject="sub-01", run=1, session=1, value=[4, 5, 5, 4, 5, 4], trial_ordinal=np.arange(6),
                          eeg_onset_s=32+27*np.arange(6), fnirs_onset_s=2+27*np.arange(6)))
    d = run.matched_donors(x, 119)
    assert len(np.unique(d)) == len(x)
    np.testing.assert_array_equal(x.value, x.value.iloc[d])
    assert (np.abs(x[run.CLOCKS].to_numpy() - x[run.CLOCKS].iloc[d].to_numpy()) >= 26).all()
    model = run.matched_donors(x, 119, conditional=False)
    changed = x.assign(value=[4, 4, 4, 5, 5, 5])
    np.testing.assert_array_equal(run.matched_donors(changed, 119, conditional=False), model)
    assert run.matched_donors(x.iloc[:1], 119).item() == -1
    sparse = x.assign(value=[4, 5, 5, 4, 5, 6])
    keep = run.common_donor_support(sparse, 119)
    assert len(keep) == 5
    admitted = sparse.iloc[keep].reset_index(drop=True)
    for conditional in (True, False):
        assert np.all(run.matched_donors(admitted, 119, conditional=conditional) >= 0)


def test_native_geometry_keeps_two_homologous_distinct_sets():
    geometry = {"c3": [-.05, 0., 0.], "c4": [.05, 0., 0.]}
    positions = np.asarray([[x, y, 0.] for x in [-.05, .05] for y in [.01, .02, .03, .04, .05]])
    selected, panels = run.geometry_panel(geometry, positions, [str(i) for i in range(10)], run.read_config()["support"])
    np.testing.assert_array_equal(selected, [0, 1, 2, 3, 5, 6, 7, 8])
    assert [value[0] for value in panels] == ["C3"] * 4 + ["C4"] * 4
    positions[1] = np.nan
    with pytest.raises(ValueError, match="same-cap"):
        run.geometry_panel(geometry, positions, [str(i) for i in range(10)], run.read_config()["support"])
    flags = np.ones(len(positions), dtype=bool)
    flags[1] = False
    selected, _ = run.geometry_panel(geometry, positions, [str(i) for i in range(10)], run.read_config()["support"], flags)
    np.testing.assert_array_equal(selected, [0, 2, 3, 4, 5, 6, 7, 8])


def test_flat_native_pairs_require_both_colors_and_complete_finite_support():
    signal = np.zeros((4, 3, 2))
    signal[:, 1, 0] = np.arange(4)
    valid = np.ones_like(signal, dtype=bool)
    valid[0, 2, 1] = False
    np.testing.assert_array_equal(run.flat_optical_pairs(signal, valid), [True, False, False])


def test_nuisance_features_only_use_complete_registered_windows():
    from src.data.mind_aux import AUX_CHANNELS

    rng = np.random.default_rng(98)
    values = rng.normal(size=(20000, 4))
    original = dict(names=AUX_CHANNELS, values=values, sample_rate_hz=1000)
    features = run.auxiliary_trial(original, 10.)
    assert features.shape == (72,) and np.isfinite(features).all()
    changed = values.copy()
    changed[15000:] = np.nan
    np.testing.assert_array_equal(run.auxiliary_trial(dict(original, values=changed), 10.), features)
    changed[12000:15000, 0] = 3.
    assert np.isnan(run.auxiliary_trial(dict(original, values=changed), 10.)).all()


def test_final_fit_resumes_from_verified_completed_outputs(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "ROOT", tmp_path)
    calls = []
    checkpoint, receipt = tmp_path / "weights", tmp_path / "fit_receipt.json"

    def fake(family, arm, side, seed, fold, epochs, path):
        calls.append(seed)
        path.with_suffix(".pt").write_bytes(b"weights")
        path.with_suffix(".npz").write_bytes(b"predictions")
        return {"seed": seed}

    monkeypatch.setattr(run, "fit_trial_job", fake)
    request = ("mechanism", "paired", "C3", 123, -1, [4], checkpoint, receipt, {"fixed_source": True})
    assert run.resumed_fit(*request) == run.resumed_fit(*request) == {"seed": 123}
    assert calls == [123]
    checkpoint.with_suffix(".npz").write_bytes(b"altered")
    with pytest.raises(ValueError, match="changed weights or predictions"):
        run.resumed_fit(*request)


def test_training_graph_and_unconditioned_utility_contract():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        e = torch.randn(6, 3, 4, 200)
        x = torch.randn(6, 11)
        delay = torch.from_numpy(run.time_views(run.read_config()["support"], 0.)).expand(len(e), -1, -1)
        lag = LagReadout(4, 11, 2, width=3, bands=2)
        y = lag(e, x, delay)
        expected = y.shape == (6, 6, 2)
        assert expected
        y.square().mean().backward()
        assert lag.spectrum.spatial.weight.grad.abs().sum() > 0
        assert lag.spectrum.filter.weight.grad.abs().sum() > 0
        assert lag.center.grad.abs().sum() > 0
        torch.testing.assert_close(lag(e, x, delay, False), lag(e * 10, x, delay, False))
        with pytest.raises(ValueError, match="precede"):
            lag(e, x, delay + float("nan"))
        task = DirectionReadout(4, 11, width=3, bands=2, four_way=True)
        assert task(e, x).shape == (6, 4)
        with pytest.raises(ValueError, match="cannot receive schedule"):
            task(e, x, torch.zeros(len(e), dtype=torch.long))
    finally:
        torch.set_num_threads(previous)


def test_per_bin_fft_matches_grouped_native_fir_response():
    model = LearnedSpectrum(4, 3, 2)
    e = torch.randn(3, 3, 4, 200)
    x = e.flatten(0, 1)
    convolution = model.filter(model.spatial(x-x.mean(-1, keepdim=True)))
    expected = convolution.square().mean(-1).clamp_min(1e-7).log().reshape(3, 3, -1)
    torch.testing.assert_close(expected, model(e), rtol=1e-5, atol=2e-6)


def test_fitted_arms_score_on_the_same_synthetic_held_subjects(tmp_path, monkeypatch):
    config = run.read_config()
    monkeypatch.setattr(run, "ROOT", tmp_path)
    monkeypatch.setattr(run, "OUTPUT", tmp_path)
    rng = np.random.default_rng(210)
    plan = []
    for split, people, runs in (("train", range(5), [1, 2]), ("validation", range(5, 8), [3])):
        for who in people:
            for visit in runs:
                for half, pair in enumerate(((4, 5), (6, 7)), 1):
                    for event, value in enumerate(np.tile(pair, 2)):
                        time = 30 + event * 27
                        plan.append(dict(split=split, subject=who, run=visit, session=half, trial_ordinal=event,
                                         value=value, eeg_onset_s=time, fnirs_onset_s=time+2.413))
    meta = pd.DataFrame(plan)
    n = len(meta)
    data = {name: rng.standard_normal((n, seconds, 12, 200), dtype=np.float32)
            for name, seconds in (("eeg", 3), ("pre", 3), ("cue", 2))}
    for name, seconds in (("history", 10), ("target", 6)):
        data[name] = rng.standard_normal((n, seconds, 8, 2), dtype=np.float32)
    data["delay"] = np.repeat(run.time_views(config["support"], 0)[None], n, axis=0)
    folds, fit, held = run.partition(meta, config)
    _, optical = run.covariates(meta, data, config)
    state = dict(meta=meta, data=data, cfg=config, utility_hb=optical, folds=folds, external=(fit, held),
                 mechanism_donor=run.matched_donors(meta, 121), utility_donor=run.matched_donors(meta, 121, False))
    monkeypatch.setattr(run, "SHARED", state)
    model_jobs = [("mechanism", arm, side) for arm in run.MECH_ARMS for side in run.SIDES]
    model_jobs += [("utility", arm, "all") for arm in run.PRACTICE_ARMS]
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        finals = [run.fit_trial_job(*job, 1, -1, [1], tmp_path / "_".join(job)) for job in model_jobs]
    finally:
        torch.set_num_threads(previous)
    mechanism, values = run.score_mechanism(state, finals, config)
    utility = run.score_utility(state, finals, config)
    a, b = run.paired_contrasts(mechanism, utility, config)
    assert set(a.people) == {3} and set(b.people) == {3}
    out = utility[utility.method.eq("schedule") & utility.pair.eq("all")]
    np.testing.assert_allclose(out.ba, .5)
    np.testing.assert_allclose(out.nll, np.log(2), atol=1e-5)
    assert values[("C3", "truth", -1)].shape == (len(held), 6, 8)
    plot_cfg = dict(config, training=dict(config["training"], seeds=[1]))
    run.render(mechanism, utility, values, state, plot_cfg)
    for figure in ("paired_endpoints.png", "waveforms_local.png", "learned_lag_weights.png", "mechanism_paired_people.png"):
        assert (tmp_path / figure).stat().st_size > 10_000


def test_auxiliary_scores_use_identical_complete_case_people(tmp_path, monkeypatch):
    cfg = run.read_config(run.VENDOR_CONFIG)
    monkeypatch.setattr(run, "ROOT", tmp_path)
    monkeypatch.setattr(run, "OUTPUT", tmp_path)
    rng = np.random.default_rng(365)
    plan = []
    for split, people, visit in (("train", range(7), 1), ("validation", range(7, 11), 3)):
        for who in people:
            for half, pair in enumerate(((4, 5), (6, 7)), 1):
                for event, value in enumerate(np.tile(pair, 2)):
                    native = 30 + event * 29
                    plan.append(dict(split=split, subject=who, run=visit, session=half, trial_ordinal=event,
                                     value=value, eeg_onset_s=native, fnirs_onset_s=native+.015))
    meta = pd.DataFrame(plan)
    size = len(meta)
    data = {name: rng.standard_normal((size, seconds, 12, 200), dtype=np.float32)
            for name, seconds in (("eeg", 3), ("pre", 3), ("cue", 2))}
    data["history"] = rng.standard_normal((size, 10, 8, 2), dtype=np.float32)
    data["target"] = rng.standard_normal((size, 6, 8, 2), dtype=np.float32)
    data["delay"] = np.repeat(run.time_views(cfg["support"], 0)[None], size, axis=0)
    data["auxiliary"] = rng.standard_normal((size, 72), dtype=np.float32)
    data["auxiliary"][meta.subject.eq(7)] = np.nan

    def fit(s, c, i, *, out, neural):
        monkeypatch.setattr(run, "SHARED", s)
        rows = [run.fit_trial_job(*job, 2, -1, [1], out / "_".join(job)) for job in neural]
        return {"mechanism": {"epochs": 1}}, rows

    monkeypatch.setattr(run, "launch_fits", fit)
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        outcome = run.score_auxiliary(dict(meta=meta, data=data), cfg, {"synthetic": True})
    finally:
        torch.set_num_threads(old_threads)
    assert outcome["people"] == {"train": 7, "validation": 3}
    assert outcome["held_trials"] == 3 * 2 * 4
    for view in outcome["utility_person_paired_gains"].values():
        assert all(metric["people"] == 3 for metric in view.values())
