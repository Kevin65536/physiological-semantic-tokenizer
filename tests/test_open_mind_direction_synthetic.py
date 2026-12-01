import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))


def synthetic_trials(seed=871):
    rng = np.random.default_rng(seed)
    trials = []
    for person in range(12):
        for run in range(1, 4):
            for session, labels in enumerate(((4, 5), (6, 7)), 1):
                order = rng.permutation(np.repeat(labels, 4))
                clock_origin = rng.uniform(-0.4, 0.4)
                for ordinal, label in enumerate(order, 1):
                    eeg_time = 8.0 + 27.0 * (ordinal - 1)
                    residual = rng.normal(0.0, 0.025) if ordinal > 1 else 0.0
                    hb_time = eeg_time + clock_origin + residual
                    trials.append((f"sub-{person:02d}", run, session, label, ordinal, eeg_time, hb_time, residual))
    return pd.DataFrame(trials, columns=("subject", "run", "session", "value", "trial_ordinal",
                                          "eeg_onset_s", "fnirs_onset_s", "relative_residual_s"))


def make_scene(case, seed=3572):
    rng = np.random.default_rng(seed)
    meta = synthetic_trials()
    n = len(meta)
    past = rng.normal(size=(n, 4))
    focal = rng.normal(size=(n, 3))
    systemic = rng.normal(size=(n, 3))
    wrong = rng.normal(size=(n, 3))
    # Separate μ power from the broad nuisance power while varying trial/bin phase.
    local_power = np.exp((focal if case == "focal" else wrong) * 0.37)
    wrong_power = np.exp(wrong * 0.37)
    broad_power = np.exp(systemic * 0.37)
    time = np.arange(200) / 200.0
    phase = rng.uniform(0, 2 * np.pi, size=(n, 3, 4, 2))
    mu = np.sin(2 * np.pi * 10 * time + phase[..., :1])
    beta = np.sin(2 * np.pi * 19 * time + phase[..., 1:])
    eeg = mu * np.repeat(np.stack((local_power, wrong_power), axis=2), 2, axis=2)[..., None]
    eeg += beta * (broad_power if case.startswith("shared") else np.ones_like(broad_power))[..., None, None]
    eeg += rng.normal(scale=0.12, size=eeg.shape)

    task = np.eye(4)[meta["value"].to_numpy() - 4]
    order = (meta.trial_ordinal.to_numpy() - 1) / 7.0
    history = np.column_stack((past, task, order))
    if case == "shared_observed":
        history = np.column_stack((history, systemic))
    residual = meta.relative_residual_s.to_numpy()
    delays = np.arange(6.0, 12.0)[None, :, None] - np.arange(2.5, 5.5)[None, None, :]
    delays = delays + residual[:, None, None]
    lag = np.exp(-0.5 * ((delays - 4.3) / 1.0)**2)
    lag /= lag.sum(axis=-1, keepdims=True)
    later = np.arange(6) / 5.0
    background = (0.4 * past[:, 0, None] - 0.25 * past[:, 1, None] * later
                  + (task @ np.array([-0.7, 0.9, 0.5, -0.8]))[:, None] * (0.65 + 0.35 * later)
                  + 0.35 * order[:, None])
    trial_effect = np.zeros_like(background)
    if case == "focal":
        trial_effect = 0.9 * np.einsum("ntl,nl->nt", lag, focal)
    if case.startswith("shared"):
        trial_effect = 0.9 * np.einsum("ntl,nl->nt", lag, systemic)
    hb = (background + trial_effect)[..., None] * np.array([1.0, -0.62])
    hb += rng.normal(scale=0.1, size=hb.shape)
    return meta, eeg, history, hb, delays


def fit_nmse(model_class, waves, history, hb, delays, fit, held, available, reverse=False):
    e = torch.as_tensor(waves, dtype=torch.float32)
    x = torch.as_tensor(history, dtype=torch.float32)
    y = torch.as_tensor(hb, dtype=torch.float32)
    d = torch.as_tensor(delays, dtype=torch.float32)
    e = e / e[fit].std(dim=(0, 1, 3), keepdim=True).clamp_min(0.01)
    x = (x - x[fit].mean(dim=0)) / x[fit].std(dim=0).clamp_min(0.01)
    location = y[fit].mean(dim=(0, 1))
    scale = y[fit].std(dim=(0, 1)).clamp_min(0.01)
    y = (y - location) / scale

    rng = np.random.default_rng(737)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(296)
        model = model_class(e.shape[2], x.shape[1], y.shape[-1], width=6, bands=3)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.008, weight_decay=0.001)
        for _ in range(28):
            for rows in np.array_split(rng.permutation(fit), 4):
                optimizer.zero_grad(set_to_none=True)
                error = model(e[rows], x[rows], d[rows], source_available=available) - y[rows]
                error.square().mean().backward()
                optimizer.step()
    model.eval()
    with torch.inference_mode():
        error = model(e[held], x[held], d[held], source_available=available) - y[held]
        nmse = error.square().mean().item()
        if not reverse:
            return nmse
        reordered = model(e[held].flip(1), x[held], d[held], source_available=available) - y[held]
    return nmse, reordered.square().mean().item()


def test_classification_donors_are_label_blind_and_mechanism_donors_are_same_condition():
    import train_open_mind_direction as run

    meta = synthetic_trials().sample(frac=1, random_state=218).reset_index(drop=True)
    new_labels = meta.copy()
    enumerate_session = new_labels.groupby(["subject", "run", "session"]).cumcount()
    new_labels["value"] = 2 + 2 * new_labels["session"] + enumerate_session % 2
    assert new_labels["value"].ne(meta["value"]).any()
    aware = run.matched_donors(meta, seed=123, conditional=True)
    blind = run.matched_donors(meta, seed=123, conditional=False)
    np.testing.assert_array_equal(blind, run.matched_donors(new_labels, seed=123, conditional=False))
    np.testing.assert_array_equal(blind, run.matched_donors(meta.drop(columns="value"), seed=123, conditional=False))
    for donors in (aware, blind):
        assert np.all((donors >= 0) & (donors < len(meta)))
        np.testing.assert_array_equal(np.sort(donors), np.arange(len(meta)))
        np.testing.assert_array_equal(meta[["subject", "run", "session"]],
                                      meta.iloc[donors][["subject", "run", "session"]])
        for clock in ("eeg_onset_s", "fnirs_onset_s"):
            assert np.min(np.abs(meta[clock].to_numpy() - meta.iloc[donors][clock].to_numpy())) >= 26.0
    np.testing.assert_array_equal(meta["value"], meta.iloc[aware]["value"])
    assert np.any(meta["value"].to_numpy() != meta.iloc[blind]["value"].to_numpy())
    overlap = meta.iloc[:2].copy()
    overlap.loc[1, ["subject", "run", "session", "value"]] = overlap.loc[0, ["subject", "run", "session", "value"]]
    overlap.loc[1, "eeg_onset_s"] = overlap.loc[0, "eeg_onset_s"] + 27.0
    overlap.loc[1, "fnirs_onset_s"] = overlap.loc[0, "fnirs_onset_s"] + 25.0
    for conditional in (False, True):
        np.testing.assert_array_equal(run.matched_donors(meta.iloc[:1], seed=123, conditional=conditional), [-1])
        np.testing.assert_array_equal(run.matched_donors(overlap, seed=123, conditional=conditional), [-1, -1])


@pytest.mark.parametrize("scenario", ["focal", "phase_only", "shared_omitted", "shared_observed"])
def test_delayed_hb_contrasts_distinguish_focal_timing_and_measured_shared_nuisance(scenario):
    from src.foundation.mind_direction import LagReadout
    import train_open_mind_direction as run

    meta, eeg, history, hb, delays = make_scene(scenario)
    support = dict(early_eeg_s=(2.0, 5.0), delayed_hb_s=(5.5, 11.5))
    production_delays = np.stack([run.time_views(support, offset) for offset in meta.relative_residual_s])
    np.testing.assert_allclose(production_delays, delays, rtol=1e-6)
    delays = production_delays
    donors = run.matched_donors(meta, seed=123, conditional=True)
    assert np.all(donors >= 0)
    fit = np.flatnonzero((meta.subject < "sub-08") & (meta.run < 3))
    held = np.flatnonzero(meta.subject >= "sub-08")
    assert set(meta.iloc[fit].subject).isdisjoint(meta.iloc[held].subject)
    np.testing.assert_array_equal(meta.subject[donors].to_numpy(), meta.subject.to_numpy())

    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        paired, reversed_bins = fit_nmse(LagReadout, eeg[:, :, :2], history, hb, delays, fit, held,
                                         True, reverse=True)
        loss = {
            "history": fit_nmse(LagReadout, eeg[:, :, :2], history, hb, delays, fit, held, False),
            "paired": paired,
            "donor": fit_nmse(LagReadout, eeg[donors, :, :2], history, hb, delays, fit, held, True),
            "wrong_site": fit_nmse(LagReadout, eeg[:, :, 2:], history, hb, delays, fit, held, True),
            "reversed_bins": reversed_bins,
        }
    finally:
        torch.set_num_threads(threads)
    if scenario == "focal":
        assert min(loss[k] for k in ("history", "donor", "wrong_site", "reversed_bins")) - loss["paired"] > 0.08, loss
    if scenario == "shared_omitted":
        assert min(loss[k] for k in ("history", "donor")) - loss["paired"] > 0.08, loss
        assert min(loss[k] for k in ("history", "donor")) - loss["wrong_site"] > 0.08, loss
    if scenario in ("phase_only", "shared_observed"):
        assert loss["history"] - min(loss[k] for k in ("paired", "donor", "wrong_site")) < 0.02, loss
