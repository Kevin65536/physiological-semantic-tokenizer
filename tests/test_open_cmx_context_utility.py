import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
import train_open_cmx_context as utility
from src.foundation.hb_trajectory_codec import HBCodec


def axis(task):
    names = ["target"] * 72 if task == utility.TASKS[0] else ["target"] * 18 + ["trigger"] * 54
    return pd.DataFrame(dict(trial_type=["start", *names], onset=np.r_[25., 26 + 2.5 * np.arange(72)],
                             duration=np.r_[.5, np.repeat(1.5, 72)]))


def test_registered_protocols_share_timing_but_preserve_distinct_prompt_labels(tmp_path):
    settings = utility.read_config()
    assert [utility.clock_anchor(axis(task), task, settings) for task in utility.TASKS] == [26., 26.]
    broken = axis(utility.TASKS[1])
    broken.loc[3, "onset"] += .5
    with pytest.raises(ValueError, match="shared prompt support"):
        utility.clock_anchor(broken, utility.TASKS[1], settings)
    settings["source_people"]["validation"][0] = settings["source_people"]["train"][0]
    path = tmp_path / "contract.yml"
    path.write_text(yaml.safe_dump(settings))
    with pytest.raises(ValueError, match="independent frozen public context"):
        utility.read_config(path)


def test_50hz_filter_never_uses_samples_outside_supplied_6s_clip():
    clock = np.arange(800) / 50
    x = clock[:, None, None] + np.zeros((800, 8, 2))
    y = x.copy()
    y[(clock < 2) | (clock >= 8)] *= 500
    mask = np.ones(x.shape, dtype=bool)
    got = utility.optical_clip(clock, x, mask, 2, 50, 6)
    other = utility.optical_clip(clock, y, mask, 2, 50, 6)
    np.testing.assert_array_equal(got, other)
    assert got.shape == (8, 60, 2)
    t = np.arange(1500) / 250
    voltage = np.broadcast_to(np.sin(2 * np.pi * 10 * t)[:, None], (1500, 8))
    attributes, _ = utility.eeg_features(voltage, 250)
    assert np.argmax(attributes.reshape(3, 8, 6)[0, 0, :5]) == 2
    rate, start = 249.91, 31.1
    edge = np.ceil((start + np.arange(0, 7, 2)) * rate).astype(int)
    times = np.arange(edge[0], edge[-1]) / rate
    assert start <= times[0] < times[-1] < start + 6
    drifting = np.broadcast_to(np.sin(2 * np.pi * 10 * times)[:, None], (len(times), 8))
    actual, _ = utility.eeg_features(drifting, rate, edge - edge[0])
    assert np.argmax(actual.reshape(3, 8, 6)[0, 0, :5]) == 2


def test_paired_trim_and_button_guard_match_block_phase():
    cfg = utility.read_config()
    rows = []
    for task in utility.TASKS:
        for sec in cfg["input"]["active_offsets_s"]:
            rows.append(dict(split="validation", subject="sub-007", session="ses-03", task=task, view="active",
                             offset_s=sec, status="gap" if task == utility.TASKS[1] and sec == 40 else "valid",
                             button_timing_valid=task == utility.TASKS[1], button_excluded=(sec >= 30)))
    ledger = pd.DataFrame(rows)
    paired = ledger.iloc[utility.trim_paired(ledger, cfg)].reset_index(drop=True)
    assert 40 not in paired.offset_s.tolist()
    retained, visits = utility.button_subset(paired, 2)
    assert len(visits) == 1
    assert paired.iloc[retained].groupby("task").offset_s.apply(list).tolist() == [[10, 20], [10, 20]]


def test_block_score_and_instrument_mask_do_not_expose_hidden_values():
    torch.manual_seed(2)
    model = utility.ContextReader(6, 8, 3)
    e, hb = torch.randn(4, 6), torch.randn(4, 8)
    masks = torch.tensor([[True, False], [True, False], [False, True], [False, True]])
    original = model(e, hb, masks)
    e[2:] += 10000
    hb[:2] -= 10000
    torch.testing.assert_close(original, model(e, hb, masks))
    prediction = utility.block_logits(torch.tensor([1.0, 3.0, -3.0]), torch.tensor([0, 0, 1]), torch.tensor([2, 1]))
    torch.testing.assert_close(prediction, torch.tensor([2.0, -3.0]))


def test_synthetic_end_to_end_outputs_matched_comparisons_and_train_only_calibration(tmp_path, monkeypatch):
    cfg = utility.read_config()
    monkeypatch.setattr(utility, "OUTPUT", tmp_path)
    cfg["training"]["epochs"] = [2, 3, 4]
    rng = np.random.default_rng(91)
    rows = []
    for split, people, sessions in (("train", range(6), ["ses-01", "ses-02"]), ("validation", range(6, 9), ["ses-03"])):
        for person in people:
            for session in sessions:
                for task in utility.TASKS:
                    for view, times in (("active", [10, 20, 30, 40]), ("pretask", [-21, -15, -9])):
                        rows.extend(dict(split=split, subject=f"sub-{person:03d}", session=session, task=task, view=view, offset_s=t,
                                         button_timing_valid=(task == utility.TASKS[1]), button_excluded=(t >= 40)) for t in times)
    meta = pd.DataFrame(rows)
    labels = (meta.task.eq(utility.TASKS[1]) & meta.view.eq("active")).to_numpy(dtype=float)
    arrays = dict(eeg=(rng.normal(size=(len(meta), 9)) + labels[:, None] * 4).astype(np.float32),
                  hb=rng.normal(size=(len(meta), 8, 60, 2)).astype(np.float32),
                  quality=rng.normal(size=(len(meta), 8)).astype(np.float32))
    books = {seed: {"local": HBCodec("local", np.zeros(2), np.ones(2), np.empty((0, 0)), rng.normal(size=(16, 40))),
                    "whole_residual": HBCodec("whole_residual", np.zeros(2), np.ones(2), rng.normal(size=(64, 120)),
                                              rng.normal(size=(4, 40)))} for seed in cfg["training"]["seeds"]}
    chronology = meta[utility.GROUP[:-1]].drop_duplicates().assign(status="unverified_header_clock")
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        for env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            monkeypatch.setenv(env, "1")
        full, fit = utility.fit_experiment(meta, arrays, chronology, cfg, books, np.zeros(2), np.ones(2))
    finally:
        torch.set_num_threads(previous_threads)
    summary, people, contrasts = utility.results(full, cfg)
    main = summary[summary.support.eq("active")].set_index("method")
    assert main.loc["eeg_ridge", "ba"] > .95
    assert main.people.eq(3).all()
    assert len(fit["inner_folds"]) == 3 and len(contrasts) > 10
    for fold in fit["inner_folds"]:
        assert not set(fold["fit_people"]) & set(fold["held_people"])
        assert not set(fold["fit_people"]) & set(people.subject)
    assert set(full[full.support.eq("button_free")].subject) == set(people.subject)
