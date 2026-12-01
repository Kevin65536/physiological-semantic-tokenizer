"""Reproduce the nominal planted-effect sensitivity calibration without measured inputs."""

import numpy as np
import pandas as pd
import torch

import train_open_lag_contrast as lag


def simulate():
    torch.set_num_threads(1)
    cfg = lag.read_config()
    _, _, indices = lag.preceding.grid(cfg["support"])
    settings = dict(cfg["training"], lr=.003, weight_decay=.002, batch=32)
    counts = np.r_[np.repeat(18, 13), 8, 16, 14, 14, 14]
    persons = np.repeat(np.arange(len(counts)), counts)
    meta = pd.DataFrame({"subject": persons})
    fit, held = np.flatnonzero(persons < 14), np.flatnonzero(persons >= 14)
    rows = []
    for seed in [63001, 63012, 63017, 63031]:
        gen = torch.Generator().manual_seed(seed)
        n = len(persons)
        noise = torch.randn(n, 2, 4, 1, generator=gen)
        signal = torch.randn(n, 2, 30, 2, generator=gen)[:, :, indices]
        common = torch.randn(n // 2, 1, 1, 1, 2, generator=gen).repeat_interleave(2, 0)
        state = (torch.randn(len(counts), generator=gen) * .25).exp()[persons, None, None, None]
        visible = torch.randn(n, 2, 5, generator=gen)
        lagged = signal[:, :, :, 2, :1]
        eeg = signal + common * 1.5
        donors = eeg[np.arange(n) ^ 1]
        hb = visible[:, :, None, :, None].expand_as(eeg)
        for fraction in [0.0, 0.03, 0.1, 0.25, 0.5]:
            amplitude = np.sqrt(fraction / (1 - fraction))
            target = lag.difference(noise * state + amplitude * lagged)
            data = dict(visible=visible, paired=eeg, hb_only=hb, donor_fit=donors,
                        target=target, persistence=torch.zeros_like(target))
            scores = {}
            for arm in lag.ARMS:
                torch.manual_seed(seed + 110)
                model = lag.model_for(data, cfg)
                stats, _, _ = lag.train(model, data, meta, settings, seed + 110, arm, fit, None, [16])
                model.eval()
                with torch.inference_mode():
                    conditions = {arm: arm}
                    if arm == "paired":
                        conditions["paired_donor"] = "donor_fit"
                    for name, source in conditions.items():
                        prediction = lag.predictions(model, data, stats, held, source)
                        scores[name] = lag.macro(lag.nmse(prediction, target[held], stats["scale"]), meta.subject.iloc[held])
            minimum = min(scores[key] - scores["paired"] for key in ("hb_only", "paired_donor", "donor_fit"))
            rows.append(dict(seed=seed, nominal_partial_r2=fraction, **scores, min_gain=minimum))
    frame = pd.DataFrame(rows)
    result = frame.groupby("nominal_partial_r2").agg(
        minimum_contrast_gain_mean=("min_gain", "mean"), minimum_contrast_gain_min=("min_gain", "min"),
        minimum_contrast_gain_max=("min_gain", "max"), detects=("min_gain", lambda gains: int((gains >= .02).sum())))
    return frame, result


if __name__ == "__main__":
    scores, summary = simulate()
    print(summary.round(5).to_string())
    retained = pd.read_csv(lag.OUTPUT / "synthetic_sensitivity.csv")
    pd.testing.assert_frame_equal(scores, retained, check_exact=False, atol=1e-12, rtol=1e-12)
