from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import yaml


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
import score_open_cmx_budget as secondary


def test_support_keeps_complete_planned_order_and_failures():
    primary = secondary.primary
    keys = list(product(primary.ASSESSMENT, range(primary.N_CLIPS), primary.SITES))
    ledger = pd.DataFrame(keys, columns=["subject", "clip", "site"]).assign(session=primary.SESSION, status="scored")
    ledger.loc[1, "status"] = "invalid_paired_optical_support"
    retained = secondary.checked_support(ledger)
    assert len(retained) == len(ledger) - 1
    assert retained.iloc[1].site == primary.SITES[2]
    with pytest.raises(ValueError, match="ordered primary"):
        secondary.checked_support(ledger.iloc[::-1])
    with pytest.raises(ValueError, match="ordered primary"):
        secondary.checked_support(ledger.iloc[1:])


def test_calibration_reproduces_primary_float32_math_and_rejects_invalid_values():
    x = np.arange(12, dtype=np.float32).reshape(2, 3, 2)
    location, scale = np.asarray([.5, 1.5], np.float32), np.asarray([.7, .3], np.float32)
    transform = dict(source_mean=location.tolist(), source_train_sd=scale.tolist(),
                     multiplier=[3.2, .75], offset=[-.127, 1.2])
    mapped, multiplier, offset = secondary.calibrated_wave(x, transform, location, scale)
    np.testing.assert_array_equal(mapped, x * multiplier + offset)
    assert mapped.dtype == np.float32
    x[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        secondary.calibrated_wave(x, transform, location, scale)


def test_pairs_equal_weight_people_then_report_both_prespecified_contrasts():
    cfg = yaml.safe_load(secondary.CONFIG.read_text())
    secondary.validate(cfg)
    rows = []
    cases = {"ordered_budget": (2., 3.), "permuted_budget": (3., 5.), "local": (3., 2.)}
    for arm, subject_index, color, seed in product(cases, (0, 1), ("HbO", "HbR"), secondary.primary.upstream.SEEDS):
        value = cases[arm][subject_index]
        rows.append(dict(subject=f"sub-{subject_index}", color=color, seed=seed, mode=arm, mapping="calibrated",
                         site="S1_D1", session="ses-01", **dict.fromkeys(secondary.METRICS, value)))
    effects, paired = secondary.paired(secondary.primary.person_means(pd.DataFrame(rows)), cfg)
    base = effects.query("comparison == 'branch_primary'").iloc[0]
    control = effects.query("comparison == 'branch_secondary'").iloc[0]
    assert base.participants == 2 and base.mean_delta == 1.5 and base.people_improved == 2
    assert control.participants == 2 and control.mean_delta == 0 and control.people_improved == 1
    assert paired.query("comparison == 'branch_primary'").paired_delta.tolist() == [1, 2]


def test_score_replay_checks_primary_bitstream_on_exact_shared_clip_order():
    rng = np.random.default_rng(39)
    shape = secondary.primary.upstream
    scope = pd.DataFrame(dict(subject=["sub-007"] * 2, site=["S1_D1"] * 2, clip=[0, 1], session=["ses-01"] * 2))
    observed = rng.normal(size=(2, 60, 2)).astype(np.float32)
    location = np.array([.1, .2], dtype=np.float32)
    scale = np.array([.2, .3], dtype=np.float32)
    transform = dict(source_mean=location.tolist(), source_train_sd=scale.tolist(), multiplier=[2., .5], offset=[1., 2.])
    measured, _, _ = secondary.calibrated_wave(observed, transform, location, scale)
    model = shape.codec.HBCodec("local", location, scale, np.empty((0, 0), dtype=np.float32),
                               rng.normal(size=(16, 40)).astype(np.float32))
    native = dict(key=scope[["subject", "site", "clip"]].to_numpy(dtype=str), measured=observed)
    seed = shape.SEEDS[0]
    shared = {"key": native["key"], f"calibrated_local_{seed}": model.encode(measured)}
    models = {(seed, arm): model for arm in secondary.ARMS}
    scores, _, plotted = secondary.assess_scores(scope, native, shared, models, transform, location, scale)
    assert len(scores) == 12 and set(scores["mode"]) == set(secondary.ARMS)
    np.testing.assert_array_equal(plotted[0], observed)
    shared[f"calibrated_local_{seed}"][0, 0] ^= 1
    with pytest.raises(AssertionError):
        secondary.assess_scores(scope, native, shared, models, transform, location, scale)
