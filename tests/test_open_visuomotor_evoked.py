"""Synthetic time fences, label clocks and native mirrored ERP windows."""

import numpy as np
import pytest

from src.data import visuomotor_evoked as native
from src.data.visuomotor_panel import EEGLayout


def test_erp_uses_exact_three_bins_and_independent_prestimulus_control():
    scalp = tuple(x for name in ("posterior", "frontal", "central") for pair in native.REGIONS[name] for x in pair)
    layout = EEGLayout(2000, 500., len(scalp) + 2, scalp)
    raw = np.zeros((2000, layout.channels), dtype="<f4")
    onset = 1000
    raw[:, :-2] = np.linspace(-.1, .1, len(raw), dtype=np.float32)[:, None]
    for region_channels, values in ((0, [2., 4., 6.]), (6, [1., 3., 5.]), (12, [7., 9., 11.])):
        for j, value in enumerate(values):
            low = onset + 40 + 15 * j
            raw[low:low+15, region_channels:region_channels + 6:2] += value
    raw[onset-225:onset-180, :6:2] += 9.
    raw[onset, :] = 1e6  # start-marker artifact is outside all observations
    raw[onset+85:, :] = -1e6  # exact half-open edge and all following samples
    views, trace, status = native.erp_trial((raw.view(np.uint8), layout, 0, len(raw)), onset)
    assert set(status.values()) == {"supported"}
    assert trace.shape == (3, 45)
    np.testing.assert_allclose(views["posterior"], np.tile([2., 4., 6.], 3), atol=1.e-6)
    np.testing.assert_allclose(views["frontal"], np.tile([1., 3., 5.], 3), atol=1.e-6)
    np.testing.assert_allclose(views["central"], np.tile([7., 9., 11.], 3), atol=1.e-6)
    np.testing.assert_allclose(views["pre"], np.full(9, 9.), atol=1.e-6)

    # A hard trial at the trailing edge retains its valid earlier control.
    limited, _, ports = native.erp_trial((raw[:onset+84].view(np.uint8), layout, 0, onset+84), onset)
    assert ports["posterior"] == "outside_retained_v8_byte_range"
    assert ports["pre"] == "supported"
    assert np.isnan(limited["posterior"]).all()

    # A missing or flat observation remains visible instead of being filled.
    raw[onset+84, 0] = np.nan
    _, _, bad = native.erp_trial((raw.view(np.uint8), layout, 0, len(raw)), onset)
    assert bad["posterior"] == "nonfinite_named_lead"


def test_strict_display_matching_uses_actual_native_label_order_and_family():
    starts = 1_000_000 * np.arange(6)
    ends = starts + 999_999
    onset = 1_001_100 + np.arange(172) * 3000
    tags = np.tile([1, 2, 6, 4], 43)
    base = np.where(np.arange(172) < 43, 0, np.where(tags < 4, 100, 200))
    rows = [*zip(starts, [252] * 6), *zip(ends, [253] * 6),
            *zip(onset, base + 12), *zip(onset + 98, tags + 80),
            *zip(onset + 1000, np.full(172, 251)), (int(onset[90] - 1000), 2)]
    events = np.array(sorted(rows))
    paired = native.pair_events(events, tags, 6_000_000, 2)
    assert paired[50]["display_sample"] == onset[50]
    assert paired[50]["response_code"] == 251
    assert paired[90]["display_sample"] is None
    assert paired[90]["event_status"] == "ambiguous_or_missing_display_code"
    bad = tags.copy()
    bad[17] = 3
    with pytest.raises(ValueError, match="identities"):
        native.pair_events(events, bad, 6_000_000, 2)


def test_grouped_reader_is_mirrored_and_does_not_fit_held_directions(monkeypatch):
    import sys
    from pathlib import Path
    import pandas as pd

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
    import fit_open_visuomotor_evoked as fit

    rng = np.random.default_rng(16)
    records = []
    for i in range(1, 13):
        for block in (2, 5):
            for height in (1, 2, 3):
                for left in (False, True):
                    records.append(dict(subject=f"sub{i}", split="train" if i % 2 else "assessment",
                                        block=block, mirror_height=height, left=left))
    table = pd.DataFrame(records).assign(trial_row=np.arange(len(records)))
    table["trial"] = table.groupby(["subject", "block"]).cumcount() + 44
    table["target_tag"] = np.where(table.left, 7 - table.mirror_height, table.mirror_height)
    table["phase"] = table.trial / 172
    table["soa_s"] = 3.5
    truth = table.left.to_numpy()
    signal = (2. * truth - 1.)[:, None] * np.ones((1, 9)) + rng.normal(0., .25, (len(table), 9))
    values = {arm: rng.normal(0., 1., (len(table), 9)) for arm in native.REGIONS}
    values["posterior"] = signal
    values["posterior_pooled"] = signal.mean(axis=1, keepdims=True)
    values["task_history"] = fit.task_history(table)[0]
    names = {arm: tuple(str(i) for i in range(v.shape[1])) for arm, v in values.items()}

    masks = np.ones(len(table), dtype=bool)
    predicted, state, swap = fit.evaluate(table, values, names, masks)
    metrics = fit.subset_model_summary(predicted)
    assert metrics["posterior"]["log_loss"] < metrics["chance"]["log_loss"]
    assert all(metrics[f"height_{i}"]["log_loss"] < .2 for i in (1, 2, 3))
    assert all(person in set(table[table.split.eq("train")].subject)
               for model in state.values() for person in model["train_people"])
    assert swap["maximum_absolute_error"] < 1.e-15
    counterfactual = table.assign(left=table.left ^ table.split.eq("assessment"))
    repeat, again, _ = fit.evaluate(counterfactual, values, names, masks)
    assert state == again
    np.testing.assert_allclose(predicted.probability_left, repeat.probability_left)
    assert np.count_nonzero(predicted.log_loss != repeat.log_loss) > 0


def test_task_control_uses_only_information_from_the_previous_trials():
    import sys
    from pathlib import Path
    import pandas as pd

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
    from fit_open_visuomotor_evoked import task_history

    table = pd.DataFrame(dict(subject=["a"] * 5, block=[2, 2, 2, 5, 5],
                              left=[True, False, True, False, False], phase=np.linspace(0, .8, 5), soa_s=3.))
    first, names = task_history(table)
    cases = table.copy()
    cases.loc[1, "left"] = True
    cases.loc[4, "left"] = True
    changed, _ = task_history(cases)
    np.testing.assert_array_equal(changed[:2], first[:2])
    assert changed[2, names.index("previous_display_side")] != first[2, names.index("previous_display_side")]
    np.testing.assert_array_equal(changed[3:], first[3:])
