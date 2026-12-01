from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
import score_four_stream_masked_physiology as run
from evaluate_four_stream_masked_reader import FORECAST, bits_table, source_for


def test_hidden_bichromophore_samples_have_no_effect_on_view_or_hb_controls():
    run.validate()
    source = torch.randn((2, 4, 15, 40), generator=torch.Generator().manual_seed(12))
    edited = source.clone()
    edited[:, :, run.HIDDEN, :] += torch.arange(40) * 100
    baseline, mask = run.mask_hb(source)
    masked, _ = run.mask_hb(edited)
    torch.testing.assert_close(masked, baseline, atol=0, rtol=0)
    assert not baseline[mask].any()
    context, measured, interpolation = run.hb_features(source)
    new_context, new_measured, new_interpolation = run.hb_features(edited)
    np.testing.assert_array_equal(new_context, context)
    np.testing.assert_array_equal(new_interpolation, interpolation)
    assert (new_measured != measured).all()


def test_circular_controls_preserve_paired_branch_dwell_and_autocorrelation():
    values = np.random.default_rng(12).integers(0, 3, size=(4, 4, 15, 2))
    alternatives = run.source_alternates(values, [3, 2, 1, 0])
    np.testing.assert_array_equal(alternatives["donor_input"], values[::-1])
    np.testing.assert_array_equal(alternatives["spatial_swap"], values[:, run.SWAP])
    for name in run.SHIFTS:
        shifted = alternatives[name]
        for lag in (0, 1, 2, 3, 4, 5):
            np.testing.assert_array_equal(
                (np.roll(values, lag, axis=2) * values).sum(axis=2),
                (np.roll(shifted, lag, axis=2) * shifted).sum(axis=2),
            )
        for event_site in np.ndindex(values.shape[:2]):
            # Both modalities' branches and every circular time edge are moved jointly.
            expected = sorted(tuple(x) for x in np.column_stack(
                [values[event_site], np.roll(values[event_site], 1, axis=0)]))
            actual = sorted(tuple(x) for x in np.column_stack(
                [shifted[event_site], np.roll(shifted[event_site], 1, axis=0)]))
            assert actual == expected


def test_probe_recovers_planted_source_through_full_control_workflow():
    torch.set_num_threads(1)
    result = run.synthetic()
    assert result["status"] == "passed"
    references = result["reference_deltas"]
    assert len(references) == 2 * len(run.REFS)
    assert all(row["passes_engineering_threshold"] for row in references)


def test_reader_reference_order_and_person_macro_ce():
    paired = [torch.arange(60).reshape(1, 4, 15, 1), torch.arange(60, 120).reshape(1, 4, 15, 1)]
    donor = [x + 200 for x in paired]
    torch.testing.assert_close(source_for("donor_input", paired, donor)[0], donor[0])
    torch.testing.assert_close(source_for("circular_minus_3", paired, donor)[1], paired[1].roll(-3, 2))
    torch.testing.assert_close(source_for("spatial_swap", paired, donor)[0], paired[0][:, [1, 0, 3, 2]])

    meta = pd.DataFrame(dict(subject=["a", "b", "b", "b"]))
    values = np.zeros((len(meta), len(FORECAST), 4, 6, 2))
    ref = FORECAST.index("same_budget_no_cross")
    values[0, ref] = 0.06
    values[1:, ref] = 0.02
    _, summary = bits_table(values, meta, "task", 1201)
    selected = summary.query("method == 'same_budget_no_cross' and branch == 'both'").iloc[0]
    np.testing.assert_allclose(selected.mean_delta_bits_per_id, 0.04)
    assert selected.passes_engineering_threshold
