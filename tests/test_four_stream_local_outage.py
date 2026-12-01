from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
import score_four_stream_local_outage as run


def test_outage_hides_an_entire_side_and_retains_only_the_other_as_context():
    run.validate()
    rng = torch.Generator().manual_seed(1201)
    eeg = torch.randn((3, 4, 15, 400), generator=rng)
    hb = torch.randn((3, 4, 15, 40), generator=rng)
    changed = eeg.clone()
    changed[:, 2] *= 12
    context, target, _, source = run.materialize(eeg, hb)
    other_context, other_target, _, other_source = run.materialize(changed, hb)
    np.testing.assert_array_equal(context[:len(eeg)], other_context[:len(eeg)])
    np.testing.assert_array_equal(source, other_source)
    assert (np.abs(target[:len(eeg)] - other_target[:len(eeg)]) > 1).all()
    assert not np.array_equal(context[len(eeg):], other_context[len(eeg):])


def test_lagged_test_recovers_one_planted_state_and_rejects_independent_source():
    results = run.synthetic()
    assert results["planted"]["advanced"]
    assert not results["independent_source"]["advanced"]
