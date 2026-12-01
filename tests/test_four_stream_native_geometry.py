from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
import score_four_stream_native_geometry as run


def test_all_controls_exclude_the_hidden_eeg_site():
    cfg = run.read_config(run.CONFIG)
    rng = np.random.default_rng(28)
    inputs = rng.normal(size=(18, 2, 4, 15, 3))
    target = rng.normal(size=(18, 4, 15))
    donor = np.arange(len(target)) ^ 1
    fitting = np.arange(10)
    held = np.arange(10, 18)
    original = run.estimates(inputs, target, donor, cfg, fitting, held, [.1])

    modified = inputs.copy()
    modified[:, 0, 0] = 10 * rng.normal(size=modified[:, 0, 0].shape)
    changed = run.estimates(modified, target, donor, cfg, fitting, held, [.1])

    np.testing.assert_array_equal(original[:, :, :, 0], changed[:, :, :, 0])
    assert not np.allclose(original[:, :, :, 2], changed[:, :, :, 2])
