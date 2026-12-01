from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
import score_four_stream_withheld_hb_region as score


def test_target_uses_equal_native_pairs_and_preserves_color_and_time():
    wave = np.tile(np.arange(11)[:, None, None] * 10., (1, 2, 300))
    scale = np.arange(11)[:, None, None] * np.array([1, -1])[None, :, None]
    wave[..., 120:200] += scale * np.repeat([1, 2, 3, 4], 20)
    visible, targets = score.contrast_features(wave)
    assert visible.shape == (4, 2, 4)
    assert targets.shape == (5, 2, 4)
    signature = np.array([1, -1])[:, None] * [1, 2, 3, 4]
    np.testing.assert_allclose(targets[2], 7 * signature)
    np.testing.assert_allclose(targets[3], -3 * signature)
    np.testing.assert_allclose(targets[4], 10 * signature)


def test_reliability_gate_admits_only_repeated_record_signal():
    controls = score.synthetic()
    assert controls["planted"]["admitted"]
    assert not controls["independent"]["admitted"]
