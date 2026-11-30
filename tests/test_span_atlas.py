"""Regression checks for lag orientation, physiological coordinates and trace fidelity."""

import numpy as np
import torch

from src.analysis.span_atlas import aligned_slices, occupancy, runs, slopes, spectrum
from src.foundation.all_channel_span import NativeSpanReader


def test_physical_coordinates_and_censoring():
    t = np.arange(20) / 10
    np.testing.assert_allclose(slopes(np.stack((2 * t, 3 - t), axis=1).ravel()), [2, -1])
    freq, psd = spectrum(3 * np.sin(2 * np.pi * 10 * np.arange(400) / 200))
    assert freq[psd.argmax()] == 10
    np.testing.assert_allclose(psd.sum() * 0.5, 4.5)
    code = np.array([0, 0, 1, 2, 2])
    assert list(runs(code)) == [(0, 0, 2), (1, 2, 3), (2, 3, 5)]
    for lag in (-2, 0, 2):
        e, h = aligned_slices(5, lag)
        np.testing.assert_array_equal(np.arange(5)[h] - np.arange(5)[e], lag)
    obs = np.array([[1, 1, 0], [0, 0, 0]], bool)
    result = occupancy(np.array([[1, 0, 1], [1, 1, 1]]), obs, 1)
    np.testing.assert_allclose(result, [0.5, np.nan])


def test_native_trace_preserves_logits_and_explicit_null():
    torch.manual_seed(3)
    model = NativeSpanReader([11, 11, 7, 7], 16, [(-2, 12)] * 4, 2, 0.75).eval()
    codes = [[torch.randn(1, n, 15, 128) for _ in range(2)] for n in (2, 3)]
    xyz = [torch.zeros(1, n, 3) for n in (2, 3)]
    xy = [p[..., :2] for p in xyz]
    valid = [torch.ones(1, n, 15, dtype=torch.bool) for n in (2, 3)]
    valid[0][:, 1] = False
    hidden = torch.zeros_like(valid[1])
    hidden[..., 2:8] = True
    with torch.inference_mode():
        expected = model.encode_target(codes, xyz, xy, valid, hidden, 1)
        seen = {}
        actual = model.encode_target(codes, xyz, xy, valid, hidden, 1, trace=seen)
    for b in range(2):
        torch.testing.assert_close(actual[b], expected[b], atol=0, rtol=0)
        for a in range(2):
            path = seen[2 + b, a]
            for name in ("weights", "kernel"):
                w = path[name]
                torch.testing.assert_close(w.sum(-1), torch.ones_like(w[..., 0]))
                assert not w[..., :-1][~path["allowed"]].any()
                assert (w[..., -1] > 0).all()
