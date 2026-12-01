"""Known-anchor and signed-optical controls for the native v5.1 coordinate."""

import numpy as np
import pandas as pd
import pytest

from src.data.mind_mi2d import EXTINCTION
from src.data.mind_optical_audit import VendorOptical
from src.data import mind_vendor_optical as native


def test_vendor_native_anchors_and_geometry_are_independent_of_waveforms(monkeypatch):
    timeline = np.round(np.arange(9) / 47.62, 3)
    trace = np.arange(18., dtype=float).reshape(9, 2, 1) * np.array([1., -2.])
    vendor = VendorOptical(timeline, trace @ EXTINCTION.T, trace, trace.sum(-1), ((1, 2), (2, 1)),
                           np.array([0, 3, 0, 4, 5, 0, 3, 6, 7]))
    monkeypatch.setattr(native, "read_labnirs_export", lambda _: vendor)
    planned = ([], (("S2", "D1"), ("S99", "D1")), [], np.ones((2, 3), bool),
               dict(sampling_rate_hz=47.62, channel_numbers=[2, 1]))
    labels = pd.DataFrame(dict(value=[3, 4, 5, 3, 6, 7], onset=np.arange(6.) + .27, duration=10.))
    time, _, hb, valid, events, pairs, geometry_valid, _ = native.read_mind_vendor_optical("mock", planned, labels)
    np.testing.assert_array_equal(time, timeline)
    np.testing.assert_array_equal(events.onset, timeline[[1, 3, 4, 6, 7, 8]])
    np.testing.assert_allclose(hb, trace[:, ::-1], atol=1.e-12)
    assert valid.all() and pairs == (("S2", "D1"), ("S1", "D2"))
    np.testing.assert_array_equal(geometry_valid, [True, False])

    vendor.absorbance[6:] = 0
    altered = native.read_mind_vendor_optical("mock", planned, labels)
    np.testing.assert_array_equal(hb[:6], altered[2][:6])
    np.testing.assert_array_equal(valid[:6], altered[3][:6])
    np.testing.assert_array_equal(events.onset, altered[4].onset)


def test_unsupported_vendor_task_order_rejected_without_fitting_clock(monkeypatch):
    timeline = np.round(np.arange(8) / 47.62, 3)
    vendor = VendorOptical(timeline, np.zeros((8, 1, 3)), np.zeros((8, 1, 2)), np.zeros(8), ((1, 1),),
                           np.array([0, 3, 5, 4, 0, 3, 6, 7]))
    monkeypatch.setattr(native, "read_labnirs_export", lambda _: vendor)
    planned = ([], (("S1", "D1"),), [], np.ones((1, 3), bool), dict(sampling_rate_hz=47.62, channel_numbers=[1]))
    labels = pd.DataFrame(dict(value=[3, 4, 5, 3, 6, 7], onset=np.arange(6.), duration=10.))
    with pytest.raises(ValueError, match="native Task"):
        native.read_mind_vendor_optical("mock", planned, labels)
