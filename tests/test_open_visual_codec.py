import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
import train_open_visual_codec as visual


def test_nonoverlap_native_grid_and_affine_color_change():
    starts, keep = visual.clip_starts(np.array([-1., .03, 4., 6.04, 11.99, 19.]), 180)
    np.testing.assert_array_equal(starts, [-10, 0, 40, 60, 120, 190])
    np.testing.assert_array_equal(keep, [False, True, False, True, True, False])
    sd = np.array([2., 7.])
    target = np.array([7., 19.])
    gain = visual.gain_to_source(sd, target)
    assert np.isclose(np.linalg.norm(sd * gain), np.linalg.norm(target))
    wave = np.array([[1., 3.],[3., -2.]])
    reconstructed = gain * wave + np.array([7., 9.])
    np.testing.assert_allclose(np.diff(reconstructed, axis=0), gain*np.diff(wave,axis=0))


def test_weights_give_equal_total_to_people_and_prevent_probe_count_bias():
    frame = pd.DataFrame({"subject": ["a","a","a","a","b"], "part": ["p","p","p","q","p"],
        "probe": ["u","u","v","u","u"], "site":["x"]*5,"id":list("12345")})
    np.testing.assert_allclose(visual.weights(frame), [.0625,.0625,.125,.25,.5])
    score = visual.aggregate(frame, dict(e=np.array([0.,2.,3.,4.,9.])))
    np.testing.assert_allclose(score.e, [3,9])


def test_data_scope_rejects_test_before_reader_lookup():
    with pytest.raises(ValueError, match="only ordinary Visual"):
        visual.scope_reader("test", None)
    with pytest.raises(ValueError, match="outside this study"):
        visual.read_visual(None, "test")
    reader = SimpleNamespace(schema="physiology_downstream_input_v2",
       plan={"subject_partitions": {visual.DATASET: {"train": ["S01"],"validation":["S01"]}}})
    with pytest.raises(ValueError, match="split overlaps"):
        visual.scope_reader("train", reader)


def test_condition_contrasts_are_within_site():
    frame = pd.DataFrame({"subject": ["a"]*20,"part":["p"]*20,
        "probe": ["u"]*20, "site":["x"]*20, "condition":np.repeat(visual.CONDITIONS,5)})
    v=np.repeat([1.0,0.0,2.0,-1.0],5)
    original=np.column_stack([v,-v])
    scores=visual.condition_effect(frame, original, original/2, "target", 1, "local")
    assert sorted(scores.raw) == [-3.,-1.,1.,3.]
    np.testing.assert_allclose(scores.raw*.5,scores.decoded)


def test_side_by_side_records_preserve_unsectioned_record_and_declared_parts():
    a=visual.split_record("S04_Probe1")
    b=visual.split_record("S01_Part2_Probe2")
    assert (a.part,a.native_group,a.probe)==("SinglePart","S04","Probe1")
    assert (b.part,b.native_group,b.probe)==("Part2","S01_Part2","Probe2")
    assert visual.split_record("S01_Part3_Probe1") is None
