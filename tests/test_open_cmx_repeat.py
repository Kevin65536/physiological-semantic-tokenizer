from pathlib import Path
import sys

import numpy as np
import pytest
import yaml

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments/scripts"))
import score_open_cmx_repeat as repeat


def test_exact_participant_bijections_distinguish_planted_repeat():
    matrix = .2 * (np.ones((4,4))-np.eye(4))
    fixed = np.full((4,4),.1)
    scored, distribution = repeat.evaluate([{"words":matrix,"simple":fixed} for _ in range(2)])
    assert scored["matchings"] == 576
    assert distribution.shape == (576,3)
    assert scored["metrics"]["words"]["observed_bits"] == pytest.approx(.2)
    assert scored["metrics"]["words"]["exact_upper_p"] == pytest.approx(1/576)
    assert scored["metrics"]["simple"]["exact_upper_p"] == pytest.approx(1)
    assert scored["metrics"]["words_minus_simple"]["exact_upper_p"] == pytest.approx(1/576)


def test_common_support_uses_same_clip_in_both_sessions_and_donors():
    people = np.arange(4)
    support = np.ones((len(repeat.PEOPLE),2,8,29),bool)
    support[0,0,0,2] = support[2,1,0,4] = False
    codes = np.tile(np.arange(len(repeat.PEOPLE))[:,None,None,None,None],(1,2,8,29,3)).astype(int)
    codes[~support] = -1
    same = list(repeat.common_cells(support,people,10,6))
    np.testing.assert_array_equal(same[0][2],[0,1,3,5,6,7,8,9])
    matrix = repeat.distance_tensor(codes,people,same,6)
    assert matrix.shape == (8,3,4,4,3)
    averaged = repeat.average_cells(matrix)
    assert (averaged.diagonal()==0).all() and (averaged[~np.eye(4,dtype=bool)]>0).all()


def test_fixed_control_flags_physical_shape_without_any_fit():
    t = np.arange(60,dtype=float)
    linear = (t-t.mean()) / t.std()
    sinusoidal = np.sin(t * np.pi/3)
    measured = np.zeros((3,60,2))
    measured[0] = np.column_stack([linear,-linear])
    measured[1] = np.column_stack([-linear,linear])
    measured[2] = np.column_stack([sinusoidal,-sinusoidal])
    names = repeat.analog_words(measured)
    assert tuple(names[:2]) == (1,2)
    assert names[2] & 12 == 12


def test_contract_fails_on_added_test_split(tmp_path):
    cfg = yaml.safe_load(repeat.CONFIG.read_text())
    cfg["scope"]["test"] = "allowed"
    bad = tmp_path/"protocol.yaml"
    bad.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError,match="unregistered public"):
        repeat.config(bad)
