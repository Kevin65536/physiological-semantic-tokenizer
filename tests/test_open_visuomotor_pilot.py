import importlib
from pathlib import Path
import sys
from unittest.mock import MagicMock

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments/scripts'))
intake = importlib.import_module('audit_open_visuomotor_timing')


def test_full_body_cannot_substitute_requested_osf_range(monkeypatch):
    resp=MagicMock(status_code=200,headers={})
    resp.__enter__.return_value=resp
    monkeypatch.setattr(intake.requests,'get',lambda *args,**kwargs:resp)
    with pytest.raises(ValueError,match='range'):
        intake._fetch('https://example.test/o',100,start=98,stop=99)
    resp.raw.read.assert_not_called()


def test_pilot_files_are_explicit_and_anonymous():
    cfg,folder,_=intake.plan()
    assert folder.name=='sub1'
    assert sorted(cfg['archives']['NIR']['members'])==['sub1_P1.csv','sub1_P2.csv']
    assert not any(n.endswith('.cdt') for n in intake.FILES)


def test_clock_map_uses_only_prior_blocks_and_keeps_segment_edges():
    import numpy as np
    from src.data.visuomotor import prior_block_clock
    tags=np.tile(np.tile(np.arange(1,7),29)[:172],(3,1))
    x=np.arange(516,dtype=float).reshape(3,172)+10
    mark=np.zeros(6000,dtype=int)
    for block in range(3):
        for i in range(172):
            t=int(10*(x[block,i] + (1 if block<2 else 1.5)))
            mark[t:t+2]=tags[block,i]
    rows=prior_block_clock(x,mark,tags)
    assert rows[0]['fitting_anchors']==170 and rows[0]['next_block_anchors']==170
    assert rows[0]['p95_abs_s'] < .0001
    assert rows[1]['median_signed_s']==pytest.approx(.5)
