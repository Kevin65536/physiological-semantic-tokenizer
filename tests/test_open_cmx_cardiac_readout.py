import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments/scripts"))
from fit_open_cmx_cardiac_records import CONFIG, TASKS, analyze, make_donors, weight
from src.foundation.cardiac_rate import BPM_GRID, QUALITY_NAMES, SCORE_NAMES
from verify_open_cmx_cardiac_records import verify


def mock_panel():
    rows=[dict(subject=f"s{p}",session=v,task=task,split="train" if p<6 else "validation",
               full_ecg_valid=True,full_target_bpm=62+3*p+5*j)
          for p in range(9) for v in (("a","b") if p<6 else ("c",)) for j,task in enumerate(TASKS)]
    return pd.DataFrame(rows)


def test_other_person_donor_is_the_same_for_both_tasks_and_rate_blind():
    meta=mock_panel()
    donor,alt=make_donors(meta,np.ones(len(meta),bool))
    for i in range(len(meta)):
        a,b,c=meta.iloc[i],meta.iloc[donor[i]],meta.iloc[alt[i]]
        assert a.subject!=b.subject and a.task==b.task and a.session==b.session
        assert a.subject==c.subject and a.task!=c.task
        assert b.subject==meta.iloc[donor[alt[i]]].subject
    np.testing.assert_array_equal(donor,make_donors(meta.assign(full_target_bpm=0),np.ones(len(meta),bool))[0])
    w=weight(meta,np.arange(len(meta)))
    np.testing.assert_allclose(pd.Series(w).groupby(meta.subject).sum(),1/9)


def test_synthetic_record_endpoint_counts_people_and_tasks_not_windows(tmp_path):
    meta=mock_panel()
    n=len(meta)
    packet={}
    for m in ("eeg","optical","eeg_car"):
        z=np.exp(-.5*((BPM_GRID[None]-meta.full_target_bpm.to_numpy()[:,None])/2)**2)
        packet["full_"+m+"_scores"]=np.repeat(z[:,:,None],len(SCORE_NAMES),axis=2)
        packet["full_"+m+"_quality"]=np.full((n,len(QUALITY_NAMES)),.75)
        packet["full_"+m+"_available"]=np.ones(n,bool)
        packet["full_"+m+"_physical_bpm"]=meta.full_target_bpm.to_numpy()
    config=yaml.safe_load(CONFIG.read_text())
    config["training"]["ridge"]=[.01]
    result=analyze(meta,packet,config,"full",tmp_path,2)
    assert result["status"]=="completed" and result["counts"]["validation"]["scored_people"]==3
    assert result["counts"]["validation"]["scored_records"]==6
    assert result["task_change"]["fusion"]["count"]==3
    assert result["metrics"]["physical_window_eeg"]["mae_bpm"]==0
    assert result["metrics"]["fusion"]["mae_bpm"] < result["metrics"]["training_median"]["mae_bpm"]
    audit=verify(tmp_path,config,{"supports":{"full":result}},"full",packet)
    assert audit["records"]==6 and audit["people"]==3 and audit["paired_tasks"]["complete_pairs"]==3
    meta["full_ecg_valid"]=False
    assert analyze(meta,packet,config,"full",tmp_path,1)["status"]=="insufficient_reference_or_sensor_support"
