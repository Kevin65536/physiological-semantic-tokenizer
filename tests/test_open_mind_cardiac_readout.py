import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments/scripts"))
from fit_open_mind_cardiac_rate import CONFIG, donors, person_score, study, weights
from src.foundation.cardiac_rate import BPM_GRID, QUALITY_NAMES, SCORE_NAMES, RateEvidence


def test_weights_and_donor_assignment_are_label_blind_across_distinct_half_windows():
    f=pd.DataFrame([dict(subject=p,run=r,half=h,window_index=i) for p,r,h,n in
                    (("a",1,1,4),("a",1,2,6),("a",2,1,4),("b",1,1,4)) for i in range(n)])
    ix=np.arange(len(f))
    w=weights(f,ix)
    np.testing.assert_allclose(pd.Series(w).groupby(f.subject).sum(),[.5,.5])
    source=donors(f,np.ones(len(f),bool))
    assert np.all(source>=0)
    np.testing.assert_array_equal(donors(f.assign(target_bpm=np.arange(len(f))*13),np.ones(len(f),bool)),source)
    np.testing.assert_array_equal(f[['subject','run','half']],f.iloc[source][['subject','run','half']])
    assert np.all(np.abs(f.window_index.to_numpy()-f.window_index.to_numpy()[source])>=2)
    np.testing.assert_allclose(person_score(f,ix,np.ones(len(ix))),1)


def test_synthetic_fit_retains_actual_missing_and_out_of_grid_reference_separately(tmp_path):
    cfg=yaml.safe_load(CONFIG.read_text())
    cfg["training"]["regularization"]=[.01]
    rng=np.random.default_rng(8)
    meta=pd.DataFrame([dict(subject=str(p),run=1 if p<6 else 3,half=1,window_index=i,
                            split="train" if p<6 else "validation",ecg_valid=True,
                            target_bpm=float(rng.integers(52,112))) for p in range(9) for i in range(8)])
    evidence={k:[] for k in ("eeg","optical","eeg_car")}
    for i,truth in enumerate(meta.target_bpm):
        q=np.full(len(QUALITY_NAMES),.75)
        z=np.exp(-.5*((BPM_GRID-truth)/2)**2)
        s=np.repeat(z[:,None],len(SCORE_NAMES),axis=1)
        for k in evidence:
            ok= not(i==len(meta)-1 and k=="optical")
            evidence[k].append(RateEvidence(s,q,ok))
    meta.loc[64,"target_bpm"]=205.
    out=study(meta,evidence,cfg,tmp_path,1)
    assert out["status"]=="completed" and out["support"]["validation"]["scored_outside_grid"]==1
    assert out["natural_missing"]["eeg_only"]["windows"]==1
    assert out["support"]["validation"]["windows_scored"]==23
    assert {"physical_fusion","fixed_donor_eeg","time_only","quality_only"}.issubset(
        r["method"] for r in out["metrics"])
    meta["ecg_valid"]=False
    insufficient=study(meta,evidence,cfg,tmp_path,1)
    assert insufficient["status"]=="insufficient_reference_or_paired_support"
