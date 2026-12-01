import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments/scripts"))
from fit_open_cmx_cardiac_transient import compare, merge_features


def test_unavailable_new_features_fall_back_on_the_same_original_record_only():
    old,new={},{}
    for p in ("eeg","eeg_car","optical"):
        for container,a,v in [(old,[True,True,False],1),(new,[True,False,True],2)]:
            container[f"full_{p}_available"]=np.array(a)
            for k in ("scores","quality","physical_bpm"):
                container[f"full_{p}_{k}"]=np.full(3,v,float)
    result,missed=merge_features(old,new,"full",("eeg",None,"optical"))
    np.testing.assert_array_equal(result["full_eeg_scores"],[2,1,1])
    np.testing.assert_array_equal(result["full_eeg_car_scores"],[1,1,1])
    np.testing.assert_array_equal(result["full_eeg_available"],[True,True,False])
    assert missed=={"eeg":1,"eeg_car":0,"optical":1}


def test_paired_summary_uses_people_and_reference_minus_candidate():
    a=pd.DataFrame(dict(subject=["p","q"],method=["fusion"]*2,mae_bpm=[2.,7.]))
    b=pd.DataFrame(dict(subject=["q","p"],method=["fusion"]*2,mae_bpm=[6.,1.]))
    v=compare({"a":a,"b":b},"a","b","fusion","fusion")
    assert v['gain_bpm']==1 and v["favorable"]==2 and v["ci95"]==[1.,1.]
