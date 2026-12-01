import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments/scripts"))
from fit_open_mind_shape_forecast import brier_accuracy, calibration_terms, confidence_weight, simplex, train_readout


def test_probability_projection_and_source_recovery_with_frozen_target_family():
    x=np.array([[3.,1.,-2.],[1/3]*3,[-10.,-10.,-10.]])
    p=simplex(x)
    np.testing.assert_allclose(p.sum(1),1)
    np.testing.assert_allclose(p[0],[1.,0.,0.])
    np.testing.assert_allclose(p[1],p[2])
    rng=np.random.default_rng(44)
    n=240
    labels=np.tile(np.arange(16),15)
    source=np.eye(16)[labels]
    hist=rng.normal(size=(n,3))
    meta=pd.DataFrame(dict(subject=np.repeat(np.arange(10),24),run=1,session=1,value=np.arange(n)%2))
    fit,held=np.arange(192),np.arange(192,n)
    ids=labels[:,None]
    base,_,_=train_readout(hist,source,ids,meta,fit,held,0,.01)
    pred,wrong,_=train_readout(hist,source,ids,meta,fit,held,1,.01,np.roll(source,1,axis=0))
    neutral,unchanged,_=train_readout(hist,source,ids,meta,fit,held,0,.01,np.roll(source,1,axis=0))
    np.testing.assert_array_equal(neutral,unchanged)
    loss,acc=brier_accuracy(pred,ids[held])
    assert np.all(acc==1) and loss.mean()<.01*brier_accuracy(base,ids[held])[0].mean()
    assert brier_accuracy(wrong,ids[held])[1].mean()==0


def test_calibration_respects_uniform_floor_and_matches_brier_optimum():
    probs=np.eye(16)[np.arange(32)%16][:,None,:]
    labels=(np.arange(32)%16)[:,None]
    labels[::2] = (labels[::2]+1)%16
    lin,quad = calibration_terms(probs,labels)
    gain=confidence_weight(lin.mean(),quad.mean())
    assert 0<gain<1
    def risk(x):
        return brier_accuracy(1/16+x*(probs-1/16),labels)[0].mean()
    assert risk(gain) < min(risk(gain-.01),risk(gain+.01),risk(0),risk(1))
    assert confidence_weight(-1,1)==0 and confidence_weight(2,1)==1 and confidence_weight(0,0)==0
