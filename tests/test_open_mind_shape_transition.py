import sys
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments/scripts"))
from fit_open_mind_shape_transition import counts, geometric_book, predict, scores


def test_known_transition_beats_marginal_and_unseen_states_fall_back_to_prior():
    x=np.tile(np.arange(4),12)[:,None]
    y=(x+2)%16
    condition=np.zeros(len(x),dtype=int)
    t=counts(x,y,condition,np.ones(len(x)))
    q=predict(t,condition,x,1,1)
    prior=predict(t,condition,x,1,"prior")
    assert scores(q,y).mean()<.02*scores(prior,y).mean()
    np.testing.assert_allclose(predict(t,condition,np.full_like(x,15),1,1),prior)
    shapes=geometric_book()
    assert shapes.shape==(16,6,2)
    np.testing.assert_allclose((shapes**2).mean(1),1,atol=1e-6)
