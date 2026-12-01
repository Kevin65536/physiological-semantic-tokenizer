import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments/scripts"))
from score_open_dlr_shape_transport import dlr_shapes


def test_native_masks_and_constant_colors_have_distinct_denominators():
    wave=np.broadcast_to(np.arange(60)[None,None,:,None],(2,25,60,2)).astype(float).copy()
    wave[0,0]=np.nan
    wave[1,10,:,1]=9.
    shapes,active,valid=dlr_shapes(wave)
    assert valid.sum()==49 and active.sum()==48 and shapes.shape==(48,6,2)
    np.testing.assert_allclose((shapes**2).mean(1),1,atol=1e-7)
    np.testing.assert_allclose(shapes.mean(1),0,atol=1e-7)
    wave[0,1,1,0]=np.nan
    with pytest.raises(ValueError,match="partially"):
        dlr_shapes(wave)
