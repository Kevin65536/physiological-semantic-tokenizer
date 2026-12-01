import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
import fit_open_visual_codec_scale as scale


def test_gain_interpolates_in_log_space():
    source = np.array([2., 7.])
    target = np.array([5., 53.])
    a = scale.color_gains(source,target,0.)
    b = scale.color_gains(source,target,1.)
    np.testing.assert_array_equal(a,a[[1,0]])
    np.testing.assert_allclose(b*target,source)
    np.testing.assert_allclose(scale.color_gains(source,target,.5)**2,a*b)
    with pytest.raises(ValueError,match="positive training"):
        scale.color_gains(source, np.array([1.,0]),1.)


def test_compare_average_blends_colors_and_uses_paired_delta():
    rows=[]
    for strength in (0.,1.):
        for person,number in (("a",1.),("b",2.)):
            for cname,scale_diff in (("HbO",2.),("HbR",-1.)):
                for arm in scale.ARMS:
                    score=number+strength*scale_diff
                    rows.append(dict(source="test",calibration=strength,subject=person,color=cname,arm=arm,
                                     wave_nmse=score,centered_nmse=score,slope_mse=score))
    _, contrasts=scale.compare(pd.DataFrame(rows))
    np.testing.assert_allclose(contrasts.query("color == 'equal-color mean'").gain, -.5)
