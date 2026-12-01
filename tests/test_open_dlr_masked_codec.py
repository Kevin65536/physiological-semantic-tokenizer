import numpy as np
import pytest

from src.foundation import hb_short_masked_codec as masked
from src.foundation.hb_budget_codec import BudgetHBCodec, temporal_basis


def test_missing_bits_control_available_references_and_receiver():
    rng=np.random.default_rng(14)
    book=BudgetHBCodec(np.zeros(2,np.float32),np.ones(2,np.float32),temporal_basis(60,4),
        temporal_basis(20,16),rng.normal(size=(64,8)).astype("f"),np.zeros((4,32),"f"))
    wave=rng.normal(size=(4,25,60,2)).astype("f")
    wave[0,0]=np.nan
    wave[1,8]=np.nan
    wave[2,:8]=np.nan
    coeff=np.zeros((17,2,3)); coeff[:,:,0]=1
    for mode in ("same_source","wrong_source","global_short"):
        mapping=np.arange(17)%8
        model=masked.MaskedShortCodec(mode,book,book,book.location,book.scale,mapping,coeff)
        packet=model.encode(wave)
        assert packet.shape==(4,42)
        out,short,term,valid=model.decode(packet)
        np.testing.assert_array_equal(valid,masked.path_mask(wave))
        assert np.isnan(out[1,0]).all()
        assert np.all(term[2]==0)
        if mode=="same_source":np.testing.assert_array_equal(term[0,0],np.zeros((60,2)))
        if mode=="global_short":np.testing.assert_allclose(term[0,0],np.nanmean(short[0],axis=0),atol=1e-6)
        packet[0,-1]|=1
        with pytest.raises(ValueError,match="padding"): model.decode(packet)


def test_missing_long_never_enters_linear_fit():
    rng=np.random.default_rng(35)
    short=rng.normal(size=(9,8,60,2))
    mapping=np.arange(17)%8
    y=short[:,mapping].copy(); y[:4,0]=np.nan
    sv=masked.path_mask(short); lv=masked.path_mask(y)
    weights=lv.astype(float)
    coeff=masked.fit_coefficients(short,sv,y,lv,weights,mapping,"same_source",.001)
    pred=masked.prediction(short,sv,mapping,"same_source",coeff)
    assert np.mean((pred[lv]-y[lv])**2)<.0001
