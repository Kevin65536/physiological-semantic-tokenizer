from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
import train_four_stream_branch_gain as run
from src.foundation.four_stream_branch_gain import IntegerAlphaDecoder, VoltageBranchGain
from src.tokenizers.dual_component_tokenizer import GlobalLatentComponentTokenizer


def test_own_integer_sequence_is_the_only_branch_condition():
    torch.manual_seed(42)
    net=GlobalLatentComponentTokenizer(dict(input_dim=400,patches=15,width=12,latent_dim=8,heads=2,
                                            encoder_layers=2,decoder_layers=1),codebook_size=16)
    for branch in "SO":
        net.branches[branch]["quantizer"].initialized.fill_(True)
    modules={}
    for branch in "SO":
        module=VoltageBranchGain(torch.zeros(17),torch.ones(17),hidden=4,bound=3,smooth=41,conditional=True)
        with torch.no_grad():
            module.site.fill_(.2)
            module.residual[-1].weight.fill_(.1)
        modules[branch]=module
    decoder=IntegerAlphaDecoder(net,modules)
    ids={branch:torch.randint(16,(8,15)) for branch in "SO"}
    original=decoder.decode_ids(ids)
    torch.testing.assert_close(original["sum"],original["S"]+original["O"],rtol=0,atol=0)
    for untouched,changed in [("S","O"),("O","S")]:
        result=decoder.decode_ids({**ids,changed:(ids[changed]+1)%16})
        torch.testing.assert_close(original[untouched],result[untouched],rtol=0,atol=0)
        torch.testing.assert_close(original[untouched],decoder.decode_branch(untouched,ids[untouched]),rtol=0,atol=0)
        assert not torch.equal(original[changed],result[changed])


def test_signed_affine_and_constant_forecast_use_common_measured_support():
    spec={"min_events_per_record":3,"degenerate_record_variance":1e-8}
    meta=pd.DataFrame({"subject":["a"]*8,"record":["vary"]*3+["constant"]*3+["short"]*2})
    y=np.broadcast_to(np.array([1.,2.,4.,3.,3.,3.,1.,2.])[:,None,None],(8,4,15))
    x=(5-y) * 2
    forecast,slope=run.alpha_affine(x,y,x,meta)
    np.testing.assert_allclose(slope,-.5)
    np.testing.assert_allclose(forecast,y)
    common=run.common_support(y,meta,np.ones(4),spec)
    stat=run.score_supported(np.zeros_like(x),y,np.ones(4),common,spec).set_index("record")
    assert stat.loc["vary","status"]=="constant_forecast"
    assert stat.loc["vary","corr"]==0.0 and np.isnan(stat.loc["vary","strict_pearson"])
    assert stat.loc["vary","nmse"]>0
    assert stat.loc["constant","eligibility"]=="degenerate_measured_variance"
    assert stat.loc["short","eligibility"]=="too_few_events"
