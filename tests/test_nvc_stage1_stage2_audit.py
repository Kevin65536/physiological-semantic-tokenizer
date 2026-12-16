import numpy as np
import pytest
import torch
import yaml

from src.analysis import nvc_coupling as nvc, nvc_measured_audit as audit
from src.foundation.all_channel_span import NativeSpanReader


def test_public_contract_and_pre_read_boundary(tmp_path,monkeypatch):
    cfg=audit.load_contract()
    monkeypatch.setattr(audit,'DownstreamInputDataset',lambda *a,**k:pytest.fail('opened cache'))
    with pytest.raises(ValueError,match='only train'):
        audit.PublicSamples(cfg,'test')
    cfg['data']['partitions'].append('test')
    p=tmp_path/'v2.yml'
    p.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError,match='contract'):
        audit.load_contract(p)


def test_hrf_prediction_and_null():
    rng=np.random.default_rng(314)
    x=rng.normal(size=(24,450))
    h,_=nvc.canonical_double_gamma_hrf(10)
    y=np.array([np.convolve(a,h)[:450] for a in x])+rng.normal(0,.05,x.shape)
    g=np.repeat(np.arange(4),6)
    pos=nvc.evaluate_eeg_informed_hrf_glm(x,y,10,[1,2],g,17,19)
    null=nvc.evaluate_eeg_informed_hrf_glm(rng.normal(size=x.shape),y,10,[1,2],g,17,19)
    assert pos['delta_r2_vs_ar']>0 and pos['permutation_p']==.05
    assert pos['delta_r2_vs_donor']>null['delta_r2_vs_donor'] and null['permutation_p']>.05


def test_wpli_and_continuous_limits():
    rng=np.random.default_rng(10)
    t=np.arange(6000)/200
    x=np.stack([np.sin(2*np.pi*10*t),np.cos(2*np.pi*10*t),rng.normal(size=len(t))],1)
    w=nvc.compute_band_wpli(x,200,(8,13))
    assert w[0,1]>.99 and w[0,2]<.5
    np.testing.assert_allclose(w,w.T)
    for fn in (nvc.compute_pac_mi,nvc.compute_binned_transfer_entropy,nvc.wavelet_phase_coherence):
        with pytest.raises(ValueError,match='contiguous'):
            fn(t,t,200)
    assert nvc.compute_pac_mi(np.sin(t),1+np.cos(t),10,n_perms=3)['mi']>=0


def test_pairing_and_actual_cross_modal_control():
    xyz=[torch.tensor([[[1.,0,0],[0.,1,0],[-1.,0,0],[float('nan'),0.,0]]]),
         torch.tensor([[[1.,0,0]]])]
    valid=[torch.ones(1,n,15,dtype=torch.bool) for n in (4,1)]
    near,far=audit.spatial_pairs(xyz[0][0].numpy(),xyz[1][0].numpy(),np.ones(4,bool),np.ones(1,bool),3,.75)
    assert near[0].tolist()==[0] and far[0].tolist()==[2]
    reader=NativeSpanReader([8]*4,8,[[0,8]]*4,2,.75).eval()
    codes=[[torch.randn(1,n,15,128) for _ in range(2)] for n in (4,1)]
    xy=[v[...,:2] for v in xyz]
    hidden=valid[1].clone()
    edges=audit.cross_edges(xyz,valid,2,.75,True)
    trace={}
    reader.encode_target(codes,xyz,xy,valid,hidden,1,cross_neighbors=edges,trace=trace)
    assert trace[2,0]['indices'][0,0,0]==2 and edges[1].sum()==1
    hb=reader.encode_target(codes,xyz,xy,valid,hidden,1,cross=False)
    codes[0]=[x+100 for x in codes[0]]
    again=reader.encode_target(codes,xyz,xy,valid,hidden,1,cross=False)
    torch.testing.assert_close(hb[0],again[0])


def test_disjoint_and_unavailable():
    rows=[dict(dataset='refed',subject='1',record='video_1',eeg_start_s=s,hb_start_s=s,duration_s=30,
               dependency_id='video_1') for s in (0,10,31)]
    assert audit._donors(rows)=={0:2,2:0}
    class Record:
        manifest={'array_shapes':{'eeg':[400,3],'fnirs':[20,4]}}
    result=audit.continuous_segments(Record(),{},[],17)
    assert result['record_seconds']==2 and result['eligible_segments']==0
    assert not nvc.evaluate_novel_pattern_gates({}, {})['passed']


def test_pretrained_interfaces_on_synthetic_event():
    from src.foundation.typed_span import TypedSpanReader
    from src.tokenizers.dual_component_tokenizer import GlobalLatentComponentTokenizer
    rng=np.random.default_rng(17)
    adapter=audit.FrozenModels.__new__(audit.FrozenModels)
    adapter.device=torch.device('cpu')
    names=[['E0','E1','E2','E3'],['H0','H1','H2','H3']]
    adapter.scales={m:{'synthetic':{n:{'scale':1.} for n in nn}} for m,nn in zip(('eeg','hb'),names)}
    adapter.panels={'task':names}
    nets=[]
    for d in (400,40):
        net=GlobalLatentComponentTokenizer(dict(input_dim=d,patches=15,width=8,latent_dim=128,heads=2,
            encoder_layers=1,decoder_layers=1,geometry_each_forward=False),codebook_size=8,hard=True).eval()
        for b in 'SO':
            net.branches[b]['quantizer'].initialized.fill_(True)
            net.branches[b]['quantizer'].codebook.normal_()
        nets.append(net)
    adapter.bundles={'joint':(nets,TypedSpanReader([8]*4,128,8,[[0,8]]*4).eval(),{})}
    adapter.native={'joint':NativeSpanReader([8]*4,8,[[0,8]]*4,2,.75).eval()}
    adapter.projection=torch.randn(128,4)
    p=np.array([[1,0,0],[0,1,0],[-1,0,0],[0,-1,0]],float)
    near,far=audit.spatial_pairs(p,p,np.ones(4,bool),np.ones(4,bool),2,.75)
    site=dict(radius=.75,names=names,near=near,far=far,xyz=[p,p],xy=[p[:,:2],p[:,:2]],hi=np.arange(8).reshape(-1,2))
    s=dict(task='task',dataset='synthetic',eeg=rng.normal(size=(4,6000)),fnirs=rng.normal(size=(8,300)),
           valid_mask=dict(eeg=np.ones((4,6000),bool),fnirs=np.ones((8,300),bool)))
    threads=torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        traces,rep,ctx,att=audit.inspect_model(adapter,'joint',s,{**s,'eeg':-s['eeg']},site,300)
    finally:
        torch.set_num_threads(threads)
    assert set(traces)=={'sum','S','O'} and traces['sum'].shape==(300,7)
    assert rep['eSid'].shape==(15,) and rep['hOpre'].shape==(15,4) and rep['hOvq'].shape==(15,4)
    for family in ('typed','native'):
        assert {r['arm'] for r in ctx if r['family']==family}=={'paired','donor_eeg','hb_only','distant_eeg'}
        assert any(r['family']==family for r in att)
        assert any(r['family']==family and r['paired_peak_lag_s'] is not None and r['distance_bin']=='inner' for r in ctx)
    assert not nvc.evaluate_novel_pattern_gates({'donor_gain':1},{'donor_gain':0})['passed']


def test_validation_never_fits_other_validation_targets():
    import pandas as pd
    gen=np.random.default_rng(21)
    x=gen.normal(size=(16,145,2))
    y=np.roll(x[:,:,:1],20,axis=1)+gen.normal(scale=.07,size=(16,145,1))
    meta=pd.DataFrame(dict(subject=np.repeat(['A','B','C','D'],4),split=np.repeat(['train','validation'],8),
        record='same',condition='condition',eeg_start_s=np.tile(np.arange(4)*30,4),
        hb_start_s=np.tile(np.arange(4)*30,4),duration_s=30))
    changed=y.copy()
    changed[meta.subject=='D']*=100
    for scorer in (lambda yy:audit._score_design(x,yy,meta,'fir',5,10),
                   lambda yy:audit._tcca_cv(x,yy,meta,[0,20],5,10)):
        baseline=scorer(y)
        modified=scorer(changed)
        for a,b in zip(baseline,modified):
            if a['subject']!='D':
                assert a==b
        assert len(baseline)==4
    assert baseline[2]['canonical_r']>.9
