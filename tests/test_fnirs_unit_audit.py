import numpy as np
import pytest

from experiments.scripts.fnirs_unit_audit import config, gram, metrics, um_factor


def test_pathlength_units():
    assert um_factor('mM.cm',30,6) == pytest.approx(1000/18)
    assert um_factor('mM.mm',30,6) == pytest.approx(1000/180)
    with pytest.raises(ValueError):
        um_factor('mM.cm',0,6)
    with pytest.raises(KeyError):
        um_factor('unknown',30,6)


def test_optical_error_matches_time_domain():
    rng = np.random.default_rng(config()['seed'])
    a = rng.normal(size=(250,7,3))
    h = rng.normal(size=(250,7,2))
    k = np.array(config()['refed']['shimadzu'])
    result = metrics(gram(a+40,h-3),k)
    np.testing.assert_allclose(result['nrmse'],(a@k.T-h).std(0)/h.std(0))
    np.testing.assert_allclose(result['sd_ratio'],(a@k.T).std(0)/h.std(0))
    with pytest.raises(ValueError):
        gram(a,h[:,1:])
    with pytest.raises(ValueError):
        metrics(gram(a,h*0),k)


def test_robust_estimate_does_not_use_replication_or_one_bad_channel():
    from experiments.scripts.fnirs_unit_audit import typical_map
    a = np.random.default_rng(11).normal(size=(100,7,3))
    k = np.array(config()['refed']['shimadzu'])
    h = a@k.T
    h[:,0] *= 100
    g = gram(a,h)
    result = typical_map([{'group':'fit'},{'group':'replication'}],
                         [[(g,g)],[(gram(a,-h),g)]])
    np.testing.assert_allclose(result,k)


def test_exclude_same_channel_map():
    from experiments.scripts.fnirs_unit_audit import source_maps
    a = np.random.default_rng(11).normal(size=(300,3,3))
    k = np.array(config()['refed']['shimadzu'])
    h = a@k.T
    h[:,1]*=2
    g = gram(a,h)
    maps = source_maps(dict(enumerate(g)), {0:(1,2),1:(1,3),2:(2,3)})
    np.testing.assert_allclose(maps['other_same_source',1],k)
    np.testing.assert_allclose(maps['other_same_source',0],2*k)
    assert ('other_same_source',2) not in maps


def test_refed_only_analysis_with_disjoint_records():
    from experiments.scripts.fnirs_unit_audit import analyze
    c = config()
    rng = np.random.default_rng(100)
    rows, moments = [], []
    for group in ('fit','replication'):
        a = rng.normal(size=(80,3,3))
        h = a @ np.array(c['refed']['shimadzu']).T
        g = gram(a,h)
        moments.append([(g,g)])
        rows.append(dict(group=group, records=[dict(channels=['a','b','c'], flat=[],
                         sd_native_units=[1,1], sd_conditional_um=[1000/18]*2)]))
    result = analyze(c,rows,moments)
    assert set(result['groups'])=={'fit','replication'}
    assert max(result['groups']['replication']['native']['empirical']['nrmse']) < 1e-6


def test_census_medians_preserve_pairs_and_drop_one_flat_member():
    from experiments.scripts.fnirs_unit_audit import hb_summary
    x = np.column_stack([np.arange(500),-np.arange(500)/2])
    bad = np.column_stack([np.ones(500),np.arange(500)])
    result = hb_summary(np.stack([x,bad],axis=1))
    assert result['n']==1 and result['flat_indices']==[1]
    np.testing.assert_allclose(result['values'],[x[:,0].std(),x[:,1].std(),.5,-1])
    with pytest.raises(ValueError):
        hb_summary(bad[:,None])


def test_refed_census_channel_mask(monkeypatch):
    from types import SimpleNamespace
    from experiments.scripts import fnirs_unit_audit as audit
    x=np.random.default_rng(23).normal(size=(601,51,2))
    ok=np.ones_like(x,dtype=bool)
    ok[:,2]=False
    names=[f'CH{i}_{h}' for i in range(1,52) for h in ('HbO','HbR')]
    monkeypatch.setattr(audit,'load_cached_fnirs_record',lambda *_:dict(values=x,valid_mask=ok,
                        channel_names=names,provenance={'output_unit':'relative:refed'}))
    native=x.copy()
    native[:,3,0]=1.0
    monkeypatch.setattr(audit,'load_native_fnirs_record',lambda *_:dict(values=native,channel_names=names))
    monkeypatch.setattr(audit,'load_refed_reservations',lambda *_:np.arange(51)%2)
    rec=SimpleNamespace(record_id='video_1',join_key='sample')
    row=audit.census_subject(('refed','1',[rec],None,audit.config()))
    assert row['records'][0]['full']['n']==24
    assert row['records'][0]['native_flat']==['CH4_HbO']
    np.testing.assert_allclose(row['full'][:2],np.median(np.delete(x[:,1::2],1,axis=1).std(0),axis=0)*1000/18)
