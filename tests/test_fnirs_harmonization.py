from types import SimpleNamespace

import numpy as np
import pytest

from experiments.scripts.fnirs_harmonization import config, optical_hb, window_features, score
from src.data.unified_physiology import load_refed_reservations, load_native_fnirs_record
from src.data.registry import REGISTERED_DATASETS


def test_band_matched_independent_of_sample_rate_and_added_pulse():
    for fs in [7.5, 10, 25]:
        t = np.arange(int(50*fs))/fs
        s = np.sin(2*np.pi*.1*t)
        y = np.column_stack((2*s + np.sin(2*np.pi*t),-s))[:,None]
        f,_ = window_features(y,fs,0)
        np.testing.assert_allclose(f[0,:3],[-1,1,1],atol=1e-10)
        assert f[0,3] > -.95
    with pytest.raises(ValueError):
        window_features(y,fs,1)


def test_refed_optical_and_reservations(tmp_path):
    from scipy.io import savemat
    root = tmp_path/REGISTERED_DATASETS['refed'].default_root
    root.mkdir(parents=True)
    header = ','.join(['sub_id'] + [f'ch-{i}' for i in range(1,52)])
    file = root/'fNIRS_reservations.csv'
    file.write_text(header+'\n1,'+','.join(['0']+['1']*50)+'\n')
    assert load_refed_reservations(tmp_path,'1').sum() == 50
    with pytest.raises(ValueError):
        load_refed_reservations(tmp_path,'2')
    path = root/'fNIRS_videos.mat'
    x = np.arange(6*51*9).reshape(6,51,9)
    savemat(path,dict(video_1=x))
    names = [f'CH{i}_{h}' for i in range(1,52) for h in ('HbO','HbR')]
    r = SimpleNamespace(dataset_id='refed',base_record_id='video_1',
        manifest=dict(source_files=[dict(path=str(path))], native_contract=dict(native_unit='relative'),
                      native_sample_rate_hz=47.62,measurement=dict(fnirs_channel_names=names)))
    d = load_native_fnirs_record(tmp_path,r,record_only=True,refed_aux=True)
    np.testing.assert_array_equal(d['absorbance'][:,1,2], x[5,1])
    np.testing.assert_array_equal(d['hbt'], x[2].T)


def test_refed_pair_indices_and_inverse():
    x = np.zeros((4,15,3))
    x[1]=1
    assert score(x,np.ones(3)) == 1
    e = config()['extinction']
    with pytest.raises(ValueError):
        optical_hb(x[...,:2],e)


def test_replication_disjoint_and_fixed_references():
    base, repeat = config(), config(True)
    assert set(base['videos']).isdisjoint(repeat['videos'])
    assert set(base['subjects']['refed']).isdisjoint(repeat['subjects']['refed'])
    for ds in base['subjects']:
        if ds != 'refed':
            assert base['subjects'][ds] == repeat['subjects'][ds]


def test_constancy_one_chromophore_invalidates_pair_only_in_scored_window():
    from experiments.scripts.fnirs_harmonization import variable_pairs
    x = np.random.default_rng(712).normal(size=(1000, 51, 2))
    x[:500, 36, 1] = 0
    assert np.flatnonzero(~variable_pairs(x, 0)).tolist() == [36]
    assert variable_pairs(x, 500).all()


def test_source_exclusion_is_independent_of_subject_bits():
    import yaml
    from experiments.scripts.fnirs_harmonization import CONFIG, source_masks
    layout = yaml.safe_load(CONFIG.with_name('fnirs_refed_source_v1.yaml').read_text())
    bits = np.ones(51)
    bits[[4,9]] = 0
    masks = source_masks(layout, bits)
    assert (np.where(~masks['omit_T11'])[0]+1).tolist() == [10,12,15]
    assert (np.where(~masks['restore_T11'])[0]+1).tolist() == [5]
