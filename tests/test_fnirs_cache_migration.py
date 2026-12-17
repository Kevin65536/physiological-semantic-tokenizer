from pathlib import Path

import numpy as np
import pytest

from src.data.clean_physiology_cache import (
    CLEAN_CACHE_SCHEMA, UM_ALIGNMENT_SCHEMA, UM_CACHE_VERSION, require_measurement_producer,
)
from src.data.downstream_input_cache import read_config
from src.data.fnirs_cache_migration import _optical

CONFIG = Path(__file__).resolve().parents[1] / 'experiments/configs/physiology_semantic_tokenizer/downstream_input_v3.yaml'


def test_optical_replay_and_invalid_pair():
    spec = read_config(CONFIG)['fnirs']
    t = np.arange(1500) / 10.
    od = np.stack([.01*np.sin(.4*t), .02*np.cos(.7*t)], axis=1)[:, None]
    x = 30*np.exp(-od)
    actual, meta = _optical(x, 10., spec)
    matrix = np.linalg.inv([[586., 1548.52], [1058., 691.32]])*1e6/(18*np.log(10))
    np.testing.assert_allclose(meta['transform'], matrix)
    assert actual.shape == x.shape and np.isfinite(actual).all()
    np.testing.assert_allclose(actual, _optical(x*4, 10., spec)[0])
    x[0, 0, 1] = 0
    with pytest.raises(ValueError, match='Invalid optical'):
        _optical(x, 10., spec)


def test_um_cache_rejects_mixed_provenance():
    m = dict(schema=CLEAN_CACHE_SCHEMA, measurement_cache_version=UM_CACHE_VERSION,
             processing_schema=UM_ALIGNMENT_SCHEMA, motion_method='none')
    require_measurement_producer(m)
    for change in [dict(fnirs_normalization={'factor': 2}), dict(motion_method='mne_tddr'),
                   dict(records=[dict(measurement_cache_version='physiology_semantic_clean_v6')])]:
        with pytest.raises(ValueError):
            require_measurement_producer(dict(m, **change))


def test_qc_uses_train_only_and_propagates_to_paired_views(tmp_path, monkeypatch):
    import json
    from src.data import fnirs_cache_migration as migration
    entries, windows, samples = [], [], []
    for split in ('train', 'validation'):
        key = 'fake|' + split + '|record'
        entries.append(dict(join_key=key, dataset='fake', subject=split, split=split, native_group=key))
        member = dict(record_key=key.replace('|', '/'), window=dict(hb_start_s=2., reference_seconds=5))
        src = dict(members=[member], split=split, native_record='record', start_sample=0)
        windows.append(dict(metadata=dict(dataset='fake', subject=split, split=split, source=src),
                            score_starts_s=[0]))
        for i in range(2):
            samples.append(dict(id=split+str(i), join_key=key, dataset='fake', split=split,
                                subject=split, dependency_id=split, eeg_start_s=0.,
                                hb_start_s=(2., 32.)[i], duration_s=30.))
    grid = tmp_path / 'grid.json'
    cfg = read_config(CONFIG)
    cfg['qc']['grid'] = str(grid)
    grid.write_text(json.dumps(dict(allowed_splits=['train', 'validation'], windows=windows)))
    def data(root, key):
        x = np.ones((320, 2, 2))
        x[:, 0] *= np.arange(320)[:, None] * (1 if key == 'train' else 1.e-6)
        return dict(values=x, valid_mask=np.broadcast_to([[True]*2, [False]*2], x.shape),
                    channel_names=['A_HbO','A_HbR','B_HbO','B_HbR'])
    monkeypatch.setattr(migration, '_record', lambda r: r)
    monkeypatch.setattr(migration, 'load_cached_fnirs_record', data)
    qc, excluded = migration._qc(tmp_path, cfg, dict(records=entries, samples=samples),
                                 {r['join_key']: r['split'] for r in entries})
    assert excluded == ['validation0', 'validation1']
    assert qc['hb_markers'][0]['reason'] == 'near_flat'
    assert qc['scales']['fake']['A']['scale'] == pytest.approx(np.std(np.arange(300)))
    assert 'B' not in qc['scales']['fake']
