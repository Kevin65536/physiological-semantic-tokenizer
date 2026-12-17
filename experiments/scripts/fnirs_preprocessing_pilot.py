"""Paired public fNIRS preprocessing pilot. Only write subject statistics, never signals."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
import sys
import time

import mne
import numpy as np
import scipy
from scipy.signal import periodogram
from scipy.stats import binomtest
import yaml

from src.data.fnirs_preprocessing_audit import PAIRS, corr, distances, finish, holm, select
from src.data.clean_physiology_cache import CleanPhysiologyCacheIndex
from src.data.homer2_preprocessing import (
    _mne_tddr_optical_density, intensity_to_optical_density, modified_beer_lambert,
)
from src.data.unified_physiology import (
    RAW_DATASET_IDS, load_cached_fnirs_record, load_native_fnirs_record,
)

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'experiments/configs/physiology_semantic_tokenizer/fnirs_preprocessing_pilot_v1.yaml'
FEATURES = ['hb_correlation', 'log2_sd_ratio', 'mayer_share']


def config():
    c = yaml.safe_load(CONFIG.read_text())
    if (set(c['subjects']) != set(RAW_DATASET_IDS) or any(len(set(s)) != 8 or len(s) != 8
            for s in c['subjects'].values()) or c['rate'] != 10 or c['seed'] != 20261216
            or c['primary'] != FEATURES + ['mean_wasserstein'] or c['filter_hz'] != [.01, .2]
            or np.shape(c['extinction']) != (2, 2) or mne.__version__ != '1.11.0'):
        raise ValueError('pilot contract mismatch')
    return c


def convert(od, c):
    return modified_beer_lambert(
        od, wavelengths_nm=(760, 850), source_detector_distance_cm=c['distance_cm'],
        partial_pathlength_factor=c['ppf'], extinction_coefficients=np.array(c['extinction']),
        extinction_unit='1/(M cm)', coefficient_log_base='10', coefficient_source=c['source'])[0]


def repair_hb(x, rate):
    # MNE channel names only encode pair membership. No anatomical assumptions.
    labels = [f'S{i}_D{i} {h}' for i in range(1, x.shape[1]+1) for h in ('hbo', 'hbr')]
    info = mne.create_info(labels, rate, ['hbo', 'hbr'] * x.shape[1])
    raw = mne.io.RawArray(x.reshape(len(x), -1).T, info, verbose=False)
    return mne.preprocessing.nirs.tddr(raw, verbose=False).get_data().T.reshape(x.shape)


def features(x):
    """Rows are physical channels, using equal 50 s Hann spectra, fraction averaged over HbO/R."""
    if x.ndim != 3 or x.shape[0] != 500 or x.shape[2] != 2 or not np.isfinite(x).all():
        raise ValueError('expected finite [500, pairs, 2]')
    sd = x.std(0)
    if np.any(sd <= 0):
        raise ValueError('flat channel')
    f, p = periodogram(x, 10, window='hann', axis=0)
    power = p[(f >= .01) & (f <= .2)].sum(0)
    share = p[(f >= .08) & (f <= .12)].sum(0) / power
    dx = np.abs(np.diff(x, axis=0))
    return np.column_stack([corr(x[..., 0], x[..., 1]), np.log2(sd[:, 0]/sd[:, 1]),
                            share.mean(1), sd, (np.quantile(dx, .99, axis=0)/sd).mean(1)])


def measure(group):
    c, ds, subject, rows = group
    start = time.monotonic()
    results, sources = {}, []
    for r in rows:
        old = load_cached_fnirs_record(ROOT, r)
        native = load_native_fnirs_record(ROOT, r, record_only=ds == 'refed')
        keep = old['valid_mask'].all(axis=(0, 2))
        if not keep.any() or native['channel_names'] != old['channel_names']:
            raise ValueError('no common pairs or mismatched identity')
        x, rate = native['values'][:, keep], native['sample_rate_hz']
        if ds == 'visual_cognitive_motivation':
            t = native['time_s']
            grid = np.arange(int(np.floor(t[-1]*rate))+1)/rate
            x = np.column_stack([np.interp(grid, t, col) for col in
                                 x.reshape(len(x), -1).T]).reshape(len(grid), -1, 2)
        unit = old['provenance']['output_unit']
        if ds == 'simultaneous_eeg_nirs':
            conv = r.manifest['homer2_aligned_contract']['quality']['unit_conversion']
            if conv['factor'] != 1000 or unit != 'uM':
                raise ValueError(conv)
            x = x * conv['factor']
        a = old['values'][:, keep]
        replay = finish(x, rate)
        np.testing.assert_allclose(replay, a, atol=1e-10, rtol=1e-9)
        variants = {'baseline': a}
        if ds == 'eeg_fnirs_single_trial':
            light = native['optical_intensity'][:, keep]
            if not np.all(np.isfinite(light) & (light > 0)):
                raise ValueError('unsupported intensity')
            od, _ = intensity_to_optical_density(light)
            variants['mbll_only'] = finish(convert(od, c), rate)
            corrected, _ = _mne_tddr_optical_density(od, rate, (760, 850))
            variants['candidate'] = finish(convert(corrected, c), rate)
        else:
            variants['candidate'] = finish(repair_hb(x, rate), rate)
        first = (len(a)-500)//2
        if first < 0:
            raise ValueError('insufficient duration')
        window = slice(first, first+500)
        for key, v in variants.items():
            if v.shape != a.shape:
                raise ValueError('clock mismatch')
            results.setdefault(key, []).append(np.column_stack(
                [features(v[window]), corr(a[window], v[window])]))
        sources.append(dict(record=r.record_id, join=r.join_key, branch=r.signal_branch,
                            native_rate=rate, samples=len(a), start_sample=first,
                            channels=np.array(old['channel_names'])[::2][keep].tolist(),
                            available_pairs=int(keep.size), baseline_unit=unit,
                            candidate_unit='uM' if 'mbll_only' in variants else unit,
                            max_replay_error=float(np.abs(replay-a).max())))
    return dict(dataset=ds, subject=subject, records=sources, seconds=time.monotonic()-start,
                **{k:np.median(np.vstack(v), axis=0).tolist() for k,v in results.items()})


def summarize(a, b, c):
    # Fixed, swap-invariant marginal units. Draw one swap per person for all endpoints.
    scale = np.diff(np.percentile([a,b], [25,75], axis=(0,1,2)), axis=0)[0]
    if np.any(scale <= 0):
        raise ValueError('undefined pooled IQR')
    def stats(x):
        return np.concatenate([x.mean((-3,-2)), distances(x,scale).mean((-2,-1))[...,None]], -1)
    before, after = stats(a), stats(b)
    delta = after-before
    rng = np.random.default_rng(c['seed'])
    swaps = rng.integers(2, size=(c['permutations'], *a.shape[:2], 1), dtype=np.int8)
    null = stats(np.where(swaps,a,b)) - stats(np.where(swaps,b,a))
    p = (1 + (abs(null) >= abs(delta)-1e-13).sum(0))/(len(null)+1)
    idx = rng.integers(8, size=(c['bootstrap'],4,8))
    group = np.arange(4)[None,:,None]
    boot = stats(b[group,idx])-stats(a[group,idx])
    signs = np.array(list(product([-1,1],repeat=8)))
    local = np.einsum('pn,dnf->pdf', signs, b-a)/8
    local_p = (abs(local) >= abs((b-a).mean(1))-1e-13).mean(0)
    return dict(before=before.tolist(), after=after.tolist(), delta=delta.tolist(),
                paired_percentile_95=np.percentile(boot,[2.5,97.5],axis=0).tolist(),
                p=p.tolist(), holm=holm(p).tolist(), scale=scale.tolist(),
                pairs=PAIRS, pair_before=distances(a,scale).tolist(),
                pair_after=distances(b,scale).tolist(), dataset_before=a.mean(1).tolist(),
                dataset_after=b.mean(1).tolist(), dataset_p=local_p.tolist(),
                dataset_holm=holm(local_p.ravel()).reshape(4,3).tolist())


def synthetic(c):
    rng = np.random.default_rng(c['seed'])
    x = rng.normal(size=(900,3,2))
    od, _ = intensity_to_optical_density(np.exp(.01*x))
    repaired, _ = _mne_tddr_optical_density(od, 10, (760,850))
    for v in [convert(repaired, c), repair_hb(x, 10)]:
        assert np.isfinite(features(finish(v, 10)[200:700])).all()
    a = rng.normal(size=(4,8,3))
    assert summarize(a, a.copy(), c)['holm'] == [1.]*4


def amplitude_diagnostic(rows):
    """Exploratory post hoc analysis, with identical MBLL and units on each side."""
    base = np.array([r.get('mbll_only', r['baseline'])[3:5] for r in rows])
    corrected = np.array([r['candidate'][3:5] for r in rows])
    ratios = corrected / base
    counts = (ratios < 1).sum(0)
    non_ties = (ratios != 1).sum(0)
    p = np.array([binomtest(k, n).pvalue if n else 1. for k, n in zip(counts, non_ties)])
    return dict(analysis='post hoc paired two-sided sign tests, Holm across two chromophores',
                columns=['HbO', 'HbR'], reference='mbll_only for Single-Trial, baseline otherwise',
                median_sd_ratio=np.median(ratios, axis=0).tolist(),
                decreases=counts.tolist(), non_ties=non_ties.tolist(), holm=holm(p).tolist(),
                by_dataset={ds: np.median(ratios[[r['dataset'] == ds for r in rows]], axis=0).tolist()
                            for ds in dict.fromkeys(r['dataset'] for r in rows)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', required=True, choices=['synthetic','smoke','pilot'])
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    c = config()
    if args.stage == 'synthetic':
        synthetic(c)
        print('Synthetic and dry run passed', c['experiment_id'])
        return
    out = ROOT/c['output']/args.stage
    out.mkdir(parents=True, exist_ok=False)
    def save(file, obj):
        (out/file).write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')
    save('resolved.json',dict(config=c, command=sys.argv, cwd=str(ROOT), numpy=np.__version__,
                              mne=mne.__version__, scipy=scipy.__version__))
    smoke = args.stage == 'smoke'
    index = CleanPhysiologyCacheIndex(ROOT/c['root'])
    groups = select(c,index.records,smoke)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(measure,groups):
            rows.append(row)
            print(row['dataset'], row['subject'], round(row['seconds'],2), flush=True)
            save('subjects.json',rows)
    result = dict(status='completed', subjects=len(rows), datasets=list(c['subjects']),
                  columns=FEATURES+['sd_o','sd_r','p99_abs_diff_over_sd','waveform_r_o','waveform_r_r'])
    if not smoke:
        a,b = [np.array([r[k][:3] for r in rows]).reshape(4,8,3) for k in ('baseline','candidate')]
        result.update(summarize(a,b,c))
        save('amplitude_posthoc.json', amplitude_diagnostic(rows))
    save('summary.json',result)


if __name__ == '__main__':
    main()
