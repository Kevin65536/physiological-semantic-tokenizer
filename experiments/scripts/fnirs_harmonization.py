"""Public signal audit of REFED preprocessing and four-dataset distribution distances."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import time

import mne
import numpy as np
import scipy
from scipy import signal, stats
import yaml

from src.data.clean_physiology_cache import CleanPhysiologyCacheIndex
from src.data.fnirs_preprocessing_audit import PAIRS, corr, distances, finish, holm, select
from src.data.unified_physiology import (
    RAW_DATASET_IDS, load_cached_fnirs_record, load_native_fnirs_record, load_refed_reservations,
)

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'experiments/configs/physiology_semantic_tokenizer/fnirs_harmonization_v2.yaml'
ARMS = ['flags', 'ning25', 'posso', 'common_hp', 'common_narrow', 'abs2', 'abs3',
        'flags_abs3', 'common_mean_removal']


def config(replicate=False):
    c = yaml.safe_load(CONFIG.read_text())
    if (list(c['subjects']) != list(RAW_DATASET_IDS) or c['arms'] != ARMS
            or c['videos'] != [1, 5, 15] or c['centers'] != [.25, .5, .75]
            or c['window_seconds'] != 50 or c['seed'] != 20261217
            or c['records'] != ['session_00', 'video_1_hbo_hbr', 'first_segment_both_probes', 'cnt_nback']
            or any(len(s) != 15 or len(set(s)) != 15 for s in c['subjects'].values())
            or np.shape(c['extinction']) != (3, 2) or min(c['scales']) <= 0):
        raise ValueError('Invalid harmonization contract')
    if replicate:
        rep = yaml.safe_load(CONFIG.with_name('fnirs_refed_replication_v1.yaml').read_text())
        if (rep['parent'] != c['experiment_id'] or rep['subjects'] != list(map(str, range(16,31)))
                or rep['videos'] != [2,7,13] or rep['seed'] != 20261218):
            raise ValueError('Invalid replication set')
        c['reference_path'] = str(Path(c['output'])/rep['fixed_references'])
        c['subjects']['refed'] = rep.pop('subjects')
        c.update(rep)
        c['records'][1] = 'video_2_hbo_hbr'
        c['arms'] = ['flags','common_narrow','narrow_flags']
        c['permutations'] = 2**15
    return c


def optical_hb(absorbance, matrix):
    """Relative spectral unmixing. No conversion of any released Hb back through MBLL."""
    if absorbance.ndim != 3 or absorbance.shape[-1] != len(matrix):
        raise ValueError('Wavelength axis mismatch')
    return (absorbance - absorbance.mean(0)) @ np.linalg.pinv(matrix).T


def posso(x, rate):
    raw = mne.io.RawArray(x.reshape(len(x), -1).T, mne.create_info(
        2*x.shape[1], rate, ['hbo', 'hbr']*x.shape[1]), verbose=False)
    raw.filter(.01, None, method='iir', phase='zero',
               iir_params=dict(order=4, ftype='butter'), verbose=False)
    raw.resample(7.5, npad='auto', verbose=False)
    return raw.get_data().T.reshape(raw.n_times, -1, 2)


def ning25(x):
    rate = 1000/21
    y = mne.filter.filter_data(x.T.copy(), rate, .01, 10, method='iir', verbose=False)
    y = mne.filter.resample(y, up=25, down=rate, verbose=False).T
    if len(y) % 25 == 1:
        y = y[:-1]
    if len(y) % 25:
        raise ValueError('Ning 25 Hz window alignment failed')
    return y


def window_features(x, rate, start):
    """Common band via the same 50 s Hann spectral bins at every output rate."""
    first = round(start*rate)
    n = round(50*rate)
    y = x[first:first+n]
    if first < 0 or y.shape != (n, x.shape[1], 2) or not np.isfinite(y).all():
        raise ValueError('Missing or unsupported paired window')
    y = y - y.mean(0)
    # Frequencies are k/50. Bins 1..10 are in [0.01,0.20], bins 4..6 in [0.08,0.12].
    z = np.fft.rfft(y*signal.windows.hann(n, sym=False)[:, None, None], axis=0)[1:11]
    p = (abs(z)**2).sum(0)
    if np.any(p <= 0) or not np.isfinite(p).all():
        raise ValueError('Undefined spectral feature')
    r = (z[..., 0]*z[..., 1].conj()).real.sum(0)/np.sqrt(p.prod(1))
    fraction = ((abs(z[3:6])**2).sum(0)/p).mean(1)
    sd = y.std(0)
    f = np.column_stack((r, .5*np.log2(p[:, 0]/p[:, 1]), fraction,
                         corr(y[..., 0], y[..., 1]), np.log2(sd[:, 0]/sd[:, 1]), fraction))
    return f, z


def pulse_correlation(a, rate, valid):
    pulse = signal.sosfiltfilt(signal.butter(3, [.7, 1.5], fs=rate, btype='bandpass',
                                           output='sos'), a, axis=0)
    pulse = pulse[round(rate*3):-round(rate*3)]
    return corr(pulse[:,valid,0], pulse[:,valid,2])


def quality(native, keep, mask, rate):
    a = native['absorbance'][:, keep]
    valid = (np.ptp(a[..., ::2],axis=0)>0).all(1)
    sci = pulse_correlation(a,rate,valid)
    valid_mask = mask[valid]
    # Separate diagnostic: the additive HbT identity under the original feature resampling.
    x = np.dstack((native['values'][:, keep], native['hbt'][:, keep]))
    y = signal.resample_poly(x, 21, 25, axis=0)
    if len(y) % 40 == 1:
        y = y[:-1]
    if len(y) % 40:
        raise ValueError('Ning 40 Hz window alignment failed')
    total = y[..., 2]
    reconstructed = y[..., 0]+y[..., 1]
    # Full-record and one-second agreement, no classification labels.
    seconds = y.reshape(-1, 40, *y.shape[1:]).mean(1)
    return dict(sci_keep=float(np.median(sci[valid_mask])), sci_drop=float(np.median(sci[~valid_mask])),
                sci_undefined=int((~valid).sum()), hbt_r=float(np.median(corr(total, reconstructed))),
                hbt_mean_r=float(np.median(corr(seconds[..., 2], seconds[..., :2].sum(2)))),
                hbt_sd_error=float(np.median((total-reconstructed).std(0)/total.std(0))))


def variable_pairs(values, start):
    """Do not assign a correlation to a flat chromophore in a paired 50 s window."""
    window = values[start:start+500]
    if len(window) != 500 or not np.isfinite(window).all():
        raise ValueError('Invalid scoring interval')
    return (np.ptp(window, axis=0)>0).all(1)


def record_stats(c, r, starts, flags):
    ds = r.dataset_id
    ref = ds == 'refed'
    old = load_cached_fnirs_record(ROOT, r)
    native = load_native_fnirs_record(ROOT, r, record_only=ref, refed_aux=ref)
    keep = old['valid_mask'].all(axis=(0, 2))
    if not keep.any() or old['channel_names'] != native['channel_names']:
        raise ValueError('Inconsistent physical channel support')
    x, rate = native['values'][:, keep], native['sample_rate_hz']
    if ds == 'visual_cognitive_motivation':
        t = native['time_s']
        grid = np.arange(int(np.floor(t[-1]*rate))+1)/rate
        x = np.column_stack([np.interp(grid, t, col) for col in
                             x.reshape(len(x), -1).T]).reshape(len(grid), -1, 2)
    if ds == 'simultaneous_eeg_nirs':
        conv = r.manifest['homer2_aligned_contract']['quality']['unit_conversion']
        if conv['factor'] != 1000 or old['provenance']['output_unit'] != 'uM':
            raise ValueError('Unexpected published unit')
        x = x*conv['factor']
    a = old['values'][:, keep]
    replay = finish(x, rate)
    np.testing.assert_allclose(replay, a, atol=1e-10, rtol=1e-9)
    meta = dict(record=r.record_id, join=r.join_key, channel_names=np.array(old['channel_names'])[::2][keep].tolist(),
                input_rate=rate, unit=old['provenance']['output_unit'],
                max_replay_error=float(abs(a-replay).max()), starts_s=[])
    if 'reference_path' in c:
        if not keep.all():
            raise ValueError('Incomplete REFED cache support')
        nonflat = variable_pairs(a, len(a)//2-250) & (np.ptp(x,axis=0)>0).all(1)
        meta.update(flat_pairs=(np.flatnonzero(~nonflat)+1).tolist(),all_flags=flags.tolist())
        keep &= nonflat
        a, x = a[:,nonflat], x[:,nonflat]
    narrow = signal.sosfiltfilt(signal.butter(3, [.01,.1], fs=rate, btype='bandpass',
                                              output='sos'), x, axis=0)
    if rate != 10:
        from src.data.unified_physiology import preprocess_fnirs_record
        narrow = preprocess_fnirs_record(narrow.reshape(len(x),-1), sample_rate_hz=rate,
                                         native_contract={}, output_coordinate='measurement')[0].reshape(a.shape)
    if 'reference_path' in c:
        mask = flags[keep] == 1
        if not mask.any() or mask.all():
            raise ValueError('Replication requires both flag groups and complete support')
        meta.update(retain_mask=mask.tolist(), **quality(native, keep, mask, rate))
        variants = dict(baseline=(a,10), flags=(a[:,mask],10), common_narrow=(narrow,10),
                        narrow_flags=(narrow[:,mask],10))
    else:
        variants = dict(baseline=(a, 10), common_hp=(posso(x, rate), 7.5),
                    common_narrow=(narrow, 10), common_mean_removal=(a-a.mean(1, keepdims=True), 10))
    if ref and 'reference_path' not in c:
        if native['absorbance_nm'] != (780,805,830) or not np.isclose(rate, 47.62):
            raise ValueError('REFED metadata mismatch')
        mask = flags[keep] == 1
        if not mask.any() or mask.all():
            raise ValueError('Missing flag group')
        meta.update(retain_mask=mask.tolist(), **quality(native, keep, mask, rate))
        abs_data = native['absorbance'][:, keep]
        e = np.asarray(c['extinction'])
        # Posso-Murillo's mM cm assumption is restricted to the comparison arm.
        converted = x[:, mask] * (1e-3/18)
        hp = posso(converted, 47.62)
        np.testing.assert_allclose(hp*18000, variants['common_hp'][0][:,mask], atol=1e-8, rtol=1e-7)
        variants.update(flags=(a[:,mask], 10), ning25=(ning25(x),25), posso=(hp,7.5),
                        abs2=(finish(optical_hb(abs_data[..., ::2],e[::2]),rate),10),
                        abs3=(finish(optical_hb(abs_data,e),rate),10))
        variants['flags_abs3'] = (variants['abs3'][0][:,mask],10)
    windows = []
    for center in starts:
        start = (int(len(a)*center)-250)/10
        if meta['starts_s'] and start < meta['starts_s'][-1]+50:
            raise ValueError('Overlapping windows')
        meta['starts_s'].append(start)
        stats_by_arm = {}
        for arm,(v,hz) in variants.items():
            features, spectrum = window_features(v,hz,start)
            if arm == 'baseline':
                target = spectrum
            reference = target[:,mask] if arm in ('flags','posso','flags_abs3','narrow_flags') else target
            fidelity = (spectrum*reference.conj()).real.sum(0) / np.sqrt(
                (abs(spectrum)**2).sum(0)*(abs(reference)**2).sum(0))
            stats_by_arm[arm] = np.column_stack((features, fidelity))
        windows.append(stats_by_arm)
    return meta, windows


def measure(args):
    c, ds, subject, records = args
    t = time.monotonic()
    ref = ds == 'refed'
    bits = load_refed_reservations(ROOT, subject) if ref else None
    details = [record_stats(c,r,[.5] if ref else c['centers'],bits) for r in records]
    windows = ([w[0] for _,w in details] if ref else
               [{k:np.vstack([w[i][k] for _,w in details]) for k in details[0][1][i]} for i in range(3)])
    features = {arm:np.array([np.median(w.get(arm,w['baseline']),axis=0)
                              for w in windows]).tolist() for arm in ['baseline',*c['arms']]}
    extra = {}
    if ref:
        # Randomly retain the same number of channels across all clips for each subject.
        rng = np.random.default_rng(c['seed']+int(subject))
        if 'reference_path' in c:
            full = np.full((3,51,3),np.nan)
            for i,(m,_) in enumerate(details):
                full[i,~np.isin(np.arange(1,52), m['flat_pairs'])] = windows[i]['baseline'][:,:3]
            return dict(subject=subject, dataset=ds, sources=[m for m,_ in details],
                        windows=features, seconds=time.monotonic()-t), dict(random=full)
        if not all(m['channel_names']==details[0][0]['channel_names'] for m,_ in details):
            raise ValueError('REFED support varies across clips')
        f = np.array([w['baseline'][:,:3] for w in windows])
        ix = np.argsort(rng.random((500,f.shape[1])),axis=1)[:,:len(windows[0]['flags'])]
        extra['random'] = np.median(f[:,ix], axis=2).mean(0)
    return dict(subject=subject, dataset=ds, sources=[m for m,_ in details], windows=features,
                seconds=time.monotonic()-t), extra


def score(x, scale):
    d = distances(x, scale)
    return d[..., [0,3,4], :].mean((-1,-2))


def summarize(rows, random, c):
    scale = np.array(c['scales'])
    rng = np.random.default_rng(c['seed'])
    raw = {arm:np.array([r['windows'][arm] for r in rows]).reshape(4,15,3,8)
           for arm in ['baseline',*ARMS]}
    summary = {}
    a = raw['baseline'][...,:3].mean(2)
    idx = rng.integers(15, size=(c['bootstrap'],4,15))
    g = np.arange(4)[None,:,None]
    boots = score(a[g,idx],scale)
    p = []
    for arm, w in raw.items():
        b = w[...,:3].mean(2)
        pair = distances(b,scale)
        delta = score(b,scale)-score(a,scale)
        entry = dict(ref_distance=score(b,scale), all_distance=pair.mean(), delta=delta,
                     by_feature=pair[[0,3,4]].mean(0).tolist(), by_pair=pair.mean(1).tolist(),
                     native_band_distance=score(w[...,3:6].mean(2),scale),
                     means=b.mean(1).tolist(), ref_wave_r=np.median(w[1,...,6:],axis=(0,1)).tolist(),
                     ref_by_clip=[score(np.stack([b[0],w[1,:,i,:3],b[2],b[3]]),scale) for i in range(3)],
                     original8=score(b[:,:8],scale), added7=score(b[:,8:],scale),
                     interval=np.percentile(score(b[g,idx],scale)-boots,[2.5,97.5]).tolist())
        summary[arm]=entry
        if arm=='baseline':
            continue
        count = 0
        for start in range(0,c['permutations'],500):
            s = rng.integers(2,size=(min(500,c['permutations']-start),4,15,1),dtype=np.int8)
            diff = score(np.where(s,b,a),scale)-score(np.where(s,a,b),scale)
            count += int((abs(diff)>=abs(delta)-1e-12).sum())
        entry['p']=(count+1)/(c['permutations']+1)
        p.append(entry['p'])
    for arm,adjusted in zip(ARMS,holm(np.array(p))):
        summary[arm]['holm']=adjusted
    masked = np.broadcast_to(a,(500,*a.shape)).copy()
    masked[:,1]=np.stack(random,axis=1)
    placebo = score(masked,scale)
    ref = [r for r in rows if r['dataset']=='refed']
    diagnostics = {key:np.array([[m[key] for m in r['sources']] for r in ref]).mean(1)
                   for key in ('sci_keep','sci_drop','hbt_r','hbt_mean_r','hbt_sd_error')}
    delta = diagnostics['sci_keep']-diagnostics['sci_drop']
    diag = {k:float(np.median(v)) for k,v in diagnostics.items()}
    diag.update(sci_positive=int((delta>0).sum()),sci_median_delta=np.median(delta),
                sci_sign_p=stats.binomtest(int((delta>0).sum()),int((delta!=0).sum())).pvalue,
                flag_counts=[sum(r['sources'][0]['retain_mask']) for r in ref],
                random_subset_quantiles=np.percentile(placebo,[2.5,50,97.5]).tolist(),
                random_as_close=int((placebo<=summary['flags']['ref_distance']).sum()))
    return dict(status='completed', subjects=len(rows), records=sum(len(r['sources']) for r in rows),
                datasets=list(c['subjects']), pairs=PAIRS, arms=summary, diagnostics=diag)


def replicate_summary(rows, channels, c):
    parent = ROOT/c['reference_path']
    if json.loads((parent/'summary.json').read_text())['status'] != 'completed':
        raise ValueError('Incomplete reference')
    original = json.loads((parent/'subjects.json').read_text())
    scale = np.array(c['scales'])
    rng = np.random.default_rng(c['seed'])
    if [r['subject'] for r in rows] != c['subjects']['refed']:
        raise ValueError('Incomplete REFED replication')
    groups = [rows if ds == 'refed' else [r for r in original if r['dataset']==ds]
              for ds in c['subjects']]
    for ds,group in zip(c['subjects'],groups):
        if [r['subject'] for r in group] != c['subjects'][ds]:
            raise ValueError('Reference identity mismatch')
    arms = {}
    arrays = {}
    for arm in ['baseline',*c['arms']]:
        reference = 'common_narrow' if arm in ('common_narrow','narrow_flags') else 'baseline'
        w = np.array([[r['windows'][arm if i==1 else reference] for r in group]
                      for i,group in enumerate(groups)])
        x = w[...,:3].mean(2)
        arrays[arm] = x
        d = distances(x,scale)
        arms[arm] = dict(ref_distance=score(x,scale), all_distance=d.mean(), by_pair=d.mean(1).tolist(),
                         by_feature=d[[0,3,4]].mean(0).tolist(), means=x.mean(1).tolist(),
                         ref_wave_r=np.median(w[1,...,6:],axis=(0,1)).tolist(),
                         native_band_distance=score(w[...,3:6].mean(2),scale),
                         ref_by_clip=[score(np.stack([x[0],w[1,:,i,:3],x[2],x[3]]),scale) for i in range(3)])
    def ref_score(v,x):
        y = np.sort(v,axis=-2)
        return np.mean([np.mean(abs(y-np.sort(x[i],axis=0))/scale,axis=(-1,-2))
                        for i in (0,2,3)],axis=0)
    swaps = (np.arange(2**15)[:,None,None] >> np.arange(15)[None,:,None]) & 1
    idx = rng.integers(15,size=(c['bootstrap'],15))
    residual = []
    comparisons = [('baseline','flags'),('common_narrow','narrow_flags')]
    for base,arm in comparisons:
        x, y = arrays[base],arrays[arm]
        a,b = x[1],y[1]
        delta = score(y,scale)-score(x,scale)
        null = ref_score(np.where(swaps,a,b),x)-ref_score(np.where(swaps,b,a),x)
        boot = ref_score(b[idx],x)-ref_score(a[idx],x)
        arms[arm].update(delta=delta, p=float((abs(null)>=abs(delta)-1e-12).mean()),
                         interval=np.percentile(boot,[2.5,97.5]).tolist())
        for i in (0,2,3):
            pair = np.vstack([b,x[i]])
            shuffled = pair[np.argsort(rng.random((9999,30)),axis=1)]
            value = np.mean(abs(np.sort(b,axis=0)-np.sort(x[i],axis=0))/scale)
            null_d = (abs(np.sort(shuffled[:,:15],axis=1)-np.sort(shuffled[:,15:],axis=1))
                      /scale).mean((1,2))
            residual.append(dict(arm=arm, other=i, distance=value, null_median=np.median(null_d),
                                 p=(1+int((null_d>=value).sum()))/10000))
    for (_,arm),q in zip(comparisons,holm(np.array([arms[k]['p'] for _,k in comparisons]))):
        arms[arm]['holm']=q
    for item,q in zip(residual,holm(np.array([r['p'] for r in residual]))):
        item['holm']=q
    # Exchange the published masks across participants, keeping each mask fixed over clips.
    masks = np.array([r['sources'][0]['all_flags'] for r in rows], dtype=bool)
    f = np.array(channels)
    cross = np.stack([np.nanmedian(f[:,:,m],axis=2).mean(1) for m in masks],axis=1)
    np.testing.assert_allclose(cross[np.arange(15),np.arange(15)],arrays['flags'][1])
    assignments = np.argsort(rng.random((9999,15)),axis=1)
    shuffled_d = ref_score(cross[np.arange(15),assignments],arrays['baseline'])
    sci = np.array([[[s['sci_keep'],s['sci_drop']] for s in r['sources']] for r in rows]).mean(1)
    diff = sci[:,0]-sci[:,1]
    diagnostics = dict(sci_medians=np.median(sci,axis=0).tolist(),sci_delta=np.median(diff),
                       sci_positive=int((diff>0).sum()),sci_sign_p=stats.binomtest(
                           int((diff>0).sum()),int((diff!=0).sum())).pvalue,
                       counts=masks.sum(1).tolist(), shuffled_mask_distance=np.percentile(
                           shuffled_d,[2.5,50,97.5]).tolist(),
                       shuffled_mask_p=(1+int((shuffled_d<=arms['flags']['ref_distance']).sum()))/10000)
    return dict(status='completed',subjects=len(rows),records=sum(len(r['sources']) for r in rows),
                datasets=list(c['subjects']),pairs=PAIRS,arms=arms,residual=residual,diagnostics=diagnostics)


def source_masks(layout, bits):
    sources = np.asarray(layout['sources'])
    if sources.shape != (51,) or set(sources) != set(range(1,19)) or not np.array_equal(
            np.where(sources==11)[0]+1, sorted(layout['matched'])):
        raise ValueError('Unexpected REFED source assignment')
    return {'baseline': np.ones(51,dtype=bool), 'flags': bits==1,
            'restore_T11': (bits==1)|(sources==11),
            **{f'omit_T{i}': sources!=i for i in range(1,19)}}


def measure_sources(args):
    c, _, sub, records = args
    start = time.monotonic()
    masks = source_masks(c['source'], load_refed_reservations(ROOT,sub))
    features = {k:[] for k in masks}
    contrast = []
    for r in records:
        data = load_cached_fnirs_record(ROOT,r)
        native = load_native_fnirs_record(ROOT,r,record_only=True,refed_aux=True)
        x = data['values']
        if not data['valid_mask'].all() or data['channel_names'] != native['channel_names']:
            raise ValueError('Unexpected support')
        first = len(x)//2-250
        good = variable_pairs(x,first) & (np.ptp(native['values'],axis=0)>0).all(1)
        f = np.full((51,3),np.nan)
        f[good] = window_features(x[:,good],10,first/10)[0][:,:3]
        for k,m in masks.items():
            features[k].append(np.median(f[good&m],axis=0).tolist())
        a = native['absorbance']
        valid = (np.ptp(a[...,::2],axis=0)>0).all(1)
        sci = np.full(51,np.nan)
        sci[valid] = pulse_correlation(a, native['sample_rate_hz'],valid)
        for ch,others in c['source']['matched'].items():
            idx = np.array(others)-1
            if np.isfinite(sci[ch-1]) and good[ch-1]:
                contrast.append([sci[ch-1],np.nanmedian(sci[idx]),f[ch-1,0],np.nanmedian(f[idx,0]),
                                 f[ch-1,1],np.nanmedian(f[idx,1])])
    return dict(dataset='refed', subject=sub, records=[r.record_id for r in records], windows=features,
                matched_medians=np.median(contrast,axis=0).tolist(), matched_n=len(contrast),
                seconds=time.monotonic()-start), {}


def source_summary(c,rows):
    parent = ROOT/c['parent_output']/('pilot-2' if 'reference_path' in c else 'pilot-1')
    ref = json.loads((parent/'subjects.json').read_text())
    ref = [r for r in ref if r['dataset']=='refed']
    if [r['subject'] for r in ref] != [r['subject'] for r in rows] or len(ref)!=15:
        raise ValueError('Subject mismatch')
    for k in ('baseline','flags'):
        np.testing.assert_allclose([r['windows'][k] for r in rows],
                                   np.array([r['windows'][k] for r in ref])[...,:3],atol=1e-12)
    path = ROOT/c.get('reference_path',parent)
    original = json.loads((path/'subjects.json').read_text())
    a = np.array([r['windows']['baseline'] for r in original]).reshape(4,15,3,8).mean(2)[...,:3]
    scores = {}
    for k in rows[0]['windows']:
        a[1] = np.array([r['windows'][k] for r in rows]).mean(1)
        scores[k] = score(a,np.array(c['scales']))
    z = np.array([r['matched_medians'] for r in rows])
    return dict(status='completed',subjects=len(rows),ref_distance=scores,
                matched_medians=np.median(z,axis=0).tolist(), sci_lower=int((z[:,0]<z[:,1]).sum()),
                matched_n=sum(r['matched_n'] for r in rows))


def synthetic(c):
    rng = np.random.default_rng(c['seed'])
    x = rng.normal(size=(700,5,2))
    np.testing.assert_allclose(optical_hb(x@np.array(c['extinction']).T,c['extinction']),
                               x-x.mean(0),atol=1e-12)
    for y,rate in [(x,10),(posso(x,10),7.5),(ning25(rng.normal(size=(3333,5,2))),25)]:
        f,_ = window_features(y,rate,5)
        assert np.isfinite(f).all()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage',choices=['synthetic','smoke','pilot'],required=True)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--attempt',type=int,default=1)
    parser.add_argument('--replicate',action='store_true')
    parser.add_argument('--source',action='store_true')
    args=parser.parse_args()
    c=config(args.replicate)
    if args.source:
        layout = yaml.safe_load(CONFIG.with_name('fnirs_refed_source_v1.yaml').read_text())
        source_masks(layout,np.ones(51))
        c.update(parent_output=c['output'],source=layout,experiment_id=layout['experiment_id'],
                 output=layout['output']+('/replication' if args.replicate else '/initial'))
    if args.stage=='synthetic':
        synthetic(c)
        print('synthetic and dry run passed')
        return
    out=ROOT/c['output']/f'{args.stage}-{args.attempt}'
    out.mkdir(parents=True,exist_ok=False)
    def save(name,obj):
        (out/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    save('resolved.json',dict(config=c,command=sys.argv,cwd=str(ROOT),numpy=np.__version__,
                              scipy=scipy.__version__,mne=mne.__version__))
    records=CleanPhysiologyCacheIndex(ROOT/c['root']).records
    selection = dict(c, subjects={'refed': c['subjects']['refed']},
                     records=[c['records'][1]]) if args.replicate or args.source else c
    groups=select(selection,records,args.stage=='smoke')
    for _,ds,sub,entries in groups:
        if ds=='refed':
            for v in c['videos'][1:]:
                record, = [r for r in records if r.dataset_id==ds and r.canonical_subject_id==sub
                           and r.record_id==f'video_{v}_hbo_hbr']
                entries.append(record)
    rows, random = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for row,extra in pool.map(measure_sources if args.source else measure,groups):
            rows.append(row)
            if extra:
                random.append(extra['random'])
            print(len(rows),row['dataset'],row['subject'],round(row['seconds'],2),flush=True)
            save('subjects.json',rows)
    result = dict(status='completed',subjects=len(rows))
    if args.stage=='pilot':
        if args.source:
            result = source_summary(c,rows)
        else:
            result = replicate_summary(rows,random,c) if args.replicate else summarize(rows,random,c)
    save('summary.json',result)


if __name__=='__main__':
    main()
