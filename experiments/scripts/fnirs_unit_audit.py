"""Audit concentration-length conventions. Outputs are conditional estimates, never cache inputs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import time

import numpy as np
import scipy
import yaml

from src.data.clean_physiology_cache import CleanPhysiologyCacheIndex, DEFAULT_CLEAN_CACHE_ROOT
from src.data.event_alignment import read_visual_fnirs_exclusions
from src.data.fnirs_preprocessing_audit import finish
from src.data.unified_physiology import (
    load_cached_fnirs_record, load_native_fnirs_record, load_refed_reservations,
)

ROOT = Path(__file__).resolve().parents[2]
CFG = ROOT/'experiments/configs/physiology_semantic_tokenizer/fnirs_unit_audit_v1.yaml'
VISUAL = 'visual_cognitive_motivation'


def config():
    c = yaml.safe_load(CFG.read_text())
    r = c['refed']
    if (c['experiment_id'] != 'fnirs_unit_audit_v1' or c['measurement'] != DEFAULT_CLEAN_CACHE_ROOT
            or r['fit'] != dict(subjects=[1,15],videos=[1,5,15])
            or r['replication'] != dict(subjects=[16,30],videos=[2,7,13])
            or c['visual']['subjects'] != [1,16] or c['visual']['exclude'] != 'S06_Part1'
            or r['wavelengths'] != [780,805,830] or np.shape(r['shimadzu']) != (2,3)
            or np.shape(r['omlc']) != (3,2) or c['seed'] != 20261217
            or (r['assumed_product'], c['visual']['assumed_product']) != ('mM.cm','mM.mm')
            or (c['separation_mm'], c['dpf']) != (30,6)):
        raise ValueError('Unexpected unit audit contract')
    return c


def um_factor(product, distance_mm, dpf):
    """Conditional µM per exported unit, with a common path for both wavelengths and Hb species."""
    if not np.isfinite([distance_mm,dpf]).all() or min(distance_mm,dpf) <= 0:
        raise ValueError('Invalid optical path')
    mm = {'mM.mm':1., 'mM.cm':10.}[product]
    return 1000*mm/(distance_mm*dpf)


def select(c, index, smoke):
    groups = []
    for group in ('fit','replication','visual'):
        spec = c['visual'] if group == 'visual' else c['refed'][group]
        ds = VISUAL if group == 'visual' else 'refed'
        lo,hi = spec['subjects']
        for n in range(lo, (lo if smoke else hi)+1):
            sub = f'S{n:02}' if ds == VISUAL else str(n)
            rows = [r for r in index.records if r.dataset_id==ds and r.canonical_subject_id==sub]
            if ds == VISUAL:
                rows = [r for r in rows if not r.record_id.startswith(spec['exclude'])]
                names = {r.record_id for r in rows}
                if (not rows or len(names)!=len(rows) or any(not name.endswith(('Probe1','Probe2'))
                        or name[:-1]+'1' not in names or name[:-1]+'2' not in names for name in names)):
                    raise ValueError('Visual probe pair mismatch')
            else:
                ids = [f'video_{i}_hbo_hbr' for i in spec['videos']]
                rows = [r for r in rows if r.record_id in ids]
                if sorted(r.record_id for r in rows) != sorted(ids):
                    raise ValueError('Missing or ambiguous REFED record')
            groups.append((group,sub,rows))
    if not smoke and sum(len(rs) for g,_,rs in groups if g=='visual')!=c['visual']['records']:
        raise ValueError('Incomplete Visual coverage')
    return groups


def visual_grid(r,native):
    names = [ch[:-4] for ch in native['channel_names'][::2]]
    files = [ROOT/f['path'] for f in r.manifest['source_files'] if f['path'].endswith(('_Oxy.csv','_Deoxy.csv'))]
    headers = [read_visual_fnirs_exclusions(f) for f in files]
    if (len(headers)!=2 or headers[0]['excluded_channels']!=headers[1]['excluded_channels']
            or any(n in headers[0]['excluded_channels'] for n in names)
            or native['provenance']['device_metadata']['Wave[nm]']!=['695','830']):
        raise ValueError('Visual header and selection mismatch')
    t, x, rate = native['time_s'], native['values'], native['sample_rate_hz']
    grid = np.arange(int(np.floor(t[-1]*rate))+1)/rate
    return np.column_stack([np.interp(grid,t,y) for y in x.reshape(len(t),-1).T]).reshape(len(grid),-1,2)


def gram(a, h):
    """Centered per-channel second moments [pair,5,5] in Abs780/805/830, HbO, HbR order."""
    if a.shape != h.shape[:2]+(3,) or h.ndim != 3 or h.shape[2]!=2:
        raise ValueError('Unpaired Hb / absorbance tensors')
    z = np.concatenate([a,h],axis=2)
    if not np.isfinite(z).all():
        raise ValueError('Nonfinite optical support')
    z -= z.mean(0)
    return np.einsum('tci,tcj->cij',z,z)/len(z)


def metrics(g, k):
    # Evaluate fixed 2x3 maps without fitting any intercept, gain or time shift to the comparison.
    predicted = np.einsum('ij,cjk,ik->ci',k,g[:,:3,:3],k)
    observed = np.diagonal(g[:,3:,3:],axis1=1,axis2=2)
    cross = np.einsum('ij,cji->ci',k,g[:,:3,3:])
    if np.any(observed<=0) or np.any(predicted<=0):
        raise ValueError('Flat optical or Hb channel')
    return dict(nrmse=np.sqrt(np.maximum(0,(observed+predicted-2*cross)/observed)),
                sd_ratio=np.sqrt(predicted/observed), r=cross/np.sqrt(predicted*observed))


def one_record(c,r,mask):
    ref = r.dataset_id=='refed'
    old = load_cached_fnirs_record(ROOT,r)
    native = load_native_fnirs_record(ROOT,r,record_only=ref,refed_aux=ref)
    if old['channel_names'] != native['channel_names'] or not old['provenance']['output_unit'].startswith('relative:'):
        raise ValueError('Invalid source coordinates')
    x = native['values'] if ref else visual_grid(r,native)
    keep = old['valid_mask'].all(axis=(0,2)) & mask
    flat = (np.ptp(x,axis=0)==0).any(1) | (np.ptp(old['values'],axis=0)==0).any(1)
    lost = np.array(old['channel_names'][::2])[flat & keep].tolist()
    keep &= ~flat
    if not keep.any():
        raise ValueError('No paired native support')
    x = x[:,keep]
    rate = native['sample_rate_hz']
    base = old['values'][:,keep]
    replay = finish(x,rate)
    np.testing.assert_allclose(replay,base,rtol=1e-9,atol=1e-10)
    spec = c['refed' if ref else 'visual']
    factor = um_factor(spec['assumed_product'],c['separation_mm'],c['dpf'])
    scaled = base*factor
    check = finish(x*factor,rate)
    np.testing.assert_allclose(check,scaled,rtol=1e-7,atol=1e-8)
    standardized = lambda a:(a-a.mean(0))/a.std(0)
    delta = np.max(np.abs(standardized(scaled)-standardized(base)))
    ratio = lambda a:a[...,0].std(0)/a[...,1].std(0)
    row = dict(join=r.join_key,record=r.record_id,channels=np.array(old['channel_names'][::2])[keep].tolist(),
               flat=lost,native_rate=rate,samples=len(base),unit=old['provenance']['output_unit'],
               sd_native_units=np.median(base.std(0),axis=0).tolist(),
               sd_conditional_um=np.median(scaled.std(0),axis=0).tolist(),
               max_replay_error=float(np.max(abs(base-replay))),
               max_order_error_um=float(np.max(abs(scaled-check))),
               max_roundtrip_error=float(np.max(abs(scaled/factor-base))),
               max_waveform_error_sd=float(delta),
               max_ratio_rel_error=float(np.max(abs(ratio(scaled)/ratio(base)-1))))
    if not ref:
        return row, None
    if list(native['absorbance_nm']) != spec['wavelengths'] or len(keep)!=51:
        raise ValueError('REFED wavelength or channel mismatch')
    a = native['absorbance'][:,keep]
    # Same linear filter and resampling for all three Abs streams.
    from src.data.homer2_preprocessing import bandpass_fnirs
    from src.data.unified_physiology import preprocess_fnirs_record
    a10, state = bandpass_fnirs(a.reshape(len(a),-1),sample_rate_hz=rate)
    if state['status']!='applied':
        raise ValueError(state)
    a10 = preprocess_fnirs_record(a10,sample_rate_hz=rate,native_contract={},
                                 output_coordinate='measurement')[0].reshape(len(base),-1,3)
    return row, (gram(a,x),gram(a10,base))


def measure(args):
    c,group,sub,records = args
    start = time.monotonic()
    mask = load_refed_reservations(ROOT,sub)==1 if group!='visual' else True
    results = [one_record(c,r,mask) for r in records]
    return (dict(group=group,subject=sub,records=[x[0] for x in results],seconds=time.monotonic()-start),
            [x[1] for x in results])


def matrices(c, fit):
    k = np.array(c['refed']['shimadzu'])
    return dict(shimadzu_cm=k, shimadzu_mm=k*10, shimadzu_natural_log=k/np.log(10),
                already_mM=k/18, already_uM=k*(1000/18),
                omlc_cm=np.linalg.pinv(np.array(c['refed']['omlc'])/1000),
                empirical=fit)


def typical_map(rows,moments):
    matrices_fit = []
    for row,ms in zip(rows,moments,strict=True):
        if row['group']!='fit':
            continue
        maps = []
        for g,_ in ms:
            a=g[:,:3,:3]
            ok=np.linalg.matrix_rank(a)==3
            maps.append(np.median(np.linalg.solve(a[ok],g[ok,:3,3:]),axis=0))
        matrices_fit.append(np.median(maps,axis=0))
    return np.median(matrices_fit,axis=0).T


def analyze(c, rows, moments):
    train = [np.mean([pair[0].mean(0) for pair in ms],axis=0)
             for row,ms in zip(rows,moments) if row['group']=='fit']
    pooled = np.mean(train,axis=0)
    fit = np.linalg.solve(pooled[:3,:3],pooled[:3,3:]).T
    arms = matrices(c,fit)
    arms['typical_fit'] = typical_map(rows,moments)
    names = ['native','filtered']
    for row,ms in zip(rows,moments,strict=True):
        if row['group']=='visual':
            continue
        for rec,pair in zip(row['records'],ms,strict=True):
            rec['channel_audit'] = {arm:metrics(pair[0],arms[arm])['nrmse'].tolist()
                                    for arm in ('shimadzu_cm','typical_fit')}
            for name,g in zip(names,pair):
                rec[name] = {arm:{key:np.median(value,axis=0).tolist()
                                   for key,value in metrics(g,k).items()} for arm,k in arms.items()}
    summaries = {}
    for group in dict.fromkeys(row['group'] for row in rows):
        subjects = [u for u in rows if u['group']==group]
        records = [r for u in subjects for r in u['records']]
        def aggregate(fn):
            return np.array([np.median([fn(r) for r in u['records']],axis=0) for u in subjects])
        sd = aggregate(lambda r:r['sd_native_units'])
        spec = c['visual' if group=='visual' else 'refed']
        um = aggregate(lambda r:r['sd_conditional_um'])
        entry = dict(subjects=len(subjects),records=len(records),pairs=sum(len(r['channels']) for r in records),
                     flat=sum(len(r['flat']) for r in records),product=spec['assumed_product'],
                     sd_median=np.median(sd,0).tolist(),sd_um_quartiles=np.percentile(um,[25,50,75],axis=0).tolist(),
                     sensitivity=[dict(dpf=f,mm=d,product=unit,factor=um_factor(unit,d,f),
                                sd_um=(np.median(sd,0)*um_factor(unit,d,f)).tolist())
                                for d in c['sensitivity_mm'] for f in c['sensitivity_dpf']
                                for unit in ['mM.cm','mM.mm']])
        if group!='visual':
            for name in names:
                entry[name] = {}
                for arm in arms:
                    entry[name][arm] = {key:np.median(aggregate(lambda r:r[name][arm][key]),axis=0).tolist()
                                       for key in ['nrmse','sd_ratio','r']}
                    entry[name][arm]['nrmse_p90'] = np.percentile(
                        aggregate(lambda r:r[name][arm]['nrmse']),90,axis=0).tolist()
        summaries[group]=entry
    checks={key:max(r[key] for u in rows for r in u['records']) for key in rows[0]['records'][0] if key.startswith('max_')}
    return dict(status='completed',groups=summaries,matrices={k:x.tolist() for k,x in arms.items()},
                gram_condition=float(np.linalg.cond(pooled[:3,:3])),checks=checks)


def source_maps(train, layout):
    """Estimate each matrix on training records only, including leave-one-position-out checks."""
    maps = {}
    for channel,(source,detector) in layout.items():
        masks = dict(source=[key for key in train if layout[key][0]==source],
                     detector=[key for key in train if layout[key][1]==detector],
                     other_same_source=[key for key in train if key!=channel and layout[key][0]==source])
        for arm,keys in masks.items():
            if keys:
                g = np.mean([train[key] for key in keys],axis=0)
                maps[arm,channel] = np.linalg.solve(g[:3,:3],g[:3,3:]).T
    return maps


def source_diagnostic(c, rows, moments):
    from src.data.channel_geometry import records_from_refed_coordinates
    from src.data.registry import REGISTERED_DATASETS
    path = ROOT/REGISTERED_DATASETS['refed'].default_root/'fNIRS_coordinates.csv'
    layout = {r.channel_name+'_HbO':(r.source_index,r.detector_index)
              for r in records_from_refed_coordinates(path)}
    train = {}
    for u,ms in zip(rows,moments,strict=True):
        if u['group']=='fit':
            for rec,(g,_) in zip(u['records'],ms,strict=True):
                for key,cov in zip(rec['channels'],g,strict=True):
                    train.setdefault(key,[]).append(cov)
    maps = source_maps({key:np.mean(gs,axis=0) for key,gs in train.items()},layout)
    coefficients = {str(layout[ch][0]):k for (arm,ch),k in maps.items() if arm=='source'}
    nominal = np.array(c['sources_stage']['nominal'])
    scales = {t:(np.linalg.pinv(k)/nominal).tolist() for t,k in coefficients.items()}
    summary = {}
    for arm in ['source','detector','other_same_source']:
        coverage, errors, raw = 0, [], []
        for u,ms in zip(rows,moments,strict=True):
            if u['group']!='replication':
                continue
            per_record = []
            for rec,pair in zip(u['records'],ms,strict=True):
                scores = []
                for idx,key in enumerate(rec['channels']):
                    if (arm,key) in maps:
                        k=maps[arm,key]
                        scores.append([metrics(g[idx:idx+1],k)['nrmse'][0] for g in pair])
                if not scores:
                    raise ValueError('No source-audit scores')
                coverage += len(scores)
                raw.extend(scores)
                per_record.append(np.median(scores,0))
            u[arm] = np.median(per_record,0).tolist()
            errors.append(u[arm])
        summary[arm] = dict(pairs=coverage,native_and_band_median=np.median(errors,0).tolist(),
                            pair_percentiles_50_90_99=np.percentile(raw,[50,90,99],axis=0).tolist())
    return dict(maps={t:k.tolist() for t,k in coefficients.items()},
                implied_extinction_ratio=scales,replication=summary)


def synthetic(c):
    rng = np.random.default_rng(c['seed'])
    a = rng.normal(size=(300,5,3))
    k = np.array(c['refed']['shimadzu'])
    h = a@k.T + 7
    g = gram(a,h)
    assert metrics(g,k)['nrmse'].max() < 1e-6
    np.testing.assert_allclose(metrics(g,k*10)['nrmse'],9)
    np.testing.assert_allclose(um_factor('mM.mm',30,6)*10,um_factor('mM.cm',30,6))


def census_config():
    c = yaml.safe_load(CFG.with_name('fnirs_sd_census_v1.yaml').read_text())
    if (c['measurement'] != DEFAULT_CLEAN_CACHE_ROOT or c['seed'] != 20261217
            or c['exclude'] != 'S06_Part1' or c['expected'] != {
                'eeg_fnirs_single_trial':[29,174], 'refed':[32,480],
                VISUAL:[16,54], 'simultaneous_eeg_nirs':[26,78]}):
        raise ValueError('Unexpected Hb inventory contract')
    return c


def hb_summary(x):
    if x.ndim!=3 or x.shape[2]!=2 or not np.isfinite(x).all():
        raise ValueError('Expected finite paired [samples, channels, 2]')
    keep = (np.ptp(x,axis=0)>0).all(1)
    if not keep.any():
        raise ValueError('No nonconstant pairs')
    y = x[:,keep]
    y = y-y.mean(0)
    sd = np.sqrt(np.mean(y*y,0))
    r = (y[...,0]*y[...,1]).mean(0)/sd.prod(1)
    return dict(n=int(keep.sum()), flat_indices=np.flatnonzero(~keep).tolist(),
                values=np.median(np.column_stack([sd,sd[:,1]/sd[:,0],r]),axis=0).tolist())


def census_subject(job):
    ds,sub,records,pilot,units = job
    selected = load_refed_reservations(ROOT,sub)==1 if ds=='refed' else True
    start = time.monotonic()
    rows=[]
    for rec in records:
        data=load_cached_fnirs_record(ROOT,rec)
        ok=data['valid_mask'].all(axis=(0,2))
        unrecorded=int((~ok).sum())
        flat=[]
        if ds=='refed':
            # A constant nonzero input may leave a roundoff residual after the IIR.
            # The subject's 15 requested video variables share one MAT file.
            native=load_native_fnirs_record(ROOT,rec)
            if native['channel_names']!=data['channel_names']:
                raise ValueError('REFED native/cache order mismatch')
            variable=(np.ptp(native['values'],axis=0)>0).all(1)
            flat=np.array(data['channel_names'][::2])[ok & selected & ~variable].tolist()
            ok &= variable
        x=data['values'][:,ok]
        unit=data['provenance']['output_unit']
        row=dict(record=rec.record_id,join=rec.join_key,samples=len(x),unit=unit,
                 available=int(ok.sum()),unsupported=unrecorded,native_flat=flat)
        if ds=='eeg_fnirs_single_trial':
            meta=rec.manifest['homer2_aligned_contract']['quality']['modified_beer_lambert']
            if (unit!='relative_Hb_repo_approximation' or meta['wavelengths_nm']!=[760.,850.]
                    or meta['od_log_base']!='e'):
                raise ValueError(meta)
            # The time filter is identical on both Hb species. Change linear basis on
            # supported pairs only. Verify against the prior native intensity replay.
            od_filtered = x @ np.linalg.inv(np.asarray(meta['transform'])).T
            x = od_filtered @ pilot.T
            alternate = (od_filtered * (6/np.array([7.15,5.98]))) @ pilot.T
            row['sensitivity']=hb_summary(alternate)
        elif ds=='simultaneous_eeg_nirs':
            if unit!='uM':
                raise ValueError(unit)
        else:
            if unit!='relative:'+ds:
                raise ValueError(unit)
            spec=units['refed' if ds=='refed' else 'visual']
            x=x*um_factor(spec['assumed_product'],units['separation_mm'],units['dpf'])
            if ds=='refed':
                if [f'CH{i}_HbO' for i in range(1,52)]!=data['channel_names'][::2]:
                    raise ValueError('REFED pair order')
                row['sensitivity']=hb_summary(x)
                x=x[:,selected[ok]]
        first=(len(x)-500)//2
        if first<0:
            raise ValueError(rec.join_key)
        row['full']=hb_summary(x)
        row['center']=hb_summary(x[first:first+500])
        row['channels']=np.array(data['channel_names'][::2])[ok & selected].tolist()
        rows.append(row)
    fields=['full','center']+(['sensitivity'] if 'sensitivity' in rows[0] else [])
    return dict(dataset=ds,subject=sub,records=rows,seconds=time.monotonic()-start,
                **{k:np.median([r[k]['values'] for r in rows],axis=0).tolist() for k in fields})


def census_results(c,rows):
    # Check the previous two raw replay experiments on their exact original support.
    lookup={(u['dataset'],u['subject'],r['record']):r for u in rows for r in u['records']}
    errors=[]
    for u in json.loads((ROOT/c['pilot']/'subjects.json').read_text()):
        if u['dataset'] not in ('eeg_fnirs_single_trial','simultaneous_eeg_nirs'):
            continue
        key=(u['dataset'],u['subject'],u['records'][0]['record'])
        if key in lookup:
            check=u.get('mbll_only',u['baseline'])[3:5]
            errors.append(max(abs(np.array(lookup[key]['center']['values'][:2])-check)))
    for u in json.loads((ROOT/c['units']/'subjects.json').read_text()):
        for r in u['records']:
            key=(VISUAL if u['group']=='visual' else 'refed',u['subject'],r['record'])
            if key in lookup:
                errors.append(max(abs(np.array(lookup[key]['full']['values'][:2])-r['sd_conditional_um'])))
    if not errors or max(errors)>1e-7 or (len(rows)==103 and len(errors)!=160):
        raise ValueError(('Prior raw replay disagreement',len(errors),max(errors,default=None)))
    rng=np.random.default_rng(c['seed'])
    results={}
    draws={}
    for ds in c['expected']:
        subjects=[u for u in rows if u['dataset']==ds]
        records=[r for u in subjects for r in u['records']]
        fields=['full','center']+(['sensitivity'] if 'sensitivity' in subjects[0] else [])
        results[ds]=dict(subjects=len(subjects),records=len(records),
            pairs=sum(r['full']['n'] for r in records),
            flat=sum(len(r['full']['flat_indices'])+len(r['native_flat']) for r in records),
            duration_s=np.percentile([r['samples']/10 for r in records],[0,50,100]).tolist(),
            **{k:np.percentile([u[k] for u in subjects],[25,50,75],axis=0).tolist() for k in fields})
        x=np.array([u['full'][1] for u in subjects])
        draws[ds]=np.median(rng.choice(x,(c['bootstrap'],len(x))),axis=1)
    return dict(status='completed',columns=['SD_HbO_uM','SD_HbR_uM','SD_HbR_over_SD_HbO','r'],
                quantiles=[25,50,75],datasets=results,verified_rows=len(errors),
                max_sd_difference_uM=float(max(errors)),
                refed_minus_other_hbr_interval={ds:np.percentile(draws['refed']-v,[2.5,97.5]).tolist()
                                              for ds,v in draws.items() if ds!='refed'})


def census(args):
    c=census_config()
    out=ROOT/c['output']/f'{args.stage}-{args.attempt}'
    out.mkdir(parents=True,exist_ok=False)
    pilot,units=[json.loads((ROOT/c[k]/'resolved.json').read_text())['config'] for k in ('pilot','units')]
    if (pilot['experiment_id']!='fnirs_preprocessing_pilot_v1' or units['experiment_id']!='fnirs_unit_audit_v1'
            or units['measurement']!=c['measurement']):
        raise ValueError('Incorrect conversion version')
    from src.data.homer2_preprocessing import modified_beer_lambert
    _,meta=modified_beer_lambert(np.zeros((10,1,2)),wavelengths_nm=(760,850),
        source_detector_distance_cm=pilot['distance_cm'],partial_pathlength_factor=pilot['ppf'],
        extinction_coefficients=np.array(pilot['extinction']),extinction_unit='1/(M cm)',
        coefficient_source=pilot['source'],coefficient_log_base='10')
    def save(file,obj):
        (out/file).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    save('resolved.json',dict(config=c,mbll=meta,units=units,command=sys.argv,cwd=str(ROOT),
                              numpy=np.__version__,scipy=scipy.__version__))
    records=CleanPhysiologyCacheIndex(ROOT/c['measurement']).records
    jobs=[]
    for ds,expected in c['expected'].items():
        by_subject={}
        for r in records:
            if r.dataset_id==ds and not (ds==VISUAL and r.record_id.startswith(c['exclude'])):
                by_subject.setdefault(r.canonical_subject_id,[]).append(r)
        if [len(by_subject),sum(map(len,by_subject.values()))]!=expected:
            raise ValueError((ds,len(by_subject),sum(map(len,by_subject.values()))))
        for sub,rs in sorted(by_subject.items()):
            if len({r.record_id for r in rs})!=len(rs):
                raise ValueError('Duplicate records')
            jobs.append((ds,sub,rs,np.array(meta['transform']),units))
            if args.stage=='census-smoke':
                break
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(census_subject,jobs):
            print(row['dataset'],row['subject'],len(row['records']),round(row['seconds'],3),flush=True)
            rows.append(row)
    save('subjects.json',rows)
    save('summary.json',census_results(c,rows))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage',choices=['synthetic','smoke','audit','sources','census-smoke','census'],required=True)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--attempt',type=int,default=1)
    args=parser.parse_args()
    if args.stage in ('census','census-smoke'):
        return census(args)
    c=config()
    if args.stage=='synthetic':
        census_config()
        assert hb_summary(np.arange(1000.).reshape(500,1,2))['n']==1
        synthetic(c)
        print('Synthetic and dry run passed')
        return
    out = ROOT/c['output']/f'{args.stage}-{args.attempt}'
    out.mkdir(parents=True,exist_ok=False)
    def save(file,obj):
        (out/file).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    save('resolved.json',dict(config=c,command=sys.argv,cwd=str(ROOT),numpy=np.__version__,scipy=scipy.__version__))
    jobs=select(c,CleanPhysiologyCacheIndex(ROOT/c['measurement']),args.stage=='smoke')
    if args.stage=='sources':
        jobs=[job for job in jobs if job[0]!='visual']
    rows,moments=[],[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for row,m in pool.map(measure,[(c,*j) for j in jobs]):
            print(row['group'],row['subject'],len(row['records']),round(row['seconds'],2),flush=True)
            rows.append(row)
            moments.append(m)
    summary=analyze(c,rows,moments)
    if args.stage=='sources':
        summary['source_diagnostic']=source_diagnostic(c,rows,moments)
    save('subjects.json',rows)
    save('summary.json',summary)


if __name__=='__main__':
    main()
