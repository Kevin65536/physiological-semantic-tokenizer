"""Offline migration of the registered public Hb inventory, with immutable parents."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from datetime import datetime
import fcntl
import json
from pathlib import Path
import resource
import time

import numpy as np

from .clean_physiology_cache import (
    CleanCacheRecord, CleanPhysiologyCacheIndex, UM_ALIGNMENT_SCHEMA, UM_CACHE_VERSION,
    require_measurement_producer,
)
from .downstream_input_cache import (
    SCHEMA_V2, SCHEMA_V3, VISUAL, _link, _migration_directory, _migration_sidecars,
    _save_array, record_signature, write_json,
)
from .fnirs_preprocessing_audit import finish
from .homer2_preprocessing import modified_beer_lambert
from .unified_physiology import (
    load_cached_fnirs_record, load_native_fnirs_record, load_refed_reservations,
)

SINGLE = 'eeg_fnirs_single_trial'
SIM = 'simultaneous_eeg_nirs'
EXCLUDED = 'visual_cognitive_motivation|S06|S06_Part1_Probe1'


def _read(path):
    return json.loads(path.read_text())


def _record(m):
    return CleanCacheRecord(**{k: m[k] for k in CleanCacheRecord.__annotations__
                               if k not in ('manifest', 'npz_path')},
                            npz_path=Path(m['record_npz']), manifest=m)


def _optical(intensity, rate, spec):
    if not (np.isfinite(intensity) & (intensity > 0)).all():
        raise ValueError('Invalid optical intensity on an admitted pair')
    od = -np.log(intensity / np.median(intensity, axis=0))
    hb, meta = modified_beer_lambert(
        od, wavelengths_nm=(760., 850.), source_detector_distance_cm=spec['distance_cm'],
        partial_pathlength_factor=spec['dpf'], extinction_coefficients=spec['extinction'],
        extinction_unit='1/(M cm)', coefficient_source=spec['source'], coefficient_log_base='10')
    meta.update(reference='full_record_positive_median', unit_status='conditional_pathlength')
    return finish(hb, rate), meta


def _convert(root, spec, old, reservations):
    rec = _record(old)
    ds = rec.dataset_id
    m = deepcopy(old)
    state = m['measurement']['fnirs_preprocessing_state']
    quality = m['homer2_aligned_contract']['quality']
    names = m['measurement']['fnirs_channel_names'][::2]
    x = np.zeros(m['array_shapes']['fnirs'], dtype=np.float64).reshape(-1, len(names), 2)
    valid = np.zeros(len(names), bool)
    if rec.join_key != EXCLUDED:
        data = load_cached_fnirs_record(root, rec)
        valid = data['valid_mask'].all(axis=(0, 2))
    reasons = dict(unsupported=np.array(names)[~valid].tolist())
    if rec.join_key == EXCLUDED:
        reasons['record'] = 'excluded_S06_Part1_no_usable_measurement'
    if ds == SINGLE:
        previous = quality['modified_beer_lambert']
        if (state['canonical_unit'] != 'relative_Hb_repo_approximation'
                or previous['wavelengths_nm'] != [760., 850.] or previous['od_log_base'] != 'e'):
            raise ValueError('Unexpected optical parent')
        native = load_native_fnirs_record(root, rec)
        x[:, valid], meta = _optical(native['optical_intensity'][:, valid], native['sample_rate_hz'], spec)
        # Independent replay through the original filter and an exact linear change of basis.
        replay = data['values'][:, valid] @ np.linalg.inv(previous['transform']).T @ np.array(meta['transform']).T
        np.testing.assert_allclose(x[:, valid], replay, atol=1e-7, rtol=1e-7)
        quality['modified_beer_lambert'] = meta
    elif ds == SIM:
        meta = state['native_contract']
        if (state['canonical_unit'], meta['native_unit'], meta['factor']) != ('uM', 'mmol/L', 1000):
            raise ValueError('Unexpected simultaneous units')
        x[:, valid] = data['values'][:, valid]
    else:
        if ds not in ('refed', VISUAL) or state['canonical_unit'] != 'relative:' + ds:
            raise ValueError('Unscaled published Hb required')
        if ds == 'refed':
            if names != [f'CH{i}_HbO' for i in range(1, 52)]:
                raise ValueError('REFED reservation order')
            native = load_native_fnirs_record(root, rec)['values']
            variable = (np.ptp(native, axis=0) > 0).all(1)
            reasons.update(reservation_zero=np.array(names)[~reservations].tolist(),
                           native_flat=np.array(names)[valid & reservations & ~variable].tolist())
            valid &= reservations & variable
            m['fnirs_selection'] = dict(schema='refed_reservations_v1', source='fNIRS_reservations.csv',
                                        sub_id=rec.canonical_subject_id, reservations=reservations.astype(int).tolist())
        elif rec.join_key != EXCLUDED:
            native = load_native_fnirs_record(root, rec)['values']
            if not (np.ptp(native[:, valid], axis=0) > 0).all():
                raise ValueError('Invalid native Visual support')
        length = spec['distance_cm'] * spec['dpf'] * (10 if ds == VISUAL else 1)
        meta = dict(state['native_contract'], factor=1000 / length, inverse_factor=length / 1000,
                    output_unit='uM', measurement_group='concentration_change:uM',
                    source_detector_distance_cm=spec['distance_cm'], partial_pathlength_factor=spec['dpf'],
                    assumed_product='mM.mm' if ds == VISUAL else 'mM.cm',
                    unit_status='inferred' if ds == VISUAL else 'conditional',
                    evidence='ETG-7100 nominal layout' if ds == VISUAL else 'LABNIRS absorbance audit')
        if valid.any():
            x[:, valid] = data['values'][:, valid] * meta['factor']
        quality['unit_conversion'] = meta
    state.update(canonical_unit='uM', native_contract=meta, paired_exclusions=reasons)
    alignment = m['homer2_aligned_contract']['alignment_state']
    alignment.update(schema=UM_ALIGNMENT_SCHEMA, output_shape=m['array_shapes']['fnirs'])
    quality['output_channel_std_median'] = float(np.median(x[:, valid].std(0))) if valid.any() else None
    m.update(measurement_cache_version=UM_CACHE_VERSION, processing_schema=UM_ALIGNMENT_SCHEMA,
             created_at=datetime.now().astimezone().isoformat(), source_cache_record=old['record_npz'])
    return m, x.reshape(len(x), -1), valid.repeat(2)


def _provenance(source, low=None):
    eeg_parent = source['record_npz']
    hb_parent = str(low) if low is not None else eeg_parent
    scope = 'continuous_record_10Hz_delta_Hb_uM_no_subject_scaling'
    if low is not None:
        scope = 'native_EEG_1_45Hz_200Hz_and_' + scope
    return dict(preprocessing_scope=scope, migration_source=dict(measurement=hb_parent, EEG=eeg_parent))


def _store(directory, manifest, parent, hb):
    directory.mkdir(parents=True, exist_ok=True)
    manifest.update(record_npz=str(directory))
    for key, relative in manifest['arrays'].items():
        dest = directory / relative
        if key in hb:
            value = hb[key]
            if dest.exists():
                np.testing.assert_array_equal(np.load(dest, allow_pickle=False), value)
            else:
                _save_array(dest, value)
        else:
            _link(Path(parent['record_npz']) / parent['arrays'][key], dest)
    require_measurement_producer(manifest)
    write_json(directory / 'record.json', manifest)


def _subject(payload):
    root, cfg, records, verify = payload
    start = time.monotonic()
    ds, sub = records[0][0]['join_key'].split('|')[:2]
    reserved = load_refed_reservations(root, sub) == 1 if ds == 'refed' else None
    rows = []
    seen = set()
    for old, parent, expected in records:
        low = _migration_directory(root / cfg['output_measurement'], old)
        out = _migration_directory(root / cfg['output_cache'], old)
        key = old['join_key']
        for source in (old, parent):
            require_measurement_producer(source)
        if (parent['downstream_input_schema'] != SCHEMA_V2 or old['measurement_cache_version'] != 'physiology_semantic_clean_v6'
                or old['measurement']['fnirs_channel_names'] != parent['measurement']['fnirs_channel_names']
                or old['array_shapes']['fnirs'] != parent['array_shapes']['fnirs']):
            raise ValueError(key)
        m, values, mask = _convert(root, cfg['fnirs'], old, reserved)
        hb = dict(fnirs=values, fnirs_supported_channels=mask)
        if not verify and (not (low / 'record.json').exists() or
                           _read(low / 'record.json').get('migration_source') != _provenance(old)['migration_source']):
            m.update(_provenance(old))
            if (low / 'record.json').exists():
                m['created_at'] = _read(low / 'record.json')['created_at']
            _store(low, m, old, {} if ds == SIM else hb)
        lower = _read(low / 'record.json')
        if not verify and (not (out / 'record.json').exists() or
                           _read(out / 'record.json').get('migration_source') != _provenance(parent, low)['migration_source']):
            upper = deepcopy(parent)
            upper.pop('fnirs_normalization', None)
            upper.update(_provenance(parent, low))
            for k in ('processing_schema', 'measurement_cache_version', 'homer2_aligned_contract', 'created_at', 'fnirs_selection'):
                if k in lower:
                    upper[k] = lower[k]
            upper['measurement']['fnirs_preprocessing_state'] = lower['measurement']['fnirs_preprocessing_state']
            upper.update(downstream_input_schema=SCHEMA_V3, source_cache_record=str(low),
                         Hb_reuse=dict(source_record=key, operation='unchanged_uM_link'))
            # EEG and all EEG masks have distinct measurement and downstream parents.
            mixed = dict(parent, arrays={**parent['arrays'], **{k: str(low / lower['arrays'][k]) for k in hb}})
            _store(out, upper, mixed, {})
        upper = _read(out / 'record.json')
        for dest, source, directory in [(lower, old, low), (upper, parent, out)]:
            require_measurement_producer(dest)
            expected_source = _provenance(source, low if directory == out else None)
            if (any(dest.get(k) != v for k, v in expected_source.items())
                    or dest['measurement']['fnirs_channel_names'] != m['measurement']['fnirs_channel_names']
                    or dest.get('fnirs_selection') != m.get('fnirs_selection')
                    or dest['join_key'] != key or dest['record_npz'] != str(directory)
                    or dest['measurement']['fnirs_preprocessing_state'] != m['measurement']['fnirs_preprocessing_state']
                    or dest['array_shapes'] != source['array_shapes'] or dest['source_files'] != source['source_files']):
                raise ValueError(key)
            for k, name in dest['arrays'].items():
                if k in hb and directory == low and ds != SIM:
                    continue
                original = lower if k in hb and directory == out else source
                if not (directory / name).samefile(Path(original['record_npz']) / original['arrays'][k]):
                    raise ValueError((key, k))
        arrays = CleanPhysiologyCacheIndex.load_record_arrays(_record(lower), hb.keys())
        for k in hb:
            np.testing.assert_array_equal(arrays[k], hb[k], strict=True)
        supported = mask[::2]
        sd = np.median(values[:, mask].reshape(len(values), -1, 2).std(0), 0) if mask.any() else None
        if expected:
            names = np.array(m['measurement']['fnirs_channel_names'][::2])[supported].tolist()
            if ds == 'refed':
                seen.update(n[:-4] for n in names)
            if names != expected['channels'] or len(values) != expected['samples']:
                raise ValueError('Census support mismatch ' + key)
            np.testing.assert_allclose(sd, expected['full']['values'][:2], atol=1e-7, rtol=1e-7)
        elif mask.any() or key != EXCLUDED:
            raise ValueError(key)
        rows.append(dict(join=key, pairs=int(supported.sum()), sd=sd))
    return dict(dataset=ds, subject=sub, records=rows, refed_positions=sorted(seen), seconds=time.monotonic()-start,
                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)


def migrate(root, cfg, stage, workers):
    low, out = (root / cfg[k] for k in ('output_measurement', 'output_cache'))
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'controller.lock').open('a+') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        started = time.monotonic()
        measurements, downstream = (_read(root / cfg[k] / 'cache_manifest.json')
                                    for k in ('source_measurement', 'source_downstream'))
        for m in (measurements, downstream):
            require_measurement_producer(m)
            if m['execution'] != 'completed' or m['motion_method'] != 'none':
                raise ValueError('Expected complete uncorrected parent')
        census = {r['join']: r for s in _read(root / cfg['census']) for r in s['records']}
        parents = {r['join_key']: r for r in downstream['records']}
        if (set(parents) != set(census) | {EXCLUDED}
                or set(parents) != {r['join_key'] for r in measurements['records']}
                or len(parents) != len(measurements['records']) or len(parents) != len(downstream['records'])):
            raise ValueError('Expected exact public inventory')
        plan = dict(configuration=cfg, keys=sorted(parents))
        path = out / 'migration_plan.json'
        if path.exists() and _read(path) != plan:
            raise ValueError('Changed migration contract')
        if not path.exists():
            if stage == 'verify':
                raise ValueError('Missing migration plan')
            write_json(path, plan)
        if stage == 'plan':
            return dict(stage=stage, records=len(parents), signal_reads=0)
        jobs = defaultdict(list)
        for m in measurements['records']:
            ds, sub, _ = m['join_key'].split('|')
            if stage != 'pilot' or sub in cfg['pilot'][ds]:
                jobs[ds, sub].append((m, parents[m['join_key']], census.get(m['join_key'])))
        if stage == 'pilot' and len(jobs) != sum(map(len, cfg['pilot'].values())):
            raise ValueError('Missing pilot subject')
        results = []
        print(f'{stage}: {len(jobs)} subjects, {workers} workers', flush=True)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            tasks = ((root, cfg, group, stage == 'verify') for group in jobs.values())
            for result in pool.map(_subject, tasks):
                results.append(result)
                print(f"{len(results)}/{len(jobs)} {result['dataset']} {result['subject']} "
                      f"{result['seconds']:.2f}s {result['peak_rss_mib']:.0f} MiB", flush=True)
        counts = Counter()
        pairs = Counter()
        for s in results:
            counts[s['dataset']] += len(s['records'])
            pairs[s['dataset']] += sum(r['pairs'] for r in s['records'])
        summary = dict(stage=stage, workers=workers, records=counts, pairs=pairs,
                       seconds=time.monotonic()-started, worker_peak_mib=max(s['peak_rss_mib'] for s in results))
        if stage != 'pilot':
            summary.update(_finalize(root, cfg, measurements, downstream, low, out, stage))
        summary.update(status='passed', seconds=time.monotonic()-started)
        if stage != 'pilot':
            from .downstream_input_cache import verify_um_windows
            summary.update(verify_um_windows(out))
            summary['refed_contributing_subjects'] = {
                f'CH{i}': sum(f'CH{i}' in r['refed_positions'] for r in results) for i in range(1, 52)}
            summary['usable_records'] = sum(bool(r['pairs']) for s in results for r in s['records'])
            summary['seconds'] = time.monotonic()-started
            write_json(out / 'verification.json', summary)
            write_json(low / 'verification.json', dict(status='passed', records=counts, pairs=pairs,
                                                       verification=str(out / 'verification.json')))
        if stage != 'verify':
            write_json(out / (stage + '_subjects.json'), results)
            write_json(out / (stage + '.json'), summary)
        return summary


def _scales(moments):
    """Equal records within subject, equal training subjects, one scale per Hb pair."""
    subjects, positions = defaultdict(list), defaultdict(list)
    for (ds, pos, subject, _), (n, total, square) in moments.items():
        subjects[ds, pos, subject].append(np.stack([total/n, square/n]))
    for (ds, pos, _), rows in subjects.items():
        positions[ds, pos].append(np.mean(rows, axis=0))
    result = defaultdict(dict)
    for (ds, pos), rows in positions.items():
        mean, second = np.mean(rows, axis=0)
        variance = np.maximum(second - mean**2, 0.)
        scale = np.sqrt(max(variance.mean(), second.mean()*1e-12, 1e-24))
        result[ds][pos] = dict(scale=float(scale), training_subjects=len(rows))
    return dict(result)


def _qc(root, cfg, plan, lower):
    from .window_exclusions import eeg_markers, filter_synchronized_samples
    spec = cfg['qc']
    grid = _read(root / spec['grid'])
    if grid['allowed_splits'] != spec['split'] or spec['split'] != ['train', 'validation']:
        raise ValueError('Only public training and validation QC allowed')
    entries = {e['join_key']: e for e in plan['records']}
    native = {key: e['native_group'].split('|')[2] for key, e in entries.items()}
    groups = defaultdict(list)
    for w in grid['windows']:
        if not w['score_starts_s']:
            continue
        m = w['metadata']
        src = m['source']
        for member in src['members']:
            key = member['record_key'].replace('/', '|')
            e = entries[key]
            if (e['split'] not in spec['split'] or e['split'] != m['split'] or e['split'] != src['split']
                    or e['dataset'] != m['dataset'] or e['subject'] != m['subject']
                    or native[key] != src['native_record'] or member['window']['reference_seconds'] != 5):
                raise ValueError('QC grid identity mismatch ' + key)
            groups[key].append((member['window'], w['score_starts_s'], src['start_sample']))
    moments = defaultdict(lambda: np.zeros((3, 2)))
    cuts = []
    for key, rows in groups.items():
        ds, subject, record = key.split('|')
        split = entries[key]['split']
        data = load_cached_fnirs_record(root, _record(lower[key]))
        valid = data['valid_mask'].all(axis=(0, 2))
        prefix = record.split('_')[-1] + ':' if ds == VISUAL else ''
        names = [prefix + n[:-4] for n, keep in zip(data['channel_names'][::2], valid) if keep]
        x = data['values'][:, valid]
        stops = []
        for window, starts, origin in rows:
            offset = round(window['hb_start_s'] * 10)
            ref = x[offset:offset+50].mean(0)
            for t in starts:
                start = offset + 10*t
                stops.append(start)
                a = x[start:start+300]
                if a.shape != (300, len(names), 2) or not len(names) or not np.isfinite(a).all():
                    raise ValueError('Incomplete supported 30 s interval ' + key)
                cuts.append(((ds, split, subject, native[key]), names, origin+200*t, start*20,
                             a.std(0), np.ptp(a, axis=0)))
                if split == 'train':
                    centered = a - ref
                    total, square = centered.sum(0), (centered**2).sum(0)
                    for j, pos in enumerate(names):
                        bucket = moments[ds, pos, subject, record]
                        bucket[0] += len(a)
                        bucket[1] += total[j]
                        bucket[2] += square[j]
        if np.any(np.diff(sorted(stops)) < 300):
            raise ValueError('Overlapping Hb score grid ' + key)
    scales = _scales(moments)
    markers = eeg_markers()
    hits = []
    counts = Counter()
    no_scale = set()
    for identity, names, lo, native_start, sd, span in cuts:
        ds, split, _, _ = identity
        counts[split] += len(names)
        for pos, std, width in zip(names, sd, span):
            scale = scales[ds].get(pos, {}).get('scale')
            if scale is None:
                no_scale.add((ds, pos))
            if min(width) == 0:
                reason = 'constant'
            elif scale and min(std) < spec['near_flat_sd_over_training_sd'] * scale:
                reason = 'near_flat'
            else:
                continue
            markers.setdefault(identity, []).append(('hb', pos, lo, lo+6000, native_start))
            hits.append(dict(identity=identity, position=pos, reason=reason, native_start_200=native_start))
    samples = [s for s in plan['samples'] if s['split'] in spec['split']]
    kept = filter_synchronized_samples(samples, native, markers=markers)
    ids = {s['id'] for s in kept}
    excluded = [s['id'] for s in samples if s['id'] not in ids]
    if len(ids) != len(kept) or len(ids) + len(excluded) != len(samples):
        raise ValueError('Duplicate QC sample keys')
    old = filter_synchronized_samples(samples, native)
    qc = dict(schema='downstream_v3_observation_qc', unit='uM', fitting_split='train',
              configuration=spec, scales=scales, no_training_scale=sorted(no_scale),
              supported_pair_windows=counts, hb_markers=hits, development_samples=len(samples),
              previous_kept=len(old), kept=len(kept), excluded=len(excluded))
    return qc, excluded


def _finalize(root, cfg, measurements, downstream, low, out, stage):
    lower = {m['join_key']: _read(_migration_directory(low, m) / 'record.json')
             for m in measurements['records']}
    upper = [_read(_migration_directory(out, m) / 'record.json') for m in downstream['records']]
    plan = _read(root / cfg['source_downstream'] / 'input_plan.json')
    if (plan['schema'] != SCHEMA_V2 or {e['join_key'] for e in plan['records']} != set(lower)
            or any(s['join_key'] == EXCLUDED for s in plan['samples'])):
        raise ValueError('Unexpected parent plan')
    plan.update(schema=SCHEMA_V3, configuration=cfg, source_cache=str(low),
                source_downstream=str(root / cfg['source_downstream']))
    for e in plan['records']:
        e['source_signature'] = record_signature(_record(lower[e['join_key']]))
        if e['fnirs_channels'] != e['source_signature']['fnirs_channels']:
            raise ValueError('Position identity changed')
    qc, plan['qc_excluded_ids'] = _qc(root, cfg, plan, lower)
    print(f"QC: {qc['kept']} development samples, {len(qc['hb_markers'])} Hb markers", flush=True)
    for source, target in [('source_measurement', low), ('source_downstream', out)]:
        if stage != 'verify':
            _migration_sidecars(root / cfg[source], target)
        for folder in ('event_index', 'channel_geometry'):
            for path in (root / cfg[source] / folder).iterdir():
                if path.is_file() and path.read_bytes() != (target / folder / path.name).read_bytes():
                    raise ValueError('Changed sidecar ' + str(path))
    def publish(path, obj):
        from .downstream_input_cache import _plain
        if stage != 'verify' and (not path.exists() or path.name == 'cache_manifest.json'):
            write_json(path, obj)
        if _read(path) != _plain(obj):
            raise ValueError('Inconsistent migration output ' + str(path))
    publish(out / 'observation_qc.json', qc)
    publish(out / 'input_plan.json', plan)
    for target, original, rows in [(low, measurements, list(lower.values())), (out, downstream, upper)]:
        manifest = dict(original, records=rows, processing_schema=UM_ALIGNMENT_SCHEMA,
                        measurement_cache_version=UM_CACHE_VERSION, migration_contract=cfg,
                        source_cache=str(root / cfg['source_measurement'] if target == low else low))
        if target == low:
            manifest.update(output_dir=str(low), source_parameters=manifest.pop('parameters'))
        else:
            manifest.update(downstream_input_schema=SCHEMA_V3)
        require_measurement_producer(manifest)
        publish(target / 'cache_manifest.json', manifest)
    return dict(samples=len(plan['samples']), development_kept=qc['kept'],
                previous_development_kept=qc['previous_kept'], hb_markers=len(qc['hb_markers']),
                no_training_scale=qc['no_training_scale'])
