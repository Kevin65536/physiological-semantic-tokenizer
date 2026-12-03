"""Refit the two selected v3 single-level tokenizers with 128-dimensional codebooks."""
import argparse
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
import yaml

import run_single_vq_capacity as capacity
import run_single_vq_spectral_location as spectral
from run_dual_component_tokenizer import (
    _base_training_model, identity, now, owner_lock, read_json, train_base_tokenizer, write_json,
)
from score_single_vq_spectral_location import score as score_eeg, supported_ids
from src.analysis.dual_component_tokenizer import base_training_aggregate, base_training_metrics
from src.data.dual_component_tokenizer import base_tokenizer_batch, base_tokenizer_training_data
from src.utils.io import file_sha256

CONTRACT = capacity.CONTRACT.with_name('single_vq_aligned_v1.yaml')
PLAN = yaml.safe_load(CONTRACT.read_text())
ROOT = capacity.ROOT
OUT = ROOT / PLAN['run']


def protocol(path):
    if path is None or Path(path).resolve() == CONTRACT:
        return PLAN
    changes = yaml.safe_load(Path(path).read_text())
    version = changes['schema']
    keys = {'schema', 'experiment_id', 'basis', 'run', 'seed', 'guardrails'}
    if version == 'single_vq_aligned_replication_v3':
        keys.add('replay_scope')
        scope = changes['replay_scope']
        if (tuple(scope['datasets']) != capacity.DATASETS or scope['fit_splits'] != ['train']
                or scope['assessment_splits'] != ['validation'] or scope['source'] != PLAN['source']
                or any(scope[k] != PLAN['scope'][k] for k in ('train_people', 'development_people'))
                or scope['test'] != 'forbidden' or scope['protected'] != 'forbidden'
                or scope['raw_reads'] is not False or scope['teacher_refits'] is not False):
            raise ValueError('independent aligned replay requires the original public G0 partitions')
    if (set(changes) != keys
            or version not in ('single_vq_aligned_replication_v2', 'single_vq_aligned_replication_v3')
            or (ROOT / changes['basis']).resolve() != CONTRACT
            or changes['experiment_id'] == PLAN['experiment_id']
            or changes['seed'] not in capacity.PLAN['seeds']
            or changes['seed'] == PLAN['seed']):
        raise ValueError('independent aligned contract must name the original design and a different seed')
    out = (ROOT / changes['run']).resolve()
    family = ROOT / 'experiments/runs/physiology_semantic_tokenizer/four_stream_iteration'
    parts = out.relative_to(family).parts if out.is_relative_to(family) else ()
    if len(parts) != 2 and not (len(parts) == 3 and parts[1:] == ('independent_parent', 'aligned')):
        raise ValueError('independent parent must use a local four-stream run')
    if out.is_relative_to(family / '20261201_v1'):
        raise ValueError('independent parent requires a versioned output')
    limits = changes['guardrails']
    if (set(limits) != {'macro_nmse_relative_increase_max', 'component_nmse_relative_increase_max',
                        'component_correlation_drop_max', 'minimum_train_supported_development_coverage_ratio',
                        'support'}
            or any(not 0 < limits[k] <= 1 for k in limits if k != 'support')
            or limits['support'] != spectral.PLAN['support']):
        raise ValueError('incomplete aligned replication guardrails')
    return dict(PLAN, **changes)


def settings(mod, plan=PLAN):
    seed, dim, size = plan['seed'], plan['dimension'], plan[mod]['size']
    cfg = capacity.resolved(mod, dim, seed)
    cfg['experiment_id'] = plan['experiment_id']
    if (dim != 128 or any(cfg['training'][k] != v for k, v in plan['budget'].items())
            or plan['scope'][mod+'_positions'] != capacity.PLAN['support'][mod+'_positions']
            or plan['scope']['test'] != 'forbidden' or plan['scope']['confirmation'] != 'forbidden'
            or cfg.get('external_warmups') or cfg.get('resumption')):
        raise ValueError('aligned refit contract drift')
    cache_contract = yaml.safe_load((ROOT / cfg['data']['contract']).read_text())
    if cache_contract['data']['source_schema'] != plan['source']:
        raise ValueError('unexpected teacher source')
    scope = plan.get('replay_scope')
    if scope and (scope['datasets'] != cache_contract['data']['datasets']
                  or scope['fit_splits'] + scope['assessment_splits'] != cache_contract['data']['allowed_splits']):
        raise ValueError('independent aligned replay scope differs from the verified G0 cache')
    if mod == 'eeg':
        results = read_json(spectral.OUT/'summary.json')
        arm = plan['eeg']['arm']
        if (results['status'] != 'completed' or size != spectral.K or arm != 'C'
                or any(results[s]['selected'] != arm for s in ('first_seed', 'repeat_seed'))):
            raise ValueError('EEG configuration differs from replicated selection')
    else:
        picked = read_json(capacity.OUT/'selection.json')['replication']
        if [mod, dim, size, capacity.PLAN['seeds'][1]] not in picked or plan['hb']['arm'] != 'waveform':
            raise ValueError('Hb configuration differs from replicated selection')
    return cfg, capacity.model_task(mod, size)


def reference(mod):
    if mod == 'eeg':
        return spectral.folder(PLAN['seed'], 'C')/'evaluation/summary.json'
    name = capacity.candidate(mod, PLAN['dimension'], PLAN[mod]['size'], PLAN['seed'])
    return capacity.OUT/'evaluation'/name/'hb_summary.json'


def objective():
    calibration = read_json(spectral.OUT/'calibration.json')
    obj = dict(location=spectral.PLAN['arms']['C'], weight=spectral.PLAN['weight'], calibration=calibration)
    parent = read_json(reference('eeg').parent.parent/'summary.json')
    if parent['signature']['spectral_objective'] != identity(obj):
        raise ValueError('calibration differs from selected C')
    return obj


@torch.inference_mode()
def score_hb(cfg, task, job, state):
    model = _base_training_model(cfg, task).eval().to('cuda:0')
    model.load_state_dict(state['model_state'])
    capacity.prepare_panel(recorded_root=spectral.PLAN['recorded_root'])
    panel = capacity.PANEL
    examples, scores = [], []
    cache = OrderedDict()
    for ds in capacity.DATASETS:
        rows = panel['examples']['hb', 'validation', ds]
        with np.load(reference('hb').parent/f'hb_{ds}_validation.npz') as previous:
            np.testing.assert_array_equal(previous['examples'], rows)
        examples.append(rows)
        for start in range(0, len(rows), 64):
            raw = base_tokenizer_batch(panel['rows'], rows[start:start+64], panel['scales'], array_cache=cache)
            result = model(torch.as_tensor(raw['x'], dtype=torch.float32, device='cuda:0'))
            decoded = model.decode_ids(result['ids'])
            for key in ('S', 'O', 'sum'):
                torch.testing.assert_close(decoded[key], result[key], atol=0, rtol=0)
            preds = {key: decoded[key].cpu().numpy() for key in ('S', 'O', 'sum')}
            scores.append(base_training_metrics(preds, raw, 2)['nmse'])
    scores = np.concatenate(scores)
    if not np.isfinite(scores).all():
        raise ValueError('nonfinite development NMSE')
    result = base_training_aggregate(dict(nmse=scores), np.concatenate(examples), panel['rows'])
    write_json(job/'evaluation/summary.json', dict(result, status='completed'))


def terminal_checkpoint(mod, plan, cfg, task, job):
    path = job/'checkpoint.pt'
    fit = read_json(job/'summary.json')
    state = torch.load(path, map_location='cpu', weights_only=False)
    sig = state['signature']
    if (state['step'] != plan['budget']['total_steps'] or sig != fit['signature']
            or fit['status'] != 'completed' or sig['config'] != identity(cfg) or sig['task'] != task
            or sig['benchmark'] or (mod == 'eeg' and sig['spectral_objective'] != identity(objective()))):
        raise ValueError('terminal checkpoint mismatch')
    shapes = {b: list(state['model_state'][f'branches.{b}.quantizer.codebook'].shape) for b in 'SO'}
    if any(shape != [plan[mod]['size'], plan['dimension']] for shape in shapes.values()):
        raise ValueError('terminal codebook shape mismatch')
    return path, state, shapes


def load_fitted(mod, plan, device='cpu'):
    cfg, task = settings(mod, plan)
    job = ROOT / plan['run'] / mod / 'models' / '__'.join(task.values())
    path, state, _ = terminal_checkpoint(mod, plan, cfg, task, job)
    model = _base_training_model(cfg, task, single_id_spectrum=mod == 'eeg')
    model.load_state_dict(state['model_state'])
    return model.eval().requires_grad_(False).to(device), path, state['signature']


def refit(mod, plan=PLAN):
    cfg, task = settings(mod, plan)
    base = ROOT / plan['run'] / mod
    job = base/'models'/'__'.join(task.values())
    with owner_lock(base):
        args = dict(recorded_root=spectral.PLAN['recorded_root'])
        obj = objective() if mod == 'eeg' else None
        resolved = dict(contract=plan, training=cfg, task=task, spectral_objective=obj)
        config_path = base/'resolved_config.json'
        if config_path.is_file() and read_json(config_path) != resolved:
            raise ValueError('aligned run contract changed')
        write_json(config_path, resolved)
        train_base_tokenizer(cfg, ROOT, base, dict(task, candidate='warmup'), 'cuda:0', **args)
        train_base_tokenizer(cfg, ROOT, base, task, 'cuda:0', spectral_objective=obj, **args)
        path, state, shapes = terminal_checkpoint(mod, plan, cfg, task, job)
        if 'guardrails' in plan:
            warm = base / 'models' / '__'.join(dict(task, candidate='warmup').values()) / 'checkpoint.pt'
            write_json(base/'trained.json', dict(status='completed', seed=plan['seed'], step=state['step'],
                shapes=shapes, signature=state['signature'], checkpoint=str(path.relative_to(ROOT)),
                checkpoint_sha256=file_sha256(path), from_scratch_warmup=str(warm.relative_to(ROOT)),
                warmup_sha256=file_sha256(warm)))
            return
        if mod == 'eeg':
            score_eeg(PLAN['seed'], 'C', job=job, cfg=cfg, calibration_path=spectral.OUT/'calibration.json')
        else:
            score_hb(cfg, task, job, state)
        score = read_json(job/'evaluation/summary.json')
        parent = read_json(reference(mod))
        if (score['subjects'] != PLAN['scope']['development_people']
                or score['inputs'] != PLAN['scope'][mod+'_positions'] or score['inputs'] != parent['inputs']):
            raise ValueError('development denominator drift')
        result = dict(status='completed', step=state['step'], shapes=shapes, subjects=score['subjects'],
                      positions=score['inputs'], integer_replay='exact', macro_nmse=score['selection_score'],
                      baseline_macro_nmse=parent['selection_score'], component_nmse=score['metrics']['nmse']['macro'],
                      component_order=score['component_order'], checkpoint=str((job/'checkpoint.pt').relative_to(ROOT)),
                      baseline=str(reference(mod).relative_to(ROOT)))
        if mod == 'eeg':
            result.update(mean_id_gain=score['mean_id_gain'], baseline_mean_id_gain=parent['mean_id_gain'])
        write_json(base/'result.json', result)


def vocabulary_health(train, development, train_people, size, support):
    train, development = np.asarray(train), np.asarray(development)
    if any(not len(ids) or ids.min() < 0 or ids.max() >= size for ids in (train, development)):
        raise ValueError('empty or invalid emitted IDs')
    supported = supported_ids(train, np.asarray(train_people), size, support)
    result = dict(size=size, train_supported_vocabulary_fraction=float(supported.mean()),
                  train_supported_development_coverage=float(supported[development].mean()))
    for split, ids in [('train', train), ('validation', development)]:
        active = np.bincount(ids, minlength=size)
        p = active[active > 0] / len(ids)
        result[split] = dict(patches=len(ids), emitted_fraction=len(p) / size,
                             perplexity_over_size=float(np.exp(-np.sum(p * np.log(p))) / size),
                             modal_share=float(p.max()))
    return result


def paired_guardrails(reference, candidate, limits):
    def macro(result, name):
        return np.asarray(result['waveforms']['metrics'][name]['macro'])

    old = macro(reference, 'nmse')
    new = macro(candidate, 'nmse')
    corr_delta = macro(candidate, 'correlation') - macro(reference, 'correlation')
    if not np.isfinite([old, new, corr_delta]).all() or (old <= 0).any():
        raise ValueError('finite paired NMSE and correlation and positive baseline required')
    coverage_ratio = {}
    for b in 'SO':
        old_coverage = reference['code_health'][b]['train_supported_development_coverage']
        new_coverage = candidate['code_health'][b]['train_supported_development_coverage']
        if not 0 < old_coverage <= 1 or not 0 <= new_coverage <= 1:
            raise ValueError('positive matched baseline coverage required')
        coverage_ratio[b] = new_coverage / old_coverage
    macro_delta = (new.mean() - old.mean()) / old.mean()
    component_delta = (new - old) / old
    checks = dict(macro_nmse=bool(macro_delta <= limits['macro_nmse_relative_increase_max']),
                  component_nmse=bool((component_delta <= limits['component_nmse_relative_increase_max']).all()),
                  component_correlation=bool((corr_delta >= -limits['component_correlation_drop_max']).all()),
                  code_coverage=min(coverage_ratio.values()) >= limits['minimum_train_supported_development_coverage_ratio'])
    return dict(status='passed' if all(checks.values()) else 'did_not_pass', checks=checks,
                macro_nmse_relative_change=float(macro_delta), component_nmse_relative_change=component_delta.tolist(),
                component_correlation_change=corr_delta.tolist(), coverage_ratio=coverage_ratio)


def energy_terms(s, o, mask, channels):
    shape = (len(s), -1, channels)
    s, o, mask = (np.asarray(x, dtype=dtype).reshape(shape)
                  for x, dtype in [(s, np.float64), (o, np.float64), (mask, bool)])
    terms = np.stack([s**2, o**2, 2*s*o, (s+o)**2], axis=1)
    return np.where(mask[:, None], terms, 0).sum(2) / mask.sum(1)[:, None].clip(min=1)


def matched_input_identity(reference, candidate, manifest, scales, root, reference_root):
    """Replay the historical input digest with its recorded absolute cache prefix."""
    root = Path(root).resolve()
    reference_root = Path(reference_root)
    if not reference_root.is_absolute():
        raise ValueError('historical working directory must be absolute')
    historical_rows = []
    for row in manifest['rows']:
        relative = Path(row['folder']).resolve().relative_to(root)
        historical_rows.append(dict(row, folder=str(reference_root / relative)))
    local_hash = identity(manifest)
    historical_hash = identity(dict(manifest, rows=historical_rows))
    scale_hash = identity(scales)
    if (candidate['input'] != local_hash or reference['input'] not in (local_hash, historical_hash)
            or candidate['scales'] != scale_hash or reference['scales'] != scale_hash
            or candidate['task'] != reference['task']):
        raise ValueError('aligned input content, relative paths, scales or task changed')
    return dict(local=local_hash, historical=historical_hash, scales=scale_hash)


@torch.inference_mode()
def assess(mod, plan):
    dest = ROOT / plan['run'] / mod
    device = 'cuda:0'
    with owner_lock(dest, 'quality'):
        models, lineage = {}, {}
        for name, spec in [('reference', PLAN), ('candidate', plan)]:
            model, checkpoint, signature = load_fitted(mod, spec, device)
            models[name] = model
            lineage[name] = dict(seed=spec['seed'], checkpoint=str(checkpoint.relative_to(ROOT)),
                                 sha256=file_sha256(checkpoint), signature=signature)
        old, new = (lineage[n]['signature'] for n in models)
        trained = read_json(dest/'trained.json')
        if (lineage['reference']['sha256'] == lineage['candidate']['sha256']
                or trained['checkpoint_sha256'] != lineage['candidate']['sha256']
                or trained['seed'] != plan['seed'] or trained['status'] != 'completed'):
            raise ValueError('independent checkpoints changed')
        cfg, _ = settings(mod, plan)
        manifest, scales, _, _ = base_tokenizer_training_data(cfg, ROOT, recorded_root=spectral.PLAN['recorded_root'])
        source = read_json(OUT / 'launch.json')['working_directory']
        input_identity = matched_input_identity(old, new, manifest, scales, ROOT, source)
        result_path = dest/'quality.json'
        if result_path.is_file():
            previous = read_json(result_path)
            if (previous['lineage'] != lineage or previous['input_identity'] != input_identity
                    or previous['guardrails'] != plan['guardrails']):
                raise ValueError('quality assessment identity changed')
            return

        capacity.prepare_panel(recorded_root=spectral.PLAN['recorded_root'])
        panel = capacity.PANEL
        rows = panel['rows']
        people = {key: i for i, key in enumerate(sorted({(r['dataset'], r['subject']) for r in rows}))}
        by_split = {split: np.concatenate([panel['examples'][mod, split, ds] for ds in capacity.DATASETS])
                    for split in ('train', 'validation')}
        expected = (plan['scope']['train_people'], plan['scope']['development_people'])
        actual = tuple(len({(rows[i]['dataset'], rows[i]['subject']) for i, _, _ in ex}) for ex in by_split.values())
        if len(by_split['validation']) != plan['scope'][mod+'_positions'] or actual != expected:
            raise ValueError('quality assessment changed the v3 development support')

        scores = {name: {k: [] for k in ('nmse', 'correlation', 'teacher_energy', 'decoded_energy')}
                  for name in models}
        ids = {name: {split: {b: [] for b in 'SO'} for split in by_split} for name in models}
        train_people = []
        cache = OrderedDict()
        size = plan[mod]['size']
        channels = 1 if mod == 'eeg' else 2
        for split, examples in by_split.items():
            for offset in range(0, len(examples), 64):
                take = examples[offset:offset+64]
                raw = base_tokenizer_batch(rows, take, panel['scales'], array_cache=cache)
                valid = raw['mask'].all(-1)
                x = torch.as_tensor(raw['x'], dtype=torch.float32, device=device)
                if split == 'train':
                    p = np.array([people[rows[i]['dataset'], rows[i]['subject']] for i, _, _ in take])
                    train_people.append(np.broadcast_to(p[:, None], valid.shape)[valid])
                for name, model in models.items():
                    result = model(x)
                    for b in 'SO':
                        emitted = result['ids'][b].cpu().numpy()
                        if emitted.shape != (len(take), 15) or emitted.min() < 0 or emitted.max() >= size:
                            raise ValueError('four-stream support or vocabulary changed')
                        ids[name][split][b].append(emitted[valid])
                    if split == 'validation':
                        decoded = model.decode_ids(result['ids'])
                        for key in ('S', 'O', 'sum'):
                            if decoded[key].shape != x.shape or not torch.isfinite(decoded[key]).all():
                                raise ValueError('voltage or two-color waveform interface changed')
                            torch.testing.assert_close(decoded[key], result[key], atol=0, rtol=0)
                        torch.testing.assert_close(decoded['S'] + decoded['O'], decoded['sum'], atol=0, rtol=0)
                        predictions = {k: decoded[k].cpu().numpy() for k in ('S', 'O', 'sum')}
                        metrics = base_training_metrics(predictions, raw, channels)
                        metrics['decoded_energy'] = energy_terms(predictions['S'], predictions['O'], raw['mask'], channels)
                        metrics['teacher_energy'] = energy_terms(raw['s'], raw['o'], raw['mask'], channels)
                        for k in scores[name]:
                            scores[name][k].append(metrics[k])
                if offset == 0 or offset + 64 >= len(examples) or offset % 6400 == 0:
                    write_json(dest/'quality_progress.json', dict(split=split, finished=min(offset+64, len(examples)),
                                                                   planned=len(examples)))
        results = {}
        train_people = np.concatenate(train_people)
        support = plan['guardrails']['support']
        for name in models:
            waveforms = base_training_aggregate({k: np.concatenate(v) for k, v in scores[name].items()},
                                                by_split['validation'], rows)
            health = {b: vocabulary_health(*(np.concatenate(ids[name][split][b]) for split in by_split),
                                           train_people, size, support) for b in 'SO'}
            results[name] = dict(waveforms=waveforms, code_health=health)
        write_json(result_path, dict(status='completed', modality=mod, integer_replay='exact_on_device',
                   energy_order=['mean_S_squared', 'mean_O_squared', 'twice_mean_S_times_O', 'mean_sum_squared'],
                   lineage=lineage, input_identity=input_identity, guardrails=plan['guardrails'], results=results,
                   decision=paired_guardrails(results['reference'], results['candidate'], plan['guardrails'])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['check', 'pilot', 'train', 'assess', 'summarize'])
    parser.add_argument('--modality', choices=['eeg', 'hb'])
    parser.add_argument('--config', type=Path, default=CONTRACT)
    args = parser.parse_args()
    plan = protocol(args.config)
    torch.set_num_threads(1)
    out = ROOT / plan['run']
    independent = 'guardrails' in plan
    if args.action == 'check':
        for mod in ('eeg', 'hb'):
            settings(mod, plan)
        print(f"{plan['experiment_id']} seed {plan['seed']} {out}")
        return
    if args.action == 'summarize':
        if independent:
            with owner_lock(out, 'summary'):
                scores = {m: read_json(out / m / 'quality.json') for m in ('eeg', 'hb')}
                results = {m: dict(lineage=s['lineage'], decision=s['decision']) for m, s in scores.items()}
                write_json(out/'summary.json', dict(status='completed', contract=plan, results=results, finished=now(),
                           quality_passed=all(s['decision']['status'] == 'passed' for s in scores.values())))
        else:
            results = {m: read_json(OUT/m/'result.json') for m in ('eeg', 'hb')}
            write_json(OUT/'summary.json', dict(status='completed', contract=PLAN, results=results, finished=now()))
        return
    mod = args.modality
    if mod is None:
        parser.error('--modality is required for pilot and train')
    if args.action == 'pilot':
        cfg, task = settings(mod, plan)
        result = spectral.synthetic('C' if mod == 'eeg' else 'A', 'cuda:0', 24, cfg['training']['batch_size'],
                                    modality=mod, dimension=plan['dimension'], size=plan[mod]['size'])
        write_json(out/mod/'pilot.json', dict(result, task=task, dimension=plan['dimension']))
    elif args.action == 'assess':
        if not independent:
            parser.error('assess requires the independent aligned replication contract')
        assess(mod, plan)
    else:
        refit(mod, plan)


if __name__ == '__main__':
    main()
