from pathlib import Path
import sys

import numpy as np
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments/scripts'))
import retrain_single_vq_aligned as aligned


def test_independent_contract_inherits_parent_and_refuses_reused_seed_or_output(tmp_path):
    config = aligned.CONTRACT.with_name('single_vq_aligned_replication_v2.yaml')
    plan = aligned.protocol(config)
    assert plan['seed'] != aligned.PLAN['seed']
    for key in ('scope', 'dimension', 'budget', 'source', 'eeg', 'hb'):
        assert plan[key] == aligned.PLAN[key]
    changes = yaml.safe_load(config.read_text())
    bad = tmp_path / 'changed.yaml'
    bad.write_text(yaml.safe_dump(dict(changes, seed=aligned.PLAN['seed'])))
    with pytest.raises(ValueError, match='different seed'):
        aligned.protocol(bad)
    bad.write_text(yaml.safe_dump(dict(changes, run=aligned.PLAN['run'])))
    with pytest.raises(ValueError, match='local four-stream run'):
        aligned.protocol(bad)


def test_health_uses_distinct_training_people_and_preserves_cross_term():
    support = dict(min_train_patches=2, min_train_people=2)
    train = np.array([0, 0, 0, 1, 1, 2])
    people = np.array([0, 0, 0, 0, 1, 1])
    development = np.array([0, 1, 1, 2, 3])
    health = aligned.vocabulary_health(train, development, people, 4, support)
    assert health['train_supported_development_coverage'] == 0.4
    assert health['train_supported_vocabulary_fraction'] == 0.25
    assert health['train']['emitted_fraction'] == 0.75
    s = np.array([[1, 2, 5, 6]])
    o = np.array([[-2, 2, 5, 3]])
    valid = np.array([[True, True, False, False]])
    terms = aligned.energy_terms(s, o, valid, 2)
    np.testing.assert_array_equal(terms[:, 2], [[-4, 8]])
    np.testing.assert_array_equal(terms[:, :3].sum(1), terms[:, 3])


def test_waveform_guardrails_retain_component_and_coverage_failures():
    def values(nmse, coverage):
        metrics = dict(nmse={'macro': nmse}, correlation={'macro': [[0.8], [0.9], [0.7]]})
        health = {b: {'train_supported_development_coverage': c} for b, c in zip('SO', coverage, strict=True)}
        return dict(waveforms={'metrics': metrics}, code_health=health)

    limits = aligned.protocol(aligned.CONTRACT.with_name('single_vq_aligned_replication_v2.yaml'))['guardrails']
    original = values([[0.3], [0.2], [0.1]], [0.95, 0.90])
    good = values([[0.29], [0.20], [0.104]], [0.90, 0.90])
    worse = values([[0.27], [0.20], [0.106]], [0.80, 0.90])
    assert aligned.paired_guardrails(original, good, limits)['status'] == 'passed'
    decision = aligned.paired_guardrails(original, worse, limits)
    assert decision['status'] == 'did_not_pass'
    assert decision['checks'] == dict(macro_nmse=True, component_nmse=False,
                                      component_correlation=True, code_coverage=False)


def test_input_identity_allows_only_relocation_of_cache_root(tmp_path):
    current = tmp_path / 'current'
    historical = tmp_path / 'old'
    relative = Path('experiments/runs/cache/row')
    current_row = dict(folder=str(current / relative), subject='train-1', inputs=[0, 30])
    manifest = dict(rows=[current_row], allowed_splits=['train', 'validation'])
    historical_manifest = dict(manifest, rows=[dict(current_row, folder=str(historical / relative))])
    scales = {'scale': [1.5, 2.0]}
    reference = dict(input=aligned.identity(historical_manifest), scales=aligned.identity(scales), task='eeg')
    candidate = dict(reference, input=aligned.identity(manifest))
    result = aligned.matched_input_identity(reference, candidate, manifest, scales, current, historical)
    assert result == dict(local=candidate['input'], historical=reference['input'], scales=reference['scales'])

    changed_content = dict(manifest, rows=[dict(current_row, inputs=[0, 32])])
    changed_path = dict(manifest, rows=[dict(current_row, folder=str(current / relative / 'other'))])
    for revision in (changed_content, changed_path):
        with pytest.raises(ValueError, match='relative paths, scales or task changed'):
            aligned.matched_input_identity(reference, dict(candidate, input=aligned.identity(revision)),
                                           revision, scales, current, historical)
    changed_scales = {'scale': [1.5, 2.1]}
    with pytest.raises(ValueError, match='relative paths, scales or task changed'):
        aligned.matched_input_identity(reference, dict(candidate, scales=aligned.identity(changed_scales)),
                                       manifest, changed_scales, current, historical)
