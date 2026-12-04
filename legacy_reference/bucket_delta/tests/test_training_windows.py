"""Count-weighted telemetry, prediction scopes and resume segment boundaries."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import weakref

import pytest
import torch

from bucket_delta.diagnostics import TrainingWindowMetrics, merge_read_scopes, read_scopes, WriteMetrics
from bucket_delta.training import train_records, train_update
from test_write_diagnostics import write_fixture


def read_fixture(norms, hits, *, offset=0.):
    norms = torch.tensor(norms, dtype=torch.float64, requires_grad=True)
    count = len(norms)
    return SimpleNamespace(hits=torch.tensor(hits, dtype=torch.bool), diagnostics={
        'query_norms': norms,
        'state_frobenius': torch.arange(count * 2, dtype=torch.float64).reshape(count, 2).requires_grad_(),
        'precap_ratio': (torch.arange(count, dtype=torch.float64) / 2 + offset).requires_grad_()})


def test_scopes_include_every_target_prediction_and_only_prompt_hits():
    read = read_fixture([[.3, .4], [0., .2], [.6, .8], [.1, 0.], [0., .5]],
                        [True, False, True, False, True])
    refs = [weakref.ref(value) for value in read.diagnostics.values()]
    scopes = read_scopes(read, 2, 3)
    assert scopes['prompt_hits']['positions'] == 1
    target = scopes['target_all']
    assert target['positions'] == 3 and target['hits'] == 2
    assert target['query_joint_norm']['count'] == 3
    assert target['query_joint_norm']['sum'] == pytest.approx(1.6)
    assert target['query_head_norms']['sum'] == pytest.approx([.7, 1.3])
    assert target['query_head_norms']['sum_squares'] == pytest.approx([.37, .89])
    assert target['query_joint_norm']['p50'] == .5
    assert target['state_frobenius']['count'] == 2
    assert target['state_frobenius']['sum'] == [12., 14.]
    assert target['precap_ratio']['count'] == 2
    assert target['cap_ratio_above_one'] == {'count': 2, 'sum': 1, 'fraction': .5}
    assert scopes['all_positions']['positions'] == 5
    del read
    assert all(reference() is None for reference in refs)
    json.dumps(scopes, allow_nan=False)


def test_empty_hits_and_raw_prefix_have_explicit_counts_without_false_measurements():
    read = read_fixture([[.3, .4], [.1, .2]], [False, False])
    scopes = read_scopes(read, 1, 1, prompt_scope='prefix_hits')
    assert 'prompt_hits' not in scopes
    assert scopes['prefix_hits']['query_joint_norm']['count'] == 0
    assert scopes['prefix_hits']['query_joint_norm']['mean'] is None
    assert scopes['target_all']['query_joint_norm']['count'] == 1
    assert scopes['target_all']['precap_ratio']['count'] == 0
    assert scopes['target_all']['cap_ratio_above_one']['fraction'] is None
    read.diagnostics.clear()
    skipped = read_scopes(read, 1, 1)
    assert skipped['target_all']['positions'] == 1
    assert skipped['target_all']['query_measurements_available'] is False
    assert 'query_joint_norm' not in skipped['target_all']
    with pytest.raises(ValueError, match='complete prediction target span'):
        read_scopes(read, 1, 2)


def test_merge_uses_position_counts_and_squares_never_averages_quantiles():
    first = read_scopes(read_fixture([[.3, .4]], [True]), 0, 1)
    second = read_scopes(read_fixture([[.6, .8], [0., .1], [0., .2]], [True, False, True]), 0, 3)
    saved = deepcopy(first)
    actual = merge_read_scopes([first, second])
    expected = torch.tensor([.5, 1., .1, .2], dtype=torch.float64)
    stats = actual['target_all']['query_joint_norm']
    assert stats['count'] == 4
    assert stats['mean'] == pytest.approx(float(expected.mean()))
    assert stats['std'] == pytest.approx(float(expected.std(correction=0)))
    assert stats['min'] == .1 and stats['max'] == 1.
    assert not stats['quantiles_available'] and not any(key.startswith('p0') or key == 'p50' or key == 'p99' for key in stats)
    assert first == saved
    assert merge_read_scopes([merge_read_scopes([first]), second]) == actual
    json.dumps(actual, allow_nan=False)


def update_fixture(*, beta=.5, events=1, blocks=1, active=3, kind='memory', count=1):
    return {'kind': 'qa', 'write_events_measured': events, 'write_budget_blocks': blocks,
        'beta_mode': 'learned', 'beta_configured': None,
        'beta_mean': [beta, 1-beta], 'beta_gt_099_fraction': [int(beta > .99), int(1-beta > .99)],
        'beta_min': [beta, 1-beta], 'beta_max': [beta, 1-beta],
        'beta_lt_001_fraction': [int(beta < .01), int(1-beta < .01)],
        'beta_exact_0_or_1_fraction': [int(beta in (0, 1))] * 2,
        'beta_logit_abs_max': [beta * 10, beta * 20], 'budget_bound_fraction': beta,
        **{f'budget_{field}_{suffix}': value for field, value in (
            ('q', beta), ('T', 1 + beta), ('mass', .25), ('active_rows', active))
           for suffix in ('mean', 'max', 'last')},
        'questions': [{'question_kind': kind,
            'read_scopes': read_scopes(read_fixture([[beta, 0.]] * count, [True] * count), 0, count)}]}


def test_window_uses_event_and_block_weights_and_keeps_question_kinds_separate():
    window = TrainingWindowMetrics(next_step=1, segment_id='first', resume_step=0)
    window.add(1, update_fixture(beta=1., events=1, blocks=1, kind='memory', count=1, active=3))
    window.add(2, update_fixture(beta=0., events=9, blocks=3, kind='absent', count=3, active=7))
    window.add(3, update_fixture(beta=.5, events=0, blocks=0, kind='common', count=2))
    result = window.flush(reasons=['checkpoint'])
    assert result['beta_mean'] == pytest.approx([.1, .9])
    assert result['beta_min'] == [0., 0.] and result['beta_max'] == [1., 1.]
    assert result['beta_mode'] == 'learned' and result['beta_configured'] is None
    assert result['beta_logit_abs_max'] == [10., 20.]
    assert result['write_events_measured'] == 10 and result['write_budget_blocks'] == 4
    assert result['budget_bound_fraction'] == .25
    assert result['budget_q_mean'] == .25 and result['budget_q_last'] == 0.
    assert result['budget_active_rows_mean'] == 6 and result['budget_active_rows_max'] == 7
    assert result['question_exposures_by_kind'] == {'memory': 1, 'absent': 1, 'common': 1}
    assert result['read_scopes_by_kind']['memory']['target_all']['query_joint_norm']['count'] == 1
    assert result['read_scopes_by_kind']['absent']['target_all']['query_joint_norm']['count'] == 3
    assert result['first_step'] == 1 and result['last_step'] == 3
    assert not result['complete_256_step_window']
    assert result['training_probe_status'].startswith('not_collected')
    assert window.flush(reasons=['completed']) is None
    with pytest.raises(ValueError, match='never repeated'):
        window.add(3, update_fixture())
    window.add(4, update_fixture())
    assert window.flush(reasons=['completed'])['write_events_measured'] == 1
    json.dumps(result, allow_nan=False)


def test_write_metrics_collect_live_row_count_after_physical_pruning():
    metrics = WriteMetrics(2, torch.device('cpu'))
    first = write_fixture([[.5, .5]], [[0., 0.]], bound=False, q=0, temperature=1, mass=.1)
    first.state.rows.update({(0, i): None for i in range(3)})
    second = write_fixture([[.5, .5]], [[0., 0.]], bound=True, q=2, temperature=2, mass=.2)
    second.state.rows.update({(0, i): None for i in range(7)})
    metrics.add(first)
    metrics.add(second)
    result = metrics.summary()
    assert result['budget_active_rows_mean'] == 5
    assert result['budget_active_rows_max'] == result['budget_active_rows_last'] == 7


def test_full_window_has_constant_size_and_empty_writes_are_missing_observations():
    window = TrainingWindowMetrics(next_step=1, segment_id='full', resume_step=0)
    sample = {'kind': 'raw', 'episodes': []}
    for step in range(1, 257):
        window.add(step, sample)
    with pytest.raises(ValueError, match='flush the completed'):
        window.add(257, sample)
    result = window.flush(reasons=['interval', 'checkpoint'])
    assert result['complete_256_step_window']
    assert result['first_step'] == 1 and result['last_step'] == 256
    assert result['beta_mean'] is None and result['budget_bound_fraction'] is None
    assert result['budget_active_rows_mean'] is None
    assert result['write_events_measured'] == result['write_budget_blocks'] == 0
    assert result['beta_mode'] is result['beta_configured'] is None
    assert result['write_value_events'] == 0 and result['write_value_raw_ratio_mean'] is None
    assert result['read_scopes_by_kind'] == {}
    # No per-step list or input object is held anywhere in the accumulator.
    assert not any(value is sample or isinstance(value, list) for value in vars(window).values())
    window.add(257, sample)
    assert window.flush(reasons=['completed'])['nominal_window_start'] == 257


def fixed_update(*, events, value_events, raw, capped, above, configured=(.5, .06)):
    row = update_fixture(beta=configured[0], events=events, blocks=0)
    row.update(beta_mode='fixed', beta_configured=configured,
        beta_mean=list(configured) if events else None,
        beta_gt_099_fraction=[float(value > .99) for value in configured] if events else None,
        beta_lt_001_fraction=[float(value < .01) for value in configured] if events else None,
        beta_exact_0_or_1_fraction=[float(value in (0, 1)) for value in configured] if events else None,
        beta_logit_abs_max=None,
        write_value_events=value_events,
        write_value_raw_ratio_mean=raw if value_events else None,
        write_value_raw_ratio_max=raw if value_events else None,
        write_value_capped_ratio_mean=capped if value_events else None,
        write_value_capped_ratio_max=capped if value_events else None,
        write_value_above_cap_fraction=above if value_events else None)
    return row


def test_fixed_beta_window_weights_value_coverage_separately_and_keeps_read_cap_semantics():
    window = TrainingWindowMetrics(next_step=1, segment_id='fixed', resume_step=0)
    first = fixed_update(events=4, value_events=1, raw=2., capped=.8, above=1.)
    second = fixed_update(events=12, value_events=3, raw=.5, capped=.4, above=0.)
    # No coverage is not a measured zero; beta counts and value counts differ.
    third = fixed_update(events=5, value_events=0, raw=None, capped=None, above=None)
    for step, row in enumerate((first, second, third), 1):
        window.add(step, row)
    result = window.flush(reasons=['checkpoint'])
    assert result['beta_mode'] == 'fixed' and result['beta_configured'] == [.5, .06]
    assert result['beta_mean'] == pytest.approx([.5, .06])
    assert result['beta_logit_abs_max'] is None
    assert result['write_events_measured'] == 21 and result['write_value_events'] == 4
    assert result['write_value_raw_ratio_mean'] == .875
    assert result['write_value_capped_ratio_mean'] == .5
    assert result['write_value_above_cap_fraction'] == .25
    assert result['write_value_raw_ratio_max'] == 2.
    assert result['write_value_capped_ratio_max'] == .8
    read = result['read_scopes_by_kind']['memory']['target_all']
    assert read['precap_ratio']['count'] == 3
    assert read['cap_ratio_above_one']['fraction'] == 0.
    # The next segment starts with fresh missing measurements and metadata
    # remains available from an explicit empty fixed-beta write.
    window.add(4, fixed_update(events=0, value_events=0, raw=None, capped=None, above=None, configured=(.4, .08)))
    empty = window.flush(reasons=['completed'])
    assert empty['beta_mode'] == 'fixed' and empty['beta_configured'] == [.4, .08]
    assert empty['beta_mean'] is empty['beta_logit_abs_max'] is None
    assert empty['write_value_events'] == 0
    assert all(value is None for key, value in empty.items()
               if key.startswith('write_value_') and key not in ('write_value_events', 'write_value_weighting'))
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize('change', [
    {'beta_mode': 'learned', 'beta_configured': None}, {'beta_configured': [.5, .08]},
    {'beta_configured': (.06, .5)}, {'beta_configured': (.5,)}])
def test_window_rejects_mixed_beta_configuration_before_advancing_step(change):
    window = TrainingWindowMetrics(next_step=1, segment_id='fixed', resume_step=0)
    row = fixed_update(events=0, value_events=0, raw=None, capped=None, above=None)
    window.add(1, row)
    wrong = dict(row, **change)
    with pytest.raises(ValueError, match='differing beta'):
        window.add(2, wrong)
    window.add(2, row)
    assert window.flush(reasons=['completed'])['updates'] == 2


def test_window_accepts_json_and_tuple_configuration_without_retaining_mutable_lists():
    window = TrainingWindowMetrics(next_step=1, segment_id='json', resume_step=0)
    first = fixed_update(events=2, value_events=0, raw=None, capped=None, above=None)
    roundtrip = json.loads(json.dumps(first, allow_nan=False))
    assert isinstance(first['beta_configured'], tuple)
    assert isinstance(roundtrip['beta_configured'], list)
    window.add(1, roundtrip)
    roundtrip['beta_configured'][1] = .08
    assert window.beta_metadata == ('fixed', (.5, .06))
    window.add(2, first)
    result = window.flush(reasons=['completed'])
    assert result['beta_configured'] == [.5, .06]
    assert result['beta_mean'] == pytest.approx([.5, .06])
    assert result['write_events_measured'] == 4
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_window_does_not_report_partial_learned_logit_coverage_as_complete():
    window = TrainingWindowMetrics(next_step=1, segment_id='learned', resume_step=0)
    window.add(1, update_fixture())
    missing = update_fixture()
    missing['beta_logit_abs_max'] = None
    window.add(2, missing)
    assert window.flush(reasons=['completed'])['beta_logit_abs_max'] is None


def test_train_update_uses_explicit_question_kind_without_inferring_from_answer():
    from test_readout_arms import ObjectiveRunner
    from test_batch_training import mixed_batch
    runner = ObjectiveRunner('R')
    record = mixed_batch()
    for row, kind in zip(record['questions'], ('memory', 'memory', 'common', 'absent')):
        row['question']['kind'] = kind
    metrics = train_update(runner, torch.optim.SGD(runner.memory.parameters(), lr=.01), record)
    assert [row['question_kind'] for row in metrics['questions']] == ['memory', 'memory', 'common', 'absent']
    del record['questions'][-1]['question']['kind']
    metrics = train_update(runner, torch.optim.SGD(runner.memory.parameters(), lr=.01), record)
    assert metrics['questions'][-1]['question_kind'] == 'unclassified'


def test_real_runner_windows_preserve_qa_target_counts_and_all_raw_blocks():
    from test_runner_audit import tiny_runner
    from test_batch_training import mixed_batch, raw_batch
    runner = tiny_runner(checkpoint_reader=True)
    optimizer = torch.optim.SGD(runner.memory.parameters(), lr=.01)
    record = mixed_batch()
    for row, kind in zip(record['questions'], ('memory', 'memory', 'common', 'absent')):
        row['question']['kind'] = kind
    qa = train_update(runner, optimizer, record)
    raw = train_update(runner, optimizer, raw_batch())
    window = TrainingWindowMetrics(next_step=1, segment_id='tiny', resume_step=0)
    window.add(1, qa)
    window.add(2, raw)
    result = window.flush(reasons=['completed'])
    assert result['question_exposures_by_kind'] == {'memory': 2, 'common': 1, 'absent': 1, 'raw': 2}
    by_kind = result['read_scopes_by_kind']
    for kind in ('memory', 'common', 'absent'):
        expected = sum(row['target_tokens'] for row in qa['questions'] if row['question_kind'] == kind)
        actual = by_kind[kind]['target_all']
        assert actual['positions'] == actual['query_joint_norm']['count'] == expected
        assert 'prompt_hits' in by_kind[kind] and 'prefix_hits' not in by_kind[kind]
    assert by_kind['absent']['target_all']['hits'] == 0
    assert by_kind['absent']['target_all']['precap_ratio']['count'] == 0
    assert by_kind['raw']['target_all']['query_joint_norm']['count'] == raw['target_tokens']
    assert 'prefix_hits' in by_kind['raw'] and 'prompt_hits' not in by_kind['raw']
    assert result['write_events_measured'] == qa['write_events_measured'] + raw['write_events_measured']
    assert result['beta_mode'] == 'fixed' and result['beta_configured'] == list(runner.memory.config.fixed_write_beta)
    for field in ('beta_mean', 'beta_gt_099_fraction'):
        assert result[field] == pytest.approx([sum(r[field][h] * r['write_events_measured']
            for r in (qa, raw)) / result['write_events_measured'] for h in range(2)])
    assert result['beta_max'] == pytest.approx([1., 1.], abs=1e-5)
    assert result['beta_logit_abs_max'] is None
    assert result['write_value_events'] == qa['write_value_events'] + raw['write_value_events']
    assert result['write_value_events'] > 0
    assert result['write_value_capped_ratio_max'] <= 1.
    json.dumps(result, allow_nan=False)


class LogOnlyMemory(torch.nn.Linear):
    def __init__(self):
        super().__init__(1, 1)
        self.config = SimpleNamespace(seed=17)
        self.device = torch.device('cpu')


def log_runner():
    return SimpleNamespace(memory=LogOnlyMemory(), readout_arm='R',
                           backbone=SimpleNamespace(base=torch.nn.Linear(1, 1).requires_grad_(False)))


def test_training_windows_align_256_and_resume_without_replaying_old_metrics(tmp_path, monkeypatch):
    import bucket_delta.training as training
    records = [{'kind': 'qa', 'split': 'train', 'id': str(i), 'source_blocks': [],
        'question': {'question': '?', 'answer': 'unknown', 'needs_recall': False}} for i in range(260)]
    settings = {'steps': 260, 'checkpoint_every': 130, 'learning_rate': .01,
                'weight_decay': 0., 'gradient_clip': 1.}
    saves = []
    def save(path, memory, optimizer, *, step, contract):
        saves.append(step)
        Path(path).write_text(str(step), encoding='utf-8')
    monkeypatch.setattr(training, 'save_checkpoint', save)
    monkeypatch.setattr(training, 'load_checkpoint', lambda *a, **kw: {'step': 130})
    monkeypatch.setattr(training, 'train_update', lambda *a, **kw: update_fixture(beta=.25, count=1))
    class Interrupted:
        def __len__(self): return len(records)
        def __getitem__(self, index):
            if index == 133:
                raise RuntimeError('interrupted after unsaved updates')
            return records[index]
    out = tmp_path / 'training'
    with pytest.raises(RuntimeError, match='interrupted'):
        train_records(log_runner(), Interrupted(), out, settings=settings, contract={})
    first_window = next(out.glob('window-metrics-*.jsonl'))
    before = first_window.read_bytes()
    old = [json.loads(row) for row in before.decode().splitlines()]
    assert [(row['first_step'], row['last_step']) for row in old] == [(1, 130)]
    # Deliberate incompatible old contents must not enter this resumed segment.
    monkeypatch.setattr(training, 'train_update', lambda *a, **kw: update_fixture(beta=.75, count=1))
    receipt = train_records(log_runner(), records, out, settings=settings, contract={}, resume=out / 'step-000130.pt')
    current = [json.loads(row) for row in Path(receipt['window_metrics']).read_text().splitlines()]
    assert [(row['first_step'], row['last_step']) for row in current] == [(131, 256), (257, 260)]
    assert current[0]['flush_reasons'] == ['interval']
    assert current[1]['flush_reasons'] == ['checkpoint', 'completed']
    assert all(row['beta_mean'] == [.75, .25] for row in current)
    assert sum(row['updates'] for row in current) == 130
    assert all(row['resume_step'] == 130 for row in current)
    assert all(row['segment_id'] != old[0]['segment_id'] for row in current)
    assert first_window.read_bytes() == before
    assert saves == [0, 130, 260]
    assert len(list(out.glob('metrics-*.jsonl'))) == 2
    first_cosines = next(out.glob('key-cosines-000000-*.jsonl'))
    assert [json.loads(line)['last_step'] for line in first_cosines.read_text().splitlines()] == [
        32, 64, 96, 128, 130]
    resumed_cosines = [json.loads(line) for line in Path(receipt['key_cosines']).read_text().splitlines()]
    assert [(row['first_step'], row['last_step']) for row in resumed_cosines] == [
        (131, 160), (161, 192), (193, 224), (225, 256), (257, 260)]
