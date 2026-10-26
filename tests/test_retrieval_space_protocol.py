"""CPU contracts for full physical retrieval and explicit historical compatibility."""
import copy
import json
import random
from types import SimpleNamespace

import pytest
import torch

from helpers_cpu import tiny_pilot
from looped_delta_ngram.train.checkpoint import (
    checkpoint_payload, load_checkpoint, optimizer_for, retrieval_protocol,
)
from looped_delta_ngram.train.stages import make_stage_plan


def parent(space=None):
    args = {'model': '/model', 'writer_bundle': '/writers', 'out': '/old',
            'input_mode': 'recompose', 'seed': 17, 'gate_policy': 'learned',
            'score_mode': 'cosine', 'temperature': .2, 'dataset': 'mixed_reasoning_v2',
            'retrieval': 'anneal', 'steps': 160, 'lr': .001, 'writer_lr': .0003}
    if space is not None:
        args['retrieval_space'] = space
    return {'step': 160, 'args': args}, {'effective_args': args}


@pytest.mark.parametrize('space', [None, 'registered', 'full_table'])
def test_continuation_preserves_saved_space_and_rejects_change(space):
    payload, receipt = parent(space)
    expected = space or 'registered'
    plan = make_stage_plan({'stage': 'continue', 'steps': 320, 'out': '/new'}, payload, receipt)
    assert plan.settings['retrieval_space'] == expected
    with pytest.raises(ValueError, match='continue cannot change.*retrieval_space'):
        make_stage_plan({'stage': 'continue', 'steps': 320, 'out': '/new',
                         'retrieval_space': 'full_table' if expected == 'registered' else 'registered'},
                        payload, receipt)
    changed = make_stage_plan({'stage': 'mixed', 'out': '/new', 'retrieval_space': 'full_table'},
                             payload, receipt)
    assert changed.settings['retrieval_space'] == 'full_table'


@pytest.mark.parametrize('stage', ['fresh', 'mixed'])
def test_m1_initialization_defaults_to_full_table(stage):
    plan = make_stage_plan({'stage': stage, 'initialization': 'm1', 'model': '/model',
                            'writer_bundle': '/writers', 'out': '/new'})
    assert plan.settings['retrieval_space'] == 'full_table'
    assert plan.warmup_enabled


def test_3200_update_m1_schedule_and_initialization_aware_gate_warmup():
    from looped_delta_ngram.train.schedule import gate_warmup, schedule
    config = {'stage': 'mixed', 'initialization': 'm1', 'model': '/model',
              'writer_bundle': '/writers', 'out': '/new', 'updates': 3200,
              'retrieval': 'anneal'}
    plan = make_stage_plan(config)
    modes = [schedule(plan.settings['retrieval'], step, plan.schedule_updates)[0]
             for step in range(3200)]
    assert modes == ['dense']*800 + ['mixed']*800 + ['hard']*1600
    warmup = [gate_warmup('learned', step, plan.schedule_updates, plan.warmup_enabled)
              for step in range(3200)]
    assert warmup == [True]*800 + [False]*2400
    assert make_stage_plan({**config, 'gate_warmup': False}).warmup_enabled is False
    payload, receipt = parent('registered')
    resumed = make_stage_plan({'stage': 'mixed', 'out': '/new', 'updates': 3200}, payload, receipt)
    assert resumed.warmup_enabled is False


@pytest.mark.parametrize('mode', ['recompose', 'hidden_feedback'])
def test_full_table_does_not_skip_read_when_storage_is_empty(mode):
    pilot = tiny_pilot(mode, retrieval_space='full_table')
    # Isolate the empty-domain decision from the D1 writer. Every physical zero
    # slot must remain a candidate even when no current turn registered a row.
    pilot.mem.write = lambda state, *args, **kwargs: state
    pilot.no_d2 = True
    state = pilot.mem.empty('empty')
    pilot.prepare(state, 'Query?', trace=True)
    read = pilot.last_read_result
    assert read is not None and len(read.candidates) == 32
    assert read.candidates == [(head, row) for head in range(2) for row in range(16)]
    assert pilot.last_trace[-1]['gate_executed']
    assert not state.delta


def test_retrieval_space_changes_no_initial_tensors_or_rng():
    old = tiny_pilot(retrieval_space='registered')
    old_rng = torch.get_rng_state().clone()
    new = tiny_pilot(retrieval_space='full_table')
    assert torch.equal(old_rng, torch.get_rng_state())
    assert old.state_dict().keys() == new.state_dict().keys()
    for name, value in old.state_dict().items():
        assert torch.equal(value, new.state_dict()[name]), name


@pytest.mark.parametrize('space', ['registered', 'full_table'])
def test_checkpoint_roundtrip_records_space_and_refuses_model_mismatch(tmp_path, space):
    pilot = tiny_pilot(retrieval_space=space)
    settings = parent(space)[0]['args']
    optimizer, _, names = optimizer_for(pilot, settings)
    payload = checkpoint_payload(pilot, optimizer, random.Random(17), [0], 0, settings, names, {})
    path = tmp_path/'checkpoint.pt'
    torch.save(payload, path)
    _, receipt = load_checkpoint(path, model=pilot)
    assert receipt['retrieval_space'] == space
    assert receipt['physical_candidate_count'] == 32
    assert payload['args']['retrieval_space'] == space
    other = tiny_pilot(retrieval_space='full_table' if space == 'registered' else 'registered')
    before = copy.deepcopy(other.state_dict())
    with pytest.raises(ValueError, match='model retrieval_space differs'):
        load_checkpoint(path, model=other)
    assert all(torch.equal(before[name], value) for name, value in other.state_dict().items())
    assert retrieval_protocol(pilot)['candidate_count_policy'] == (
        'all_physical_rows' if space == 'full_table' else 'registered_rows_only')


def test_missing_saved_space_is_explicit_registered_default_and_manifest_conflict_fails(tmp_path):
    pilot = tiny_pilot(retrieval_space='registered')
    settings = parent()[0]['args']
    optimizer, _, names = optimizer_for(pilot, settings)
    payload = checkpoint_payload(pilot, optimizer, random.Random(17), [0], 0, settings, names, {})
    payload['args'].pop('retrieval_space')
    payload.pop('retrieval_space')
    path = tmp_path/'checkpoint.pt'
    torch.save(payload, path)
    _, receipt = load_checkpoint(path, model=pilot)
    assert receipt['effective_args']['retrieval_space'] == 'registered'
    assert receipt['historical_defaults_applied']['retrieval_space'] == 'registered'
    assert 'retrieval_space' not in payload['args']
    (tmp_path/'config.json').write_text(json.dumps({'retrieval_space': 'full_table'}), encoding='utf-8')
    with pytest.raises(ValueError, match='checkpoint args disagree.*retrieval_space'):
        load_checkpoint(path, model=pilot)


@pytest.mark.parametrize('saved,override', [('registered', None), ('full_table', None),
                                         ('registered', 'full_table'), ('full_table', 'registered')])
def test_evaluation_reconstructs_saved_space_and_records_explicit_override(tmp_path, monkeypatch, saved, override):
    import importlib
    from looped_delta_ngram import model
    from looped_delta_ngram.train import checkpoint
    evaluation = importlib.import_module('looped_delta_ngram.eval.evaluate')
    settings = parent(saved)[0]['args']
    settings.update(model=str(tmp_path/'model'), writer_bundle=str(tmp_path/'writers'))
    receipt = {'effective_args': settings}
    monkeypatch.setattr(checkpoint, 'load_checkpoint', lambda *args, **kwargs: ({'addons': {}}, receipt))
    monkeypatch.setattr(checkpoint, 'load_addons_strict', lambda *args: None)
    monkeypatch.setattr(evaluation, 'load_episodes', lambda *args, **kwargs: [{'id': 'one'}])
    monkeypatch.setattr(evaluation, 'evaluate', lambda *args, **kwargs: {'n_questions': 1})
    built = []

    class FakePilot:
        def __init__(self, *args, retrieval_space, **kwargs):
            built.append(retrieval_space)
            self.mem = SimpleNamespace(config=SimpleNamespace(
                retrieval_space=retrieval_space, num_heads=2, buckets=16384))

        def requires_grad_(self, enabled):
            return self

        def eval(self):
            return self

    monkeypatch.setattr(model, 'Pilot', FakePilot)
    data = tmp_path/'data.json'
    data.write_text('[]', encoding='utf-8')
    config = {'checkpoint': str(tmp_path/'checkpoint.pt'), 'data': str(data),
              'out': str(tmp_path/'evaluation'), 'device': 'cpu'}
    if override is not None:
        config['retrieval_space'] = override
    evaluation.run_evaluation(config)
    manifest = json.loads((tmp_path/'evaluation/config.json').read_text(encoding='utf-8'))
    assert built == [override or saved]
    assert manifest['retrieval_space'] == (override or saved)
    assert manifest['checkpoint_retrieval_space'] == saved
    assert manifest['retrieval_space_override'] == (override is not None and override != saved)
    assert manifest['physical_candidate_count'] == 32768
