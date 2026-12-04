"""CPU-only fork/Adam/objective tests using the existing tiny V7 training runner."""
import copy
from dataclasses import replace
import json
import os
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(os.environ.get('V8_TEST_REPO_ROOT', Path(__file__).resolve().parents[1]))
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts'), str(ROOT / 'tests')]
import v8_fork_training as fork
import train_v7_curriculum as original
from test_v7_curriculum_training import TinyV7Runner
from test_v5_curriculum_training import world


@pytest.fixture(scope='module', autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def batch():
    source = world(0)
    question = source['questions'][0]
    entry = {'step': 44227, 'stage_index': 0, 'stage': 'continuous_qa_raw',
             'warmup': False, 'update_kind': 'qa', 'questions': [
                 {'world_id': source['id'], 'question_id': question['id']}], 'qa_step': 35382}
    return entry, {source['id']: source}, {(source['id'], question['id']): question}


def update(runner, optimizer, mode):
    entry, indexed, questions = batch()
    return fork.scheduled_function(mode)(runner, optimizer, entry, indexed, questions, {}, arm='R', audit=False)


def equal_nested(left, right):
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            equal_nested(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            equal_nested(a, b)
    else:
        assert left == right


def test_parent_optimizer_restore_next_control_update_is_bitwise_equal():
    runner = TinyV7Runner('R')
    optimizer = torch.optim.AdamW(runner.writer.parameters(), lr=3e-4, weight_decay=.01)
    update(runner, optimizer, 'control')
    saved = copy.deepcopy({'writer': runner.writer.state_dict(), 'optimizer': optimizer.state_dict()})
    restored = TinyV7Runner('R')
    other = fork.restore_writer_optimizer(restored, saved)
    equal_nested(optimizer.state_dict(), other.state_dict())
    update(runner, optimizer, 'control')
    update(restored, other, 'control')
    equal_nested(runner.writer.state_dict(), restored.writer.state_dict())
    equal_nested(optimizer.state_dict(), other.state_dict())
    assert fork.scheduled_function('control') is original.scheduled_update


def test_new_group_keeps_parent_moments_steps_and_options():
    runner = TinyV7Runner('R')
    optimizer = torch.optim.AdamW(runner.writer.parameters(), lr=3e-4, weight_decay=.01, eps=1e-7, betas=(.8,.99))
    update(runner, optimizer, 'control')
    before = copy.deepcopy(optimizer.state_dict())
    new = torch.nn.Parameter(torch.zeros(5))
    fork.add_new_parameters(optimizer, [new])
    after = optimizer.state_dict()
    equal_nested(before['state'], after['state'])
    equal_nested(before['param_groups'][0], after['param_groups'][0])
    assert optimizer.param_groups[1]['eps'] == 1e-7 and optimizer.param_groups[1]['betas'] == (.8,.99)
    assert new not in optimizer.state


class AuxRunner(TinyV7Runner):
    auxiliary_loss_kind = fork.AUX_KIND

    def question_loss(self, state, question, **kwargs):
        loss = super().question_loss(state, question, **kwargs)
        aux = .05 * self.writer.readout_gate.alpha.square()
        diagnostics = {**loss.format_diagnostics, 'aux_loss_sum': float(aux.detach()), 'two_slot_reads': 1}
        return replace(loss, loss_sum=loss.loss_sum + aux, format_diagnostics=diagnostics)


def test_production_scheduled_update_accepts_nonzero_aux_without_changing_legacy_globals():
    runner = AuxRunner('R')
    optimizer = torch.optim.AdamW(runner.writer.parameters(), lr=3e-4, weight_decay=.01)
    old_v6 = original.v6.train_update
    row = update(runner, optimizer, 'v8')
    assert row['aux_loss_sum'] > 0
    assert row['optimization_loss_sum'] == pytest.approx(row['full_token_loss_sum'] + row['aux_loss_sum'])
    assert row['optimizer_step_applied'] and row['target_tokens'] > 0
    assert original.v6.train_update is old_v6
    assert fork.scheduled_function('v8').__globals__ is not original.scheduled_update.__globals__
    plain = AuxRunner('R')
    with pytest.raises(RuntimeError, match='complete target'):
        update(plain, torch.optim.AdamW(plain.writer.parameters(),lr=3e-4), 'control')


def test_rng_remaps_parent_active_cuda_without_allocating_gpu(monkeypatch):
    states = [torch.tensor([11],dtype=torch.uint8), torch.tensor([22],dtype=torch.uint8)]
    snapshot = {'python':random.getstate(), 'torch':torch.get_rng_state(), 'cuda':states}
    calls=[]
    monkeypatch.setattr(torch.cuda, 'set_rng_state', lambda state, device: calls.append((state.clone(),str(device))))
    fork.restore_rng_for_device(snapshot, 'cuda:0')
    assert calls[0][0].item()==22 and calls[0][1]=='cuda:0'


def frozen_schedule(final_updates=48322):
    entries=[]
    first = 48322 - final_updates
    for step in range(1,48323):
        entries.append({'step':step,'update_kind':'raw_lm' if step%5==0 or step==48322 else 'qa',
            'stage_index': int(bool(first) and step > first),
            'stage': 'earlier' if step <= first else 'continuous_qa_raw'})
    stages = ([{'name':'earlier','updates':first}] if first else [])
    stages.append({'name':'continuous_qa_raw','updates':final_updates})
    return {'updates':48322,'seed':17,'schedule_mode':'continuous_qa_raw','entries':entries,
            'curriculum':{'stages':stages}}


def test_tail_is_final_stage_original_order_not_a_resample():
    schedule = frozen_schedule()
    entries = schedule['entries']
    tail=fork.select_tail(schedule)
    assert tail[0] is entries[36034] and tail[-1] is entries[-1]
    assert len(tail)==12288 and sum(e['update_kind']=='raw_lm' for e in tail)==2459
    selected, receipt = fork.tail_selection(schedule)
    assert selected == tail
    assert receipt['updates'] == receipt['requested_updates'] == 12288
    assert receipt['shortfall_updates'] == 0
    assert receipt['new_global_step_range'] == [48323,60610]
    assert receipt['final_stage']['available_updates'] == 48322
    schedule['entries'][36034]['step']=999
    with pytest.raises(ValueError):fork.select_tail(schedule)


def test_short_final_stage_reports_actual_length_without_earlier_fill():
    schedule = frozen_schedule(2000)
    tail, receipt = fork.tail_selection(schedule)
    assert len(tail) == 2000 and tail[0]['step'] == 46323
    assert all(e['stage_index'] == 1 for e in tail)
    assert receipt['shortfall_updates'] == 10288
    assert receipt['tail_slice'] == [46322,48322]
    assert receipt['final_stage'] == {'index':1, 'name':'continuous_qa_raw',
        'available_updates':2000, 'original_first_step':46323, 'original_last_step':48322}
    assert receipt['new_global_step_range'] == [48323,50322]
    schedule['entries'][46321]['stage_index'] = 1
    with pytest.raises(ValueError, match='contiguous'):
        fork.select_tail(schedule)


def test_compact_log_excludes_nested_diagnostics_and_is_bounded():
    entry, _, _=batch()
    row={'target_tokens':10,'optimizer_step_applied':True,'full_token_loss_sum':2.,
         'optimization_loss_sum':2.2,'read_trace':['huge']*10000,'write_diagnostics':{'huge':[0]*10000}}
    data=fork.compact_update(row,entry,1,.01)
    parsed=json.loads(data)
    assert len(data)<fork.LOG_LIMIT and 'read_trace' not in parsed and 'write_diagnostics' not in parsed
    assert parsed['global_step']==48323 and parsed['original_schedule_step']==44227


def test_default_cli_preparation_never_constructs_a_model(tmp_path,monkeypatch):
    contract={'fixture':True}
    monkeypatch.setattr(fork,'prepare',lambda args:{'contract':contract,'source':{}})
    monkeypatch.setattr(fork.v7,'build_runner',lambda *a:pytest.fail('model constructed'))
    argv=['--fork-from-run',str(tmp_path/'parent'),'--fork-checkpoint',str(tmp_path/'parent.pt'),
        '--out',str(tmp_path/'out'),'--fork-mode','v8','--device','cuda:1',
        '--fork-checkpoint-sha256','a'*64,'--parent-config-sha256','b'*64,'--parent-contract-sha256','c'*64]
    result=fork.main(argv)
    assert result['model_loaded'] is False and result['gpu_work_started'] is False
    assert fork.parser().parse_args(argv).tail_updates == 12288
    with pytest.raises(ValueError,match='prepared-contract'):fork.main(argv+['--execute'])
    with pytest.raises(SystemExit):fork.main(argv+['--tail-updates','4096'])


def test_checkpoint_keeps_optimizer_rng_and_explicit_fork_cursor(tmp_path):
    runner=TinyV7Runner('R')
    optimizer=torch.optim.AdamW(runner.writer.parameters(),lr=3e-4,weight_decay=.01)
    update(runner,optimizer,'control')
    path=tmp_path/'fork.pt';contract={'mode':'control'};ledger={'attempted_updates':1}
    fork.save_checkpoint(path,runner,optimizer,contract,1,ledger,'cpu')
    saved=torch.load(path,map_location='cpu',weights_only=False)
    assert saved['step']==48323 and saved['fork_cursor']==1
    equal_nested(saved['optimizer'],optimizer.state_dict())
    assert set(saved['rng'])=={'python','torch'}
    with pytest.raises(FileExistsError):fork.save_checkpoint(path,runner,optimizer,contract,1,ledger,'cpu')


def test_initial_resource_timing_is_cuda_synchronized_and_stops_after_100(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda device: calls.append(('sync',str(device))))
    monkeypatch.setattr(torch.cuda, 'reset_peak_memory_stats', lambda device: calls.append(('reset',str(device))))
    for name, value in [('memory_allocated',10),('memory_reserved',20),
                        ('max_memory_allocated',30),('max_memory_reserved',40)]:
        monkeypatch.setattr(torch.cuda, name, lambda device, value=value: value)
    times = iter([2.,3.5,4.,5.])
    monkeypatch.setattr(fork.time, 'monotonic', lambda: next(times))
    started = fork.begin_update_timing(100, 'cuda:1')
    seconds, memory = fork.end_update_timing(100, 'cuda:1', started)
    assert calls == [('sync','cuda:1'),('reset','cuda:1'),('sync','cuda:1')]
    assert seconds == 1.5 and memory['cuda_synchronized']
    assert [memory[k] for k in ('allocated_bytes','reserved_bytes','peak_allocated_bytes','peak_reserved_bytes')] == [10,20,30,40]
    started = fork.begin_update_timing(101, 'cuda:1')
    seconds, memory = fork.end_update_timing(101, 'cuda:1', started)
    assert len(calls) == 3 and memory is None and seconds == 1.


def test_diagnostic_window_uses_position_weighting_and_explicit_control_nulls():
    seen = []
    gate = SimpleNamespace(
        window_diagnostics=lambda reset=False: (seen.append(reset) or {
            'eligible_two_slot_read_positions':10, 'mixed_selected_two_slot_read_positions':1,
            'abs_delta_sum':3., 'mixed_fraction':.1, 'mean_abs_delta':.3}),
        parameter_norms=lambda: {'wp_frobenius_norm':2., 'e_old_l2_norm':3., 'e_new_l2_norm':4.})
    measured = fork.diagnostic_window(SimpleNamespace(writer=SimpleNamespace(readout_gate=gate)), 'v8', 512)
    assert seen == [True] and measured['first_fork_step'] == 257 and measured['last_fork_step'] == 512
    assert measured['mixed_fraction'] == .1 and measured['mean_abs_delta'] == .3
    assert measured['wp_frobenius_norm'] == 2.
    control = fork.diagnostic_window(None, 'control', 513)
    assert control['first_fork_step'] == control['last_fork_step'] == 513
    assert control['mixed_fraction'] is None and control['mean_abs_delta'] is None
    assert control['wp_frobenius_norm'] is None and control['metric_status'] == 'not_collected_for_unmodified_control'


def test_execution_uses_actual_short_tail_checkpoints_windows_and_one_terminal_call(tmp_path, monkeypatch, capsys):
    updates = 1025
    tail, selection = fork.tail_selection(frozen_schedule(updates))
    out = tmp_path / 'run'
    out.mkdir()
    contract = {'schema':fork.SCHEMA, 'fork_mode':'control', 'parent_step':48322, **selection}
    digest = fork.v7.canonical(contract)
    fork.publish(out / 'preparation.json', {'contract_sha256':digest})
    writer = torch.nn.Linear(1,1)
    parent_optimizer = torch.optim.AdamW(writer.parameters(), lr=3e-4, weight_decay=.01)
    closed = []
    runner = SimpleNamespace(writer=writer,
        pilot=SimpleNamespace(base=torch.nn.Linear(1,1).requires_grad_(False)), close=lambda:closed.append(True))
    saved = {'writer':copy.deepcopy(writer.state_dict()), 'optimizer':copy.deepcopy(parent_optimizer.state_dict()),
             'rng':{'python':random.getstate(), 'torch':torch.get_rng_state()}}
    prepared = {'contract':contract, 'config':{}, 'saved':saved, 'worlds':[], 'manifest':{'dataset_sha256':'f'*64},
                'val_plan':{}, 'tail':tail, 'raw':{'train':[]}, 'drift':{}}
    args = SimpleNamespace(out=out, prepared_contract_sha256=digest, resume_fork=None,
                           device='cpu', fork_mode='control', fork_checkpoint_sha256='e'*64)
    monkeypatch.setattr(fork.v7, 'build_runner', lambda config:(runner, None))
    monkeypatch.setattr(fork.v7, 'record_task_update', lambda *a:None)
    monkeypatch.setattr(fork, 'scheduled_function', lambda mode: lambda *a, **k: {
        'optimizer_step_applied':False, 'target_tokens':1, 'full_token_loss_sum':1., 'optimization_loss_sum':1.})
    terminal = []
    def evaluate(*args):
        terminal.append(args[-1])
        return {'status':'complete'}
    monkeypatch.setitem(sys.modules, 'eval_v8_selector', SimpleNamespace(evaluate_fork_terminal=evaluate))
    fork.execute(args, prepared)
    rows = [json.loads(line) for line in (out/'train.jsonl').read_text().splitlines()]
    assert len(rows) == updates and [row['fork_step'] for row in rows] == list(range(1,updates+1))
    assert [row['fork_step'] for row in rows if 'readout_window' in row] == [256,512,768,1024,1025]
    assert sum('initial_update_resources' in row for row in rows) == 100
    assert len(capsys.readouterr().out.splitlines()) == 100
    assert sorted(p.name for p in (out/'checkpoints').iterdir()) == ['step_000000.pt','step_001024.pt','step_001025.pt']
    assert len(terminal) == 1 and terminal[0]['fork_updates'] == terminal[0]['fork_expected_updates'] == updates
    assert terminal[0]['fork_contract'] == contract and terminal[0]['fork_contract_sha256'] == digest
    summary = fork.read(out/'summary.json')
    assert summary['final_checkpoint'] == 'checkpoints/step_001025.pt'
    assert summary['shortfall_updates'] == 12288-updates and summary['final_step'] == 48322+updates
    assert closed == [True]
    with pytest.raises(RuntimeError, match='already attempted'):
        fork.execute(args, prepared)


def test_parent_shared_sources_fail_closed_but_document_unrelated_qwen38(tmp_path):
    shared = tmp_path / 'scripts' / 'v7_runtime.py'
    shared.parent.mkdir()
    shared.write_text('original', encoding='utf-8')
    ignored = 'src/looped_delta_ngram/train/qwen38/runtime.py'
    contract = {'sources': {'scripts/v7_runtime.py': fork.file_sha(shared), ignored: 'unrelated'}}
    receipt = fork.verify_parent_sources(contract, root=tmp_path)
    assert set(receipt['verified_files']) == {'scripts/v7_runtime.py'}
    assert set(receipt['excluded_files']) == {ignored}
    shared.write_text('changed', encoding='utf-8')
    with pytest.raises(ValueError, match='shared source differs'):
        fork.verify_parent_sources(contract, root=tmp_path)
    shared.unlink()
    with pytest.raises(ValueError, match='shared source differs'):
        fork.verify_parent_sources(contract, root=tmp_path)
    with pytest.raises(ValueError, match='unsafe'):
        fork.verify_parent_sources({'sources': {'../escape.py': 'a'}}, root=tmp_path)


def test_source_identity_requires_all_five_new_files(tmp_path, monkeypatch):
    monkeypatch.setattr(fork, '__file__', str(tmp_path / 'v8_fork_training.py'))
    monkeypatch.setattr(fork.v7, 'ROOT', tmp_path)
    monkeypatch.setattr(fork.v7, 'source_fingerprints', lambda: {})
    for name in ('train_v8.py', 'v8_fork_training.py', 'v8_readout.py', 'v8_raw_lm.py'):
        (tmp_path / name).write_text('fixture', encoding='utf-8')
    with pytest.raises(ValueError, match='eval_v8_selector'):
        fork.source_identity()
    (tmp_path / 'eval_v8_selector.py').write_text('fixture', encoding='utf-8')
    with pytest.raises(ValueError, match='shared scoring source'):
        fork.source_identity()
    scoring = tmp_path / 'src' / 'looped_delta_ngram' / 'memory_qa_scoring.py'
    scoring.parent.mkdir(parents=True)
    scoring.write_text('fixture', encoding='utf-8')
    assert len(fork.source_identity()['files']) == 6


def test_terminal_drift_requires_frozen_inputs_before_a_model():
    args = SimpleNamespace(drift_plan=None, pool=None, pool_manifest=None,
                           historical_drift_plan=None, evaluation_dataset=None)
    with pytest.raises(ValueError, match='terminal drift requires'):
        fork.prepare_drift(args, [], 'unused')


def test_terminal_drift_binds_every_input_hash_and_rejects_changed_scope(tmp_path, monkeypatch):
    import eval_v7_campaign as campaign
    import eval_v5_natural_drift as natural
    from eval_hotpot_natural_drift import THRESHOLDS
    paths = [tmp_path / name for name in ('plan', 'pool', 'manifest')]
    for path in paths:
        path.write_text(path.name, encoding='utf-8')
    args = SimpleNamespace(drift_plan=paths[0], pool=paths[1], pool_manifest=paths[2],
                           historical_drift_plan=None, evaluation_dataset=None)
    plan = {'plan_sha256': 'frozen', 'thresholds': dict(THRESHOLDS),
            'total_segments': 256, 'total_tokens': 32768}
    monkeypatch.setattr(campaign, 'read_frozen_plan', lambda *args: plan)
    monkeypatch.setattr(natural, 'validate_pool', lambda *args: ([], {'fixture': True}))
    verified = []
    monkeypatch.setattr(campaign, 'verify_drift_plan', lambda *args: verified.append(args))
    receipt = fork.prepare_drift(args, [], 'worlds')
    assert len(verified) == 1 and receipt['verified_before_model_load']
    assert receipt['metadata']['file_sha256'] == {
        key: fork.file_sha(receipt['metadata'][key])
        for key in ('plan_path', 'pool_path', 'pool_manifest_path')}
    plan['total_segments'], plan['total_tokens'] = 192, 24576
    with pytest.raises(ValueError, match='32768'):
        fork.prepare_drift(args, [], 'worlds')
    plan['total_segments'], plan['total_tokens'], plan['thresholds'] = 256, 32768, {}
    with pytest.raises(ValueError, match='thresholds'):
        fork.prepare_drift(args, [], 'worlds')


def test_actual_qwen_write_and_v8_scheduled_update_with_checkpointing():
    from looped_delta_ngram.memory.v4 import KeyFrequency
    from test_v6_runtime import tiny_runner, question
    from v7_runtime import attach_v7
    from v8_readout import attach_v8

    runners = [tiny_runner('R', recompute=enabled) for enabled in (False, True)]
    try:
        source = world(0, blocks=['A red key.', 'A blue key.'], questions=[question()])
        entry = {'step': 44227, 'stage_index': 0, 'stage': 'continuous_qa_raw',
                 'warmup': False, 'update_kind': 'qa', 'questions': [
                     {'world_id': source['id'], 'question_id': 'q'}], 'qa_step': 35382}
        results = []
        for runner in runners:
            runner.memory.frequencies = KeyFrequency(1, {})
            attach_v7(runner, code_dim=4, write_mode='fixed_bias_corrected_ema',
                      next_token_feature='first_input_then_output')
            optimizer = torch.optim.AdamW([p for p in runner.writer.parameters() if p.requires_grad],
                                           lr=3e-4, weight_decay=.01)
            attachment = attach_v8(runner)
            fork.add_new_parameters(optimizer, attachment['new_parameters'])
            fork.reset_diagnostic_window(runner, 'v8')
            base = {name: value.detach().clone() for name, value in runner.pilot.base.named_parameters()}
            state = runner.write_world(source)
            assert any(len(slots) == 2 for slots in state.appearance_slots.values())
            del state
            before = runner.writer.readout_gate.context_projection.weight.detach().clone()
            result = fork.scheduled_function('v8')(runner, optimizer, entry, {source['id']: source},
                {(source['id'], 'q'): source['questions'][0]}, {}, arm='R', audit=True)
            assert result['optimizer_step_applied']
            assert result['questions'][0]['format_diagnostics']['two_slot_reads'] > 0
            assert result['aux_loss_sum'] > 0
            assert result['optimization_loss_sum'] == pytest.approx(
                result['full_token_loss_sum'] + result['aux_loss_sum'], rel=2e-6)
            assert not torch.equal(before, runner.writer.readout_gate.context_projection.weight)
            diagnostic = fork.diagnostic_window(runner, 'v8', 1)
            assert diagnostic['eligible_two_slot_read_positions'] == result['questions'][0]['format_diagnostics']['two_slot_reads']
            assert diagnostic['mixed_fraction'] is not None and diagnostic['mean_abs_delta'] >= 0
            assert diagnostic['wp_frobenius_norm'] > 0
            assert runner._v8_qa_context is None
            assert all(p.grad is None and torch.equal(base[name], p)
                       for name, p in runner.pilot.base.named_parameters())
            assert not list(runner.pilot.base.model.layers[1]._forward_pre_hooks)
            results.append(result)
        assert results[0]['optimization_loss_sum'] == pytest.approx(results[1]['optimization_loss_sum'], rel=2e-6)
        for name, value in runners[0].writer.state_dict().items():
            torch.testing.assert_close(value, runners[1].writer.state_dict()[name], atol=2e-6, rtol=2e-5, msg=name)
    finally:
        for runner in runners:
            runner.close()
