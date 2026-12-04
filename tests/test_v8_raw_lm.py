"""Real CPU Qwen raw reads: explicit aux graphs, causal writes and replay parity."""
import copy
import os
from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(os.environ.get('V8_TEST_REPO_ROOT', Path(__file__).resolve().parents[1]))
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts'), str(ROOT / 'tests')]

from looped_delta_ngram.memory.v4 import KeyFrequency
from test_v6_runtime import tiny_runner
from test_v7_raw_lm import data, episode, gradients
from v7_runtime import attach_v7
from v8_readout import attach_v8, observe_v8_reads
import train_v7_curriculum as training
import v7_raw_lm as legacy
import v8_fork_training as fork
import v8_raw_lm as raw

OLD_PARAMETERS = ('bias_mixed', 'bias_occurrence', 'rho_a', 'tau')


@pytest.fixture(scope='module', autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def build(*, inner=False, v8=True, lr=0.):
    runner = tiny_runner('R', recompute=inner)
    runner.memory.frequencies = KeyFrequency(1, {})
    attach_v7(runner, code_dim=4, write_mode='fixed_bias_corrected_ema',
              next_token_feature='first_input_then_output')
    runner.memory.budget = 10000.
    runner.cache_sources = 0
    runner.sources.clear()
    optimizer = torch.optim.AdamW([p for p in runner.writer.parameters() if p.requires_grad],
                                 lr=lr, weight_decay=.01)
    if v8:
        attached = attach_v8(runner)
        fork.add_new_parameters(optimizer, attached['new_parameters'])
    return runner, optimizer


def compare_gradients(left, right, *, scale=1.):
    a, b = gradients(left), gradients(right)
    assert a.keys() == b.keys()
    for name in a:
        if a[name] is None:
            assert b[name] is None, name
        else:
            torch.testing.assert_close(a[name] * scale, b[name], atol=3e-6, rtol=4e-5, msg=name)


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


def test_raw_updates_new_selector_preserves_chronology_and_never_uses_old_bias_gamma():
    runner, optimizer = build(inner=True, lr=3e-4)
    native, write = runner.native, runner.memory.write_block
    reads, writes, first_values, observations = [], [], [], []
    before_base = {name: p.detach().clone() for name, p in runner.pilot.base.named_parameters()}
    before_old = {name: getattr(runner.writer.readout_gate, name).detach().clone() for name in OLD_PARAMETERS}
    before_new = runner.writer.readout_gate.context_projection.weight.detach().clone()

    def read(state, ids, *args, **kwargs):
        if not runner._gate_encoding_depth:
            reads.append((state.commits['D1'], tuple(ids)))
        return native(state, ids, *args, **kwargs)

    def record_write(state, ids, *args, **kwargs):
        writes.append(tuple(ids))
        result = write(state, ids, *args, **kwargs)
        if not first_values:
            first_values.extend(result.delta.values())
            for value in first_values:
                value.retain_grad()
        return result

    runner.native, runner.memory.write_block = read, record_write
    try:
        item = data(runner, blocks=4)
        with observe_v8_reads(runner, observations.append):
            row = raw.raw_train_update(runner, optimizer, item, prediction_block_tokens=16,
                prefix_tokens=4, checkpoint_reader=True, lm_head_chunk_tokens=5)
        ids = item['articles'][0]['token_ids']
        assert reads == [(1, tuple(ids[12:31])), (2, tuple(ids[28:47])), (3, tuple(ids[44:63]))]
        assert writes == [tuple(ids[:16]), tuple(ids[16:32]), tuple(ids[32:48])]
        assert row['schema'] == raw.UPDATE_SCHEMA and row['target_tokens'] == row['measurement_tokens'] == 48
        assert row['two_slot_reads'] > 0 and row['aux_loss_sum'] > 0
        assert row['optimization_loss_sum'] == pytest.approx(row['raw_loss_sum'] + row['aux_loss_sum'], rel=2e-6)
        assert row['full_token_loss_sum'] == row['raw_loss_sum']
        assert row['full_ce_nats_per_token'] == row['raw_loss_sum'] / 48
        assert row['optimizer_step_applied'] and row['backward_calls'] == 1
        assert row['question_exposures'] == 0 and row['questions'] == []
        assert len(observations) == 3  # Outer/inner/head replay records no second observation.
        assert sum(int(o['two_slots'].sum()) for o in observations) == row['two_slot_reads']
        assert any(v.grad is not None and v.grad.abs().sum() > 0 for v in first_values)
        assert not torch.equal(before_new, runner.writer.readout_gate.context_projection.weight)
        for name in OLD_PARAMETERS:
            parameter = getattr(runner.writer.readout_gate, name)
            assert parameter.grad is None and torch.equal(before_old[name], parameter)
        assert all(p.grad is None and torch.equal(before_base[name], p)
                   for name, p in runner.pilot.base.named_parameters())
        assert runner._v8_qa_context is None
        assert not list(runner.pilot.base.model.layers[1]._forward_pre_hooks)
    finally:
        runner.close()


@pytest.mark.parametrize('inner,outer,head_chunk', [
    (False, True, None), (True, False, None), (True, True, None),
    (False, True, 5), (True, True, 5)])
def test_explicit_aux_survives_inner_outer_and_head_replay_exactly_once(inner, outer, head_chunk):
    direct, direct_opt = build()
    replay, replay_opt = build(inner=inner)
    try:
        item = data(direct, blocks=4)
        options = dict(prediction_block_tokens=16, prefix_tokens=4, clip_norm=1e6)
        left = raw.raw_train_update(direct, direct_opt, item, checkpoint_reader=False, **options)
        right = raw.raw_train_update(replay, replay_opt, item, checkpoint_reader=outer,
                                    lm_head_chunk_tokens=head_chunk, **options)
        for key in ('target_tokens', 'measurement_tokens', 'two_slot_reads', 'source_write_calls',
                    'source_written_tokens', 'gate', 'top1_correct_tokens', 'backward_calls'):
            assert left[key] == right[key], key
        for key in ('raw_loss_sum', 'aux_loss_sum', 'optimization_loss_sum', 'optimization_nats_per_target_token'):
            assert left[key] == pytest.approx(right[key], rel=3e-7), key
        assert right['aux_loss_sum'] > 0
        compare_gradients(direct, replay)
        assert right['two_slot_reads'] == sum(r.get('two_slot_reads', 0) for r in right['raw_blocks'])
    finally:
        direct.close()
        replay.close()


def test_group_uses_one_raw_token_denominator_for_ce_and_auxiliary():
    combined, combined_opt = build(inner=True)
    separate, separate_opt = build(inner=True)
    try:
        items = [data(combined, blocks=2, identity='short'), data(combined, blocks=4, identity='long')]
        options = dict(prediction_block_tokens=16, prefix_tokens=4, checkpoint_reader=True,
                       lm_head_chunk_tokens=5, clip_norm=1e6, loss_weight=.3)
        grouped = raw.raw_train_update(combined, combined_opt, items, **options)
        parts, snapshots = [], []
        for item in items:
            parts.append(raw.raw_train_update(separate, separate_opt, item, **options))
            snapshots.append(gradients(separate))
        assert grouped['target_tokens'] == 64 and grouped['backward_calls'] == 1
        assert grouped['raw_loss_sum'] == pytest.approx(sum(p['raw_loss_sum'] for p in parts), rel=2e-7)
        assert grouped['aux_loss_sum'] == pytest.approx(sum(p['aux_loss_sum'] for p in parts), rel=2e-7)
        assert grouped['optimization_nats_per_target_token'] == pytest.approx(
            .3 * (grouped['raw_loss_sum'] + grouped['aux_loss_sum']) / 64, rel=2e-6)
        for name, actual in gradients(combined).items():
            a, b = (g[name] for g in snapshots)
            if actual is None:
                assert a is None and b is None, name
            else:
                expected = torch.zeros_like(actual) if a is None else a * 16 / 64
                expected = expected + (torch.zeros_like(actual) if b is None else b * 48 / 64)
                torch.testing.assert_close(actual, expected, atol=3e-6, rtol=4e-5, msg=name)
    finally:
        combined.close()
        separate.close()


def test_loss_weight_scales_both_objective_terms_but_neither_measurement():
    full, full_opt = build(inner=True)
    weighted, weighted_opt = build(inner=True)
    try:
        item = data(full, blocks=4)
        options = dict(prediction_block_tokens=16, prefix_tokens=4, clip_norm=1e6)
        left = raw.raw_train_update(full, full_opt, item, loss_weight=1., **options)
        right = raw.raw_train_update(weighted, weighted_opt, item, loss_weight=.25, **options)
        assert left['raw_loss_sum'] == right['raw_loss_sum']
        assert left['aux_loss_sum'] == right['aux_loss_sum'] > 0
        assert right['optimization_loss_sum'] == left['optimization_loss_sum'] / 4
        assert right['weighted_aux_loss_sum'] == right['aux_loss_sum'] / 4
        assert right['target_tokens'] == left['target_tokens']
        compare_gradients(full, weighted, scale=.25)
    finally:
        full.close()
        weighted.close()


def test_zero_weight_clears_stale_gradients_without_adamw_decay():
    runner, optimizer = build(inner=True, lr=.1)
    try:
        before = copy.deepcopy(runner.writer.state_dict())
        for p in runner.writer.parameters():
            if p.requires_grad:
                p.grad = torch.ones_like(p)
        row = raw.raw_train_update(runner, optimizer, data(runner, blocks=4),
            prediction_block_tokens=16, prefix_tokens=4, loss_weight=0.)
        assert row['raw_loss_sum'] > 0 and row['aux_loss_sum'] > 0
        assert row['optimization_loss_sum'] == 0 and row['writer_gradient_norm_before_clip'] == 0
        assert not row['optimizer_step_applied'] and not optimizer.state
        equal_nested(before, runner.writer.state_dict())
        assert all(getattr(runner.writer.readout_gate, name).grad is None for name in OLD_PARAMETERS)
    finally:
        runner.close()


def schedule_data(runner):
    warmup = runner.pilot.ids(' A red key. A blue book. ' * 20)[:256]
    targets = runner.pilot.ids(' A blue key. A.')
    item = episode([warmup, targets], event=True)
    entry = {'step': 44230, 'update_kind': 'raw_lm', 'episode_ids': [item['id']],
             'raw_loss_weight': .5, 'raw_ordinal': 17}
    return item, entry


def test_fork_raw_dispatch_changes_only_v8_and_control_retains_parent_adam_bitwise():
    control, control_opt = build(v8=False, lr=3e-4)
    restored, _ = build(v8=False, lr=3e-4)
    v8, _ = build(v8=False, lr=3e-4)
    try:
        warmup = data(control, blocks=4)
        legacy.raw_train_update(control, control_opt, warmup, prediction_block_tokens=16, prefix_tokens=4)
        saved = copy.deepcopy({'writer': control.writer.state_dict(), 'optimizer': control_opt.state_dict()})
        saved_before = copy.deepcopy(saved)
        restored_opt = fork.restore_writer_optimizer(restored, saved)
        v8_opt = fork.restore_writer_optimizer(v8, saved)
        attached = attach_v8(v8)
        fork.add_new_parameters(v8_opt, attached['new_parameters'])
        equal_nested(control_opt.state_dict(), restored_opt.state_dict())
        item, entry = schedule_data(control)
        old_raw, old_scheduled = training.raw_train_update, training.scheduled_update
        update = fork.scheduled_function('v8')
        assert fork.scheduled_function('control') is old_scheduled
        original = old_scheduled(control, control_opt, entry, {}, {}, {item['id']: item}, arm='R', audit=False)
        copied = fork.scheduled_function('control')(restored, restored_opt, entry, {}, {},
            {item['id']: item}, arm='R', audit=False)
        changed = update(v8, v8_opt, entry, {}, {}, {item['id']: item}, arm='R', audit=False)
        equal_nested(control.writer.state_dict(), restored.writer.state_dict())
        equal_nested(control_opt.state_dict(), restored_opt.state_dict())
        equal_nested(saved, saved_before)
        assert original['raw_loss_sum'] == copied['raw_loss_sum']
        assert changed['schema'] == raw.UPDATE_SCHEMA and changed['aux_loss_sum'] > 0
        assert changed['optimization_loss_sum'] == pytest.approx(
            .5 * (changed['raw_loss_sum'] + changed['aux_loss_sum']), rel=2e-6)
        assert training.raw_train_update is old_raw and training.scheduled_update is old_scheduled
        assert all(getattr(v8.writer.readout_gate, name).grad is None for name in OLD_PARAMETERS)
    finally:
        control.close()
        restored.close()
        v8.close()
