"""Multi-lane right-padded [B,T] parity, seating, prefix endpoints and evaluation."""
from contextlib import contextmanager
from dataclasses import replace
from datetime import timedelta
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from looped_delta_ngram.qwen38.mean_slot import cli, evaluation, prepare as prep, pressure, runtime, training
from looped_delta_ngram.qwen38.mean_slot.adjoint import DirectBackward, MultiTensorAdjointBridge, StreamingAdjointBackward
from looped_delta_ngram.qwen38.mean_slot.backend import NativeForwardFrame, merge_expert_indices, merge_read_views
from looped_delta_ngram.qwen38.mean_slot.distributed import DistributedTopology, run_distributed_update
from looped_delta_ngram.qwen38.mean_slot.readout_binding import ScopedMeanSlotReadout
from looped_delta_ngram.qwen38.mean_slot.schedule import (
    QueryBlock, QueryInput, SourceInput, UpdatePlan, WriteBlock, make_qa_trajectory, run_optimizer_update,
)
from native_collective_fixture import CollectiveRuntime, qa_record, raw_records, validation_records
from test_native_preparation import NativeTokenizer, fixture_bundle
from test_native_runtime import binding as tiny_binding


@pytest.fixture(autouse=True)
def single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_model_binding_admits_right_padded_batches_and_rejects_bad_masks():
    bound = tiny_binding('BT')
    ids = torch.tensor([[1, 2, 3, 6], [4, 5, 0, 0]], dtype=torch.long)
    attention = torch.tensor([[True, True, True, True], [True, True, False, False]])
    address = torch.tensor([[False, True, True, True], [False, True, False, False]])
    write = address.clone()
    zeros = torch.zeros(2, 4, 2560)
    source_frame = NativeForwardFrame(
        ids, attention, address, None, write, write, 0, owner_ids=(0, 1),
    )
    bound.source_forward(source_frame, zeros)
    _, positions, causal, _ = bound.model.calls[-1]
    assert positions.tolist() == [[0, 1, 2, 3], [0, 1, 2, 3]]
    assert causal.shape == (2, 1, 4, 4)

    # All-trailing pad column (max real length < T) must fail closed.
    trailing_pad = replace(
        source_frame,
        attention_mask=torch.tensor([[True, True, False, False], [True, False, False, False]]),
        address_mask=torch.tensor([[False, True, False, False], [False, False, False, False]]),
        write_mask=torch.tensor([[False, True, False, False], [False, False, False, False]]),
        feature_mask=torch.tensor([[False, True, False, False], [False, False, False, False]]),
    )
    with pytest.raises(ValueError, match='right padding'):
        bound.source_forward(trailing_pad, zeros)

    # Left padding and interior gaps must fail closed.
    for bad_attention in (
        torch.tensor([[False, True, True, True], [True, True, True, True]]),
        torch.tensor([[True, False, True, True], [True, True, True, True]]),
        torch.tensor([[False, False, False, False], [True, True, True, True]]),
    ):
        bad = replace(
            source_frame,
            attention_mask=bad_attention,
            address_mask=torch.zeros_like(bad_attention),
            write_mask=torch.zeros_like(bad_attention),
            feature_mask=torch.zeros_like(bad_attention),
        )
        with pytest.raises(ValueError, match='right padding'):
            bound.source_forward(bad, zeros)

    # Address mask on right-padded position must fail closed.
    bad_address = replace(
        source_frame,
        address_mask=torch.tensor([[False, True, True, False], [False, True, True, False]]),
    )
    with pytest.raises(ValueError, match='address_mask'):
        bound.source_forward(bad_address, zeros)

    # Unmasked query label on right-padded position must fail closed.
    good_labels = torch.tensor([[-100, 2, 3, 6], [-100, 5, -100, -100]], dtype=torch.long)
    query_frame = NativeForwardFrame(
        ids, attention, attention, good_labels,
        torch.zeros_like(attention), torch.zeros_like(attention), 0, owner_ids=(0, 1),
    )
    losses = bound.query_forward(query_frame, zeros)
    assert losses.shape == (2, 4)
    assert losses[0, 0].item() == 0.0 and losses[1, 2].item() == 0.0 and losses[1, 3].item() == 0.0

    bad_labels = torch.tensor([[-100, 2, 3, 6], [-100, 5, 2, -100]], dtype=torch.long)
    with pytest.raises(ValueError, match='-100'):
        bound.query_forward(replace(query_frame, labels=bad_labels), zeros)

    with pytest.raises(ValueError, match='owner_ids'):
        _ = NativeForwardFrame(ids, attention, address, None, write, write, 0).lane_owners


def _unequal_four_trajectories():
    specs = [
        ('lane-a', ((1, 2, 3, 4, 5), (2, 4, 1), (3, 1, 4, 2, 5, 3, 1)), (8, 4, 2), (2, 1, 0), 'memory'),
        ('lane-b', ((5, 1), (3, 2, 5, 4, 1, 2), (4, 3)), (9, 1), (3, 2, 1, 0), 'unknown'),
        ('lane-c', ((2, 3, 1, 5, 4, 2, 1, 3), (1, 5), (5, 2, 4, 1)), (10, 3, 1, 4), (4, 0), 'common'),
        ('lane-d', ((4, 1, 2), (5, 3, 2, 1), (1, 4, 3, 5, 2)), (8, 2), (1, 3, 0), 'memory'),
    ]
    return tuple(
        make_qa_trajectory(tid, blocks, prompt, target, world_id='world-' + tid, question_kind=kind)
        for tid, blocks, prompt, target, kind in specs
    )


def _serial_single_lane_execution(backend, trajectories):
    """Execute every trajectory strictly one lane at a time for exact reference comparison."""
    states = [backend.create_state(item.id) for item in trajectories]
    steps = len(trajectories[0].operations) - 1
    for step in range(steps):
        next_states = []
        for state, traj in zip(states, trajectories):
            inp = (SourceInput(traj.id, state, traj.operations[step]),)
            with torch.no_grad():
                enc = backend.source_batch(inp)
            next_states.append(backend.write_batch(inp, enc)[0])
        states = next_states
    results = []
    for state, traj in zip(states, trajectories):
        q_inp = (QueryInput(traj.id, state, traj.operations[-1]),)
        results.append(backend.query_batch(q_inp)[0])
    return states, results


def test_multilane_source_write_query_and_gradients_match_single_lane_exactly():
    trajectories = _unequal_four_trajectories()
    plan = UpdatePlan('qa', trajectories)

    # 1. Exact step-by-step source, memory, loss and gradient comparison (B=1 vs B=2 vs B=4).
    serial_rt = CollectiveRuntime()
    batch2_rt = CollectiveRuntime()
    batch4_rt = CollectiveRuntime()
    try:
        serial_backend = serial_rt.backend_factory()
        serial_states, serial_queries = _serial_single_lane_execution(serial_backend, trajectories)
        total_targets = sum(item.target_count for item in serial_queries)
        serial_loss = sum(item.loss_sum for item in serial_queries) / total_targets
        serial_loss.backward()
        assert serial_rt.model.statistics['source'] == 12
        assert serial_rt.model.statistics['query'] == 4

        # B=2: two 2-lane waves per step + query_batch_size=2 streaming adjoint.
        bridge2 = MultiTensorAdjointBridge()
        backend2 = batch2_rt.backend_factory(bridge=bridge2)
        opt2 = torch.optim.AdamW(batch2_rt.module.parameters(), lr=3e-4, weight_decay=0.01)
        # Run first pair and second pair in 2-lane source waves to check B=2 encoding & query chunking.
        states2 = [backend2.create_state(item.id) for item in trajectories]
        for step in range(3):
            updated = []
            for start in (0, 2):
                pair = tuple(
                    SourceInput(trajectories[idx].id, states2[idx], trajectories[idx].operations[step])
                    for idx in range(start, start + 2)
                )
                with torch.no_grad():
                    enc2 = backend2.source_batch(pair)
                updated.extend(backend2.write_batch(pair, enc2))
            states2 = updated
        assert batch2_rt.model.statistics['source'] == 6

        for s1, s2 in zip(serial_states, states2):
            torch.testing.assert_close(s1.memory.native.rows.delta, s2.memory.native.rows.delta, atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(s1.memory.unigram.rows.delta, s2.memory.unigram.rows.delta, atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(s1.memory.native.masks, s2.memory.native.masks, atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(s1.memory.unigram.masks, s2.memory.unigram.masks, atol=1e-6, rtol=1e-6)

        # B=4: full 4-lane update with StreamingAdjointBackward(query_batch_size=4) vs query_batch_size=1.
        opt_ref = torch.optim.AdamW(serial_rt.module.parameters(), lr=3e-4, weight_decay=0.01)
        opt_ref.zero_grad(set_to_none=True)
        serial_rt.model.statistics.update(forwards=0, backwards=0, source=0, query=0)
        bridge_b1 = MultiTensorAdjointBridge()
        # Compare StreamingAdjointBackward with query_batch_size=1 vs query_batch_size=4 on the 4-trajectory plan.
        # Note: in plan, source_batch already sees 4 lanes; compare against 4-lane query_batch_size=4 AND serial grads!
        opt4 = torch.optim.AdamW(batch4_rt.module.parameters(), lr=3e-4, weight_decay=0.01)
        bridge4 = MultiTensorAdjointBridge()
        applied4 = run_optimizer_update(
            plan, batch4_rt.backend_factory(bridge=bridge4), opt4,
            backward=StreamingAdjointBackward(bridge4, query_batch_size=4), clip_norm=1.0,
        )
        assert batch4_rt.model.statistics['source'] == 3
        assert batch4_rt.model.statistics['query'] == 1
        assert batch4_rt.model.statistics['backwards'] == 1
        torch.testing.assert_close(applied4.execution.normalized_loss, serial_loss.detach(), atol=1e-6, rtol=1e-6)

        # Apply the same clip + AdamW step to serial_rt from the strictly single-lane gradients!
        serial_rt_step = CollectiveRuntime()
        try:
            opt_serial = torch.optim.AdamW(serial_rt_step.module.parameters(), lr=3e-4, weight_decay=0.01)
            sb = serial_rt_step.backend_factory()
            _, sq = _serial_single_lane_execution(sb, trajectories)
            sloss = sum(item.loss_sum for item in sq) / sum(item.target_count for item in sq)
            sloss.backward()
            snorm = float(torch.nn.utils.clip_grad_norm_(list(serial_rt_step.module.parameters()), 1.0))
            opt_serial.step()
            assert snorm == pytest.approx(applied4.gradient_norm, rel=1e-5, abs=1e-6)
            for (name, p_serial), (_, p_batch4) in zip(
                serial_rt_step.module.named_parameters(), batch4_rt.module.named_parameters()
            ):
                torch.testing.assert_close(p_batch4, p_serial, atol=1e-6, rtol=1e-6, msg=name)
        finally:
            serial_rt_step.close()
    finally:
        serial_rt.close()
        batch2_rt.close()
        batch4_rt.close()


def test_prepare_and_pressure_support_multilane_qa_seating_without_changing_single_lane(tmp_path, monkeypatch):
    bundle = fixture_bundle()
    # Expand each length bucket so 8-question and 16-question synchronous groups remain nonempty.
    families = ('babi_qa1', 'controlled_relation_time', 'hotpotqa')
    worlds = [row for row in bundle['worlds'] if row['split'] != 'train']
    train_worlds = []
    for index, length in enumerate([4] * 17 + [129] * 16):
        wid = f'train-wide-{index}'
        train_worlds.append({
            'id': wid, 'group_id': wid + '-group', 'split': 'train', 'family': families[index % 3],
            'blocks': ['s' * length],
            'questions': [{'id': wid + '-q', 'question': 'Where?', 'answer': 'here',
                           'needs_recall': True, 'recall': ['It is here.'], 'kind': 'memory'}],
        })
    refs = [{'world_id': w['id'], 'question_id': w['questions'][0]['id']} for w in train_worlds[:32]]
    wide_bundle = {
        **bundle,
        'worlds': train_worlds[:32] + worlds,
        'qa_entries': [{'questions': refs[i:i + 4]} for i in range(0, 32, 4)],
    }
    monkeypatch.setattr(prep, 'read_frozen_bundle', lambda config: wide_bundle)

    for lanes, expected_retained, expected_steps in ((1, 28, 7), (2, 24, 3), (4, 16, 1)):
        out = tmp_path / f'prepared_lanes_{lanes}'
        manifest = prep.prepare(
            {'planned_endpoint_updates': 11, 'qa_trajectories_per_update': lanes},
            out, tokenizer=NativeTokenizer(),
        )
        assert manifest['recipe']['qa_trajectories_per_update'] == lanes
        assert manifest['qa']['retained_questions'] == expected_retained
        assert manifest['qa']['synchronous_qa_steps'] == expected_steps
        assert manifest['qa']['planned_prefixes']['question_exposures'] == 9 * 4 * lanes
        ranks = [prep.load_prepared(out, rank) for rank in range(4)]
        assert all(rank.recipe.qa_trajectories_per_update == lanes for rank in ranks)
        for rank in range(4):
            loaded_train = pressure.load_training_data(out, rank)
            assert loaded_train.sha256 == ranks[rank].data.sha256
        for _ in range(11):
            plans = [rank.stream.peek() for rank in ranks]
            assert all(prep.plan_signature(plan) == prep.plan_signature(plans[0]) for plan in plans)
            if plans[0].kind == 'qa':
                assert all(len(plan.trajectories) == lanes for plan in plans)
                op_counts = {len(traj.operations) for plan in plans for traj in plan.trajectories}
                assert len(op_counts) == 1
            for rank in ranks:
                rank.stream.commit()


def test_training_config_defaults_query_batch_to_lanes_and_admits_prefix_endpoints(tmp_path, monkeypatch):
    cfg_default = training.training_config({'planned_endpoint_updates': 10})
    assert cfg_default['query_batch_size'] == 1
    assert 'qa_trajectories_per_update' not in cfg_default
    assert 'eval_batch_size' not in cfg_default

    cfg_b2 = training.training_config({'planned_endpoint_updates': 10, 'qa_trajectories_per_update': 2, 'eval_batch_size': 2})
    assert cfg_b2['query_batch_size'] == 2
    assert cfg_b2['qa_trajectories_per_update'] == 2
    assert cfg_b2['eval_batch_size'] == 2

    for bad_key, bad_val in (
        ('qa_trajectories_per_update', 0),
        ('qa_trajectories_per_update', True),
        ('eval_batch_size', 0),
        ('eval_batch_size', '2'),
    ):
        with pytest.raises(ValueError, match='positive integer'):
            training.training_config({'planned_endpoint_updates': 10, bad_key: bad_val})

    # Verify CLI parsing passes --qa-trajectories-per-update and --eval-batch-size cleanly.
    parsed = cli.parser().parse_args([
        'train', '--config', 'c.json', '--out', 'out',
        '--qa-trajectories-per-update', '2', '--eval-batch-size', '4',
    ])
    assert parsed.qa_trajectories_per_update == 2 and parsed.eval_batch_size == 4


def _irregular_unequal_prompt_records():
    records = []
    markers = ((8, 9, 10, 8, 9), (9, 10, 8, 10, 9), (8, 9, 10, 8, 10))
    for blocks, group_markers in zip((1, 2, 3), markers):
        for offset, marker in enumerate(group_markers):
            prompt = [marker] + [4] * (1 + (offset % 3))
            rec = qa_record(len(records), blocks=blocks, marker=marker)
            rec['prompt_ids'] = prompt
            rec['source_blocks'] = [[1 + ((i + j + offset) % 5) for j in range(2 + ((i + offset) % 4))]
                                    for i in range(blocks)]
            records.append(rec)
    return records


@pytest.mark.parametrize('expert', [False, True])
def test_batched_evaluation_matches_single_lane_generations_and_cuts_forwards(expert):
    records = _irregular_unequal_prompt_records()
    baseline_rt = CollectiveRuntime()
    try:
        rows_b1, summary_b1 = evaluation.evaluate_records(
            baseline_rt, records, expert_fallback=expert, batch_size=1,
        )
        stats_b1 = dict(baseline_rt.model.statistics)
    finally:
        baseline_rt.close()

    for batch_size in (2, 4):
        rt = CollectiveRuntime()
        try:
            rows_b, summary_b = evaluation.evaluate_records(
                rt, records, expert_fallback=expert, batch_size=batch_size,
            )
            stats_b = dict(rt.model.statistics)
        finally:
            rt.close()
        assert [row['id'] for row in rows_b] == [row['id'] for row in rows_b1]
        for r1, rb in zip(rows_b1, rows_b):
            for key in ('text', 'tokens', 'tokens_including_eos', 'completed', 'truncated',
                        'finish_reason', 'first_eos_step', 'prompt_tokens', 'generated_tokens',
                        'first_generated_token_id'):
                assert rb['generation'][key] == r1['generation'][key]
            assert rb['score'] == r1['score']
        assert summary_b['normalized_em_macro'] == summary_b1['normalized_em_macro']
        assert stats_b['source'] < stats_b1['source']
        assert stats_b['logits'] < stats_b1['logits']
        if expert:
            assert stats_b['expert'] < stats_b1['expert']


def _collective_multilane_worker(rank, rendezvous, destination):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=4, timeout=timedelta(seconds=300))
    topology = DistributedTopology(expert_parallel_size=4)
    rt1 = CollectiveRuntime(topology=topology, collectives=True)
    rt2 = CollectiveRuntime(topology=topology, collectives=True)
    try:
        # 1. 4-rank EP=4 training update equivalence: B=2 per rank (8 questions/step) vs two B=1 updates?
        # Even stronger: test 4-rank EP=4 multi-lane update + prefix endpoint admission + batched VAL320!
        records = _irregular_unequal_prompt_records()
        rows_1, _ = evaluation.evaluate_records(rt1, records, expert_fallback=True, batch_size=1)
        rows_2, summary_2 = evaluation.evaluate_records(rt2, records, expert_fallback=True, batch_size=2)
        assert [r['generation']['tokens_including_eos'] for r in rows_2] == [
            r['generation']['tokens_including_eos'] for r in rows_1
        ]
        assert summary_2['eval_batch_size'] == 2
        assert rt2.model.statistics['forwards'] < rt1.model.statistics['forwards']

        # 2. Prefix endpoint (< prepared planned_endpoint_updates) accepted; (> prepared) rejected!
        target = Path(destination)
        online = dict(budget=0.3, native_state_cap=0.1, accumulation='float32')
        rt2.identity = dict(
            model='native_collective_fixture', precision='float32',
            online_policy=online, online_policy_sha256=runtime.identity_sha(online),
        )
        patch = pytest.MonkeyPatch()
        @contextmanager
        def build(config, **kwargs):
            yield rt2
        patch.setattr(runtime, 'build_runtime', build)
        patch.setattr(prep, 'load_prepared', lambda *_: SimpleNamespace(
            prepared=dict(planned_endpoint_updates=10), stream=rt2.session().stream,
        ))
        patch.setattr(prep, 'load_evaluation_records', lambda *_: validation_records())
        patch.setattr(prep, 'load_raw_validation_records', lambda *_: raw_records())
        try:
            prefix_cfg = dict(
                planned_endpoint_updates=2, val_steps=[], checkpoint_every=2,
                prepared=str(target / 'prepared'), calibration=str(target / 'prepared'),
                backward_mode='direct', eval_batch_size=2, **online,
            )
            summary = training.run_training(prefix_cfg, target / 'prefix_run')
            assert summary['completed_updates'] == 2
            protocol = json.loads((target / 'prefix_run/validation/step_000002/protocol.json').read_bytes())
            assert protocol['eval_batch_size'] == 2 and len(protocol['seats']) == 40

            too_long_cfg = {**prefix_cfg, 'planned_endpoint_updates': 11}
            with pytest.raises(ValueError, match='shorter'):
                training.run_training(too_long_cfg, target / 'too_long_run')

            mismatch_cfg = {**prefix_cfg, 'qa_trajectories_per_update': 2}
            with pytest.raises(ValueError, match='qa_trajectories_per_update'):
                training.run_training(mismatch_cfg, target / 'mismatch_run')
        finally:
            patch.undo()
    finally:
        rt1.close()
        rt2.close()
        dist.destroy_process_group()


@pytest.mark.skipif(sys.platform == 'win32' or not dist.is_available() or not dist.is_gloo_available(),
                    reason='Linux Gloo is required')
def test_four_process_collective_multilane_eval_and_prefix_endpoint(tmp_path):
    prepared = tmp_path / 'prepared'
    prepared.mkdir()
    (prepared / 'prepared.json').write_text('{}\n', encoding='utf8')
    mp.spawn(_collective_multilane_worker, args=((tmp_path / 'rendezvous').as_uri(), str(tmp_path)), nprocs=4, join=True)


def test_prefix_endpoint_and_eval_batch_size_admission_without_gloo(tmp_path, monkeypatch):
    prepared = tmp_path / 'prepared'
    prepared.mkdir()
    (prepared / 'prepared.json').write_text('{}\n', encoding='utf8')

    monkeypatch.setattr(dist, 'is_initialized', lambda: True)
    monkeypatch.setattr(dist, 'get_rank', lambda group=None: 0)
    monkeypatch.setattr(dist, 'get_world_size', lambda group=None: 4)
    monkeypatch.setattr(dist, 'get_process_group_ranks', lambda group=None: [0, 1, 2, 3])
    monkeypatch.setattr(dist, 'all_gather_object', lambda peers, val, group=None: peers.__setitem__(slice(None), [val] * 4))
    monkeypatch.setattr(dist, 'broadcast_object_list', lambda packet, src=0, group=None: None)
    monkeypatch.setattr(dist, 'all_reduce', lambda tensor, op=None, group=None: tensor.mul_(4 if op is None else 1))

    topology = DistributedTopology(expert_parallel_size=4)
    rt = CollectiveRuntime(topology=topology, collectives=False)
    online = dict(budget=0.3, native_state_cap=0.1, accumulation='float32')
    rt.identity = dict(
        model='native_collective_fixture', precision='float32',
        online_policy=online, online_policy_sha256=runtime.identity_sha(online),
    )

    @contextmanager
    def build(config, **kwargs):
        yield rt

    monkeypatch.setattr(runtime, 'build_runtime', build)
    monkeypatch.setattr(prep, 'load_prepared', lambda *_: SimpleNamespace(
        prepared=dict(planned_endpoint_updates=10), stream=rt.session().stream,
    ))
    monkeypatch.setattr(prep, 'load_evaluation_records', lambda *_: validation_records())
    monkeypatch.setattr(prep, 'load_raw_validation_records', lambda *_: raw_records())
    # Mock _save checkpoint rank gather so single mocked rank writes all 4 rank slots.
    original_save = training.save_checkpoint

    def mocked_save_checkpoint(shard, *args, **kwargs):
        result = original_save(shard, *args, **kwargs)
        for owner in (1, 2, 3):
            peer = shard.parent.parent / f'rank_{owner}' / shard.name
            peer.parent.mkdir(parents=True, exist_ok=True)
            if not peer.exists():
                peer.write_bytes(shard.read_bytes())
        return result

    monkeypatch.setattr(training, 'save_checkpoint', mocked_save_checkpoint)
    monkeypatch.setattr(
        evaluation, 'evaluate',
        lambda active_rt, recs, out_dir, *, split='val', batch_size=1, **kw: (
            out_dir.mkdir(parents=True, exist_ok=True),
            (out_dir / 'protocol.json').write_text(json.dumps({'eval_batch_size': batch_size, 'seats': len(evaluation.bucket_seats(recs, 4 * batch_size))}), encoding='utf8'),
            (out_dir / 'summary.json').write_text(json.dumps({
                'primary_metric': 'normalized_em_macro', 'selects_checkpoint': False,
                'normalized_em_macro': 0.5, 'strict_macro': 0.5, 'lenient_macro': 0.5, 'questions': 320,
            }), encoding='utf8'),
            json.loads((out_dir / 'summary.json').read_text(encoding='utf8')),
        )[-1],
    )
    monkeypatch.setattr(
        evaluation, 'raw_validation',
        lambda active_rt, recs, out_dir: (
            out_dir.mkdir(parents=True, exist_ok=True),
            (out_dir / 'summary.json').write_text(json.dumps({
                'selects_checkpoint': False, 'episodes': 24, 'target_tokens': 24 * 1536,
                'raw_loss_sum': 24 * 1536.0, 'full_ce_nats_per_token': 1.0,
            }), encoding='utf8'),
            json.loads((out_dir / 'summary.json').read_text(encoding='utf8')),
        )[-1],
    )
    try:
        prefix_cfg = dict(
            planned_endpoint_updates=2, val_steps=[], checkpoint_every=2,
            prepared=str(prepared), calibration=str(prepared),
            backward_mode='direct', eval_batch_size=2, **online,
        )
        summary = training.run_training(prefix_cfg, tmp_path / 'prefix_run')
        assert summary['completed_updates'] == 2
        protocol = json.loads((tmp_path / 'prefix_run/validation/step_000002/protocol.json').read_bytes())
        assert protocol == {'eval_batch_size': 2, 'seats': 40}

        too_long_cfg = {**prefix_cfg, 'planned_endpoint_updates': 11}
        with pytest.raises(ValueError, match='shorter'):
            training.run_training(too_long_cfg, tmp_path / 'too_long_run')

        mismatch_cfg = {**prefix_cfg, 'qa_trajectories_per_update': 2}
        with pytest.raises(ValueError, match='qa_trajectories_per_update'):
            training.run_training(mismatch_cfg, tmp_path / 'mismatch_run')

        # A B=2 prepared stream must also reject configs that omit qa_trajectories_per_update=2.
        b2_recipe = replace(rt.session().stream.recipe, qa_trajectories_per_update=2)
        b2_stream = type(rt.session().stream)(rt.session().stream.data, b2_recipe)
        monkeypatch.setattr(prep, 'load_prepared', lambda *_: SimpleNamespace(
            prepared=dict(planned_endpoint_updates=10), stream=b2_stream,
        ))
        with pytest.raises(ValueError, match='qa_trajectories_per_update'):
            training.run_training(prefix_cfg, tmp_path / 'omitted_b2_run')
    finally:
        rt.close()


def test_allow_calibration_reuse_records_reseated_prepared_and_binding_while_guarding_model(tmp_path, monkeypatch):
    from looped_delta_ngram.qwen38.mean_slot import calibration
    from test_native_calibration import MEASUREMENTS, MeasurementRuntime

    def make_bundle(qa_char='a', raw_base=1000, receipt_tag='a'):
        base_bundle = fixture_bundle()
        families = ('babi_qa1', 'controlled_relation_time', 'hotpotqa')
        non_train = [row for row in base_bundle['worlds'] if row['split'] != 'train']
        train_worlds = []
        # Include 129-token worlds so rank 0 has >=2 distinct full 128-token blocks for calibration_samples=2.
        for index, length in enumerate([4] * 9 + [129] * 11):
            wid = f'train-reuse-{index}'
            train_worlds.append({
                'id': wid, 'group_id': wid + '-group', 'split': 'train', 'family': families[index % 3],
                'blocks': [qa_char * length],
                'questions': [{'id': wid + '-q', 'question': 'Where?', 'answer': 'here',
                               'needs_recall': True, 'recall': ['It is here.'], 'kind': 'memory'}],
            })
        refs = [{'world_id': w['id'], 'question_id': w['questions'][0]['id']} for w in train_worlds]
        docs = []
        for idx, doc in enumerate(base_bundle['documents']()):
            doc = dict(doc)
            if doc['split'] == 'train':
                surface = chr(raw_base + idx) * 2048
                digest = __import__('hashlib').sha256(surface.encode()).hexdigest()
                doc['text'] = surface
                doc['text_sha256'] = digest
                doc['normalized_text_sha256'] = digest
            docs.append(doc)
        return {
            **base_bundle,
            'worlds': train_worlds + non_train,
            'qa_entries': [{'questions': refs[i:i + 4]} for i in range(0, len(refs), 4)],
            'documents': lambda: iter(docs),
            'receipt': {'dataset_sha256': receipt_tag * 64},
        }

    class WideVocabRuntime(MeasurementRuntime):
        def __init__(self, prepared_dir):
            super().__init__(prepared_dir)
            self.clean_binding.language_model.config.padded_vocab_size = 2048
            self.binding.language_model.config.padded_vocab_size = 2048

        def observation(self, block):
            ids = torch.tensor([(7,) + tuple(block)], dtype=torch.long)
            mask = torch.ones_like(ids, dtype=torch.bool)
            mask[:, 0] = False
            native = (ids[..., None] % 8) + torch.arange(16)[None, None, :] * 8
            physical = (native + 1).masked_fill(~mask[..., None], 0)
            base = torch.ones((*native.shape, 160)) * ((ids[..., None, None] % 7) + 1)
            base.masked_fill_(~mask[..., None, None], 0.0)
            from looped_delta_ngram.qwen38.mean_slot.native_capture import NativeBaseObservation
            observed = NativeBaseObservation(
                base, native, physical, torch.zeros(1, dtype=torch.long),
                mask.clone(), mask.clone(), torch.float32, 'fixture-native', 'evidence',
            )
            return ids, observed

    same_bundle = make_bundle()
    monkeypatch.setattr(prep, 'read_frozen_bundle', lambda config: make_bundle())
    prep_single = tmp_path / 'prep_single'
    prep_double = tmp_path / 'prep_double'
    prep.prepare({'planned_endpoint_updates': 9, 'qa_trajectories_per_update': 1}, prep_single, tokenizer=NativeTokenizer())
    prep.prepare({'planned_endpoint_updates': 5, 'qa_trajectories_per_update': 2}, prep_double, tokenizer=NativeTokenizer())

    cal_rt = WideVocabRuntime(prep_single)
    cal_rt.identity['sources'] = {
        'runtime': '1' * 64, 'adapter': '2' * 64, 'binding': '3' * 64, 'capture': '4' * 64,
    }
    rank_blocks = [
        tuple(tuple(b) for b in calibration.training_blocks(pressure.load_training_data(prep_single, r)))
        for r in range(4)
    ]

    def fake_peers(value):
        if isinstance(value, int) and value == len(rank_blocks[0]):
            return [len(rb) for rb in rank_blocks]
        if isinstance(value, dict) and set(value) == {'error', 'blocks'}:
            step_len = len(value['blocks'])
            out = []
            for r in range(4):
                local = []
                for idx in range(step_len):
                    if idx >= len(rank_blocks[r]):
                        local.append(None)
                    else:
                        blk = rank_blocks[r][idx]
                        ids, obs = cal_rt.observation(blk)
                        local.append((blk, calibration._address_packet(ids, obs)))
                out.append({'error': None, 'blocks': local})
            return out
        return [value] * 4

    monkeypatch.setattr(calibration, '_peers', fake_peers)
    cal_out = tmp_path / 'cal'
    calibration.calibrate(MEASUREMENTS, cal_out, prep_single, runtime=cal_rt)

    policy = dict(budget=5.0, native_state_cap=0.5, accumulation='float32')

    def fresh_rt(folder):
        rt = WideVocabRuntime(folder)
        rt.identity['sources'] = {
            'runtime': '1' * 64, 'adapter': '2' * 64, 'binding': '9' * 64, 'capture': '4' * 64,
        }
        return rt

    # 1. Strict mode rejects reseated prepared.json and updated model_binding.py SHA-256.
    with pytest.raises(ValueError, match='differ'):
        calibration.bind_calibration(fresh_rt(prep_double), {**MEASUREMENTS, **policy}, cal_out)

    # 2. Omitting calibration_prepared when prepared_sha256 changed fails closed.
    with pytest.raises(ValueError, match='calibration_prepared'):
        calibration.bind_calibration(
            fresh_rt(prep_double),
            {**MEASUREMENTS, **policy, 'prepared': str(prep_double), 'allow_calibration_reuse': True},
            cal_out,
        )

    # 3. Same frozen corpus reseated from B=1 (16 retained) to B=2 (16 -> 8+8=16? 9//8*8=8 + 11//8*8=8 = 16 vs 8+8=16; wait: 9//4*4=8 + 11//4*4=8 -> check delta!)
    # Actually 9//4*4 + 11//4*4 = 16, whereas for 13 and 11: let's check actual retained delta dynamically!
    good_rt = fresh_rt(prep_double)
    calibration.bind_calibration(
        good_rt,
        {
            **MEASUREMENTS, **policy,
            'prepared': str(prep_double),
            'calibration_prepared': str(prep_single),
            'allow_calibration_reuse': True,
        },
        cal_out,
    )
    try:
        reuse = good_rt.identity['calibration_reuse']
        assert reuse['corpus_verified'] == 'same_frozen_course_reseated_subset'
        assert reuse['qa_question_delta'] == reuse['active_qa_questions'] - reuse['calibration_qa_questions']
        assert reuse['calibration_sources']['binding'] == '3' * 64
        assert reuse['active_sources']['binding'] == '9' * 64
    finally:
        good_rt.priors.close()

    # 4. Different training datasets (different QA tokens, different Raw text, or different dataset_sha256) MUST fail closed!
    for label, alt_bundle in (
        ('different_qa_tokens', lambda: make_bundle(qa_char='m')),
        ('different_raw_tokens', lambda: make_bundle(raw_base=1100)),
        ('different_receipt', lambda: make_bundle(receipt_tag='b')),
    ):
        alt_dir = tmp_path / ('prep_' + label)
        monkeypatch.setattr(prep, 'read_frozen_bundle', lambda config, fn=alt_bundle: fn())
        prep.prepare({'planned_endpoint_updates': 5, 'qa_trajectories_per_update': 2}, alt_dir, tokenizer=NativeTokenizer())
        with pytest.raises(ValueError, match='calibration reuse rejected'):
            calibration.bind_calibration(
                fresh_rt(alt_dir),
                {
                    **MEASUREMENTS, **policy,
                    'prepared': str(alt_dir),
                    'calibration_prepared': str(prep_single),
                    'allow_calibration_reuse': True,
                },
                cal_out,
            )

    # 5. Model, tokenizer, adapter and capture changes still fail closed even under allow_calibration_reuse.
    for mutate in (
        lambda ident: ident['model'].update(tokenizer_sha256='f' * 64),
        lambda ident: ident['sources'].update(adapter='f' * 64),
        lambda ident: ident['sources'].update(capture='f' * 64),
    ):
        bad_rt = fresh_rt(prep_double)
        mutate(bad_rt.identity)
        with pytest.raises(ValueError, match='differ'):
            calibration.bind_calibration(
                bad_rt,
                {
                    **MEASUREMENTS, **policy,
                    'prepared': str(prep_double),
                    'calibration_prepared': str(prep_single),
                    'allow_calibration_reuse': True,
                },
                cal_out,
            )


def test_duplicate_seat_owner_names_never_collide_with_real_ids():
    rt = CollectiveRuntime()
    try:
        r_base = qa_record(0, marker=8)
        r_base['id'] = 'item'
        r_collide_1 = qa_record(1, marker=9)
        r_collide_1['id'] = 'item#dup1'
        r_collide_2 = qa_record(2, marker=10)
        r_collide_2['id'] = 'item#dup2'
        with evaluation.preserve_runtime(rt):
            _, states_a = evaluation.write_records(rt, [r_base, r_base, r_collide_1])
            assert len({s.owner_name for s in states_a}) == 3
            assert states_a[0].owner_name == 'item'
            assert states_a[2].owner_name == 'item#dup1'
            assert states_a[1].owner_name not in {'item', 'item#dup1'}

            _, states_b = evaluation.write_records(rt, [r_collide_2, r_base, r_base])
            assert len({s.owner_name for s in states_b}) == 3
            assert states_b[0].owner_name == 'item#dup2'
            assert states_b[1].owner_name == 'item'
            assert states_b[2].owner_name not in {'item', 'item#dup2'}
    finally:
        rt.close()


def test_square_batch_equals_length_logits_disambiguates_tb_and_bt():
    from torch import nn
    from looped_delta_ngram.qwen38.mean_slot.fusion import ScopedUnigramFusion, UnigramFusionConfig, UnigramResidualFusion
    from looped_delta_ngram.qwen38.mean_slot.model_binding import Qwen38ModelBinding

    # 1. TinyNative with declared BT and TB layouts when B == T == 2.
    ids = torch.tensor([[1, 2], [3, 4]], dtype=torch.long)
    mask = torch.ones_like(ids, dtype=torch.bool)
    zeros = torch.zeros(2, 2, 2560)
    sq_frame = NativeForwardFrame(
        ids, mask, mask, None, torch.zeros_like(mask), torch.zeros_like(mask),
        0, inference_only=True, owner_ids=(0, 1),
    )
    for layout in ('BT', 'TB'):
        bound = tiny_binding(layout)
        with torch.no_grad():
            out = bound.logits_forward(sq_frame, zeros)
        assert out.shape == (2, 2, 7)
        assert out.argmax(-1).tolist() == [[1, 2], [3, 4]]

    # 2. ScopedUnigramFusion-backed sequence-major model returning untransposed [T, B, V] vs transposed [B, T, V] at B == T == 2.
    class SequenceMajorPLE(nn.Module):
        hidden_size, hc_count = 2560, 4

        def __init__(self):
            super().__init__()
            self.ple_embedding = nn.Embedding(8, 160)

        def compute(self, value, input_ids):
            return value

        def forward(self, hidden_states, input_ids):
            return hidden_states

    class SequenceMajorModel(nn.Module):
        def __init__(self, *, transpose_return):
            super().__init__()
            self.config = SimpleNamespace(
                tensor_model_parallel_size=1, pipeline_model_parallel_size=1,
                context_parallel_size=1, expert_model_parallel_size=1,
                sequence_parallel=False, hidden_size=2560, hc_count=4,
                ple_layer_ids=[2], task_type='causal_lm',
            )
            layer = nn.Module()
            layer.layer_number, layer.ple = 2, SequenceMajorPLE()
            self.decoder = nn.Module()
            self.decoder.layers = nn.ModuleList([layer])
            self.output_layer = nn.Identity()
            self.pre_process = self.post_process = True
            self.transpose_return = transpose_return
            self.requires_grad_(False).eval()

        def forward(self, *, input_ids, position_ids, attention_mask, labels):
            # Build [B, T, 10240], convert to sequence-major [T, B, 10240] for PLE & output_layer!
            bt_one_hot = torch.nn.functional.one_hot(input_ids % 7, 7).float()
            tb_hidden = torch.zeros((input_ids.shape[1], input_ids.shape[0], 10240), dtype=torch.float32)
            tb_hidden[:, :, :7] = bt_one_hot.transpose(0, 1)
            tb_after_ple = self.decoder.layers[0].ple(tb_hidden, input_ids)
            head_tb = self.output_layer(tb_after_ple[:, :, :7].contiguous())
            return head_tb.transpose(0, 1).contiguous() if self.transpose_return else head_tb.clone()

    for transpose_return in (False, True):
        model = SequenceMajorModel(transpose_return=transpose_return)
        fusion = UnigramResidualFusion(UnigramFusionConfig('broadcast', 'fixed', (0.0, 0.0, 0.0, 0.0), None, 'float32'))
        scope = ScopedUnigramFusion(model.decoder.layers[0].ple, fusion)
        bound = Qwen38ModelBinding(model, scope)
        with torch.no_grad():
            out = bound.logits_forward(sq_frame, zeros)
        assert out.shape == (2, 2, 7)
        assert out.argmax(-1).tolist() == [[1, 2], [3, 4]]

    # 3. CollectiveRuntime full batched inference_logits_batch when B == T == 2 (2-token prompts across 2 lanes).
    rt = CollectiveRuntime()
    try:
        r0 = qa_record(0, marker=8)
        r1 = qa_record(1, marker=9)
        with evaluation.preserve_runtime(rt):
            backend, states = evaluation.write_records(rt, [r0, r1])
            batch_logits = evaluation.inference_logits_batch(
                rt, backend, states, [[8, 4], [9, 4]], question_kinds=['memory', 'memory'],
            )
            single_0 = evaluation.inference_logits(rt, backend, states[0], [8, 4], question_kind='memory')
            single_1 = evaluation.inference_logits(rt, backend, states[1], [9, 4], question_kind='memory')
            torch.testing.assert_close(batch_logits[0:1], single_0, atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(batch_logits[1:2], single_1, atol=1e-6, rtol=1e-6)
    finally:
        rt.close()

