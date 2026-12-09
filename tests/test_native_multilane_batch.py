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
    finally:
        rt.close()


def test_allow_calibration_reuse_records_reseated_prepared_and_binding_while_guarding_model(tmp_path, monkeypatch):
    from looped_delta_ngram.qwen38.mean_slot import calibration
    from test_native_calibration import BODY_CHOICES, MEASUREMENTS, MeasurementRuntime
    from looped_delta_ngram.qwen38.mean_slot.data import FrozenTokenizedData, StreamRecipe, TokenizedQA, TokenizedRaw

    def build_prep(folder, lanes, qa_per_rank):
        folder.mkdir()
        recipe = StreamRecipe(
            seed=17, order='fixed', exhaustion='cycle',
            raw_prefix_tokens=128, qa_trajectories_per_update=lanes,
        )
        datasets, files = [], {}
        for rank in range(4):
            qas = tuple(
                TokenizedQA(
                    f'q-{rank}-{idx}', f'fixture:babi:qa1:pressure:F_le_5:w-{rank}-{idx}',
                    tuple(BODY_CHOICES[(idx + step) % len(BODY_CHOICES)] for step in range(3)),
                    (1, 2), (3,),
                )
                for idx in range(qa_per_rank)
            )
            data = FrozenTokenizedData(qas, (TokenizedRaw(f'raw-{rank}', (3,) * 2048),))
            name = f'rank_{rank}.json.gz'
            prep._save(folder / name, {'qa': [item._content() for item in data.qa],
                                       'raw': [item._content() for item in data.raw]})
            files[name] = {'sha256': runtime.digest(folder / name), 'bytes': (folder / name).stat().st_size}
            datasets.append(data)
        manifest = {
            'schema': 'native_mean_slot_prepared',
            'recipe': recipe.state_dict(),
            'recipe_sha256': recipe.sha256,
            'dataset_sha256_by_rank': [data.sha256 for data in datasets],
            'qa': {'retained_questions': 4 * qa_per_rank},
            'files': files,
        }
        manifest['binding_sha256'] = prep.canonical(manifest)
        prep._save(folder / 'prepared.json', manifest)

    prep_single = tmp_path / 'prep_single'
    prep_double = tmp_path / 'prep_double'
    build_prep(prep_single, lanes=1, qa_per_rank=3)
    build_prep(prep_double, lanes=2, qa_per_rank=2)
    monkeypatch.setattr(calibration, '_peers', lambda value: [value] * 4)

    cal_rt = MeasurementRuntime(prep_single)
    cal_rt.identity['sources'] = {
        'runtime': '1' * 64, 'adapter': '2' * 64, 'binding': '3' * 64, 'capture': '4' * 64,
    }
    cal_out = tmp_path / 'cal'
    calibration.calibrate(MEASUREMENTS, cal_out, prep_single, runtime=cal_rt)

    policy = dict(budget=5.0, native_state_cap=0.5, accumulation='float32')
    new_rt = MeasurementRuntime(prep_double)
    new_rt.identity['sources'] = {
        'runtime': '1' * 64, 'adapter': '2' * 64, 'binding': '9' * 64, 'capture': '4' * 64,
    }

    # Strict mode rejects reseated prepared.json and updated model_binding.py SHA-256.
    with pytest.raises(ValueError, match='differ'):
        calibration.bind_calibration(new_rt, {**MEASUREMENTS, **policy}, cal_out)

    # Explicit allow_calibration_reuse admits reseated prepared + updated binding and records delta.
    calibration.bind_calibration(
        new_rt,
        {**MEASUREMENTS, **policy, 'prepared': str(prep_double), 'allow_calibration_reuse': True},
        cal_out,
    )
    try:
        reuse = new_rt.identity['calibration_reuse']
        assert reuse['calibration_qa_questions'] == 12
        assert reuse['active_qa_questions'] == 8
        assert reuse['qa_question_delta'] == -4
        assert reuse['calibration_sources']['binding'] == '3' * 64
        assert reuse['active_sources']['binding'] == '9' * 64
    finally:
        new_rt.priors.close()

    # Model, tokenizer, adapter and capture changes still fail closed even under allow_calibration_reuse.
    for mutate in (
        lambda ident: ident['model'].update(tokenizer_sha256='f' * 64),
        lambda ident: ident['sources'].update(adapter='f' * 64),
        lambda ident: ident['sources'].update(capture='f' * 64),
    ):
        bad_rt = MeasurementRuntime(prep_double)
        bad_rt.identity['sources'] = {
            'runtime': '1' * 64, 'adapter': '2' * 64, 'binding': '9' * 64, 'capture': '4' * 64,
        }
        mutate(bad_rt.identity)
        with pytest.raises(ValueError, match='differ'):
            calibration.bind_calibration(
                bad_rt, {**MEASUREMENTS, **policy, 'allow_calibration_reuse': True}, cal_out,
            )

