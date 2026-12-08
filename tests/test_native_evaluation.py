"""Native binding generation, exact ID accounting and live expert collectives."""
from datetime import timedelta
import json
import math
from pathlib import Path
import random

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from looped_delta_ngram.qwen38.mean_slot import evaluation, drift
from looped_delta_ngram.qwen38.mean_slot.checkpoint import _content_sha256
from looped_delta_ngram.qwen38.mean_slot.distributed import DistributedTopology
from native_collective_fixture import CollectiveRuntime, qa_record, validation_records, raw_records, drift_records


@pytest.fixture(autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def expected_tokens(marker):
    endpoint = {8: 2, 9: 5, 10: 9, 11: 257}[marker]
    return [1 + (marker+step) % 4 for step in range(1, min(endpoint, 257))]


def irregular_records():
    rows = []
    for blocks in range(1, 5):
        for position in range(blocks):
            rows.append(qa_record(len(rows), blocks=blocks, marker=8+position))
    return rows


def assert_generations(rows, records):
    assert [row['id'] for row in rows] == [record['id'] for record in records]
    for row, record in zip(rows, records):
        marker = record['prompt_ids'][0]
        generated = row['generation']
        assert generated['tokens'] == expected_tokens(marker)
        assert generated['completed'] is (marker != 11)
        assert generated['tokens_including_eos'] == expected_tokens(marker) + ([] if marker == 11 else [0])
        assert generated['first_eos_step'] == {8: 2, 9: 5, 10: 9, 11: None}[marker]


def generation_projection(rows):
    return [dict(id=row['id'], generation={key: row['generation'][key] for key in
        ('tokens', 'completed', 'first_eos_step', 'tokens_including_eos')}) for row in rows]


def test_stable_source_buckets_copy_group_zero_without_losing_real_ids():
    rows = irregular_records()
    seats = evaluation.bucket_seats(rows)
    assert [group['source_blocks'] for group in seats] == [1, 2, 3, 4]
    assert [group['real_seats'] for group in seats] == [1, 2, 3, 4]
    assert seats[0]['indices'] == [0, 0, 0, 0]
    assert seats[1]['indices'] == [1, 2, 1, 1]
    assert seats[2]['indices'] == [3, 4, 5, 3]
    assert seats[3]['indices'] == [6, 7, 8, 9]
    with pytest.raises(ValueError, match='source block'):
        evaluation.bucket_seats([{**rows[0], 'source_blocks': []}])


@pytest.mark.parametrize('expert',[False, True])
def test_actual_native_binding_greedy_first_eos_and_rng_modes_are_preserved(expert):
    runtime = CollectiveRuntime()
    records = [qa_record(index, marker=8+index) for index in range(4)]
    before_parameters = _content_sha256(runtime.module.state_dict())
    parameter = next(runtime.module.parameters())
    parameter.grad = torch.ones_like(parameter)
    before_gradient = parameter.grad.clone()
    original = runtime.model.moe.forward
    def consume_rng(value):
        random.random()
        np.random.rand()
        torch.rand(1)
        return original(value)
    runtime.model.moe.forward = consume_rng
    before_rng = (random.getstate(), np.random.get_state(), torch.get_rng_state())
    try:
        rows, summary = evaluation.evaluate_records(runtime, records, expert_fallback=expert)
        assert_generations(rows, records)
        assert summary['questions'] == 4 and summary['primary_metric'] == 'normalized_em_macro'
        assert summary['selects_checkpoint'] is False and summary['optimizer_steps'] == 0
        assert runtime.module.training and runtime.module.writer.training
        assert _content_sha256(runtime.module.state_dict()) == before_parameters
        assert torch.equal(parameter.grad, before_gradient)
        assert random.getstate() == before_rng[0]
        assert np.random.get_state()[0] == before_rng[1][0]
        assert np.array_equal(np.random.get_state()[1], before_rng[1][1])
        assert np.random.get_state()[2:] == before_rng[1][2:]
        assert torch.equal(torch.get_rng_state(), before_rng[2])
        assert runtime.model.statistics['source'] == 4
        assert runtime.model.statistics['expert'] > 0 if expert else runtime.model.statistics['expert'] == 0
        assert runtime.model.statistics['backwards'] == 0
    finally:
        runtime.close()


def test_actual_native_empty_drift_is_exact_and_nonempty_state_is_readonly():
    runtime = CollectiveRuntime()
    record = drift_records()[0]
    try:
        with evaluation.preserve_runtime(runtime):
            backend = runtime.inference_backend()
            empty = backend.create_state(record['id'])
            rows = drift.measure_world(runtime, backend, empty, record)
        assert all(row['base_to_memory']['kl_sum'] == 0. and row['base_to_memory']['top1_flips'] == 0 for row in rows)
        rows, summary = drift.evaluate_drift_records(runtime, [record])
        assert len(rows) == 16 and summary['global_token_weighted']['tokens'] == 2048
        assert all(row['empty_logits_exact'] for row in rows)
        assert math.isfinite(summary['global_token_weighted']['mean_kl_nats_per_token'])
        assert any(row['base_to_memory']['kl_sum'] != 0. for row in rows)
    finally:
        runtime.close()


def test_actual_native_raw_validation_runs_twelve_sources_three_queries_without_updates():
    runtime = CollectiveRuntime()
    before = _content_sha256(runtime.module.state_dict())
    try:
        rows, summary = evaluation.raw_validation_records(runtime, raw_records(1))
        assert len(rows) == 1 and summary['target_tokens'] == 1536
        assert summary['source_write_blocks'] == 12 and summary['query_blocks'] == 3
        assert math.isfinite(summary['full_ce_nats_per_token'])
        assert runtime.model.statistics['source'] == 12 and runtime.model.statistics['query'] == 3
        assert runtime.model.statistics['backwards'] == 0
        assert _content_sha256(runtime.module.state_dict()) == before
    finally:
        runtime.close()


@pytest.mark.parametrize('field,value', [('id',''), ('target_ids',[2, 3]), ('prompt_ids', []),
    ('eos_token_id',1), ('eos_token_id', False), ('source_blocks',[]), ('split','train'),
    ('world_id', ''), ('question_id', ''), ('stratum', 'different/memory')])
def test_invalid_native_qa_records_fail_before_any_model_forward(field,value):
    runtime = CollectiveRuntime()
    record = {**qa_record(0), field: value}
    try:
        with pytest.raises(ValueError, match='preflight'):
            evaluation.evaluate_records(runtime, [record])
        assert runtime.model.statistics['forwards'] == 0
    finally:
        runtime.close()


@pytest.mark.parametrize('fault', ['missing-stratum', 'changed-world', 'missing-metadata', 'formal-counts'])
def test_registered_plan_and_formal_counts_fail_before_any_model_forward(fault):
    runtime = CollectiveRuntime()
    records = validation_records() if fault == 'formal-counts' else [qa_record(0)]
    plan = None
    if fault == 'formal-counts':
        records[0] = {**records[0], 'kind': 'absent', 'stratum': records[0]['family']+'/absent',
                      'reference': {**records[0]['reference'], 'kind': 'absent', 'needs_recall': False}}
    else:
        plan = dict(items=[{key: records[0][key] for key in ('id', 'world_id', 'stratum')}],
                    strata=[records[0]['stratum']])
        if fault == 'missing-stratum':
            plan['strata'].append('hotpotqa/memory')
        elif fault == 'changed-world':
            plan['items'][0]['world_id'] = 'other-world'
        else:
            plan['items'][0]['world_sha256'] = 'a' * 64
    try:
        with pytest.raises(ValueError, match='preflight'):
            evaluation.evaluate_records(runtime, records, plan=plan, formal=fault == 'formal-counts')
        assert runtime.model.statistics['forwards'] == 0
    finally:
        runtime.close()


def evaluation_worker(rank, rendezvous, destination):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=4,
                            timeout=timedelta(seconds=300))
    runtime = CollectiveRuntime(topology=DistributedTopology(expert_parallel_size=4), collectives=True)
    try:
        records = irregular_records()
        single_process = json.loads((Path(destination)/'single-process-generations.json').read_text(encoding='utf8'))
        counts = {}
        for expert in (False, True):
            before = dict(runtime.model.statistics)
            rows, summary = evaluation.evaluate_records(runtime, records, expert_fallback=expert)
            assert_generations(rows, records)
            assert generation_projection(rows) == single_process[str(expert)]
            assert summary['duplicate_seats_discarded'] == 6 and summary['questions'] == 10
            assert [row['generation']['synchronized_forward_steps'] for row in rows] == [2, 5, 5, 9, 9, 9, 256, 256, 256, 256]
            changes = {key: value-before[key] for key, value in runtime.model.statistics.items()}
            assert changes['source'] == 10 and changes['logits'] == 272
            assert changes['expert'] == (282 if expert else 0)
            assert changes['forwards'] == (564 if expert else 282)
            counts[str(expert)] = changes
        # A mismatched rank input fails collectively before entering the model.
        wrong = [dict(record) for record in records]
        if rank == 0:
            wrong[0]['prompt_ids'] = [9, 4]
        before = runtime.model.statistics['forwards']
        with pytest.raises(ValueError, match='different'):
            evaluation.evaluate_records(runtime, wrong)
        assert runtime.model.statistics['forwards'] == before

        target = Path(destination)
        qa = evaluation.evaluate(runtime, validation_records(), target/'qa')
        assert qa['questions'] == 320 and qa['expert_parallel_size'] == 4
        natural = evaluation.raw_validation(runtime, raw_records(), target/'raw')
        assert natural['target_tokens'] == 36864 and natural['episodes'] == 24
        result = drift.evaluate_drift(runtime, drift_records(), target/'drift')
        assert result['worlds'] == 16 and result['global_token_weighted']['tokens'] == 32768
        assert result['duplicate_seats_discarded'] == 8
        with evaluation.preserve_runtime(runtime):
            backend = runtime.inference_backend()
            record = drift_records()[rank]
            state = backend.create_state(record['id'])
            empty = drift.measure_world(runtime, backend, state, record)
        assert all(row['base_to_memory']['kl_sum'] == 0. and row['base_to_memory']['top1_flips'] == 0 for row in empty)
        assert runtime.model.statistics['backwards'] == 0
        packet = dict(rank=rank, generated_ids_exact=True, single_process_tokens_exact=True, expert_modes=counts,
            val_questions=qa['questions'], raw_tokens=natural['target_tokens'], drift_tokens=32768,
            empty_kl=0., empty_top1_flips=0, parameters_unchanged=True)
        (target/f'evaluation-rank-{rank}.json').write_text(json.dumps(packet), encoding='utf8')
    finally:
        runtime.close()
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason='Gloo is required')
def test_four_process_native_source_query_generation_and_drift(tmp_path):
    runtime = CollectiveRuntime()
    single_process, records = {}, irregular_records()
    try:
        for expert in (False, True):
            rows, _ = evaluation.evaluate_records(runtime, records, expert_fallback=expert)
            assert_generations(rows, records)
            single_process[str(expert)] = generation_projection(rows)
    finally:
        runtime.close()
    (tmp_path/'single-process-generations.json').write_text(json.dumps(single_process), encoding='utf8')
    mp.spawn(evaluation_worker, args=((tmp_path/'rendezvous').as_uri(), str(tmp_path)), nprocs=4, join=True)
    assert len(list(tmp_path.glob('evaluation-rank-*.json'))) == 4
    rows = [json.loads(line) for line in (tmp_path/'qa/generations.jsonl').read_text(encoding='utf8').splitlines()]
    assert [row['id'] for row in rows] == [record['id'] for record in validation_records()]
