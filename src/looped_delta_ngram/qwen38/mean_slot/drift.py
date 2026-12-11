"""Natural-text drift measured entirely within the native expert stack."""
from __future__ import annotations

from collections import defaultdict
import hashlib

import numpy as np
import torch

from ...common.drift import THRESHOLDS, distribution_metrics
from .evaluation import (bucket_seats, canonical_sha256, collective_info, collective_preflight,
    gather_objects, inference_logits, memory_sha256, preserve_runtime, publish_results,
    resolve_expert_receipt, source_blocks, token_ids, write_record)


def _preflight(runtime, records, expert_fallback, expert_receipt=None):
    if not records or type(expert_fallback) is not bool:
        raise ValueError('native drift requires records and an explicit expert mode')
    resolved_expert = resolve_expert_receipt(
        runtime, expert_fallback=expert_fallback, expert_receipt=expert_receipt,
    )
    seen = set()
    for record in records:
        identifier = record.get('id')
        if (not isinstance(identifier, str) or not identifier or identifier in seen
                or record.get('split') != 'val' or record.get('kind') != 'drift'
                or not isinstance(record.get('family'), str) or not record['family']):
            raise ValueError('native drift requires distinct held-out validation worlds')
        seen.add(identifier)
        source_blocks(record)
        segments = record.get('segments')
        if not isinstance(segments, list) or len(segments) != 16:
            raise ValueError('every native drift world must have sixteen natural segments')
        indices = set()
        for segment in segments:
            index = segment.get('segment_index')
            if type(index) is not int or index < 0 or index in indices:
                raise ValueError('native drift segment indices must be distinct within a world')
            indices.add(index)
            token_ids(segment.get('token_ids'), name='native drift segment', minimum=128, maximum=128)
    if runtime.max_length < 128:
        raise ValueError('native drift requires room for a complete natural segment')
    return dict(records_sha256=canonical_sha256(records), expert_fallback=expert_fallback,
                max_length=runtime.max_length, expert_calibration=resolved_expert)


def measure_world(runtime, backend, state, record):
    """Compare a supplied state with two independent empty native owner states.

    All three forwards use the same frozen binding, original native tokens and
    optional expert branch. Only the already written owner memory differs.
    This function also admits an empty supplied state for exact parity checks.
    """
    base = backend.create_state(record['id'] + '/baseline')
    empty = backend.create_state(record['id'] + '/empty-check')
    fingerprints = [memory_sha256(item) for item in (state, base, empty)]
    rows = []
    for segment in record['segments']:
        ids = segment['token_ids']
        baseline = inference_logits(runtime, backend, base, ids, question_kind='raw')[0]
        repeated = inference_logits(runtime, backend, empty, ids, question_kind='raw')[0]
        empty_metrics = distribution_metrics(baseline, repeated)
        if not torch.equal(baseline, repeated) or empty_metrics['kl_sum'] != 0. or empty_metrics['top1_flips'] != 0:
            raise RuntimeError('independent empty native memories changed baseline logits')
        del repeated
        populated = inference_logits(runtime, backend, state, ids, question_kind='raw')[0]
        metrics = distribution_metrics(baseline, populated)
        rows.append(dict(id=record['id'], world_id=record.get('world_id', record['id']),
            family=record['family'], group_id=record.get('group_id'), segment_index=segment['segment_index'],
            tokens=len(ids), segment_ids_sha256=hashlib.sha256(np.asarray(ids, dtype='<i4').tobytes()).hexdigest(),
            empty_logits_exact=True, base_to_empty=empty_metrics, base_to_memory=metrics))
        del baseline, populated
    if [memory_sha256(item) for item in (state, base, empty)] != fingerprints:
        raise RuntimeError('native natural-text probes modified stored memory')
    return rows


def aggregate(rows):
    count = sum(row['tokens'] for row in rows)
    if not count:
        raise ValueError('native drift has no observed tokens')
    kl = sum(row['base_to_memory']['kl_sum'] for row in rows)
    flips = sum(row['base_to_memory']['top1_flips'] for row in rows)
    return dict(segments=len(rows), tokens=count, kl_sum=kl, mean_kl_nats_per_token=kl/count,
        max_token_kl=max(row['base_to_memory']['kl_max'] for row in rows), top1_flips=flips,
        top1_flip_rate=flips/count, empty_logits_exact=all(row['empty_logits_exact'] for row in rows))


def evaluate_drift_records(runtime, records, *, expert_fallback=False, expert_receipt=None):
    records = list(records)
    admitted = collective_preflight(runtime, lambda: _preflight(runtime, records, expert_fallback, expert_receipt))
    rank, size, _ = collective_info(runtime)
    seats, local = bucket_seats(records, size), []
    with preserve_runtime(runtime):
        for group in seats:
            record = records[group['indices'][rank]]
            backend, state = write_record(runtime, record, expert_fallback=expert_fallback)
            rows = measure_world(runtime, backend, state, record)
            if rank < group['real_seats']:
                local.append(dict(id=record['id'], rows=rows))
    groups = [item for peer in gather_objects(runtime, local) for item in peer]
    ids = [item['id'] for item in groups]
    expected = [record['id'] for record in records]
    if len(ids) != len(expected) or len(set(ids)) != len(expected) or set(ids) != set(expected):
        raise RuntimeError('native drift omitted, duplicated or added a world')
    by_id = {item['id']: item['rows'] for item in groups}
    rows = [row for identifier in expected for row in by_id[identifier]]
    expected_segments = [(record['id'], segment['segment_index']) for record in records for segment in record['segments']]
    if [(row['id'], row['segment_index']) for row in rows] != expected_segments:
        raise RuntimeError('native drift omitted or changed a frozen natural segment')
    families = defaultdict(list)
    for row in rows:
        families[row['family']].append(row)
    metrics = aggregate(rows)
    summary = dict(schema='qwen38_native_natural_drift', status='complete', split='val', worlds=len(records),
        global_token_weighted=metrics, by_family={family: aggregate(items) for family, items in sorted(families.items())},
        review_thresholds=dict(THRESHOLDS),
        within_sample_review_thresholds=all(metrics[key] <= value for key, value in THRESHOLDS.items()),
        threshold_interpretation='finite-sample engineering observations; no checkpoint selection',
        metric_contract='KL(empty native base || written memory); FP32 log-softmax/products and FP64 reductions',
        parameters_unchanged=True, gradients_unchanged=True, rng_preserved=True, memory_readonly=True,
        natural_text_written=False, optimizer_steps=0, selects_checkpoint=False, selection_candidate=False,
        records_sha256=admitted['records_sha256'], expert_fallback=expert_fallback, expert_parallel_size=size,
        synchronized_groups=len(seats), duplicate_seats_discarded=sum(size-group['real_seats'] for group in seats),
        **({'expert_calibration': dict(admitted['expert_calibration'])} if admitted['expert_calibration'] is not None else {}))
    return rows, summary


def evaluate_drift(runtime, records, out, *, expert_fallback=False, expert_receipt=None):
    records = list(records)
    def admission():
        if len(records) != 16 or collective_info(runtime)[1] != 4:
            raise ValueError('formal native drift requires all sixteen worlds on four expert ranks')
        return dict(worlds=16)
    collective_preflight(runtime, admission)
    rows, summary = evaluate_drift_records(
        runtime, records, expert_fallback=expert_fallback, expert_receipt=expert_receipt,
    )
    if len(rows) != 256 or summary['global_token_weighted']['tokens'] != 32768:
        raise RuntimeError('native drift did not retain the complete frozen token budget')
    protocol = dict(schema='qwen38_native_drift_protocol', records_sha256=canonical_sha256(records),
        worlds=16, segments_per_world=16, segment_tokens=128, tokens=32768, seats=bucket_seats(records, 4),
        source_tokenization='prepared native tokenizer IDs', natural_text_written=False,
        baseline='independent empty owner memory in the same native expert stack',
        duplicate_policy='copy group rank zero, execute all segments and discard copied worlds',
        expert_fallback=expert_fallback, checkpoint_policy='fixed_endpoint', selects_checkpoint=False,
        **({'expert_calibration': dict(summary['expert_calibration'])} if 'expert_calibration' in summary else {}))
    return publish_results(runtime, out, rows=rows, summary=summary, protocol=protocol, rows_name='segments.jsonl')
