"""Predeclared, read-only natural-text drift of a validation-selected V5 writer.

The plan is frozen before either training arm starts. It selects two validation
source groups per memory family, then assigns disjoint natural-validation
segments by fixed integer spacing. The same plan is used for both arms.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from eval_v4_natural_drift import (validate_pool, segment_indices,
                                  distribution_metrics, read_counts)
from train_v4_e01 import tensor_hash, dump
from train_v5_curriculum import load_worlds, state_fingerprint

PLAN_SCHEMA = "v5_natural_drift_plan_v1"
EVAL_SCHEMA = "v5_natural_drift_evaluation_v1"
FAMILIES = ("simple_color", "broad_color", "multi_attribute", "many_fact",
            "latest_value", "babi_qa1", "babi_qa2")
WORLD_COUNT_PER_FAMILY = 2
SEGMENTS_PER_WORLD = 16
THRESHOLDS = {"mean_kl_nats_per_token": .01, "top1_flip_rate": .05}


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False).encode("utf-8")).hexdigest()


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_plan(worlds, dataset_sha256, pool_receipt, *, seed=17,
              families=FAMILIES, worlds_per_family=WORLD_COUNT_PER_FAMILY,
              segments_per_world=SEGMENTS_PER_WORLD):
    selected = []
    for family in families:
        groups = defaultdict(list)
        for world in worlds:
            if world['split'] == 'val' and world['variant'] == 'base' and world['family'] == family:
                groups[world['group_id']].append(world)
        if len(groups) < worlds_per_family:
            raise ValueError('not enough held-out groups for '+family)
        chosen = sorted(groups, key=lambda group: canonical([seed, 'drift/group', family, group]))[:worlds_per_family]
        for group in chosen:
            world = min(groups[group], key=lambda w: canonical([seed, 'drift/world', w['id']]))
            selected.append({'world_id': world['id'], 'group_id': group, 'family': family,
                             'world_sha256': canonical(world)})
    indices = segment_indices(pool_receipt['segments'], len(selected), segments_per_world)
    for item, assigned in zip(selected, indices):
        item['segment_indices'] = assigned
    value = {'schema': PLAN_SCHEMA, 'seed': seed, 'dataset_sha256': dataset_sha256,
        'families': list(families), 'worlds_per_family': worlds_per_family,
        'segments_per_world': segments_per_world, 'worlds': selected,
        'pool_sha256': pool_receipt['sha256'], 'pool_manifest_sha256': pool_receipt['manifest_sha256'],
        'pool_segments': pool_receipt['segments'], 'segment_tokens': 128,
        'total_segments': len(selected)*segments_per_world,
        'total_tokens': len(selected)*segments_per_world*128,
        'selection': 'hash-ranked validation base source groups, one hash-ranked world per group; globally evenly spaced unique pool segments interleaved by world',
        'selection_uses_results': False, 'checkpoint': 'best.pt',
        'thresholds': dict(THRESHOLDS),
        'threshold_role': 'predeclared engineering review flags on this finite sample; not a global guarantee, training stop, or checkpoint selector',
        'metrics': 'KL(base || memory), FP32 log-softmax/products with FP64 reduction; next-token distribution after every observed token; no target labels',
        'limits': ['natural validation segments only; no natural text is written into memory',
                   'held-out source worlds cover seven training families, not all possible memories',
                   'new worlds and larger natural sample differ from V4; old KL values are not a paired comparison'],
        'sources': {name: file_sha(Path(__file__).with_name(name)) for name in
                    ('eval_v5_natural_drift.py', 'eval_v4_natural_drift.py')}}
    return {**value, 'plan_sha256': canonical(value)}


def verify_plan(plan, worlds, dataset_sha256, pool_receipt):
    if (plan.get('schema') != PLAN_SCHEMA or plan.get('plan_sha256') != canonical(
            {key: value for key, value in plan.items() if key != 'plan_sha256'})):
        raise ValueError('natural drift plan schema or hash differs')
    expected = make_plan(worlds, dataset_sha256, pool_receipt, seed=plan['seed'])
    if plan != expected:
        raise ValueError('natural drift plan differs from the fixed data, source, pool or selection rule')
    indexed = {world['id']: world for world in worlds}
    train_groups = {world['group_id'] for world in worlds if world['split'] == 'train'}
    groups, indices = set(), set()
    for item in plan['worlds']:
        world = indexed[item['world_id']]
        if (world['split'] != 'val' or world['variant'] != 'base'
                or world['group_id'] in train_groups or world['group_id'] in groups
                or canonical(world) != item['world_sha256']):
            raise ValueError('drift source world identity or isolation differs')
        groups.add(world['group_id'])
        for index in item['segment_indices']:
            if type(index) is not int or not 0 <= index < pool_receipt['segments'] or index in indices:
                raise ValueError('natural segment is repeated or out of range')
            indices.add(index)
    return indexed


def aggregate(rows):
    tokens = sum(row['tokens'] for row in rows)
    if not tokens:
        raise ValueError('empty natural drift result')
    kl = sum(row['base_to_memory']['kl_sum'] for row in rows)
    flips = sum(row['base_to_memory']['top1_flips'] for row in rows)
    counts = {str(order): sum(row['reads']['counts_by_order'][str(order)] for row in rows)
              for order in (1, 2, 3)}
    return {'segments': len(rows), 'tokens': tokens, 'kl_sum': kl,
        'mean_kl_nats_per_token': kl/tokens,
        'max_token_kl': max(row['base_to_memory']['kl_max'] for row in rows),
        'top1_flips': flips, 'top1_flip_rate': flips/tokens,
        'empty_hidden_exact': all(row['empty_hidden_exact'] for row in rows),
        'read_counts_by_order': counts,
        'read_rates_by_order': {key: value/tokens for key, value in counts.items()},
        'any_hit_rate': sum(counts.values())/tokens,
        'collision_rejections': sum(row['reads']['collision_rejections'] for row in rows)}


@torch.no_grad()
def evaluate_segment(runner, state, segment, index):
    ids = [int(value) for value in segment]
    embeddings = runner.pilot.embeddings(ids)
    base_hidden, _ = runner.pilot.run_base(embeddings)
    empty_hidden, _ = runner.pilot.run_base(embeddings, residual=runner.native(runner.empty(), ids))
    if not torch.equal(base_hidden, empty_hidden):
        raise RuntimeError('empty memory changed hidden states on segment '+str(index))
    memory_hidden, _ = runner.pilot.run_base(embeddings, residual=runner.native(state, ids))
    total = {'kl_sum': 0., 'kl_max': float('-inf'), 'top1_flips': 0}
    for start in range(0, len(ids), 32):
        stop = min(start+32, len(ids))
        metrics = distribution_metrics(runner.pilot.logit(base_hidden[start:stop]),
                                       runner.pilot.logit(memory_hidden[start:stop]))
        total['kl_sum'] += metrics['kl_sum']
        total['kl_max'] = max(total['kl_max'], metrics['kl_max'])
        total['top1_flips'] += metrics['top1_flips']
    return {'segment_index': int(index), 'tokens': len(ids),
        'segment_ids_sha256': hashlib.sha256(np.asarray(ids, dtype='<i4').tobytes()).hexdigest(),
        'empty_hidden_exact': True, 'base_to_memory': total,
        'reads': read_counts(runner, state, ids)}


@torch.no_grad()
def evaluate(runner, worlds, runtime, plan, pool, pool_receipt, out):
    indexed = verify_plan(plan, worlds, runtime['dataset_sha256'], pool_receipt)
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    start = time.monotonic()
    writer_before = tensor_hash(runner.writer.state_dict().items())
    versions = {name: value._version for name, value in runner.pilot.base.named_parameters()}
    writer_ids = {id(value) for value in runner.writer.parameters()}
    addons = [(name, value) for name, value in runner.pilot.named_parameters()
              if not name.startswith('base.') and id(value) not in writer_ids]
    addons_before = tensor_hash(addons)
    manifest = {'schema': EVAL_SCHEMA, 'status': 'running', 'runtime': runtime,
        'plan_sha256': plan['plan_sha256'], 'plan': plan, 'pool': pool_receipt,
        'writer_sha256': writer_before, 'optimizer_steps': 0, 'selection_uses_results': False}
    dump(out/'manifest.json', manifest)
    rows, by_family = [], defaultdict(list)
    with (out/'segments.jsonl').open('x', encoding='utf-8') as handle:
        for item in plan['worlds']:
            state = runner.write_world(indexed[item['world_id']]).detach()
            before = state_fingerprint(state)
            for index in item['segment_indices']:
                row = evaluate_segment(runner, state, pool[index], index)
                row.update(world_id=item['world_id'], group_id=item['group_id'], family=item['family'])
                if state_fingerprint(state) != before:
                    raise RuntimeError('natural evaluation modified the stored memory')
                handle.write(json.dumps(row)+'\n')
                handle.flush()
                rows.append(row)
                by_family[item['family']].append(row)
            print(json.dumps({'event': 'drift_world_complete', 'world_id': item['world_id'],
                              'segments': len(rows), 'seconds': time.monotonic()-start}), flush=True)
    if (versions != {name: value._version for name, value in runner.pilot.base.named_parameters()}
            or writer_before != tensor_hash(runner.writer.state_dict().items())
            or addons_before != tensor_hash(addons)):
        raise RuntimeError('read-only natural evaluation modified parameters')
    if len(rows) != plan['total_segments'] or sum(row['tokens'] for row in rows) != plan['total_tokens']:
        raise RuntimeError('natural evaluation did not finish its frozen budget')
    metrics = aggregate(rows)
    summary = {**manifest, 'status': 'complete', 'parameters_unchanged': True,
        'memory_readonly': True, 'global_token_weighted': metrics,
        'by_family': {name: aggregate(values) for name, values in sorted(by_family.items())},
        'review_thresholds': plan['thresholds'],
        'within_sample_review_thresholds': metrics['empty_hidden_exact'] and all(
            metrics[name] <= ceiling for name, ceiling in plan['thresholds'].items()),
        'threshold_interpretation': plan['threshold_role'],
        'raw_sha256': file_sha(out/'segments.jsonl'), 'seconds': time.monotonic()-start}
    dump(out/'summary.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--pool', type=Path, required=True)
    parser.add_argument('--pool-manifest', type=Path, required=True)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--run', type=Path)
    parser.add_argument('--data-manifest', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    pool, pool_receipt = validate_pool(args.pool, args.pool_manifest)
    if args.prepare_only:
        worlds, manifest = load_worlds(args.dataset)
        plan = make_plan(worlds, manifest['dataset_sha256'], pool_receipt)
        verify_plan(plan, worlds, manifest['dataset_sha256'], pool_receipt)
        args.plan.parent.mkdir(parents=True, exist_ok=True)
        with args.plan.open('x', encoding='utf-8') as handle:
            json.dump(plan, handle, indent=2)
            handle.write('\n')
        print(json.dumps({'status': 'plan_frozen', 'plan_sha256': plan['plan_sha256'],
                          'worlds': len(plan['worlds']), 'tokens': plan['total_tokens']}), flush=True)
        return
    if not all((args.run, args.data_manifest, args.out)):
        parser.error('evaluation requires --run, --data-manifest and --out')
    from eval_v5_curriculum import reconstruct_selected
    runner, worlds, runtime = reconstruct_selected(args.run, args.dataset, args.data_manifest, device=args.device)
    try:
        plan = json.loads(args.plan.read_text(encoding='utf-8'))
        result = evaluate(runner, worlds, runtime, plan, pool, pool_receipt, args.out)
        print(json.dumps({'status': result['status'], 'global': result['global_token_weighted'],
                          'within_sample_review_thresholds': result['within_sample_review_thresholds']}), flush=True)
    finally:
        runner.close()


if __name__ == '__main__':
    main()
