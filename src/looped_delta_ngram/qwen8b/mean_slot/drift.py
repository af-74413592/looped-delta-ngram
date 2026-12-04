"""Read-only natural-text drift evaluation on the frozen validation plan."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from ...common.drift import THRESHOLDS, distribution_metrics, load_frozen_drift_records, validate_pool
from .checkpoint import load_checkpoint, publish_json
from .runner import state_fingerprint


def _file_sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def _prepare_records(records,segment_tokens):
    if type(segment_tokens) is not int or segment_tokens<1:
        raise ValueError('segment length must be positive')
    records=list(records)
    seen=set()
    for record in records:
        identifier=record.get('id')
        if (record.get('kind')!='drift' or record.get('split')!='val'
                or not isinstance(identifier,str) or not identifier or identifier in seen):
            raise ValueError('drift requires distinct validation world records')
        seen.add(identifier)
        blocks=record.get('source_blocks')
        if not isinstance(blocks,list) or any(not isinstance(block,str) for block in blocks):
            raise ValueError('drift source blocks must be strings')
        segments=record.get('segments')
        if not isinstance(segments,list) or not segments:
            raise ValueError('drift requires frozen natural-text segments')
        indices=set()
        for segment in segments:
            index,ids=segment.get('segment_index'),segment.get('token_ids')
            if type(index) is not int or index<0 or index in indices:
                raise ValueError('invalid or duplicate natural segment index')
            if (not isinstance(ids,list) or len(ids)!=segment_tokens
                    or any(type(token) is not int or not 0<=token<2**31 for token in ids)):
                raise ValueError('natural segment tokens differ from their declared length')
            indices.add(index)
    if not records:
        raise ValueError('natural drift input is empty')
    return records


def aggregate(rows):
    tokens=sum(row['tokens'] for row in rows)
    if not tokens:
        raise ValueError('empty drift result')
    kl=sum(row['base_to_memory']['kl_sum'] for row in rows)
    flips=sum(row['base_to_memory']['top1_flips'] for row in rows)
    return dict(segments=len(rows),tokens=tokens,kl_sum=kl,mean_kl_nats_per_token=kl/tokens,
                max_token_kl=max(row['base_to_memory']['kl_max'] for row in rows),
                top1_flips=flips,top1_flip_rate=flips/tokens,
                empty_hidden_exact=all(row['empty_hidden_exact'] for row in rows))


@torch.no_grad()
def evaluate_drift_records(runner,records,*,expected_segment_tokens=128,thresholds=None,output=None):
    """Probe every observed-token next-token distribution without writing text.

    Vocabulary projection uses the frozen protocol's groups of 32 positions;
    KL calculations come directly from the shared FP32/FP64 implementation.
    Small explicit record sets are supported for CPU tests. The CLI requires
    the complete registered 16-world, 256-segment plan.
    """
    records=_prepare_records(records,expected_segment_tokens)
    thresholds=dict(THRESHOLDS if thresholds is None else thresholds)
    if (set(thresholds)!=set(THRESHOLDS)
            or any(type(value) not in (int,float) or not math.isfinite(value) or value<0
                   for value in thresholds.values())):
        raise ValueError('invalid drift review thresholds')
    parameters=list(runner.pilot.base.parameters())+list(runner.writer.parameters())
    versions=[parameter._version for parameter in parameters]
    rows,by_family=[],defaultdict(list)
    for record in records:
        state=runner.write_world({'blocks':record['source_blocks']}).detach()
        before=state_fingerprint(state)
        for segment in record['segments']:
            ids=segment['token_ids']
            embeddings=runner.pilot.embeddings(ids)
            base,_=runner.pilot.run_base(embeddings)
            empty,_=runner.pilot.run_base(embeddings,residual=runner.native(runner.empty(),ids))
            if not torch.equal(base,empty):
                raise RuntimeError('empty memory changed natural-text hidden states')
            populated,_=runner.pilot.run_base(embeddings,residual=runner.native(state,ids))
            metrics=dict(kl_sum=0.,kl_max=float('-inf'),top1_flips=0)
            for start in range(0,len(ids),32):
                part=distribution_metrics(runner.pilot.logit(base[start:start+32]),
                                          runner.pilot.logit(populated[start:start+32]))
                metrics['kl_sum']+=part['kl_sum']
                metrics['kl_max']=max(metrics['kl_max'],part['kl_max'])
                metrics['top1_flips']+=part['top1_flips']
            if state_fingerprint(state)!=before:
                raise RuntimeError('natural-text evaluation changed stored memory')
            row=dict(id=record['id'],world_id=record.get('world_id',record['id']),
                     group_id=record.get('group_id'),family=record.get('family','unspecified'),
                     segment_index=segment['segment_index'],tokens=len(ids),
                     segment_ids_sha256=hashlib.sha256(np.asarray(ids,dtype='<i4').tobytes()).hexdigest(),
                     empty_hidden_exact=True,base_to_memory=metrics)
            rows.append(row)
            by_family[row['family']].append(row)
            if output is not None:
                output.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
                output.flush()
    if versions!=[parameter._version for parameter in parameters]:
        raise RuntimeError('drift evaluation changed model parameters')
    metrics=aggregate(rows)
    summary=dict(schema='mean_slot_natural_drift',split='val',worlds=len(records),
                 global_token_weighted=metrics,
                 by_family={name:aggregate(group) for name,group in sorted(by_family.items())},
                 parameters_unchanged=True,memory_readonly=True,natural_text_written=False,
                 review_thresholds=thresholds,
                 within_sample_review_thresholds=all(metrics[key]<=value for key,value in thresholds.items()),
                 threshold_interpretation='finite-sample engineering review flags, not a global guarantee or checkpoint selector',
                 metric_contract='KL(base || memory); FP32 log-softmax/products, FP64 reduction; next-token distribution after every observed token',
                 plan_sha256=sorted({record['plan_sha256'] for record in records if record.get('plan_sha256')}),
                 optimizer_steps=0,test_executed=False)
    return rows,summary


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    for name in ('run','checkpoint','plan','worlds','pool','pool-manifest','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--device',default='cuda:0')
    args=parser.parse_args(argv)
    if args.out.exists():
        parser.error('output directory must be new')
    plan=json.loads(args.plan.read_bytes())
    worlds=[json.loads(line) for line in args.worlds.read_text(encoding='utf-8').splitlines() if line.strip()]
    pool,pool_receipt=validate_pool(args.pool,args.pool_manifest)
    records=load_frozen_drift_records(plan,worlds,pool,pool_receipt,dataset_sha256=_file_sha(args.worlds))
    _prepare_records(records,128)
    if len(records)!=16 or any(len(record['segments'])!=16 for record in records):
        raise ValueError('formal natural drift requires 16 worlds and 256 segments of 128 tokens')
    inputs={name:_file_sha(getattr(args,name)) for name in ('plan','worlds','pool','pool_manifest')}
    del worlds,pool
    runner,_,contract,receipt=load_checkpoint(args.run,args.checkpoint,device=args.device)
    try:
        args.out.mkdir(parents=True,exist_ok=False)
        with (args.out/'segments.jsonl').open('x',encoding='utf-8',newline='\n') as stream:
            _,summary=evaluate_drift_records(runner,records,thresholds=plan.get('thresholds'),output=stream)
        summary.update(checkpoint_step=receipt['step'],checkpoint_sha256=receipt['checkpoint_sha256'],
                       input_sha256=inputs)
        publish_json(args.out/'summary.json',summary)
        publish_json(args.out/'protocol.json',{**receipt,'method':contract,'input_sha256':inputs})
    finally:
        runner.close()
    print(json.dumps(dict(output=str(args.out),worlds=16,segments=256,tokens=32768,split='val')))
    return summary


if __name__=='__main__':
    main()
