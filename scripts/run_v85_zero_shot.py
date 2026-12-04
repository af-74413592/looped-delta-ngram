"""Verified frozen R48322, paired VAL-only teacher forcing; never trains."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src')]

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser(allow_abbrev=False)
    for name in ('parent-run','validation-worlds','out','bundle-manifest'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--verify-only',action='store_true')
    args=p.parse_args()
    bundle=json.loads(args.bundle_manifest.read_text())
    for relative,spec in bundle['source_files'].items():
        candidate=(ROOT/relative).resolve()
        if not candidate.is_relative_to(ROOT.resolve()) or sha(candidate)!=spec['sha256']:
            raise ValueError('source bundle mismatch: '+relative)
    run=args.parent_run.resolve()
    expected={'step_048322.pt':'43cf48b247c6a9e7d105f5610c95219a4c9ecba7a40a13a85c798556f38b7321',
        'config.json':'f71cf94839eb5d6631fbeebcf4aaa814c832e2182381cd49206d4d4c7aabb84b',
        'method_contract.json':'ea13f8f5396a077bbd7e1e0b9aeedb348d60b758a245987b518e7c0c5fd80bec'}
    for name,digest in expected.items():
        if sha(run/name)!=digest:
            raise ValueError('parent changed: '+name)
    config=json.loads((run/'config.json').read_text())
    contract=json.loads((run/'method_contract.json').read_text())
    if (config.get('next_token_feature')!='first_input_then_output'
            or config.get('write_mode')!='fixed_bias_corrected_ema'):
        raise ValueError('parent writer recipe differs')
    import torch
    import v8_fork_training as v8
    from train_v4_e01 import tensor_hash
    from eval_v85_first_place import controlled_cohort, evaluate_paired_oracle_first_place
    verification=v8.verify_parent_sources(contract,root=ROOT)
    saved=torch.load(run/'step_048322.pt',map_location='cpu',weights_only=False)
    v8.validate_parent(saved,contract)
    plan_path=Path(config['validation_plan'])
    if sha(plan_path)!=contract['frozen_input_files']['validation_plan']['sha256']:
        raise ValueError('validation plan file differs from parent')
    plan=json.loads(plan_path.read_text())
    if plan.get('plan_sha256')!=contract['validation']['plan_sha256']:
        raise ValueError('validation plan identity differs')
    if sha(args.validation_worlds)!='fe89fcd7b1205ba5c89aec595b6357f0cd877f45fad382d40ffc4a052af4672d':
        raise ValueError('existing val-only world subset differs')
    worlds=[json.loads(line) for line in args.validation_worlds.read_text().splitlines() if line.strip()]
    if (any(w.get('split')!='val' for w in worlds)
            or len(worlds)!=len({w['id'] for w in worlds})
            or {w['id'] for w in worlds}!={i['world_id'] for i in plan['items']}):
        raise ValueError('only the exact frozen VAL world subset is permitted')
    metadata={'readout_arm':'R','checkpoint_step':48322,'dataset_sha256':contract['dataset_sha256'],
        'writer_sha256':tensor_hash(saved['writer'].items()),'parent_file_sha256':expected,
        'validation_worlds_sha256':sha(args.validation_worlds),'validation_plan_file_sha256':sha(plan_path),
        'source_bundle_sha256':sha(args.bundle_manifest),'parent_source_verification':verification,
        'device':args.device,'model_loaded':not args.verify_only,'optimizer_steps':0,'test_access':False}
    cohort=controlled_cohort(worlds,plan,metadata)
    if args.out.exists():
        raise FileExistsError('diagnostic output already exists; never overwrite/retry silently')
    if args.verify_only:
        print(json.dumps({'status':'verified_only','model_loaded':False,'cohort':len(cohort),
                          'metadata':metadata}),flush=True)
        return
    runner,_=v8.v7.build_runner({**config,'device':args.device})
    try:
        if any(p.requires_grad for p in runner.pilot.base.parameters()):
            raise RuntimeError('backbone must remain frozen')
        runner.writer.load_state_dict(saved['writer'],strict=True)
        if tensor_hash(runner.writer.state_dict().items())!=metadata['writer_sha256']:
            raise RuntimeError('writer load differs from original checkpoint')
        del saved
        torch.cuda.reset_peak_memory_stats(args.device)
        result=evaluate_paired_oracle_first_place(runner,worlds,plan,args.out,metadata)
        resources={'peak_allocated_bytes':torch.cuda.max_memory_allocated(args.device),
            'peak_reserved_bytes':torch.cuda.max_memory_reserved(args.device)}
        with (args.out/'resources.json').open('x') as stream:
            json.dump(resources,stream,indent=2)
        print(json.dumps({'status':result['status'],'completed_questions':result['completed_questions'],
            'elapsed_seconds':result['elapsed_seconds'],'resources':resources}),flush=True)
    finally:
        runner.close()

if __name__=='__main__':
    main()
