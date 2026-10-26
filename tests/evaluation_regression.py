"""Compare the installed evaluation path against all six historical controls."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from refactor_regression import configure_determinism, verify_frozen_reference

CONDITIONS = ('correct', 'zero', 'mismatch', 'no_recall', 'no_d2', 'no_d3')


def compare_original_fields(first, second, path='root'):
    if isinstance(first, dict):
        if not isinstance(second, dict) or not first.keys() <= second.keys():
            raise AssertionError('missing historical fields: '+path)
        for key in first:
            compare_original_fields(first[key], second[key], path+'.'+str(key))
    elif isinstance(first, list):
        if not isinstance(second, list) or len(first) != len(second):
            raise AssertionError('list length differs: '+path)
        for index, (a, b) in enumerate(zip(first, second)):
            compare_original_fields(a, b, path+f'[{index}]')
    elif type(first) is not type(second) or first != second:
        raise AssertionError(f'value differs: {path}: {first!r} != {second!r}')


def worker(args):
    configure_determinism(17)
    out=Path(args.out)
    if args.worker == 'new':
        from looped_delta_ngram.cli import main
        config={'checkpoint':args.checkpoint, 'model':args.model, 'writer_bundle':args.writer_bundle,
                'out':str(out/'new'), 'device':args.device, 'splits':['validation'],
                'eval_size':args.episodes, 'conditions':list(CONDITIONS), 'retrieval_space':'registered'}
        path=out/'evaluation.yaml'
        path.write_text(json.dumps(config), encoding='utf-8')
        main(['eval', '--config', str(path)])
        return
    sys.path.insert(0, str(Path(args.legacy_root).resolve()))
    import torch
    from runner import Pilot, evaluate
    from continue_training import load_addons_strict
    checkpoint=Path(args.checkpoint)
    payload=torch.load(checkpoint, map_location='cpu', weights_only=True)
    settings=payload['args']
    samples=json.loads((checkpoint.parent/'data.json').read_text(encoding='utf-8'))['validation'][:args.episodes]
    pilot=Pilot(args.model, args.device, settings['input_mode'], settings['seed'], args.writer_bundle,
                score_mode=settings['score_mode'], temperature=settings['temperature'],
                gate_policy=settings['gate_policy'], diagnostics=settings['diagnostics'])
    load_addons_strict(pilot,payload['addons'])
    pilot.requires_grad_(False).eval()
    pilot.gate_warmup=False
    results={}
    for condition in CONDITIONS:
        pilot.no_recall=condition=='no_recall'
        results[condition]=evaluate(pilot,samples,
            evidence_mode=condition if condition in ('zero','mismatch') else 'correct',
            no_d2=condition=='no_d2',no_d3=condition=='no_d3')
    (out/'old.json').write_text(json.dumps(results), encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('legacy-root','checkpoint','model','writer-bundle','out'):
        parser.add_argument('--'+name, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--episodes', type=int, default=4)
    parser.add_argument('--worker', choices=('old','new'), help=argparse.SUPPRESS)
    args=parser.parse_args()
    verify_frozen_reference(Path(args.legacy_root))
    if args.worker:
        return worker(args)
    if args.episodes < 1:
        raise ValueError('episodes must be positive')
    out=Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    env={**os.environ, 'CUBLAS_WORKSPACE_CONFIG':':4096:8', 'PYTHONDONTWRITEBYTECODE':'1'}
    for implementation in ('old','new'):
        with (out/(implementation+'.log')).open('w', encoding='utf-8') as stream:
            result=subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),*sys.argv[1:],
                                   '--worker',implementation],env=env,stdout=stream,stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f'{implementation} evaluation failed; inspect its log')
    old=json.loads((out/'old.json').read_text(encoding='utf-8'))
    for condition in CONDITIONS:
        new=json.loads((out/'new'/(condition+'.json')).read_text(encoding='utf-8'))
        compare_original_fields(old[condition],new,condition)
    report={'passed':True,'conditions':list(CONDITIONS),'episodes_per_condition':args.episodes,
            'comparison':'all historical metrics and prediction fields exactly equal; new audit fields allowed',
            'new_entrypoint':'ldn.cli.main eval --config',
            'gate_policy_inherited_without_override':True}
    (out/'comparison.json').write_text(json.dumps(report,indent=2), encoding='utf-8')
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    main()
