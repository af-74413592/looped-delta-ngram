"""Prepare, train, restore and evaluate the fixed Mean-Slot curriculum."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


def _positive(value):
    try:
        result=int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError('must be a positive integer') from error
    if result<1:
        raise argparse.ArgumentTypeError('must be a positive integer')
    return result


def _stop_step(value):
    result=_positive(value)
    if result>48322:
        raise argparse.ArgumentTypeError('must be in 1..48322')
    return result


def main(argv=None):
    argv=list(sys.argv[1:] if argv is None else argv)
    # Delegate the complete argument list so the established evaluator keeps
    # its flags, error messages and standalone module entry point.
    if argv and argv[0]=='evaluate':
        from .evaluation import main as evaluate
        return evaluate(argv[1:])
    if argv and argv[0]=='evaluate-drift':
        from .drift import main as evaluate_drift
        return evaluate_drift(argv[1:])
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    commands=parser.add_subparsers(dest='command',required=True)
    prepare=commands.add_parser('prepare',help='validate and freeze curriculum inputs without loading model weights',
                                allow_abbrev=False)
    prepare.add_argument('--config',type=Path,required=True)
    prepare.add_argument('--out',type=Path,required=True)
    train=commands.add_parser('train',help='run or resume the prepared curriculum',allow_abbrev=False)
    train.add_argument('--config',type=Path)
    train.add_argument('--out',type=Path,required=True)
    train.add_argument('--resume',type=Path)
    train.add_argument('--stop-after-step',type=_stop_step)
    train.add_argument('--val-every',type=_positive)
    train.add_argument('--checkpoint-every',type=_positive)
    commands.add_parser('evaluate',help='generate answers with optional expert fallback',allow_abbrev=False)
    commands.add_parser('evaluate-drift',help='evaluate the frozen natural-text validation plan',allow_abbrev=False)
    args=parser.parse_args(argv)
    if args.command=='train' and args.config is None:
        if args.resume is None:
            parser.error('train requires --config unless --resume is supplied')
        args.config=args.out/'config.json'
        if not args.config.is_file():
            parser.error('resume without --config requires the run directory config.json')
    from .data import read_config
    config=read_config(args.config)
    if args.command=='prepare':
        from .data import prepare as prepare_inputs
        result=prepare_inputs(config,args.out)
    else:
        from .training import run_training
        result=run_training(config,args.out,resume=args.resume,stop_after_step=args.stop_after_step,
                            val_every=args.val_every,checkpoint_every=args.checkpoint_every)
    print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
    return result
