"""The sole installed command: ldn {train,eval,diagnose,data} --config FILE."""
import argparse
import json
from .config import load_config


def main(argv=None):
    parser = argparse.ArgumentParser(prog='ldn', description=__doc__)
    parser.add_argument('--version', action='version', version='looped-delta-ngram 0.1.0')
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('train', 'eval', 'diagnose', 'data'):
        command = sub.add_parser(name)
        command.add_argument('--config', required=True)
        command.add_argument('--print-config', action='store_true', help='validate and print resolved paths without execution')
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config, args.command)
        if args.print_config:
            print(json.dumps(config, indent=2, ensure_ascii=False))
            return 0
        if args.command == 'train':
            from .train.loop import train
            train(config)
        elif args.command == 'eval':
            from .eval.evaluate import run_evaluation
            run_evaluation(config)
        elif args.command == 'diagnose':
            from .diagnostics import run_diagnostic
            run_diagnostic(config)
        else:
            from .data import run_data
            print(json.dumps(run_data(config), indent=2, ensure_ascii=False))
    except (ValueError, OSError, KeyError) as error:
        parser.error(str(error))
    return 0
