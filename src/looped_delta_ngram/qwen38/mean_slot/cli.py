"""Offline preparation and native EP4 training/evaluation entry points."""
import argparse
import json
from pathlib import Path


_PATHS = ('prepared', 'calibration_prepared', 'calibration', 'model_path', 'verification', 'runtime_output',
          'reference_config', 'raw_sources', 'raw_admission', 'entity_exclusions',
          'test_worlds', 'test_plan', 'test_sample', 'drift_plan', 'drift_worlds', 'drift_fixture', 'tokenizer_path',
          'source_tokenizer_path', 'archived_tokenizer', 'expert_dev', 'expert_spec', 'dev_worlds')


def load_config(path):
    path = Path(path).resolve()
    config = json.loads(path.read_bytes())
    if not isinstance(config, dict):
        raise ValueError('configuration must be a JSON object')
    for name in _PATHS:
        if isinstance(config.get(name), str):
            value = Path(config[name])
            config[name] = str((path.parent / value).resolve() if not value.is_absolute() else value.resolve())
    for field in ('raw_sources', 'raw_text_sources'):
        if isinstance(config.get(field), dict):
            config[field] = {name: str((path.parent / Path(value)).resolve())
                             for name, value in config[field].items()}
    if isinstance(config.get('reference_config'), dict):
        raise ValueError('CLI reference_config must name a frozen JSON file')
    return config


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest='command', required=True)
    for name in ('prepare', 'prepare-expert-dev', 'calibrate', 'calibrate-expert', 'train', 'evaluate', 'evaluate-drift'):
        item = commands.add_parser(name)
        item.add_argument('--config')
        item.add_argument('--out', required=True)
        item.add_argument('--prepared')
        if name == 'prepare-expert-dev':
            item.add_argument('--dev-worlds')
            item.add_argument('--max-records', type=int)
        if name in ('prepare', 'train'):
            item.add_argument('--qa-trajectories-per-update', type=int)
        if name not in ('prepare', 'prepare-expert-dev'):
            item.add_argument('--calibration')
            item.add_argument('--max-length', type=int)
        if name in ('calibrate-expert', 'train', 'evaluate', 'evaluate-drift'):
            item.add_argument('--allow-calibration-reuse', action='store_true')
            item.add_argument('--calibration-prepared')
        if name == 'train':
            item.add_argument('--resume')
            item.add_argument('--stop-after-step', type=int)
            item.add_argument('--val-steps')
            item.add_argument('--val-every', type=int)
            item.add_argument('--eval-batch-size', type=int)
        if name in ('calibrate', 'calibrate-expert'):
            item.add_argument('--expert-dev')
            item.add_argument('--expert-top-k', type=int)
        if name == 'calibrate-expert':
            item.add_argument('--run')
            item.add_argument('--checkpoint')
        if name in ('evaluate', 'evaluate-drift'):
            item.add_argument('--run')
            item.add_argument('--checkpoint')
            item.add_argument('--expert-fallback', action='store_true')
            item.add_argument('--expert-spec')
        if name == 'evaluate':
            item.add_argument('--split', choices=('val', 'test'), default='val')
            item.add_argument('--eval-batch-size', type=int)
    fork = commands.add_parser('prepare-vllm-fork')
    fork.add_argument('--source-package', required=True)
    fork.add_argument('--source-manifest')
    fork.add_argument('--out', required=True)
    snap = commands.add_parser('export-vllm-snapshot')
    snap.add_argument('--calibration', required=True)
    snap.add_argument('--out', required=True)
    snap.add_argument('--empty', action='store_true')
    snap.add_argument('--allow-idle-replace', action='store_true')
    return root


def main(argv=None):
    args = parser().parse_args(argv)
    if args.command == 'prepare-vllm-fork':
        from .vllm_fork import prepare_vllm_fork
        return prepare_vllm_fork(args.source_package, args.out, source_manifest=args.source_manifest)
    if args.command == 'export-vllm-snapshot':
        if not args.empty:
            raise ValueError('CLI export-vllm-snapshot currently exports --empty baseline snapshots; live/script workflows use save_vllm_snapshot')
        from .layout import PLELayout
        from .vllm_ple import write_vllm_binding
        from .vllm_snapshot import FrozenMeanSlotVLLMSnapshot, save_vllm_snapshot
        cal_manifest = json.loads((Path(args.calibration).resolve() / 'calibration.json').read_bytes())
        prior_contract = cal_manifest['prior']['contract']
        layout = PLELayout(tuple(prior_contract['head_offsets']), tuple(prior_contract['head_vocab_sizes']))
        vocab_size = int(prior_contract['vocab_size'])
        out_dir = Path(args.out).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        empty_snap = FrozenMeanSlotVLLMSnapshot.empty(
            layout=layout, vocab_size=vocab_size, identity={'kind': 'empty_baseline'},
        )
        snap_receipt = save_vllm_snapshot(out_dir / 'snapshot.pt', snapshot=empty_snap)
        bind_receipt = write_vllm_binding(
            out_dir / 'vllm_binding.json',
            layout=layout,
            mode='fixed_snapshot',
            snapshot_path=snap_receipt['path'],
            snapshot_sha256=snap_receipt['sha256'],
            identity=empty_snap.identity,
            allow_idle_replace=bool(args.allow_idle_replace),
            vocab_size=vocab_size,
        )
        return {**snap_receipt, **bind_receipt}
    if getattr(args, 'expert_spec', None) is not None and not getattr(args, 'expert_fallback', False):
        raise ValueError('--expert-spec requires --expert-fallback')
    config_path = args.config
    if config_path is None:
        if args.command == 'train' and args.resume:
            config_path = Path(args.out) / 'config.json'
        elif getattr(args, 'run', None):
            config_path = Path(args.run) / 'config.json'
        else:
            raise ValueError('--config is required for a new operation')
    config = load_config(config_path)
    for key in ('prepared', 'calibration_prepared', 'calibration', 'expert_dev', 'expert_spec', 'dev_worlds'):
        value = getattr(args, key, None)
        if value is not None:
            config[key] = str(Path(value).resolve())
    for key in ('max_length', 'val_steps', 'val_every', 'qa_trajectories_per_update',
                'eval_batch_size', 'expert_top_k'):
        value = getattr(args, key, None)
        if value is not None:
            config[key] = value
    if getattr(args, 'allow_calibration_reuse', False):
        config['allow_calibration_reuse'] = True
    if args.command == 'prepare':
        from .prepare import prepare
        return prepare(config, args.out)
    if args.command == 'prepare-expert-dev':
        from .expert_dev import prepare_expert_dev
        return prepare_expert_dev(
            config, args.out,
            prepared=config.get('prepared'),
            dev_worlds=config.get('dev_worlds'),
            max_records=args.max_records,
        )
    if args.command == 'calibrate':
        from .calibration import calibrate
        return calibrate(config, args.out, prepared=config['prepared'])
    if args.command == 'calibrate-expert':
        from .calibration import calibrate_expert_sidecar
        return calibrate_expert_sidecar(
            config, args.out,
            prepared=config['prepared'],
            calibration=config['calibration'],
            checkpoint=args.checkpoint,
            run=args.run,
        )
    if args.command == 'train':
        from .training import run_training
        return run_training(config, args.out, resume=args.resume, stop_after_step=args.stop_after_step)
    from .prepare import load_evaluation_records, load_drift_records
    from .runtime import build_runtime
    from .training import load_evaluation_checkpoint
    checkpoint = args.checkpoint or (str(Path(args.run)/'final.pt') if args.run else None)
    if checkpoint is None:
        raise ValueError('evaluation requires a committed training checkpoint')
    with build_runtime(config, prepared=config['prepared'], calibration=config['calibration']) as runtime:
        expert_receipt = None
        if args.expert_fallback and config.get('expert_spec') is not None:
            from .calibration import bind_expert_spec
            expert_receipt = bind_expert_spec(runtime, config['expert_spec'], calibration=config['calibration'])
        receipt = load_evaluation_checkpoint(runtime, checkpoint, config['prepared'], run=args.run,
                                             split=args.split if args.command == 'evaluate' else 'test')
        if args.command == 'evaluate':
            from .evaluation import evaluate
            eval_batch = config.get('eval_batch_size', config.get('qa_trajectories_per_update', 1))
            return evaluate(runtime, load_evaluation_records(config['prepared'], args.split), args.out,
                            split=args.split, expert_fallback=args.expert_fallback, checkpoint_receipt=receipt,
                            batch_size=eval_batch, expert_receipt=expert_receipt)
        from .drift import evaluate_drift
        return evaluate_drift(runtime, load_drift_records(config['prepared']), args.out,
                              expert_fallback=args.expert_fallback, expert_receipt=expert_receipt)


if __name__ == '__main__':
    main()
