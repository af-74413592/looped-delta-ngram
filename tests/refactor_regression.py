"""Run old/new implementations in separate deterministic GPU processes.

This is an explicit regression command, not a default pytest GPU test. It writes
every pre-clipping trainable gradient and loss, then compares with torch.equal.
No tolerance, rounding, or aggregate gradient norm can hide a mismatch.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def compare_values(first, second, path='root'):
    import torch
    if isinstance(first, torch.Tensor) or isinstance(second, torch.Tensor):
        if not (isinstance(first, torch.Tensor) and isinstance(second, torch.Tensor)
                and first.dtype == second.dtype and torch.equal(first, second)):
            raise AssertionError('tensor differs: '+path)
    elif isinstance(first, dict) or isinstance(second, dict):
        if not isinstance(first, dict) or not isinstance(second, dict) or first.keys() != second.keys():
            raise AssertionError('dictionary keys differ: '+path)
        for key in first:
            compare_values(first[key], second[key], path+'.'+str(key))
    elif isinstance(first, (list, tuple)) or isinstance(second, (list, tuple)):
        if type(first) is not type(second) or len(first) != len(second):
            raise AssertionError('sequence differs: '+path)
        for index, (a, b) in enumerate(zip(first, second)):
            compare_values(a, b, path+f'[{index}]')
    elif type(first) is not type(second) or first != second:
        raise AssertionError(f'value differs: {path}: {first!r} != {second!r}')


def configure_determinism(seed):
    # This variable is also set before worker process creation and torch import.
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    import torch
    random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def verify_frozen_reference(root):
    manifest = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))['files']
    for name, expected in manifest.items():
        if digest(root / name) != expected:
            raise ValueError('frozen legacy reference changed: '+name)
    return manifest


def worker(cli):
    import torch
    configure_determinism(cli.seed)
    legacy = Path(cli.legacy_root).resolve()
    verify_frozen_reference(legacy)
    package_root = Path(__file__).resolve().parents[1]
    if cli.worker == 'old':
        sys.path.insert(0, str(legacy))
        from runner import Pilot
        from continue_training import optimizer_for, load_addons_strict, restore_rng, sample_index
        from train_mixed import migrate_optimizer_for_unfrozen_gate
        from hop_memory import HopPilot, group_hop_examples
    else:
        sys.path.insert(0, str(package_root / 'src'))
        from looped_delta_ngram.model import Pilot
        from looped_delta_ngram.train.checkpoint import (optimizer_for, load_addons_strict,
            migrate_optimizer_for_unfrozen_gate, load_checkpoint)
        from looped_delta_ngram.utils.rng import restore_rng, sample_index
        HopPilot = Pilot
    document = json.loads(Path(cli.controlled_data).read_text(encoding='utf-8'))
    if len(document['train']) != 16:
        raise ValueError('fresh controlled regression requires original sixteen training episodes')
    settings = {'writer_lr': .0003, 'lr': .001}

    def construct(cls=Pilot, policy='question_only'):
        options = {'retrieval_space': 'registered'} if cli.worker == 'new' else {}
        return cls(cli.model, cli.device, 'recompose', cli.seed, cli.writer_bundle,
                   score_mode='cosine', temperature=.2, gate_policy=policy, diagnostics=True, **options)

    def train_two(pilot, samples, opt, trainable, rng, order, generic=False):
        records = []
        for local_step in range(2):
            sample = samples[sample_index(rng, order, local_step)]
            opt.zero_grad(set_to_none=True)
            pilot.gate_warmup = False
            # The first 2 updates of the original 80-step anneal are dense.
            kwargs = ({'training': True, 'retrieval_mode': 'hard', 'alpha': 1.,
                       'trace': True, 'max_tokens': cli.max_tokens} if generic else
                      {'retrieval_mode': 'dense', 'alpha': 0., 'trace': local_step == 0})
            loss, _, _ = pilot.episode(sample, **kwargs)
            loss.backward()
            gradients = {name: None if p.grad is None else p.grad.detach().cpu().clone()
                         for name, p in pilot.named_parameters() if p.requires_grad}
            if any(p.grad is not None for p in pilot.base.parameters()):
                raise AssertionError('frozen backbone got gradients')
            record = {'step': local_step+1, 'sample_id': sample['id'],
                      'loss': loss.detach().cpu().clone(), 'gradients': gradients}
            norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            record['clipped_from_norm'] = norm.detach().cpu().clone()
            opt.step()
            record['addons_after_step'] = {name: value.detach().cpu().clone()
                                          for name, value in pilot.state_dict().items()
                                          if not name.startswith('base.')}
            record['optimizer_after_step'] = opt.state_dict()
            # Move optimizer snapshots to CPU and detach storage before next update.
            import copy
            record['optimizer_after_step'] = copy.deepcopy(record['optimizer_after_step'])
            for state in record['optimizer_after_step']['state'].values():
                for key, value in state.items():
                    if isinstance(value, torch.Tensor): state[key] = value.cpu()
            records.append(record)
            pilot.last_trace = []
        return records

    pilot = construct()
    initial = {name: value.detach().cpu().clone() for name, value in pilot.state_dict().items()
               if not name.startswith('base.')}
    opt, trainable, _ = optimizer_for(pilot, settings)
    rng = random.Random(cli.seed); order = list(range(len(document['train']))); rng.shuffle(order)
    training = train_two(pilot, document['train'], opt, trainable, rng, order)
    del pilot, opt, trainable
    if torch.cuda.is_available(): torch.cuda.empty_cache()

    payload = torch.load(cli.checkpoint, map_location='cpu', weights_only=True)
    if payload.get('step') != 528:
        raise ValueError('fixed checkpoint regression requires the saved 528-step checkpoint')
    if cli.worker == 'new':
        _, receipt = load_checkpoint(cli.checkpoint, purpose='weights')
        Path(cli.worker_out).with_suffix('.load_receipt.json').write_text(
            json.dumps(receipt, indent=2), encoding='utf-8')
    pilot = construct()
    load_addons_strict(pilot, payload['addons']); pilot.gate_warmup = False
    pilot.eval()
    # Capture token IDs from each actual original answer call without retokenizing.
    original_answer = pilot.answer
    actual_turns = []
    def capture_answer(*args, **kwargs):
        state, loss, prediction = original_answer(*args, **kwargs)
        actual_turns.append({'text': prediction['text'], 'completed': prediction['completed'],
                             'token_ids': list(pilot.last_reply_ids)})
        return state, loss, prediction
    pilot.answer = capture_answer
    evaluation = []
    with torch.no_grad():
        for sample in document['validation'][:4]:
            actual_turns.clear()
            pilot.episode(sample, training=False, retrieval_mode='hard', alpha=1., trace=False)
            evaluation.append({'episode': sample['id'], 'turns': list(actual_turns)})
    if len(evaluation) != 4 or any(len(item['turns']) != 6 for item in evaluation):
        raise AssertionError('fixed evaluation must cover four complete six-turn episodes')
    del pilot, original_answer
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    results = {'initial_addons': initial, 'controlled_two_steps': training, 'checkpoint528_free': evaluation}
    if cli.mixed_data:
        mixed_document = json.loads(Path(cli.mixed_data).read_text(encoding='utf-8'))
        if cli.worker == 'old':
            samples = group_hop_examples(mixed_document, ['train'])
        else:
            from looped_delta_ngram.data.schema import normalize_document
            samples = normalize_document(mixed_document, ['train'])
        pilot = construct(HopPilot, 'learned')
        load_addons_strict(pilot, payload['addons']); pilot.gate_warmup = False
        opt, trainable, names = optimizer_for(pilot, payload['args'])
        migrate_optimizer_for_unfrozen_gate(opt, payload['optimizer'], names,
                                            payload['optimizer_parameter_names'])
        rng = random.Random(); restore_rng(payload, rng); rng.seed(cli.stage_seed)
        order = list(range(len(samples))); rng.shuffle(order)
        results['mixed_two_steps'] = train_two(pilot, samples, opt, trainable, rng, order, generic=True)
    torch.save(results, cli.worker_out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--legacy-root', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--writer-bundle', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--controlled-data', required=True)
    parser.add_argument('--mixed-data')
    parser.add_argument('--out', required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--seed', type=int, default=17)
    parser.add_argument('--stage-seed', type=int, default=271828)
    parser.add_argument('--max-tokens', type=int, default=160)
    parser.add_argument('--worker', choices=('old', 'new'), help=argparse.SUPPRESS)
    parser.add_argument('--worker-out', help=argparse.SUPPRESS)
    cli = parser.parse_args()
    if cli.worker:
        worker(cli); return
    out = Path(cli.out).resolve(); out.mkdir(parents=True, exist_ok=False)
    manifest = verify_frozen_reference(Path(cli.legacy_root).resolve())
    env = {**os.environ, 'CUBLAS_WORKSPACE_CONFIG': ':4096:8', 'PYTHONDONTWRITEBYTECODE': '1'}
    args = sys.argv[1:]
    for implementation in ('old', 'new'):
        command = [sys.executable, '-B', str(Path(__file__).resolve()), *args,
                   '--worker', implementation, '--worker-out', str(out / (implementation+'.pt'))]
        with (out / (implementation+'.log')).open('w', encoding='utf-8') as stream:
            completed = subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT, check=False)
        if completed.returncode:
            raise RuntimeError(f'{implementation} worker failed; inspect {out / (implementation+".log")}')
    import torch
    old = torch.load(out / 'old.pt', map_location='cpu', weights_only=True)
    new = torch.load(out / 'new.pt', map_location='cpu', weights_only=True)
    report = {'passed': False, 'comparison': 'torch.equal for every loss, gradient, addon, optimizer tensor',
              'isolated_processes': True, 'deterministic_algorithms': True,
              'controlled_schedule': 'first_two_updates_of_original_80_step_anneal_dense_alpha0',
              'checkpoint_sha256': digest(cli.checkpoint), 'controlled_data_sha256': digest(cli.controlled_data),
              'legacy_reference_sha256': manifest,
              'mixed_data_sha256': digest(cli.mixed_data) if cli.mixed_data else None,
              'free_evaluation': 'checkpoint528 validation first4 episodes; all24 turns text/tokenIDs/EOS'}
    try:
        compare_values(old, new)
        report['passed'] = True
    except AssertionError as error:
        report['failure'] = str(error)
        raise
    finally:
        (out / 'comparison.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
