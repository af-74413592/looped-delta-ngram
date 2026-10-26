"""Read-only real-Pilot G path diagnosis: full six-turn trajectory and local pairs.

No optimizer, timing supervision, BCE, KD, or parameter updates. The original
Pilot.answer runs teacher-forced assistant CE. Local policy/intervention pairs
reuse detached incoming memory values, avoiding gradients through earlier Gs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import time
from unittest.mock import patch

import torch

from looped_delta_ngram.train.checkpoint import load_addons_strict, load_checkpoint, package_source_hashes
from looped_delta_ngram.model.pilot import REVISION, Pilot
from looped_delta_ngram.data.worlds import COLORS
from looped_delta_ngram.diagnostics.common import dump, resolve_saved_asset

MODEL_ID = 'Qwen/Qwen3-0.6B'
MODEL_SHA256 = 'f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b'
CORE_SOURCES = ('runner.py', 'memory.py', 'provenance_diagnostics.py')


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def tensor_bytes(tensor):
    return tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


def addon_fingerprint(pilot):
    digest = hashlib.sha256()
    for name, value in sorted(pilot.state_dict().items()):
        if not name.startswith('base.'):
            digest.update(name.encode())
            digest.update(str((tuple(value.shape), value.dtype)).encode())
            digest.update(tensor_bytes(value))
    return digest.hexdigest()


def memory_fingerprint(state):
    digest = hashlib.sha256()
    digest.update(json.dumps({'owner': state.owner, 'counts': sorted(state.counts.items()),
                              'commits': state.commits, 'events': state.events}, sort_keys=True).encode())
    for row, value in sorted(state.delta.items()):
        digest.update(str((row, tuple(value.shape), value.dtype)).encode())
        digest.update(tensor_bytes(value))
    return digest.hexdigest()


def diagnostic_turns(sample):
    """Metadata whitelist deliberately excludes recall_timing_label and entities."""
    if len(sample['facts']) != 4 or len(sample['questions']) != 2:
        raise ValueError('this diagnostic requires the saved four-fact/two-question episode')
    turns = []
    for fact in sample['facts']:
        colors = set(re.findall(r'\b(red|blue|green|yellow)\b', fact.lower()))
        turns.append({'question': fact, 'target': 'Noted. ' + fact, 'turn_type': 'fact',
                      'color': next(iter(colors)) if len(colors) == 1 else None})
    turns.extend({'question': qa['question'], 'target': qa['target'],
                  'color': qa.get('color'), 'turn_type': 'question'} for qa in sample['questions'])
    return turns


def gradient_summary(gradient, *, reason=None):
    if gradient is None:
        return {'connected': False, 'status': reason or 'unused_in_loss_graph',
                'abs_sum': None, 'abs_max': None, 'l2': None, 'scalar': None}
    value = gradient.detach().float()
    abs_sum, abs_max, norm = torch.stack((value.abs().sum(), value.abs().max(), value.norm())).cpu().tolist()
    return {'connected': True, 'status': 'numerically_zero' if abs_sum == 0 else 'nonzero',
            'abs_sum': abs_sum, 'abs_max': abs_max, 'l2': norm,
            'scalar': float(value) if value.numel() == 1 else None}


def loss_gradients(pilot, loss, probability):
    inputs = {'current_gate_probability': probability,
              'G_weight': pilot.mem.memory_gate.weight, 'G_bias': pilot.mem.memory_gate.bias}
    eligible = {name: value for name, value in inputs.items() if value.requires_grad}
    gradients = (torch.autograd.grad(loss, tuple(eligible.values()), retain_graph=True, allow_unused=True)
                 if loss.requires_grad and eligible else [None] * len(eligible))
    found = dict(zip(eligible, gradients))
    return {name: gradient_summary(found.get(name), reason=(
                'input_requires_grad_false' if not value.requires_grad else
                'loss_requires_grad_false' if not loss.requires_grad else None))
            for name, value in inputs.items()}


def observed_turn(pilot, state, qa, *, policy, force_gate=None):
    pilot.gate_policy = policy
    pilot.last_trace = []
    before = dict(state.commits)
    prepare = pilot.prepare
    def forced_prepare(*args, **kwargs):
        kwargs['gate_value'] = force_gate
        return prepare(*args, **kwargs)
    if force_gate is None:
        next_state, loss, pred = pilot.answer(state, qa, training=True, trace=True)
    else:
        with patch.object(pilot, 'prepare', forced_prepare):
            next_state, loss, pred = pilot.answer(state, qa, training=True, trace=True)
    if loss is None or len(pilot.last_trace) != 1:
        raise AssertionError('expected one real Pilot.answer trace and assistant CE')
    trace = pilot.last_trace[0]
    probability = trace['gate_probability_tensor']
    record = {'policy': policy, 'forced_gate': force_gate, 'turn_type': qa['turn_type'],
              'input_text': qa['question'], 'target': qa['target'], 'reply': pred['text'],
              'generated_token_ids': list(pilot.last_reply_ids), 'completed': pred['completed'],
              'assistant_ce': float(loss.detach()), 'loss_requires_grad': loss.requires_grad,
              'gate_probability': trace['gate_probability'], 'gate_hard': trace['gate_hard'],
              'gate_executed': trace['gate_executed'], 'gate_reason': trace['gate_reason'],
              'gate_probability_requires_grad': probability.requires_grad,
              'G_weight_requires_grad': pilot.mem.memory_gate.weight.requires_grad,
              'G_bias_requires_grad': pilot.mem.memory_gate.bias.requires_grad,
              'turn_recall_allowed_metadata': pilot.turn_recall_allowed,
              'gradients': loss_gradients(pilot, loss, probability),
              'turn_commits': {key: next_state.commits[key] - before[key] for key in before}}
    pilot.last_trace, pilot.last_read_result = [], None
    return next_state, loss, record


def local_policy_pairs(pilot, incoming_state, qa, *, include_forced=True):
    """Same incoming values and target; prior trajectory graphs are detached."""
    incoming = incoming_state.detach()
    fingerprint = memory_fingerprint(incoming)
    results = {}
    conditions = [('learned', 'learned', None), ('question_only_structural', 'question_only', None)]
    if include_forced:
        conditions += [('forced_0', 'learned', 0.0), ('forced_1', 'learned', 1.0)]
    for name, policy, forced in conditions:
        if memory_fingerprint(incoming) != fingerprint:
            raise AssertionError('a local diagnostic mutated its incoming memory')
        _, _, result = observed_turn(pilot, incoming.fork(), qa, policy=policy, force_gate=forced)
        result['incoming_memory_sha256'] = fingerprint
        results[name] = result
    if memory_fingerprint(incoming) != fingerprint:
        raise AssertionError('a local diagnostic mutated its incoming memory')
    return {'incoming_memory_sha256': fingerprint, 'incoming_rows': len(incoming.delta),
            'history_gradient_policy': 'incoming_memory_values_detached_for_every_local_pair',
            'question_only_probe': 'G_requires_grad_true_to_isolate_branch_disconnect; historical_constructor_froze_G',
            'conditions': results,
            'forced_CE_1_minus_0': (results['forced_1']['assistant_ce'] - results['forced_0']['assistant_ce']
                                   if include_forced else None),
            'forced_effect_scope': 'current_teacher_forced_reply_including_D2_and_native_decode_effects; not_supervision'}


@torch.enable_grad()
def diagnose_episode(pilot, sample, *, include_forced=True, progress=None):
    if any(parameter.grad is not None for parameter in pilot.parameters()):
        raise ValueError('diagnostic expects a fresh model with no accumulated gradients')
    previous_requires = {name: p.requires_grad for name, p in pilot.named_parameters()}
    previous = {name: getattr(pilot, name) for name in
                ('gate_policy', 'gate_warmup', 'no_d2', 'no_d3', 'no_recall')}
    before = addon_fingerprint(pilot)
    for name, parameter in pilot.named_parameters():
        parameter.requires_grad_(not name.startswith('base.'))
    pilot.gate_warmup = pilot.no_d2 = pilot.no_d3 = pilot.no_recall = False
    turns, losses, records = diagnostic_turns(sample), [], []
    state = pilot.mem.empty(sample['id'])
    try:
        for index, qa in enumerate(turns):
            incoming = state
            # Complete the current learned branch first, then independent local
            # clones. Neither a paired reply nor its memory enters the trajectory.
            state, loss, trajectory = observed_turn(pilot, incoming, qa, policy='learned')
            losses.append(loss)
            pairs = local_policy_pairs(pilot, incoming, qa, include_forced=include_forced)
            record = {'turn_index': index, 'turn_type': qa['turn_type'],
                      'learned_trajectory': trajectory, 'local_pairs': pairs}
            records.append(record)
            if progress is not None:
                progress(record)
        pilot.gate_policy = 'learned'
        trajectory_loss = torch.stack(losses).mean()
        trajectory_loss.backward()
        accumulated = {name: gradient_summary(parameter.grad) for name, parameter in
                       (('G_weight', pilot.mem.memory_gate.weight), ('G_bias', pilot.mem.memory_gate.bias))}
        after = addon_fingerprint(pilot)
        if after != before:
            raise AssertionError('diagnostic changed parameter or buffer values')
        return {'episode': sample['id'], 'n_turns': len(records), 'turns': records,
                'trajectory_ce': float(trajectory_loss.detach()), 'trajectory_backward_gradients': accumulated,
                'trajectory_gradient_scope': 'unbroken_six_turn_memory_graph; per_turn_G_parameter_gradients_can_include_history',
                'local_gradient_scope': 'detached_same_incoming_values_isolate_current_turn_G',
                'memory': state.metadata(), 'addons_before_sha256': before, 'addons_after_sha256': after,
                'parameters_unchanged': True, 'optimizer_created': False,
                'timing_labels_or_auxiliary_losses': False,
                'original_G_requires_grad': {key: value for key, value in previous_requires.items()
                                             if key.startswith('mem.memory_gate.')},
                'probe_G_requires_grad': True,
                'historical_question_only_constructor_G_requires_grad': False}
    finally:
        for name, parameter in pilot.named_parameters():
            parameter.requires_grad_(previous_requires[name])
            parameter.grad = None
        for name, value in previous.items():
            setattr(pilot, name, value)
        pilot.last_trace, pilot.last_read_result = [], None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default=None)
    parser.add_argument('--root', type=Path)
    parser.add_argument('--model', type=Path)
    parser.add_argument('--writer-bundle', type=Path)
    parser.add_argument('--split', default='train')
    parser.add_argument('--episode-index', type=int, default=0)
    parser.add_argument('--skip-forced-pairs', action='store_true')
    args = parser.parse_args(argv)
    checkpoint = args.checkpoint.resolve()
    config_path = checkpoint.parent / 'config.json'
    payload, compatibility_receipt = load_checkpoint(checkpoint, purpose='weights')
    settings = compatibility_receipt['effective_args']
    for name, expected in {'input_mode': 'recompose', 'score_mode': 'cosine', 'temperature': 0.2}.items():
        if settings.get(name) != expected:
            raise ValueError(f'incompatible checkpoint setting: {name}')
    if settings.get('gate_policy') not in ('question_only', 'learned'):
        raise ValueError('unsupported saved gate policy')
    data_path = checkpoint.parent / 'data.json'
    data_hash = file_hash(data_path)
    if payload.get('lineage', {}).get('data_sha256', data_hash) != data_hash:
        raise ValueError('saved dataset differs from checkpoint lineage')
    data = json.loads(data_path.read_text(encoding='utf-8'))
    samples = data.get(args.split, [])
    if not 0 <= args.episode_index < len(samples):
        raise ValueError('episode-index is outside the saved split')
    sample = samples[args.episode_index]
    diagnostic_turns(sample)
    model = resolve_saved_asset(args.model or settings['model'], checkpoint, args.root)
    writer = resolve_saved_asset(args.writer_bundle or settings['writer_bundle'], checkpoint, args.root)
    model_weight = model / 'model.safetensors'
    if file_hash(model_weight) != MODEL_SHA256:
        raise ValueError('model.safetensors differs from the pinned Qwen3-0.6B backbone')
    args.out.mkdir(parents=True, exist_ok=False)
    if torch.cuda.is_initialized():
        raise RuntimeError('run diagnosis in a fresh process before CUDA initialization')
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_num_threads(4)
    manifest = {'checkpoint': str(checkpoint), 'checkpoint_sha256': file_hash(checkpoint),
                'checkpoint_step': payload['step'], 'checkpoint_gate_policy': settings['gate_policy'],
                'historical_question_only_constructor_G_requires_grad': False,
                'model_id': MODEL_ID, 'model_revision': REVISION, 'model_path': str(model.resolve()),
                'model_weight_sha256': MODEL_SHA256, 'parent_config_sha256': file_hash(config_path),
                'saved_data_sha256': data_hash, 'split': args.split, 'episode_index': args.episode_index,
                'episode_id': sample['id'], 'trajectory_gate_policy': 'learned', 'gate_warmup': False,
                'device': args.device or settings['device'], 'include_forced_pairs': not args.skip_forced_pairs,
                'optimizer_or_training_updates': False, 'timing_supervision_BCE_cost_KD': False,
                'control_requires_grad': 'G_enabled_even_for_question_only_to_measure_branch_disconnect',
                'numerics': {'deterministic_algorithms': True, 'CUBLAS_WORKSPACE_CONFIG': ':4096:8', 'allow_tf32': True},
                'checkpoint_compatibility': compatibility_receipt,
                'package_source_sha256': package_source_hashes()}
    dump(args.out / 'config.json', manifest)
    dump(args.out / 'episode.json', sample)
    pilot = Pilot(str(model), args.device or settings['device'], settings['input_mode'],
                  settings['seed'], str(writer), score_mode=settings['score_mode'],
                  temperature=settings['temperature'], gate_policy=settings['gate_policy'], diagnostics=True,
                  retrieval_space=settings['retrieval_space'])
    load_addons_strict(pilot, payload['addons'])
    loaded_g_exact = all(torch.equal(value.detach().cpu(), payload['addons']['mem.memory_gate.' + name])
                         for name, value in pilot.mem.memory_gate.named_parameters())
    if not loaded_g_exact:
        raise AssertionError('loaded G tensors differ from checkpoint')
    pilot.eval()
    del payload
    started = time.time()
    def progress(record):
        with (args.out / 'turns.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(record) + '\n')
        print(json.dumps({'event': 'turn_complete', 'turn_index': record['turn_index'],
                          'turn_type': record['turn_type'],
                          'trajectory_gate': record['learned_trajectory']['gate_probability'],
                          'probability_gradient': record['learned_trajectory']['gradients']['current_gate_probability'],
                          'forced_CE_1_minus_0': record['local_pairs']['forced_CE_1_minus_0']}), flush=True)
    result = diagnose_episode(pilot, sample, include_forced=not args.skip_forced_pairs, progress=progress)
    dump(args.out / 'diagnosis.json', {'config': manifest, 'loaded_G_bit_exact': loaded_g_exact,
                                     'elapsed_seconds': time.time() - started, **result})
    print(json.dumps({'event': 'complete', 'out': str(args.out.resolve()),
                      'trajectory_backward_gradients': result['trajectory_backward_gradients'],
                      'parameters_unchanged': result['parameters_unchanged']}), flush=True)


if __name__ == '__main__':
    main()
