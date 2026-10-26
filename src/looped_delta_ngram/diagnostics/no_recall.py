"""Frozen-checkpoint control: disable association/F2/D2, retain native hash reads.

All samples come from the parent run's saved data.json. The shared evaluator
preserves the original numerical behavior. This is a combined no-recall-loop control, not a no-memory
model and not an isolated ablation of the Top-8 weighting alone.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import time
from unittest.mock import patch

import torch

from looped_delta_ngram.train.checkpoint import load_addons_strict, load_checkpoint, package_source_hashes, sha256
from looped_delta_ngram.diagnostics.common import dump, resolve_saved_asset
from looped_delta_ngram.eval.conditions import get_condition


@torch.no_grad()
def evaluate_control(pilot, samples, evaluate_fn):
    """Execute the unchanged evaluator with guards proving the control boundary."""
    counts = {'native_read_calls': 0, 'fresh_turn_prefills': 0, 'D1_commits': 0, 'D3_commits': 0,
              'association_calls': 0, 'F2_calls': 0, 'D2_commits': 0}
    native, run_base, write = pilot.native, pilot.run_base, pilot.mem.write

    def audit_native(*args, **kwargs):
        counts['native_read_calls'] += 1
        return native(*args, **kwargs)

    def audit_base(*args, **kwargs):
        if kwargs.get('base_override') is not None:
            raise AssertionError('no_recall control unexpectedly executed F2')
        if kwargs.get('capture_entry') is not None:
            counts['fresh_turn_prefills'] += 1
        return run_base(*args, **kwargs)

    def audit_write(*args, **kwargs):
        stage = kwargs.get('stage', args[1] if len(args) > 1 else None)
        if stage not in ('D1', 'D3'):
            raise AssertionError(f'unexpected write stage in no_recall control: {stage}')
        result = write(*args, **kwargs)
        counts[stage+'_commits'] += 1
        return result

    with ExitStack() as stack:
        stack.enter_context(get_condition('no_recall').apply(pilot))
        stack.enter_context(patch.object(pilot, 'native', audit_native))
        stack.enter_context(patch.object(pilot, 'run_base', audit_base))
        stack.enter_context(patch.object(pilot.mem, 'write', audit_write))
        stack.enter_context(patch.object(pilot.mem, 'retrieve', side_effect=AssertionError('association executed in no_recall control')))
        stack.enter_context(patch.object(pilot.mem, 'write_row', side_effect=AssertionError('D2 executed in no_recall control')))
        result = evaluate_fn(pilot, samples)
    turns = sum(len(sample['facts']) + len(sample['questions']) for sample in samples)
    expected_prefills = 2*turns  # independent teacher-forced and generated trajectories
    if counts['D1_commits'] != expected_prefills or counts['fresh_turn_prefills'] != expected_prefills:
        raise AssertionError('no_recall changed the complete input/response turn protocol')
    if counts['native_read_calls'] < expected_prefills:
        raise AssertionError('native reads were unexpectedly skipped')
    expected_d3 = turns + sum(bool(prediction['completed']) for prediction in result['predictions'])
    if counts['D3_commits'] != expected_d3:
        raise AssertionError('D3 commit count differs from teacher-forced/generated EOS completions')
    if any(prediction.get('gate_executed') for prediction in result['predictions']):
        raise AssertionError('trace reports an executed loop in the no_recall control')
    result['no_recall_audit'] = {**counts, 'teacher_forced_and_free_turns': expected_prefills,
                               'expected_D3_from_EOS': expected_d3,
                               'actual_free_loop_execution_rate': 0.0,
                               'gate_hard_note': 'policy decision may remain true; gate_executed is false because recall is disabled'}
    return result


def compact_metrics(result):
    values = {name: result[name] for name in
              ('n_questions', 'color_accuracy', 'full_reply_exact_match', 'eos_completion', 'teacher_forced_ce')}
    values['question_color_ce'] = result.get('teacher_forced_token_metrics', {}).get('question', {}).get('color_ce')
    values['fact_color_ce'] = result.get('teacher_forced_token_metrics', {}).get('fact', {}).get('color_ce')
    return values


def existing_reference(path, samples, control):
    if not path.exists():
        return {'available': False, 'path': str(path)}
    value = json.loads(path.read_text(encoding='utf-8'))
    expected_ids = {sample['id'] for sample in samples}
    actual_ids = {prediction['episode'] for prediction in value.get('predictions', [])}
    if actual_ids != expected_ids:
        return {'available': True, 'comparable': False, 'path': str(path), 'sha256': sha256(path),
                'reason': 'reference evaluated a different episode set; no scalar difference reported'}
    normal = compact_metrics(value)
    disabled = compact_metrics(control)
    differences = {name: disabled[name]-normal[name] for name in normal
                   if name != 'n_questions' and normal[name] is not None and disabled[name] is not None}
    return {'available': True, 'comparable': True, 'path': str(path), 'sha256': sha256(path),
            'source': 'existing final evaluation in the same parent checkpoint directory',
            'normal_checkpoint_metrics': normal, 'no_recall_metrics': disabled,
            'no_recall_minus_normal': differences}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default=None)
    parser.add_argument('--root', type=Path)
    parser.add_argument('--model', type=Path)
    parser.add_argument('--writer-bundle', type=Path)
    parser.add_argument('--train-size', type=int, default=0, help='0 uses the complete saved train split')
    args = parser.parse_args(argv)
    checkpoint = args.checkpoint.resolve()
    parent = checkpoint.parent
    payload, compatibility_receipt = load_checkpoint(checkpoint, purpose='weights')
    settings = compatibility_receipt['effective_args']
    config = json.loads((parent/'config.json').read_text(encoding='utf-8'))
    if settings.get('dataset') not in ('controlled', 'expanded'):
        raise ValueError('incompatible dataset protocol')
    for name, expected in {'gate_policy': 'question_only',
                           'score_mode': 'cosine', 'temperature': 0.2}.items():
        if settings.get(name) != expected:
            raise ValueError(f'incompatible control protocol: {name}={settings.get(name)!r}')
    data_bytes = (parent/'data.json').read_bytes()
    data = json.loads(data_bytes)
    if args.train_size < 0 or args.train_size > len(data['train']):
        raise ValueError('train-size must be 0 or within the saved training split')
    train = data['train'][:args.train_size] if args.train_size else data['train']
    if not train or not data['test']:
        raise ValueError('empty evaluation split')
    data_hash = hashlib.sha256(data_bytes).hexdigest()
    if payload.get('lineage', {}).get('data_sha256', data_hash) != data_hash:
        raise ValueError('saved data differs from checkpoint lineage')
    args.out.mkdir(parents=True, exist_ok=False)
    out = args.out.resolve()
    from looped_delta_ngram.model.pilot import Pilot, REVISION
    from looped_delta_ngram.eval.evaluate import evaluate
    if config.get('model_revision') != REVISION:
        raise ValueError('model revision differs from parent configuration')
    manifest = {'checkpoint': str(checkpoint), 'checkpoint_sha256': sha256(checkpoint),
                'checkpoint_global_step': payload['step'], 'model_revision': REVISION,
                'parent_config_sha256': sha256(parent/'config.json'), 'data_sha256': data_hash,
                'input_mode': settings['input_mode'], 'no_recall': True,
                'disabled': ['association_QK_Top8_read', 'additional_F2_loop', 'D2_write'],
                'retained': ['D1_each_user_turn', 'native_fixed_hash_read_at_block1_and_each_decode_token',
                             'ordinary_assistant_response', 'D3_only_after_generated_or_teacher_forced_EOS'],
                'control_scope': 'combined_association_loop_control_not_no_memory_or_isolated_Top8_weighting',
                'sample_counts': {'train_episodes': len(train), 'test_episodes': len(data['test']),
                                  'train_questions': sum(len(s['questions']) for s in train),
                                  'test_questions': sum(len(s['questions']) for s in data['test'])},
                'checkpoint_compatibility': compatibility_receipt,
                'package_source_sha256': package_source_hashes(),
                'numerics': {'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
                             'allow_tf32': True, 'matches_parent_evaluation_settings': True}}
    dump(out/'config.json', manifest)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    pilot = Pilot(str(resolve_saved_asset(args.model or settings['model'], checkpoint, args.root)),
                  args.device or settings['device'], settings['input_mode'],
                  settings['seed'], str(resolve_saved_asset(args.writer_bundle or settings['writer_bundle'], checkpoint, args.root)), score_mode=settings['score_mode'],
                  temperature=settings['temperature'], gate_policy=settings['gate_policy'], diagnostics=True,
                  retrieval_space=settings['retrieval_space'])
    load_addons_strict(pilot, payload['addons'])
    pilot.requires_grad_(False).eval()
    pilot.gate_warmup = False
    del payload
    start = time.time()
    summary = {'config': manifest, 'results': {}, 'normal_references': {}}
    for split, samples, reference_name in (('test', data['test'], 'test.json'), ('train_fit', train, 'train_fit.json')):
        result = evaluate_control(pilot, samples, evaluate)
        dump(out/(split+'.json'), result)
        summary['results'][split] = {key: value for key, value in result.items() if key != 'predictions'}
        # Continuations save train_fit_stepNNNN.json at their final global step.
        reference = parent/reference_name
        if split == 'train_fit' and not reference.exists():
            reference = parent/f'train_fit_step{manifest["checkpoint_global_step"]:04}.json'
        summary['normal_references'][split] = existing_reference(reference, samples, result)
        print(json.dumps({'event': split, 'metrics': compact_metrics(result),
                          'audit': result['no_recall_audit'],
                          'normal_reference': summary['normal_references'][split]}), flush=True)
    summary['elapsed_seconds'] = time.time()-start
    dump(out/'summary.json', summary)
    print(json.dumps({'event': 'complete', 'out': str(out)}), flush=True)


if __name__ == '__main__':
    main()
