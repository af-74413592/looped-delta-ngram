"""Repeat complete input/reply/write cycles under frozen P1 weights.

Each cycle has four fact turns and two question turns. Memory persists between
cycles, while the original Pilot.answer creates fresh working KV per turn.
This evaluates additional compute/exposure, not a training improvement.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import time
from unittest.mock import patch

import torch

from looped_delta_ngram.train.checkpoint import load_addons_strict, load_checkpoint, package_source_hashes, sha256
from looped_delta_ngram.eval.conditions import counterfactual_samples
from looped_delta_ngram.diagnostics.common import dump, resolve_saved_asset


def configure_deterministic_diagnostics():
    """Use deterministic kernels for strict reset parity, only in this process.

    The original CUDA index_add can differ at float32's last bits when several
    events share a row. The same original episode failed its own exact repeat
    check before this setting. Both helper and reference use these settings;
    no tolerance is added to any equality check.
    """
    if torch.cuda.is_initialized():
        raise RuntimeError('start repetition diagnostics in a fresh process before CUDA initialization')
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    return {'deterministic_algorithms': True, 'cublas_workspace_config': ':4096:8',
            'cudnn_benchmark': False, 'cudnn_deterministic': True,
            'scope': 'diagnostic_process_only',
            'comparison_to_training': 'same_mathematical_operations_with_deterministic_kernel_selection; may_differ_from_original_eval_in_last_bits',
            'parity_criterion': 'exact_no_tolerance'}


def select_samples(samples, size=8):
    """Cover distinct worlds first, then alternate question groups if requested."""
    first, remaining, seen = [], [], set()
    for sample in samples:
        world = tuple(sorted(tuple(pair) for pair in sample['world']))
        if world in seen:
            remaining.append(sample)
        else:
            first.append(sample)
            seen.add(world)
    ordered = first + remaining
    if size < 0 or size > len(ordered):
        raise ValueError('eval-size must be 0 (all) or within the training split')
    return ordered[:size] if size else ordered


def cycle_turns(sample):
    facts = [{'question': fact, 'target': 'Noted. '+fact,
              'color': re.search(r'\b(red|blue|green|yellow)\b', fact)[0],
              'entity': fact.split(' ', 1)[0], 'turn_type': 'fact',
              'recall_timing_label': 0} for fact in sample['facts']]
    questions = [{**qa, 'turn_type': 'question', 'recall_timing_label': 1}
                 for qa in sample['questions']]
    if len(facts) != 4 or len(questions) != 2:
        raise ValueError('repetition protocol requires four facts and two questions')
    return facts + questions


def run_cycle(pilot, state, sample, *, training=False):
    """One whole conversational block; deliberately never calls episode/reset."""
    pilot.last_trace = []
    losses, predictions = [], []
    for turn_index, qa in enumerate(cycle_turns(sample)):
        # Only persistent memory crosses this call. No KV or previous raw text
        # is passed to answer; its prepare starts a new working state each turn.
        previous_trace_count = len(pilot.last_trace)
        state, loss, pred = pilot.answer(state, qa, training, retrieval_mode='hard', alpha=1.0, trace=True)
        if loss is not None:
            losses.append(loss)
        pred = {**pred, 'episode': sample['id'], 'turn_index': turn_index,
                'target': qa['target'], 'color': qa['color'], 'entity': qa['entity'],
                'turn_type': qa['turn_type'], 'recall_timing_label': qa['recall_timing_label'],
                'generated_token_ids': list(pilot.last_reply_ids)}
        if len(pilot.last_trace) > previous_trace_count:
            trace = pilot.last_trace[-1]
            pred.update({key: trace[key] for key in
                         ('gate_probability', 'gate_hard', 'gate_executed', 'gate_reason')})
        read = getattr(pilot, 'last_read_result', None)
        if read is not None:
            pred['retrieval'] = read.summary()
        predictions.append(pred)
    pilot.last_trace = []
    pilot.last_read_result = None
    return state, torch.stack(losses).mean() if losses else None, predictions


def states_equal(first, second):
    if (first.owner != second.owner or first.counts != second.counts
            or first.commits != second.commits or first.events != second.events
            or set(first.delta) != set(second.delta)):
        return False
    if any(not torch.equal(first.delta[row], second.delta[row]) for row in first.delta):
        return False
    for stage in first.beta_values:
        a, b = first.beta_values[stage], second.beta_values[stage]
        if len(a) != len(b) or any(not torch.equal(x, y) for x, y in zip(a, b)):
            return False
    return True


def state_difference_report(first, second):
    """Failure-only diagnostics; this does not change exact equality criteria."""
    common = set(first.delta) & set(second.delta)
    differences = [(row, first.delta[row], second.delta[row]) for row in common
                   if not torch.equal(first.delta[row], second.delta[row])]
    beta_differences = []
    for stage in first.beta_values:
        for index, (a, b) in enumerate(zip(first.beta_values[stage], second.beta_values[stage])):
            if not torch.equal(a, b):
                beta_differences.append((stage, index, a, b))
    return {'owner_equal': first.owner == second.owner,
            'counts_equal': first.counts == second.counts,
            'commits': [first.commits, second.commits],
            'events': [first.events, second.events],
            'delta_keys_equal': set(first.delta) == set(second.delta),
            'different_delta_rows': len(differences),
            'delta_max_abs_error': max((float((a-b).abs().max()) for _, a, b in differences), default=0.0),
            'delta_examples': [{'row': list(row), 'max_abs_error': float((a-b).abs().max())}
                               for row, a, b in differences[:5]],
            'beta_lengths': {stage: [len(first.beta_values[stage]), len(second.beta_values[stage])]
                             for stage in first.beta_values},
            'different_beta_batches': len(beta_differences),
            'beta_max_abs_error': max((float((a-b).abs().max()) for _, _, a, b in beta_differences), default=0.0)}


def assert_original_cycle_parity(pilot, sample, training, first_state, first_loss, first_predictions):
    """A fresh original episode is also a second independent reset execution."""
    original_answer = pilot.answer
    captured_tokens = []

    def capture(*args, **kwargs):
        value = original_answer(*args, **kwargs)
        captured_tokens.append(list(pilot.last_reply_ids))
        return value

    with patch.object(pilot, 'answer', capture):
        loss, predictions, state = pilot.episode(sample, training=training,
                                                retrieval_mode='hard', alpha=1.0, trace=True)
    same_predictions = len(predictions) == len(first_predictions) and all(
        a['text'] == b['text'] and a['completed'] == b['completed'] and a['tokens'] == b['tokens']
        and tokens == b['generated_token_ids']
        for a, b, tokens in zip(predictions, first_predictions, captured_tokens))
    same_loss = (loss is None and first_loss is None) or (
        loss is not None and first_loss is not None and torch.equal(loss, first_loss))
    same_state = states_equal(state, first_state)
    if not (same_predictions and same_loss and same_state):
        report = {'episode': sample['id'], 'training': training,
                  'predictions_exact': same_predictions, 'mean_ce_exact': same_loss,
                  'state_exact': same_state,
                  'original_ce': float(loss) if loss is not None else None,
                  'helper_ce': float(first_loss) if first_loss is not None else None,
                  'prediction_differences': [
                      {'turn': index, 'original_text': a['text'], 'helper_text': b['text'],
                       'original_ids': tokens, 'helper_ids': b['generated_token_ids'],
                       'original_eos': a['completed'], 'helper_eos': b['completed']}
                      for index, (a, b, tokens) in enumerate(zip(predictions, first_predictions, captured_tokens))
                      if a['text'] != b['text'] or a['completed'] != b['completed']
                      or tokens != b['generated_token_ids']],
                  'state_differences': state_difference_report(state, first_state)}
        failure_path = getattr(pilot, 'parity_failure_path', None)
        if failure_path:
            with Path(failure_path).open('x', encoding='utf-8') as stream:
                json.dump(report, stream, indent=2)
        raise AssertionError('Exact cycle parity failed: '+json.dumps(report))
    return {'predictions_and_token_ids_exact': same_predictions, 'mean_ce_exact': same_loss,
            'delta_counts_commits_events_beta_values_exact': same_state,
            'reset_executed_cycles': 2,
            'reset_control_remaining_cycles': 'reuse_identical_verified_fresh_cycle_result'}


@torch.no_grad()
def repeated_trajectory(pilot, sample, max_cycles, *, training=False, check_parity=True):
    from looped_delta_ngram.eval.scoring import aggregate_token_metrics, aggregate_retrieval, score
    state = pilot.mem.empty(sample['id'])
    records = []
    first_state = first_loss = first_predictions = None
    for cycle in range(1, max_cycles+1):
        begin = dict(state.commits)
        state, loss, predictions = run_cycle(pilot, state, sample, training=training)
        questions = [p for p in predictions if p['turn_type'] == 'question']
        facts = [p for p in predictions if p['turn_type'] == 'fact']
        records.append({'cycle': cycle, 'episode': sample['id'],
                        'trajectory': 'teacher_forced' if training else 'free_generation',
                        'begin_commits': begin, 'end_commits': dict(state.commits),
                        'cycle_commits': {key: state.commits[key]-begin[key] for key in begin},
                        'exposed_input_turns': 6*cycle, 'exposed_fact_turns': 4*cycle,
                        'exposed_question_turns': 2*cycle,
                        'qa_metrics': score(questions), 'fact_reply_metrics': score(facts),
                        'teacher_forced_mean_ce': float(loss) if loss is not None else None,
                        'token_metrics': aggregate_token_metrics(predictions),
                        'retrieval_metrics': aggregate_retrieval(predictions),
                        'memory': state.metadata(), 'predictions': predictions})
        if cycle == 1:
            # Updates are functional, so this snapshot stays independent of all
            # later cycles and can be checked against the original episode.
            first_state, first_loss, first_predictions = state, loss, predictions
    parity = assert_original_cycle_parity(pilot, sample, training, first_state,
                                          first_loss, first_predictions) if check_parity else None
    return records, parity


def cycle_aggregate(records):
    from looped_delta_ngram.eval.scoring import aggregate_token_metrics, aggregate_retrieval, score
    predictions = [prediction for row in records for prediction in row['predictions']]
    rows = [record['memory']['registered_rows'] for record in records]
    norms = [record['memory']['delta_norm'] for record in records]
    result = {'episodes': len(records),
              'qa_metrics': score([p for p in predictions if p['turn_type'] == 'question']),
              'fact_reply_metrics': score([p for p in predictions if p['turn_type'] == 'fact']),
              'token_metrics': aggregate_token_metrics(predictions),
              'retrieval_metrics': aggregate_retrieval(predictions),
              'registered_rows': {'mean': sum(rows)/len(rows), 'min': min(rows), 'max': max(rows)},
              'delta_norm': {'mean_of_episode_means': sum(n['mean'] or 0 for n in norms)/len(norms),
                             'mean_of_episode_p95': sum(n['p95'] or 0 for n in norms)/len(norms),
                             'max_over_episodes': max(n['max'] or 0 for n in norms)},
              'cumulative_commits_total': {key: sum(r['end_commits'][key] for r in records) for key in ('D1', 'D2', 'D3')},
              'cycle_commits_total': {key: sum(r['cycle_commits'][key] for r in records) for key in ('D1', 'D2', 'D3')}}
    losses = [record['teacher_forced_mean_ce'] for record in records if record['teacher_forced_mean_ce'] is not None]
    if losses:
        result['teacher_forced_mean_ce'] = sum(losses)/len(losses)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default=None)
    parser.add_argument('--root', type=Path)
    parser.add_argument('--model', type=Path)
    parser.add_argument('--writer-bundle', type=Path)
    parser.add_argument('--eval-size', type=int, default=8, help='unique worlds first; 0 uses all16 training episodes')
    parser.add_argument('--max-cycles', type=int, default=8)
    args = parser.parse_args(argv)
    if args.max_cycles < 1:
        raise ValueError('max-cycles must be positive')
    execution = configure_deterministic_diagnostics()
    checkpoint_path = args.checkpoint.resolve()
    parent = checkpoint_path.parent
    payload, compatibility_receipt = load_checkpoint(checkpoint_path, purpose='weights')
    settings = compatibility_receipt['effective_args']
    for name, expected in {'dataset': 'controlled', 'gate_policy': 'question_only',
                           'score_mode': 'cosine', 'temperature': 0.2}.items():
        if settings.get(name) != expected:
            raise ValueError(f'incompatible checkpoint protocol: {name}')
    data_bytes = (parent/'data.json').read_bytes()
    data = json.loads(data_bytes)
    samples = select_samples(data['train'], args.eval_size)
    if not samples:
        raise ValueError('no selected training episodes')
    args.out.mkdir(parents=True, exist_ok=False)
    out = args.out.resolve()
    from looped_delta_ngram.model.pilot import Pilot
    config = {'checkpoint': str(checkpoint_path), 'checkpoint_sha256': sha256(checkpoint_path),
              'checkpoint_global_step': payload['step'], 'input_mode': settings['input_mode'],
              'data_sha256': hashlib.sha256(data_bytes).hexdigest(),
              'selected_episode_ids': [s['id'] for s in samples],
              'unique_worlds': len({tuple(sorted(tuple(p) for p in s['world'])) for s in samples}),
              'max_cycles': args.max_cycles, 'highlight_cycles': [n for n in (1, 2, 4, 8) if n <= args.max_cycles],
              'memory_policy': 'persistent_across_cycles_reset_between_episodes_worlds_and_trajectory_types',
              'work_state_policy': 'fresh_KV_each_turn_using_original_Pilot_answer',
              'free_and_teacher_forced_states': 'separate',
              'counterfactual': 'consistent_cyclic_color_remap_of_facts_targets_and_world',
              'reset_control': 'two_independent_fresh_executions_verified_per_episode_and_trajectory; cached_result_reused_for_remaining_cycles',
              'claim_scope': 'additional_inference_compute_and_repeated_evidence_exposure_not_training_gain',
              'execution_settings': execution,
              'checkpoint_compatibility': compatibility_receipt,
              'package_source_sha256': package_source_hashes()}
    dump(out/'config.json', config)
    dump(out/'selected_training_episodes.json', samples)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    pilot = Pilot(str(resolve_saved_asset(args.model or settings['model'], checkpoint_path, args.root)),
                  args.device or settings['device'], settings['input_mode'],
                  settings['seed'], str(resolve_saved_asset(args.writer_bundle or settings['writer_bundle'], checkpoint_path, args.root)), score_mode=settings['score_mode'],
                  temperature=settings['temperature'], gate_policy=settings['gate_policy'], diagnostics=True,
                  retrieval_space=settings['retrieval_space'])
    load_addons_strict(pilot, payload['addons'])
    pilot.requires_grad_(False)
    pilot.eval()
    pilot.gate_warmup = False
    pilot.parity_failure_path = out/'parity_failure.json'
    del payload
    started = time.time()
    all_results, parity_checks = {}, []
    for world_mode, chosen in (('original', samples), ('counterfactual_aligned', counterfactual_samples(samples))):
        all_results[world_mode] = {}
        for trajectory, training in (('free_generation', False), ('teacher_forced', True)):
            by_cycle = {n: [] for n in range(1, args.max_cycles+1)}
            for sample in chosen:
                records, parity = repeated_trajectory(pilot, sample, args.max_cycles, training=training)
                parity_checks.append({'world_mode': world_mode, 'trajectory': trajectory,
                                      'episode': sample['id'], **parity})
                for record in records:
                    by_cycle[record['cycle']].append(record)
                with (out/'episode_cycles.jsonl').open('a', encoding='utf-8') as stream:
                    for record in records:
                        stream.write(json.dumps({'world_mode': world_mode, **record})+'\n')
                print(json.dumps({'event': 'episode_complete', 'world_mode': world_mode,
                                  'trajectory': trajectory, 'episode': sample['id'],
                                  'cycles': args.max_cycles, 'reset_parity': True}), flush=True)
            summaries = {cycle: cycle_aggregate(records) for cycle, records in by_cycle.items()}
            reset = {cycle: copy.deepcopy(summaries[1]) for cycle in by_cycle}
            all_results[world_mode][trajectory] = {
                'persistent_memory': summaries, 'reset_between_cycles': reset,
                'reset_control_measurement': {'executed_cycles_per_episode': 2,
                                              'reused_reference_for_remaining_cycles': True,
                                              'reset_memory_counters': 'per_fresh_cycle_not_accumulated'},
            }
            dump(out/(world_mode+'_'+trajectory+'.json'), all_results[world_mode][trajectory])
    dump(out/'parity_checks.json', parity_checks)
    summary = {'config': config, 'elapsed_seconds': time.time()-started,
               'all_N1_and_reset_parity_checks_passed': True, 'results': all_results}
    dump(out/'summary.json', summary)
    print(json.dumps({'event': 'complete', 'out': str(out), 'elapsed_seconds': summary['elapsed_seconds']}), flush=True)


if __name__ == '__main__':
    main()
