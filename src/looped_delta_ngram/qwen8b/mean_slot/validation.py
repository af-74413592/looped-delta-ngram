"""Training-time free generation and raw validation with preserved state."""
from collections import Counter, defaultdict
from contextlib import contextmanager
import copy
import math
from pathlib import Path
import random
import time

import torch

from ...common.scoring import summarize_outputs, policy_contract, VALIDATION_STRATA, VALIDATION_COUNTS
from ...compat.mean_slot_checkpoint import tensor_hash
from .checkpoint import publish_json
from .evaluation import evaluate_worlds
from .raw import raw_evaluate_episode, require_clean_runner


def rng_state():
    return dict(python=random.getstate(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [])


def restore_rng(state):
    random.setstate(state['python'])
    torch.set_rng_state(state['torch'])
    if state['cuda']:
        torch.cuda.set_rng_state_all(state['cuda'])


@contextmanager
def validation_mode(runner):
    before, was_training = rng_state(), runner.writer.training
    try:
        runner.writer.eval()
        with torch.no_grad():
            yield
    finally:
        runner.writer.train(was_training)
        restore_rng(before)


def preflight_targets(runner, worlds, plan, *, max_new_tokens=256, arm=None):
    arm = runner.readout_arm if arm is None else arm
    if arm not in ('R', 'X') or arm != runner.readout_arm or max_new_tokens != 256:
        raise ValueError('target preflight requires the runner arm and 256-token limit')
    indexed = {world['id']: world for world in worlds}
    lengths, first_tokens = [], defaultdict(Counter)
    for item in plan['items']:
        question = next(q for q in indexed[item['world_id']]['questions'] if q['id'] == item['question_id'])
        encoded = runner.target_encoding(question)
        count = len(encoded['target_ids'])
        if encoded.get('arm') != arm or encoded.get('loss_denominator') != count:
            raise ValueError('target encoding differs from the readout arm or full denominator')
        if encoded.get('loss_mask') != [1] * count or encoded.get('supervised_indices') != list(range(count)):
            raise ValueError('every target token including the first and EOS must be supervised')
        if not count or count > max_new_tokens:
            raise ValueError('validation target exceeds the generation limit: ' + item.get('id', item['question_id']))
        first_tokens[question['kind']][(encoded['first_token_id'], encoded['first_token_text'])] += 1
        lengths.append(count)
    return dict(questions=len(lengths), readout_arm=arm,
        max_target_tokens_including_eos=max(lengths, default=0), max_new_tokens=max_new_tokens,
        preflight_uses_targets_for_length_and_first_token_audit_only=True, all_target_tokens_supervised=True,
        target_first_token_by_kind={kind: [dict(id=token, text=text, questions=count)
            for (token, text), count in sorted(counts.items())] for kind, counts in sorted(first_tokens.items())})


def _parameter_versions(runner):
    return {name: parameter._version for name, parameter in runner.pilot.base.named_parameters()}


def _gradient_hash(runner):
    return tensor_hash((name, parameter.grad) for name, parameter in runner.writer.named_parameters()
                       if parameter.grad is not None)


def evaluate_plan(runner, worlds, plan, output_dir, *, dataset_sha256,
                  max_new_tokens=256, runtime=None, arm=None):
    from .data import verify_validation_plan, file_sha
    arm = runner.readout_arm if arm is None else arm
    require_clean_runner(runner, arm)
    if plan.get('split') != 'val':
        raise ValueError('training selection requires a fixed validation plan')
    verify_validation_plan(plan, worlds, dataset_sha256=dataset_sha256, split='val')
    preflight = preflight_targets(runner, worlds, plan, max_new_tokens=max_new_tokens, arm=arm)
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=False)
    writer_before = tensor_hash(runner.writer.state_dict().items())
    gradients_before, versions = _gradient_hash(runner), _parameter_versions(runner)
    started = time.monotonic()
    raw_path = directory / 'outputs.jsonl'
    summary = dict(schema='mean_slot_free_generation', status='running', split='val', readout_arm=arm,
        plan_sha256=plan['plan_sha256'], dataset_sha256=dataset_sha256, writer_sha256=writer_before,
        runtime={} if runtime is None else runtime, preflight=preflight,
        generation='unmasked full vocabulary; no supplied action prefix')
    publish_json(directory / 'summary.json', summary)
    try:
        with validation_mode(runner), raw_path.open('x', encoding='utf8') as stream:
            rows = evaluate_worlds(runner, worlds, plan, max_new_tokens=max_new_tokens, output=stream)
        for row in rows:
            generated = row['generation']
            if (generated.get('provided_action_prefix') != '' or generated.get('vocabulary_mask') is not False
                    or generated.get('memory_readonly') is not True):
                raise RuntimeError('generation violated unforced, full-vocabulary, read-only evaluation')
        if writer_before != tensor_hash(runner.writer.state_dict().items()) or gradients_before != _gradient_hash(runner):
            raise RuntimeError('validation changed the writer or its gradients')
        if versions != _parameter_versions(runner):
            raise RuntimeError('validation changed the frozen backbone')
        formal = len(plan['items']) == sum(VALIDATION_COUNTS.values())
        metrics = summarize_outputs(rows, arm=arm, plan=plan, full_plan=True,
            expected_strata=VALIDATION_STRATA if formal else None,
            expected_counts=VALIDATION_COUNTS if formal else None)
        metrics.pop('schema', None)
        summary.update(metrics)
        summary.update(status='complete', elapsed_seconds=time.monotonic()-started,
            outputs_file=raw_path.name, outputs_sha256=file_sha(raw_path),
            parameters_unchanged=True, gradients_unchanged=True,
            macro_selection_accuracy=metrics['lenient_macro'], macro_strict_accuracy=metrics['strict_macro'],
            scoring_contract=policy_contract())
        publish_json(directory / 'summary.json', summary)
        return summary
    except Exception as error:
        summary.update(status='failed', error=str(error), elapsed_seconds=time.monotonic()-started)
        publish_json(directory / 'summary.json', summary)
        raise


def evaluate_raw_validation(runner, episodes, directory, *, step, joint):
    with validation_mode(runner):
        result = raw_evaluate_episode(runner, episodes, expected_split='val')
    result.update(status='complete', step=step, cursor='joint_optimizer_attempt',
        writer_sha256=tensor_hash(runner.writer.state_dict().items()),
        raw_manifest_sha256=joint['raw_manifest_sha256'], joint_schedule_sha256=joint['joint_schedule_sha256'],
        selection_candidate=False, selects_checkpoint=False)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    publish_json(directory / 'summary.json', result)
    return result


def selection_score(result):
    score = result.get('lenient_macro')
    if (result.get('selection_metric') != 'lenient_macro' or type(score) not in (int, float)
            or not math.isfinite(score) or not 0 <= score <= 1
            or result.get('macro_selection_accuracy') != score
            or result.get('macro_strict_accuracy') != result.get('strict_macro')):
        raise ValueError('validation requires finite lenient and strict macro scores')
    return score


def update_selection(state, result, *, step, eligible, relative_summary, summary_sha256):
    score = selection_score(result)
    arm = result.get('readout_arm')
    if arm not in ('R', 'X') or (state is not None and state.get('readout_arm') != arm):
        raise ValueError('checkpoint selection cannot mix readout arms')
    state = copy.deepcopy(state) if state is not None else dict(
        best_score=None, best_step=None, best_writer_sha256=None, history=[], readout_arm=arm)
    if type(step) is not int or step < 1 or (state['history'] and step <= state['history'][-1]['step']):
        raise ValueError('validation steps must strictly increase')
    if result.get('split') != 'val' or result.get('status') != 'complete':
        raise ValueError('checkpoint selection requires complete validation results')
    if state['history'] and state['history'][0]['plan_sha256'] != result['plan_sha256']:
        raise ValueError('validation plan changed during checkpoint selection')
    if eligible and not result['full_plan']:
        raise ValueError('only the complete validation plan may select a checkpoint')
    improved = bool(eligible and (state['best_score'] is None or score > state['best_score']))
    if improved:
        state.update(best_score=score, best_step=step, best_writer_sha256=result['writer_sha256'])
    state['history'].append(dict(step=step, eligible=eligible,
        macro_strict_accuracy=result['strict_macro'], macro_selection_accuracy=score,
        full_plan=result['full_plan'], best_updated=improved,
        plan_sha256=result['plan_sha256'], summary_file=relative_summary,
        summary_sha256=summary_sha256, writer_sha256=result['writer_sha256']))
    return state, improved
