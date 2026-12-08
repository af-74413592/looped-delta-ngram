"""Training-time free generation and raw validation with preserved state."""
from collections import Counter, defaultdict
from contextlib import contextmanager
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
        raise ValueError('training diagnostics require a fixed validation plan')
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
        runtime=dict({} if runtime is None else runtime, selects_checkpoint=False,
                     selection_candidate=False, primary_metric='normalized_em_macro'), preflight=preflight,
        selects_checkpoint=False, selection_candidate=False, primary_metric='normalized_em_macro',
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
            primary_macro_accuracy=metrics['normalized_em_macro'], macro_strict_accuracy=metrics['strict_macro'],
            selects_checkpoint=False, selection_candidate=False, primary_metric='normalized_em_macro',
            scoring_contract=policy_contract())
        summary['runtime']['primary_macro_accuracy'] = metrics['normalized_em_macro']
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


def qa_validation_record(result, summary_path, outputs_path, out):
    """Bind complete, read-only QA diagnostics to their exact stored bytes."""
    from .data import file_sha
    runtime = result.get('runtime', {})
    if not isinstance(runtime, dict):
        raise ValueError('QA validation runtime binding is invalid')
    step = runtime.get('step')
    scores = {key: result.get(key) for key in ('normalized_em_macro', 'lenient_macro', 'strict_macro')}
    if any(type(score) not in (int, float) or not math.isfinite(score) or not 0 <= score <= 1
           for score in scores.values()):
        raise ValueError('QA validation requires finite macro scores in [0, 1]')
    if (type(step) is not int or step < 1 or result.get('readout_arm') not in ('R', 'X')
            or result.get('split') != 'val' or result.get('status') != 'complete'
            or result.get('full_plan') is not True
            or any(value.get('selects_checkpoint') is not False
                   or value.get('selection_candidate') is not False
                   or value.get('primary_metric') != 'normalized_em_macro'
                   or type(value.get('primary_macro_accuracy')) not in (int, float)
                   or value.get('primary_macro_accuracy') != scores['normalized_em_macro']
                   for value in (result, runtime))):
        raise ValueError('QA validation requires complete read-only diagnostics')
    for key in ('plan_sha256', 'dataset_sha256', 'writer_sha256', 'outputs_sha256'):
        value = result.get(key)
        if not isinstance(value, str) or len(value) != 64 or any(char not in '0123456789abcdef' for char in value):
            raise ValueError('QA validation contains an invalid SHA256 binding: ' + key)
    root = Path(out).resolve()
    directory = root / 'validation' / f'step_{step:06d}'
    summary, outputs = Path(summary_path).resolve(), Path(outputs_path).resolve()
    output_name = result.get('outputs_file')
    if (summary != directory / 'summary.json' or output_name != 'outputs.jsonl'
            or outputs != directory / 'outputs.jsonl'):
        raise ValueError('QA validation evidence path escapes its step directory')
    outputs_sha256 = file_sha(outputs)
    if outputs_sha256 != result['outputs_sha256']:
        raise ValueError('QA validation outputs changed')
    return dict(step=step, summary_file=summary.relative_to(root).as_posix(), summary_sha256=file_sha(summary),
        outputs_file=outputs.relative_to(root).as_posix(), outputs_sha256=outputs_sha256,
        plan_sha256=result['plan_sha256'], dataset_sha256=result['dataset_sha256'],
        readout_arm=result['readout_arm'], writer_sha256=result['writer_sha256'], **scores,
        primary_metric='normalized_em_macro', selects_checkpoint=False)
