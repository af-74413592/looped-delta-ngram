import math
import torch

def gradient_values(loss, parameters, *, retain_graph=False):
    if not bool(torch.isfinite(loss)):
        raise RuntimeError('nonfinite training loss')
    if not loss.requires_grad:
        return [None]*len(parameters), 0.
    gradients = torch.autograd.grad(loss, parameters, retain_graph=retain_graph, allow_unused=True)
    squared = [g.detach().float().square().sum() for g in gradients if g is not None]
    norm = float(torch.stack(squared).sum().sqrt()) if squared else 0.
    if not math.isfinite(norm):
        raise RuntimeError('nonfinite writer gradient')
    return gradients, norm

def train_update(runner, optimizer, samples, *, arm, clip_norm=1., audit_action_gradient=False):
    """Rebuild each question's state; release its graph before the next one.

    All content tokens share one batch denominator. An explicitly scheduled
    marker audit adds one backward traversal without populating .grad; ordinary
    steps do only the objective traversal. Unmeasured marker gradients are
    null. Empty/no-hit examples remain in CE observations and the denominator.
    """
    if arm not in ('R','X') or arm!=runner.readout_arm:
        raise ValueError('arm differs from the runner')
    parameters = [p for p in runner.writer.parameters() if p.requires_grad]
    optimizer.zero_grad(set_to_none=True)
    tokens = sum(len(runner.target_encoding(q)['target_ids']) for _, q in samples)
    if not tokens:
        raise ValueError('an update requires supervised questions')
    rows, nonzero = [], False
    for world, question in samples:
        state = runner.write_world(world)
        loss = runner.question_loss(state, question, action_supervised=True)
        action_norm = None
        if audit_action_gradient:
            _, action_norm = gradient_values(loss.action_loss_sum, parameters, retain_graph=True)
        gradients, norm = gradient_values(loss.loss_sum, parameters)
        if norm > 0:
            nonzero = True
            for parameter, gradient in zip(parameters, gradients):
                if gradient is not None:
                    value = gradient.detach()/tokens
                    parameter.grad = value.clone() if parameter.grad is None else parameter.grad+value
        rows.append({'world_id': world['id'], 'question_id': question['id'],
            'kind': question['kind'], 'family': world['family'],
            'difficulty': world['difficulty'], 'target_recall': question['needs_recall'],
            'target_tokens': loss.target_tokens, 'optimization_loss_sum': float(loss.loss_sum.detach()),
            'full_token_loss_sum': float(loss.full_loss_sum.detach()),
            'action_tokens': loss.action_tokens, 'action_loss_sum': float(loss.action_loss_sum.detach()),
            'format_diagnostics': loss.format_diagnostics,
            'optimized_action_tokens': loss.action_tokens if loss.action_supervised else 0,
            'action_potential_writer_gradient_norm': action_norm, 'writer_gradient_norm': norm,
            'writer_gradient_nonzero': norm > 0,
            'action_gradient_audited': audit_action_gradient,
            'action_path_nonzero': None if action_norm is None else action_norm > 0,
            'optimized_action_gradient_nonzero': None if action_norm is None else loss.action_supervised and action_norm > 0,
            'loss_has_graph': loss.loss_sum.requires_grad, 'prompt_read_hits': loss.prompt_read_hits,
            'empty_memory': not bool(state.delta)})
        del gradients, loss, state
    backbone = getattr(runner.pilot, 'base', None)
    if backbone is not None and any(p.grad is not None for p in backbone.parameters()):
        raise RuntimeError('frozen backbone received gradients')
    if sum(row['target_tokens'] for row in rows) != tokens:
        raise RuntimeError('the common full-target denominator changed during the update')
    total_norm = float(torch.nn.utils.clip_grad_norm_(parameters, clip_norm)) if nonzero else 0.
    if not math.isfinite(total_norm):
        raise RuntimeError('nonfinite accumulated gradient')
    # Exact cancellation is also a no-op; do not apply AdamW decay/momentum.
    applied = nonzero and total_norm > 0
    if applied:
        optimizer.step()
    format_ce = {}
    for name in ('first_token', 'format_suffix', 'recall_newline'):
        groups = [r['format_diagnostics']['groups'][name] for r in rows]
        count, total = sum(g['tokens'] for g in groups), sum(g['loss_sum'] for g in groups)
        format_ce[name] = {'tokens': count, 'loss_sum': total,
            'ce_nats_per_token': total/count if count else None,
            'supervised_tokens': sum(g['supervised_tokens'] for g in groups)}
    return {'target_tokens': tokens, 'format_ce': format_ce,
        'optimization_loss_sum': sum(r['optimization_loss_sum'] for r in rows),
        'full_token_loss_sum': sum(r['full_token_loss_sum'] for r in rows),
        'optimization_nats_per_target_token': sum(r['optimization_loss_sum'] for r in rows)/tokens,
        'full_ce_nats_per_token': sum(r['full_token_loss_sum'] for r in rows)/tokens,
        'question_exposures': len(rows), 'optimizer_step_applied': applied,
        'skipped_no_gradient': not applied, 'writer_gradient_norm_before_clip': total_norm,
        'no_gradient_questions': sum(not r['writer_gradient_nonzero'] for r in rows),
        'action_gradient_questions': sum(r['optimized_action_gradient_nonzero'] is True for r in rows),
        'action_path_questions': sum(r['action_path_nonzero'] is True for r in rows),
        'action_gradient_audited_questions': sum(r['action_gradient_audited'] for r in rows), 'questions': rows}

def train_cycle(runner,optimizer,qa_batches,raw_episodes,*,clip_norm=1.):
    """One complete four-question-update then one natural-text-update cycle."""
    from .raw import raw_train_update
    if len(qa_batches)!=4:raise ValueError('a cycle contains exactly four QA updates')
    result=[train_update(runner,optimizer,batch,arm=runner.readout_arm,clip_norm=clip_norm) for batch in qa_batches]
    result.append(raw_train_update(runner,optimizer,raw_episodes,arm=runner.readout_arm,clip_norm=clip_norm))
    return result


# The update functions above are also the public single-update numerical API.
# Curriculum execution below only schedules them and persists their results.
import copy
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import signal
import tempfile
from uuid import uuid4

from filelock import FileLock

from ...compat.mean_slot_checkpoint import read_bundle, tensor_hash
from .checkpoint import save_checkpoint, publish_checkpoint_copy, publish_json, validate_calibration_contract
from .factory import build_runner, runtime_contract
from .data import load_inputs, prepare, artifact_receipt, protocol_receipt, canonical, file_sha, canonical_config
from .raw import raw_train_update
from .validation import (preflight_targets, rng_state, restore_rng, validation_mode,
                         evaluate_plan, evaluate_raw_validation, update_selection, selection_score)


EXPECTED_INITIAL_WRITER_SHA256 = 'dd746d9993d303fe67873cd8e9a8f2380b93f0fb6ac5315796150da39705f846'
COUNTERS = ('no_gradient_questions', 'action_gradient_questions',
            'action_path_questions', 'action_gradient_audited_questions')


def _json_snapshot(value):
    return json.loads(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                                default=lambda item: os.fspath(item)))


def _read_json(path):
    return json.loads(Path(path).read_bytes())


def _save_json_once(path, value):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    # The training-directory lock serializes writers. Link publication adds a
    # final no-overwrite check, while a failed write leaves no partial target.
    data = (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf8')
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.metadata-', suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def empty_task_ledger():
    return {kind: dict(attempted_updates=0, optimizer_steps=0, skipped_no_gradient_updates=0,
        question_exposures=0, target_tokens=0, full_token_loss_sum=0., optimization_loss_sum=0.)
        for kind in ('qa', 'raw_lm')}


def make_ledger():
    return {key: 0 for key in ('attempted_updates', 'optimizer_steps', 'skipped_no_gradient_updates',
        'question_exposures', 'target_tokens', *COUNTERS)} | dict(by_task=empty_task_ledger(),
        audited_stages=[], selection=None, raw_validation=[], history_bytes=0,
        history_sha256=hashlib.sha256(b'').hexdigest())


def scheduled_update(runner, optimizer, entry, indexed, questions, raw_episodes, *, arm, audit):
    kind = entry.get('update_kind', 'qa')
    if kind == 'raw_lm':
        if entry.get('questions') or not entry.get('episode_ids') or entry.get('raw_loss_weight') != 1.:
            raise ValueError('raw update requires source episodes and unit weight, without QA questions')
        row = raw_train_update(runner, optimizer, [raw_episodes[key] for key in entry['episode_ids']],
            arm=arm, loss_weight=entry['raw_loss_weight'], checkpoint_reader=True, clip_norm=1.)
        row.update({key: 0 for key in COUNTERS})
        row.update(raw_ordinal=entry['raw_ordinal'], episode_ids=list(entry['episode_ids']))
    elif kind == 'qa':
        samples = [(indexed[ref['world_id']], questions[(ref['world_id'], ref['question_id'])])
                   for ref in entry['questions']]
        if not samples or any(world.get('split') != 'train' for world, _ in samples):
            raise ValueError('a QA update must contain only registered training questions')
        row = train_update(runner, optimizer, samples, arm=arm, clip_norm=1., audit_action_gradient=audit)
        row.update(qa_step=entry['qa_step'], all_target_tokens_supervised=True)
    else:
        raise ValueError('unknown curriculum update kind')
    row.update(update_kind=kind, schedule_entry_sha256=canonical(entry), readout_arm=arm)
    return row


def qa_gradient_audit_due(schedule, cursor, entry, ledger, every):
    previous_raw_boundary = (cursor > 0 and cursor % every == 0
        and schedule['entries'][cursor-1].get('update_kind') == 'raw_lm')
    return (entry.get('update_kind', 'qa') == 'qa'
        and (entry['stage_index'] not in ledger['audited_stages']
             or (cursor+1) % every == 0 or previous_raw_boundary))


def record_task_update(tasks, row):
    kind = row['update_kind']
    if kind not in tasks or (kind == 'raw_lm' and (row['question_exposures'] != 0 or row['questions'])):
        raise ValueError('raw LM and QA must have separate question accounting')
    task = tasks[kind]
    task['attempted_updates'] += 1
    task['optimizer_steps'] += int(row['optimizer_step_applied'])
    task['skipped_no_gradient_updates'] += int(row['skipped_no_gradient'])
    for key in ('question_exposures', 'target_tokens', 'full_token_loss_sum', 'optimization_loss_sum'):
        task[key] += row[key]


def _record_update(ledger, row, entry, audit):
    record_task_update(ledger['by_task'], row)
    ledger['attempted_updates'] = row['step']
    ledger['optimizer_steps'] += int(row['optimizer_step_applied'])
    ledger['skipped_no_gradient_updates'] += int(row['skipped_no_gradient'])
    for key in ('target_tokens', 'question_exposures', *COUNTERS):
        ledger[key] += row[key]
    if audit and row['optimizer_step_applied'] and entry['stage_index'] not in ledger['audited_stages']:
        ledger['audited_stages'].append(entry['stage_index'])


def _append_update(path, row, ledger):
    record = (json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n').encode('utf8')
    with Path(path).open('ab') as stream:
        stream.write(record)
        stream.flush()
        os.fsync(stream.fileno())
    ledger['history_sha256'] = hashlib.sha256(bytes.fromhex(ledger['history_sha256']) + record).hexdigest()
    ledger['history_bytes'] += len(record)


def verify_joint_progress(schedule, history, ledger, cursor, *, checkpoint_every):
    if type(cursor) is not int or not 0 <= cursor <= schedule['updates']:
        raise ValueError('checkpoint cursor differs from its curriculum')
    recomputed = make_ledger()
    length = 0
    for row in history:
        if length >= cursor:
            raise ValueError('history contains more updates than the checkpoint cursor')
        entry = schedule['entries'][length]
        audit = qa_gradient_audit_due(schedule, length, entry, recomputed, checkpoint_every)
        length += 1
        kind = entry['update_kind']
        if (row.get('step') != entry['step'] or row.get('step') != length
                or row.get('stage') != entry['stage'] or row.get('warmup') != entry['warmup']
                or row.get('update_kind') != kind or row.get('schedule_entry_sha256') != canonical(entry)
                or type(row.get('optimizer_step_applied')) is not bool
                or row.get('skipped_no_gradient') is not (not row['optimizer_step_applied'])):
            raise ValueError('committed training log differs from its curriculum entry')
        if kind == 'raw_lm':
            if (row.get('episode_ids') != entry['episode_ids'] or row.get('raw_ordinal') != entry['raw_ordinal']
                    or any(row.get(key) != 0 for key in COUNTERS)):
                raise ValueError('committed raw source order or diagnostic ledger differs')
        elif (row.get('qa_step') != entry['qa_step']
                or row['question_exposures'] != len(entry['questions'])
                or [(q['world_id'], q['question_id']) for q in row['questions']]
                   != [(q['world_id'], q['question_id']) for q in entry['questions']]
                or any(q.get('action_gradient_audited') is not audit for q in row['questions'])
                or row['action_gradient_audited_questions'] != (len(entry['questions']) if audit else 0)):
            raise ValueError('committed QA questions or gradient-audit markers differ')
        _record_update(recomputed, row, entry, audit)
    if length != cursor:
        raise ValueError('committed history is shorter than the checkpoint cursor')
    for key in ('by_task', 'attempted_updates', 'optimizer_steps', 'skipped_no_gradient_updates',
                'question_exposures', 'target_tokens', 'audited_stages', *COUNTERS):
        if ledger.get(key) != recomputed[key]:
            raise ValueError('checkpoint ledger differs from committed training history: ' + key)


def _validation_steps(cursor, updates, every):
    steps = list(range(every, cursor+1, every))
    if cursor == updates and cursor not in steps:
        steps.append(cursor)
    return steps


def raw_validation_record(result, path, out):
    return dict(step=result['step'], summary_file=Path(path).relative_to(out).as_posix(),
        summary_sha256=file_sha(path), raw_manifest_sha256=result['raw_manifest_sha256'],
        joint_schedule_sha256=result['joint_schedule_sha256'], writer_sha256=result['writer_sha256'],
        target_tokens=result['target_tokens'], raw_loss_sum=result['raw_loss_sum'],
        full_ce_nats_per_token=result['full_ce_nats_per_token'], selects_checkpoint=False)


def verify_raw_validation_records(out, records, joint, cursor, schedule, every):
    if [record['step'] for record in records] != _validation_steps(cursor, schedule['updates'], every):
        raise ValueError('raw validation history differs from the committed validation cursor')
    root = Path(out).resolve()
    for record in records:
        path = (root / record['summary_file']).resolve()
        if not path.is_relative_to(root / 'raw_validation'):
            raise ValueError('raw validation evidence path escapes its directory')
        result = _read_json(path)
        if (record != raw_validation_record(result, path, root)
                or result.get('raw_manifest_sha256') != joint['raw_manifest_sha256']
                or result.get('joint_schedule_sha256') != joint['joint_schedule_sha256']
                or result.get('selects_checkpoint') is not False or result.get('selection_candidate') is not False
                or result.get('split') != 'val' or result.get('status') != 'complete'):
            raise ValueError('raw validation evidence changed on resume')


def _selection_source(out, path, saved, contract, schedule):
    selection = None
    for step in _validation_steps(saved['step'], schedule['updates'], contract['validation']['every']):
        directory = out / 'validation' / f'step_{step:06d}'
        summary = directory / 'summary.json'
        result = _read_json(summary)
        selection_score(result)
        outputs = (directory / result['outputs_file']).resolve()
        if (result['plan_sha256'] != contract['validation']['plan_sha256']
                or result.get('readout_arm') != contract['readout_arm']
                or result.get('dataset_sha256') != contract['dataset_sha256']
                or result['runtime']['step'] != step or not outputs.is_relative_to(directory.resolve())
                or file_sha(outputs) != result['outputs_sha256']):
            raise ValueError('validation evidence differs on resume')
        selection, _ = update_selection(selection, result, step=step, eligible=True,
            relative_summary=summary.relative_to(out).as_posix(), summary_sha256=file_sha(summary))
    if selection != saved['ledger']['selection']:
        raise ValueError('checkpoint selection differs from committed validation history')
    if selection is None:
        return None
    step = selection['best_step']
    best_path = path if step == saved['step'] else out / f'step_{step:06d}.pt'
    winner = saved if best_path == path else read_bundle(best_path)
    if (winner['method_contract'] != contract or winner['step'] != step
            or winner['writer_sha256'] != selection['best_writer_sha256']):
        raise ValueError('selected checkpoint differs from its validation writer')
    return best_path


def _validate_optimizer_state(saved, optimizer):
    current = optimizer.state_dict()
    if not isinstance(saved, dict) or set(saved) != set(current):
        raise ValueError('checkpoint optimizer structure differs')
    if len(saved['param_groups']) != len(current['param_groups']):
        raise ValueError('checkpoint optimizer groups differ')
    parameters = {}
    for stored, expected, live in zip(saved['param_groups'], current['param_groups'], optimizer.param_groups):
        if stored != expected:
            raise ValueError('checkpoint optimizer configuration or parameter order differs')
        parameters.update(zip(stored['params'], live['params']))
    if not set(saved['state']).issubset(parameters):
        raise ValueError('checkpoint optimizer contains unknown parameters')
    for key, state in saved['state'].items():
        if set(state) != {'step', 'exp_avg', 'exp_avg_sq'}:
            raise ValueError('checkpoint AdamW state fields differ')
        for name, value in state.items():
            if not isinstance(value, torch.Tensor) or not bool(torch.isfinite(value).all()):
                raise ValueError('checkpoint optimizer contains invalid tensors')
            if name == 'step':
                if value.numel() != 1 or float(value) < 0 or float(value) != int(value):
                    raise ValueError('checkpoint optimizer step differs')
            elif value.shape != parameters[key].shape or value.dtype != parameters[key].dtype:
                raise ValueError('checkpoint optimizer tensor layout differs')


def _validate_rng_state(state):
    if not isinstance(state, dict) or set(state) != {'python', 'torch', 'cuda'}:
        raise ValueError('checkpoint RNG fields differ')
    try:
        random.Random().setstate(state['python'])
        torch.Generator(device='cpu').set_state(state['torch'])
    except Exception as error:
        raise ValueError('checkpoint RNG state is invalid') from error
    current = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else []
    if len(state['cuda']) != len(current) or any(
            not isinstance(a, torch.Tensor) or a.dtype != b.dtype or a.shape != b.shape
            for a, b in zip(state['cuda'], current)):
        raise ValueError('checkpoint CUDA RNG layout differs')


def _recover_outputs(out, offset, cursor, ledger, best_source):
    root = out.resolve()
    recovery = out / 'recovery' / f'after-{cursor:06d}-{uuid4().hex}'
    def archive(path):
        path = path.resolve()
        if not path.is_relative_to(root) or path == root:
            raise ValueError('recovery path escapes the training directory')
        destination = recovery / path.relative_to(root)
        destination.parent.mkdir(parents=True, exist_ok=True)
        # Both absolute paths are checked before any directory is moved.
        if not destination.resolve().is_relative_to(root / 'recovery'):
            raise ValueError('recovery destination escapes the training directory')
        path.replace(destination)

    log = out / 'train.jsonl'
    if log.exists() and log.stat().st_size > offset:
        recovery.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with log.open('rb') as source, tempfile.NamedTemporaryFile(
                    dir=out, prefix='.history-', suffix='.tmp', delete=False) as prefix:
                temporary = Path(prefix.name)
                remaining = offset
                while remaining:
                    chunk = source.read(min(remaining, 1024*1024))
                    if not chunk:
                        raise ValueError('training log shortened during recovery')
                    prefix.write(chunk)
                    remaining -= len(chunk)
                with (recovery / 'uncommitted-train.jsonl').open('xb') as tail:
                    shutil.copyfileobj(source, tail)
                    tail.flush()
                    os.fsync(tail.fileno())
                prefix.flush()
                os.fsync(prefix.fileno())
            os.replace(temporary, log)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    for directory, pattern in ((out/'validation', 'step_*'), (out/'raw_validation', 'step_*'), (out, 'step_*.pt')):
        for item in sorted(directory.glob(pattern)):
            suffix = item.stem.removeprefix('step_')
            if suffix.isdecimal() and int(suffix) > cursor:
                archive(item)
    best = out / 'best.pt'
    if best.exists() and (best_source is None or file_sha(best) != file_sha(best_source)):
        archive(best)
    if best_source is not None and not best.exists():
        publish_checkpoint_copy(best_source, best)
    selection = out / 'selection.json'
    if selection.exists():
        try:
            matches = _read_json(selection) == ledger['selection']
        except (ValueError, UnicodeDecodeError):
            matches = False
        if not matches:
            archive(selection)
    if ledger['selection'] is not None and not selection.exists():
        publish_json(selection, ledger['selection'])
    for name in ('final.pt', 'summary.json'):
        path = out / name
        if path.exists():
            try:
                value = read_bundle(path) if name.endswith('.pt') else _read_json(path)
                uncommitted = (not isinstance(value, dict) or value.get('step', -1) != cursor
                    or value.get('ledger') != ledger)
            except Exception:
                uncommitted = True
            if uncommitted:
                archive(path)
    # Incomplete atomic publications are uncommitted evidence as well.
    for path in sorted(out.glob('.*.tmp')):
        archive(path)


def restore_training_checkpoint(path, runner, optimizer, *, contract, schedule, out):
    path, out = Path(path).resolve(), Path(out).resolve()
    if path.parent != out:
        raise ValueError('resume checkpoint must belong to this training directory')
    saved = read_bundle(path)
    if saved.get('method_contract') != contract or saved.get('readout_arm') != runner.readout_arm:
        raise ValueError('resume requires matching arm, initialization, curriculum and method')
    cursor, ledger = saved.get('curriculum_cursor'), saved.get('ledger')
    if (not isinstance(ledger, dict) or type(cursor) is not int or cursor != saved['step']
            or cursor != ledger.get('attempted_updates') or not 0 <= cursor <= schedule['updates']):
        raise ValueError('checkpoint update cursor differs')
    latest = out / 'latest.json'
    if latest.exists() and _read_json(latest)['cursor'] > cursor:
        raise ValueError('resume checkpoint is older than the latest committed step')
    digest, offset, history = hashlib.sha256(b'').digest(), 0, []
    log = out / 'train.jsonl'
    if log.exists():
        with log.open('rb') as stream:
            for _ in range(cursor):
                line = stream.readline()
                if not line.endswith(b'\n'):
                    raise ValueError('committed training-log prefix is incomplete')
                try:
                    history.append(json.loads(line))
                except (ValueError, UnicodeDecodeError) as error:
                    raise ValueError('committed training-log prefix is invalid') from error
                digest = hashlib.sha256(digest + line).digest()
            offset = stream.tell()
    if offset != ledger.get('history_bytes') or digest.hex() != ledger.get('history_sha256'):
        raise ValueError('training-log bytes or hash differ in the committed checkpoint prefix')
    verify_joint_progress(schedule, history, ledger, cursor, checkpoint_every=contract['checkpoint_every'])
    if any(row.get('readout_arm') != runner.readout_arm for row in history):
        raise ValueError('committed training history contains the wrong arm')
    best_source = _selection_source(out, path, saved, contract, schedule)
    verify_raw_validation_records(out, ledger['raw_validation'], contract['joint_inputs'],
                                  cursor, schedule, contract['validation']['every'])
    writer, fresh = saved['writer'], runner.writer.state_dict()
    if (writer.keys() != fresh.keys() or any(value.shape != fresh[key].shape or value.dtype != fresh[key].dtype
            or not bool(torch.isfinite(value).all()) for key, value in writer.items())
            or tensor_hash(writer.items()) != saved['writer_sha256']):
        raise ValueError('checkpoint writer layout or digest differs')
    validate_calibration_contract(saved, runtime_contract(runner))
    _validate_optimizer_state(saved['optimizer'], optimizer)
    _validate_rng_state(saved['rng'])
    # All committed source, history and validation evidence is checked before
    # applying model/optimizer/RNG state or moving any uncommitted products.
    runner.writer.load_state_dict(writer, strict=True)
    optimizer.load_state_dict(saved['optimizer'])
    restore_rng(saved['rng'])
    _recover_outputs(out, offset, cursor, ledger, best_source)
    return cursor, copy.deepcopy(ledger)


def _frozen_versions(runner):
    return {name: parameter._version for name, parameter in runner.pilot.base.named_parameters()}


def _assert_frozen(runner, versions):
    if versions != _frozen_versions(runner) or any(
            parameter.requires_grad or parameter.grad is not None for parameter in runner.pilot.base.parameters()):
        raise RuntimeError('frozen backbone parameters or gradients changed')


def _normalized_config(config, val_every, checkpoint_every):
    config = dict(config)
    for key, value in (('val_every', val_every), ('checkpoint_every', checkpoint_every)):
        if value is not None:
            config[key] = value
    config = canonical_config(config)
    config.pop('out', None)
    return config


@contextmanager
def _stop_signals():
    requested = {'stop': False}
    def request_stop(*_):
        requested['stop'] = True
    handlers = {}
    try:
        for sig in (signal.SIGINT, signal.SIGTERM):
            handlers[sig] = signal.signal(sig, request_stop)
        yield requested
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)


def _run_updates(config, out, runner, optimizer, *, contract, cursor, ledger, worlds, schedule, val, raw,
                 stop_after_step, versions, stop_request):
    indexed = {world['id']: world for world in worlds}
    questions = {(world['id'], question['id']): question for world in worlds for question in world['questions']}
    episodes = {episode['id']: episode for episode in raw['train']}
    for entry in schedule['entries'][cursor:]:
        if stop_request['stop']:
            break
        audit = qa_gradient_audit_due(schedule, cursor, entry, ledger, config['checkpoint_every'])
        row = scheduled_update(runner, optimizer, entry, indexed, questions, episodes,
                               arm=config['arm'], audit=audit)
        _assert_frozen(runner, versions)
        cursor += 1
        row.update(step=cursor, stage=entry['stage'], warmup=entry['warmup'])
        _record_update(ledger, row, entry, audit)
        _append_update(out / 'train.jsonl', row, ledger)
        due = cursor % config['val_every'] == 0 or cursor == schedule['updates']
        if due:
            optimizer.zero_grad(set_to_none=True)
            directory = out / 'validation' / f'step_{cursor:06d}'
            with validation_mode(runner):
                result = evaluate_plan(runner, worlds, val, directory, arm=config['arm'],
                    dataset_sha256=contract['dataset_sha256'], max_new_tokens=256,
                    runtime=dict(step=cursor, selection_candidate=True, method='mean_slot'))
                selection_score(result)
                raw_dir = out / 'raw_validation' / directory.name
                raw_result = evaluate_raw_validation(runner, raw['val'], raw_dir,
                    step=cursor, joint=contract['joint_inputs'])
            _assert_frozen(runner, versions)
            ledger['raw_validation'].append(raw_validation_record(raw_result, raw_dir/'summary.json', out))
            ledger['selection'], improved = update_selection(ledger['selection'], result,
                step=cursor, eligible=True, relative_summary=(directory/'summary.json').relative_to(out).as_posix(),
                summary_sha256=file_sha(directory/'summary.json'))
        stop = stop_request['stop'] or cursor == stop_after_step
        if cursor % config['checkpoint_every'] == 0 or due or stop:
            path = out / f'step_{cursor:06d}.pt'
            save_checkpoint(path, runner, optimizer, step=cursor, curriculum_cursor=cursor,
                            ledger=ledger, contract=contract, capture_rng=True)
            if due:
                if improved:
                    publish_checkpoint_copy(path, out/'best.pt')
                publish_json(out/'selection.json', ledger['selection'])
            publish_json(out/'latest.json', dict(checkpoint=path.name, cursor=cursor))
        print(json.dumps({key: row[key] for key in ('step', 'readout_arm', 'update_kind', 'target_tokens',
                        'full_ce_nats_per_token', 'optimizer_step_applied')}), flush=True)
        if stop or stop_request['stop']:
            break
    return cursor


def run_training(config, out, *, resume=None, stop_after_step=None, val_every=None, checkpoint_every=None):
    """Run or resume a registered curriculum; stop only at a completed update."""
    config = _normalized_config(config, val_every, checkpoint_every)
    out = Path(out).resolve()
    resume = None if resume is None else Path(resume).resolve()
    if stop_after_step is not None and (type(stop_after_step) is not int or not 1 <= stop_after_step <= 48322):
        raise ValueError('stop-after-step must be an absolute cursor in 1..48322')
    if resume is not None and resume.parent != out:
        raise ValueError('resume checkpoint must belong to this training directory')
    if not config.get('model'):
        raise ValueError('training requires a frozen model')
    out.mkdir(parents=True, exist_ok=True)
    lockpath = out / '.training.lock'
    with FileLock(str(lockpath), timeout=0):
        existing = {path.name for path in out.iterdir() if path != lockpath}
        if resume is None and existing - {'prepared.json'}:
            raise FileExistsError('refusing to replace an existing training run')
        if resume is not None and (not resume.is_file() or not {'config.json', 'method_contract.json'}.issubset(existing)):
            raise ValueError('resume requires an existing complete training contract')
        prepare(config, out)
        if resume is not None and _read_json(out/'config.json') != config:
            raise ValueError('saved training execution config differs')
        # Finish model-free preparation before retaining the complete world
        # population, so the two validation passes do not keep duplicate data.
        inputs = load_inputs(config)
        artifacts, protocol = artifact_receipt(config), protocol_receipt(config['protocol'])
        worlds, manifest, schedule, val, raw, frozen = inputs
        if stop_after_step is not None and stop_after_step > schedule['updates']:
            raise ValueError('stop-after-step exceeds this registered curriculum')
        random.seed(17)
        torch.manual_seed(17)
        runner, pooling = build_runner(config)
        try:
            if (runner.readout_arm != config['arm'] or hasattr(runner.writer, 'readout_gate')
                    or any(parameter.requires_grad for parameter in runner.pilot.base.parameters())):
                raise ValueError('training requires a frozen backbone and the requested Mean-Slot arm')
            runner.writer.train()
            versions = _frozen_versions(runner)
            digest = tensor_hash(runner.writer.state_dict().items())
            if digest != EXPECTED_INITIAL_WRITER_SHA256 or pooling.get('initialization_sha256') != digest:
                raise ValueError('fresh seed-17 writer initialization differs')
            preflight = preflight_targets(runner, worlds, val, max_new_tokens=256, arm=config['arm'])
            _assert_frozen(runner, versions)
            optimizer = torch.optim.AdamW([p for p in runner.writer.parameters() if p.requires_grad],
                                          lr=3e-4, weight_decay=.01)
            if resume is None:
                _save_json_once(out/'config.json', config)
            contract = _json_snapshot(dict(schema='mean_slot_training', arm=config['arm'], readout_arm=config['arm'],
                seed=17, config_sha256=file_sha(out/'config.json'), dataset_sha256=manifest['dataset_sha256'],
                schedule_sha256=frozen['joint_inputs']['joint_schedule_sha256'], joint_inputs=frozen['joint_inputs'],
                frozen_input_files=frozen['source_files'], training_inputs_aggregate_sha256=frozen['training_inputs_aggregate_sha256'],
                initial_writer_sha256=digest, pooling=pooling, protocol=protocol,
                input_files={**artifacts, 'protocol': protocol},
                optimizer=dict(name='AdamW', lr=3e-4, weight_decay=.01, clip_norm=1.),
                checkpoint_every=config['checkpoint_every'], additional_losses=[],
                qa_objective='full R/X target token mean including EOS',
                raw_objective='original continuation token mean, unit weight',
                validation=dict(every=config['val_every'], max_new_tokens=256, plan_sha256=val['plan_sha256'],
                                metric='lenient_macro', tie_break='earliest')))
            if resume is not None:
                if _read_json(out/'method_contract.json') != contract or _read_json(out/'frozen_inputs.json') != frozen:
                    raise ValueError('saved training method or frozen input receipt differs')
                cursor, ledger = restore_training_checkpoint(resume, runner, optimizer, contract=contract,
                                                             schedule=schedule, out=out)
            else:
                cursor, ledger = 0, make_ledger()
                for name, value in (('method_contract', contract), ('frozen_inputs', frozen),
                                    ('data_manifest', manifest), ('target_length_preflight', preflight)):
                    _save_json_once(out/(name+'.json'), value)
                save_checkpoint(out/'initial.pt', runner, optimizer, step=0, curriculum_cursor=0,
                                ledger=ledger, contract=contract, capture_rng=True)
            if stop_after_step is not None and stop_after_step <= cursor:
                raise ValueError('stop-after-step must exceed the current checkpoint cursor')
            with _stop_signals() as stop_request:
                cursor = _run_updates(config, out, runner, optimizer, contract=contract, cursor=cursor, ledger=ledger,
                    worlds=worlds, schedule=schedule, val=val, raw=raw, stop_after_step=stop_after_step,
                    versions=versions, stop_request=stop_request)
                _assert_frozen(runner, versions)
                final_source = out / (f'step_{cursor:06d}.pt' if cursor else 'initial.pt')
                # A signal can arrive after the periodic-save condition (for
                # example during progress output). Commit that completed step
                # before publishing final/latest, while handlers remain active.
                if not final_source.exists():
                    save_checkpoint(final_source, runner, optimizer, step=cursor, curriculum_cursor=cursor,
                                    ledger=ledger, contract=contract, capture_rng=True)
                publish_json(out/'latest.json', dict(checkpoint=final_source.name, cursor=cursor))
                publish_checkpoint_copy(final_source, out/'final.pt')
                summary = dict(schema='mean_slot_training', status='complete' if cursor == schedule['updates'] else 'interrupted',
                    readout_arm=config['arm'], step=cursor, ledger=ledger,
                    initial_writer_sha256=digest, writer_sha256=tensor_hash(runner.writer.state_dict().items()),
                    backbone_unchanged=True, validation_selection=ledger['selection'],
                    evaluation_checkpoint='best.pt' if ledger['selection'] else None)
                publish_json(out/'summary.json', summary)
                return summary
        finally:
            runner.close()
