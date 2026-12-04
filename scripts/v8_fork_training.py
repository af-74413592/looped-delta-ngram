"""Isolated final-R fork; the published V7.5 training entry remains untouched.

Preparation is model-free. Execution preserves the V7 schedule, writes and
Adam state. V8 adapts every non-source read and both QA/raw objectives through
private function globals, never a module-wide monkeypatch.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import copy
import hashlib
import json
import math
from pathlib import Path
import random
from types import SimpleNamespace
import time

import torch
import train_v5_curriculum as v5
import train_v7_curriculum as v7

SCHEMA = 'v8_final_r_fork_v3'
PARENT_STEP = 48322
TAIL_UPDATES = 12288
DIAGNOSTIC_EVERY = 256
RESOURCE_UPDATES = 100
LOG_LIMIT = 32 * 1024
AUX_KIND = 'v8_slot_attraction'


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def publish(path, value):
    path = Path(path)
    payload = json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n'
    with path.open('x', encoding='utf-8') as stream:
        stream.write(payload)


def final_stage_entries(schedule):
    entries = schedule.get('entries', [])
    if (schedule.get('updates') != PARENT_STEP or len(entries) != PARENT_STEP
            or schedule.get('seed') != 17 or schedule.get('schedule_mode') != 'continuous_qa_raw'
            or [e.get('step') for e in entries] != list(range(1, PARENT_STEP + 1))):
        raise ValueError('fork requires the complete original 48322-entry joint schedule')
    stages = schedule.get('curriculum', {}).get('stages')
    if not isinstance(stages, list) or not stages:
        raise ValueError('frozen joint curriculum must declare its stages')
    cursor = 0
    for index, stage in enumerate(stages):
        count, name = stage.get('updates'), stage.get('name')
        if type(count) is not int or count < 1 or not isinstance(name, str) or not name:
            raise ValueError('frozen curriculum stage identity or length is invalid')
        members = entries[cursor:cursor + count]
        if (len(members) != count or any(row.get('stage_index') != index or row.get('stage') != name
                or row.get('update_kind') not in ('qa', 'raw_lm') for row in members)):
            raise ValueError('frozen stage entries must remain contiguous in their declared order')
        cursor += count
    if cursor != len(entries):
        raise ValueError('frozen stage lengths do not cover the joint schedule')
    return entries[-stages[-1]['updates']:]


def select_tail(schedule):
    """The final stage only; never fill a short stage with earlier updates."""
    return final_stage_entries(schedule)[-TAIL_UPDATES:]


def tail_selection(schedule):
    stage = final_stage_entries(schedule)
    tail = stage[-TAIL_UPDATES:]
    return tail, {'requested_updates': TAIL_UPDATES, 'updates': len(tail),
        'final_stage': {'index': stage[0]['stage_index'], 'name': stage[0]['stage'],
            'available_updates': len(stage), 'original_first_step': stage[0]['step'],
            'original_last_step': stage[-1]['step']},
        'shortfall_updates': TAIL_UPDATES - len(tail),
        'tail_slice': [PARENT_STEP - len(tail), PARENT_STEP],
        'new_global_step_range': [PARENT_STEP + 1, PARENT_STEP + len(tail)]}


def validate_parent(saved, parent_contract):
    if (saved.get('schema') != v7.SCHEMA or saved.get('method_contract') != parent_contract
            or saved.get('curriculum_cursor') != PARENT_STEP or saved.get('step') != PARENT_STEP
            or saved.get('ledger', {}).get('attempted_updates') != PARENT_STEP
            or saved.get('readout_arm') != 'R' or saved.get('gate') is not None):
        raise ValueError('parent must be the unmodified final V7.5 R checkpoint at 48322')
    if not all(k in saved for k in ('writer', 'optimizer', 'rng')):
        raise ValueError('parent writer, full optimizer and RNG are required')
    groups = saved['optimizer'].get('param_groups', [])
    if len(groups) != 1 or groups[0].get('lr') != 3e-4 or groups[0].get('weight_decay') != .01:
        raise ValueError('parent AdamW group must retain lr=3e-4 and weight_decay=.01')
    for state in saved['optimizer'].get('state', {}).values():
        if not {'step', 'exp_avg', 'exp_avg_sq'} <= state.keys():
            raise ValueError('parent Adam moment/step state is incomplete')
    if not {'python', 'torch', 'cuda'} <= saved['rng'].keys():
        raise ValueError('parent RNG snapshot is incomplete')


def restore_writer_optimizer(runner, saved):
    """Load before attaching new parameters, preserving every original object/order."""
    runner.writer.load_state_dict(saved['writer'], strict=True)
    parameters = [p for p in runner.writer.parameters() if p.requires_grad]
    ids = saved['optimizer']['param_groups'][0]['params']
    if len(ids) != len(parameters):
        raise ValueError('parent optimizer parameter count differs from the original runtime')
    for identity, parameter in zip(ids, parameters):
        state = saved['optimizer']['state'].get(identity)
        if state is not None and any(state[key].shape != parameter.shape for key in ('exp_avg', 'exp_avg_sq')):
            raise ValueError('parent optimizer parameter order/shape differs')
    optimizer = torch.optim.AdamW(parameters, lr=3e-4, weight_decay=.01)
    # load_state_dict can reuse CPU step/moment tensors. Each fork owns its
    # restored state; updating it must not mutate the supplied parent snapshot.
    optimizer.load_state_dict(copy.deepcopy(saved['optimizer']))
    return optimizer


def add_new_parameters(optimizer, parameters):
    parameters = tuple(parameters)
    existing = {id(p) for group in optimizer.param_groups for p in group['params']}
    if not parameters or len({id(p) for p in parameters}) != len(parameters) or any(id(p) in existing for p in parameters):
        raise ValueError('V8 parameter group must contain only distinct new parameters')
    if any(not p.requires_grad or not torch.equal(p.detach(), torch.zeros_like(p)) for p in parameters):
        raise ValueError('all newly attached V8 parameters must be trainable exact zeros')
    options = {k: copy.deepcopy(v) for k, v in optimizer.param_groups[0].items() if k != 'params'}
    optimizer.add_param_group({'params': parameters, **options})


def restore_rng_for_device(state, device, *, parent_active_cuda_index=1):
    """Map old R's active GPU RNG onto the new active GPU, not its physical index."""
    random.setstate(state['python'])
    torch.set_rng_state(state['torch'].cpu())
    device = torch.device(device)
    if device.type == 'cuda':
        if 'active_cuda' in state:
            active = state['active_cuda']
        else:
            if len(state.get('cuda', [])) <= parent_active_cuda_index:
                raise ValueError('parent active CUDA RNG is missing')
            active = state['cuda'][parent_active_cuda_index]
        torch.cuda.set_rng_state(active.cpu(), device=device)


def snapshot_rng(device):
    result = {'python': random.getstate(), 'torch': torch.get_rng_state()}
    device = torch.device(device)
    if device.type == 'cuda':
        result['active_cuda'] = torch.cuda.get_rng_state(device).cpu()
    return result


def aux_train_update(runner, optimizer, samples, *, arm, clip_norm=1., audit_first_token_gradient=False):
    """V6's wrapper with one explicitly identified, independently checked auxiliary."""
    if arm != 'R' or getattr(runner, 'readout_arm', None) != 'R' or getattr(runner, 'auxiliary_loss_kind', None) != AUX_KIND:
        raise ValueError('auxiliary wrapper is only for explicitly attached V8 R QA')
    result = v5.train_update(runner, optimizer, samples, arm='format_supervised',
                            clip_norm=clip_norm, audit_action_gradient=audit_first_token_gradient)
    renames = {'action_tokens': 'first_token_tokens', 'action_loss_sum': 'first_token_loss_sum',
        'optimized_action_tokens': 'supervised_first_tokens',
        'action_potential_writer_gradient_norm': 'first_token_writer_gradient_norm',
        'action_gradient_audited': 'first_token_gradient_audited', 'action_path_nonzero': 'first_token_path_nonzero',
        'optimized_action_gradient_nonzero': 'supervised_first_token_gradient_nonzero'}
    auxiliary = 0.
    for row in result['questions']:
        diagnostics = row['format_diagnostics']
        aux, count = diagnostics.get('aux_loss_sum'), diagnostics.get('two_slot_reads')
        if (type(aux) not in (int, float) or not math.isfinite(aux) or aux < 0
                or type(count) is not int or count < 0 or (count == 0 and aux != 0)
                or not math.isclose(row['optimization_loss_sum'], row['full_token_loss_sum'] + aux,
                                    rel_tol=2e-6, abs_tol=1e-6)):
            raise RuntimeError('V8 objective must equal full CE plus the declared finite slot attraction')
        auxiliary += aux
        for old, new in renames.items():
            row[new] = row.pop(old)
        row['reference_needs_recall'] = row.pop('target_recall')
        row.update(target_has_recall=row['reference_needs_recall'], first_token_is_action_choice=True, readout_arm=arm)
    for old, new in (('action_gradient_questions', 'first_token_gradient_questions'),
                     ('action_path_questions', 'first_token_path_questions'),
                     ('action_gradient_audited_questions', 'first_token_gradient_audited_questions')):
        result[new] = result.pop(old)
    result.update(readout_arm=arm, all_target_tokens_supervised=True,
                  auxiliary_loss_kind=AUX_KIND, aux_loss_sum=auxiliary)
    return result


def scheduled_function(mode):
    if mode == 'control':
        return v7.scheduled_update
    if mode != 'v8':
        raise ValueError('unknown fork mode')
    from v8_raw_lm import raw_train_update
    update = v7._local_function(v7.train_update, {'v6': SimpleNamespace(train_update=aux_train_update)})
    return v7._local_function(v7.scheduled_update,
        {'train_update': update, 'raw_train_update': raw_train_update})


def compact_update(row, entry, local_step, seconds, *, training_diagnostics=None, resources=None):
    result = {'fork_step': local_step, 'global_step': PARENT_STEP + local_step,
        'original_schedule_step': entry['step'], 'schedule_entry_sha256': v7.canonical(entry),
        'update_kind': entry['update_kind'], 'seconds': seconds}
    for key in ('target_tokens', 'question_exposures', 'optimizer_step_applied', 'skipped_no_gradient',
                'full_token_loss_sum', 'optimization_loss_sum', 'full_ce_nats_per_token',
                'optimization_nats_per_target_token', 'auxiliary_loss_kind', 'aux_loss_sum',
                'weighted_aux_loss_sum', 'two_slot_reads', 'loss_weight'):
        if key in row:
            result[key] = row[key]
    result['question_ids'] = [q['question_id'] for q in entry.get('questions', [])]
    if entry.get('episode_ids'):
        result['episode_ids'] = list(entry['episode_ids'])
    if training_diagnostics is not None:
        result['readout_window'] = training_diagnostics
    if resources is not None:
        result['initial_update_resources'] = resources
    data = (json.dumps(result, separators=(',', ':'), sort_keys=True, allow_nan=False) + '\n').encode('utf-8')
    if len(data) > LOG_LIMIT:
        raise ValueError('compact training record exceeds 32 KiB; refusing diagnostic expansion')
    return data


def reset_diagnostic_window(runner, mode):
    if mode == 'v8':
        runner.writer.readout_gate.reset_window_diagnostics()


def diagnostic_window(runner, mode, cursor):
    """A detached, position-weighted snapshot of the completed update window."""
    result = {'first_fork_step': ((cursor - 1) // DIAGNOSTIC_EVERY) * DIAGNOSTIC_EVERY + 1,
        'last_fork_step': cursor, 'cadence_updates': DIAGNOSTIC_EVERY,
        'scope': 'QA and raw original forward reads; source encoding and checkpoint replay excluded',
        'aggregation': 'eligible two-slot position weighted, not mean of per-update ratios'}
    count_keys = ('eligible_two_slot_read_positions', 'mixed_selected_two_slot_read_positions',
                  'abs_delta_sum', 'mixed_fraction', 'mean_abs_delta')
    norm_keys = ('wp_frobenius_norm', 'e_old_l2_norm', 'e_new_l2_norm')
    if mode == 'control':
        result.update(metric_status='not_collected_for_unmodified_control',
            parameter_norm_status='V8 parameters absent',
            **{key: None for key in (*count_keys, *norm_keys)})
        return result
    if mode != 'v8':
        raise ValueError('unknown fork mode')
    gate = runner.writer.readout_gate
    window, norms = gate.window_diagnostics(reset=True), gate.parameter_norms()
    count, mixed = window['eligible_two_slot_read_positions'], window['mixed_selected_two_slot_read_positions']
    absolute = window['abs_delta_sum']
    if (type(count) is not int or type(mixed) is not int or not 0 <= mixed <= count
            or type(absolute) not in (int, float) or not math.isfinite(absolute) or absolute < 0):
        raise ValueError('readout window counters must be finite detached sufficient statistics')
    if count:
        if (not math.isclose(window['mixed_fraction'], mixed / count, rel_tol=1e-9, abs_tol=1e-12)
                or not math.isclose(window['mean_abs_delta'], absolute / count, rel_tol=1e-9, abs_tol=1e-12)):
            raise ValueError('readout window must use its eligible-position denominator')
    elif absolute != 0 or window['mixed_fraction'] is not None or window['mean_abs_delta'] is not None:
        raise ValueError('empty readout windows require null ratios and zero sums')
    if any(type(norms[key]) not in (int, float) or not math.isfinite(norms[key]) or norms[key] < 0
           for key in norm_keys):
        raise ValueError('readout parameter norms must be finite and detached')
    result.update(metric_status='measured', **{key: window[key] for key in count_keys},
                  **{key: norms[key] for key in norm_keys})
    return result


def begin_update_timing(cursor, device):
    device = torch.device(device)
    if cursor <= RESOURCE_UPDATES and device.type == 'cuda':
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    return time.monotonic()


def end_update_timing(cursor, device, started):
    device = torch.device(device)
    observed = cursor <= RESOURCE_UPDATES
    if observed and device.type == 'cuda':
        torch.cuda.synchronize(device)
    seconds = time.monotonic() - started
    resources = None
    if observed:
        names = {'allocated_bytes': 'memory_allocated', 'reserved_bytes': 'memory_reserved',
                 'peak_allocated_bytes': 'max_memory_allocated', 'peak_reserved_bytes': 'max_memory_reserved'}
        resources = {'device': str(device), 'cuda_synchronized': device.type == 'cuda',
            'scope': 'this process allocator after update; peaks reset immediately before this update',
            **{key: int(getattr(torch.cuda, name)(device)) if device.type == 'cuda' else None
               for key, name in names.items()}}
    return seconds, resources


def save_checkpoint(path, runner, optimizer, contract, cursor, ledger, device):
    path = Path(path)
    temporary = path.with_suffix('.pt.tmp')
    if temporary.exists() or path.exists():
        raise FileExistsError('refusing to overwrite a fork checkpoint')
    torch.save({'schema': SCHEMA, 'fork_contract': contract, 'fork_contract_sha256': v7.canonical(contract),
        'fork_cursor': cursor, 'step': PARENT_STEP + cursor, 'ledger': copy.deepcopy(ledger),
        'writer': runner.writer.state_dict(), 'optimizer': optimizer.state_dict(),
        'rng': snapshot_rng(device), 'readout_arm': 'R'}, temporary)
    temporary.replace(path)


def source_identity():
    files = dict(v7.source_fingerprints())
    folder = Path(__file__).resolve().parent
    for name in ('train_v8.py', 'v8_fork_training.py', 'v8_readout.py', 'v8_raw_lm.py', 'eval_v8_selector.py'):
        path = folder / name
        if not path.is_file():
            raise ValueError('required V8 source is missing: ' + name)
        files['scripts/' + name] = file_sha(path)
    scoring = 'src/looped_delta_ngram/memory_qa_scoring.py'
    path = Path(v7.ROOT) / scoring
    if not path.is_file():
        raise ValueError('required shared scoring source is missing: ' + scoring)
    files[scoring] = file_sha(path)
    return {'files': files, 'sha256': v7.canonical(files)}


def verify_parent_sources(parent_contract, *, root=None):
    """Bind shared runtime to the parent; the independent Qwen3.8 tree is excluded."""
    root = Path(v7.ROOT if root is None else root).resolve()
    sources = parent_contract.get('sources')
    if not isinstance(sources, dict) or not sources:
        raise ValueError('parent has no frozen source identity')
    checked, excluded = {}, {}
    for name, expected in sorted(sources.items()):
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not name.startswith(('scripts/', 'src/')):
            raise ValueError('unsafe parent source path: ' + name)
        unrelated = (name.startswith('src/looped_delta_ngram/train/qwen38/')
                     or (name.startswith('scripts/') and 'qwen38' in Path(name).name))
        if unrelated:
            excluded[name] = 'independent Qwen3.8 path, unused by the V7.5 fork'
            continue
        if not path.is_file() or file_sha(path) != expected:
            raise ValueError('shared source differs from frozen V7.5 parent: ' + name)
        checked[name] = expected
    if not checked:
        raise ValueError('parent source identity contains no shared runtime files')
    return {'verified_files': checked, 'verified_sha256': v7.canonical(checked),
            'excluded_files': excluded, 'parent_sources_sha256': v7.canonical(sources)}


def prepare_drift(args, worlds, dataset_sha256):
    """Verify the already frozen campaign inputs before allocating a model."""
    import eval_v7_campaign as campaign
    from eval_hotpot_natural_drift import THRESHOLDS
    from eval_v5_natural_drift import validate_pool
    names = {'plan_path': args.drift_plan, 'pool_path': args.pool,
             'pool_manifest_path': args.pool_manifest,
             'historical_plan_path': args.historical_drift_plan,
             'evaluation_dataset': args.evaluation_dataset}
    if any(names[key] is None for key in ('plan_path', 'pool_path', 'pool_manifest_path')):
        raise ValueError('terminal drift requires --drift-plan, --pool and --pool-manifest')
    paths = {key: str(path.resolve()) for key, path in names.items() if path is not None}
    files = {key: {'path': path, 'sha256': file_sha(path)} for key, path in paths.items()}
    plan = campaign.read_frozen_plan(paths['plan_path'], 'drift')
    if (plan.get('thresholds') != THRESHOLDS or plan.get('total_segments') != 256
            or plan.get('total_tokens') != 32768):
        raise ValueError('terminal drift must retain the original thresholds and 256 segments / 32768 tokens')
    historical = None
    if plan.get('schema') == campaign.evaluation_plan.DRIFT_SCHEMA:
        if ('historical_plan_path' not in paths
                or files['historical_plan_path']['sha256'] != campaign.FROZEN_PLAN_FILES['drift']):
            raise ValueError('filled drift requires the byte-identical historical drift plan')
        historical = read(paths['historical_plan_path'])
    pool, pool_receipt = validate_pool(paths['pool_path'], paths['pool_manifest_path'])
    drift_worlds = worlds
    runtime = {'dataset_sha256': dataset_sha256}
    if 'evaluation_dataset' in paths:
        drift_worlds, manifest = campaign.evaluation_plan.load_evaluation_worlds(paths['evaluation_dataset'])
        runtime = campaign.bind_evaluation_dataset(runtime, worlds, drift_worlds, manifest,
                                                   paths['evaluation_dataset'], plan)
    campaign.verify_drift_plan(plan, drift_worlds, runtime['dataset_sha256'], pool_receipt, historical)
    metadata = {**paths, 'file_sha256': {key: record['sha256'] for key, record in files.items()}}
    return {'metadata': metadata, 'files': files, 'plan_sha256': plan['plan_sha256'],
            'dataset_sha256': runtime['dataset_sha256'], 'pool_receipt': pool_receipt,
            'verified_before_model_load': True, 'resampled': False}


def prepare(args):
    parent_run = args.fork_from_run.resolve()
    for name, expected in (('config.json', args.parent_config_sha256), ('method_contract.json', args.parent_contract_sha256)):
        if file_sha(parent_run / name) != expected:
            raise ValueError('parent identity differs: ' + name)
    checkpoint = args.fork_checkpoint.resolve()
    if checkpoint.parent != parent_run or file_sha(checkpoint) != args.fork_checkpoint_sha256:
        raise ValueError('parent checkpoint path/hash differs')
    config, parent_contract = read(parent_run / 'config.json'), read(parent_run / 'method_contract.json')
    parent_sources = verify_parent_sources(parent_contract)
    if (config.get('readout_arm', config.get('arm')) != 'R' or config.get('seed') != 17
            or config.get('write_mode') != 'fixed_bias_corrected_ema' or config.get('fixed_ema_alpha') != .99
            or config.get('next_token_feature') != 'first_input_then_output'
            or config.get('device') != 'cuda:1'
            or parent_contract.get('config_sha256') != args.parent_config_sha256):
        raise ValueError('parent must retain the published V7.5 R seed17 recipe and original active CUDA1')
    for name, spec in {**parent_contract['frozen_input_files'], **parent_contract['input_files']}.items():
        if name in config and file_sha(config[name]) != spec['sha256']:
            raise ValueError('parent input changed: ' + name)
    worlds, manifest, qa, val_plan, frozen = v7.load_frozen_inputs(
        Path(config['dataset']), Path(config['curriculum']), Path(config['schedule']), Path(config['validation_plan']), seed=17,
        inputs_manifest=Path(config['inputs_manifest']), inputs_manifest_sha256=config['inputs_manifest_sha256'])
    schedule, raw, joint = v7.load_joint_inputs(Path(config['joint_inputs_manifest']), config['joint_inputs_manifest_sha256'],
        qa, Path(config['schedule']), raw_manifest_path=Path(config['raw_inputs_manifest']))
    if v7.canonical(schedule) != parent_contract['schedule_sha256'] or joint != parent_contract['joint_inputs']:
        raise ValueError('parent joint stream differs')
    tail, selection = tail_selection(schedule)
    if len(val_plan['items']) != 320 or val_plan.get('split') != 'val':
        raise ValueError('terminal validation must be the original VAL320')
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    validate_parent(saved, parent_contract)
    source = source_identity()
    drift = prepare_drift(args, worlds, manifest['dataset_sha256'])
    contract = {'schema': SCHEMA, 'fork_mode': args.fork_mode, 'parent_step': PARENT_STEP, 'seed': 17,
        'parent_run': str(parent_run), 'parent_checkpoint': str(checkpoint), 'parent_checkpoint_sha256': args.fork_checkpoint_sha256,
        'parent_config_sha256': args.parent_config_sha256, 'parent_contract_sha256': args.parent_contract_sha256,
        'parent_schedule_sha256': parent_contract['schedule_sha256'], 'tail_entries_sha256': v7.canonical(tail),
        **selection, 'by_task': dict(Counter(e['update_kind'] for e in tail)),
        'dataset_sha256': manifest['dataset_sha256'], 'val_plan_sha256': val_plan['plan_sha256'],
        'terminal_val_questions': 320, 'validation_calls': 1, 'intermediate_validation': False, 'selection_uses_results': False,
        'source_sha256': source['sha256'], 'parent_source_verification': parent_sources,
        'terminal_drift': drift, 'device': str(torch.device(args.device)),
        'out': str(args.out.resolve()), 'checkpoint_every': 1024, 'compact_log_limit_bytes': LOG_LIMIT,
        'parent_active_cuda_index': 1, 'm': .1, 'mu': .1, 'resampled': False,
        'reader_scope': ('all_non_source_reads' if args.fork_mode == 'v8' else 'unmodified_v75'),
        'source_encoding': 'unchanged mask*raw_mixed',
        'auxiliary_scope': (['qa', 'raw_lm'] if args.fork_mode == 'v8' else []),
        'raw_objective': ('loss_weight * (sum CE + sum slot attraction) / total raw target tokens'
                          if args.fork_mode == 'v8' else 'unmodified_v75_raw_ce'),
        'ce_metrics_exclude_auxiliary': True,
        'legacy_bias_and_gamma_in_v8_readout': False,
        'training_diagnostics': {'every_updates': DIAGNOSTIC_EVERY,
            'final_partial_window': True, 'aggregation': 'eligible two-slot read positions across the window',
            'control_scope': 'not collected; original reader unchanged; V8 parameter norms absent'},
        'initial_update_resources': {'updates': min(RESOURCE_UPDATES, len(tail)),
            'cuda_synchronize_for_timing': True, 'reset_step_peak_memory': True,
            'memory_scope': 'PyTorch process allocator allocated/reserved and per-step peak bytes'}}
    return {'contract': contract, 'source': source, 'config': config, 'saved': saved,
        'worlds': worlds, 'manifest': manifest, 'val_plan': val_plan, 'tail': tail, 'raw': raw,
        'drift': drift['metadata']}


@contextmanager
def execution_lock(path):
    """An OS lock releases on process death, allowing explicitly requested resume."""
    with Path(path).open('a+b') as stream:
        if __import__('os').name == 'nt':
            import msvcrt
            stream.seek(0); stream.write(b'0'); stream.flush(); stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            try:
                yield
            finally:
                stream.seek(0); msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def execute(args, prepared):
    out, contract = args.out.resolve(), prepared['contract']
    updates = contract['updates']
    if updates != len(prepared['tail']) or not 0 < updates <= TAIL_UPDATES:
        raise ValueError('prepared final-stage tail length differs from its contract')
    digest = v7.canonical(contract)
    if args.prepared_contract_sha256 != digest or read(out / 'preparation.json')['contract_sha256'] != digest:
        raise ValueError('execute requires the exact previously prepared contract SHA256')
    with execution_lock(out / 'execution.lock'):
        if (out / 'summary.json').exists() or (out / 'validation_started.json').exists():
            raise RuntimeError('terminal validation was already attempted; automatic rerun is forbidden')
        checkpoint_dir = out / 'checkpoints'
        checkpoint_dir.mkdir(exist_ok=True)
        if args.resume_fork is None and any(checkpoint_dir.iterdir()):
            raise FileExistsError('existing training checkpoints require explicit --resume-fork')
        config = {**prepared['config'], 'device': args.device, 'out': str(out)}
        runner, _ = v7.build_runner(config)
        try:
            if any(p.requires_grad for p in runner.pilot.base.parameters()):
                raise RuntimeError('base model must remain frozen')
            optimizer = restore_writer_optimizer(runner, prepared['saved'])
            if args.fork_mode == 'v8':
                from v8_readout import attach_v8
                attached = attach_v8(runner)
                add_new_parameters(optimizer, attached['new_parameters'])
            else:
                attached = {'receipt': {'mode': 'unmodified_v75_control'}}
            cursor, ledger = 0, {'attempted_updates': 0, 'optimizer_steps': 0, 'target_tokens': 0,
                                  'by_task': v7.empty_task_ledger()}
            rng = prepared['saved']['rng']
            if args.resume_fork is not None:
                path = args.resume_fork.resolve()
                if path.parent != checkpoint_dir:
                    raise ValueError('resume checkpoint must belong to this output directory')
                saved = torch.load(path, map_location='cpu', weights_only=False)
                if (saved.get('schema') != SCHEMA or saved.get('fork_contract') != contract
                        or saved.get('fork_contract_sha256') != digest or saved.get('readout_arm') != 'R'):
                    raise ValueError('fork resume identity differs')
                cursor, ledger = saved['fork_cursor'], saved['ledger']
                if not 0 <= cursor <= updates or saved['step'] != PARENT_STEP + cursor or ledger['attempted_updates'] != cursor:
                    raise ValueError('fork resume cursor differs')
                runner.writer.load_state_dict(saved['writer'], strict=True)
                optimizer.load_state_dict(saved['optimizer'])
                rng = saved['rng']
                # Reject unsafe rewind; no regeneration or silent log truncation.
                history = [json.loads(line) for line in (out / 'train.jsonl').read_text(encoding='utf-8').splitlines()] if (out / 'train.jsonl').exists() else []
                if [row['fork_step'] for row in history] != list(range(1, cursor + 1)):
                    raise ValueError('resume log does not exactly match checkpoint cursor')
            restore_rng_for_device(rng, args.device)
            reset_diagnostic_window(runner, args.fork_mode)
            if args.resume_fork is None:
                publish(out / 'attachment.json', attached['receipt'])
                save_checkpoint(checkpoint_dir / 'step_000000.pt', runner, optimizer, contract, 0, ledger, args.device)
            update = scheduled_function(args.fork_mode)
            indexed = {w['id']: w for w in prepared['worlds']}
            questions = {(w['id'], q['id']): q for w in prepared['worlds'] for q in w['questions']}
            raw = {e['id']: e for e in prepared['raw']['train']}
            versions = {name: p._version for name, p in runner.pilot.base.named_parameters()}
            with (out / 'train.jsonl').open('ab') as log:
                for index in range(cursor, updates):
                    entry = prepared['tail'][index]
                    before = begin_update_timing(index + 1, args.device)
                    runner.collect_key_gate_diagnostics = False
                    # Match the original tail's audit boundaries, including raw carry.
                    original_cursor = entry['step'] - 1
                    previous = prepared['tail'][index - 1] if index else None
                    audit = entry['update_kind'] == 'qa' and (entry['step'] % 250 == 0
                        or (original_cursor % 250 == 0 and previous is not None and previous['update_kind'] == 'raw_lm'))
                    row = update(runner, optimizer, entry, indexed, questions, raw, arm='R', audit=audit)
                    cursor = index + 1
                    ledger['attempted_updates'] = cursor
                    ledger['optimizer_steps'] += int(row['optimizer_step_applied'])
                    ledger['target_tokens'] += row['target_tokens']
                    v7.record_task_update(ledger['by_task'], row)
                    seconds, resources = end_update_timing(cursor, args.device, before)
                    diagnostics = (diagnostic_window(runner, args.fork_mode, cursor)
                                   if cursor % DIAGNOSTIC_EVERY == 0 or cursor == updates else None)
                    log.write(compact_update(row, entry, cursor, seconds,
                        training_diagnostics=diagnostics, resources=resources)); log.flush()
                    if resources is not None:
                        print(json.dumps({'event': 'initial_update_resources', 'fork_step': cursor,
                            'global_step': PARENT_STEP + cursor, 'update_kind': entry['update_kind'],
                            'seconds': seconds, 'memory': resources}, sort_keys=True, allow_nan=False), flush=True)
                    if cursor % 1024 == 0 or cursor == updates:
                        save_checkpoint(checkpoint_dir / f'step_{cursor:06d}.pt', runner, optimizer, contract, cursor, ledger, args.device)
            if versions != {name: p._version for name, p in runner.pilot.base.named_parameters()}:
                raise RuntimeError('frozen backbone parameters changed')
            publish(out / 'validation_started.json', {'fork_contract_sha256': digest, 'step': PARENT_STEP + cursor})
            from eval_v8_selector import evaluate_fork_terminal
            validation = evaluate_fork_terminal(runner, prepared['worlds'], prepared['val_plan'], out / 'validation', {
                'dataset_sha256': prepared['manifest']['dataset_sha256'], 'step': PARENT_STEP + cursor,
                'writer_sha256': v7.tensor_hash(runner.writer.state_dict().items()), 'fork_mode': args.fork_mode,
                'readout_arm': 'R', 'max_new_tokens': 256, 'parent_checkpoint_sha256': args.fork_checkpoint_sha256,
                'fork_contract_sha256': digest, 'fork_contract': contract,
                'fork_updates': cursor, 'fork_expected_updates': updates, 'drift': prepared['drift']})
            publish(out / 'summary.json', {'schema': SCHEMA, 'status': 'complete', 'fork_contract_sha256': digest,
                'ledger': ledger, 'final_checkpoint': f'checkpoints/step_{cursor:06d}.pt', 'final_step': PARENT_STEP + cursor,
                'requested_updates': TAIL_UPDATES, 'completed_updates': cursor,
                'shortfall_updates': contract['shortfall_updates'], 'final_stage': contract['final_stage'],
                'terminal_validation': validation, 'validation_calls': 1, 'backbone_unchanged': True})
        finally:
            runner.close()


def parser():
    value = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ('fork-from-run', 'fork-checkpoint', 'out'):
        value.add_argument('--' + name, type=Path, required=True)
    for name in ('fork-checkpoint-sha256', 'parent-config-sha256', 'parent-contract-sha256'):
        value.add_argument('--' + name, required=True)
    value.add_argument('--fork-mode', choices=('control', 'v8'), required=True)
    value.add_argument('--tail-updates', type=int, choices=(TAIL_UPDATES,), default=TAIL_UPDATES)
    value.add_argument('--device', required=True)
    mode = value.add_mutually_exclusive_group()
    mode.add_argument('--prepare-only', action='store_true', help='default: validate CPU inputs without constructing a model')
    mode.add_argument('--execute', action='store_true', help='explicitly construct the model and train the prepared fork')
    value.add_argument('--prepared-contract-sha256')
    value.add_argument('--resume-fork', type=Path)
    for name in ('drift-plan', 'pool', 'pool-manifest', 'historical-drift-plan', 'evaluation-dataset'):
        value.add_argument('--' + name, type=Path)
    return value


def main(argv=None):
    args = parser().parse_args(argv)
    if args.execute and not args.prepared_contract_sha256:
        raise ValueError('--execute requires --prepared-contract-sha256 from preparation')
    if args.resume_fork is not None and not args.execute:
        raise ValueError('--resume-fork requires explicit --execute')
    prepared = prepare(args)
    if args.execute:
        return execute(args, prepared)
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        raise FileExistsError('preparation output must be empty')
    receipt = {'status': 'prepared', 'model_loaded': False, 'gpu_work_started': False,
        'contract': prepared['contract'], 'contract_sha256': v7.canonical(prepared['contract']),
        'source': prepared['source']}
    publish(args.out / 'preparation.json', receipt)
    print(json.dumps({**{k: receipt[k] for k in ('status', 'model_loaded', 'gpu_work_started', 'contract_sha256')},
        'requested_updates': prepared['contract'].get('requested_updates'),
        'actual_updates': prepared['contract'].get('updates'),
        'shortfall_updates': prepared['contract'].get('shortfall_updates'),
        'final_stage': prepared['contract'].get('final_stage')}))
    return receipt
