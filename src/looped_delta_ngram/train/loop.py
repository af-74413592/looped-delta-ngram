"""One update loop shared by fresh, continuation, curriculum, and mixed stages."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
import shutil
import time

import torch

from .checkpoint import (FORMAT_VERSION, REVISION, add_on_state, checkpoint_payload,
                         load_addons_strict, load_checkpoint, migrate_optimizer_for_unfrozen_gate,
                         optimizer_for, package_source_hashes, restore_optimizer, retrieval_protocol, sha256)
from .schedule import schedule, gate_warmup
from .stages import initialization_policy, make_stage_plan, validate_curriculum
from ..utils.rng import preserved_rng, restore_rng, restore_sampler, sample_index
from ..utils.io import dump, append_jsonl


def gradient_report(pilot, grad_norm, step):
    groups = {name: grad_norm(module.parameters()) for name, module in pilot.mem.named_children()}
    for name in ('W1', 'W2', 'W3'):
        writer = getattr(pilot.mem, name)
        groups[name+'_beta_net'] = grad_norm(writer.gate_head.parameters())
        groups[name+'_target_net'] = grad_norm(writer.target_head.parameters())
    groups['recall_projection'] = grad_norm(pilot.recall_projection.parameters())
    frozen = sum(p.grad is not None for p in pilot.base.parameters())
    if frozen:
        raise RuntimeError('frozen backbone received parameter gradients')
    traces = []
    for trace in pilot.last_trace:
        record = {key: trace[key] for key in ('turn_type', 'gate_probability', 'gate_hard', 'gate_executed', 'gate_reason')}
        if trace['read'] is not None:
            read = trace['read']
            record.update(read.summary())
            record['score_gradient_l1'] = float(read.scores.grad.abs().sum()) if read.scores.grad is not None else None
            record['h1_gradient_l2'] = float(trace['h1'].grad.norm()) if trace['h1'].grad is not None else None
        traces.append(record)
    return {'step': step, 'mode': 'hard', 'alpha': 1.0, 'module_grad_norms': groups,
            'frozen_parameter_grads': frozen, 'turns': traces}


def _document(settings, plan):
    from ..data.worlds import controlled_dataset, dataset
    parent_path = Path(settings['checkpoint']).resolve().parent / 'data.json' if settings.get('checkpoint') else None
    if settings.get('data'):
        data_bytes = Path(settings['data']).read_bytes()
    elif plan.stage == 'continue':
        data_bytes = parent_path.read_bytes()
    elif plan.stage == 'fresh':
        if settings['dataset'] not in ('random', 'controlled'):
            raise ValueError('fresh non-legacy datasets require an explicit data file')
        document = controlled_dataset() if settings['dataset'] == 'controlled' else dataset()
        return document, json.dumps(document, indent=2, ensure_ascii=False).encode('utf-8')
    else:
        raise ValueError(plan.stage+' stage requires an explicit data file')
    document = json.loads(data_bytes)
    if plan.stage == 'continue' and data_bytes != parent_path.read_bytes():
        raise ValueError('continuation data must match parent data.json exactly')
    if plan.stage == 'curriculum':
        validate_curriculum(json.loads(parent_path.read_bytes()), document)
    return document, data_bytes


def _subset_by_family(samples, count):
    if count < 1:
        raise ValueError('eval_episodes_per_family must be positive')
    used, result = {}, []
    for sample in samples:
        family = sample['questions'][0].get('family', 'unspecified')
        if used.get(family, 0) < count:
            result.append(sample)
            used[family] = used.get(family, 0) + 1
    return result


def _compact(value):
    return {key: item for key, item in value.items() if key not in ('predictions', 'episodes')}


def _tensor_state_digest(tensors):
    digest = hashlib.sha256()
    for name in sorted(tensors):
        value = tensors[name].detach().cpu().contiguous()
        metadata = {'name': name, 'dtype': str(value.dtype), 'shape': list(value.shape)}
        digest.update(json.dumps(metadata, sort_keys=True, separators=(',', ':')).encode())
        digest.update(b'\0')
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
        digest.update(b'\0')
    return digest.hexdigest()


def m1_initialization_receipt(pilot, optimizer, group_names, plan):
    """Describe a verified bundle initialization before any optimizer update."""
    if plan.settings['initialization'] != 'm1' or plan.start != 0 or plan.settings.get('checkpoint'):
        raise RuntimeError('M1 initialization receipt cannot describe a checkpoint resume')
    writer = getattr(pilot, 'writer_receipt', None)
    if not isinstance(writer, dict) or writer.get('independent_writer_copies') is not True:
        raise RuntimeError('m1 initialization requires the strict M1 writer bundle receipt')
    writer_states = {name: getattr(pilot.mem, name).state_dict() for name in ('W1', 'W2', 'W3')}
    writer_hashes = {name: _tensor_state_digest(tensors) for name, tensors in writer_states.items()}
    if any(value != writer.get('writer_tensor_sha256') for value in writer_hashes.values()):
        raise RuntimeError('actual initialized writer tensors differ from the released M1 writer')
    independent = all(len({state[name].data_ptr() for state in writer_states.values()}) == 3
                      for name in writer_states['W1'])
    if not independent:
        raise RuntimeError('M1 writers must have independent parameter storage')
    state_count = len(optimizer.state_dict()['state'])
    if state_count:
        raise RuntimeError('m1 initialization must start with zero optimizer states')
    frozen = all(not parameter.requires_grad for parameter in pilot.base.parameters())
    if not frozen:
        raise RuntimeError('M1 initialization requires a frozen backbone')
    if retrieval_protocol(pilot)['retrieval_space'] != plan.settings['retrieval_space']:
        raise RuntimeError('M1 model retrieval_space differs from stage plan')
    return {'initialization': 'm1', 'parent_checkpoint': None, 'parent_checkpoint_sha256': None,
            **retrieval_protocol(pilot),
            'parent_addons_loaded': False, 'parent_optimizer_loaded': False,
            'initial_global_step': plan.start, 'initialization_seed': plan.settings['seed'],
            'writer_initialization': writer, 'frozen_backbone': frozen,
            'actual_writer_tensor_sha256': writer_hashes,
            'actual_writers_match_released_m1': True, 'actual_writer_storage_independent': independent,
            'addon_key_count': sum(not name.startswith('base.') for name in pilot.state_dict()),
            'actual_addon_tensor_sha256': _tensor_state_digest(add_on_state(pilot)),
            'optimizer_state_count': state_count, 'optimizer_state': 'empty_until_first_gradient_update',
            'optimizer_parameter_names': group_names,
            'optimizer_group_sizes': [len(group['params']) for group in optimizer.param_groups],
            'optimizer_group_lrs': [group['lr'] for group in optimizer.param_groups],
            'gate_policy': plan.settings['gate_policy'],
            'gate_parameters_trainable': all(p.requires_grad for p in pilot.mem.memory_gate.parameters()),
            'gate_warmup_before_first_update': bool(pilot.gate_warmup),
            'gate_warmup_enabled': plan.warmup_enabled,
            'first_update_gate_warmup': gate_warmup(plan.settings['gate_policy'],
                plan.start-plan.schedule_origin, plan.schedule_updates, plan.warmup_enabled),
            'first_update_retrieval': schedule(plan.settings['retrieval'],
                plan.start-plan.schedule_origin, plan.schedule_updates)[0],
            'sampler_seed': plan.sampler_seed, 'sampler_origin_global_step': plan.sampler_origin}


def train(config):
    """Train from a flat resolved config; only explicit values override a parent."""
    from ..data.schema import normalize_document
    from ..eval.conditions import counterfactual_samples, paired_changes, get_condition
    from ..eval.evaluate import evaluate
    from ..model import Pilot
    from ..model.pilot import grad_norm
    payload = receipt = None
    initialization = initialization_policy(config)
    if initialization == 'checkpoint':
        if not config.get('checkpoint'):
            raise ValueError('checkpoint initialization requires checkpoint')
        payload, receipt = load_checkpoint(config['checkpoint'], purpose='resume',
                                          compatibility=config.get('compatibility', 'auto'))
    plan = make_stage_plan(config, payload, receipt)
    settings = plan.settings
    if receipt:
        from ..utils.io import resolve_saved_asset
        for key in ('model', 'writer_bundle'):
            if not config.get(key):
                settings[key] = str(resolve_saved_asset(settings[key], settings['checkpoint'],
                                                         root=config.get('asset_root') or config.get('root')))
    document, data_bytes = _document(settings, plan)
    all_samples = normalize_document(document)
    splits = {name: [sample for sample in all_samples if sample['split'] == name]
              for name in ('train', 'validation', 'test')}
    samples = splits['train']
    if not samples:
        raise ValueError('a nonempty training split is required')
    if any(not sample['questions'] for sample in samples):
        raise ValueError('training requires at least one question per episode')
    loss_policies = {sample.get('loss_aggregation', 'per_turn_mean') for sample in all_samples}
    if len(loss_policies) != 1:
        raise ValueError('all dataset splits must use the same episode loss aggregation')
    loss_policy = next(iter(loss_policies))
    loss_description = ('mean_of_turn_type_means_of_target_token_CE_including_EOS'
                        if loss_policy == 'balanced_turn_types' else
                        'mean_of_per_turn_mean_target_token_CE_including_EOS')
    generic = all(sample['episode_format'] == 'generic' for sample in samples)
    if len({sample['episode_format'] for sample in samples}) != 1:
        raise ValueError('one training stage must have one episode format')
    # A parent's --baseline flag described its initial fresh run. It is not a
    # request to repeat that side evaluation when continuing its checkpoint.
    baseline = config.get('baseline', settings.get('baseline', False) if plan.stage == 'fresh' else False)
    if type(baseline) is not bool:
        raise ValueError('training baseline must be boolean; named baselines use the eval command')
    if baseline and (plan.stage != 'fresh' or generic):
        raise ValueError('training baseline=True is supported only for fresh legacy color episodes')
    if baseline and (not splits['validation'] or not splits['test']):
        raise ValueError('fresh baseline requires validation and test splits')
    settings['baseline'] = baseline
    default_conditions = ['correct'] if generic else ['correct', 'zero', 'mismatch', 'no_d3', 'no_d2']
    conditions = settings.get('conditions', default_conditions)
    if isinstance(conditions, str):
        conditions = [conditions]
    conditions = [get_condition(name).name for name in conditions]
    if not conditions:
        raise ValueError('conditions must be nonempty')
    settings['conditions'] = conditions
    skipped = settings['skip_evaluation'] or settings.get('smoke', False)
    if not skipped and not splits['validation']:
        raise ValueError('evaluation requires a validation split')
    validation = (_subset_by_family(splits['validation'], settings['eval_episodes_per_family'])
                  if plan.stage == 'mixed' else splits['validation'])
    out = Path(settings['out']).resolve()
    out.mkdir(parents=True, exist_ok=False)
    settings['out'] = str(out)
    (out / 'data.json').write_bytes(data_bytes)
    lineage = {'initialization': initialization,
               'data_sha256': hashlib.sha256(data_bytes).hexdigest(),
               'loss_aggregation': loss_policy,
               'sampler_origin_global_step': plan.sampler_origin,
               'training_episodes': len(samples)}
    if receipt:
        lineage.update(parent_checkpoint=str(Path(settings['checkpoint']).resolve()),
                       parent_checkpoint_sha256=receipt['checkpoint_sha256'],
                       parent_global_step=plan.start, parent_compatibility=receipt,
                       weights_and_adamw_retained=True)
    else:
        lineage.update(parent_checkpoint=None, parent_checkpoint_sha256=None,
                       parent_addons_loaded=False, parent_optimizer_loaded=False,
                       weights_and_adamw_retained=False)
    if plan.new_sampler and plan.stage in ('curriculum', 'mixed'):
        lineage.update(stage_seed=plan.sampler_seed, new_sampler_at_stage_boundary=True)
    elif plan.start and 'stage_seed' in payload.get('lineage', {}):
        # Preserve the sampler's original seed when continuing a later stage.
        lineage['stage_seed'] = payload['lineage']['stage_seed']
    hashes = package_source_hashes()
    package_root = Path(__file__).resolve().parents[1]
    snapshot = out / 'package_source_snapshot'
    for name in hashes:
        target = snapshot / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(package_root / name, target)
    run_config = {**settings, 'format_version': FORMAT_VERSION, 'model_revision': REVISION,
                  'package_source_sha256': hashes, 'lineage': lineage,
                  'sampler_seed': plan.sampler_seed, 'sampler_origin_global_step': plan.sampler_origin,
                  'schedule_origin_global_step': plan.schedule_origin,
                  'schedule_total_updates': plan.schedule_updates,
                  'gate_warmup_enabled': plan.warmup_enabled,
                  'loss': loss_description, 'loss_aggregation': loss_policy,
                  'memory_reset': 'each_episode; differentiable_memory_within_episode',
                  'test_evaluation': 'not_run' if plan.stage == 'mixed' else 'final_only'}
    dump(out / 'config.json', run_config)
    torch.set_num_threads(settings['num_threads'])
    torch.backends.cuda.matmul.allow_tf32 = True
    pilot = Pilot(settings['model'], settings['device'], settings['input_mode'], settings['seed'],
                  settings['writer_bundle'], score_mode=settings['score_mode'],
                  temperature=settings['temperature'], gate_policy=settings['gate_policy'],
                  diagnostics=settings['diagnostics'], retrieval_space=settings['retrieval_space'])
    protocol = retrieval_protocol(pilot)
    if protocol['retrieval_space'] != settings['retrieval_space']:
        raise RuntimeError('constructed model retrieval_space differs from training settings')
    run_config.update(protocol)
    lineage.update(protocol)
    if receipt:
        lineage['parent_retrieval_space'] = receipt['effective_args']['retrieval_space']
        lineage['retrieval_space_changed_at_stage_boundary'] = settings['retrieval_space'] != receipt['effective_args']['retrieval_space']
    if payload:
        load_addons_strict(pilot, payload['addons'])
    optimizer, trainable, group_names = optimizer_for(pilot, settings)
    if payload:
        if plan.stage == 'mixed':
            migration = migrate_optimizer_for_unfrozen_gate(optimizer, payload['optimizer'], group_names,
                                                          receipt['optimizer_parameter_names'])
        else:
            restore_optimizer(optimizer, payload['optimizer'], group_names, receipt['optimizer_parameter_names'])
            migration = {'method': 'strict_same_parameter_order',
                         'initialized_state_count': len(payload['optimizer']['state'])}
        if plan.new_sampler:
            rng = random.Random()
            restore_rng(payload, rng)
            rng.seed(plan.sampler_seed)
            order = list(range(len(samples))); rng.shuffle(order)
            sampler_receipt = {'new_stage_sampler': True, 'sampler_seed': plan.sampler_seed,
                               'sampler_origin_global_step': plan.sampler_origin}
        else:
            rng, order, sampler_receipt = restore_sampler(payload, len(samples))
            # Restore after all model/optimizer construction and sampler checking.
            restore_rng(payload, rng)
        lineage['optimizer_restore'] = migration
        dump(out / 'resume_receipt.json', {**receipt, 'optimizer_restore': migration,
                                           'effective_retrieval_protocol': protocol,
                                           'retrieval_space_changed_at_stage_boundary': lineage['retrieval_space_changed_at_stage_boundary'],
                                           'sampler': sampler_receipt, 'initial_addons_bit_exact': True,
                                           'effective_model_settings': {key: settings[key] for key in
                                               ('model', 'writer_bundle', 'device', 'input_mode', 'seed',
                                                'score_mode', 'temperature', 'gate_policy', 'retrieval_space')},
                                           'first_global_update': plan.start+1, 'last_global_update': plan.end,
                                           'first_update_gate_warmup': gate_warmup(settings['gate_policy'],
                                               plan.start-plan.schedule_origin, plan.schedule_updates, plan.warmup_enabled),
                                           'first_update_retrieval': schedule(settings['retrieval'],
                                               plan.start-plan.schedule_origin, plan.schedule_updates)[0],
                                           'optimizer_parameter_names': group_names})
    else:
        rng = random.Random(plan.sampler_seed)
        order = list(range(len(samples))); rng.shuffle(order)
        initial_receipt = m1_initialization_receipt(pilot, optimizer, group_names, plan)
        lineage['initialization_receipt'] = initial_receipt
        dump(out / 'initialization_receipt.json', initial_receipt)
    del payload
    if baseline:
        from ..eval.baselines import full_context_baseline
        for split in ('validation', 'test'):
            dump(out / ('full_context_'+split+'.json'), full_context_baseline(pilot, splits[split]))
    torch.save(add_on_state(pilot), out / 'initial_addons.pt')
    if hasattr(pilot, 'writer_receipt'):
        dump(out / 'writer_initialization.json', pilot.writer_receipt)
    run_config['lineage'] = lineage
    dump(out / 'config.json', run_config)
    pilot.gate_warmup = False
    progress = []

    def limited(values):
        return values[:settings['eval_size']] if settings['eval_size'] else values

    def evaluate_to(name, values, condition='correct'):
        if not values:
            return None
        # Evaluation never advances the training sampler or any framework RNG.
        with preserved_rng(rng):
            result = evaluate(pilot, values, condition=condition, max_tokens=settings.get('max_tokens'))
        if condition == 'mismatch':
            result['teacher_forced_label_semantics'] = 'original_world_targets; free counterfactual metrics use changed facts'
        dump(out / (name+'.json'), result)
        print(json.dumps({'event': name, **_compact(result)}), flush=True)
        return result

    def train_pair(step):
        first = evaluate_to(f'train_fit_step{step:04}', samples)
        if generic:
            return {'step': step, 'original': _compact(first)}
        second = evaluate_to(f'train_counterfactual_aligned_step{step:04}', counterfactual_samples(samples))
        result = {'step': step, 'original': _compact(first), 'counterfactual_aligned': _compact(second),
                  'paired': paired_changes(first, second)}
        dump(out / f'train_pair_summary_step{step:04}.json', result)
        return result

    if not skipped:
        if plan.stage == 'fresh':
            evaluate_to('initial_validation', splits['validation'][:4])
        elif plan.stage == 'curriculum':
            evaluate_to('initial_expanded_train', samples)
        elif plan.stage == 'mixed':
            dump(out / 'validation_subset.json', [sample['id'] for sample in validation])
            evaluate_to('initial_validation', validation)
    start_time = time.time()
    previous_mode = None

    def save_checkpoint(path, completed):
        if package_source_hashes() != hashes:
            raise RuntimeError('package sources changed during training; refusing a misleading source manifest')
        saved = checkpoint_payload(pilot, optimizer, rng, order, completed, settings, group_names, lineage,
                                   sampler_step=completed-plan.sampler_origin,
                                   sampler_origin_global_step=plan.sampler_origin,
                                   sampler_seed=plan.sampler_seed)
        saved.update(schedule_origin_global_step=plan.schedule_origin,
                     schedule_total_updates=plan.schedule_updates, gate_warmup_enabled=plan.warmup_enabled)
        torch.save(saved, path)

    # The sole optimizer/update loop. Stage policies only choose initialization,
    # counters, schedules and evaluation destinations.
    for global_step in range(plan.start, plan.end):
        sampler_step = global_step - plan.sampler_origin
        sample = samples[sample_index(rng, order, sampler_step)]
        completed = global_step + 1
        local_completed = completed - plan.start
        schedule_step = global_step - plan.schedule_origin
        mode, alpha = schedule(settings['retrieval'], schedule_step, plan.schedule_updates)
        pilot.gate_warmup = gate_warmup(settings['gate_policy'], schedule_step,
                                       plan.schedule_updates, plan.warmup_enabled)
        interval_step = completed if plan.stage == 'continue' else local_completed
        boundary = bool(settings['eval_interval'] and interval_step % settings['eval_interval'] == 0)
        trace = (plan.stage == 'mixed' or (plan.stage == 'fresh' and
                 (global_step == plan.start or mode != previous_mode or completed == plan.end)) or
                 (plan.stage == 'continue' and (global_step == plan.start or boundary or completed == plan.end)))
        optimizer.zero_grad(set_to_none=True)
        loss, predictions, state = pilot.episode(sample, training=True, retrieval_mode=mode,
                                                 alpha=alpha, trace=trace, max_tokens=settings.get('max_tokens'))
        if not bool(torch.isfinite(loss)):
            raise RuntimeError('nonfinite reply CE')
        loss.backward()
        audit = gradient_report(pilot, grad_norm, completed)
        audit.update(mode=mode, alpha=alpha)
        if trace:
            dump(out / f'gradient_audit_step{completed:04}_{mode}.json', audit)
        norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0))
        optimizer.step()
        record = {'step': completed, 'local_step': local_completed, 'sampler_step': sampler_step+1,
                  'sample_id': sample['id'], 'loss': float(loss.detach()), 'mode': mode, 'alpha': alpha,
                  'loss_aggregation': loss_policy,
                  'gate_warmup': pilot.gate_warmup, 'ce_by_turn_type': dict(pilot.last_loss_breakdown),
                  'token_metrics': pilot.last_token_metrics, 'retrieval': pilot.last_retrieval_diagnostics,
                  'rows': len(state.delta), 'grad_norm': norm, 'module_grads': audit['module_grad_norms'],
                  **protocol,
                  'elapsed_seconds': time.time()-start_time,
                  'peak_cuda_gb': torch.cuda.max_memory_allocated(pilot.device)/1e9 if pilot.device.type == 'cuda' else 0.}
        if trace:
            record['gates'] = [{key: p[key] for key in ('turn_type', 'gate_probability', 'gate_hard',
                                                       'gate_executed', 'gate_reason') if key in p}
                               for p in predictions]
        if trace or local_completed % 5 == 0:
            record['memory'] = state.metadata()
        append_jsonl(out / 'train.jsonl', record)
        if trace or local_completed % 5 == 0:
            print(json.dumps({key: record[key] for key in ('step', 'sample_id', 'loss', 'mode', 'elapsed_seconds')}), flush=True)
        pilot.last_trace = []
        previous_mode = mode
        del loss, state, predictions
        if boundary:
            save_checkpoint(out / f'checkpoint_step{completed:04}.pt', completed)
            if not skipped:
                pilot.gate_warmup = False
                if plan.stage == 'mixed':
                    value = evaluate_to(f'validation_step{completed}', validation)
                    progress.append({'step': completed, **_compact(value)})
                else:
                    progress.append(train_pair(completed))
    pilot.gate_warmup = False
    save_checkpoint(out / 'final_addons.pt', plan.end)
    summary = {'stage': plan.stage, 'parent_global_step': plan.start, 'global_step': plan.end,
               **protocol,
               'updates': plan.end-plan.start, 'training_and_periodic_eval_seconds': time.time()-start_time,
               'periodic_evaluation': progress, 'evaluation_skipped': skipped}
    if not skipped:
        if plan.stage == 'mixed':
            # Mixed training never selects or evaluates the held-out test split.
            if not progress or progress[-1]['step'] != plan.end:
                value = evaluate_to(f'validation_step{plan.end}', validation)
                progress.append({'step': plan.end, **_compact(value)})
            for condition in conditions:
                if condition != 'correct':
                    value = evaluate_to('validation_'+condition, validation, condition)
                    summary['validation_'+condition] = _compact(value)
            summary['test_evaluation'] = 'not_run_by_training'
        else:
            if plan.stage == 'continue' and (not progress or progress[-1]['step'] != plan.end):
                progress.append(train_pair(plan.end))
            original = evaluate_to('train_fit', limited(samples))
            summary['train_fit'] = _compact(original)
            if plan.stage == 'curriculum' and not generic:
                changed = evaluate_to('train_counterfactual_aligned', counterfactual_samples(limited(samples)))
                summary['train_counterfactual_aligned'] = _compact(changed)
                summary['train_counterfactual_pairs'] = paired_changes(original, changed)
            for split in ('validation', 'test'):
                if splits[split]:
                    value = evaluate_to(split, limited(splits[split]))
                    summary[split] = _compact(value)
            names = {'zero': 'test_zero_historical_delta', 'mismatch': 'test_mismatched_world'}
            if splits['test']:
                for condition in conditions:
                    if condition != 'correct':
                        name = names.get(condition, 'test_'+condition)
                        value = evaluate_to(name, limited(splits['test']), condition)
                        summary[name] = _compact(value)
    dump(out / 'summary.json', summary)
    print(json.dumps({'event': 'complete', 'out': str(out), 'global_step': plan.end}), flush=True)
    return summary
