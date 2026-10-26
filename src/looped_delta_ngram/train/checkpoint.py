"""Strict addon, optimizer, and historical checkpoint compatibility helpers."""
from __future__ import annotations

import ast
import copy
import hashlib
import json
from pathlib import Path

import torch

from ..utils.rng import capture_rng


REVISION = 'c1899de289a04d12100db370d81485cdf75e47ca'
FORMAT_VERSION = 2
# These identify original code, not the refactored package. Every recorded file
# is still checked against the run's own source_snapshot before using a profile.
LEGACY_PROFILES = {
    ('33fc5d771b90a3d8b3cb67b7e341e5376fdd633ca15781f5793332d53e9ba212',
     'bebde032b5c1ed035800b5ba33fcc24f816aecb180048380cd83191721f0310b'): 'p1_v1',
    ('8e431178068bfcea19f78d2765112039e3b005f01b33dc06048e2307492d769a',
     '7e59d56688cb70759183a4f63f2800ac70847dc0d5507a15b62f4b2e9e5b475d'): 'p1_v2',
}


def package_source_hashes():
    root = Path(__file__).resolve().parents[1]
    return {p.relative_to(root).as_posix(): sha256(p) for p in sorted(root.rglob('*.py'))}


def add_on_state(pilot):
    return {k: v.detach().cpu() for k, v in pilot.state_dict().items() if not k.startswith('base.')}


def retrieval_protocol(pilot):
    """Report the physical domain separately from sparse storage occupancy."""
    config = pilot.mem.config
    return {'retrieval_space': config.retrieval_space,
            'physical_candidate_count': config.num_heads * config.buckets,
            'candidate_count_policy': ('all_physical_rows' if config.retrieval_space == 'full_table'
                                       else 'registered_rows_only')}


def _validate_addons(addons, expected):
    if set(addons) != set(expected):
        raise ValueError(f'addon keys differ; missing={sorted(set(expected)-set(addons))}; '
                         f'unexpected={sorted(set(addons)-set(expected))}')
    for name, value in addons.items():
        target = expected[name]
        shape = tuple(target.shape) if isinstance(target, torch.Tensor) else tuple(target)
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != shape:
            raise ValueError('addon shape differs: '+name)
        dtype = target.dtype if isinstance(target, torch.Tensor) else torch.float32
        if value.dtype != dtype:
            raise ValueError('addon dtype differs: '+name)


def load_addons_strict(model, addons):
    expected = {name: value for name, value in model.state_dict().items() if not name.startswith('base.')}
    # Validate before loading, so a bad key/shape/dtype cannot partially mutate a model.
    _validate_addons(addons, expected)
    result = model.load_state_dict(addons, strict=False)
    if result.unexpected_keys or any(not name.startswith('base.') for name in result.missing_keys):
        raise ValueError(f'checkpoint addon load was incomplete: {result}')
    if any(not torch.equal(model.state_dict()[name].detach().cpu(), value.detach().cpu())
           for name, value in addons.items()):
        raise RuntimeError('loaded addon values differ from checkpoint')


def legacy_addon_shapes():
    writer = {'pool_score.weight': (1, 1024), 'head_embedding.weight': (2, 32),
              'target_head.0.weight': (128, 3104), 'target_head.0.bias': (128,),
              'target_head.2.weight': (1024, 128), 'target_head.2.bias': (1024,),
              'gate_head.0.weight': (128, 5153), 'gate_head.0.bias': (128,),
              'gate_head.2.weight': (1, 128), 'gate_head.2.bias': (1,)}
    shapes = {'mem._zero_row': (1024,)}
    for prefix in ('W1', 'W2', 'W3'):
        shapes.update({'mem.'+prefix+'.'+name: shape for name, shape in writer.items()})
    shapes.update({'mem.query_net.weight': (64, 1024), 'mem.key_head_embedding.weight': (2, 32),
                   'mem.key_net.0.weight': (64, 1056), 'mem.key_net.0.bias': (64,),
                   'mem.key_net.2.weight': (64, 64), 'mem.memory_gate.weight': (1, 1024),
                   'mem.memory_gate.bias': (1,), 'recall_projection.weight': (1024, 1024)})
    return shapes


def _safe_snapshot_path(root, name):
    target = (root / name).resolve()
    if not target.is_relative_to(root.resolve()):
        raise ValueError('source manifest path escapes snapshot: '+name)
    return target


def verify_legacy_sources(run_directory, config):
    recorded = config.get('source_sha256')
    if not isinstance(recorded, dict) or not {'runner.py', 'memory.py'} <= set(recorded):
        raise ValueError('historical source manifest is missing core files')
    snapshot = Path(run_directory) / 'source_snapshot'
    for name, expected in recorded.items():
        path = _safe_snapshot_path(snapshot, name)
        if not path.is_file() or sha256(path) != expected:
            raise ValueError('historical source snapshot hash mismatch: '+name)
    profile = LEGACY_PROFILES.get((recorded['runner.py'], recorded['memory.py']))
    if profile is None:
        raise ValueError('unrecognized historical core source; a new compatibility review is required')
    if profile == 'p1_v2' and recorded.get('provenance_diagnostics.py') != '10638edc698e778c787205c04ca5da7759b85790c5ea39e8af7a9d5c1c008e0e':
        raise ValueError('historical provenance source differs from the reviewed profile')
    tree = ast.parse((snapshot / 'runner.py').read_text(encoding='utf-8'))
    revisions = [ast.literal_eval(node.value) for node in tree.body
                 if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'REVISION'
                                                         for t in node.targets)]
    if revisions != [config.get('model_revision')]:
        raise ValueError('historical source and config model revisions disagree')
    return profile, dict(recorded)


def _optimizer_names_from_legacy(payload, args):
    names = [name for name in legacy_addon_shapes() if name != 'mem._zero_row']
    writers = [name for name in names if name.startswith(('mem.W1.', 'mem.W2.', 'mem.W3.'))]
    other = [name for name in names if name not in writers and
             (args['gate_policy'] == 'learned' or not name.startswith('mem.memory_gate.'))]
    groups = [writers, other]
    saved = payload['optimizer']
    if len(saved['param_groups']) != 2 or any(len(g['params']) != len(n) for g, n in zip(saved['param_groups'], groups)):
        raise ValueError('unnamed optimizer group sizes differ from historical profile')
    _validate_optimizer_layout(saved, groups, payload['addons'])
    return groups


def _validate_optimizer_layout(saved, names, addons):
    if len(saved['param_groups']) != len(names):
        raise ValueError('optimizer name groups differ')
    used_ids, used_names = set(), set()
    for group, group_names in zip(saved['param_groups'], names):
        if len(group['params']) != len(group_names):
            raise ValueError('optimizer parameter names do not match group sizes')
        for index, name in zip(group['params'], group_names):
            if index in used_ids or name in used_names or name not in addons:
                raise ValueError('duplicate or unknown optimizer parameter')
            used_ids.add(index); used_names.add(name)
            for key, value in saved['state'].get(index, {}).items():
                if key in ('exp_avg', 'exp_avg_sq', 'max_exp_avg_sq') and value.shape != addons[name].shape:
                    raise ValueError('optimizer state shape differs: '+name)
    if set(saved['state']) - used_ids:
        raise ValueError('optimizer state contains unknown parameter IDs')


def checkpoint_payload(pilot, optimizer, rng, order, step, args, group_names, lineage,
                       *, sampler_step=None, sampler_origin_global_step=None, sampler_seed=None):
    protocol = retrieval_protocol(pilot)
    if args.get('retrieval_space', protocol['retrieval_space']) != protocol['retrieval_space']:
        raise ValueError('checkpoint args disagree with actual model retrieval_space')
    args = {**args, 'retrieval_space': protocol['retrieval_space']}
    result = {'format_version': FORMAT_VERSION, 'model_revision': REVISION,
              'package_source_sha256': package_source_hashes(),
              **protocol,
              'addons': add_on_state(pilot), 'args': dict(args), 'step': step,
              'optimizer': optimizer.state_dict(), **capture_rng(rng),
              'sampler_order': list(order), 'optimizer_parameter_names': group_names,
              'lineage': dict(lineage)}
    for key, value in [('sampler_step', sampler_step), ('sampler_origin_global_step', sampler_origin_global_step),
                       ('sampler_seed', sampler_seed)]:
        if value is not None:
            result[key] = value
    return result


def load_checkpoint(path, *, model=None, expected_revision=REVISION, purpose='weights',
                    compatibility='auto'):
    """Return original tensors/payload plus an explicit compatibility receipt.

    Historical manifests are checked against historical snapshots, never against
    package files. New package checkpoints require the current package manifest.
    An accepted historical checkpoint proves origin and tensor/schema compatibility;
    it does not itself prove numerical execution parity between implementations.
    Raw initial-addon dictionaries support weights only, never training resume.
    """
    if purpose not in ('weights', 'resume') or compatibility not in ('auto', 'legacy_verified', 'package_strict'):
        raise ValueError('unknown checkpoint purpose or compatibility policy')
    path = Path(path).resolve()
    raw = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(raw, dict) or not raw:
        raise ValueError('checkpoint must be a nonempty dictionary')
    bare = all(isinstance(value, torch.Tensor) for value in raw.values())
    config_path = path.parent / 'config.json'
    config = json.loads(config_path.read_text(encoding='utf-8')) if config_path.exists() else {}
    payload = {'addons': raw, 'args': dict(config)} if bare else raw
    if not isinstance(payload.get('addons'), dict) or not isinstance(payload.get('args'), dict):
        raise ValueError('checkpoint addons/args are missing')
    packaged = (payload.get('format_version') == FORMAT_VERSION or
                (bare and config.get('format_version') == FORMAT_VERSION))
    chosen = ('package_strict' if packaged else 'legacy_verified') if compatibility == 'auto' else compatibility
    receipt = {'checkpoint': str(path), 'checkpoint_sha256': sha256(path), 'purpose': purpose,
               'compatibility': chosen, 'bare_addons': bare, 'addon_key_conversion': 'none',
               'execution_parity_claimed': False, 'current_package_source_sha256': package_source_hashes()}
    if chosen == 'package_strict':
        package_metadata = config if bare else payload
        if not packaged or package_metadata.get('package_source_sha256') != package_source_hashes():
            raise ValueError('package source manifest differs; exact package load refused')
        if config.get('package_source_sha256') is not None:
            if config['package_source_sha256'] != package_metadata['package_source_sha256']:
                raise ValueError('package checkpoint and run config source manifests disagree')
            snapshot = path.parent / 'package_source_snapshot'
            for name, expected_hash in config['package_source_sha256'].items():
                source_file = _safe_snapshot_path(snapshot, name)
                if not source_file.is_file() or sha256(source_file) != expected_hash:
                    raise ValueError('package source snapshot hash mismatch: '+name)
        revision = package_metadata.get('model_revision')
        if config.get('model_revision', revision) != revision:
            raise ValueError('package checkpoint and config model revisions disagree')
        receipt['source_origin'] = 'package_payload_manifest_matches_current_package'
        profile = 'package_v2'
    else:
        if packaged:
            raise ValueError('package checkpoint cannot be relabeled as historical source')
        if not config:
            raise ValueError('historical checkpoint requires adjacent config.json and source_snapshot')
        profile, verified = verify_legacy_sources(path.parent, config)
        receipt.update(source_origin='historical_run_source_snapshot', historical_source_sha256=verified,
                       parent_config_sha256=sha256(config_path))
        revision = config.get('model_revision')
    if revision != expected_revision:
        raise ValueError('backbone revision differs from expected revision')
    receipt.update(profile=profile, model_revision=revision)
    args = dict(payload['args'])
    defaults = {'dataset': 'random', 'score_mode': 'scaled_dot', 'temperature': 1.0,
                'gate_policy': 'learned', 'diagnostics': False} if profile == 'p1_v1' else {}
    # Both historical and earlier package checkpoints used registered rows. A
    # missing field must never inherit the new model constructor's full domain.
    defaults['retrieval_space'] = 'registered'
    applied = {key: value for key, value in defaults.items() if key not in args}
    args = {**defaults, **args}
    for key in ('input_mode', 'seed', 'gate_policy', 'score_mode', 'temperature', 'dataset', 'retrieval_space'):
        if key in config and key in args and config[key] != args[key]:
            raise ValueError('checkpoint args disagree with run config: '+key)
    if args.get('input_mode') not in ('recompose', 'hidden_feedback'):
        raise ValueError('unsupported input_mode')
    if args.get('gate_policy') not in ('learned', 'question_only', 'always_on'):
        raise ValueError('unsupported gate_policy')
    if args.get('score_mode') not in ('scaled_dot', 'cosine') or args.get('temperature', 0) <= 0:
        raise ValueError('unsupported retrieval score metadata')
    if args['retrieval_space'] not in ('full_table', 'registered'):
        raise ValueError('unsupported retrieval_space')
    if profile != 'package_v2' and args['retrieval_space'] != 'registered':
        raise ValueError('historical source supports registered retrieval_space only')
    if payload.get('retrieval_space', args['retrieval_space']) != args['retrieval_space']:
        raise ValueError('checkpoint retrieval_space disagrees with args')
    physical_count = payload.get('physical_candidate_count', 32768)
    if type(physical_count) is not int or physical_count < 1:
        raise ValueError('invalid physical_candidate_count')
    if config.get('physical_candidate_count', physical_count) != physical_count:
        raise ValueError('checkpoint physical_candidate_count disagrees with config')
    if model is not None and hasattr(getattr(model, 'mem', None), 'config'):
        actual_protocol = retrieval_protocol(model)
        if actual_protocol['retrieval_space'] != args['retrieval_space']:
            raise ValueError('model retrieval_space differs from checkpoint; reconstruct the saved protocol')
        if 'physical_candidate_count' in payload and actual_protocol['physical_candidate_count'] != physical_count:
            raise ValueError('model physical_candidate_count differs from checkpoint')
    receipt.update(effective_args=args, historical_defaults_applied=applied,
                   retrieval_space=args['retrieval_space'],
                   retrieval_space_origin='historical_registered_default' if 'retrieval_space' in applied else 'checkpoint_args',
                   physical_candidate_count=physical_count)
    expected = ({k: v for k, v in model.state_dict().items() if not k.startswith('base.')}
                if model is not None else legacy_addon_shapes())
    _validate_addons(payload['addons'], expected)
    receipt.update(addon_key_count=len(expected), addon_shapes_and_dtypes_verified=True)
    data_path = path.parent / 'data.json'
    declared_data = []
    for lineage in (payload.get('lineage', {}), config.get('continuation', {}),
                    config.get('curriculum', {}), config.get('lineage', {})):
        declared_data.extend(lineage[key] for key in ('data_sha256', 'new_data_sha256') if key in lineage)
    if data_path.exists():
        data_hash = sha256(data_path)
        if any(value != data_hash for value in declared_data):
            raise ValueError('run data differs from checkpoint lineage')
        receipt.update(data_sha256=data_hash, data_lineage_hash_present=bool(declared_data))
    elif declared_data:
        raise ValueError('lineage declares run data but data.json is missing')
    if 'optimizer' in payload:
        names = payload.get('optimizer_parameter_names')
        if names is None:
            if profile == 'package_v2':
                raise ValueError('package checkpoint must name optimizer parameters')
            names = _optimizer_names_from_legacy(payload, args)
            origin = 'reviewed_historical_writer_then_nonwriter_registration_order'
        else:
            _validate_optimizer_layout(payload['optimizer'], names, payload['addons'])
            origin = 'checkpoint_optimizer_parameter_names'
        receipt.update(optimizer_parameter_names=names, optimizer_names_origin=origin,
                       optimizer_parameter_count=sum(map(len, names)),
                       initialized_optimizer_state_count=len(payload['optimizer']['state']))
    missing = sorted({'step', 'optimizer', 'python_rng', 'torch_rng', 'cuda_rng'} - set(payload))
    receipt.update(resume_state_available=not missing, missing_resume_fields=missing,
                   global_python_rng_available='global_python_rng' in payload)
    if purpose == 'resume' and (bare or missing):
        raise ValueError('checkpoint lacks resume state: '+repr(missing))
    if not bare and (not isinstance(payload.get('step'), int) or payload['step'] < 0):
        raise ValueError('checkpoint global step is invalid')
    if model is not None:
        load_addons_strict(model, payload['addons'])
        receipt['addons_loaded_bit_exact'] = True
    return payload, receipt


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def optimizer_for(pilot, args):
    trainable = [p for p in pilot.parameters() if p.requires_grad]
    writers = [p for module in (pilot.mem.W1, pilot.mem.W2, pilot.mem.W3)
               for p in module.parameters() if p.requires_grad]
    writer_ids = {id(p) for p in writers}
    others = [p for p in trainable if id(p) not in writer_ids]
    optimizer = torch.optim.AdamW([{'params': writers, 'lr': args['writer_lr']},
                                  {'params': others, 'lr': args['lr']}], weight_decay=0.01)
    names = {id(parameter): name for name, parameter in pilot.named_parameters()}
    groups = [[names[id(parameter)] for parameter in group['params']] for group in optimizer.param_groups]
    return optimizer, trainable, groups

def restore_optimizer(optimizer, saved, parameter_names=None, saved_names=None):
    if len(optimizer.param_groups) != len(saved['param_groups']):
        raise ValueError('optimizer group count mismatch')
    for current, previous in zip(optimizer.param_groups, saved['param_groups']):
        if len(current['params']) != len(previous['params']):
            raise ValueError('optimizer group parameter count mismatch')
        if current['lr'] != previous['lr'] or current['weight_decay'] != previous['weight_decay']:
            raise ValueError('optimizer hyperparameters differ from parent run')
    if saved_names is not None and saved_names != parameter_names:
        raise ValueError('optimizer parameter-name order mismatch')
    optimizer.load_state_dict(saved)

def _optimizer_values_equal(first, second):
    if isinstance(first, torch.Tensor) or isinstance(second, torch.Tensor):
        return (isinstance(first, torch.Tensor) and isinstance(second, torch.Tensor)
                and first.dtype == second.dtype
                and torch.equal(first.detach().cpu(), second.detach().cpu()))
    if isinstance(first, dict) or isinstance(second, dict):
        return (isinstance(first, dict) and isinstance(second, dict) and first.keys() == second.keys()
                and all(_optimizer_values_equal(first[k], second[k]) for k in first))
    if isinstance(first, (list, tuple)) or isinstance(second, (list, tuple)):
        return (type(first) is type(second) and len(first) == len(second)
                and all(_optimizer_values_equal(a, b) for a, b in zip(first, second)))
    return type(first) is type(second) and first == second

def migrate_optimizer_for_unfrozen_gate(optimizer, saved, parameter_names, saved_names):
    """Restore named AdamW states; only newly trainable G may start fresh.

    The two original optimizer groups keep all their hyperparameters. Existing
    states are reindexed by name, because adding G shifts later parameter IDs.
    Newly unfrozen G has no AdamW state until its first actual gradient update.
    """
    current = optimizer.state_dict()
    if current['state']:
        raise ValueError('optimizer migration requires a fresh destination optimizer')
    if saved_names is None:
        raise ValueError('named parent optimizer parameters are required for safe migration')
    if not (len(current['param_groups']) == len(saved['param_groups']) == len(parameter_names) == len(saved_names) == 2):
        raise ValueError('expected the original writer/nonwriter optimizer groups')

    def named_layout(groups, names):
        layout, used_ids = {}, set()
        for group_index, (group, group_names) in enumerate(zip(groups, names)):
            if len(group['params']) != len(group_names):
                raise ValueError('optimizer parameter names do not match group sizes')
            for parameter_id, name in zip(group['params'], group_names):
                if name in layout or parameter_id in used_ids:
                    raise ValueError('duplicate optimizer parameter name or ID')
                layout[name] = (group_index, parameter_id)
                used_ids.add(parameter_id)
        return layout

    old_layout = named_layout(saved['param_groups'], saved_names)
    new_layout = named_layout(current['param_groups'], parameter_names)
    removed = set(old_layout) - set(new_layout)
    if removed:
        raise ValueError('existing optimizer parameters were removed: '+repr(sorted(removed)))
    added = set(new_layout) - set(old_layout)
    gate_names = {'mem.memory_gate.weight', 'mem.memory_gate.bias'}
    if added not in (set(), gate_names):
        raise ValueError('only both previously frozen G parameters may be added: '+repr(sorted(added)))
    if any(new_layout[name][0] != old_layout[name][0] for name in old_layout):
        raise ValueError('an existing parameter changed optimizer group')
    if any(new_layout[name][0] != 1 for name in added):
        raise ValueError('new gate parameters must use the existing nonwriter learning rate')
    known_old_ids = {parameter_id for _, parameter_id in old_layout.values()}
    if set(saved['state']) - known_old_ids:
        raise ValueError('parent optimizer contains state for unknown parameters')

    migrated = {'state': {}, 'param_groups': []}
    for old_group, new_group, names in zip(saved['param_groups'], current['param_groups'], parameter_names):
        group = copy.deepcopy(old_group)
        group['params'] = list(new_group['params'])
        if 'param_names' in group:
            group['param_names'] = list(names)
        migrated['param_groups'].append(group)
    for name, (_, old_id) in old_layout.items():
        if old_id in saved['state']:
            migrated['state'][new_layout[name][1]] = copy.deepcopy(saved['state'][old_id])
    optimizer.load_state_dict(migrated)

    restored = optimizer.state_dict()
    for name, (_, old_id) in old_layout.items():
        new_id = new_layout[name][1]
        if (old_id in saved['state']) != (new_id in restored['state']):
            raise RuntimeError('an existing parameter lost or gained AdamW state: '+name)
        if old_id in saved['state'] and not _optimizer_values_equal(saved['state'][old_id], restored['state'][new_id]):
            raise RuntimeError('existing AdamW state did not restore bit exactly: '+name)
    if any(new_layout[name][1] in restored['state'] for name in added):
        raise RuntimeError('new gate parameters must not receive fabricated historical state')
    inherited_options = []
    for before, after in zip(saved['param_groups'], restored['param_groups']):
        old_options = {k: v for k, v in before.items() if k not in ('params', 'param_names')}
        new_options = {k: v for k, v in after.items() if k not in ('params', 'param_names')}
        if not _optimizer_values_equal(old_options, new_options):
            raise RuntimeError('optimizer group hyperparameters changed during migration')
        inherited_options.append(old_options)
    return {
        'method': 'named_existing_state_restore_with_fresh_unfrozen_gate',
        'existing_parameter_count': len(old_layout), 'existing_state_count': len(saved['state']),
        'existing_parameters_without_state': [name for name, (_, old_id) in old_layout.items()
                                              if old_id not in saved['state']],
        'existing_states_bit_exact': True, 'group_hyperparameters_exactly_inherited': True,
        'parent_group_sizes': [len(g['params']) for g in saved['param_groups']],
        'new_group_sizes': [len(g['params']) for g in restored['param_groups']],
        'new_parameters': [name for names in parameter_names for name in names if name in added],
        'new_parameter_state': 'absent_until_first_gradient_update; AdamW will initialize step1',
        'inherited_group_hyperparameters': inherited_options,
    }
