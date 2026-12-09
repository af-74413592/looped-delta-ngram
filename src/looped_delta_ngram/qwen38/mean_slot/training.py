"""Collective fixed-endpoint training, observation and durable continuation."""
from contextlib import contextmanager
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import tempfile
from uuid import uuid4

import torch
import torch.distributed as dist

from .checkpoint import (_content_sha256, _rng_state, _set_rng, _safe_copy,
                         restore_checkpoint, save_checkpoint)
from .data import TokenizedUpdateStream
from .runner import TrainingSession


def _json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode('utf8')


def _sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _read(path):
    return json.loads(Path(path).read_bytes())


def _publish(path, value, *, immutable=False, tensor=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(dir=path.parent, prefix='.' + path.name + '-', suffix='.tmp')
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, 'wb') as stream:
            if tensor:
                torch.save(value, stream)
            else:
                stream.write(_json(value) + b'\n')
            stream.flush()
            os.fsync(stream.fileno())
        if immutable:
            os.link(temporary, path)
        else:
            os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def training_config(config):
    value = dict(config)
    endpoint = value.get('planned_endpoint_updates')
    if type(endpoint) is not int or endpoint < 1:
        raise ValueError('planned_endpoint_updates must be an explicit positive integer')
    for optional in ('qa_trajectories_per_update', 'eval_batch_size'):
        if optional in value and (type(value[optional]) is not int or value[optional] < 1):
            raise ValueError(optional + ' must be a positive integer')
    value.setdefault('backward_mode', 'streaming')
    if value['backward_mode'] not in ('direct', 'adjoint', 'streaming'):
        raise ValueError('unsupported backward mode')
    default_query_batch = value.get('qa_trajectories_per_update', 1) if value['backward_mode'] == 'streaming' else 1
    for key, default in (('seed', 17), ('checkpoint_every', 1024), ('query_batch_size', default_query_batch)):
        value.setdefault(key, default)
        if type(value[key]) is not int or value[key] < 1:
            raise ValueError(key + ' must be a positive integer')
    if value['seed'] != 17 or value.get('arm', 'R') != 'R':
        raise ValueError('native training requires seed 17 and readout arm R')
    value['arm'] = 'R'
    every = value.setdefault('val_every', None)
    if every is not None and (type(every) is not int or every < 1):
        raise ValueError('val_every must be a positive integer or null')
    steps = value.get('val_steps', [])
    if isinstance(steps, str):
        if any(not item.strip().isdigit() for item in steps.split(',')):
            raise ValueError('val_steps must be comma-separated positive steps')
        steps = [int(item) for item in steps.split(',')]
    if not isinstance(steps, (list, tuple)) or any(type(step) is not int or not 1 <= step <= endpoint for step in steps):
        raise ValueError('val_steps must lie within the planned endpoint')
    value['val_steps'] = sorted(set(steps))
    for key, default in (('lr', 3e-4), ('weight_decay', .01), ('clip_norm', 1.)):
        value.setdefault(key, default)
        if type(value[key]) not in (int, float) or not math.isfinite(value[key]) or value[key] < 0:
            raise ValueError(key + ' must be a finite nonnegative number')
    if not value['lr'] or not value['clip_norm']:
        raise ValueError('learning rate and clip norm must be positive')
    value.pop('out', None)
    return json.loads(_json(value))


def validation_steps(config):
    endpoint = config['planned_endpoint_updates']
    steps = set(config['val_steps']) | {endpoint}
    if config['val_every'] is not None:
        steps.update(range(config['val_every'], endpoint + 1, config['val_every']))
    return sorted(steps)


def _peers(session, value):
    peers = [None] * dist.get_world_size(session.topology.owner_group)
    dist.all_gather_object(peers, value, group=session.topology.owner_group)
    return peers


def _collective(session, action):
    value, error = None, None
    try:
        value = action()
    except Exception as caught:
        error = type(caught).__name__ + ': ' + str(caught)
    errors = _peers(session, error)
    if any(error is not None for error in errors):
        raise RuntimeError('collective operation rejected: ' + repr(errors))
    return value


def _leader(session, action):
    result = _collective(session, lambda: action() if dist.get_rank() == 0 else None)
    packet = [result]
    dist.broadcast_object_list(packet, src=0, group=session.topology.owner_group)
    return packet[0]


@contextmanager
def observation_guard(session):
    """Keep all rank RNGs, modes, gradients, parameters and AdamW unchanged."""
    module, optimizer = session.module, session.optimizer
    rng = _rng_state(session.include_cuda_rng)
    modes = {name: child.training for name, child in module.named_modules()}
    before = _safe_copy(module.state_dict(), 'observation module')
    adam = _safe_copy(optimizer.state_dict(), 'observation optimizer')
    gradients = [(parameter.grad, None if parameter.grad is None else parameter.grad.detach().clone())
                 for parameter in module.parameters()]
    versions = {name: parameter._version for name, parameter in module.named_parameters()}
    module.eval()
    changed = False
    try:
        with torch.no_grad():
            yield
    finally:
        changed = (_content_sha256(dict(module.state_dict())) != _content_sha256(before)
                   or _content_sha256(optimizer.state_dict()) != _content_sha256(adam)
                   or versions != {name: p._version for name, p in module.named_parameters()})
        if changed:
            module.load_state_dict(before, strict=True)
            optimizer.load_state_dict(adam)
        for parameter, (gradient, snapshot) in zip(module.parameters(), gradients):
            if parameter.grad is not gradient or (gradient is not None and not torch.equal(gradient, snapshot)):
                changed = True
            parameter.grad = gradient
            if gradient is not None:
                gradient.copy_(snapshot)
        for name, child in module.named_modules():
            child.training = modes[name]
        _set_rng(rng, session.include_cuda_rng)
        if changed:
            raise RuntimeError('observation changed trainable state; original state was restored')


def _ledger():
    return dict(history_bytes=0, history_sha256=hashlib.sha256(b'').hexdigest(), observations=[])


def _append_history(out, step, peers, ledger):
    row = dict(completed_updates=step, ranks=peers)
    encoded = _json(row) + b'\n'
    with (out / 'train.jsonl').open('ab') as stream:
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())
    ledger['history_bytes'] += len(encoded)
    ledger['history_sha256'] = _sha(out / 'train.jsonl')
    return ledger


def _evidence(out, step, qa, raw):
    if (qa.get('primary_metric') != 'normalized_em_macro'
            or qa.get('selects_checkpoint') is not False or raw.get('selects_checkpoint') is not False):
        raise ValueError('observations must use fixed-endpoint normalized EM without selection')
    for key in ('normalized_em_macro', 'strict_macro', 'lenient_macro'):
        if type(qa.get(key)) not in (int, float) or not math.isfinite(qa[key]) or not 0 <= qa[key] <= 1:
            raise ValueError('invalid QA observation score')
    if qa.get('questions') != 320 or raw.get('episodes') != 24 or raw.get('target_tokens') != 24 * 1536:
        raise ValueError('observations require the complete QA and raw validation denominators')
    for key in ('raw_loss_sum', 'full_ce_nats_per_token'):
        if type(raw.get(key)) not in (int, float) or not math.isfinite(raw[key]) or raw[key] < 0:
            raise ValueError('invalid raw observation loss')
    if not math.isclose(raw['raw_loss_sum'] / raw['target_tokens'], raw['full_ce_nats_per_token'], rel_tol=1e-12):
        raise ValueError('raw observation loss denominator differs')
    files = {}
    for kind in ('validation', 'raw_validation'):
        folder = out / kind / f'step_{step:06d}'
        if not (folder / 'summary.json').is_file():
            raise ValueError('observation summary is missing')
        for path in sorted(folder.rglob('*')):
            if path.is_file():
                if path.is_symlink() or not path.resolve().is_relative_to(out):
                    raise ValueError('observation path escapes the run')
                files[path.relative_to(out).as_posix()] = dict(bytes=path.stat().st_size, sha256=_sha(path))
    return dict(step=step, primary_metric='normalized_em_macro', selects_checkpoint=False,
                raw_nll=raw['full_ce_nats_per_token'], raw_target_tokens=raw['target_tokens'],
                scores={key: qa[key] for key in ('normalized_em_macro', 'strict_macro', 'lenient_macro')}, files=files)


def _validate_ledger(out, ledger, cursor, config):
    if set(ledger) != {'history_bytes', 'history_sha256', 'observations'}:
        raise ValueError('invalid training ledger')
    offset = ledger['history_bytes']
    if type(offset) is not int or offset < 0:
        raise ValueError('invalid committed history offset')
    path = out / 'train.jsonl'
    raw = path.read_bytes() if path.exists() else b''
    prefix = raw[:offset]
    if len(prefix) != offset or hashlib.sha256(prefix).hexdigest() != ledger['history_sha256']:
        raise ValueError('committed training history hash differs')
    rows = [json.loads(line) for line in prefix.splitlines()]
    if (len(rows) != cursor or [row['completed_updates'] for row in rows] != list(range(1, cursor+1))
            or any(len(row['ranks']) != 4 for row in rows)
            or (prefix and not prefix.endswith(b'\n'))):
        raise ValueError('committed training history cursor differs')
    expected = [step for step in validation_steps(config) if step <= cursor]
    if [record['step'] for record in ledger['observations']] != expected:
        raise ValueError('observation history differs from the planned steps')
    for record in ledger['observations']:
        step = record['step']
        qa = _read(out / 'validation' / f'step_{step:06d}' / 'summary.json')
        raw_summary = _read(out / 'raw_validation' / f'step_{step:06d}' / 'summary.json')
        if _evidence(out, step, qa, raw_summary) != record:
            raise ValueError('committed validation evidence changed')


def _save(session, out, config, ledger):
    cursor = session.completed_updates
    name = 'initial.pt' if cursor == 0 else f'step_{cursor:06d}.pt'
    rank = dist.get_rank()
    shard = out / 'ranks' / f'rank_{rank}' / name
    _collective(session, lambda: save_checkpoint(shard, session.module, session.optimizer,
        boundary=session.boundary, manifest=session.manifest, data_cursor=session.stream.state_dict(),
        include_cuda_rng=session.include_cuda_rng, boundary_state=ledger))
    manifests = _peers(session, session.manifest)

    def publish():
        payloads = [torch.load(out / 'ranks' / f'rank_{owner}' / name, map_location='cpu', weights_only=True)
                    for owner in range(4)]
        for owner, payload in enumerate(payloads):
            if (payload['manifest'] != manifests[owner] or payload['completed_updates'] != cursor
                    or payload['boundary_state'] != ledger):
                raise ValueError('rank checkpoint publication differs')
        bundle = dict(schema='native_collective_training', completed_updates=cursor, config=config,
                      rank_payloads=payloads, ledger=ledger)
        bundle['payload_sha256'] = _content_sha256(bundle)
        _publish(out / name, bundle, immutable=True, tensor=True)
        _publish(out / 'latest.json', dict(checkpoint=name, completed_updates=cursor))
        return name
    return _leader(session, publish)


def _recover(out, ledger, cursor):
    recovery = out / 'recovery' / ('after-' + str(cursor) + '-' + uuid4().hex)
    def archive(path):
        source = path.resolve()
        destination = recovery / path.relative_to(out)
        if (not source.is_relative_to(out) or source == out
                or not destination.resolve().is_relative_to(out / 'recovery')):
            raise ValueError('recovery path escapes the run')
        destination.parent.mkdir(parents=True, exist_ok=True)
        source.replace(destination)
    log = out / 'train.jsonl'
    if log.exists() and log.stat().st_size > ledger['history_bytes']:
        content = log.read_bytes()
        recovery.mkdir(parents=True, exist_ok=True)
        (recovery / 'uncommitted-train.jsonl').write_bytes(content[ledger['history_bytes']:])
        descriptor, name = tempfile.mkstemp(dir=out, prefix='.history-', suffix='.tmp')
        with os.fdopen(descriptor, 'wb') as stream:
            stream.write(content[:ledger['history_bytes']])
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, log)
    for parent, pattern in ((out, 'step_*.pt'), (out/'validation', 'step_*'), (out/'raw_validation', 'step_*')):
        for path in parent.glob(pattern):
            suffix = path.stem.removeprefix('step_')
            if suffix.isdecimal() and int(suffix) > cursor:
                archive(path)
    for path in (out/'ranks').glob('rank_*/step_*.pt'):
        suffix = path.stem.removeprefix('step_')
        if suffix.isdecimal() and int(suffix) > cursor:
            archive(path)
    for name in ('final.pt', 'summary.json'):
        path = out / name
        if path.exists():
            try:
                value = torch.load(path, map_location='cpu', weights_only=True) if name.endswith('.pt') else _read(path)
                keep = value.get('completed_updates') == cursor and value.get('ledger') == ledger
            except Exception:
                keep = False
            if not keep:
                archive(path)
    for path in out.glob('.*.tmp'):
        archive(path)


def _restore(session, out, path, config):
    path = Path(path).resolve()
    if path.parent != out:
        raise ValueError('resume checkpoint must belong to its training run')
    def validate():
        bundle = torch.load(path, map_location='cpu', weights_only=True)
        if (bundle.get('schema') != 'native_collective_training' or bundle.get('config') != config
                or bundle.get('payload_sha256') != _content_sha256({k: v for k, v in bundle.items() if k != 'payload_sha256'})
                or len(bundle.get('rank_payloads', [])) != 4):
            raise ValueError('collective checkpoint identity or payload differs')
        cursor = bundle['completed_updates']
        if type(cursor) is not int or not 0 <= cursor <= config['planned_endpoint_updates']:
            raise ValueError('invalid collective checkpoint cursor')
        latest = out / 'latest.json'
        if latest.exists() and _read(latest)['completed_updates'] > cursor:
            raise ValueError('cannot resume behind the latest committed checkpoint')
        _validate_ledger(out, bundle['ledger'], cursor, config)
        local = bundle['rank_payloads'][dist.get_rank()]
        if (local['manifest'] != session.manifest or local['completed_updates'] != cursor
                or local['boundary_state'] != bundle['ledger']):
            raise ValueError('rank topology, contract or ledger differs')
        TokenizedUpdateStream.from_state_dict(session.stream.data, session.stream.recipe, local['data_cursor'])
        return bundle, local
    bundle, local = _collective(session, validate)
    cache = out / '.restore' / bundle['payload_sha256'] / f'rank_{dist.get_rank()}.pt'
    class ValidatedBoundary(Exception):
        pass
    def preflight():
        if cache.exists():
            if _content_sha256(torch.load(cache, map_location='cpu', weights_only=True)) != _content_sha256(local):
                raise ValueError('restore cache differs from the immutable collective checkpoint')
        else:
            _publish(cache, local, immutable=True, tensor=True)
        def boundary_validator(value):
            if value != bundle['ledger']:
                raise ValueError('rank checkpoint boundary ledger differs')
            raise ValidatedBoundary()
        # The native loader validates every tensor, optimizer slot and RNG
        # before this final pure callback. Stop before it applies any state,
        # then collectively approve all four ranks before the real restore.
        try:
            restore_checkpoint(cache, session.module, session.optimizer, expected_manifest=session.manifest,
                validate_cursor=lambda value: TokenizedUpdateStream.from_state_dict(
                    session.stream.data, session.stream.recipe, value),
                restore_cuda_rng=session.include_cuda_rng, validate_boundary_state=boundary_validator)
        except ValidatedBoundary:
            return
        raise RuntimeError('checkpoint validation did not reach its boundary')
    _collective(session, preflight)
    def restore():
        streams = []
        def cursor_validator(value):
            streams.append(TokenizedUpdateStream.from_state_dict(session.stream.data, session.stream.recipe, value))
        restore_checkpoint(cache, session.module, session.optimizer, expected_manifest=session.manifest,
            validate_cursor=cursor_validator, restore_cuda_rng=session.include_cuda_rng,
            validate_boundary_state=lambda value: value == bundle['ledger'])
        session.stream = streams[0]
    _collective(session, restore)
    _leader(session, lambda: _recover(out, bundle['ledger'], bundle['completed_updates']))
    return bundle['ledger']


@contextmanager
def _signals():
    request = {'stop': False}
    def handler(*_):
        request['stop'] = True
    previous = {sig: signal.signal(sig, handler) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        yield request
    finally:
        for sig, callback in previous.items():
            signal.signal(sig, callback)


def train_session(session, config, out, *, observe, resume=None, stop_after_step=None):
    """Execute an EP4 session with a real collective observation callback."""
    config = training_config(config)
    topology = session.topology.contract()
    if (not dist.is_initialized() or topology['world_size'] != 4 or topology['expert_parallel_size'] != 4
            or topology['owner_group_ranks'] != list(range(4))):
        raise ValueError('native collective training requires four expert/owner ranks')
    if any(peer != config for peer in _peers(session, config)):
        raise ValueError('ranks supplied different training configuration')
    endpoint = config['planned_endpoint_updates']
    if stop_after_step is not None and (type(stop_after_step) is not int or not 1 <= stop_after_step <= endpoint):
        raise ValueError('stop-after-step must lie within the explicit planned endpoint')
    if any(peer != (str(resume), stop_after_step) for peer in _peers(session, (str(resume), stop_after_step))):
        raise ValueError('ranks supplied different stopping or resume boundaries')
    out = Path(out).resolve()
    def prepare_output():
        out.mkdir(parents=True, exist_ok=True)
        if resume is None:
            if list(out.iterdir()):
                raise FileExistsError('fresh training requires an empty output directory')
            _publish(out/'config.json', config, immutable=True)
        elif _read(out/'config.json') != config:
            raise ValueError('saved training configuration differs')
    _leader(session, prepare_output)
    ledger = _ledger() if resume is None else _restore(session, out, resume, config)
    if stop_after_step is not None and stop_after_step <= session.completed_updates:
        raise ValueError('stop-after-step must exceed the restored cursor')
    last = (_save(session, out, config, ledger) if resume is None else
            ('initial.pt' if session.completed_updates == 0 else f'step_{session.completed_updates:06d}.pt'))
    planned = set(validation_steps(config))
    with _signals() as request:
        while session.completed_updates < endpoint:
            if any(_peers(session, request['stop'])):
                break
            summary = session.step()
            peers = _peers(session, asdict(summary))
            if any(item['completed_updates'] != session.completed_updates for item in peers):
                raise ValueError('rank training cursors differ')
            ledger = _leader(session, lambda: _append_history(out, session.completed_updates, peers, ledger))
            step = session.completed_updates
            if step in planned:
                def observation():
                    with observation_guard(session):
                        return observe(step, out/'validation'/f'step_{step:06d}', out/'raw_validation'/f'step_{step:06d}')
                qa, raw = _collective(session, observation)
                record = _leader(session, lambda: _evidence(out, step, qa, raw))
                ledger['observations'].append(record)
            stop = any(_peers(session, request['stop'])) or step == stop_after_step
            if step % config['checkpoint_every'] == 0 or step in planned or stop:
                last = _save(session, out, config, ledger)
            if stop:
                break
        cursor = session.completed_updates
        desired = 'initial.pt' if cursor == 0 else f'step_{cursor:06d}.pt'
        if last != desired:
            last = _save(session, out, config, ledger)
        def finalize():
            checkpoint = torch.load(out/last, map_location='cpu', weights_only=True)
            _publish(out/'final.pt', checkpoint, tensor=True)
            _publish(out/'latest.json', dict(checkpoint=last, completed_updates=cursor))
            result = dict(status='complete' if cursor == endpoint else 'interrupted', completed_updates=cursor,
                planned_endpoint_updates=endpoint, primary_metric='normalized_em_macro', checkpoint_policy='fixed_endpoint',
                evaluation_checkpoint='final.pt' if cursor == endpoint else None, ledger=ledger)
            _publish(out/'summary.json', result)
            return result
        return _leader(session, finalize)


def run_training(config, out, *, prepared=None, calibration=None, resume=None, stop_after_step=None):
    from .prepare import load_prepared, load_evaluation_records, load_raw_validation_records
    from .runtime import build_runtime
    from .evaluation import evaluate, raw_validation
    config = training_config(config)
    prepared = prepared or config['prepared']
    calibration = calibration or config['calibration']
    runtime_cfg = {**config, 'prepared': str(prepared)}
    with build_runtime(runtime_cfg, prepared=prepared, calibration=calibration) as runtime:
        rank = dist.get_rank()
        data = load_prepared(prepared, rank)
        if data.prepared['planned_endpoint_updates'] < config['planned_endpoint_updates']:
            raise ValueError('prepared endpoint is shorter than the frozen training configuration')
        qa_per_update = data.stream.recipe.qa_trajectories_per_update
        if 'qa_trajectories_per_update' in config and config['qa_trajectories_per_update'] != qa_per_update:
            raise ValueError('prepared qa_trajectories_per_update differs from the training configuration')
        eval_batch = config.get('eval_batch_size', qa_per_update)
        runtime.module.train()
        optimizer = torch.optim.AdamW([p for p in runtime.module.parameters() if p.requires_grad],
                                     lr=config['lr'], weight_decay=config['weight_decay'])
        manifest = dict(runtime=runtime.identity, prepared_sha256=_sha(Path(prepared)/'prepared.json'),
                        training_config=config, primary_metric='normalized_em_macro', checkpoint_policy='fixed_endpoint')
        session = TrainingSession(runtime.module, optimizer, data.stream, backend_factory=runtime.backend_factory,
            manifest=manifest, backward_mode=config['backward_mode'], query_batch_size=config['query_batch_size'],
            clip_norm=config['clip_norm'], include_cuda_rng=runtime.device.type == 'cuda',
            policy=runtime.policy, topology=runtime.topology)
        qa = load_evaluation_records(prepared, 'val')
        raw = load_raw_validation_records(prepared)
        def observe(step, qa_dir, raw_dir):
            return evaluate(runtime, qa, qa_dir, split='val', batch_size=eval_batch), raw_validation(runtime, raw, raw_dir)
        return train_session(session, config, out, observe=observe, resume=resume, stop_after_step=stop_after_step)


def load_evaluation_checkpoint(runtime, path, prepared, *, split='test', run=None):
    """Load committed add-ons; only explicit VAL admits an earlier run boundary."""
    from .checkpoint import _module_state, _parameters, _STATE_SCHEMA
    from .evaluation import collective_preflight
    approved = []
    def validate():
        if split not in ('val', 'test'):
            raise ValueError('checkpoint evaluation split must be val or test')
        supplied = Path(path)
        checkpoint = supplied.resolve()
        out = checkpoint.parent
        if supplied.is_symlink() or (run is not None and out != Path(run).resolve()):
            raise ValueError('evaluation checkpoint must belong to the same training run')
        bundle = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if (bundle.get('schema') != 'native_collective_training'
                or bundle.get('payload_sha256') != _content_sha256({k: v for k, v in bundle.items() if k != 'payload_sha256'})
                or len(bundle.get('rank_payloads', [])) != 4):
            raise ValueError('evaluation requires an intact collective checkpoint payload')
        config = training_config(bundle['config'])
        cursor, endpoint = bundle['completed_updates'], config['planned_endpoint_updates']
        if type(cursor) is not int or not 0 <= cursor <= endpoint:
            raise ValueError('evaluation checkpoint cursor is outside its planned endpoint')
        is_endpoint = cursor == endpoint
        if not is_endpoint and (split != 'val' or checkpoint.name == 'final.pt'):
            raise ValueError('fixed-endpoint evaluation requires the planned endpoint; earlier VAL needs an immutable step or initial checkpoint')
        name = 'initial.pt' if cursor == 0 else f'step_{cursor:06d}.pt'
        if checkpoint.name not in (name, 'final.pt'):
            raise ValueError('evaluation checkpoint is not a committed initial or numbered run boundary')
        if any((out/filename).is_symlink() for filename in ('config.json', 'latest.json', 'train.jsonl')):
            raise ValueError('evaluation run declarations and history must stay inside the same run')
        if bundle['config'] != config or _read(out/'config.json') != config:
            raise ValueError('evaluation checkpoint differs from its saved training run configuration')
        latest = _read(out/'latest.json')
        latest_cursor = latest.get('completed_updates')
        if (type(latest_cursor) is not int or not cursor <= latest_cursor <= endpoint
                or latest.get('checkpoint') != ('initial.pt' if latest_cursor == 0 else f'step_{latest_cursor:06d}.pt')
                or not (out/latest['checkpoint']).is_file() or (out/latest['checkpoint']).is_symlink()):
            raise ValueError('evaluation checkpoint is ahead of or differs from the committed run boundary')
        canonical = out/name
        if not canonical.is_file() or canonical.is_symlink():
            raise ValueError('evaluation checkpoint lacks its immutable same-run commit')
        if checkpoint != canonical:
            committed = torch.load(canonical, map_location='cpu', weights_only=True)
            if _content_sha256(committed) != _content_sha256(bundle):
                raise ValueError('evaluation final alias differs from its immutable same-run commit')
        _validate_ledger(out, bundle['ledger'], cursor, config)
        topology = runtime.topology.contract()
        if (not dist.is_initialized() or topology['world_size'] != 4 or topology['expert_parallel_size'] != 4
                or topology['owner_group_ranks'] != list(range(4))
                or topology['expert_group_ranks'] != list(range(4))):
            raise ValueError('evaluation checkpoint requires all four original expert and owner ranks')
        expected, signature = _module_state(runtime.module)
        parameters = _parameters(runtime.module)
        prepared_sha = _sha(Path(prepared)/'prepared.json')
        policy = json.loads(_json(asdict(runtime.policy)))
        for owner, payload in enumerate(bundle['rank_payloads']):
            manifest = payload['manifest']
            session = manifest['local_training_session']
            if (payload.get('schema') != _STATE_SCHEMA
                    or payload.get('payload_sha256') != _content_sha256({k: v for k, v in payload.items() if k != 'payload_sha256'})):
                raise ValueError('evaluation rank checkpoint payload integrity differs')
            if (payload['completed_updates'] != cursor or payload['boundary_state'] != bundle['ledger']
                    or manifest['runtime'] != runtime.identity or manifest['prepared_sha256'] != prepared_sha
                    or manifest['training_config'] != config or manifest['online_policy'] != policy
                    or manifest['checkpoint_policy'] != 'fixed_endpoint'
                    or manifest['primary_metric'] != 'normalized_em_macro'
                    or session['execution_topology'] != {**topology, 'global_rank': owner}
                    or session.get('mean_slot_method') != runtime.module.contract()):
                raise ValueError('evaluation runtime, prepared input, ledger or rank topology differs')
            actual = payload['module']
            if (payload['module_signature'] != signature or payload['parameters'] != parameters
                    or actual.keys() != expected.keys() or any(
                        not isinstance(actual[key], torch.Tensor) or actual[key].layout != torch.strided
                        or actual[key].shape != expected[key].shape or actual[key].dtype != expected[key].dtype
                        or not bool(torch.isfinite(actual[key]).all()) for key in expected)):
                raise ValueError('evaluation checkpoint add-on tensors differ')
        rank = dist.get_rank()
        payload = bundle['rank_payloads'][rank]
        shard = out/'ranks'/f'rank_{rank}'/name
        if (shard.is_symlink() or not shard.resolve().is_relative_to(out)
                or _content_sha256(torch.load(shard, map_location='cpu', weights_only=True)) != _content_sha256(payload)):
            raise ValueError('evaluation owner shard differs from its committed same-run payload')
        approved.append(payload['module'])
        return dict(completed_updates=cursor, planned_endpoint_updates=endpoint, is_planned_endpoint=is_endpoint,
                    checkpoint_sha256=_sha(checkpoint), checkpoint_name=checkpoint.name, run_directory=str(out),
                    evaluation_split=split, selects_checkpoint=False,
                    checkpoint_policy='fixed_endpoint', primary_metric='normalized_em_macro')
    receipt = collective_preflight(runtime, validate)
    runtime.module.load_state_dict(approved[0], strict=True)
    runtime.module.eval()
    return receipt
