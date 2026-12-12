"""Immutable native TRAIN calibration, corpus priors and optional DEV evidence."""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import random
import tempfile
import time

import numpy as np
import torch
import torch.distributed as dist

from .runtime import build_runtime, digest, identity_sha


PRIOR_BATCH_STEPS = 2048


def _rank():
    return dist.get_rank() if dist.is_initialized() else 0


def _peers(value):
    if not dist.is_initialized():
        return [value]
    result = [None] * dist.get_world_size()
    dist.all_gather_object(result, value)
    return result


def _leader(operation):
    """Publish rank-zero filesystem results or propagate its failure to peers."""
    packet = [None]
    if _rank() == 0:
        try:
            packet[0] = (True, operation())
        except BaseException as error:
            packet[0] = (False, f'{type(error).__name__}: {error}')
    if dist.is_initialized():
        dist.broadcast_object_list(packet, src=0)
    success, result = packet[0]
    if not success:
        raise RuntimeError(f'native calibration publication failed: {result}')
    return result


def _checked_local(operation):
    result, error = None, None
    try:
        result = operation()
    except Exception as caught:
        error = f'{type(caught).__name__}: {caught}'
    errors = _peers(error)
    if any(value is not None for value in errors):
        raise ValueError('native calibration input rejected across ranks: ' + repr(errors))
    return result


def _write_json(path, value):
    """Publish complete JSON bytes without exposing a partial artifact."""
    path = Path(path)
    descriptor, temporary = tempfile.mkstemp(prefix='.' + path.name + '-', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(descriptor, 'w', encoding='utf-8', newline='\n') as handle:
            json.dump(value, handle, sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False)
            handle.write('\n')
            handle.flush()
            os.fsync(handle.fileno())
        # Linking the completed same-filesystem temporary file is atomic and
        # retains the immutable publisher's refusal to overwrite a destination.
        os.link(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def calibration_settings(config):
    """Reusable TRAIN measurements, independent of all online policy choices."""
    names = ('cap_quantile', 'cap_epsilon_ratio', 'prior_alpha', 'prior_beta')
    missing = [name for name in names if name not in config]
    if missing:
        raise ValueError('explicit native calibration settings required: ' + ', '.join(missing))
    result = {name: config[name] for name in names}
    if any(type(value) not in (int, float) or not math.isfinite(value) for value in result.values()):
        raise ValueError('native calibration settings must be finite numbers')
    if not 0 <= result['cap_quantile'] <= 1 or result['cap_epsilon_ratio'] <= 0 or min(result['prior_alpha'], result['prior_beta']) < 0:
        raise ValueError('invalid native calibration quantile, cap ratio or smoothing')
    result['calibration_samples'] = config.get('calibration_samples', 256)
    if type(result['calibration_samples']) is not int or result['calibration_samples'] < 2:
        raise ValueError('calibration_samples must be an integer of at least two')
    if type(config.get('seed', 17)) is not int or config.get('seed', 17) != 17:
        raise ValueError('the native Mean-Slot recipe fixes seed=17')
    result['seed'] = 17
    return result


def online_settings(config):
    """Require explicit online scales only when an online module is bound."""
    result = {name: config.get(name) for name in ('budget', 'native_state_cap')}
    if any(type(value) not in (int, float) or not math.isfinite(value) or value <= 0 for value in result.values()):
        raise ValueError('explicit positive finite native online budget and native_state_cap required')
    result['accumulation'] = config.get('accumulation', 'float32')
    if result['accumulation'] not in ('float32', 'native'):
        raise ValueError('native online accumulation must be float32 or native')
    return result


def training_blocks(data):
    """Every prepared training occurrence; Raw includes only its twelve writes."""
    from .schedule import WriteBlock, make_raw_trajectory
    for item in data.qa:
        for block in item.source_blocks:
            yield block
    for item in data.raw:
        for operation in make_raw_trajectory(item.id, item.token_ids).operations:
            if isinstance(operation, WriteBlock):
                yield operation.token_ids


def select_calibration_blocks(data, count):
    """A seeded sample of distinct TRAIN block contents, all exactly 128 tokens."""
    unique = sorted(set(block for block in training_blocks(data) if len(block) == 128))
    if len(unique) < count:
        raise ValueError(f'need {count} distinct full TRAIN blocks; found {len(unique)}')
    selected = random.Random(17).sample(unique, count)
    return tuple(selected)


def _address_packet(ids, observation):
    # Only address metadata is transferred. Base vectors never enter a DF count.
    def copy(value):
        return value.detach().to(device='cpu').clone()
    return {'input_ids': copy(ids), **{name: copy(getattr(observation, name)) for name in ('native_ids', 'physical_rows', 'owner_ids', 'valid_mask', 'write_mask')}, 'native_dtype': observation.native_dtype, 'lookup_backend': observation.lookup_backend, 'mode': observation.mode}


def _cache_address(cache, block, packet):
    """Identical body contents must keep identical frozen address metadata."""
    previous = cache.get(block)
    if previous is not None:
        if previous.keys() != packet.keys() or any(
                not torch.equal(previous[key], value) if isinstance(value, torch.Tensor)
                else previous[key] != value for key, value in packet.items()):
            raise ValueError('native address metadata changed for identical TRAIN block contents')
    else:
        cache[block] = packet


def _reuse_prior_settings(path, sha256):
    if path is None and sha256 is None:
        return None
    if (not isinstance(path, (str, os.PathLike)) or not str(path)
            or not isinstance(sha256, str) or len(sha256) != 64
            or any(character not in '0123456789abcdef' for character in sha256)):
        raise ValueError('native prior reuse requires a path and explicit lowercase SHA256')
    return Path(path).resolve(), sha256


def _publish_reused_prior(source, output, contract, sha256):
    """Verify an externally pinned prior and publish only its five hardlinks."""
    from .array_priors import ArrayPriorArtifact
    started = time.perf_counter()
    destination = Path(output) / 'priors'
    if destination.exists() or destination.is_symlink():
        raise FileExistsError('native reused prior destination already exists')
    artifact = ArrayPriorArtifact.load(source, expected_contract=contract,
        expected_artifact_sha256=sha256)
    try:
        info = {'contract': contract.state_dict(), 'sha256': artifact.sha256,
                'block_count': artifact.block_count, 'statistics': dict(artifact.statistics)}
    finally:
        artifact.close()
    verified = time.perf_counter()
    names = ('native.rows.i64', 'native.df.u64', 'unigram.rows.i64',
             'unigram.df.u64', 'manifest.json')
    Path(output).mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix='.native-prior-reuse-', dir=output))
    try:
        for name in names:
            os.link(source / name, staging / name)
        staged = ArrayPriorArtifact.load(staging, expected_contract=contract,
            expected_artifact_sha256=sha256)
        staged.close()
        # Refuse even an empty existing destination. On publication failure an
        # incomplete new destination is deliberately retained for inspection.
        destination.mkdir(exist_ok=False)
        for name in names:
            os.link(staging / name, destination / name)
    finally:
        # Cleanup is confined to this invocation's private staging directory.
        for name in names:
            (staging / name).unlink(missing_ok=True)
        staging.rmdir()
    return {'prior': info, 'reuse_source': str(source), 'expected_sha256': sha256,
            'checks': {'external_contract_matched': True, 'all_array_sha256_verified': True,
                       'all_array_contents_validated': True, 'staged_artifact_verified': True,
                       'five_files_hardlinked': True},
            'phase_seconds': {'source_validation': verified - started,
                              'staging_validation_and_publication': time.perf_counter() - verified}}


def _reuse_progress(output, value):
    """Replace a disposable progress snapshot inside the new calibration output."""
    path = Path(output) / 'prior_reuse_progress.json'
    descriptor, temporary = tempfile.mkstemp(prefix='.prior-reuse-progress-', dir=output)
    try:
        with os.fdopen(descriptor, 'w', encoding='utf8', newline='\n') as handle:
            json.dump(value, handle, sort_keys=True, allow_nan=False)
            handle.write('\n')
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def build_corpus_prior(runtime, prepared, output, settings, *, address_cache=None,
                       reuse_prior=None, reuse_prior_sha256=None):
    from .pressure import load_training_data
    from .array_priors import ExternalBlockFrequencyBuilder
    from .native_capture import NativeBaseObservation
    from .priors import PriorContract, _validated_included_lanes
    from .framing import source_framing
    reuse = None
    def local_blocks():
        nonlocal reuse
        reuse = _reuse_prior_settings(reuse_prior, reuse_prior_sha256)
        if address_cache is not None and (type(address_cache) is not dict or address_cache):
            raise ValueError('native prior address output cache must be an empty dictionary')
        result = tuple(tuple(block) for block in training_blocks(load_training_data(prepared, _rank())))
        if not result:
            raise ValueError('native prior corpus has no TRAIN blocks')
        return result
    blocks = _checked_local(local_blocks)
    counts = _peers(len(blocks))
    framing, layout = source_framing(runtime.tokenizer), runtime.adapter.layout
    contract = PriorContract(model_sha256=identity_sha(runtime.identity['model']), tokenizer_sha256=runtime.identity['model']['tokenizer_sha256'], corpus_sha256=digest(Path(prepared) / 'prepared.json'), framing_sha256=framing.sha256, address_layout_sha256=identity_sha(asdict(layout)), write_mask_sha256=framing.write_mask_sha256, block_size=128, tail_policy='include', empty_policy='reject', native_capacity=layout.row_capacity, head_offsets=layout.head_offsets, head_vocab_sizes=layout.head_vocab_sizes, vocab_size=runtime.binding.language_model.config.padded_vocab_size, padding_token_id=None, alpha=settings['prior_alpha'], beta=settings['prior_beta'])
    reused, replay_statistics, replay_block_count = None, None, 0
    if reuse is not None:
        def publish_reuse():
            result = _publish_reused_prior(reuse[0], output, contract, reuse[1])
            if result['prior']['block_count'] != sum(counts):
                raise ValueError('reused native prior TRAIN block count differs')
            _reuse_progress(output, {'phase': 'first_full_forward_verification',
                'completed_occurrences': 0, 'total_occurrences': sum(counts),
                'prior_sha256': reuse[1], 'phase_seconds': result['phase_seconds']})
            return result
        reused = _leader(publish_reuse)
        replay_statistics = dict.fromkeys(reused['prior']['statistics'], 0)
    replay_started = time.perf_counter()
    # Before the fast token-only path, prove its actual native IDs/T0 match a
    # complete clean backbone source forward on every rank.
    def first_address():
        _, full, _ = runtime.capture_source(blocks[0], attention=False)
        ids, address = runtime.capture_addresses(blocks[0])
        for field in ('native_ids', 'physical_rows', 'base_rows', 'valid_mask', 'write_mask'):
            if not torch.equal(getattr(full.base, field), getattr(address, field)):
                raise ValueError('native PLE address observation differs from the full backbone')
        return _address_packet(ids, address)
    local_cache = {blocks[0]: _checked_local(first_address)}
    builder = ExternalBlockFrequencyBuilder(contract, Path(output) / 'workspace') if _rank() == 0 and reused is None else None
    try:
        for begin in range(0, max(counts), PRIOR_BATCH_STEPS):
            end = min(begin + PRIOR_BATCH_STEPS, max(counts))
            local, error = [], None
            try:
                for number in range(begin, end):
                    if number >= len(blocks):
                        local.append(None)
                        continue
                    block = blocks[number]
                    if block not in local_cache:
                        ids, observed = runtime.capture_addresses(block)
                        local_cache[block] = _address_packet(ids, observed)
                    local.append((block, local_cache[block]))
            except Exception as caught:
                error = f'{type(caught).__name__}: {caught}'
            packets = _peers({'error': error, 'blocks': local})

            def accept():
                nonlocal replay_block_count
                errors = [value['error'] for value in packets]
                if any(value is not None for value in errors):
                    raise ValueError('native address batch rejected across ranks: ' + repr(errors))
                if any(len(value['blocks']) != end - begin for value in packets):
                    raise ValueError('native address batch step count differs across ranks')
                # Preserve the scalar reference's exact step-major, rank-major
                # observation order; batching changes transport only.
                for offset in range(end - begin):
                    for rank, values in enumerate(packets):
                        item = values['blocks'][offset]
                        if (item is None) != (begin + offset >= counts[rank]):
                            raise ValueError('native address batch real-block mask differs')
                        if item is None:
                            continue
                        block, packet = item
                        if address_cache is not None:
                            _cache_address(address_cache, block, packet)
                        tokens = packet['input_ids']
                        metadata = {key: value for key, value in packet.items() if key != 'input_ids'}
                        # The DF builder validates addresses/masks only; no base
                        # vector is used for a numerical or writer operation.
                        observation = NativeBaseObservation(base_rows=torch.empty(0), **metadata)
                        if reused is None:
                            builder.observe(observation, tokens, contract_sha256=contract.sha256, real_lanes=torch.ones(1, dtype=torch.bool))
                        else:
                            included, statistics = _validated_included_lanes(contract, observation, tokens,
                                contract_sha256=contract.sha256, real_lanes=torch.ones(1, dtype=torch.bool))
                            replay_block_count += int(included.sum())
                            for name, value in statistics.items():
                                replay_statistics[name] += value
                if reused is not None:
                    _reuse_progress(output, {'phase': 'address_replay', 'completed_steps': end,
                        'total_steps': max(counts), 'completed_occurrences': replay_block_count,
                        'total_occurrences': sum(counts), 'elapsed_seconds': time.perf_counter() - replay_started,
                        'cached_unique_bodies_rank0': len(address_cache) if address_cache is not None else None,
                        'prior_sha256': reused['prior']['sha256'], 'df_observations': 0})
            _leader(accept)
        unique_counts = _peers(len(local_cache)) if reused is not None else None
        def finish():
            if reused is not None:
                info = reused['prior']
                if replay_block_count != info['block_count'] or replay_statistics != info['statistics']:
                    raise ValueError('reused native prior TRAIN replay statistics differ')
                receipt = {**reused, 'schema': 'qwen38_native_prior_reuse', 'status': 'complete',
                    'rank_block_counts': counts, 'rank_unique_body_counts': unique_counts,
                    'checks': {**reused['checks'], 'first_full_forward_five_fields_verified_per_rank': True,
                               'all_replayed_address_packets_validated': True,
                               'replayed_block_count_and_statistics_match': True},
                    'phase_seconds': {**reused['phase_seconds'],
                                      'address_replay_and_first_full_forward': time.perf_counter() - replay_started},
                    'df_builder_created': False, 'df_observations': 0,
                    'batch_steps': PRIOR_BATCH_STEPS, 'order': 'step-major then rank-major'}
                _write_json(Path(output) / 'prior_reuse_receipt.json', receipt)
                _reuse_progress(output, {'phase': 'complete', 'completed_occurrences': replay_block_count,
                    'total_occurrences': sum(counts), 'prior_sha256': info['sha256'],
                    'phase_seconds': receipt['phase_seconds'], 'df_observations': 0})
                return {**info, 'rank_block_counts': counts,
                    'address_path': 'actual native PLE, verified against complete source forward; no replacement hash'}
            artifact = builder.finish(Path(output) / 'priors')
            try:
                return {'contract': contract.state_dict(), 'sha256': artifact.sha256, 'block_count': artifact.block_count, 'statistics': dict(artifact.statistics), 'rank_block_counts': counts, 'address_path': 'actual native PLE, verified against complete source forward; no replacement hash'}
            finally:
                artifact.close()
        return _leader(finish)
    finally:
        if builder is not None:
            builder.close()


@torch.no_grad()
def calibrate_features_and_caps(runtime, blocks, settings, *, native_t0_norms=None):
    from .framing import source_framing
    from .pooling import calibrate_bidirectional_two_pass
    prefix = source_framing(runtime.tokenizer).prefix_ids
    norms, calls = [], 0
    active = {'record': False}

    def before_ple(module, args, kwargs):
        if not active['record']:
            return
        hidden = args[0] if args else kwargs.get('hidden_states')
        expected = (len(prefix) + 128, 1, 10240)
        if not isinstance(hidden, torch.Tensor) or tuple(hidden.shape) != expected:
            raise ValueError('native PLE entry must expose complete [T,1,10240] residual streams')
        values = hidden[len(prefix):, 0].detach().float().reshape(128, 4, 2560).norm(dim=-1)
        if not bool(torch.isfinite(values).all()):
            raise ValueError('native PLE entry norms are nonfinite')
        norms.append(values.cpu())

    handle = runtime.binding.ple_module.register_forward_pre_hook(before_ple, with_kwargs=True)
    try:
        def sample(index):
            nonlocal calls
            active['record'] = calls < len(blocks)
            calls += 1
            _, observed, attention = runtime.capture_source(blocks[index])
            if active['record'] and native_t0_norms is not None:
                base = observed.base
                values = base.base_rows[base.valid_mask & base.write_mask].detach().float()
                if tuple(values.shape) != (128, 16, 160) or not bool(torch.isfinite(values).all()):
                    raise ValueError('native base-norm measurement requires full finite TRAIN body rows')
                native_t0_norms.append(values.norm(dim=-1).cpu())
            return attention
        baseline, forward, backward, statistics = calibrate_bidirectional_two_pass(sample, tuple(range(len(blocks))), prefix_length=len(prefix))
    finally:
        handle.remove()
    if len(norms) != len(blocks):
        raise ValueError('cap calibration missed a native PLE entry')
    values = torch.cat(norms).flatten()
    cap = float(torch.quantile(values.double(), settings['cap_quantile'], interpolation='linear'))
    if not math.isfinite(cap) or cap <= 0:
        raise ValueError('native calibrated cap must be finite and positive')
    if statistics['two_pass_attention_bitexact'] is not True:
        raise ValueError('native attention calibration changed between its two passes')
    contract = {'schema': 'qwen38_native_pool_and_cap', 'capture_identity_sha256': runtime.capture.contract.identity_sha256, 'model_identity_sha256': identity_sha(runtime.identity['model']), 'training_blocks_sha256': identity_sha(blocks), 'training_blocks': len(blocks), 'prefix_ids': list(prefix), 'baseline_sha256': identity_sha(baseline.tolist()), 'statistics': statistics, 'caps': {'c_max': cap, 'epsilon': settings['cap_epsilon_ratio'] * cap, 'quantile': settings['cap_quantile'], 'epsilon_ratio': settings['cap_epsilon_ratio'], 'positions': int(values.numel()), 'rule': 'linear quantile of L2 norms of actual PLE entry residual streams at TRAIN body positions', 'target_cap': 'min(c_max, epsilon / frozen corpus unigram block probability); zero frequency uses c_max', 'engineering_rule': True}, 'settings': settings}
    return {'baseline': baseline, 'kappa_forward_init': forward, 'kappa_backward_init': backward, 'contract': contract, 'contract_sha256': identity_sha(contract)}


class CalibratedCaps:
    def __init__(self, prior, caps):
        self.prior, self.c_max, self.epsilon = prior, float(caps['c_max']), float(caps['epsilon'])
        if not math.isfinite(self.c_max) or self.c_max <= 0 or not math.isfinite(self.epsilon) or self.epsilon <= 0:
            raise ValueError('native target caps must be positive and finite')

    def __call__(self, source):
        ids = source.frame.input_ids[source.frame.write_mask]
        probabilities = self.prior.lookup_batch('unigram', ids.detach().cpu().numpy())
        probability = torch.as_tensor(np.asarray(probabilities).copy(), dtype=torch.float64, device=ids.device)
        cap = torch.minimum(torch.full_like(probability, self.c_max), torch.where(probability > 0, self.epsilon / probability, torch.full_like(probability, self.c_max)))
        return {'native_caps': None, 'unigram_caps': cap.float()}


def _bind_payload(runtime, settings, policy_settings, prior_info, payload, root, *, expected_corpus_sha256=None):
    from .array_priors import ArrayPriorArtifact
    from .priors import PriorContract
    from .source_features import SourceFeatures
    from .model import MeanSlotAddons
    from .online import OnlinePolicy, BudgetPopulation
    from .state import StateCapConfig, StateCapPolicy
    from .framing import source_framing
    if payload['contract_sha256'] != identity_sha(payload['contract']) or payload['contract']['baseline_sha256'] != identity_sha(payload['baseline'].tolist()):
        raise ValueError('native calibration baseline or contract identity differs')
    if payload['contract']['capture_identity_sha256'] != runtime.capture.contract.identity_sha256 or payload['contract']['model_identity_sha256'] != identity_sha(runtime.identity['model']):
        raise ValueError('native calibration model or attention capture differs')
    contract = payload['contract']
    caps, statistics = contract['caps'], contract['statistics']
    if contract['settings'] != settings or contract['prefix_ids'] != list(source_framing(runtime.tokenizer).prefix_ids):
        raise ValueError('native pool calibration settings or source prefix differs')
    if caps['quantile'] != settings['cap_quantile'] or caps['epsilon_ratio'] != settings['cap_epsilon_ratio'] or caps['epsilon'] != caps['c_max'] * settings['cap_epsilon_ratio']:
        raise ValueError('native unigram cap rule differs from its explicit settings')
    if tuple(payload['baseline'].shape) != (len(contract['prefix_ids']) + 128,) * 2 or statistics['two_pass_attention_bitexact'] is not True:
        raise ValueError('native pooling baseline geometry or two-pass evidence differs')
    for direction in ('forward', 'backward'):
        key = f'kappa_{direction}_init'
        if payload[key] != statistics[key] or payload[key] != statistics['positive_excess_sum_fp64'] / statistics['pair_count']:
            raise ValueError('native pooling coefficient differs from its all-pair calibration')
    prior_contract = PriorContract.from_state_dict(prior_info['contract'])
    corpus_expected = runtime.identity.get('prepared_sha256') if expected_corpus_sha256 is None else expected_corpus_sha256
    if (prior_contract.model_sha256 != identity_sha(runtime.identity['model'])
            or prior_contract.tokenizer_sha256 != runtime.identity['model']['tokenizer_sha256']
            or (corpus_expected is not None and prior_contract.corpus_sha256 != corpus_expected)):
        raise ValueError('native corpus prior model, tokenizer or TRAIN manifest differs')
    prior = ArrayPriorArtifact.load(Path(root) / 'priors', expected_contract=prior_contract, expected_artifact_sha256=prior_info['sha256'])
    try:
        features = SourceFeatures(payload['baseline'].to(runtime.device), payload['kappa_forward_init'], payload['kappa_backward_init'], calibration_identity_sha256=payload['contract_sha256'], capture_identity_sha256=runtime.capture.contract.identity_sha256)
        module = MeanSlotAddons(features, vocab_size=prior.contract.vocab_size, accumulation=policy_settings['accumulation'], seed=17).to(device=runtime.device, dtype=torch.float32)
        if sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad) != 8626501:
            raise ValueError('native Mean-Slot trainable parameter count differs')
        runtime.module, runtime.priors = module, prior
        runtime.policy = OnlinePolicy(prior.sha256, (BudgetPopulation('shared', ('native', 'unigram'), policy_settings['budget']),), state_caps=StateCapPolicy(native=StateCapConfig('native_relative', policy_settings['native_state_cap'])), readout='mean_slot')
        runtime.caps_provider = CalibratedCaps(prior, payload['contract']['caps'])
        runtime.identity = {**runtime.identity, 'online_policy': policy_settings,
                            'online_policy_sha256': identity_sha(policy_settings)}
    except BaseException:
        prior.close()
        raise


def _compatible_runtime_identity(active, recorded, *, allow_reuse):
    if not allow_reuse:
        return active == recorded
    if not isinstance(active, dict) or not isinstance(recorded, dict):
        return False
    ignored = {'prepared_sha256', 'sources'}
    if (active.keys() - {'prepared_sha256'}) != (recorded.keys() - {'prepared_sha256'}):
        return False
    if any(active[key] != recorded[key] for key in (active.keys() - ignored)):
        return False
    if 'sources' in active:
        left, right = active.get('sources'), recorded.get('sources')
        if not isinstance(left, dict) or not isinstance(right, dict) or left.keys() != right.keys():
            return False
        # PLE lookup and attention capture define calibration values and must stay exact;
        # binding/runtime dispatch wrappers may advance for multi-lane execution.
        if any(left[key] != right[key] for key in left if key not in ('binding', 'runtime')):
            return False
    return True


def _verify_reused_prepared_corpus(runtime, config, manifest):
    cal_sha = manifest['runtime'].get('prepared_sha256')
    act_sha = runtime.identity.get('prepared_sha256')
    if cal_sha == act_sha:
        return {'corpus_verified': 'exact_prepared_sha256'}
    if not isinstance(cal_sha, str) or len(cal_sha) != 64 or not isinstance(act_sha, str) or len(act_sha) != 64:
        raise ValueError('calibration reuse requires explicit 64-hex prepared SHA256 identities')
    active_dir = config.get('prepared')
    cal_dir = config.get('calibration_prepared')
    if not active_dir or not cal_dir:
        raise ValueError('reusing calibration across reseated prepared data requires prepared and calibration_prepared')
    from .prepare import _read, read_prepared
    cal_root, act_root = Path(cal_dir).resolve(), Path(active_dir).resolve()
    cal_manifest = read_prepared(cal_root)
    act_manifest = read_prepared(act_root)
    if digest(cal_root / 'prepared.json') != cal_sha or digest(act_root / 'prepared.json') != act_sha:
        raise ValueError('supplied prepared or calibration_prepared directory differs from the bound SHA256')
    for field in ('arm', 'seed', 'eos_token_id', 'tokenizer', 'frozen_inputs', 'raw', 'protected_groups', 'isolation'):
        if cal_manifest.get(field) != act_manifest.get(field):
            raise ValueError(f'calibration reuse rejected: prepared {field} differs from the calibrated corpus')
    rank_files = {f'rank_{rank}.json.gz' for rank in range(4)}
    cal_holdouts = {k: v for k, v in cal_manifest['files'].items() if k not in rank_files}
    act_holdouts = {k: v for k, v in act_manifest['files'].items() if k not in rank_files}
    if cal_holdouts != act_holdouts:
        raise ValueError('calibration reuse rejected: validation, test or drift holdout artifacts differ')
    cal_qa_meta, act_qa_meta = cal_manifest.get('qa'), act_manifest.get('qa')
    if not isinstance(cal_qa_meta, dict) or not isinstance(act_qa_meta, dict):
        raise ValueError('calibration reuse requires complete QA seating metadata in both prepared manifests')
    for field in ('seed', 'window_steps', 'original_questions', 'original_family_counts'):
        if cal_qa_meta.get(field) != act_qa_meta.get(field):
            raise ValueError(f'calibration reuse rejected: QA course {field} differs')
    cal_buckets, act_buckets = cal_qa_meta.get('buckets'), act_qa_meta.get('buckets')
    if not isinstance(cal_buckets, dict) or not isinstance(act_buckets, dict) or cal_buckets.keys() != act_buckets.keys():
        raise ValueError('calibration reuse rejected: QA source-length bucket definitions differ')
    for key in cal_buckets:
        if cal_buckets[key].get('input_questions') != act_buckets[key].get('input_questions'):
            raise ValueError('calibration reuse rejected: QA bucket input question counts differ')
    cal_qa, act_qa = {}, {}
    for rank in range(4):
        name = f'rank_{rank}.json.gz'
        cal_rank = _read(cal_root / name)
        act_rank = _read(act_root / name)
        if cal_rank.get('raw') != act_rank.get('raw'):
            raise ValueError('calibration reuse rejected: prepared Raw training fragments differ')
        for target, rows in ((cal_qa, cal_rank.get('qa', [])), (act_qa, act_rank.get('qa', []))):
            for row in rows:
                qid = row.get('id')
                if not isinstance(qid, str) or qid in target:
                    raise ValueError('invalid or duplicate QA identifier in prepared rank data')
                target[qid] = row
    cal_dropped = {qid for bucket in cal_buckets.values() for qid in bucket.get('dropped_ids', [])}
    act_dropped = {qid for bucket in act_buckets.values() for qid in bucket.get('dropped_ids', [])}
    if (set(cal_qa) & cal_dropped) or (set(act_qa) & act_dropped):
        raise ValueError('prepared QA manifest lists a retained question as dropped')
    if (set(cal_qa) | cal_dropped) != (set(act_qa) | act_dropped):
        raise ValueError('calibration reuse rejected: underlying QA question universe differs')
    if len(cal_qa) + len(cal_dropped) != cal_qa_meta.get('original_questions'):
        raise ValueError('calibration reuse rejected: QA retained plus dropped count differs from original_questions')
    if not (set(act_qa) <= set(cal_qa)):
        raise ValueError('calibration reuse rejected: active prepared data retains questions absent from calibration')
    for qid, row in act_qa.items():
        if cal_qa[qid] != row:
            raise ValueError('calibration reuse rejected: tokenized QA record content differs')
    return {
        'corpus_verified': 'same_frozen_course_reseated_subset',
        'calibration_qa_questions': len(cal_qa),
        'active_qa_questions': len(act_qa),
        'qa_question_delta': len(act_qa) - len(cal_qa),
    }


def _calibration_reuse_receipt(runtime, manifest, corpus_check):
    return {
        'calibration_prepared_sha256': manifest['runtime'].get('prepared_sha256'),
        'active_prepared_sha256': runtime.identity.get('prepared_sha256'),
        'calibration_sources': manifest['runtime'].get('sources'),
        'active_sources': runtime.identity.get('sources'),
        'prior_block_count': manifest['prior'].get('block_count'),
        **corpus_check,
    }


def _validate_expert_spec(runtime, spec, *, training_blocks_sha256=None, policy_settings=None):
    from .expert_code import ExpertCodeConfig, FrozenRouterCodeProvider, RouterLogitSite
    from .expert_calibration import ExpertThresholdEvidence
    required = {'config', 'sites', 'means', 'threshold', 'train_blocks_sha256', 'online_policy', 'online_policy_sha256'}
    if not isinstance(spec, dict) or not required <= spec.keys() or not isinstance(spec['config'], dict):
        raise ValueError('native expert evidence omits required configuration or threshold fields')
    if (spec['config'].get('model_identity_sha256') != identity_sha(runtime.identity['model'])
            or (training_blocks_sha256 is not None and spec['train_blocks_sha256'] != training_blocks_sha256)):
        raise ValueError('native expert evidence model or TRAIN mean sample differs')
    expected_policy = online_settings(runtime.identity.get('online_policy', {})) if policy_settings is None else policy_settings
    if spec.get('online_policy') != expected_policy or spec.get('online_policy_sha256') != identity_sha(expected_policy):
        raise ValueError('native expert evidence online policy differs')
    evidence = ExpertThresholdEvidence.from_state_dict(spec['threshold'])
    if evidence.origin != 'native_dev_zero_observed_unsupported':
        raise ValueError('Mean-Slot expert validation requires a threshold calibrated on native DEV observations')
    return FrozenRouterCodeProvider(
        ExpertCodeConfig(**spec['config']),
        [RouterLogitSite(**site) for site in spec['sites']],
        spec['means'],
        threshold_evidence=evidence,
    )


def _resolve_sidecar_expert(spec_path):
    target = Path(spec_path)
    if target.is_symlink():
        raise ValueError('sidecar expert path must not be a symlink')
    resolved = target.resolve()
    if resolved.is_dir():
        manifest_path = resolved / 'expert_calibration.json'
        pt_path = resolved / 'expert.pt'
        if (not manifest_path.is_file() or manifest_path.is_symlink()
                or not pt_path.is_file() or pt_path.is_symlink()):
            raise ValueError('sidecar expert directory requires expert_calibration.json and expert.pt')
        return pt_path, manifest_path
    if not resolved.is_file():
        raise ValueError('sidecar expert artifact does not exist: ' + str(spec_path))
    sibling = resolved.parent / 'expert_calibration.json'
    if resolved.name == 'expert.pt' and sibling.is_file():
        if sibling.is_symlink():
            raise ValueError('sidecar expert manifest must not be a symlink')
        return resolved, sibling
    return resolved, None


def bind_expert_spec(runtime, spec_path, *, calibration=None):
    """Attach a validated sidecar expert.pt without changing runtime.identity."""
    if runtime.module is None:
        raise ValueError('sidecar expert binding requires an already calibrated runtime')
    runtime.assert_online_policy()
    before_identity = json.loads(json.dumps(runtime.identity))

    def load_local():
        pt_path, manifest_path = _resolve_sidecar_expert(spec_path)
        pt_sha = digest(pt_path)
        manifest_sha = None
        sidecar_manifest = None
        bound_cal_sha = runtime.identity.get('calibration_sha256')
        if manifest_path is not None:
            manifest_sha = digest(manifest_path)
            sidecar_manifest = json.loads(manifest_path.read_bytes())
            body = {k: v for k, v in sidecar_manifest.items() if k != 'identity_sha256'}
            if (sidecar_manifest.get('schema') != 'qwen38_native_sidecar_expert_calibration'
                    or sidecar_manifest.get('status') != 'complete'
                    or identity_sha(body) != sidecar_manifest.get('identity_sha256')
                    or sidecar_manifest.get('files') != {'expert.pt': pt_sha}):
                raise ValueError('sidecar expert calibration manifest is incomplete or changed')
            if bound_cal_sha is not None and sidecar_manifest.get('base_calibration_sha256') != bound_cal_sha:
                raise ValueError('sidecar expert calibration binds a different base calibration')
        training_blocks_sha = None
        pool_contract_sha = None
        if calibration is not None:
            cal_root = Path(calibration).resolve()
            cal_manifest = json.loads((cal_root / 'calibration.json').read_bytes())
            if bound_cal_sha is not None and cal_manifest.get('identity_sha256') != bound_cal_sha:
                raise ValueError('supplied calibration directory differs from bound runtime calibration')
            pool_payload = torch.load(cal_root / 'pool.pt', map_location='cpu', weights_only=True)
            if pool_payload.get('contract_sha256') != cal_manifest.get('pool_contract_sha256'):
                raise ValueError('native pool contract differs from the calibration manifest')
            pool_contract_sha = pool_payload['contract_sha256']
            training_blocks_sha = pool_payload['contract']['training_blocks_sha256']
            if sidecar_manifest is not None and sidecar_manifest.get('pool_contract_sha256') != pool_contract_sha:
                raise ValueError('sidecar expert pool contract differs from base calibration')
        elif sidecar_manifest is not None:
            training_blocks_sha = sidecar_manifest.get('train_blocks_sha256')
            pool_contract_sha = sidecar_manifest.get('pool_contract_sha256')
        spec = torch.load(pt_path, map_location='cpu', weights_only=True)
        provider = _validate_expert_spec(runtime, spec, training_blocks_sha256=training_blocks_sha)
        if sidecar_manifest is not None and sidecar_manifest.get('provider_identity_sha256') != provider.identity_sha256:
            raise ValueError('sidecar expert provider identity differs from its manifest')
        receipt = {
            'source': 'sidecar' if sidecar_manifest is not None else 'expert_pt',
            'sidecar_calibration_sha256': None if sidecar_manifest is None else sidecar_manifest['identity_sha256'],
            'sidecar_manifest_sha256': manifest_sha,
            'base_calibration_sha256': bound_cal_sha if sidecar_manifest is None else sidecar_manifest['base_calibration_sha256'],
            'pool_contract_sha256': pool_contract_sha,
            'train_blocks_sha256': spec['train_blocks_sha256'],
            'expert_pt_sha256': pt_sha,
            'provider_identity_sha256': provider.identity_sha256,
            'threshold_identity_sha256': spec['config']['calibration_sha256'],
            'threshold_origin': spec['threshold']['origin'],
            'min_overlap': spec['config']['min_overlap'],
            'maximum_overlap': spec['config']['layers'] * spec['config']['top_k'],
            'checkpoint': None if sidecar_manifest is None else sidecar_manifest.get('checkpoint'),
        }
        return spec, receipt, provider.threshold_evidence

    spec, receipt, evidence = _checked_local(load_local)
    if len(set(_peers(identity_sha(receipt)))) != 1:
        raise ValueError('native ranks disagree on sidecar expert artifact identity')
    runtime.expert_spec = spec
    runtime.sidecar_expert_receipt = receipt
    runtime._bound_expert_cache = (spec, spec['threshold'], evidence)
    if runtime.identity != before_identity:
        raise RuntimeError('sidecar expert binding mutated runtime.identity')
    return dict(receipt)


def bind_calibration(runtime, config, directory):
    root = Path(directory)
    manifest = json.loads((root / 'calibration.json').read_bytes())
    body = {key: value for key, value in manifest.items() if key != 'identity_sha256'}
    if manifest.get('schema') != 'qwen38_native_calibration' or manifest.get('status') != 'complete' or identity_sha(body) != manifest.get('identity_sha256'):
        raise ValueError('native calibration manifest is incomplete or changed')
    allow_reuse = config.get('allow_calibration_reuse', False)
    if type(allow_reuse) is not bool:
        raise ValueError('allow_calibration_reuse must be a boolean')
    settings = calibration_settings(config)
    policy_settings = online_settings(config)
    if settings != manifest['settings'] or not _compatible_runtime_identity(runtime.identity, manifest['runtime'], allow_reuse=allow_reuse):
        raise ValueError('native calibration runtime, prepared input or settings differ')
    corpus_check = _verify_reused_prepared_corpus(runtime, config, manifest) if allow_reuse else None
    if manifest.get('expert') and manifest.get('expert_online_policy') != policy_settings:
        raise ValueError('native expert calibration online policy differs')
    required = {'pool.pt', 'budget_pressure_report.json'} | ({'expert.pt'} if manifest.get('expert') else set())
    if not isinstance(manifest.get('files'), dict) or not required <= manifest['files'].keys():
        raise ValueError('native calibration manifest omits a required measurement artifact')
    for name, expected in manifest['files'].items():
        candidate = (root / name).resolve()
        if not candidate.is_relative_to(root.resolve()) or digest(candidate) != expected:
            raise ValueError('native calibration file content changed')
    payload = torch.load(root / 'pool.pt', map_location='cpu', weights_only=True)
    if payload['contract_sha256'] != manifest['pool_contract_sha256']:
        raise ValueError('native pool contract differs from the calibration manifest')
    expected_corpus = manifest['runtime'].get('prepared_sha256') if allow_reuse else None
    _bind_payload(runtime, settings, policy_settings, manifest['prior'], payload, root,
                  expected_corpus_sha256=expected_corpus)
    runtime.sidecar_expert_receipt = None
    if manifest.get('expert'):
        spec = torch.load(root / 'expert.pt', map_location='cpu', weights_only=True)
        _validate_expert_spec(
            runtime, spec,
            training_blocks_sha256=payload['contract']['training_blocks_sha256'],
            policy_settings=policy_settings,
        )
        runtime.expert_spec = spec
    extra = {'calibration_reuse': _calibration_reuse_receipt(runtime, manifest, corpus_check)} if (allow_reuse and runtime.identity != manifest['runtime']) else {}
    runtime.identity = {**runtime.identity, 'calibration_sha256': manifest['identity_sha256'], 'calibration_manifest_sha256': digest(root / 'calibration.json'), 'settings': settings, 'method': runtime.module.contract(), **extra}
    # Expose the actual memory binding to callers, while capture_source keeps a
    # separate clean binding for calibration only.
    runtime.binding = runtime.backend_factory().query_forward.__self__


def calibrate(config, out, prepared=None, *, runtime=None, expert_dev=None):
    """Publish calibration after actual native observations; never select weights."""
    from .pressure import load_training_data
    settings = calibration_settings(config)
    reuse = _reuse_prior_settings(config.get('reuse_prior'), config.get('reuse_prior_sha256'))
    needs_expert = expert_dev is not None or config.get('expert_dev') is not None
    policy_settings = online_settings(config) if needs_expert else None
    prepared = Path(prepared or config['prepared'])
    out = Path(out)
    context = build_runtime(config, prepared=prepared) if runtime is None else nullcontext(runtime)
    with context as active:
        agreements = _peers({'settings': settings, 'runtime': active.identity, 'expert_online_policy': policy_settings,
            'reuse_prior': None if reuse is None else {'path': str(reuse[0]), 'sha256': reuse[1]}})
        if any(value != agreements[0] for value in agreements):
            raise ValueError('native calibration ranks disagree on runtime or settings')
        def create():
            if out.exists() and any(out.iterdir()):
                raise FileExistsError('native calibration output must be new or empty')
            out.mkdir(parents=True, exist_ok=True)
        _leader(create)
        original_identity = json.loads(json.dumps(active.identity))
        address_cache = {}
        prior = build_corpus_prior(active, prepared, out, settings, address_cache=address_cache,
            **({'reuse_prior': reuse[0], 'reuse_prior_sha256': reuse[1]} if reuse is not None else {}))
        # All expert owners use the same fixed TRAIN sample for both passes.
        blocks = _checked_local(lambda: select_calibration_blocks(load_training_data(prepared, 0), settings['calibration_samples']))
        if len(set(_peers(identity_sha(blocks)))) != 1:
            raise ValueError('native calibration ranks disagree on TRAIN sample identity')
        native_t0_norms = []
        payload = calibrate_features_and_caps(active, blocks, settings, native_t0_norms=native_t0_norms)
        identities = _peers(payload['contract_sha256'])
        if any(value != identities[0] for value in identities):
            raise ValueError('native ranks disagree on pool or cap calibration')
        def save_pool():
            with (out / 'pool.pt').open('xb') as handle:
                torch.save(payload, handle)
            return digest(out / 'pool.pt')
        pool_sha = _leader(save_pool)
        def save_pressure():
            from .array_priors import ArrayPriorArtifact
            from .pressure import build_pressure_report
            from .priors import PriorContract
            artifact = ArrayPriorArtifact.load(out / 'priors', expected_contract=PriorContract.from_state_dict(prior['contract']), expected_artifact_sha256=prior['sha256'])
            try:
                report = build_pressure_report(prepared, artifact, address_cache, native_t0_norms=torch.cat(native_t0_norms, dim=0))
            finally:
                artifact.close()
            _write_json(out / 'budget_pressure_report.json', report)
            return digest(out / 'budget_pressure_report.json')
        pressure_sha = _leader(save_pressure)
        expert = None
        if needs_expert:
            _bind_payload(active, settings, policy_settings, prior, payload, out)
            active.module.eval()
            expert = calibrate_expert(active, blocks, expert_dev or config['expert_dev'], config, prepared=prepared)
            def save_expert():
                with (out / 'expert.pt').open('xb') as handle:
                    torch.save(expert, handle)
                return digest(out / 'expert.pt')
            expert_sha = _leader(save_expert)
        active.assert_frozen()
        manifest = {'schema': 'qwen38_native_calibration', 'status': 'complete', 'runtime': original_identity, 'settings': settings, 'source_split': 'TRAIN', 'prior': prior, 'pool_contract_sha256': payload['contract_sha256'], 'expert': expert is not None,
                    **({'expert_online_policy': policy_settings} if expert is not None else {}),
                    'files': {'pool.pt': pool_sha, 'budget_pressure_report.json': pressure_sha, **({'expert.pt': expert_sha} if expert is not None else {})}}
        manifest['identity_sha256'] = identity_sha(manifest)
        _leader(lambda: _write_json(out / 'calibration.json', manifest))
        return manifest


@torch.no_grad()
def calibrate_router_means(runtime, blocks):
    """Observe the native gating outputs on clean TRAIN bodies, restoring methods."""
    from .expert_code import RouterLogitSite
    from .framing import source_framing
    prefix = len(source_framing(runtime.tokenizer).prefix_ids)
    routers = [(path, module) for path, module in runtime.model.named_modules() if any(base.__name__ == 'TopKRouter' for base in type(module).__mro__)]
    if not routers:
        raise ValueError('native expert calibration requires actual TopKRouter modules')
    totals, counts, layouts, units = {}, {}, {}, {}
    for block in blocks:
        seen, wrappers = set(), []
        try:
            for index, (path, module) in enumerate(routers):
                previous, present, stored = module.gating, 'gating' in module.__dict__, module.__dict__.get('gating')

                def wrapper(*args, _index=index, _previous=previous, **kwargs):
                    output = _previous(*args, **kwargs)
                    if _index in seen or not isinstance(output, torch.Tensor) or not output.is_floating_point():
                        raise ValueError('each native router must emit one raw gating tensor')
                    seen.add(_index)
                    time = prefix + len(block)
                    if output.ndim == 2 and output.shape[0] == time:
                        layout, values = 'flat_TB', output
                    elif output.ndim == 3 and output.shape[:2] == (time, 1):
                        layout, values = 'TB', output[:, 0]
                    else:
                        raise ValueError('native router gating layout must be complete TB or flat_TB')
                    if _index in layouts and (layouts[_index] != layout or units[_index] != output.shape[-1]):
                        raise ValueError('native router geometry changed during calibration')
                    layouts[_index], units[_index] = layout, output.shape[-1]
                    body = values[prefix:].detach().double()
                    if not bool(torch.isfinite(body).all()):
                        raise ValueError('native router calibration logits are nonfinite')
                    total = body.sum(0).cpu()
                    totals[_index] = total if _index not in totals else totals[_index] + total
                    counts[_index] = counts.get(_index, 0) + len(body)
                    return output
                module.gating = wrapper
                wrappers.append((module, present, stored))
            runtime.capture_source(block, attention=False)
            if len(seen) != len(routers):
                raise ValueError('native source forward missed a router site')
        finally:
            for module, present, stored in reversed(wrappers):
                if present:
                    module.gating = stored
                else:
                    delattr(module, 'gating')
    if len(set(units.values())) != 1:
        raise ValueError('native expert code requires a common expert vocabulary')
    sites = tuple(RouterLogitSite(path, layouts[index], 'gating') for index, (path, _) in enumerate(routers))
    means = torch.stack([(totals[index] / counts[index]).float() for index in range(len(routers))])
    return sites, means


def load_expert_dev(path, *, prepared, tokenizer_sha256):
    """DEV support labels are source positions, never precomputed overlap scores."""
    payload = json.loads(Path(path).read_bytes())
    if payload.get('split') != 'dev' or payload.get('tokenizer_sha256') != tokenizer_sha256:
        raise ValueError('expert DEV must bind the native tokenizer and explicit DEV split')
    records = payload.get('records')
    if not isinstance(records, list) or not records:
        raise ValueError('expert DEV must contain actual tokenized source/query records')
    manifest = json.loads((Path(prepared) / 'prepared.json').read_bytes())
    protected = manifest['protected_groups']
    forbidden = set(protected['train']) | set(protected['test'])
    seen = set()
    for record in records:
        if not isinstance(record.get('id'), str) or not record['id'] or record['id'] in seen:
            raise ValueError('expert DEV record IDs must be unique')
        seen.add(record['id'])
        groups = {record.get('group_id'), *record.get('dependency_group_ids', [])}
        if None in groups or any(not isinstance(group, str) or not group for group in groups) or groups & forbidden:
            raise ValueError('expert DEV groups overlap TRAIN/TEST or lack identity')
        blocks, prompt = record.get('source_blocks'), record.get('prompt_ids')
        if not isinstance(blocks, list) or not blocks or any(not isinstance(block, list) or not 1 <= len(block) <= 128 for block in blocks) or not isinstance(prompt, list) or not prompt:
            raise ValueError('expert DEV must contain nonempty native source blocks and query tokens')
        if any(type(token) is not int or token < 0 for tokens in [*blocks, prompt] for token in tokens):
            raise ValueError('expert DEV token IDs must be nonnegative integers')
        if 'supported_source_positions' not in record:
            raise ValueError('expert DEV needs independently labelled supporting source positions')
        sets = []
        for field in ('supported_source_positions', 'unclear_source_positions'):
            values = record.get(field, [])
            if not isinstance(values, list) or any(not isinstance(pair, list) or len(pair) != 2 or any(type(value) is not int for value in pair) or not 0 <= pair[0] < len(blocks) or not 0 <= pair[1] < len(blocks[pair[0]]) for pair in values):
                raise ValueError('expert DEV support positions must index actual source tokens')
            selected = set(map(tuple, values))
            if len(selected) != len(values):
                raise ValueError('expert DEV support positions must be unique')
            sets.append(selected)
        if sets[0] & sets[1]:
            raise ValueError('supported and unclear source labels must not overlap')
        positions = record.get('query_positions', list(range(len(prompt))))
        if not isinstance(positions, list) or not positions or len(set(positions)) != len(positions) or any(type(value) is not int or not 0 <= value < len(prompt) for value in positions):
            raise ValueError('expert DEV query positions must index actual native prompt tokens')
    return records


@torch.no_grad()
def calibrate_expert(runtime, blocks, path, config, *, prepared):
    """Calibrate exact-miss overlap against labelled native DEV donor positions."""
    import hashlib
    from .expert_calibration import ExpertThresholdEvidence, NativeDevExpertObservation, expert_address_identity
    from .expert_code import ExpertCodeConfig, ExpertBankIndex, ExpertCodeIndex, FrozenRouterCodeProvider
    from .expert_lookup import search_expert_candidates, native_head_ids
    from .schedule import SourceInput, WriteBlock
    policy_settings = online_settings(config)
    if runtime.identity.get('online_policy') != policy_settings or runtime.identity.get('online_policy_sha256') != identity_sha(policy_settings):
        raise ValueError('native expert calibration requires the bound explicit online policy')
    runtime.assert_online_policy()
    records = _checked_local(lambda: load_expert_dev(path, prepared=prepared, tokenizer_sha256=runtime.identity['model']['tokenizer_sha256']))
    if len(set(_peers(identity_sha(records)))) != 1:
        raise ValueError('native calibration ranks disagree on DEV inputs')
    sites, means = calibrate_router_means(runtime, blocks)
    top_k = config.get('expert_top_k')
    if type(top_k) is not int or not 1 <= top_k <= means.shape[1]:
        raise ValueError('expert_top_k must explicitly fit the native expert vocabulary')
    means_sha = hashlib.sha256(means.contiguous().numpy().tobytes()).hexdigest()
    if len(set(_peers(means_sha))) != 1:
        raise ValueError('native ranks disagree on router mean calibration')
    model_sha = identity_sha(runtime.identity['model'])
    temporary = ExpertCodeConfig(len(sites), means.shape[1], top_k, 0, model_sha, identity_sha({'train_blocks': blocks, 'means_sha256': means_sha}))
    observations = []
    for record in records:
        backend = runtime.inference_backend()
        binding = backend.query_forward.__self__
        provider = FrozenRouterCodeProvider(temporary, sites, means.to(runtime.device)).bind(binding, runtime.adapter)
        state = backend.create_state(record['id'])
        labels = {tuple(pair): 'supported' for pair in record['supported_source_positions']}
        labels.update({tuple(pair): 'unclear' for pair in record.get('unclear_source_positions', [])})
        latest = {'native': {}, 'unigram': {}}
        for block_number, block in enumerate(record['source_blocks']):
            frame = backend._source_frame(state, tuple(block))
            codes = provider(frame)[frame.write_mask]
            inputs = (SourceInput(record['id'], state, WriteBlock(tuple(block))),)
            encoded = backend.source_batch(inputs)
            source = encoded[0]
            rows = source.observation.base.physical_rows[frame.write_mask]
            for position, token in enumerate(block):
                label = labels.get((block_number, position), 'unsupported')
                code = codes[position].detach().clone()
                latest['unigram'][token] = (code, label)
                for row in rows[position].tolist():
                    latest['native'][row] = (code, label)
            state = backend.write_batch(inputs, encoded)[0]
        banks = []
        for name in ('native', 'unigram'):
            active = getattr(state.memory, name).rows
            codes = torch.stack([latest[name][row][0] for row in active.row_ids.tolist()]) if len(active) else torch.empty((0, temporary.layers, temporary.top_k), dtype=torch.long, device=runtime.device)
            banks.append(ExpertBankIndex(active.owner_ids, active.row_ids, codes))
        index = ExpertCodeIndex(temporary, *banks)
        frame, captured = runtime.capture_prefix(record['prompt_ids'])
        codes = provider(frame)[0]
        positions = torch.tensor(record.get('query_positions', list(range(len(record['prompt_ids'])))), dtype=torch.long, device=runtime.device)
        for name in ('native', 'unigram'):
            active = getattr(state.memory, name).rows
            rows = captured.base.physical_rows[0, positions].reshape(-1) if name == 'native' else frame.input_ids[0, positions]
            query_codes = codes[positions].repeat_interleave(16, dim=0) if name == 'native' else codes[positions]
            owners = torch.full_like(rows, state.owner_id)
            missing = active._positions(active._queries(owners, rows)) < 0
            eligible = missing.nonzero().flatten()
            heads = native_head_ids(rows[eligible], runtime.adapter.layout) if name == 'native' else torch.zeros_like(eligible)
            candidates = getattr(index, name)
            selected, overlap = search_expert_candidates(candidates, temporary, owners[eligible], heads, query_codes[eligible], layout=runtime.adapter.layout if name == 'native' else None)
            for position, chosen, score in zip(eligible.tolist(), selected.tolist(), overlap.tolist()):
                label = 'no_candidate' if chosen < 0 else latest[name][int(candidates.row_ids[chosen])][1]
                observations.append(NativeDevExpertObservation(f"{record['id']}:{name}:{position}", int(score), label))
    address = expert_address_identity(model_identity_sha256=model_sha, layers=temporary.layers, units=temporary.units, top_k=top_k, means_sha256=means_sha, router_sites=sites)
    evidence = ExpertThresholdEvidence(address, temporary.layers * top_k, 'native_dev_zero_observed_unsupported', 'terminal zero-shot native inference comparison requested by the experiment protocol', dev_manifest_sha256=digest(path), label_definition='Latest donor source token is independently marked supported, unclear, or otherwise unsupported in DEV. Candidates are actual post-prune exact-miss same-owner/head native rows; this is a source-support proxy.', observations=tuple(observations))
    final_config = ExpertCodeConfig(temporary.layers, temporary.units, top_k, evidence.min_overlap, model_sha, evidence.identity_sha256)
    spec = {'config': asdict(final_config), 'sites': [asdict(site) for site in sites], 'means': means, 'threshold': evidence.state_dict(), 'train_blocks_sha256': identity_sha(blocks),
            'online_policy': policy_settings, 'online_policy_sha256': identity_sha(policy_settings)}
    FrozenRouterCodeProvider(final_config, sites, means, threshold_evidence=evidence)
    if len(set(_peers(evidence.identity_sha256))) != 1:
        raise ValueError('native ranks disagree on DEV threshold observations')
    return spec


def calibrate_expert_sidecar(config, out, *, prepared=None, calibration=None, runtime=None,
                             expert_dev=None, checkpoint=None, run=None):
    """Publish a standalone sidecar expert.pt without mutating base calibration."""
    from .pressure import load_training_data
    settings = calibration_settings(config)
    policy_settings = online_settings(config)
    top_k = config.get('expert_top_k')
    if type(top_k) is not int or top_k < 1:
        raise ValueError('sidecar expert calibration requires a positive integer expert_top_k')
    dev_path = expert_dev if expert_dev is not None else config.get('expert_dev')
    if not isinstance(dev_path, (str, os.PathLike)) or not str(dev_path):
        raise ValueError('sidecar expert calibration requires an explicit expert_dev path')
    prepared_dir = Path(prepared or config['prepared']).resolve()
    calibration_dir = Path(calibration or config['calibration']).resolve()
    out = Path(out).resolve()
    if out == calibration_dir or out.is_relative_to(calibration_dir) or calibration_dir.is_relative_to(out):
        raise ValueError('sidecar expert output must be disjoint from the immutable base calibration directory')
    resolved_checkpoint = checkpoint or (str(Path(run) / 'final.pt') if run else None)
    runtime_cfg = {**config, 'prepared': str(prepared_dir)}
    context = build_runtime(runtime_cfg, prepared=prepared_dir, calibration=calibration_dir) if runtime is None else nullcontext(runtime)
    with context as active:
        if active.module is None:
            bind_calibration(active, runtime_cfg, calibration_dir)
        base_manifest = _checked_local(lambda: json.loads((calibration_dir / 'calibration.json').read_bytes()))
        pool_payload = _checked_local(lambda: torch.load(calibration_dir / 'pool.pt', map_location='cpu', weights_only=True))
        if (active.identity.get('calibration_sha256') != base_manifest.get('identity_sha256')
                or pool_payload.get('contract_sha256') != base_manifest.get('pool_contract_sha256')):
            raise ValueError('bound runtime calibration differs from the base calibration directory')
        allow_reuse = bool(runtime_cfg.get('allow_calibration_reuse', False))
        blocks_prepared = (
            Path(runtime_cfg['calibration_prepared']).resolve()
            if allow_reuse and runtime_cfg.get('calibration_prepared')
            and base_manifest['runtime'].get('prepared_sha256') != active.identity.get('prepared_sha256')
            else prepared_dir
        )
        blocks = _checked_local(lambda: select_calibration_blocks(load_training_data(blocks_prepared, 0), settings['calibration_samples']))
        blocks_sha = identity_sha(blocks)
        if blocks_sha != pool_payload['contract']['training_blocks_sha256']:
            raise ValueError('sidecar expert TRAIN block sample differs from bound pool.pt')
        agreements = _peers({
            'settings': settings,
            'online_policy': policy_settings,
            'runtime': active.identity,
            'blocks_sha256': blocks_sha,
            'expert_top_k': top_k,
            'expert_dev': str(Path(dev_path).resolve()),
            'checkpoint': None if resolved_checkpoint is None else str(Path(resolved_checkpoint).resolve()),
        })
        if any(value != agreements[0] for value in agreements):
            raise ValueError('native sidecar expert calibration ranks disagree on runtime or settings')

        def create():
            if out.exists() and any(out.iterdir()):
                raise FileExistsError('sidecar expert calibration output must be new or empty')
            out.mkdir(parents=True, exist_ok=True)
        _leader(create)

        checkpoint_receipt = None
        if resolved_checkpoint is not None:
            from .training import load_evaluation_checkpoint
            checkpoint_receipt = load_evaluation_checkpoint(
                active, resolved_checkpoint, prepared_dir, run=run, split='val',
            )
        else:
            active.module.eval()

        spec = calibrate_expert(active, blocks, dev_path, runtime_cfg, prepared=prepared_dir)
        provider = _validate_expert_spec(
            active, spec,
            training_blocks_sha256=pool_payload['contract']['training_blocks_sha256'],
            policy_settings=policy_settings,
        )

        def save_expert():
            with (out / 'expert.pt').open('xb') as handle:
                torch.save(spec, handle)
            return digest(out / 'expert.pt')
        expert_sha = _leader(save_expert)
        active.assert_frozen()
        sidecar = {
            'schema': 'qwen38_native_sidecar_expert_calibration',
            'status': 'complete',
            'base_calibration_sha256': base_manifest['identity_sha256'],
            'base_calibration_manifest_sha256': digest(calibration_dir / 'calibration.json'),
            'pool_contract_sha256': pool_payload['contract_sha256'],
            'train_blocks_sha256': spec['train_blocks_sha256'],
            'blocks_prepared_sha256': digest(blocks_prepared / 'prepared.json'),
            'active_prepared_sha256': digest(prepared_dir / 'prepared.json'),
            'settings': settings,
            'online_policy': policy_settings,
            'online_policy_sha256': spec['online_policy_sha256'],
            'provider_identity_sha256': provider.identity_sha256,
            'threshold_origin': spec['threshold']['origin'],
            'min_overlap': spec['config']['min_overlap'],
            'maximum_overlap': spec['config']['layers'] * spec['config']['top_k'],
            'checkpoint': checkpoint_receipt,
            'files': {'expert.pt': expert_sha},
        }
        sidecar['identity_sha256'] = identity_sha(sidecar)
        _leader(lambda: _write_json(out / 'expert_calibration.json', sidecar))
        return sidecar
