"""TRAIN-only diagnostics for the existing unpruned frequency budget.

No forward, writer, retention, schedule, cap or budget setting is changed.
Cached packets contain actual native address metadata, never T0 vectors.
Each prepared trajectory starts its own exposure ledger, exactly as training
does. Repeated QA occurrences contribute repeatedly to the reported quantiles.
"""
from __future__ import annotations

from collections import OrderedDict, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import torch

from .array_priors import ArrayPriorArtifact
from .data import FrozenTokenizedData, StreamRecipe, TokenizedQA, TokenizedRaw
from .frequency import ExposureLedger
from .native_capture import NativeBaseObservation
from .priors import _validated_included_lanes
from .schedule import WriteBlock, make_raw_trajectory

_KAPPA = 1024.0
_QUANTILES = (0., .1, .5, .9, .95, .99, 1.)
_QUANTILE_NAMES = ('min', 'p10', 'p50', 'p90', 'p95', 'p99', 'max')
_PRESSURE_BANDS = {'F_le_5', 'F_gt_5_le_10', 'F_gt_10_le_20', 'F_gt_20'}
_FAMILIES = {'babi_qa1', 'babi_qa2', 'controlled_relation_time', 'hotpotqa',
             'simple_color', 'broad_color', 'multi_attribute', 'many_fact', 'latest_value'}
_PACKET_FIELDS = {'input_ids', 'native_ids', 'physical_rows', 'owner_ids', 'valid_mask',
                  'write_mask', 'native_dtype', 'lookup_backend', 'mode'}


def _canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(',', ':'), allow_nan=False).encode('utf8')).hexdigest()


def _file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _training_manifest(root):
    """Read only the manifest; holdout artifact contents are never opened."""
    path = root / 'prepared.json'
    encoded = path.read_bytes()
    value = json.loads(encoded)
    if (value.get('schema') != 'native_mean_slot_prepared' or value.get('binding_sha256')
            != _canonical({key: item for key, item in value.items() if key != 'binding_sha256'})):
        raise ValueError('prepared TRAIN manifest identity differs')
    return value, hashlib.sha256(encoded).hexdigest()


def _training_rank(root, manifest, rank):
    """The ordinary prepared reader also hashes holdouts, so do not call it."""
    name = f'rank_{rank}.json.gz'
    path, expected = root / name, manifest['files'][name]
    if path.stat().st_size != expected['bytes'] or _file_sha(path) != expected['sha256']:
        raise ValueError('prepared TRAIN rank bytes or SHA256 differ: ' + name)
    with gzip.open(path, 'rt', encoding='utf8') as stream:
        value = json.load(stream)
    data = FrozenTokenizedData(tuple(TokenizedQA(**item) for item in value['qa']),
                               tuple(TokenizedRaw(**item) for item in value['raw']))
    qa_per_update = manifest.get('recipe', {}).get('qa_trajectories_per_update', 1)
    if type(qa_per_update) is not int or qa_per_update < 1:
        raise ValueError('qa_trajectories_per_update must be a positive integer')
    recipe = StreamRecipe(seed=17, order='fixed', exhaustion='cycle', raw_prefix_tokens=128,
                          qa_trajectories_per_update=qa_per_update)
    if (data.sha256 != manifest['dataset_sha256_by_rank'][rank]
            or manifest['recipe_sha256'] != recipe.sha256 or manifest['recipe'] != recipe.state_dict()):
        raise ValueError('prepared TRAIN owner dataset or recipe differs')
    return data


def load_training_data(prepared_root, rank):
    """Verify and load one prepared TRAIN owner without opening holdout files."""
    if type(rank) is not int or not 0 <= rank < 4:
        raise ValueError('prepared TRAIN rank must be an integer in zero through three')
    root = Path(prepared_root).resolve()
    manifest, _ = _training_manifest(root)
    return _training_rank(root, manifest, rank)


def qa_group(world_id):
    """Use semantic ID components only; an unknown family stays explicit."""
    if not isinstance(world_id, str) or not world_id:
        raise ValueError('QA pressure grouping needs a world identifier')
    parts = world_id.split(':')
    normalized = [part.lower().replace('-', '_') for part in parts]
    families = set(normalized) & _FAMILIES
    for index, token in enumerate(normalized[:-1]):
        if token == 'babi' and normalized[index + 1] in ('qa1', 'qa2'):
            families.add('babi_' + normalized[index + 1])
    if 'hotpot' in normalized:
        families.add('hotpotqa')
    if 'slot_retention' in normalized:
        families.add('controlled_relation_time')
    family = next(iter(families)) if len(families) == 1 else 'unknown'
    match = re.search(r':pressure:([^:]+)(?::|$)', world_id)
    if match:
        band = match.group(1) if match.group(1) in _PRESSURE_BANDS else 'unknown_pressure'
    elif family == 'hotpotqa':
        band = 'natural_multiqa_without_pressure'
    else:
        band = 'without_pressure'
    return family, band


def _quantiles(values, *, include_p95=True):
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError('pressure quantiles need nonempty finite observations')
    result = dict(zip(_QUANTILE_NAMES, map(float, np.quantile(values, _QUANTILES, method='linear'))))
    if not include_p95:
        result.pop('p95')
    return {'count': len(values), **result}


def summarize_native_t0_norms(norms):
    """Summarize actual first-pass body-row L2 observations, preserving heads."""
    if (not isinstance(norms, torch.Tensor) or norms.layout != torch.strided
            or norms.device.type != 'cpu' or norms.ndim != 2 or norms.shape[1] != 16
            or norms.shape[0] == 0 or norms.shape[0] % 128 or not norms.is_floating_point()
            or norms.requires_grad or not bool(torch.isfinite(norms).all()) or bool((norms < 0).any())):
        raise ValueError('native T0 norms must be detached finite nonnegative CPU [128*sources,16]')
    values = norms.double().numpy()
    return {'available': True, 'source_blocks': len(values) // 128, 'body_positions_per_head': len(values),
            'heads': 16, 'total_row_observations': int(values.size), 'input_dtype': str(norms.dtype),
            'population': 'actual base_rows L2 at every TRAIN body position, first calibration pass only',
            'repeated_physical_rows': 'included once per observed source position; no row deduplication',
            'quantile_interpolation': 'linear',
            'global': _quantiles(values, include_p95=False),
            'by_head': [{'head': head, **_quantiles(values[:, head], include_p95=False)} for head in range(16)]}


class _AddressReplay:
    def __init__(self, prior, address_blocks):
        if not isinstance(prior, ArrayPriorArtifact):
            raise TypeError('pressure requires a verified ArrayPriorArtifact')
        if (prior.contract.block_size != 128 or prior.contract.tail_policy != 'include'
                or prior.contract.empty_policy != 'reject'):
            raise ValueError('pressure requires the native full/tail TRAIN source-block contract')
        self.prior, self.address_blocks = prior, address_blocks
        self.recent = OrderedDict()
        self.used = set()

    def block(self, body):
        body = tuple(body)
        if not body or len(body) > 128:
            raise ValueError('pressure replay requires existing nonempty WriteBlocks of at most 128 tokens')
        fingerprint = hashlib.sha256(np.asarray(body, dtype='<i8').tobytes()).hexdigest()
        self.used.add(fingerprint)
        if fingerprint in self.recent:
            self.recent.move_to_end(fingerprint)
            return self.recent[fingerprint]
        try:
            packet = self.address_blocks[body]
        except KeyError as error:
            raise ValueError('native TRAIN address cache omits an actual source block') from error
        if not isinstance(packet, dict) or set(packet) != _PACKET_FIELDS:
            raise ValueError('pressure cache must contain address metadata only, without base rows')
        ids = packet['input_ids']
        if not isinstance(ids, torch.Tensor) or ids.device.type != 'cpu' or ids.ndim != 2 or ids.shape[0] != 1:
            raise ValueError('pressure address cache must contain one real CPU source lane')
        observation = NativeBaseObservation(base_rows=torch.empty(0),
            **{key: value for key, value in packet.items() if key != 'input_ids'})
        included, _ = _validated_included_lanes(self.prior.contract, observation, ids,
            contract_sha256=self.prior.contract.sha256, real_lanes=torch.ones(1, dtype=torch.bool))
        if not bool(included.all()) or tuple(ids[observation.write_mask].tolist()) != body:
            raise ValueError('cached source write mask does not select exactly the TRAIN body')
        if observation.mode != 'evidence':
            raise ValueError('pressure replay needs evidence-mode native address observations')
        native = np.unique(observation.physical_rows[observation.write_mask].numpy().reshape(-1))
        unigram = np.unique(ids[observation.write_mask].numpy())
        rows = np.concatenate((native, unigram))
        banks = np.concatenate((np.zeros(len(native), dtype=np.int8), np.ones(len(unigram), dtype=np.int8)))
        result = banks, rows
        self.recent[fingerprint] = result
        if len(self.recent) > 4096:
            self.recent.popitem(last=False)
        return result

    def terminal(self, blocks):
        ledger = ExposureLedger.empty(self.prior.sha256, kappa=_KAPPA)
        written = 0
        for block in blocks:
            banks, rows = self.block(block)
            ledger = ledger.observe_batch(banks, rows, block_index=ledger.block_count)
            written += len(block)
        if ledger.block_count == 0:
            raise ValueError('pressure trajectory must contain at least one source write')
        # Every exposed address remains active under m=1. Compact only at this
        # diagnostic boundary, then call the same FP64 frequency core as online.
        active = ledger.tensor_state_dict()['counts']
        native, unigram = active['native_rows'], active['unigram_rows']
        rows = torch.cat((native, unigram))
        banks = torch.cat((torch.zeros(len(native), dtype=torch.int8), torch.ones(len(unigram), dtype=torch.int8)))
        priors = self.prior.lookup_batch(banks, rows)
        effective = ledger.estimate_batch(banks.numpy(), rows.numpy(), priors).effective
        native_f, unigram_f = effective[:len(native)], effective[len(native):]
        ends = np.asarray(self.prior.contract.head_offsets) + np.asarray(self.prior.contract.head_vocab_sizes)
        heads = np.searchsorted(ends, native.numpy(), side='left')
        by_head = [float(native_f[torch.from_numpy(heads == head)].sum()) for head in range(16)]
        row_counts = np.bincount(heads, minlength=16)
        return np.asarray([ledger.block_count, written, float(effective.sum()), float(native_f.sum()),
            float(unigram_f.sum()), len(rows), len(native), len(unigram), *by_head, *row_counts], dtype=np.float64)


def trajectory_pressure(blocks, prior, address_blocks):
    """Inspect one unpruned owner, using the existing physical-row frequency core."""
    values = _AddressReplay(prior, address_blocks).terminal(blocks)
    return {'write_blocks': int(values[0]), 'written_tokens': int(values[1]), 'F_total': float(values[2]),
            'F_native': float(values[3]), 'F_unigram': float(values[4]),
            'unique_active_rows': int(values[5]), 'unique_native_rows': int(values[6]),
            'unique_unigram_rows': int(values[7]), 'F_native_by_head': values[8:24].tolist(),
            'unique_native_rows_by_head': values[24:40].astype(np.int64).tolist()}


def _summary(rows):
    values = np.stack(rows)
    return {'trajectories': len(values), 'write_blocks': _quantiles(values[:, 0]),
            'written_tokens': _quantiles(values[:, 1]),
            'unpruned_F': {'total': _quantiles(values[:, 2]), 'native': _quantiles(values[:, 3]),
                'unigram': _quantiles(values[:, 4]),
                'native_by_head': [{'head': head, **_quantiles(values[:, 8 + head])} for head in range(16)]},
            'unique_active_rows': {'total': _quantiles(values[:, 5]), 'native': _quantiles(values[:, 6]),
                'unigram': _quantiles(values[:, 7]),
                'native_by_head': [{'head': head, **_quantiles(values[:, 24 + head])} for head in range(16)]}}


@torch.no_grad()
def build_pressure_report(prepared_root, prior, address_blocks, native_t0_norms=None):
    """Rank-zero CPU report over all four prepared TRAIN owner datasets only.

    The caller owns atomic publication and calibration-manifest file binding.
    The shared address cache must already have been captured from native PLE.
    """
    root = Path(prepared_root).resolve()
    manifest, prepared_sha = _training_manifest(root)
    replay = _AddressReplay(prior, address_blocks)
    if prior.contract.corpus_sha256 != prepared_sha:
        raise ValueError('pressure prior is not bound to this prepared TRAIN corpus')
    groups, kinds = defaultdict(list), defaultdict(list)
    qa_ids, raw_ids, world_memo, unknown_worlds = set(), set(), {}, set()
    ranks = []
    total_blocks = total_tokens = 0
    for rank in range(4):
        data = _training_rank(root, manifest, rank)
        rank_blocks = rank_tokens = 0
        for item in data.qa:
            if item.id in qa_ids:
                raise ValueError('QA exposure identifiers must be unique across prepared TRAIN ranks')
            qa_ids.add(item.id)
            source_sha = _canonical(item.source_blocks)
            if item.world_id in world_memo:
                previous_sha, values = world_memo[item.world_id]
                if source_sha != previous_sha:
                    raise ValueError('one TRAIN world identifier has conflicting source blocks')
            else:
                values = replay.terminal(item.source_blocks)
                world_memo[item.world_id] = (source_sha, values)
            family, band = qa_group(item.world_id)
            if family == 'unknown' or band == 'unknown_pressure':
                unknown_worlds.add(item.world_id)
            groups[('qa', family, band)].append(values)
            kinds['qa'].append(values)
            rank_blocks += int(values[0])
            rank_tokens += int(values[1])
        for item in data.raw:
            if item.id in raw_ids:
                raise ValueError('Raw identifiers must be unique across prepared TRAIN ranks')
            raw_ids.add(item.id)
            operations = make_raw_trajectory(item.id, item.token_ids).operations
            blocks = tuple(operation.token_ids for operation in operations if isinstance(operation, WriteBlock))
            if len(item.token_ids) != 2048 or len(blocks) != 12 or any(len(block) != 128 for block in blocks):
                raise ValueError('Raw pressure requires the existing 2048-token twelve-write schedule')
            values = replay.terminal(blocks)
            groups[('raw', 'raw', 'raw_12_writes')].append(values)
            kinds['raw'].append(values)
            rank_blocks += int(values[0])
            rank_tokens += int(values[1])
        ranks.append({'rank': rank, 'dataset_sha256': data.sha256, 'qa_trajectories': len(data.qa),
                      'raw_trajectories': len(data.raw), 'source_blocks': rank_blocks, 'written_tokens': rank_tokens,
                      'file': f'rank_{rank}.json.gz', **manifest['files'][f'rank_{rank}.json.gz']})
        total_blocks += rank_blocks
        total_tokens += rank_tokens
    if prior.block_count != total_blocks or prior.statistics['written_tokens'] != total_tokens:
        raise ValueError('pressure TRAIN exposure totals differ from the actual corpus prior denominator')
    result = {'schema': 'qwen38_train_unpruned_budget_pressure', 'prepared_file_sha256': prepared_sha,
        'prepared_binding_sha256': manifest['binding_sha256'], 'prior_artifact_sha256': prior.sha256,
        'prior_contract_sha256': prior.contract.sha256, 'rank_inputs': ranks,
        'measurement': {'split': 'TRAIN', 'read_files': ['prepared.json', *[row['file'] for row in ranks]],
            'holdout_files_opened': False, 'mask': 1, 'kappa': _KAPPA,
            'frequency': 'ExposureLedger.estimate_batch; p_eff=max(p0,(1024*p0+block_exposures)/(1024+arrived_blocks))',
            'active_rows': 'union of source write-mask physical addresses; duplicate hits count once per arrived block',
            'trajectory_weighting': 'every prepared QA or Raw occurrence once, independent owner state; no planned cyclic replay',
            'queries': 'never exposed; Raw terminal state after the existing twelve writes',
            'native_heads': 16, 'quantile_interpolation': 'linear', 'budget_or_cap_selected': False},
        'totals': {'qa_trajectories': len(qa_ids), 'qa_worlds': len(world_memo), 'raw_trajectories': len(raw_ids),
            'source_block_occurrences': total_blocks, 'written_token_occurrences': total_tokens,
            'distinct_cached_source_bodies_used': len(replay.used), 'unknown_group_worlds': len(unknown_worlds)},
        'unknown_group_world_examples': sorted(unknown_worlds)[:20],
        'overall': {kind: _summary(rows) for kind, rows in sorted(kinds.items())},
        'groups': [{'kind': kind, 'family': family, 'pressure_band': band, **_summary(rows)}
                   for (kind, family, band), rows in sorted(groups.items())],
        'native_t0_l2': ({'available': False, 'reason': 'actual first-pass native T0 norms were not supplied'}
                         if native_t0_norms is None else summarize_native_t0_norms(native_t0_norms))}
    result['report_identity_sha256'] = _canonical(result)
    return result
