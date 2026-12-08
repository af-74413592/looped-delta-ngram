"""Native calibration batching, reusable measurements and policy binding."""
from dataclasses import replace
from datetime import timedelta
import builtins
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from looped_delta_ngram.qwen38.mean_slot import calibration, prepare
from looped_delta_ngram.qwen38.mean_slot.array_priors import ExternalBlockFrequencyBuilder
from looped_delta_ngram.qwen38.mean_slot.data import FrozenTokenizedData, StreamRecipe, TokenizedQA, TokenizedRaw
from looped_delta_ngram.qwen38.mean_slot.layout import PLELayout
from looped_delta_ngram.qwen38.mean_slot.native_capture import NativeBaseObservation
from looped_delta_ngram.qwen38.mean_slot.priors import PriorContract
from looped_delta_ngram.qwen38.mean_slot.runtime import RuntimeContext, digest, identity_sha


MEASUREMENTS = dict(cap_quantile=.5, cap_epsilon_ratio=.01, prior_alpha=1., prior_beta=1., calibration_samples=2)
BLOCK_COUNTS = (2051, 2049, 29, 13)
BODY_CHOICES = ((1,) * 128, (2,) * 128, (4, 5, 6), (6,))


class Tokenizer:
    def encode(self, text, **kwargs):
        return [7]


class MeasurementRuntime(RuntimeContext):
    """CPU native-observation fixture; real calibration/array/online code runs."""
    def __init__(self, prepared):
        ple = nn.Identity()
        binding = SimpleNamespace(ple_module=ple, language_model=SimpleNamespace(config=SimpleNamespace(padded_vocab_size=8)))
        super().__init__(nn.Identity().eval(), SimpleNamespace(layout=PLELayout(tuple(8 * i for i in range(16)), (8,) * 16)),
            Tokenizer(), None, torch.device('cpu'), 4096,
            {'model': {'tokenizer_sha256': 'e' * 64}, 'prepared_sha256': digest(Path(prepared) / 'prepared.json')},
            SimpleNamespace(contract=SimpleNamespace(identity_sha256='a' * 64)), binding, lambda: None)
        self.address_calls = []
        self.full_calls = []

    def observation(self, block):
        ids = torch.tensor([(7,) + tuple(block)], dtype=torch.long)
        mask = torch.ones_like(ids, dtype=torch.bool)
        mask[:, 0] = False
        native = ids[..., None] + torch.arange(16)[None, None, :] * 8
        physical = (native + 1).masked_fill(~mask[..., None], 0)
        base = torch.ones((*native.shape, 160)) * (ids[..., None, None] + 1)
        base.masked_fill_(~mask[..., None, None], 0.)
        observed = NativeBaseObservation(base, native, physical, torch.zeros(1, dtype=torch.long),
            mask.clone(), mask.clone(), torch.float32, 'fixture-native', 'evidence')
        return ids, observed

    def capture_addresses(self, block):
        self.address_calls.append(tuple(block))
        return self.observation(block)

    def capture_source(self, block, *, attention=True):
        self.full_calls.append((tuple(block), attention))
        ids, observed = self.observation(block)
        length = ids.shape[1]
        scale = float(block[0] + 1)
        self.clean_binding.ple_module(torch.full((length, 1, 10240), scale))
        summed = torch.ones(1, length, length).tril() * scale if attention else None
        return None, SimpleNamespace(base=observed), summed

    def query_forward(self, *args, **kwargs):
        raise AssertionError('calibration must not execute a query')

    def backend_factory(self, bridge=None):
        self.assert_online_policy()
        return SimpleNamespace(query_forward=self.query_forward)


def make_prepared(root, *, large=False, with_holdouts=False):
    root.mkdir()
    datasets, files = [], {}
    recipe = StreamRecipe(seed=17, order='fixed', exhaustion='cycle', raw_prefix_tokens=128, qa_trajectories_per_update=1)
    for rank in range(4):
        count = BLOCK_COUNTS[rank] - 12 if large else 3
        blocks = tuple(BODY_CHOICES[index % len(BODY_CHOICES)] for index in range(count))
        data = FrozenTokenizedData((TokenizedQA(f'q-{rank}', f'fixture:babi:qa1:pressure:F_le_5:world-{rank}',
            blocks, (1, 2), (3,)),), (TokenizedRaw(f'raw-{rank}', (3,) * 2048),))
        name = f'rank_{rank}.json.gz'
        prepare._save(root / name, {'qa': [item._content() for item in data.qa], 'raw': [item._content() for item in data.raw]})
        files[name] = {'sha256': digest(root / name), 'bytes': (root / name).stat().st_size}
        datasets.append(data)
    if with_holdouts:
        for name in ('val.json.gz', 'test.json.gz', 'drift.json.gz', 'raw_validation.json.gz', 'validation.npy'):
            (root / name).write_bytes(b'holdout bytes must not be opened during calibration')
            files[name] = {'sha256': digest(root / name), 'bytes': (root / name).stat().st_size}
    manifest = {'schema': 'native_mean_slot_prepared', 'recipe': recipe.state_dict(), 'recipe_sha256': recipe.sha256,
        'dataset_sha256_by_rank': [data.sha256 for data in datasets], 'files': files}
    manifest['binding_sha256'] = prepare.canonical(manifest)
    prepare._save(root / 'prepared.json', manifest)
    return datasets


def prior_files(root):
    return {str(path.relative_to(root)): path.read_bytes() for path in root.rglob('*') if path.is_file()}


def scalar_reference(prepared, output, contract, counts):
    """The original scalar step-major/rank-major observer, without transport."""
    blocks = [tuple(calibration.training_blocks(prepare.load_prepared(prepared, rank).data)) for rank in range(4)]
    runtime = MeasurementRuntime(prepared)
    with ExternalBlockFrequencyBuilder(contract, output / 'workspace') as builder:
        for step in range(max(counts)):
            for rank in range(4):
                if step < counts[rank]:
                    ids, observed = runtime.capture_addresses(blocks[rank][step])
                    builder.observe(observed, ids, contract_sha256=contract.sha256, real_lanes=torch.ones(1, dtype=torch.bool))
        artifact = builder.finish(output / 'priors')
        try:
            return dict(sha256=artifact.sha256, block_count=artifact.block_count, statistics=dict(artifact.statistics))
        finally:
            artifact.close()


def batching_worker(rank, rendezvous, destination):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=4, timeout=timedelta(seconds=180))
    root = Path(destination)
    original_gather, original_broadcast = dist.all_gather_object, dist.broadcast_object_list
    communication = dict(data_gathers=0, setup_gathers=0, batch_acks=0, final_acks=0)

    def counted_gather(result, value, *args, **kwargs):
        field = 'data_gathers' if isinstance(value, dict) and set(value) == {'error', 'blocks'} else 'setup_gathers'
        communication[field] += 1
        return original_gather(result, value, *args, **kwargs)

    def counted_broadcast(packet, *args, **kwargs):
        result = original_broadcast(packet, *args, **kwargs)
        communication['batch_acks' if packet[0] == (True, None) else 'final_acks'] += 1
        return result

    try:
        dist.all_gather_object, dist.broadcast_object_list = counted_gather, counted_broadcast
        runtime, cache = MeasurementRuntime(root / 'prepared'), {}
        actual = calibration.build_corpus_prior(runtime, root / 'prepared', root / 'batched',
            calibration.calibration_settings(MEASUREMENTS), address_cache=cache)
        dist.all_gather_object, dist.broadcast_object_list = original_gather, original_broadcast
        local_blocks = tuple(calibration.training_blocks(prepare.load_prepared(root / 'prepared', rank).data))
        assert len(runtime.address_calls) == len(set(local_blocks))
        assert len(runtime.full_calls) == 1
        assert communication == dict(data_gathers=2, setup_gathers=3, batch_acks=2, final_acks=1)
        assert actual['rank_block_counts'] == list(BLOCK_COUNTS)
        assert actual['block_count'] == sum(BLOCK_COUNTS)
        if rank == 0:
            expected_keys = set(block for owner in range(4) for block in calibration.training_blocks(prepare.load_prepared(root / 'prepared', owner).data))
            assert cache.keys() == expected_keys
            assert all('base_rows' not in packet and all(value.device.type == 'cpu' and not value.requires_grad
                for value in packet.values() if isinstance(value, torch.Tensor)) for packet in cache.values())
            reference = scalar_reference(root / 'prepared', root / 'scalar', PriorContract.from_state_dict(actual['contract']), BLOCK_COUNTS)
            assert {key: actual[key] for key in reference} == reference
            actual_files, expected_files = prior_files(root / 'batched/priors'), prior_files(root / 'scalar/priors')
            assert actual_files == expected_files
            receipt = {'status': 'pass', 'batch_steps': calibration.PRIOR_BATCH_STEPS,
                'rank_block_counts': list(BLOCK_COUNTS), 'old_scalar_data_gathers': max(BLOCK_COUNTS),
                'old_scalar_acknowledgments': max(BLOCK_COUNTS), 'communication_per_rank': communication,
                'artifact_sha256': actual['sha256'], 'statistics': actual['statistics'],
                'manifest_and_all_array_bytes_equal': True, 'observation_order': 'step-major then rank-major',
                'cache_has_no_base_rows': True, 'cached_unique_blocks': len(cache),
                'files': {name: {'bytes': len(payload), 'sha256': __import__('hashlib').sha256(payload).hexdigest()}
                          for name, payload in actual_files.items()}}
            (root / 'native_prior_batching_receipt.json').write_text(json.dumps(receipt, sort_keys=True, indent=2), encoding='utf8')
        else:
            assert not cache
        original = MeasurementRuntime.capture_addresses
        def mismatched(self, block):
            ids, observed = original(self, block)
            if rank == 1:
                observed = replace(observed, base_rows=observed.base_rows + 1)
            return ids, observed
        MeasurementRuntime.capture_addresses = mismatched
        with pytest.raises(ValueError, match='full backbone'):
            calibration.build_corpus_prior(MeasurementRuntime(root / 'prepared'), root / 'prepared', root / 'rejected', MEASUREMENTS)
        (root / f'native_prior_rank_{rank}_receipt.json').write_text(json.dumps({
            'rank': rank, 'address_captures': len(runtime.address_calls), 'unique_local_blocks': len(set(local_blocks)),
            'first_full_forward_calls': len(runtime.full_calls), 'first_full_forward_mismatch_rejected_on_all_ranks': True,
            'communication': communication}, sort_keys=True), encoding='utf8')
    finally:
        dist.all_gather_object, dist.broadcast_object_list = original_gather, original_broadcast
        dist.destroy_process_group()


def test_four_process_prior_batches_match_scalar_bytes_and_order(tmp_path):
    make_prepared(tmp_path / 'prepared', large=True)
    mp.spawn(batching_worker, args=((tmp_path / 'rendezvous').as_uri(), str(tmp_path)), nprocs=4, join=True)
    assert len(list(tmp_path.glob('native_prior_rank_*_receipt.json'))) == 4
    assert json.loads((tmp_path / 'native_prior_batching_receipt.json').read_text())['manifest_and_all_array_bytes_equal']


@pytest.mark.parametrize('field', ['native_ids', 'physical_rows', 'base_rows', 'valid_mask', 'write_mask'])
def test_first_full_forward_checks_every_address_and_base_field(tmp_path, field, monkeypatch):
    make_prepared(tmp_path / 'prepared')
    runtime = MeasurementRuntime(tmp_path / 'prepared')
    original = runtime.capture_addresses
    def mismatch(block):
        ids, observed = original(block)
        value = getattr(observed, field)
        value = ~value if value.dtype == torch.bool else value + 1
        return ids, replace(observed, **{field: value})
    monkeypatch.setattr(runtime, 'capture_addresses', mismatch)
    with pytest.raises(ValueError, match='full backbone'):
        calibration.build_corpus_prior(runtime, tmp_path / 'prepared', tmp_path / 'prior', MEASUREMENTS)
    assert not (tmp_path / 'prior').exists()


def test_address_cache_copies_detached_cpu_metadata_without_base_rows(tmp_path):
    make_prepared(tmp_path / 'prepared')
    ids, observed = MeasurementRuntime(tmp_path / 'prepared').observation((1, 2))
    packet = calibration._address_packet(ids, observed)
    assert 'base_rows' not in packet
    expected = {key: value.clone() for key, value in packet.items() if isinstance(value, torch.Tensor)}
    ids.zero_()
    for name in ('native_ids', 'physical_rows', 'owner_ids', 'valid_mask', 'write_mask'):
        getattr(observed, name).zero_()
    assert all(torch.equal(value, packet[key]) and packet[key].device.type == 'cpu' for key, value in expected.items())
    cache = {}
    calibration._cache_address(cache, (1, 2), packet)
    with pytest.raises(ValueError, match='identical TRAIN block'):
        calibration._cache_address(cache, (1, 2), {**packet, 'physical_rows': packet['physical_rows'] + 1})


def test_atomic_json_failure_never_exposes_partial_or_overwrites_artifact(tmp_path):
    path = tmp_path / 'artifact.json'
    with pytest.raises(ValueError):
        calibration._write_json(path, {'bad': float('nan')})
    assert not path.exists() and not list(tmp_path.iterdir())
    calibration._write_json(path, {'complete': True})
    with pytest.raises(FileExistsError):
        calibration._write_json(path, {'complete': False})
    assert json.loads(path.read_text()) == {'complete': True}
    assert len(list(tmp_path.iterdir())) == 1


def test_measurement_only_calibration_reuses_identical_artifacts_for_two_policies(tmp_path, monkeypatch):
    make_prepared(tmp_path / 'prepared', with_holdouts=True)
    monkeypatch.setattr(calibration, '_peers', lambda value: [value] * 4)
    holdout_names = {'val.json.gz', 'test.json.gz', 'drift.json.gz', 'raw_validation.json.gz', 'validation.npy'}
    holdout_open_attempts = []
    for module in (builtins, io):
        original = module.open
        def guarded_open(file, *args, _original=original, **kwargs):
            if isinstance(file, (str, bytes, os.PathLike)) and Path(file).name in holdout_names:
                holdout_open_attempts.append(str(file))
                raise AssertionError('calibration attempted to open held-out data')
            return _original(file, *args, **kwargs)
        monkeypatch.setattr(module, 'open', guarded_open)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        first_config = {**MEASUREMENTS, 'budget': None, 'native_state_cap': None}
        first = calibration.calibrate(first_config, tmp_path / 'first', tmp_path / 'prepared', runtime=MeasurementRuntime(tmp_path / 'prepared'))
        second_config = {**MEASUREMENTS, 'budget': 27., 'native_state_cap': 3., 'accumulation': 'native'}
        second = calibration.calibrate(second_config, tmp_path / 'second', tmp_path / 'prepared', runtime=MeasurementRuntime(tmp_path / 'prepared'))
        assert first == second
        for name in ('pool.pt', 'budget_pressure_report.json', 'calibration.json'):
            assert (tmp_path / 'first' / name).read_bytes() == (tmp_path / 'second' / name).read_bytes()
        assert not {'budget', 'native_state_cap', 'accumulation'} & first['settings'].keys()
        payload = torch.load(tmp_path / 'first/pool.pt', weights_only=True)
        assert payload['contract']['settings'] == first['settings']
        assert digest(tmp_path / 'first/budget_pressure_report.json') == first['files']['budget_pressure_report.json']
        bound = []
        for policy in (dict(budget=5., native_state_cap=.5, accumulation='float32'),
                       dict(budget=10., native_state_cap=2., accumulation='native')):
            runtime = MeasurementRuntime(tmp_path / 'prepared')
            calibration.bind_calibration(runtime, {**MEASUREMENTS, **policy}, tmp_path / 'first')
            try:
                runtime.assert_online_policy()
                assert runtime.identity['online_policy'] == policy
                assert runtime.policy.populations[0].budget == policy['budget']
                assert runtime.policy.state_caps.native.limit == policy['native_state_cap']
                assert runtime.module.fusion.config.accumulation == policy['accumulation']
                bound.append(runtime.identity)
                runtime.policy = replace(runtime.policy, populations=(replace(runtime.policy.populations[0], budget=99.),))
                with pytest.raises(ValueError, match='online operators differ'):
                    runtime.assert_online_policy()
            finally:
                runtime.priors.close()
        assert bound[0] != bound[1]
        assert not holdout_open_attempts
        assert bound[0]['calibration_sha256'] == bound[1]['calibration_sha256'] == first['identity_sha256']
        expert_root = tmp_path / 'expert-policy-check'
        expert_root.mkdir()
        expert_manifest = {**first, 'expert': True, 'expert_online_policy': bound[0]['online_policy']}
        expert_manifest.pop('identity_sha256')
        expert_manifest['identity_sha256'] = identity_sha(expert_manifest)
        calibration._write_json(expert_root / 'calibration.json', expert_manifest)
        with pytest.raises(ValueError, match='expert calibration online policy differs'):
            calibration.bind_calibration(MeasurementRuntime(tmp_path / 'prepared'),
                {**MEASUREMENTS, **bound[1]['online_policy']}, expert_root)
        (tmp_path / 'native_calibration_policy_receipt.json').write_text(json.dumps({
            'status': 'pass', 'measurement_calibration_accepts_null_budget_and_cap': True,
            'full_calibration_holdout_open_attempts': len(holdout_open_attempts),
            'online_policy_does_not_change_measurement_artifacts': True,
            'calibration_sha256': first['identity_sha256'], 'pool_sha256': first['files']['pool.pt'],
            'pressure_report_sha256': first['files']['budget_pressure_report.json'],
            'bound_online_policies': [value['online_policy'] for value in bound],
            'expert_policy_change_rejected': True,
            'bound_runtime_identities_differ': True}, sort_keys=True, indent=2), encoding='utf8')
    finally:
        torch.set_num_threads(threads)


@pytest.mark.parametrize('entry', ['calibrate', 'bind'])
def test_expert_calibration_and_binding_require_explicit_online_policy(tmp_path, entry):
    if entry == 'calibrate':
        with pytest.raises(ValueError, match='explicit positive'):
            calibration.calibrate({**MEASUREMENTS, 'expert_dev': 'not-read.json'}, tmp_path, prepared='not-read')
    else:
        make_prepared(tmp_path / 'prepared')
        runtime = MeasurementRuntime(tmp_path / 'prepared')
        path = tmp_path / 'calibration'
        path.mkdir()
        body = {'schema': 'qwen38_native_calibration', 'status': 'complete'}
        calibration._write_json(path / 'calibration.json', {**body, 'identity_sha256': identity_sha(body)})
        with pytest.raises(ValueError, match='explicit positive'):
            calibration.bind_calibration(runtime, MEASUREMENTS, path)
