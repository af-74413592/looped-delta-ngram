"""Explicit, content-bound recovery of a completed native TRAIN prior."""
from dataclasses import replace
from datetime import timedelta
import builtins
import io
import json
import os
from pathlib import Path
import shutil

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from looped_delta_ngram.qwen38.mean_slot import array_priors, calibration, prepare
from looped_delta_ngram.qwen38.mean_slot.priors import _canonical, _digest
from test_native_calibration import BLOCK_COUNTS, MEASUREMENTS, MeasurementRuntime, make_prepared, prior_files


@pytest.fixture(autouse=True)
def cpu_fixture(monkeypatch):
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    monkeypatch.setattr(calibration, '_peers', lambda value: [value] * 4)
    yield
    torch.set_num_threads(threads)


def fresh_prior(tmp_path):
    prepared = tmp_path / 'prepared'
    make_prepared(prepared)
    cache = {}
    info = calibration.build_corpus_prior(MeasurementRuntime(prepared), prepared,
        tmp_path / 'fresh', MEASUREMENTS, address_cache=cache)
    return prepared, info, cache


def forbid_df(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('reuse must not construct or observe a DF builder')
    monkeypatch.setattr(array_priors.ExternalBlockFrequencyBuilder, 'observe', forbidden)
    monkeypatch.setattr(array_priors, 'ExternalBlockFrequencyBuilder', forbidden)


def test_reuse_rebuilds_complete_native_cache_without_df_and_preserves_prior_bytes(tmp_path, monkeypatch):
    prepared, expected, expected_cache = fresh_prior(tmp_path)
    before = prior_files(tmp_path / 'fresh/priors')
    forbid_df(monkeypatch)
    runtime, cache = MeasurementRuntime(prepared), {}
    actual = calibration.build_corpus_prior(runtime, prepared, tmp_path / 'reused', MEASUREMENTS,
        address_cache=cache, reuse_prior=tmp_path / 'fresh/priors', reuse_prior_sha256=expected['sha256'])
    assert actual == expected
    assert prior_files(tmp_path / 'reused/priors') == before == prior_files(tmp_path / 'fresh/priors')
    assert cache.keys() == expected_cache.keys()
    for block, packet in cache.items():
        assert packet.keys() == expected_cache[block].keys()
        for field, value in packet.items():
            reference = expected_cache[block][field]
            assert torch.equal(value, reference) if isinstance(value, torch.Tensor) else value == reference
        assert 'base_rows' not in packet
    assert len(runtime.full_calls) == 1 and runtime.full_calls[0][1] is False
    assert len(runtime.address_calls) == len(cache)
    for name in before:
        assert os.path.samefile(tmp_path / 'fresh/priors' / name, tmp_path / 'reused/priors' / name)
    receipt = json.loads((tmp_path / 'reused/prior_reuse_receipt.json').read_text())
    assert receipt['status'] == 'complete' and receipt['df_observations'] == 0
    assert receipt['df_builder_created'] is False and all(receipt['checks'].values())
    assert all(value >= 0 for value in receipt['phase_seconds'].values())
    progress = json.loads((tmp_path / 'reused/prior_reuse_progress.json').read_text())
    assert progress['phase'] == 'complete'
    assert progress['completed_occurrences'] == expected['block_count']


def test_full_calibration_reuse_has_identical_pressure_pool_and_manifest_without_holdouts(tmp_path, monkeypatch):
    prepared = tmp_path / 'prepared'
    make_prepared(prepared, with_holdouts=True)
    holdouts = {'val.json.gz', 'test.json.gz', 'drift.json.gz', 'raw_validation.json.gz', 'validation.npy'}
    attempted = []
    for module in (builtins, io):
        original = module.open
        def guarded(file, *args, _original=original, **kwargs):
            if isinstance(file, (str, bytes, os.PathLike)) and Path(file).name in holdouts:
                attempted.append(str(file))
                raise AssertionError('reuse calibration opened held-out data')
            return _original(file, *args, **kwargs)
        monkeypatch.setattr(module, 'open', guarded)
    config = {**MEASUREMENTS, 'budget': None, 'native_state_cap': None}
    first = calibration.calibrate(config, tmp_path / 'fresh', prepared, runtime=MeasurementRuntime(prepared))
    forbid_df(monkeypatch)
    second = calibration.calibrate({**config, 'reuse_prior': str(tmp_path / 'fresh/priors'),
        'reuse_prior_sha256': first['prior']['sha256']}, tmp_path / 'reused', prepared,
        runtime=MeasurementRuntime(prepared))
    assert first == second
    for name in ('pool.pt', 'budget_pressure_report.json', 'calibration.json'):
        assert (tmp_path / 'fresh' / name).read_bytes() == (tmp_path / 'reused' / name).read_bytes()
    assert not attempted


@pytest.mark.parametrize('damage', ['model', 'corpus', 'sha', 'array', 'array_length', 'missing_array', 'partial_path'])
def test_reuse_rejects_wrong_bindings_corruption_and_partial_artifacts(tmp_path, damage):
    prepared, info, _ = fresh_prior(tmp_path)
    source = tmp_path / 'candidate'
    shutil.copytree(tmp_path / 'fresh/priors', source)
    runtime = MeasurementRuntime(prepared)
    sha = info['sha256']
    if damage == 'model':
        runtime.identity['model']['tokenizer_sha256'] = 'f' * 64
    elif damage == 'corpus':
        manifest = json.loads((prepared / 'prepared.json').read_text())
        manifest['test_distinct_prepared_manifest'] = True
        manifest.pop('binding_sha256')
        manifest['binding_sha256'] = prepare.canonical(manifest)
        (prepared / 'prepared.json').write_text(json.dumps(manifest, sort_keys=True), encoding='utf8')
    elif damage == 'sha':
        sha = '0' * 64
    elif damage == 'array':
        path = source / 'native.df.u64'
        payload = bytearray(path.read_bytes())
        payload[0] ^= 1
        path.write_bytes(payload)
    elif damage == 'array_length':
        path = source / 'native.df.u64'
        path.write_bytes(path.read_bytes()[:-1])
    elif damage == 'missing_array':
        (source / 'native.df.u64').unlink()
    else:
        (source / 'manifest.json').unlink()
    with pytest.raises(RuntimeError, match='publication failed'):
        calibration.build_corpus_prior(runtime, prepared, tmp_path / 'rejected', MEASUREMENTS,
            address_cache={}, reuse_prior=source, reuse_prior_sha256=sha)
    assert not runtime.full_calls and not runtime.address_calls
    assert not (tmp_path / 'rejected/priors').exists()


@pytest.mark.parametrize('field', ['native_ids', 'physical_rows', 'base_rows', 'valid_mask', 'write_mask'])
def test_reuse_still_checks_each_full_forward_field(tmp_path, monkeypatch, field):
    prepared, info, _ = fresh_prior(tmp_path)
    forbid_df(monkeypatch)
    runtime = MeasurementRuntime(prepared)
    original = runtime.capture_addresses
    def mismatch(block):
        ids, observed = original(block)
        value = getattr(observed, field)
        return ids, replace(observed, **{field: ~value if value.dtype == torch.bool else value + 1})
    monkeypatch.setattr(runtime, 'capture_addresses', mismatch)
    with pytest.raises(ValueError, match='full backbone'):
        calibration.build_corpus_prior(runtime, prepared, tmp_path / 'rejected', MEASUREMENTS,
            address_cache={}, reuse_prior=tmp_path / 'fresh/priors', reuse_prior_sha256=info['sha256'])
    assert not (tmp_path / 'rejected/prior_reuse_receipt.json').exists()


@pytest.mark.parametrize('config', [dict(reuse_prior='somewhere'), dict(reuse_prior_sha256='a' * 64),
    dict(reuse_prior='somewhere', reuse_prior_sha256='A' * 64),
    dict(reuse_prior='', reuse_prior_sha256='a' * 64)])
def test_reuse_requires_explicit_path_and_external_sha_before_runtime_load(tmp_path, config, monkeypatch):
    def no_runtime(*args, **kwargs):
        raise AssertionError('invalid reuse configuration must fail before model loading')
    monkeypatch.setattr(calibration, 'build_runtime', no_runtime)
    with pytest.raises(ValueError, match='path and explicit'):
        calibration.calibrate({**MEASUREMENTS, **config}, tmp_path / 'out', prepared='unread')


def test_reuse_refuses_existing_destination_and_cleans_only_private_staging(tmp_path, monkeypatch):
    prepared, info, _ = fresh_prior(tmp_path)
    source = tmp_path / 'fresh/priors'
    before = prior_files(source)
    destination = tmp_path / 'existing/priors'
    destination.mkdir(parents=True)
    marker = destination / 'keep.txt'
    marker.write_text('preserve')
    with pytest.raises(RuntimeError, match='already exists'):
        calibration.build_corpus_prior(MeasurementRuntime(prepared), prepared, destination.parent, MEASUREMENTS,
            reuse_prior=source, reuse_prior_sha256=info['sha256'])
    assert marker.read_text() == 'preserve'
    original = os.link
    def failing_link(src, dst, *args, **kwargs):
        if Path(dst).name == 'native.df.u64':
            raise OSError('injected hardlink failure')
        return original(src, dst, *args, **kwargs)
    monkeypatch.setattr(os, 'link', failing_link)
    with pytest.raises(RuntimeError, match='injected hardlink failure'):
        calibration.build_corpus_prior(MeasurementRuntime(prepared), prepared, tmp_path / 'failed', MEASUREMENTS,
            reuse_prior=source, reuse_prior_sha256=info['sha256'])
    assert not list((tmp_path / 'failed').iterdir())
    assert prior_files(source) == before


def test_reuse_checks_replayed_statistics_against_verified_prior(tmp_path):
    prepared, info, _ = fresh_prior(tmp_path)
    source = tmp_path / 'altered-statistics'
    shutil.copytree(tmp_path / 'fresh/priors', source)
    manifest_path = source / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    manifest['statistics']['written_tokens'] += 1
    manifest.pop('payload_sha256')
    sha = _digest(manifest)
    manifest_path.write_bytes(_canonical({**manifest, 'payload_sha256': sha}))
    with pytest.raises(RuntimeError, match='replay statistics differ'):
        calibration.build_corpus_prior(MeasurementRuntime(prepared), prepared, tmp_path / 'rejected', MEASUREMENTS,
            address_cache={}, reuse_prior=source, reuse_prior_sha256=sha)
    assert not (tmp_path / 'rejected/prior_reuse_receipt.json').exists()


def reuse_worker(rank, rendezvous, destination):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=4,
        timeout=timedelta(seconds=180))
    root = Path(destination)
    try:
        original_cache = {}
        fresh = calibration.build_corpus_prior(MeasurementRuntime(root / 'prepared'),
            root / 'prepared', root / 'fresh', MEASUREMENTS, address_cache=original_cache)
        def no_builder(*args, **kwargs):
            raise AssertionError('four-process prior reuse invoked DF construction')
        array_priors.ExternalBlockFrequencyBuilder = no_builder
        runtime, cache = MeasurementRuntime(root / 'prepared'), {}
        reused = calibration.build_corpus_prior(runtime, root / 'prepared', root / 'reused',
            MEASUREMENTS, address_cache=cache, reuse_prior=root / 'fresh/priors',
            reuse_prior_sha256=fresh['sha256'])
        assert reused == fresh and reused['rank_block_counts'] == list(BLOCK_COUNTS)
        assert len(runtime.full_calls) == 1 and cache.keys() == original_cache.keys()
        for block, packet in cache.items():
            for field, value in packet.items():
                expected = original_cache[block][field]
                assert torch.equal(value, expected) if isinstance(value, torch.Tensor) else value == expected
        if rank == 0:
            assert prior_files(root / 'fresh/priors') == prior_files(root / 'reused/priors')
        (root / f'reuse_rank_{rank}.json').write_text(json.dumps({'rank': rank,
            'prior_sha256': reused['sha256'], 'cached_unique_bodies': len(cache),
            'first_full_forward_verified': True, 'df_builder_called': False}), encoding='utf8')
    finally:
        dist.destroy_process_group()


def test_four_process_prior_reuse_preserves_uneven_rank_batches_and_exact_cache(tmp_path):
    make_prepared(tmp_path / 'prepared', large=True)
    mp.spawn(reuse_worker, args=((tmp_path / 'rendezvous').as_uri(), str(tmp_path)), nprocs=4, join=True)
    assert len(list(tmp_path.glob('reuse_rank_*.json'))) == 4
    receipt = json.loads((tmp_path / 'reused/prior_reuse_receipt.json').read_text())
    assert receipt['rank_block_counts'] == list(BLOCK_COUNTS)
    assert receipt['checks']['first_full_forward_five_fields_verified_per_rank']
