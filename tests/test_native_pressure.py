"""Budget diagnostics use actual prior artifacts and the existing frequency core."""
import builtins
import copy
import gzip
import io
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from looped_delta_ngram.qwen38.mean_slot import pressure
from looped_delta_ngram.qwen38.mean_slot.array_priors import ExternalBlockFrequencyBuilder
from looped_delta_ngram.qwen38.mean_slot.controller import BudgetController
from looped_delta_ngram.qwen38.mean_slot.data import FrozenTokenizedData, StreamRecipe, TokenizedQA, TokenizedRaw
from looped_delta_ngram.qwen38.mean_slot.native_capture import NativeBaseObservation
from looped_delta_ngram.qwen38.mean_slot.priors import PriorContract
from looped_delta_ngram.qwen38.mean_slot.schedule import WriteBlock, make_raw_trajectory


def _packet(body):
    # The fixture deliberately collides token IDs modulo three within each
    # physical head, and includes a readable prefix that is never exposed.
    ids = torch.tensor([[511, *body]], dtype=torch.int64)
    offsets = torch.arange(16, dtype=torch.int64) * 5
    native = offsets + (ids[..., None] + torch.arange(16)) % 3
    valid = torch.ones_like(ids, dtype=torch.bool)
    write = valid.clone()
    write[:, 0] = False
    return dict(input_ids=ids, native_ids=native, physical_rows=native + 1,
                owner_ids=torch.tensor([0]), valid_mask=valid, write_mask=write,
                native_dtype=torch.bfloat16, lookup_backend='device', mode='evidence')


def _prior(tmp_path, blocks, corpus_sha='a' * 64):
    contract = PriorContract(model_sha256='b' * 64, tokenizer_sha256='c' * 64,
        corpus_sha256=corpus_sha, framing_sha256='d' * 64, address_layout_sha256='e' * 64,
        write_mask_sha256='f' * 64, block_size=128, tail_policy='include', empty_policy='reject',
        native_capacity=80, head_offsets=tuple(range(0, 80, 5)), head_vocab_sizes=(5,) * 16,
        vocab_size=512, padding_token_id=None, alpha=1., beta=3.)
    cache = {tuple(body): _packet(body) for body in blocks}
    with ExternalBlockFrequencyBuilder(contract, tmp_path / 'workspace') as builder:
        for body in blocks:
            packet = cache[tuple(body)]
            observed = NativeBaseObservation(base_rows=torch.empty(0),
                **{key: value for key, value in packet.items() if key != 'input_ids'})
            builder.observe(observed, packet['input_ids'], contract_sha256=contract.sha256,
                            real_lanes=torch.ones(1, dtype=torch.bool))
        artifact = builder.finish(tmp_path / 'priors')
    return artifact, cache


def test_terminal_pressure_matches_existing_unpruned_controller_with_repeats_and_collisions(tmp_path):
    corpus = [(0, 0, 1, 2), (0,), (0,), (3,), (4,)]
    trajectory = [(0, 1, 1), (1, 1), (2, 3)]
    prior, cache = _prior(tmp_path, corpus)
    cache.update({tuple(body): _packet(body) for body in trajectory})
    try:
        actual = pressure.trajectory_pressure(trajectory, prior, cache)
        controller = BudgetController.empty(contract_sha256=prior.sha256, budget=10000., kappa=1024.)
        active = set()
        for index, body in enumerate(trajectory):
            packet = cache[tuple(body)]
            native = packet['physical_rows'][packet['write_mask']].reshape(-1).numpy()
            unigram = packet['input_ids'][packet['write_mask']].numpy()
            rows = np.concatenate((native, unigram))
            banks = np.concatenate((np.zeros(len(native), dtype=np.int8), np.ones(len(unigram), dtype=np.int8)))
            active.update(zip(map(int, banks), map(int, rows)))
            candidates = sorted(active)
            candidate_banks = np.asarray([bank for bank, _ in candidates], dtype=np.int8)
            candidate_rows = np.asarray([row for _, row in candidates], dtype=np.int64)
            p0 = prior.lookup_batch(torch.from_numpy(candidate_banks), torch.from_numpy(candidate_rows))
            application = controller.apply_block_batch(banks, rows, candidate_banks, candidate_rows,
                torch.ones(len(candidates)), p0, block_index=index)
            controller = application.controller
            assert torch.equal(application.mask, torch.ones(len(candidates)))
        expected = application.frequencies.effective
        assert actual['write_blocks'] == 3 and actual['written_tokens'] == 7
        assert actual['unique_native_rows'] == 16 * 3
        assert actual['unique_unigram_rows'] == 4  # readable prefix511 is absent
        assert actual['unique_active_rows'] == 52
        assert actual['F_total'] == float(expected.sum())
        assert actual['F_native'] == float(expected[:48].sum())
        assert actual['F_unigram'] == float(expected[48:].sum())
        assert actual['unique_native_rows_by_head'] == [3] * 16
        assert sum(actual['F_native_by_head']) == pytest.approx(actual['F_native'], abs=1e-13)
        # Token repetition and physical collisions never multiply block exposure.
        assert controller.ledger.counts[('unigram', 1)] == 2
        assert controller.ledger.counts[('native', 1)] == 2  # token0 then colliding token3
        count = controller.ledger.lookup_counts_batch(candidate_banks, candidate_rows).double()
        manual = torch.maximum(p0, (1024. * p0 + count) / 1027.)
        assert torch.allclose(expected, manual, atol=1e-15, rtol=1e-15)
        assert bool((expected == p0).any()) and bool((expected > p0).any())
        # Independent owners restart; an intervening trajectory cannot carry N/c.
        pressure.trajectory_pressure([(0,)] * 12, prior, cache)
        assert pressure.trajectory_pressure(trajectory, prior, cache) == actual
    finally:
        prior.close()


@pytest.mark.parametrize('failure', ['missing', 'body', 'mask', 'head', 'base_rows'])
def test_pressure_rejects_missing_or_wrong_native_cache_without_fabricating_addresses(tmp_path, failure):
    prior, cache = _prior(tmp_path, [(0, 1)])
    cache = copy.deepcopy(cache)
    if failure == 'missing':
        cache.clear()
    elif failure == 'body':
        cache[(0, 1)]['input_ids'][0, 1] = 9
    elif failure == 'mask':
        cache[(0, 1)]['valid_mask'][0, 1] = False
    elif failure == 'head':
        cache[(0, 1)]['physical_rows'][0, 1, 0] = 6
    else:
        cache[(0, 1)]['base_rows'] = torch.zeros(1, 3, 16, 160)
    try:
        with pytest.raises(ValueError):
            pressure.trajectory_pressure([(0, 1)], prior, cache)
    finally:
        prior.close()


def _prepared(tmp_path):
    root = tmp_path / 'prepared'
    root.mkdir()
    datasets, blocks, files = [], [], {}
    for rank in range(4):
        world = ('corpus:babi:qa1:train:shared:pressure:F_le_5' if rank < 2 else
                 'corpus:babi:qa1:train:small:pressure:F_le_5' if rank == 2 else
                 'corpus:hotpot:train:natural')
        source = ((0, 1, 2), (2, 3)) if rank < 2 else ((0,),) if rank == 2 else ((4, 3),)
        qa = TokenizedQA(f'qa-{rank}', world, source, (250,), (251,))
        raw = TokenizedRaw(f'raw-{rank}', tuple((rank + index) % 7 for index in range(1536)) + (250 + rank,) * 512)
        data = FrozenTokenizedData((qa,), (raw,))
        datasets.append(data)
        blocks.extend(source)
        blocks.extend(operation.token_ids for operation in make_raw_trajectory(raw.id, raw.token_ids).operations
                      if isinstance(operation, WriteBlock))
        name = f'rank_{rank}.json.gz'
        (root / name).write_bytes(gzip.compress(json.dumps({'qa': [qa._content()], 'raw': [raw._content()]}).encode(), mtime=0))
        files[name] = {'bytes': (root / name).stat().st_size, 'sha256': pressure._file_sha(root / name)}
    for name in ('val.json.gz', 'test.json.gz', 'drift.json.gz', 'raw_validation.json.gz'):
        (root / name).write_bytes(b'holdout content must never be opened')
        files[name] = {'bytes': (root / name).stat().st_size, 'sha256': pressure._file_sha(root / name)}
    recipe = StreamRecipe(seed=17, order='fixed', exhaustion='cycle', raw_prefix_tokens=128, qa_trajectories_per_update=1)
    manifest = {'schema': 'native_mean_slot_prepared', 'dataset_sha256_by_rank': [data.sha256 for data in datasets],
                'files': files, 'recipe': recipe.state_dict(), 'recipe_sha256': recipe.sha256}
    manifest['binding_sha256'] = pressure._canonical(manifest)
    (root / 'prepared.json').write_text(json.dumps(manifest), encoding='utf8')
    prior, cache = _prior(tmp_path, blocks, pressure._file_sha(root / 'prepared.json'))
    return root, prior, cache, datasets


def test_report_reads_only_train_keeps_occurrence_weights_and_raw_twelve_writes(tmp_path, monkeypatch):
    root, prior, cache, datasets = _prepared(tmp_path)
    forbidden = {'val.json.gz', 'test.json.gz', 'drift.json.gz', 'raw_validation.json.gz'}
    opened = []
    def guard(original):
        def checked(path, *args, **kwargs):
            if isinstance(path, (str, Path)):
                name = Path(path).name
                opened.append(name)
                assert name not in forbidden, 'pressure must never read holdout contents'
            return original(path, *args, **kwargs)
        return checked
    monkeypatch.setattr(builtins, 'open', guard(builtins.open))
    monkeypatch.setattr(io, 'open', guard(io.open))
    norms = torch.arange(2 * 128 * 16, dtype=torch.float32).reshape(256, 16) / 100.
    try:
        result = pressure.build_pressure_report(root, prior, cache, norms)
        assert set(result['measurement']['read_files']) == {'prepared.json', *[f'rank_{rank}.json.gz' for rank in range(4)]}
        assert not (set(opened) & forbidden)
        assert result['totals']['qa_trajectories'] == 4 and result['totals']['qa_worlds'] == 3
        assert result['totals']['raw_trajectories'] == 4
        assert result['totals']['source_block_occurrences'] == prior.block_count == 54
        assert result['overall']['raw']['write_blocks']['min'] == result['overall']['raw']['write_blocks']['max'] == 12
        babi = next(group for group in result['groups'] if group['family'] == 'babi_qa1')
        assert babi['trajectories'] == 3 and babi['pressure_band'] == 'F_le_5'
        large = pressure.trajectory_pressure(datasets[0].qa[0].source_blocks, prior, cache)['F_total']
        small = pressure.trajectory_pressure(datasets[2].qa[0].source_blocks, prior, cache)['F_total']
        assert large > small and babi['unpruned_F']['total']['p50'] == large
        assert babi['unpruned_F']['total']['p10'] == pytest.approx(np.quantile([large, large, small], .1))
        assert result['native_t0_l2']['source_blocks'] == 2
        assert result == pressure.build_pressure_report(root, prior, cache, norms)
        assert result['report_identity_sha256'] == pressure._canonical({key: value for key, value in result.items() if key != 'report_identity_sha256'})
    finally:
        prior.close()


def test_report_rejects_changed_train_bytes(tmp_path):
    root, prior, cache, _ = _prepared(tmp_path)
    with (root / 'rank_2.json.gz').open('ab') as stream:
        stream.write(b'changed')
    try:
        with pytest.raises(ValueError, match='TRAIN rank bytes'):
            pressure.build_pressure_report(root, prior, cache)
    finally:
        prior.close()


def test_public_training_reader_needs_only_its_bound_rank_and_manifest(tmp_path):
    root, prior, _, datasets = _prepared(tmp_path)
    prior.close()
    # A CPU calibration staging directory may deliberately omit all holdouts
    # and other owners while retaining their hashes in its immutable manifest.
    for path in root.iterdir():
        if path.name not in ('prepared.json', 'rank_2.json.gz'):
            path.unlink()
    actual = pressure.load_training_data(root, 2)
    assert actual == datasets[2] and actual.sha256 == datasets[2].sha256
    for rank in (True, False, -1, 4, '2', 2., None):
        with pytest.raises(ValueError, match='zero through three'):
            pressure.load_training_data(root, rank)
    with (root / 'rank_2.json.gz').open('ab') as stream:
        stream.write(b'changed')
    with pytest.raises(ValueError, match='TRAIN rank bytes'):
        pressure.load_training_data(root, 2)


@pytest.mark.parametrize(('identifier', 'family', 'band'), [
    ('corpus:facts:babi:qa1:train:story:base:pressure:F_le_5', 'babi_qa1', 'F_le_5'),
    ('corpus:facts:babi:qa2:train:story:base:pressure:F_gt_5_le_10', 'babi_qa2', 'F_gt_5_le_10'),
    ('corpus:slot-retention:world:base:pressure:F_gt_10_le_20', 'controlled_relation_time', 'F_gt_10_le_20'),
    ('corpus:slot-retention:world:base:pressure:F_gt_20', 'controlled_relation_time', 'F_gt_20'),
    ('corpus:facts:hotpot:document:base', 'hotpotqa', 'natural_multiqa_without_pressure'),
    *[(f'corpus:{family}:train:world:base', family, 'without_pressure') for family in
      ('simple_color', 'broad_color', 'multi_attribute', 'many_fact', 'latest_value')],
    ('corpus:unregistered:world', 'unknown', 'without_pressure'),
    ('corpus:hotpot:world:pressure:unregistered', 'hotpotqa', 'unknown_pressure'),
])
def test_grouping_uses_semantic_world_components(identifier, family, band):
    assert pressure.qa_group(identifier) == (family, band)


def test_native_t0_norm_statistics_are_per_head_and_global_observations():
    norms = torch.arange(128, dtype=torch.float32)[:, None] + torch.arange(16, dtype=torch.float32)[None, :] * 1000
    result = pressure.summarize_native_t0_norms(norms)
    assert result['source_blocks'] == 1 and result['body_positions_per_head'] == 128
    assert result['total_row_observations'] == 2048
    assert result['by_head'][0]['p10'] == pytest.approx(12.7)
    assert result['by_head'][15]['p99'] == pytest.approx(15125.73)
    assert result['global']['min'] == 0 and result['global']['max'] == 15127
    assert result['global']['p50'] == pytest.approx(np.quantile(norms.numpy(), .5))
    assert 'p95' not in result['global']
    for bad in (norms[:, :15], norms[:127], norms.clone().fill_(float('nan')), -torch.ones_like(norms)):
        with pytest.raises(ValueError, match='native T0 norms'):
            pressure.summarize_native_t0_norms(bad)
