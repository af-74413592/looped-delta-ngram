"""Offline CPU regressions for retained write storage and the fast decode guard."""
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from looped_delta_ngram.qwen8b.evaluation import fast_paths
from looped_delta_ngram.common.addressing import DictKeyFrequency, TokenNormalizer
from looped_delta_ngram.qwen8b.bucket_delta.config import MemoryConfig
from looped_delta_ngram.qwen8b.bucket_delta.memory import BucketMemory, MemoryState, RowState
from looped_delta_ngram.qwen8b.mean_slot import runner as mean_runner
from looped_delta_ngram.qwen8b.mean_slot.memory import MeanSlotState


PAYLOAD = ("matrix", "occupancy", "mean", "event_counts")


def _wave(n):
    """Materialize all four batched tensors with the formal 8B storage layout."""
    matrix = torch.zeros(n, 2, 130, 32)
    occupancy = torch.zeros(n, 2, 32, 32)
    mean = torch.zeros(n, 2, 129)
    counts = torch.arange(n * 2).reshape(n, 2)
    return [RowState((str(i),), matrix[i], 1, 1., 0.01, torch.tensor(0.), torch.tensor(1.),
                     occupancy[i], mean[i], counts[i]) for i in range(n)]


def test_compact_only_updates_surviving_rows_and_deduplicates_shared_storage():
    a, b, c, d = [(0, i) for i in range(4)]
    assert fast_paths.bucket_storage_stats(MemoryState()) == {
        "logical_bytes": 0, "storage_bytes": 0, "storage_ratio": 0.0}
    previous = MemoryState(rows={a: _wave(1)[0], b: _wave(1)[0], c: _wave(1)[0]})
    wave = _wave(8)
    # a gets only a new budget mask; b is replaced with the same block count;
    # c was pruned; d is new. Two retained slices share one eight-row wave.
    masked = replace(previous.rows[a], mask=torch.tensor(.25))
    updated = MemoryState(rows={a: masked, b: wave[2], d: wave[7]},
                          collision_replacements=1, pruned_rows=1, write_blocks=3)
    before = fast_paths.bucket_storage_stats(updated)
    assert before == {"logical_bytes": 3 * 42520, "storage_bytes": 9 * 42520, "storage_ratio": 3.0}
    result = fast_paths.compact_bucket_write(previous, updated)
    assert result.rows.keys() == {a, b, d}
    assert (result.collision_replacements, result.pruned_rows, result.write_blocks) == (1, 1, 3)
    assert result.rows[a] is masked
    assert previous.rows[a].mask.item() == 1.
    assert fast_paths.bucket_storage_stats(updated) == before
    assert fast_paths.bucket_storage_stats(result) == {
        "logical_bytes": 3 * 42520, "storage_bytes": 3 * 42520, "storage_ratio": 1.0}
    for key in (b, d):
        assert result.rows[key].mask is updated.rows[key].mask
        for field in PAYLOAD:
            old = getattr(updated.rows[key], field)
            new = getattr(result.rows[key], field)
            assert torch.equal(old, new)
            assert new.untyped_storage().data_ptr() != old.untyped_storage().data_ptr()
    assert fast_paths.compact_bucket_write(result, result) is result


@pytest.mark.parametrize("fast", [False, True])
@torch.no_grad()
def test_compact_actual_bucket_writes_preserve_continuation(fast):
    """Use the real native wave writer, with and without the replace shortcut."""
    normalizer = TokenNormalizer(pieces={i: str(i) for i in range(25)})
    config = MemoryConfig(hidden_size=16, writer_width=12, head_dim=4, value_dim=12,
                          key_dim=4, buckets=41, cap_max=4., cap_frequency_scale=.1)
    memory = BucketMemory(config, normalizer, DictKeyFrequency(1000, {})).eval()
    native = memory.empty()
    compact = memory.empty()
    rng = torch.Generator().manual_seed(17)
    if fast:
        fast_paths.install_bucket_delta()
    try:
        for i in range(2, 22):
            tokens = [0, 1, i, 1, 0, 1, 0]
            features = torch.randn(len(tokens), 64, generator=rng)
            successors = torch.randn(len(tokens), 16, generator=rng)
            hidden = torch.randn(len(tokens), 16, generator=rng)
            native = memory.write(native, tokens, features, successors, key_hidden=hidden).state
            updated = memory.write(compact, tokens, features, successors, key_hidden=hidden).state
            compact = fast_paths.compact_bucket_write(compact, updated)
            assert fast_paths.bucket_storage_stats(compact)["storage_ratio"] == 1.
            assert compact.rows.keys() == native.rows.keys()
        assert native.collision_replacements > 0
        assert fast_paths.bucket_storage_stats(native)["storage_ratio"] > 1.
        for key, row in native.rows.items():
            other = compact.rows[key]
            assert (other.key, other.blocks, other.cap, other.frequency) == (
                row.key, row.blocks, row.cap, row.frequency)
            for field in (*PAYLOAD, "mask", "score"):
                assert torch.equal(getattr(row, field), getattr(other, field))
    finally:
        if fast:
            fast_paths.uninstall_bucket_delta()


@pytest.fixture
def guarded_state():
    runner = SimpleNamespace(memory=SimpleNamespace(frequencies=None))
    state = MeanSlotState()
    for i in range(2):
        row = (0, i)
        state.delta[row] = torch.tensor([i + 1.])
        state.scores[row] = torch.tensor(i + .5)
        state.masks[row] = torch.tensor(1. / (i + 1))
        state.counts[row] = i + 1
        state.row_keys[row] = (str(i),)
        state.row_caps[row] = 2. + i
    fast_paths.install_mean_slot(runner)
    try:
        yield state
    finally:
        fast_paths.uninstall_mean_slot(runner)


@pytest.mark.parametrize("field", ["delta", "scores", "masks", "counts", "row_keys", "row_caps"])
def test_guard_detects_swapped_bindings(guarded_state, field):
    original = mean_runner.state_fingerprint(guarded_state)
    assert mean_runner.state_fingerprint(guarded_state) == original
    table = getattr(guarded_state, field)
    a, b = table
    table[a], table[b] = table[b], table[a]
    assert mean_runner.state_fingerprint(guarded_state) != original


def test_guard_detects_changes_in_place_and_rebindings(guarded_state):
    state = guarded_state
    fingerprint = mean_runner.state_fingerprint
    key = (0, 0)
    original = fingerprint(state)
    state.counts[key] += 1
    assert fingerprint(state) != original
    original = fingerprint(state)
    state.delta[key].add_(1)
    assert fingerprint(state) != original
    original = fingerprint(state)
    state.delta[key] = state.delta[key].view_as(state.delta[key])
    assert fingerprint(state) != original
    original = fingerprint(state)
    state.row_keys = dict(state.row_keys)
    assert fingerprint(state) != original


def test_mean_slot_load_clones_per_row_storage(tmp_path):
    from looped_delta_ngram.qwen8b.evaluation.chain import MeanSlotChain
    adapter = MeanSlotChain.__new__(MeanSlotChain)
    adapter.device = torch.device("cpu")
    state = MeanSlotState(owner="eval")
    for i in range(4):
        row = (0, i)
        state.delta[row] = torch.full((16,), float(i + 1))
        state.scores[row] = torch.tensor(float(i))
        state.masks[row] = torch.tensor(1.0)
        state.row_keys[row] = (str(i),)
        state.counts[row] = i + 1
        state.row_caps[row] = 2.0
    path = tmp_path / "state.pt"
    expected_sha = adapter.save(state, path)
    loaded = adapter.load(path)
    assert adapter.save(loaded) == expected_sha
    delta_ptrs = {t.untyped_storage().data_ptr() for t in loaded.delta.values()}
    score_ptrs = {t.untyped_storage().data_ptr() for t in loaded.scores.values()}
    mask_ptrs = {t.untyped_storage().data_ptr() for t in loaded.masks.values()}
    assert len(delta_ptrs) == len(score_ptrs) == len(mask_ptrs) == 4
    assert all(t.untyped_storage().nbytes() == t.nbytes for t in loaded.delta.values())
