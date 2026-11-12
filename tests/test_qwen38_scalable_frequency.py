"""Sorted-run growth bounds and typed online/checkpoint parity, without GPUs."""
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict, FrozenInstanceError, replace
import io
import math

import numpy as np
import pytest
import torch

from looped_delta_ngram.train.qwen38.controller import BudgetController
from looped_delta_ngram.train.qwen38.exposure_index import ExposureIndex, INT64_MAX
from looped_delta_ngram.train.qwen38.frequency import ExposureLedger
from looped_delta_ngram.train.qwen38.long_stream import trajectory_state_dict
from looped_delta_ngram.train.qwen38.online import OnlineMemory
from test_qwen38_long_stream import frozen_plan, seed, session
from test_qwen38_runner import equal_tree
from test_qwen38_writer_online import minimal_events, policy


CONTRACT = "a" * 64


@pytest.fixture(autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def batch(addresses):
    return (np.array([bank == "unigram" for bank, _ in addresses], dtype=np.int8),
            np.array([row for _, row in addresses], dtype=np.int64))


def test_batched_sorted_runs_match_independent_dictionary_with_immutable_snapshots():
    rng = np.random.default_rng(42)
    ledger, oracle, snapshots = ExposureLedger.empty(CONTRACT), {}, []
    for block in range(259):
        addresses = [("native" if code == 0 else "unigram", int(row)) for code, row in
                     zip(rng.integers(0, 2, 79), rng.integers(0, 2048, 79))] if block % 5 else []
        addresses += [("native", INT64_MAX)] if block % 3 else []
        for address in set(addresses):
            oracle[address] = oracle.get(address, 0) + 1
        ledger = ledger.observe_batch(*batch(addresses), block_index=block)
        queries = addresses + [("unigram", INT64_MAX), ("native", 4041)]
        actual = ledger.lookup_counts_batch(*batch(queries)).tolist()
        assert actual == [oracle.get(key, 0) for key in queries]
        if block in (0, 12, 63, 128, 258):
            snapshots.append((ledger, dict(oracle)))
    assert len(ledger.counts) == len(oracle)
    for snapshot, expected in snapshots:
        assert dict(snapshot.counts.items()) == expected
        assert snapshot.counts == expected
    assert ledger.bank_mask == 3


def test_runs_share_untouched_levels_and_cannot_enable_numpy_writes():
    first = ExposureLedger.empty(CONTRACT).observe_batch(*batch([("native", 8)]), block_index=0)
    second = first.observe_batch(*batch([("unigram", 9)]), block_index=1)
    third = second.observe_batch(*batch([("native", 10)]), block_index=2)
    assert third.counts.levels[1] is second.counts.levels[1]
    assert first.counts[("native", 8)] == 1 and len(first.counts) == 1
    for run in (r for r in third.counts.levels if r is not None):
        for name in ("native_rows", "native_counts", "unigram_rows", "unigram_counts"):
            values = getattr(run, name)
            assert not values.flags.writeable
            with pytest.raises(ValueError):
                values.setflags(write=True)
    with pytest.raises(FrozenInstanceError):
        third.counts.levels = ()


def test_materialization_growth_is_n_log_blocks_not_recopying_history_each_block():
    # Exact operation-count proof, not a fragile wall-clock threshold. With
    # disjoint keys each level handles each input record once over the run.
    measurements = []
    for blocks in (64, 128, 256, 512):
        ledger = ExposureLedger.empty(CONTRACT)
        for block in range(blocks):
            ledger = ledger.observe_batch(np.zeros(32, dtype=np.int8),
                np.arange(32 * block, 32 * (block + 1), dtype=np.int64), block_index=block)
        statistics = ledger.storage_statistics()
        records = blocks * 32
        assert statistics["ingested_records"] == records
        assert statistics["stored_records"] == records
        assert statistics["array_bytes"] == 16 * records
        assert statistics["materialized_records"] == records * (1 + int(math.log2(blocks)))
        assert statistics["merge_input_records"] == records * int(math.log2(blocks))
        assert statistics["level_count"] <= blocks.bit_length()
        assert statistics["nonempty_runs"] == 1
        measurements.append(statistics["materialized_records"])
    assert all(later / earlier < 2.3 for earlier, later in zip(measurements, measurements[1:]))


@pytest.mark.parametrize("kappa", [math.nextafter(0., 1.), .125, 1024., 1e308])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_batched_frequency_matches_independent_integer_ratio_oracle(kappa, dtype):
    ledger = ExposureLedger.empty(CONTRACT, kappa)
    queries = [("native", 7), ("unigram", 7), ("native", 10), ("unigram", 7)]
    p0 = torch.tensor([.1, .3, 0., .7], dtype=dtype, requires_grad=True)
    empty = ledger.estimate_batch(*batch(queries), p0)
    torch.testing.assert_close(empty.posterior, p0.detach(), rtol=0, atol=0)
    oracle = {}
    for block in range(17):
        exposed = [queries[0]] + ([queries[1], queries[1]] if block % 3 else [])
        for address in set(exposed):
            oracle[address] = oracle.get(address, 0) + 1
        ledger = ledger.observe_batch(*batch(exposed), block_index=block)
    numerator, scale = kappa.as_integer_ratio()
    denominator = numerator + 17 * scale
    expected = (numerator / denominator) * p0.detach() + torch.tensor(
        [(oracle.get(address, 0) * scale) / denominator for address in queries], dtype=dtype)
    actual = ledger.estimate_batch(*batch(queries), p0)
    torch.testing.assert_close(actual.posterior, expected, rtol=2e-7 if dtype == torch.float32 else 3e-16, atol=0)
    torch.testing.assert_close(actual.effective, torch.maximum(expected, p0.detach()),
                               rtol=2e-7 if dtype == torch.float32 else 3e-16, atol=0)
    assert actual.posterior.grad_fn is None and not actual.posterior.requires_grad


def _forbidden(*args, **kwargs):
    raise AssertionError("the scalable path attempted per-address mapping materialization")


def test_hot_controller_path_never_iterates_or_compacts_full_history(monkeypatch):
    controller = BudgetController.empty(contract_sha256=CONTRACT, budget=.5)
    for block in range(13):
        controller = replace(controller, ledger=controller.ledger.observe_batch(
            np.zeros(128, dtype=np.int8), np.arange(block * 128, (block + 1) * 128, dtype=np.int64), block_index=block))
    monkeypatch.setattr(ExposureIndex, "items", _forbidden)
    monkeypatch.setattr(ExposureIndex, "__iter__", _forbidden)
    monkeypatch.setattr(ExposureIndex, "compact", _forbidden)
    rows = torch.arange(2000, dtype=torch.int64)
    banks = torch.zeros_like(rows, dtype=torch.int8)
    result = controller.apply_block_batch(banks[-2:], rows[-2:], banks, rows,
        torch.linspace(-1., 1., 2000, requires_grad=True), torch.full((2000,), .0001, dtype=torch.float64),
        block_index=13)
    assert result.controller.ledger.block_count == 14 and len(result.addresses) == 2000
    assert result.controller.ledger.lookup_counts_batch(banks[-2:], rows[-2:]).tolist() == [1, 1]
    result.mask.square().sum().backward()


class BatchedPriors(Mapping):
    def __init__(self):
        self.calls = []

    def __len__(self):
        raise AssertionError("do not enumerate the prior namespace")

    __iter__ = _forbidden
    __getitem__ = _forbidden

    def lookup_batch(self, banks, rows):
        self.calls.append((banks.detach().clone(), rows.detach().clone()))
        return .02 + (rows.double() % 17) * .001 + banks.double() * .01


def test_online_only_looks_up_new_priors_and_no_full_active_python_address_conversion(monkeypatch):
    state = OnlineMemory.empty(policy(100.))
    priors = BatchedPriors()
    events = minimal_events([7] * 64, native_rows=list(range(1, 65)), token_rows=list(range(64)))
    with monkeypatch.context() as guard:
        guard.setattr(ExposureIndex, "items", _forbidden)
        guard.setattr(ExposureIndex, "__iter__", _forbidden)
        original_tolist = torch.Tensor.tolist
        def bounded_tolist(value):
            assert value.numel() <= 1, "only the source-lane owner list may enter Python"
            return original_tolist(value)
        guard.setattr(torch.Tensor, "tolist", bounded_tolist)
        state = state.apply_block(events, block_indices={7: 0}, prior_probabilities=priors,
                                  prior_contract_sha256=CONTRACT).state
        assert sum(len(rows) for _, rows in priors.calls) == 128
        before = state
        state = state.apply_block(events, block_indices={7: 1}, prior_probabilities=priors,
                                  prior_contract_sha256=CONTRACT).state
        assert sum(len(rows) for _, rows in priors.calls) == 128
        new = minimal_events([7, 7], native_rows=[64, 65], token_rows=[63, 64])
        state = state.apply_block(new, block_indices={7: 2}, prior_probabilities=priors,
                                  prior_contract_sha256=CONTRACT).state
        assert sum(len(rows) for _, rows in priors.calls) == 130
    for name in ("native", "unigram"):
        prior_bank, next_bank = getattr(before, name), getattr(state, name)
        assert prior_bank.priors.dtype == torch.float64 and not prior_bank.priors.requires_grad
        torch.testing.assert_close(next_bank.priors[:64], prior_bank.priors, rtol=0, atol=0)
        assert prior_bank.rows.counts.tolist() == [1] * 64
    with pytest.raises(ValueError, match="identity"):
        state.apply_block(new, block_indices={7: 3}, prior_probabilities=priors, prior_contract_sha256="c" * 64)


def test_pruning_drops_cached_prior_but_rebirth_retains_independent_exposure():
    state = OnlineMemory.empty(policy(0.))
    priors = BatchedPriors()
    for block in range(3):
        state = state.apply_block(minimal_events([0]), block_indices={0: block},
            prior_probabilities=priors, prior_contract_sha256=CONTRACT).state
        assert state.native.priors.numel() == state.unigram.priors.numel() == 0
        assert not len(state.native.rows) and not len(state.unigram.rows)
    assert sum(len(rows) for _, rows in priors.calls) == 6
    controller = state.controllers[(0, "shared")]
    assert controller.ledger.lookup_counts_batch(*batch([("native", 1), ("unigram", 0)])).tolist() == [3, 3]


def test_typed_checkpoint_roundtrip_and_continuation_without_python_count_records(monkeypatch):
    ledger = ExposureLedger.empty(CONTRACT)
    for block in range(31):
        ledger = ledger.observe_batch(*batch([("native", block), ("unigram", block // 3)]), block_index=block)
    expected = dict(ledger.counts.items())
    monkeypatch.setattr(ExposureIndex, "items", _forbidden)
    monkeypatch.setattr(ExposureIndex, "__iter__", _forbidden)
    monkeypatch.setattr(ExposureLedger, "state_dict", _forbidden)
    state = ledger.tensor_state_dict()
    assert set(state["counts"]) == {"native_rows", "native_counts", "unigram_rows", "unigram_counts"}
    assert all(isinstance(value, torch.Tensor) and value.dtype == torch.int64 for value in state["counts"].values())
    buffer = io.BytesIO()
    torch.save(state, buffer)
    buffer.seek(0)
    restored = ExposureLedger.from_tensor_state_dict(torch.load(buffer, weights_only=True),
                                                     expected_contract_sha256=CONTRACT)
    queries = list(expected)
    assert restored.lookup_counts_batch(*batch(queries)).tolist() == [expected[key] for key in queries]
    for block in range(31, 48):
        args = batch([("native", block), ("unigram", block // 3)])
        ledger, restored = (current.observe_batch(*args, block_index=block) for current in (ledger, restored))
        p0 = torch.full((len(queries),), .01, dtype=torch.float64)
        torch.testing.assert_close(ledger.estimate_batch(*batch(queries), p0).posterior,
                                   restored.estimate_batch(*batch(queries), p0).posterior, rtol=0, atol=0)
    state["counts"]["native_counts"].fill_(999)
    assert restored.lookup_counts_batch(*batch([("native", 0)])).item() == 1


@pytest.mark.parametrize("bad", ["schema", "duplicate", "order", "negative", "count", "zero", "dtype", "shape", "bank"])
def test_typed_checkpoint_rejects_corruption_without_reinterpreting_rows(bad):
    ledger = ExposureLedger.empty(CONTRACT).observe_batch(*batch([("native", 1), ("native", 3)]), block_index=0)
    state = ledger.tensor_state_dict()
    arrays = state["counts"]
    if bad == "schema": state["schema"] = "qwen38_exposure_ledger_v1"
    elif bad == "duplicate": arrays["native_rows"][1] = 1
    elif bad == "order": arrays["native_rows"] = arrays["native_rows"].flip(0)
    elif bad == "negative": arrays["native_rows"][0] = -1
    elif bad == "count": arrays["native_counts"][0] = 2
    elif bad == "zero": arrays["native_counts"][0] = 0
    elif bad == "dtype": arrays["native_rows"] = arrays["native_rows"].int()
    elif bad == "shape": arrays["native_rows"] = arrays["native_rows"][None]
    else: arrays["other_rows"] = arrays.pop("unigram_rows")
    with pytest.raises(ValueError):
        ExposureLedger.from_tensor_state_dict(state, expected_contract_sha256=CONTRACT)
    assert ledger.counts[("native", 1)] == 1


@pytest.mark.parametrize("mode", ["direct", "streaming"])
def test_production_tbptt_resume_uses_typed_counts_and_preserves_cached_priors(tmp_path, monkeypatch, mode):
    seed()
    run = session(mode, plan=frozen_plan(cycles=1, writes=1))
    run.step()
    monkeypatch.setattr(ExposureLedger, "state_dict", _forbidden)
    monkeypatch.setattr(ExposureIndex, "items", _forbidden)
    monkeypatch.setattr(ExposureIndex, "__iter__", _forbidden)
    path = run.save(tmp_path / "typed.pt")
    expected_summary = asdict(run.step())
    expected_model, expected_optimizer = deepcopy(run.module.state_dict()), deepcopy(run.optimizer.state_dict())
    expected_states = {name: trajectory_state_dict(value) for name, value in run.states.items()}
    restored = session(mode, plan=frozen_plan(cycles=1, writes=1))
    restored.restore(path)
    assert asdict(restored.step()) == expected_summary
    equal_tree(restored.module.state_dict(), expected_model)
    equal_tree(restored.optimizer.state_dict(), expected_optimizer)
    equal_tree({name: trajectory_state_dict(value) for name, value in restored.states.items()}, expected_states)
    for value in restored.states.values():
        assert value.memory.native.priors.dtype == torch.float64
        assert value.memory.native.priors.grad_fn is None


def test_tbptt_steps_validate_only_current_window_and_restore_replays_once(tmp_path, monkeypatch):
    from looped_delta_ngram.train.qwen38.long_stream import FrozenLongStreamPlan
    seed()
    run = session(plan=frozen_plan(cycles=2, writes=1))
    original_replay = FrozenLongStreamPlan.expected_owners
    original_change = FrozenLongStreamPlan.expected_owner_changes
    replays, windows = [], []
    def replay(plan, completed, history):
        replays.append(completed)
        return original_replay(plan, completed, history)
    def change(plan, index, known, history):
        windows.append(index)
        return original_change(plan, index, known, history)
    monkeypatch.setattr(FrozenLongStreamPlan, "expected_owners", replay)
    monkeypatch.setattr(FrozenLongStreamPlan, "expected_owner_changes", change)
    for _ in range(7):
        run.step()
    assert windows == list(range(7)) and not replays
    assert len(run._expected) == len(run.states) == 5
    path = run.save(tmp_path / "once.pt")
    assert windows == list(range(7)) and not replays
    restored = session(plan=frozen_plan(cycles=2, writes=1))
    restored.restore(path)
    assert replays == [7] and windows == list(range(7)) * 2
    restored.step()
    assert replays == [7] and windows[-1] == 7
