"""CPU tests for stream-local exposure metadata and frozen-prior smoothing."""
from copy import deepcopy
from dataclasses import FrozenInstanceError
import io
import json
import math

import pytest
import torch

from looped_delta_ngram.train.qwen38.frequency import ExposureLedger
from looped_delta_ngram.train.qwen38.state import ActiveRowBank, ZERO_BASE_BIAS_CORRECTED_EMA


CONTRACT = "ab" * 32
NATIVE = ("native", 7)
UNIGRAM = ("unigram", 7)


def test_exposure_counts_deduplicate_blocks_and_separate_namespaces():
    empty = ExposureLedger.empty(CONTRACT)
    first = empty.observe_block([NATIVE] * 128 + [UNIGRAM], block_index=0)
    second = first.observe_block([NATIVE] * 5, block_index=1)
    assert dict(empty.counts) == {} and empty.block_count == 0
    assert dict(first.counts) == {NATIVE: 1, UNIGRAM: 1}
    assert dict(second.counts) == {NATIVE: 2, UNIGRAM: 1}
    assert second.block_count == 2
    assert first.block_count == 1


def test_independent_streams_and_empty_blocks_use_actual_arrival_count():
    owner_a = ExposureLedger.empty(CONTRACT)
    owner_b = ExposureLedger.empty(CONTRACT)
    owner_a = owner_a.observe_block([NATIVE] * 129, block_index=0)
    owner_a = owner_a.observe_block([], block_index=1)
    owner_b = owner_b.observe_block([UNIGRAM], block_index=0)
    assert owner_a.block_count == 2 and owner_b.block_count == 1
    assert dict(owner_a.counts) == {NATIVE: 1}
    assert dict(owner_b.counts) == {UNIGRAM: 1}
    result = owner_a.estimate([NATIVE, UNIGRAM], torch.tensor([0., 0.]))
    torch.testing.assert_close(result.posterior, torch.tensor([1 / 1026, 0.]))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_kappa_1024_has_half_prior_half_empirical_weight_at_1024_blocks(dtype):
    ledger = ExposureLedger.empty(CONTRACT)
    for index in range(1024):
        ledger = ledger.observe_block([NATIVE] if index < 768 else [], block_index=index)
    priors = torch.tensor([.125, .75], dtype=dtype, requires_grad=True)
    result = ledger.estimate([NATIVE, UNIGRAM], priors)
    torch.testing.assert_close(result.posterior, torch.tensor([.4375, .375], dtype=dtype),
                               rtol=0, atol=0)
    torch.testing.assert_close(result.effective, torch.tensor([.4375, .75], dtype=dtype),
                               rtol=0, atol=0)
    assert result.posterior.dtype == result.effective.dtype == priors.dtype
    assert result.posterior.device == result.effective.device == priors.device
    assert not result.posterior.requires_grad and result.posterior.grad_fn is None
    assert not result.effective.requires_grad and result.effective.grad_fn is None
    assert priors.requires_grad and priors.grad is None


def test_unseen_addresses_use_prior_floor_and_repeated_queries_keep_order():
    ledger = ExposureLedger.empty(CONTRACT, kappa=2)
    ledger = ledger.observe_block([NATIVE], block_index=0).observe_block([], block_index=1)
    priors = torch.tensor([.8, .1, .8], dtype=torch.float64)
    result = ledger.estimate([UNIGRAM, NATIVE, UNIGRAM], priors)
    torch.testing.assert_close(result.posterior, torch.tensor([.4, .3, .4], dtype=torch.float64))
    torch.testing.assert_close(result.effective, torch.tensor([.8, .3, .8], dtype=torch.float64))
    empty = ExposureLedger.empty(CONTRACT).estimate([], torch.empty(0))
    assert empty.posterior.shape == empty.effective.shape == (0,)
    prior_only = ExposureLedger.empty(CONTRACT).estimate([NATIVE], priors[:1])
    torch.testing.assert_close(prior_only.posterior, priors[:1], rtol=0, atol=0)


def test_mask_prune_and_rebirth_do_not_reset_exposure_history():
    ids = torch.tensor([7])
    owners = torch.tensor([0])
    target, base = torch.tensor([[4.]]), torch.zeros(1, 1)
    bank = ActiveRowBank.empty(1).upsert_block(
        owners, ids, target, base, mode=ZERO_BASE_BIAS_CORRECTED_EMA)
    ledger = ExposureLedger.empty(CONTRACT).observe_block([UNIGRAM], block_index=0)
    assert not bank.read(owners, ids, base, mask=0).any()
    # The hidden hit is still observed before physically removing the row.
    ledger = ledger.observe_block([UNIGRAM], block_index=1)
    bank = bank.prune(torch.tensor([False]))
    assert len(bank) == 0 and ledger.counts[UNIGRAM] == 2
    ledger = ledger.observe_block([UNIGRAM], block_index=2)
    bank = bank.upsert_block(owners, ids, target, base, mode=ZERO_BASE_BIAS_CORRECTED_EMA)
    assert bank.counts.tolist() == [1]
    assert ledger.counts[UNIGRAM] == 3 and ledger.block_count == 3


def test_ledger_and_serialized_snapshots_do_not_alias_mutable_inputs():
    counts = {NATIVE: 1}
    ledger = ExposureLedger(CONTRACT, 1024, 1, counts)
    counts[NATIVE] = 100
    assert ledger.counts[NATIVE] == 1
    with pytest.raises(TypeError):
        ledger.counts[NATIVE] = 2
    with pytest.raises(FrozenInstanceError):
        ledger.block_count = 2
    snapshot = ledger.state_dict()
    snapshot["counts"][0]["count"] = 100
    assert ledger.counts[NATIVE] == 1
    snapshot = ledger.state_dict()
    restored = ExposureLedger.from_state_dict(snapshot, expected_contract_sha256=CONTRACT)
    snapshot["counts"].clear()
    assert restored.counts[NATIVE] == 1


def test_checkpoint_roundtrip_and_continuation_are_exact():
    ledger = ExposureLedger.empty(CONTRACT, kappa=5.5)
    for index, block in enumerate([[NATIVE, NATIVE], [], [NATIVE, UNIGRAM]]):
        ledger = ledger.observe_block(block, block_index=index)
    state = ledger.state_dict()
    original = deepcopy(state)
    # The protocol is ordinary metadata accepted by JSON and weights-only loading.
    stream = io.BytesIO()
    torch.save(json.loads(json.dumps(state)), stream)
    stream.seek(0)
    loaded = torch.load(stream, weights_only=True)
    restored = ExposureLedger.from_state_dict(
        loaded, expected_contract_sha256=CONTRACT, expected_kappa=5.5)
    assert state == original == restored.state_dict()
    priors = torch.tensor([.2, .1, .7], dtype=torch.float64)
    queries = [NATIVE, UNIGRAM, ("native", 11)]
    for index, block in enumerate([[UNIGRAM], [], queries, [NATIVE]], start=3):
        ledger = ledger.observe_block(block, block_index=index)
        restored = restored.observe_block(block, block_index=index)
        assert ledger.state_dict() == restored.state_dict()
        expected, actual = ledger.estimate(queries, priors), restored.estimate(queries, priors)
        torch.testing.assert_close(actual.posterior, expected.posterior, rtol=0, atol=0)
        torch.testing.assert_close(actual.effective, expected.effective, rtol=0, atol=0)


@pytest.mark.parametrize("bad_index", [-1, 1, 2, True, 0., "0"])
def test_observation_rejects_invalid_or_nonsequential_block_indices(bad_index):
    ledger = ExposureLedger.empty(CONTRACT)
    with pytest.raises(ValueError, match="block_index"):
        ledger.observe_block([NATIVE], block_index=bad_index)
    assert ledger.block_count == 0 and not ledger.counts
    ledger = ledger.observe_block([], block_index=0)
    with pytest.raises(ValueError, match="block_index"):
        ledger.observe_block([], block_index=0)


@pytest.mark.parametrize("address", [("other", 0), ("native", -1), ("native", True),
                                    ("native", 1.), ("native", "1"), ("native",),
                                    ["native", 1], "native", (1, 0)])
def test_invalid_addresses_are_rejected_without_changing_the_ledger(address):
    ledger = ExposureLedger.empty(CONTRACT)
    with pytest.raises(ValueError):
        ledger.observe_block([NATIVE, address], block_index=0)
    with pytest.raises(ValueError):
        ledger.estimate([address], torch.tensor([.1]))
    assert not ledger.counts and ledger.block_count == 0


@pytest.mark.parametrize("kappa", [0, -1, True, "1024", float("inf"), float("nan"), 10 ** 400])
def test_invalid_kappa_is_rejected(kappa):
    with pytest.raises(ValueError, match="kappa"):
        ExposureLedger.empty(CONTRACT, kappa=kappa)


@pytest.mark.parametrize("contract", ["", "ab" * 31, "AB" * 32, "gh" * 32, None, 123])
def test_invalid_contract_is_rejected(contract):
    with pytest.raises(ValueError, match="contract_sha256"):
        ExposureLedger.empty(contract)


@pytest.mark.parametrize("priors", [torch.tensor([-.1]), torch.tensor([1.1]),
                                   torch.tensor([float("nan")]), torch.tensor([float("inf")]),
                                   torch.tensor([.1], dtype=torch.float16), torch.tensor([1]),
                                   torch.ones(1, 1), torch.ones(2), [.1]])
def test_invalid_priors_are_rejected(priors):
    with pytest.raises(ValueError, match="priors"):
        ExposureLedger.empty(CONTRACT).estimate([NATIVE], priors)


@pytest.mark.parametrize("key,value", [
    ("schema", "other"), ("contract_sha256", "cd" * 32), ("kappa", 12),
    ("kappa", True), ("block_count", -1), ("block_count", True),
    ("block_count", 1.), ("counts", {}),
])
def test_checkpoint_tampering_rejected_without_mutating_payload(key, value):
    state = ExposureLedger.empty(CONTRACT).observe_block([NATIVE], block_index=0).state_dict()
    state[key] = value
    original = deepcopy(state)
    with pytest.raises(ValueError):
        ExposureLedger.from_state_dict(state, expected_contract_sha256=CONTRACT)
    assert state == original


@pytest.mark.parametrize("record", [
    {"bank": "native", "row": 7, "count": 2},
    {"bank": "native", "row": 7, "count": 0},
    {"bank": "native", "row": 7, "count": -1},
    {"bank": "native", "row": 7, "count": True},
    {"bank": "native", "row": 7, "count": 1.},
    {"bank": "native", "row": -1, "count": 1},
    {"bank": "native", "row": True, "count": 1},
    {"bank": "native", "row": 1., "count": 1},
    {"bank": "other", "row": 7, "count": 1},
    {"bank": "native", "row": 7},
    {"bank": "native", "row": 7, "count": 1, "owner": 0},
    ["native", 7, 1],
])
def test_invalid_checkpoint_counts_rejected(record):
    state = ExposureLedger.empty(CONTRACT).observe_block([NATIVE], block_index=0).state_dict()
    state["counts"] = [record]
    with pytest.raises(ValueError):
        ExposureLedger.from_state_dict(state, expected_contract_sha256=CONTRACT)


def test_duplicate_checkpoint_addresses_extra_fields_and_expected_identity_rejected():
    state = ExposureLedger.empty(CONTRACT).observe_block([NATIVE], block_index=0).state_dict()
    duplicate = deepcopy(state)
    duplicate["counts"] *= 2
    with pytest.raises(ValueError, match="duplicate"):
        ExposureLedger.from_state_dict(duplicate, expected_contract_sha256=CONTRACT)
    for invalid in [dict(state, owner=0), {k: v for k, v in state.items() if k != "kappa"}, None]:
        with pytest.raises(ValueError):
            ExposureLedger.from_state_dict(invalid, expected_contract_sha256=CONTRACT)
    with pytest.raises(ValueError, match="identity"):
        ExposureLedger.from_state_dict(state, expected_contract_sha256="cd" * 32)
    with pytest.raises(ValueError, match="identity"):
        ExposureLedger.from_state_dict(state, expected_contract_sha256=CONTRACT, expected_kappa=8)
    with pytest.raises(ValueError, match="kappa"):
        ExposureLedger.from_state_dict(state, expected_contract_sha256=CONTRACT, expected_kappa=False)


def test_large_address_ids_and_extreme_valid_kappa_do_not_overflow():
    huge = 10 ** 400
    address = ("native", huge)
    for kappa in [math.nextafter(0., 1.), 1e308]:
        ledger = ExposureLedger.empty(CONTRACT, kappa).observe_block([address], block_index=0)
        result = ledger.estimate([address], torch.tensor([.5]))
        assert bool(torch.isfinite(result.posterior).all())
        assert .5 <= result.posterior.item() <= 1
    # Python integer metadata keeps its meaning beyond int64 storage limits.
    ledger = ExposureLedger(CONTRACT, 1024, huge, {address: huge // 2})
    result = ledger.estimate([address], torch.tensor([.1], dtype=torch.float64))
    torch.testing.assert_close(result.posterior, torch.tensor([.5], dtype=torch.float64))
