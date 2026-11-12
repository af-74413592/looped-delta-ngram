import copy
import io
import json

import pytest
import torch

from looped_delta_ngram.train.qwen38.budget import solve_budget
from looped_delta_ngram.train.qwen38.controller import BudgetController
from looped_delta_ngram.train.qwen38.memory import Qwen38TrainingMemory


CONTRACT = "a" * 64
ADDRESSES = (("native", 2), ("unigram", 2))


def new_controller(budget=.3):
    return BudgetController.empty(contract_sha256=CONTRACT, budget=budget)


def test_masked_native_and_unigram_reads_keep_raw_state_and_score_gradients():
    # This fixture explicitly budgets both banks together; it does not choose
    # that policy for the native model, whose allocation is still unspecified.
    controller = new_controller()
    scores = torch.tensor([.2, .7], requires_grad=True)
    priors = torch.tensor([.5, .5], requires_grad=True)
    result = controller.apply_block(ADDRESSES * 3, ADDRESSES, scores, priors, block_index=0)
    owner, row = torch.tensor([0]), torch.tensor([2])
    base = torch.full((1, 160), 3.)
    native_target = torch.full((1, 160), 5., requires_grad=True)
    unigram_target = torch.full((1, 2560), .2, requires_grad=True)
    memory = Qwen38TrainingMemory.empty().write_native(owner, row, native_target, base)
    memory = memory.write_unigram(owner, row, unigram_target)
    raw = (memory.native.delta.clone(), memory.unigram.delta.clone())
    native = memory.read_native(owner, row, base, mask=result.mask[:1])
    unigram = memory.read_unigram(owner, row, mask=result.mask[1:])
    torch.testing.assert_close(native, base + result.mask[0] * memory.native.delta)
    torch.testing.assert_close(unigram, result.mask[1] * memory.unigram.delta)
    loss = (native - base).mean() + 2 * unigram.mean()
    loss.backward()
    assert scores.grad is not None and bool(torch.count_nonzero(scores.grad))
    assert native_target.grad is not None and unigram_target.grad is not None
    assert priors.grad is None
    assert result.projection.q.requires_grad
    assert type(result.controller.last_q) is float
    assert result.controller.ledger.counts == {address: 1 for address in ADDRESSES}
    torch.testing.assert_close(memory.native.delta, raw[0], rtol=0, atol=0)
    torch.testing.assert_close(memory.unigram.delta, raw[1], rtol=0, atol=0)
    assert controller.ledger.block_count == 0


@pytest.mark.parametrize("bank,width", [("native", 160), ("unigram", 2560)])
def test_prune_and_rebirth_reset_ema_count_but_preserve_exposure(bank, width):
    owner, row = torch.tensor([0]), torch.tensor([2])
    addresses = ((bank, 2),)
    controller = new_controller(budget=0.)
    memory = Qwen38TrainingMemory.empty()

    def write(mem, target):
        return (mem.write_native(owner, row, target, torch.ones(1, width))
                if bank == "native" else mem.write_unigram(owner, row, target))

    memory = write(memory, torch.full((1, width), 2.))
    first = controller.apply_block(addresses * 4, addresses,
        torch.tensor([1.]), torch.tensor([1.e-6]), block_index=0)
    original_bank = getattr(memory, bank)
    retained_bank = original_bank.prune(first.keep)
    memory = Qwen38TrainingMemory(
        retained_bank if bank == "native" else memory.native,
        retained_bank if bank == "unigram" else memory.unigram)
    assert len(getattr(memory, bank)) == 0
    memory = write(memory, torch.full((1, width), 4.))
    second = first.controller.apply_block(addresses, addresses,
        torch.tensor([1.]), torch.tensor([1.e-6]), block_index=1)
    assert getattr(memory, bank).counts.tolist() == [1]
    assert second.controller.ledger.counts[addresses[0]] == 2
    assert second.frequencies.effective.item() > first.frequencies.effective.item()
    expected = .03 if bank == "native" else 4.
    torch.testing.assert_close(getattr(memory, bank).delta,
                               torch.full((1, width), expected))


def test_every_exposure_is_counted_even_when_absent_from_candidates():
    removed = ("native", 91)
    first = new_controller().apply_block([removed] * 100, [],
        torch.empty(0), torch.empty(0), block_index=0)
    assert first.mask.numel() == 0
    assert first.controller.ledger.counts[removed] == 1
    second = first.controller.apply_block([], [removed],
        torch.tensor([0.]), torch.tensor([1.e-6]), block_index=1)
    assert second.controller.ledger.block_count == 2
    assert second.controller.ledger.counts[removed] == 1
    assert second.frequencies.effective.item() > 1.e-6


def test_fp64_prior_costs_are_preserved_with_fp32_writer_scores():
    result = new_controller().apply_block(ADDRESSES, ADDRESSES,
        torch.tensor([.2, .7]), torch.tensor([.5, .5], dtype=torch.float64), block_index=0)
    assert result.mask.dtype == torch.float32
    assert result.frequencies.effective.dtype == torch.float64
    expected = solve_budget(torch.tensor([.2, .7]), result.frequencies.effective, budget=.3)
    torch.testing.assert_close(result.mask, expected.m, rtol=0, atol=0)


def test_independent_owners_do_not_share_counts_or_cached_q():
    left, right = new_controller(), new_controller()
    left_result = left.apply_block(ADDRESSES * 3, ADDRESSES,
        torch.tensor([.2, .7]), torch.tensor([.5, .5]), block_index=0)
    right_result = right.apply_block([], ADDRESSES,
        torch.tensor([.2, .7]), torch.tensor([.5, .5]), block_index=0)
    assert left_result.controller.ledger.counts != right_result.controller.ledger.counts
    assert left_result.controller.last_q != right_result.controller.last_q
    assert left.ledger.block_count == right.ledger.block_count == 0


def test_long_stream_warm_and_cold_resume_and_gradients_match():
    # A synthetic 2053-block stream tests metadata evolution and restoration,
    # not long-stream training quality or real-model retention.
    candidates = ADDRESSES + (("native", 7), ("unigram", 9))
    controller = new_controller(budget=.6)
    for block in range(2053):
        exposures = [a for index, a in enumerate(candidates) if block % (index + 1) == 0]
        z = torch.tensor([.11, .33, .55, .77]) + (block % 7) * .003
        prior = torch.tensor([.03, .05, .07, .09])
        if block == 1024:
            assert controller.ledger.block_count == 1024
            restored = BudgetController.from_state_dict(
                json.loads(json.dumps(controller.state_dict())),
                expected_contract_sha256=CONTRACT, expected_budget=.6)
        result = controller.apply_block(exposures, candidates, z, prior, block_index=block)
        if block >= 1024:
            repeated = restored.apply_block(exposures, candidates, z, prior, block_index=block)
            torch.testing.assert_close(result.mask, repeated.mask, rtol=0, atol=0)
            assert result.controller.state_dict() == repeated.controller.state_dict()
            restored = repeated.controller
        if block in (0, 1023, 1024, 2052):
            grad_scores = z.clone().requires_grad_()
            warm = controller.apply_block(exposures, candidates, grad_scores, prior, block_index=block)
            cold_scores = z.clone().requires_grad_()
            cold = solve_budget(cold_scores, warm.frequencies.effective, budget=.6)
            torch.testing.assert_close(warm.mask, cold.m, rtol=0, atol=0)
            weights = torch.tensor([.2, -.7, 1.1, .4])
            warm_grad, = torch.autograd.grad((warm.mask * weights).sum(), grad_scores)
            cold_grad, = torch.autograd.grad((cold.m * weights).sum(), cold_scores)
            torch.testing.assert_close(warm_grad, cold_grad, rtol=0, atol=0)
        controller = result.controller
    assert controller.ledger.counts[candidates[0]] == 2053
    assert controller.ledger.block_count == 2053
    assert bool((result.frequencies.effective >= prior).all())
    assert float(result.projection.weighted_sum) <= .6


def test_restore_torch_weights_only_and_reject_changed_contract_or_budget():
    controller = new_controller().apply_block(ADDRESSES, ADDRESSES,
        torch.tensor([.2, .7]), torch.tensor([.5, .5]), block_index=0).controller
    buffer = io.BytesIO()
    torch.save(controller.state_dict(), buffer)
    buffer.seek(0)
    state = torch.load(buffer, weights_only=True)
    restored = BudgetController.from_state_dict(state,
        expected_contract_sha256=CONTRACT, expected_budget=.3)
    assert restored.state_dict() == controller.state_dict()
    for changes in ({"expected_budget": .4}, {"expected_contract_sha256": "b" * 64},
                    {"expected_kappa": 512.}):
        expected = dict(expected_contract_sha256=CONTRACT, expected_budget=.3)
        expected.update(changes)
        with pytest.raises(ValueError, match="mismatch"):
            BudgetController.from_state_dict(state, **expected)


@pytest.mark.parametrize("field,value", [
    ("schema", "future"), ("last_q", float("nan")), ("last_q", -1.),
    ("last_q", torch.tensor(1.)), ("last_q", True), ("budget", float("inf")),
    ("extra", 0), ("ledger", {}),
])
def test_malformed_checkpoint_rejected(field, value):
    state = copy.deepcopy(new_controller().state_dict())
    state[field] = value
    with pytest.raises(ValueError):
        BudgetController.from_state_dict(state,
            expected_contract_sha256=CONTRACT, expected_budget=.3)


@pytest.mark.parametrize("budget", [-1., True, float("nan"), float("inf"), 10**1000])
def test_invalid_budget_rejected(budget):
    with pytest.raises(ValueError, match="budget"):
        new_controller(budget)


def test_repeated_blocks_or_invalid_candidates_cannot_mutate_controller():
    controller = new_controller()
    before = controller.state_dict()
    for candidates, z, p, block in [
        (ADDRESSES * 2, torch.ones(4), torch.ones(4), 0),
        (ADDRESSES, torch.ones(1), torch.ones(2), 0),
        (ADDRESSES, torch.ones(2), torch.ones(2, dtype=torch.float16), 0),
        (ADDRESSES, torch.ones(2), torch.ones(2), 1),
        (ADDRESSES, torch.tensor([float("nan"), 1.]), torch.ones(2), 0),
    ]:
        with pytest.raises((ValueError, FloatingPointError)):
            controller.apply_block(ADDRESSES, candidates, z, p, block_index=block)
        assert controller.state_dict() == before
    first = controller.apply_block([], [], torch.empty(0), torch.empty(0), block_index=0)
    with pytest.raises(ValueError, match="exactly once"):
        first.controller.apply_block([], [], torch.empty(0), torch.empty(0), block_index=0)
