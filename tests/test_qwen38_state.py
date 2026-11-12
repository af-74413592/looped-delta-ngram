"""CPU tests for row-local EMA semantics, isolation and retained write graphs."""
from dataclasses import FrozenInstanceError
import math

import pytest
import torch

from looped_delta_ngram.train.qwen38.state import (
    ActiveRowBank, COMPLETE_ROW_EMA, ZERO_BASE_BIAS_CORRECTED_EMA,
)


def ids(values):
    return torch.tensor(values, dtype=torch.int64)


def matrix(values, *, grad=False):
    return torch.tensor(values, dtype=torch.float32, requires_grad=grad)


def update(bank, owners, rows, targets, bases, mode=COMPLETE_ROW_EMA, alpha=.99):
    return bank.upsert_block(ids(owners), ids(rows), matrix(targets), matrix(bases),
                             mode=mode, alpha=alpha)


def reference_block(state, owners, rows, targets, bases, mode, alpha):
    grouped = {}
    for owner, row, target, base in zip(owners, rows, targets, bases):
        grouped.setdefault((owner, row), []).append((target, base))
    result = dict(state)
    for key, events in grouped.items():
        old, count = state.get(key, (torch.zeros_like(events[0][0]), 0))
        target = torch.stack([event[0] for event in events]).mean(0)
        count += 1
        if mode == COMPLETE_ROW_EMA:
            value = alpha * old + (1-alpha) * (target-events[0][1])
        else:
            weight = (1-alpha)/(1-alpha**count) if count > 1 else 1.
            value = (1-weight)*old + weight*target
        result[key] = value, count
    return result


@pytest.mark.parametrize("mode", [COMPLETE_ROW_EMA, ZERO_BASE_BIAS_CORRECTED_EMA])
def test_unsorted_repeated_events_match_serial_dictionary_reference(mode):
    bank = ActiveRowBank.empty(3)
    reference = {}
    batches = [
        ([8, 2, 8, 2, 8], [4, 4, 4, 0, 1]),
        ([2, 8, 2, 2], [4, 4, 4, 9]),
        ([8, 8, 2], [1, 1, 0]),
    ]
    generator = torch.Generator().manual_seed(19)
    for owners, rows in batches:
        targets = torch.randn(len(rows), 3, generator=generator)
        bases = (torch.zeros_like(targets) if mode == ZERO_BASE_BIAS_CORRECTED_EMA else
                 torch.stack([torch.tensor([r*.3, r*-.2, 1.]) for r in rows]))
        previous = bank.delta.clone()
        old_bank = bank
        bank = bank.upsert_block(ids(owners), ids(rows), targets, bases, mode=mode)
        reference = reference_block(reference, owners, rows, targets, bases, mode, .99)
        keys = sorted(reference)
        assert list(zip(bank.owner_ids.tolist(), bank.row_ids.tolist())) == keys
        torch.testing.assert_close(bank.delta, torch.stack([reference[k][0] for k in keys]))
        assert bank.counts.tolist() == [reference[k][1] for k in keys]
        torch.testing.assert_close(old_bank.delta, previous, rtol=0, atol=0)
        assert bank.delta.dtype == torch.float32


def test_duplicate_events_increment_once_and_same_row_different_owners_are_separate():
    bank = update(ActiveRowBank.empty(1), [5, 5, 6], [0, 0, 0],
                  [[2.], [6.], [10.]], [[1.], [1.], [1.]])
    assert bank.owner_ids.tolist() == [5, 6]
    assert bank.row_ids.tolist() == [0, 0]
    assert bank.counts.tolist() == [1, 1]
    torch.testing.assert_close(bank.delta, matrix([[.03], [.09]]))
    lookup = bank.lookup(ids([6, 5, 7, 6]), ids([0, 0, 0, 0]))
    assert lookup.present.tolist() == [True, True, False, True]
    assert lookup.counts.tolist() == [1, 1, 0, 1]
    torch.testing.assert_close(lookup.delta, matrix([[.09], [.03], [0.], [.09]]))


def test_owner_and_row_ids_are_not_overflow_prone_integer_packing():
    huge = torch.iinfo(torch.int64).max
    bank = update(ActiveRowBank.empty(1), [huge, 0, huge], [0, huge, huge],
                  [[1.], [2.], [3.]], [[0.], [0.], [0.]], ZERO_BASE_BIAS_CORRECTED_EMA)
    found = bank.lookup(ids([huge, 0, huge, 1]), ids([huge, huge, 0, 0]))
    torch.testing.assert_close(found.delta, matrix([[3.], [2.], [1.], [0.]]))


def test_complete_row_ema_preserves_decaying_nonzero_prior_without_bias_correction():
    bank = ActiveRowBank.empty(2)
    base = matrix([[4., -2.]])
    target = matrix([[10., 6.]])
    for count in range(1, 6):
        bank = bank.upsert_block(ids([3]), ids([7]), target, base, mode=COMPLETE_ROW_EMA)
        expected = .99**count * base + (1-.99**count)*target
        torch.testing.assert_close(bank.read(ids([3]), ids([7]), base), expected)
    assert bank.counts.tolist() == [5]
    assert not torch.allclose(bank.read(ids([3]), ids([7]), base), target)


def test_zero_base_first_write_and_normalized_history_weights():
    bank = ActiveRowBank.empty(1)
    bank = update(bank, [0, 0], [1, 1], [[2.], [6.]], [[0.], [0.]], ZERO_BASE_BIAS_CORRECTED_EMA)
    torch.testing.assert_close(bank.delta, matrix([[4.]]), rtol=0, atol=0)
    bank = update(bank, [0], [1], [[8.]], [[0.]], ZERO_BASE_BIAS_CORRECTED_EMA)
    expected = (.99*4+8)/(1+.99)
    torch.testing.assert_close(bank.delta, matrix([[expected]]))
    assert bank.counts.tolist() == [2]


def test_untouched_rows_do_not_decay_and_pruning_resets_online_counts_only():
    bank = update(ActiveRowBank.empty(1), [0, 0], [1, 2], [[5.], [9.]], [[1.], [3.]])
    first_row = bank.delta[0].clone()
    bank = update(bank, [0], [2], [[11.]], [[3.]])
    torch.testing.assert_close(bank.delta[0], first_row, rtol=0, atol=0)
    assert bank.counts.tolist() == [1, 2]
    pruned = bank.prune(torch.tensor([True, False]))
    assert bank.counts.tolist() == [1, 2]
    assert pruned.lookup(ids([0]), ids([2])).counts.tolist() == [0]
    torch.testing.assert_close(pruned.read(ids([0]), ids([2]), matrix([[3.]])), matrix([[3.]]))
    reborn = update(pruned, [0], [2], [[13.]], [[3.]])
    assert reborn.counts.tolist() == [1, 1]
    torch.testing.assert_close(reborn.lookup(ids([0]), ids([2])).delta, matrix([[.1]]))
    zero = update(ActiveRowBank.empty(1), [1], [2], [[5.]], [[0.]], ZERO_BASE_BIAS_CORRECTED_EMA)
    zero = zero.prune(torch.tensor([False]))
    zero = update(zero, [1], [2], [[8.]], [[0.]], ZERO_BASE_BIAS_CORRECTED_EMA)
    torch.testing.assert_close(zero.delta, matrix([[8.]]), rtol=0, atol=0)
    assert zero.counts.tolist() == [1]


@pytest.mark.parametrize("mode", [COMPLETE_ROW_EMA, ZERO_BASE_BIAS_CORRECTED_EMA])
def test_early_write_gradients_reach_targets_and_writer_parameters(mode):
    scale = torch.tensor(2., requires_grad=True)
    first = matrix([[1., 3.], [5., 7.]], grad=True)
    second = matrix([[9., 11.]], grad=True)
    base = matrix([[2., -1.]], grad=True) if mode == COMPLETE_ROW_EMA else matrix([[0., 0.]], grad=True)
    bank = ActiveRowBank.empty(2)
    bank = bank.upsert_block(ids([0, 0]), ids([1, 1]), scale*first, base.expand(2, -1), mode=mode)
    early = bank
    early.delta.retain_grad()
    bank = bank.upsert_block(ids([0]), ids([1]), scale*second, base, mode=mode)
    bank.read(ids([0]), ids([1]), base).sum().backward()
    w1, w2 = ((.01, .01) if mode == COMPLETE_ROW_EMA else (1., 1/(1+.99)))
    expected_first = torch.full_like(first, (1-w2)*w1*scale.detach()/2)
    expected_second = torch.full_like(second, w2*scale.detach())
    torch.testing.assert_close(first.grad, expected_first)
    torch.testing.assert_close(second.grad, expected_second)
    torch.testing.assert_close(early.delta.grad, torch.full_like(early.delta, 1-w2))
    assert scale.grad is not None and scale.grad > 0
    assert base.grad is None
    assert bank.base_rows.grad_fn is None


def test_mask_and_gamma_scale_only_patch_and_retain_scale_gradients():
    bank = update(ActiveRowBank.empty(2), [1], [2], [[7., 9.]], [[3., 5.]])
    base = matrix([[3., 5.], [11., 13.]], grad=True)
    m = torch.tensor([.5, 0.], requires_grad=True)
    gamma = torch.tensor(.25, requires_grad=True)
    result = bank.read(ids([1, 7]), ids([2, 2]), base, mask=m, gamma=gamma)
    torch.testing.assert_close(result, matrix([[3.005, 5.005], [11., 13.]]))
    result.sum().backward()
    torch.testing.assert_close(m.grad, torch.tensor([.02, 0.]))
    torch.testing.assert_close(gamma.grad, torch.tensor(.04))
    assert base.grad is None
    torch.testing.assert_close(bank.read(ids([1]), ids([2]), base[:1], mask=0), base[:1].detach())
    assert len(bank) == 1  # A zero read mask does not silently prune.


def test_empty_bank_empty_queries_and_independent_widths():
    for width in (160, 2560):
        bank = ActiveRowBank.empty(width)
        assert bank.width == width and len(bank) == 0
        q = bank.lookup(ids([9]), ids([0]))
        assert q.delta.shape == (1, width) and q.counts.tolist() == [0]
        assert q.present.tolist() == [False]
        base = torch.ones(1, width)
        torch.testing.assert_close(bank.read(ids([9]), ids([0]), base, mask=0), base)
        empty = torch.empty(0, width)
        assert bank.upsert_block(ids([]), ids([]), empty, empty, mode=COMPLETE_ROW_EMA) is bank
        assert bank.read(ids([]), ids([]), empty).shape == (0, width)
        assert bank.prune(torch.empty(0, dtype=torch.bool)).delta.shape == (0, width)
    with pytest.raises(FrozenInstanceError):
        bank.counts = ids([1])


def test_same_address_base_consistency_is_checked_on_write_and_read():
    bank = ActiveRowBank.empty(1)
    with pytest.raises(ValueError, match="identical"):
        update(bank, [0, 0], [1, 1], [[2.], [3.]], [[1.], [1.1]])
    bank = update(bank, [0], [1], [[2.]], [[1.]])
    with pytest.raises(ValueError, match="changed"):
        update(bank, [0], [1], [[2.]], [[1.1]])
    with pytest.raises(ValueError, match="changed"):
        bank.read(ids([0]), ids([1]), matrix([[1.1]]))
    with pytest.raises(ValueError, match="identical"):
        bank.read(ids([7, 7]), ids([2, 2]), matrix([[1.], [2.]]))
    with pytest.raises(ValueError, match="zero base_rows"):
        update(ActiveRowBank.empty(1), [0], [1], [[2.]], [[1.]], ZERO_BASE_BIAS_CORRECTED_EMA)


@pytest.mark.parametrize("bad_alpha", [True, -1., 1., float("nan"), float("inf"), "0.99"])
def test_invalid_alpha_rejected(bad_alpha):
    with pytest.raises(ValueError, match="alpha"):
        update(ActiveRowBank.empty(1), [0], [0], [[1.]], [[0.]], alpha=bad_alpha)


def test_alpha_zero_and_near_one_are_numerically_defined():
    for alpha in (0., math.nextafter(1., 0.)):
        bank = update(ActiveRowBank.empty(1), [0], [1], [[2.]], [[0.]],
                      ZERO_BASE_BIAS_CORRECTED_EMA, alpha=alpha)
        bank = update(bank, [0], [1], [[6.]], [[0.]],
                      ZERO_BASE_BIAS_CORRECTED_EMA, alpha=alpha)
        torch.testing.assert_close(bank.delta, matrix([[6. if alpha == 0 else 4.]]))


def test_metadata_validation_rejects_dtype_shape_sorting_and_nonfinite_values():
    bank = ActiveRowBank.empty(2)
    target = matrix([[1., 2.]])
    base = torch.zeros_like(target)
    for owners, rows in [(torch.tensor([1.]), ids([0])), (ids([0]), ids([-1])),
                         (ids([0, 1]), ids([0])), (ids([0]).reshape(1, 1), ids([0]))]:
        with pytest.raises(ValueError):
            bank.upsert_block(owners, rows, target, base, mode=COMPLETE_ROW_EMA)
    for invalid in (target.double(), target[:, :1], matrix([[float("nan"), 1.]])):
        with pytest.raises(ValueError):
            bank.upsert_block(ids([0]), ids([0]), invalid, base, mode=COMPLETE_ROW_EMA)
    with pytest.raises(ValueError, match="mode"):
        bank.upsert_block(ids([0]), ids([0]), target, base, mode="legacy_mean")
    with pytest.raises(ValueError, match="unique and sorted"):
        ActiveRowBank(ids([1, 0]), ids([1, 1]), torch.zeros(2, 2), ids([1, 1]), torch.zeros(2, 2))
    with pytest.raises(ValueError, match="unique and sorted"):
        ActiveRowBank(ids([0, 0]), ids([1, 1]), torch.zeros(2, 2), ids([1, 1]), torch.zeros(2, 2))
    with pytest.raises(ValueError, match="positive write-block counts"):
        ActiveRowBank(ids([0]), ids([1]), torch.zeros(1, 2), ids([0]), torch.zeros(1, 2))
    with pytest.raises(ValueError, match="keep_mask"):
        bank.prune(torch.tensor([], dtype=torch.float32))
    with pytest.raises(ValueError, match="bank device"):
        bank.lookup(torch.empty(0, dtype=torch.long, device="meta"), ids([]))


@pytest.mark.parametrize("bad_scale", [-.1, 1.1, True, float("nan"),
                                       torch.ones(2), torch.ones(1, dtype=torch.float64)])
def test_invalid_read_masks_are_rejected(bad_scale):
    with pytest.raises(ValueError, match="mask"):
        ActiveRowBank.empty(1).read(ids([0]), ids([0]), matrix([[2.]]), mask=bad_scale)


def test_count_overflow_is_not_silently_wrapped():
    bank = ActiveRowBank(ids([0]), ids([1]), matrix([[0.]]),
                         ids([torch.iinfo(torch.int64).max]), matrix([[0.]]))
    with pytest.raises(OverflowError):
        update(bank, [0], [1], [[2.]], [[0.]])
