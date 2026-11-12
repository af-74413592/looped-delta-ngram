"""Sorted tensor addresses preserve exact owner isolation without full-bank sort."""
import random

import pytest
import torch

from looped_delta_ngram.train.qwen38.row_index import (
    lower_bound_pairs, merge_sorted_pairs, positions_in_sorted_pairs,
)
from looped_delta_ngram.train.qwen38.state import ActiveRowBank
from looped_delta_ngram.train.qwen38.retrieval import RetrievalState


def pairs(values):
    return torch.tensor(values, dtype=torch.long).reshape(-1, 2)


@pytest.mark.parametrize("size", [0, 1, 2, 3, 4, 17, 63, 64, 65, 257])
def test_binary_positions_and_insertions_match_python_order_including_misses_and_repeats(size):
    rng = random.Random(116 + size)
    population = [(owner, row) for owner in range(5) for row in range(100)]
    old = sorted(rng.sample(population, size))
    queries = rng.choices(population, k=100) + [(0, 0), (7, 100), (0, 0)]
    keys, ask = pairs(old), pairs(queries)
    expected_lower = [sum(key < query for key in old) for query in queries]
    expected_positions = [old.index(query) if query in old else -1 for query in queries]
    assert lower_bound_pairs(keys[:, 0], keys[:, 1], ask).tolist() == expected_lower
    assert positions_in_sorted_pairs(keys[:, 0], keys[:, 1], ask).tolist() == expected_positions
    assert positions_in_sorted_pairs(keys[:, 0], keys[:, 1], pairs([])).shape == (0,)


@pytest.mark.parametrize("old_size,new_size", [(0, 0), (0, 50), (50, 0), (1, 1), (10, 80), (80, 10), (300, 50)])
def test_sorted_union_and_both_placements_match_dense_unique(old_size, new_size):
    rng = random.Random(old_size * 101 + new_size)
    population = [(owner, row) for owner in range(6) for row in range(100)]
    old, new = pairs(sorted(rng.sample(population, old_size))), pairs(sorted(rng.sample(population, new_size)))
    union, old_at, new_at = merge_sorted_pairs(old[:, 0], old[:, 1], new)
    reference, inverse = torch.unique(torch.cat((old, new)), dim=0, sorted=True, return_inverse=True)
    assert torch.equal(union, reference)
    assert torch.equal(old_at, inverse[:old_size])
    assert torch.equal(new_at, inverse[old_size:])
    assert torch.equal(union[old_at], old) and torch.equal(union[new_at], new)


def test_full_int64_owner_and_row_namespace_does_not_overflow_or_round():
    high = torch.iinfo(torch.int64).max
    old = pairs([(0, high - 1), (0, high), (high - 1, high), (high, 0), (high, high)])
    queries = pairs([(high, high - 1), (high, high), (0, high), (high - 1, high)])
    assert positions_in_sorted_pairs(old[:, 0], old[:, 1], queries).tolist() == [-1, 4, 1, 2]
    touched = pairs([(0, 0), (high, high - 1), (high, high)])
    union, old_at, new_at = merge_sorted_pairs(old[:, 0], old[:, 1], touched)
    assert torch.equal(union[old_at], old) and torch.equal(union[new_at], touched)


def test_large_bank_query_does_not_call_unique_or_copy_the_full_value_bank(monkeypatch):
    n = 20000
    delta = torch.arange(n * 2, dtype=torch.float32).reshape(n, 2).requires_grad_()
    bank = ActiveRowBank(torch.zeros(n, dtype=torch.long), torch.arange(n), delta,
                         torch.ones(n, dtype=torch.long), torch.zeros(n, 2))
    def reject(*args, **kwargs):
        raise AssertionError("a lookup must not sort or unique the full bank")
    monkeypatch.setattr(torch, "unique", reject)
    result = bank.lookup(torch.tensor([0, 0, 1, 0]), torch.tensor([1, n - 1, 1, n]))
    assert result.present.tolist() == [True, True, False, False]
    result.delta.sum().backward()
    assert torch.equal(delta.grad.sum(1).nonzero().flatten(), torch.tensor([1, n - 1]))
    assert torch.equal(delta.grad[[1, n - 1]], torch.ones(2, 2))


def test_pruning_sorted_active_keys_does_not_sort_them_again(monkeypatch):
    state = RetrievalState("unigram", torch.tensor([0, 0, 1]), torch.tensor([1, 4, 2]),
        torch.ones(3, dtype=torch.long), torch.zeros(3, 64), torch.ones(3),
        torch.zeros(3, 2, 2), torch.zeros(3, 2, 64), torch.tensor([[0, -1]] * 3))
    def reject(*args, **kwargs):
        raise AssertionError("post-budget keys are already sorted and unique")
    monkeypatch.setattr(torch, "unique", reject)
    kept = state.prune_to(torch.tensor([0, 1]), torch.tensor([4, 2]))
    assert kept.owner_ids.tolist() == [0, 1] and kept.row_ids.tolist() == [4, 2]
    with pytest.raises(ValueError, match="sorted and unique"):
        state.prune_to(torch.tensor([1, 0]), torch.tensor([2, 4]))
    with pytest.raises(ValueError, match="sorted and unique"):
        state.prune_to(torch.tensor([0, 0]), torch.tensor([1, 1]))
