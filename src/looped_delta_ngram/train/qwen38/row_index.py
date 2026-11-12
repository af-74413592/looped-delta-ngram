"""Batched binary lookup and insertion into sorted (owner, row) tensor keys.

Address tensors never carry gradients. No packed multiplication or float key
encoding is used, so the complete nonnegative int64 namespace stays exact.
Queries allocate O(query_count) index storage, without sorting/copying the bank.
Union still allocates its result: functional writer values are not an in-place
inference store, and this helper does not promise constant-cost table updates.
"""
from __future__ import annotations

import torch
from torch import Tensor


def lower_bound_pairs(owners: Tensor, rows: Tensor, queries: Tensor) -> Tensor:
    """Lower bounds in already validated, sorted unique keys, on their device.

    A fixed logarithmic number of tensor steps avoids data-dependent CPU
    synchronization. The caller owns input dtype/shape/order validation.
    """
    n = len(owners)
    low = torch.zeros(len(queries), dtype=torch.long, device=owners.device)
    if not n or not len(queries):
        return low
    high = torch.full_like(low, n)
    query_owner, query_row = queries.unbind(1)
    for _ in range(n.bit_length()):
        active = low < high
        middle = (low + high) // 2
        at = middle.clamp_max(n - 1)
        found_owner, found_row = owners[at], rows[at]
        less = (found_owner < query_owner) | ((found_owner == query_owner) & (found_row < query_row))
        low = torch.where(active & less, middle + 1, low)
        high = torch.where(active & ~less, middle, high)
    return low


def positions_in_sorted_pairs(owners: Tensor, rows: Tensor, queries: Tensor) -> Tensor:
    """Query-order row offsets, or -1 when absent; repeats are preserved."""
    positions = lower_bound_pairs(owners, rows, queries)
    if not len(owners):
        return torch.full_like(positions, -1)
    safe = positions.clamp_max(len(owners) - 1)
    found = ((positions < len(owners)) & (owners[safe] == queries[:, 0])
             & (rows[safe] == queries[:, 1]))
    return torch.where(found, positions, -1)


def merge_sorted_pairs(owners: Tensor, rows: Tensor, touched: Tensor):
    """Union sorted unique old/touched keys without sorting the old bank again.

    Returns (union_keys, old_offsets, touched_offsets). Only new keys are
    inserted. The touched set is normally at most one block's event addresses.
    Complexity is O(M log N + N log M), with O(N+M) index/output storage;
    it avoids the previous full-bank sorting for every lookup and write.
    """
    n = len(owners)
    old_index = torch.arange(n, device=owners.device)
    if not n:
        return touched.clone(), old_index, torch.arange(len(touched), device=owners.device)
    insertion = lower_bound_pairs(owners, rows, touched)
    safe = insertion.clamp_max(n - 1)
    existing = ((insertion < n) & (owners[safe] == touched[:, 0]) & (rows[safe] == touched[:, 1]))
    fresh = touched[~existing]
    fresh_insertion = insertion[~existing].contiguous()
    # Insertions at the same old offset retain touched's sorted order.
    fresh_at = fresh_insertion + torch.arange(len(fresh), device=owners.device)
    old_at = old_index + torch.searchsorted(fresh_insertion, old_index, right=True)
    touched_at = insertion + torch.searchsorted(fresh_insertion, insertion.contiguous(), right=True)
    touched_at = touched_at.index_copy(0, (~existing).nonzero().flatten(), fresh_at)
    union = owners.new_empty((n + len(fresh), 2))
    union[old_at, 0], union[old_at, 1] = owners, rows
    union[fresh_at] = fresh
    return union, old_at, touched_at
