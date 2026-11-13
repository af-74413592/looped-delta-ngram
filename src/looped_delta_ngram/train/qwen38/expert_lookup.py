"""Exact grouped expert-code lookup with lazy, derived CSR posting lists.

Small owner/head groups use a bounded reference scan. Larger groups index
each (layer, local expert ID) to sorted group-local row offsets. Postings do
not change overlap, acceptance or tie-breaking. They avoid the all-row code
comparison, not all O(N) work: dense voting/argmax and frequent postings can
still touch every row. A new immutable bank builds a new cache on demand;
functional writes/pruning are not an incremental posting-store implementation.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .expert_storage import code_ids, code_storage_view, take_code_rows
from .row_index import positions_in_sorted_pairs


INDEX_MIN_ROWS = 4096
POSTING_CHUNK_SIZE = 262144
SCAN_QUERY_CHUNK = 16
SCAN_ROW_CHUNK = 128


def native_head_ids(rows, layout):
    offsets = torch.tensor(layout.head_offsets, dtype=torch.int64, device=rows.device)
    widths = torch.tensor(layout.head_vocab_sizes, dtype=torch.int64, device=rows.device)
    heads = torch.searchsorted(offsets, rows - 1, right=True) - 1
    good = (rows > 0) & (heads >= 0)
    safe = heads.clamp_min(0)
    good &= rows <= offsets[safe] + widths[safe]
    return torch.where(good, heads, -torch.ones_like(heads))


def _signature(bank, config, layout):
    versions = []
    for tensor in (bank.owner_ids, bank.row_ids, bank.codes):
        try:
            version = tensor._version
        except RuntimeError:
            # Inference tensors have no mutation counter. Do not reuse a
            # possibly stale cache when a caller can mutate these tensors.
            return None
        versions.append((id(tensor), version, tuple(tensor.shape), tensor.dtype, tensor.device))
    native_layout = None if layout is None else (tuple(layout.head_offsets), tuple(layout.head_vocab_sizes))
    return tuple(versions), config.layers, config.units, config.top_k, native_layout


@dataclass
class _Postings:
    offsets: torch.Tensor
    rows: torch.Tensor
    row_count: int


@dataclass
class _SearchCache:
    signature: object
    owners: torch.Tensor
    heads: torch.Tensor
    starts: torch.Tensor
    stops: torch.Tensor
    postings: dict[int, _Postings] = field(default_factory=dict)


def _cache_for(bank, config, layout):
    signature = _signature(bank, config, layout)
    cached = bank._search_cache
    if signature is not None and isinstance(cached, _SearchCache) and cached.signature == signature:
        return cached
    n = len(bank.row_ids)
    if n:
        heads = torch.zeros_like(bank.row_ids) if layout is None else native_head_ids(bank.row_ids, layout)
        changed = ((bank.owner_ids[1:] != bank.owner_ids[:-1]) | (heads[1:] != heads[:-1]))
        starts = torch.cat((bank.row_ids.new_zeros(1), changed.nonzero().flatten() + 1))
        stops = torch.cat((starts[1:], starts.new_tensor([n])))
        valid = heads[starts] >= 0
        starts, stops = starts[valid], stops[valid]
        cached = _SearchCache(signature, bank.owner_ids[starts], heads[starts], starts, stops)
    else:
        empty = bank.row_ids.new_empty(0)
        cached = _SearchCache(signature, empty, empty.clone(), empty.clone(), empty.clone())
    object.__setattr__(bank, "_search_cache", cached)
    return cached


def _posting_dtype(row_count):
    if row_count <= 65536:
        return torch.uint16
    if row_count <= torch.iinfo(torch.int32).max + 1:
        return torch.int32
    return torch.int64


def _build_postings(codes, config):
    """Sort one layer at a time; never expand all L*k codes to int64 together."""
    n = len(codes)
    per_layer = n * config.top_k
    dtype = _posting_dtype(n)
    postings = torch.empty((config.layers, per_layer), dtype=dtype, device=codes.device)
    # Offset values address the entire posting tensor, not group row numbers.
    # Keep int64 here even when the row-offset payload fits uint16/int32.
    offsets = torch.empty(config.layers * config.units + 1, dtype=torch.int64, device=codes.device)
    offsets[0] = 0
    for layer in range(config.layers):
        ids = codes[:, layer, :].to(torch.int64).reshape(-1)
        counts = torch.bincount(ids, minlength=config.units)
        lo, hi = layer * config.units + 1, (layer + 1) * config.units + 1
        offsets[lo:hi] = counts.cumsum(0) + layer * per_layer
        # Stable order makes each individual posting list sorted by row.
        row_offsets = ids.argsort(stable=True) // config.top_k
        if dtype == torch.uint16:
            # uint16 advanced assignment is unavailable on some torch devices.
            postings[layer].view(torch.int16).copy_(row_offsets.to(torch.int16))
        else:
            postings[layer].copy_(row_offsets.to(dtype))
    return _Postings(offsets, postings.reshape(-1), n)


def _scan_group(bank, start, stop, queries, config):
    best = torch.full((len(queries),), -1, dtype=torch.int64, device=bank.codes.device)
    chosen = torch.full_like(best, start)
    for q_start in range(0, len(queries), SCAN_QUERY_CHUNK):
        q_stop = min(q_start + SCAN_QUERY_CHUNK, len(queries))
        q = code_ids(queries[q_start:q_stop])
        for row_start in range(start, stop, SCAN_ROW_CHUNK):
            row_stop = min(row_start + SCAN_ROW_CHUNK, stop)
            values = code_ids(bank.codes[row_start:row_stop])
            overlap = (q[:, None, :, :, None] == values[None, :, :, None, :]).any(-1).sum((-1, -2))
            score, at = overlap.max(-1)
            improve = score > best[q_start:q_stop]
            chosen[q_start:q_stop] = torch.where(improve, at + row_start, chosen[q_start:q_stop])
            best[q_start:q_stop] = torch.maximum(best[q_start:q_stop], score)
    return chosen, best


def _vote_one(postings, query, config):
    """Count exact votes with bounded gathering scratch, then stable argmax."""
    layer = torch.arange(config.layers, device=query.device, dtype=torch.int64)[:, None]
    terms = (layer * config.units + query.to(torch.int64)).reshape(-1)
    starts = postings.offsets[terms]
    lengths = postings.offsets[terms + 1] - starts
    # A term in all rows contributes a constant, without traversing N postings.
    universal = lengths == postings.row_count
    constant = universal.sum()
    useful = (lengths > 0) & ~universal
    starts, lengths = starts[useful], lengths[useful]
    if not len(starts):
        return terms.new_zeros(()), constant
    cumulative = lengths.cumsum(0)
    previous = cumulative - lengths
    total = int(cumulative[-1])
    count_dtype = torch.int32 if config.layers * config.top_k <= torch.iinfo(torch.int32).max else torch.int64
    votes = torch.zeros(postings.row_count, dtype=count_dtype, device=query.device)
    storage = code_storage_view(postings.rows) if postings.rows.dtype == torch.uint16 else postings.rows
    for begin in range(0, total, POSTING_CHUNK_SIZE):
        flat = torch.arange(begin, min(begin + POSTING_CHUNK_SIZE, total), device=query.device)
        which = torch.searchsorted(cumulative, flat, right=True)
        at = starts[which] + flat - previous[which]
        row_ids = storage[at].to(torch.int64)
        if postings.rows.dtype == torch.uint16:
            row_ids = row_ids.bitwise_and(65535)
        votes.scatter_add_(0, row_ids, torch.ones_like(row_ids, dtype=count_dtype))
    chosen = votes.argmax()
    return chosen, votes[chosen].to(torch.int64) + constant


def search_expert_candidates(bank, config, owners, heads, query_codes, *, layout):
    """Return bank row positions and overlap scores for already eligible misses.

    Owners/heads isolate candidates before comparison. Missing groups return
    -1; a present group with zero overlap still chooses its smallest row, as
    required when min_overlap=0. The caller preserves exact-address priority.
    """
    selected = torch.full_like(owners, -1)
    scores = torch.full_like(owners, -1)
    if not len(owners) or not len(bank.row_ids):
        return selected, scores
    cache = _cache_for(bank, config, layout)
    groups = positions_in_sorted_pairs(cache.owners, cache.heads, torch.stack((owners, heads), 1))
    with torch.no_grad():
        for group in groups[groups >= 0].unique(sorted=True).tolist():
            at = (groups == group).nonzero().flatten()
            queries = take_code_rows(query_codes, at, dtype=torch.int64)
            start, stop = int(cache.starts[group]), int(cache.stops[group])
            n = stop - start
            # Do not create a giant mostly empty dense vocabulary directory.
            directory_bytes = (config.layers * config.units + 1) * 8
            code_bytes = n * config.layers * config.top_k * bank.codes.element_size()
            if n < INDEX_MIN_ROWS or directory_bytes > code_bytes:
                chosen, best = _scan_group(bank, start, stop, queries, config)
            else:
                if group not in cache.postings:
                    cache.postings[group] = _build_postings(bank.codes[start:stop], config)
                posting = cache.postings[group]
                # Repeated token codes need only one vote within this group.
                unique, inverse = torch.unique(code_ids(queries).reshape(len(queries), -1), dim=0,
                                               sorted=True, return_inverse=True)
                chosen = torch.empty(len(unique), dtype=torch.int64, device=owners.device)
                best = torch.empty_like(chosen)
                for number, query in enumerate(unique.reshape(-1, config.layers, config.top_k)):
                    chosen[number], best[number] = _vote_one(posting, query, config)
                chosen, best = chosen[inverse] + start, best[inverse]
            selected[at], scores[at] = chosen, best
    return selected, scores


def expert_search_census(bank):
    """Logical current derived-index bytes; excludes codes, allocator and scratch."""
    cache = bank._search_cache
    if not isinstance(cache, _SearchCache):
        return {"cached": False, "group_count": 0, "indexed_group_count": 0,
                "postings_bytes": 0, "offsets_bytes": 0, "group_metadata_bytes": 0,
                "persistent_search_bytes": 0}
    metadata = sum(t.numel() * t.element_size() for t in (cache.owners, cache.heads, cache.starts, cache.stops))
    payload = sum(item.rows.numel() * item.rows.element_size() for item in cache.postings.values())
    offsets = sum(item.offsets.numel() * item.offsets.element_size() for item in cache.postings.values())
    return {"cached": True, "group_count": len(cache.owners), "indexed_group_count": len(cache.postings),
            "postings_bytes": payload, "offsets_bytes": offsets, "group_metadata_bytes": metadata,
            "persistent_search_bytes": payload + offsets + metadata}
