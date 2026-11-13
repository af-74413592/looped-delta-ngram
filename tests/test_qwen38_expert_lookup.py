"""Independent scan-oracle checks of compact, grouped expert posting lookup."""
from types import SimpleNamespace

import pytest
import torch

from looped_delta_ngram.train.qwen38 import expert_lookup as lookup
from looped_delta_ngram.train.qwen38.expert_code import (
    ExpertBankIndex, ExpertCodeConfig, ExpertCodeIndex, select_expert_rows,
)
from looped_delta_ngram.train.qwen38.online import OnlineReadView
from looped_delta_ngram.train.qwen38.state import ActiveRowBank


@pytest.fixture(scope="module", autouse=True)
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def config(*, layers=1, units=4, top_k=1, min_overlap=1):
    return ExpertCodeConfig(layers, units, top_k, min_overlap, "a" * 64, "b" * 64, "c" * 64)


def layout(width=128):
    return SimpleNamespace(head_offsets=tuple(width * i for i in range(16)), head_vocab_sizes=(width,) * 16)


def make_index(values, cfg, *, owners=None, rows=None):
    values = torch.as_tensor(values, dtype=torch.int64)
    n = len(values)
    owners = torch.zeros(n, dtype=torch.int64) if owners is None else torch.tensor(owners, dtype=torch.int64)
    rows = torch.arange(1, n + 1) if rows is None else torch.tensor(rows, dtype=torch.int64)
    return ExpertCodeIndex(cfg, ExpertBankIndex(owners, rows, values),
                           ExpertBankIndex.empty(cfg, device="cpu"))


def rows_for(bank):
    n = len(bank.row_ids)
    return ActiveRowBank(bank.owner_ids.clone(), bank.row_ids.clone(), torch.zeros(n, 160),
                         torch.ones(n, dtype=torch.int64), torch.zeros(n, 160))


def view_for(index):
    return OnlineReadView(rows_for(index.native), ActiveRowBank.empty(2560),
        torch.ones(len(index.native.row_ids)), torch.empty(0))


def scalar_head(row, native_layout):
    # The oracle deliberately does not use production grouping or head lookup.
    for head, (offset, width) in enumerate(zip(native_layout.head_offsets, native_layout.head_vocab_sizes)):
        if offset < row <= offset + width:
            return head
    return -1


def scan_oracle(index, query_owners, query_rows, query_codes, native_layout, eligible):
    owners = index.native.owner_ids.tolist()
    rows = index.native.row_ids.tolist()
    values = index.native.codes.tolist()
    active = set(zip(owners, rows))
    selected, fallback = [], []
    for owner, row, code, can_fallback in zip(query_owners.tolist(), query_rows.tolist(), query_codes.tolist(), eligible.tolist()):
        winner, best = row, -1
        if (owner, row) not in active and can_fallback:
            head = scalar_head(row, native_layout)
            for candidate_owner, candidate_row, candidate_code in zip(owners, rows, values):
                if head < 0 or owner != candidate_owner or scalar_head(candidate_row, native_layout) != head:
                    continue
                overlap = sum(len(set(a) & set(b)) for a, b in zip(code, candidate_code))
                if overlap > best:
                    winner, best = candidate_row, overlap
        accept = best >= index.config.min_overlap
        selected.append(winner if accept else row)
        fallback.append(accept)
    return selected, fallback


@pytest.mark.parametrize("threshold", [0, 1, 7, 10])
@pytest.mark.parametrize("query_dtype", [torch.int64, torch.uint16])
def test_grouped_search_matches_independent_oracle_with_exact_hits_and_eligibility(monkeypatch, threshold, query_dtype):
    monkeypatch.setattr(lookup, "INDEX_MIN_ROWS", 1)
    cfg = config(layers=3, units=16, top_k=3, min_overlap=threshold)
    rng = torch.Generator().manual_seed(901)
    owners, rows, codes = [], [], []
    for owner in (0, 2):
        for head in (0, 1, 4):
            for offset in range(1, 65):
                owners.append(owner)
                rows.append(head * 128 + offset)
                codes.append(torch.stack([torch.randperm(16, generator=rng)[:3].sort().values for _ in range(3)]))
    index = make_index(torch.stack(codes), cfg, owners=owners, rows=rows)
    query_owners, query_rows, queries = [], [], []
    for owner in (0, 2, 9):
        for head in (0, 1, 4, 6):
            for offset in (1, 12, 100):
                query_owners.append(owner)
                query_rows.append(head * 128 + offset)
                queries.append(torch.stack([torch.randperm(16, generator=rng)[:3].sort().values for _ in range(3)]))
    # Padding and an out-of-layout address must never acquire a donor.
    query_owners.extend((0, 0))
    query_rows.extend((0, 16 * 128 + 1))
    queries.extend((codes[0], codes[-1]))
    query_owners, query_rows = torch.tensor(query_owners), torch.tensor(query_rows)
    queries = torch.stack(queries).to(query_dtype)
    eligible = torch.arange(len(queries)) % 7 != 2
    expected = scan_oracle(index, query_owners, query_rows, queries, layout(), eligible)
    selected, fallback = select_expert_rows(index, "native", view_for(index), query_owners, query_rows,
                                            queries, layout=layout(), eligible=eligible)
    assert (selected.tolist(), fallback.tolist()) == expected
    if threshold <= 9:
        # At least one real group crosses the posting-size and directory guards.
        assert lookup.expert_search_census(index.native)["indexed_group_count"] > 0
    else:
        assert index.native._search_cache is None


def test_layer_identity_zero_overlap_and_smallest_row_tie(monkeypatch):
    monkeypatch.setattr(lookup, "INDEX_MIN_ROWS", 1)
    cfg = config(layers=2, units=4, top_k=1, min_overlap=0)
    values = torch.tensor([[[0], [1]]] * 64)
    values[17] = torch.tensor([[1], [0]])
    values[31] = values[17]
    index = make_index(values, cfg)
    queries = torch.tensor([[[1], [0]], [[2], [2]], [[0], [1]]])
    chosen, scores = lookup.search_expert_candidates(index.native, cfg, torch.zeros(3, dtype=torch.long),
        torch.zeros(3, dtype=torch.long), queries, layout=None)
    assert chosen.tolist() == [17, 0, 0]
    assert scores.tolist() == [2, 0, 2]
    # Same local ID in another layer does not count as an overlap.
    assert lookup.expert_search_census(index.native)["indexed_group_count"] == 1


@pytest.mark.parametrize("count,indexed", [(4095, 0), (4096, 1)])
def test_default_group_size_boundary_selects_same_donor(count, indexed):
    assert lookup.INDEX_MIN_ROWS == 4096
    cfg = config()
    values = torch.zeros(count, 1, 1, dtype=torch.int64)
    values[-1] = 1
    bank = make_index(values, cfg).native
    chosen, score = lookup.search_expert_candidates(bank, cfg, torch.tensor([0]), torch.tensor([0]),
                                                   torch.tensor([[[1]]]), layout=None)
    assert chosen.tolist() == [count - 1] and score.tolist() == [1]
    assert lookup.expert_search_census(bank)["indexed_group_count"] == indexed


@pytest.mark.parametrize("count,dtype", [(32769, torch.uint16), (65536, torch.uint16), (65537, torch.int32)])
def test_posting_row_offsets_cross_unsigned_and_int32_boundaries(count, dtype):
    cfg = config()
    values = torch.zeros(count, 1, 1, dtype=torch.int64)
    values[-1] = 1
    bank = make_index(values, cfg).native
    chosen, scores = lookup.search_expert_candidates(bank, cfg, torch.tensor([0, 0]), torch.tensor([0, 0]),
        torch.tensor([[[1]], [[0]]]), layout=None)
    assert chosen.tolist() == [count - 1, 0]
    assert scores.tolist() == [1, 1]
    posting = next(iter(bank._search_cache.postings.values()))
    assert posting.rows.dtype == dtype


def test_warm_cache_builds_once_and_identical_queries_vote_once(monkeypatch):
    monkeypatch.setattr(lookup, "INDEX_MIN_ROWS", 1)
    cfg = config(layers=2, units=8, top_k=2)
    values = torch.tensor([[[0, 1], [2, 3]]] * 128)
    values[-1] = torch.tensor([[4, 5], [6, 7]])
    bank = make_index(values, cfg).native
    builds, votes = [], []
    original_build, original_vote = lookup._build_postings, lookup._vote_one
    def build(*args):
        builds.append(1)
        return original_build(*args)
    def vote(*args):
        votes.append(1)
        return original_vote(*args)
    monkeypatch.setattr(lookup, "_build_postings", build)
    monkeypatch.setattr(lookup, "_vote_one", vote)
    query = values[-1:].expand(9, -1, -1)
    for _ in range(2):
        chosen, score = lookup.search_expert_candidates(bank, cfg, torch.zeros(9, dtype=torch.long),
            torch.zeros(9, dtype=torch.long), query, layout=None)
        assert chosen.tolist() == [127] * 9 and score.tolist() == [4] * 9
    assert len(builds) == 1 and len(votes) == 2


def test_chunked_posting_votes_agree_with_scalar_set_counts(monkeypatch):
    monkeypatch.setattr(lookup, "INDEX_MIN_ROWS", 1)
    monkeypatch.setattr(lookup, "POSTING_CHUNK_SIZE", 7)
    cfg = config(layers=2, units=8, top_k=2)
    rng = torch.Generator().manual_seed(729)
    values = torch.stack([torch.stack([torch.randperm(8, generator=rng)[:2].sort().values for _ in range(2)]) for _ in range(128)])
    bank = make_index(values, cfg).native
    queries = values[[9, 57, 121]]
    expected = []
    for query in queries.tolist():
        scores = [sum(len(set(a) & set(b)) for a, b in zip(query, value)) for value in values.tolist()]
        expected.append((scores.index(max(scores)), max(scores)))
    chosen, scores = lookup.search_expert_candidates(bank, cfg, torch.zeros(3, dtype=torch.long),
        torch.zeros(3, dtype=torch.long), queries, layout=None)
    assert list(zip(chosen.tolist(), scores.tolist())) == expected


def test_universal_terms_skip_posting_traversal(monkeypatch):
    cfg = config(layers=2, units=8, top_k=2)
    values = torch.tensor([[[1, 2], [3, 4]]] * 4096)
    postings = lookup._build_postings(values.to(torch.uint16), cfg)
    def forbidden(*args, **kwargs):
        raise AssertionError("constant universal votes must not scatter per-row postings")
    monkeypatch.setattr(torch.Tensor, "scatter_add_", forbidden)
    selected, score = lookup._vote_one(postings, values[0], cfg)
    assert int(selected) == 0 and int(score) == 4


def test_huge_sparse_vocabulary_keeps_bounded_scan(monkeypatch):
    cfg = config(units=65536)
    values = torch.zeros(4096, 1, 1, dtype=torch.long)
    values[-1] = 65535
    bank = make_index(values, cfg).native
    def forbidden(*args):
        raise AssertionError("dense posting directory would exceed compact codes")
    monkeypatch.setattr(lookup, "_build_postings", forbidden)
    chosen, score = lookup.search_expert_candidates(bank, cfg, torch.tensor([0]), torch.tensor([0]),
        torch.tensor([[[65535]]], dtype=torch.uint16), layout=None)
    assert chosen.tolist() == [4095] and score.tolist() == [1]


def test_code_and_layout_mutations_invalidate_the_derived_index(monkeypatch):
    monkeypatch.setattr(lookup, "INDEX_MIN_ROWS", 1)
    cfg = config(min_overlap=0)
    bank = make_index(torch.zeros(64, 1, 1, dtype=torch.long), cfg).native
    args = (bank, cfg, torch.tensor([0]), torch.tensor([0]), torch.tensor([[[1]]]))
    chosen, _ = lookup.search_expert_candidates(*args, layout=layout(128))
    old = bank._search_cache
    assert chosen.tolist() == [0]
    bank.codes.view(torch.int16)[63, 0, 0] = 1
    chosen, score = lookup.search_expert_candidates(*args, layout=layout(128))
    assert chosen.tolist() == [63] and score.tolist() == [1]
    assert bank._search_cache is not old
    old = bank._search_cache
    # The same physical rows are now partitioned into four heads.
    chosen, score = lookup.search_expert_candidates(bank, cfg, torch.tensor([0]), torch.tensor([1]),
        torch.tensor([[[1]]]), layout=layout(16))
    assert chosen.tolist() == [16] and score.tolist() == [0]
    assert bank._search_cache is not old


def test_owner_and_physical_row_mutations_repartition_candidates(monkeypatch):
    monkeypatch.setattr(lookup, "INDEX_MIN_ROWS", 1)
    cfg = config(min_overlap=0)
    values = torch.zeros(64, 1, 1, dtype=torch.long)
    values[-1] = 1
    bank = make_index(values, cfg).native
    args = (bank, cfg, torch.tensor([0]), torch.tensor([0]), torch.tensor([[[1]]]))
    assert lookup.search_expert_candidates(*args, layout=layout(128))[0].tolist() == [63]
    bank.owner_ids[-1] = 1
    chosen, score = lookup.search_expert_candidates(*args, layout=layout(128))
    assert chosen.tolist() == [0] and score.tolist() == [0]
    bank.row_ids[-1] = 129
    chosen, score = lookup.search_expert_candidates(bank, cfg, torch.tensor([1]), torch.tensor([1]),
        torch.tensor([[[1]]]), layout=layout(128))
    assert chosen.tolist() == [63] and score.tolist() == [1]


def test_pruning_and_rebirth_do_not_resurrect_postings_and_cache_is_not_checkpointed(monkeypatch):
    monkeypatch.setattr(lookup, "INDEX_MIN_ROWS", 1)
    cfg = config(min_overlap=0)
    values = torch.zeros(64, 1, 1, dtype=torch.long)
    values[-1] = 1
    index = make_index(values, cfg)
    query = (cfg, torch.tensor([0]), torch.tensor([0]), torch.tensor([[[1]]]))
    assert lookup.search_expert_candidates(index.native, *query, layout=None)[0].tolist() == [63]
    snapshot = index.state_dict()
    assert set(snapshot["native"]) == {"owner_ids", "row_ids", "codes"}
    restored = ExpertCodeIndex.from_state_dict(snapshot)
    cloned = index.clone()
    assert restored.native._search_cache is None and cloned.native._search_cache is None
    assert lookup.search_expert_candidates(restored.native, *query, layout=None)[0].tolist() == [63]
    empty_ids = torch.empty(0, dtype=torch.int64)
    empty_codes = torch.empty(0, 1, 1, dtype=torch.int64)
    active = rows_for(index.native)
    kept = active.prune(torch.arange(64) < 63)
    pruned = index.native.align(kept, empty_ids, empty_ids, empty_codes, cfg)
    assert pruned._search_cache is None
    chosen, score = lookup.search_expert_candidates(pruned, *query, layout=None)
    assert chosen.tolist() == [0] and score.tolist() == [0]
    reborn = pruned.align(active, torch.tensor([0]), torch.tensor([64]), torch.tensor([[[2]]]), cfg)
    chosen, score = lookup.search_expert_candidates(reborn, *query, layout=None)
    assert chosen.tolist() == [0] and score.tolist() == [0]


def test_inference_tensors_are_rechecked_after_inplace_change(monkeypatch):
    monkeypatch.setattr(lookup, "INDEX_MIN_ROWS", 1)
    cfg = config(min_overlap=0)
    with torch.inference_mode():
        bank = make_index(torch.zeros(64, 1, 1, dtype=torch.long), cfg).native
        args = (bank, cfg, torch.tensor([0]), torch.tensor([0]), torch.tensor([[[1]]]))
        assert lookup.search_expert_candidates(*args, layout=None)[0].tolist() == [0]
        previous = bank._search_cache
        bank.codes.view(torch.int16)[63, 0, 0] = 1
        chosen, score = lookup.search_expert_candidates(*args, layout=None)
        assert chosen.tolist() == [63] and score.tolist() == [1]
        assert bank._search_cache is not previous
