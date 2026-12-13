"""Match query-only communication against the canonical materialized snapshot."""
from types import SimpleNamespace as NS

import pytest
import torch

from looped_delta_ngram.qwen38.evaluation.live_reader import LiveReader
from looped_delta_ngram.qwen38.mean_slot.controller import BudgetController
from looped_delta_ngram.qwen38.mean_slot.layout import PLELayout
from looped_delta_ngram.qwen38.mean_slot.online import BudgetPopulation, OnlineMemory, OnlinePolicy, ScoredBank
from looped_delta_ngram.qwen38.mean_slot.state import ActiveRowBank
from looped_delta_ngram.qwen38.mean_slot.vllm_live import MeanSlotLiveStore
from looped_delta_ngram.qwen38.mean_slot.vllm_snapshot import FrozenMeanSlotVLLMSnapshot

LAYOUT = PLELayout(tuple(range(0, 256, 16)), (16,) * 16)
POLICY = OnlinePolicy("a" * 64, (BudgetPopulation("shared", ("native", "unigram"), 34.),))


def memory(owner=0):
    def scored(keys, width):
        ids = torch.tensor(keys)
        delta = torch.arange(len(ids) * width, dtype=torch.float32).view(len(ids), width) / width - .25
        rows = ActiveRowBank(torch.full_like(ids, owner), ids, delta, torch.ones_like(ids), torch.zeros_like(delta))
        return ScoredBank(rows, torch.ones(len(ids)), torch.tensor([.13, .5, 0., 1.]))

    ctl = BudgetController.empty(contract_sha256="a" * 64, budget=34.)
    return OnlineMemory(POLICY, scored([1, 18, 39, 256], 160), scored([0, 3, 8, 10], 2560),
                        {(owner, "shared"): ctl})


class Worker:
    def __init__(self, rank=0, messages=None):
        self.rank, self.messages = rank, [] if messages is None else messages
        self._live_rt = NS(store=MeanSlotLiveStore(LAYOUT, "cpu"))

    def _tp_broadcast_tensor(self, tensor):
        assert not tensor.is_inference() and tensor.is_contiguous()
        assert tensor.ndim == 2 and tensor.shape[1] == 2560 and tensor.dtype == torch.float32
        if self.rank == 0:
            self.messages.append(tensor)
        else:
            tensor.copy_(self.messages.pop(0))
        return tensor


@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("masked", [False, True])
def test_leader_and_peer_match_frozen_reader_under_inference_mode(empty, masked, monkeypatch):
    mem = OnlineMemory.empty(POLICY) if empty else memory()
    counts = len(mem.native.rows), len(mem.unigram.rows)
    frozen = FrozenMeanSlotVLLMSnapshot.from_online_memory(mem, layout=LAYOUT)
    worker = Worker()
    peer = Worker(7, worker.messages)
    with torch.inference_mode():
        lead = LiveReader(worker, mem, *counts)
        other = LiveReader(peer, None, *counts)
        assert lead.content_sha256 is other.content_sha256 is None
        assert (other.native_row_count, other.unigram_row_count) == counts
        ids = torch.tensor([0, 3, 8, 10, 3, 11, 7], dtype=torch.int32)
        raw = torch.tensor(LAYOUT.head_offsets) + torch.tensor([0, 1, 6, 15, 1, 3, 4])[:, None]
        mask = None
        if masked:
            mask = torch.tensor([True, True, True, False, False, True, True])
            ids[~mask] = -5
            raw[~mask] = -1
        expected = frozen.lookup_native(raw, valid_mask=mask), frozen.lookup_unigram(ids, valid_mask=mask)
        a = lead.lookup_native(raw, valid_mask=mask), lead.lookup_unigram(ids, valid_mask=mask)
        assert [m.shape for m in worker.messages] == [(len(ids), 2560)] * 2
        monkeypatch.setattr(torch, "searchsorted", lambda *_: pytest.fail("peer searched local memory"))
        b = other.lookup_native(raw, valid_mask=mask), other.lookup_unigram(ids, valid_mask=mask)
        assert not worker.messages
        for leader, follower, ref in zip(a, b, expected, strict=True):
            assert torch.equal(leader, ref) and torch.equal(follower, ref)
            assert not leader.requires_grad
        if not empty:
            assert a[0][0, :160].count_nonzero() and a[1][0].count_nonzero()
            assert not a[1][-2:].count_nonzero()


def test_trajectory_integrity_rejects_mutations_and_noncanonical_memory():
    mem, worker = memory(), Worker()
    reader = LiveReader(worker, mem, 4, 4)
    assert reader.to("cpu") is reader
    mem.native.masks.mul_(.75)
    with pytest.raises(RuntimeError, match="mutated"):
        reader.lookup_native(torch.tensor([LAYOUT.head_offsets]))
    reader = LiveReader(worker, mem, 4, 4)
    mem.unigram.rows.delta.zero_()
    with pytest.raises(RuntimeError, match="mutated"):
        reader.check_intact()
    with pytest.raises(ValueError, match="owner"):
        LiveReader(worker, memory(1), 4, 4)
    with pytest.raises(ValueError, match="counts"):
        LiveReader(worker, mem, 3, 4)
    with pytest.raises(ValueError, match="rank zero"):
        LiveReader(Worker(1), mem, 4, 4)


def test_boundaries_invalid_masks_and_empty_queries():
    reader = LiveReader(Worker(), memory(), 4, 4)
    assert reader.lookup_native(torch.empty((0, 16), dtype=torch.int32)).shape == (0, 2560)
    assert reader.lookup_unigram(torch.empty(0, dtype=torch.long)).shape == (0, 2560)
    with pytest.raises(ValueError, match="head region"):
        reader.lookup_native(torch.tensor([LAYOUT.head_offsets]) + 16)
    with pytest.raises(ValueError, match="vocabulary"):
        reader.lookup_unigram(torch.tensor([248320]))
    with pytest.raises(ValueError, match="valid_mask"):
        reader.lookup_unigram(torch.tensor([0]), valid_mask=torch.ones(1))
    with pytest.raises(ValueError, match="owner"):
        reader.lookup_unigram(torch.tensor([0]), owner_id=1)
