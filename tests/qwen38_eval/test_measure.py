"""Disk-backed drift and paired LoCoMo teacher-forcing checks without model weights."""
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from looped_delta_ngram.evaluation import storage
from looped_delta_ngram.evaluation.journal import Journal, sha
from looped_delta_ngram.qwen38.evaluation.measure import measure
from looped_delta_ngram.qwen38.mean_slot.distributed import DistributedTopology


class Session:
    def __init__(self, rank=0, size=1):
        self.rank, self.size = rank, size
        self.runtime = SimpleNamespace(topology=DistributedTopology(expert_parallel_size=size))
        self.calls = []
        self.value = 1
        self.invalid = None

    def memory_sha256(self):
        return str(self.value) * 64

    def probe(self, ids, targets, layers):
        self.calls.append((ids[0], layers))
        losses = [float(i) / self.value for i in targets]
        out = dict(token_nll=losses, target_tokens=len(targets), prompt_tokens=len(ids),
                   nll_sum=sum(losses), nll=sum(losses)/len(losses))
        if layers:
            # Distinct head and layer widths match the native HC topology.
            out.update(head=torch.ones((1, 2)) * self.value,
                       layers=torch.ones((1, 2, 8)) * self.value,
                       logits=torch.tensor([[float(ids[0]), float(self.value)]]))
        if self.invalid == ids[0]:
            out["nll"] = float("nan")
        return out


def items(n, start=1):
    return [dict(id=f"q{i}", ids=[i, 3], targets=[2, 1, 5], start=1)
            for i in range(start, start+n)]


def plan():
    return dict(drift=dict(math=dict(learned=0, items=items(5)), sme=dict(learned=2, items=items(3, 9))),
                nll={"F0": {"locomo/empty/conv-30": items(3, 13)},
                     "conv-30": {"locomo/self/conv-30": items(3, 13),
                                 "locomo/donor/conv-26": items(2, 18)}})


def test_baselines_resume_and_answer_token_span(tmp_path):
    session = Session()
    journal = Journal(tmp_path, {"sample": 1}, storage)
    for index in range(4):
        session.value = index + 1
        state = f"F{index}"
        measure(session, plan(), state, session.memory_sha256(), journal)
        for group, ref in (("math", 0), ("sme", 0 if index < 2 else 2)):
            key = f"drift/{state}/{group}"
            output = journal.get(key)
            assert output["reference_stage"] == ref
            assert output["state_content_sha256"] == session.memory_sha256()
            assert (tmp_path / key / "reference.pt").is_file() == (ref == index)
            assert output["metrics"]["head_relative_rms"] == pytest.approx((index-ref) / (1+ref))
            assert output["metrics"]["decoder_relative_rms"] == pytest.approx([(index-ref) / (1+ref)]*2)
    assert len(session.calls) == 8*4 + 3
    direct = journal.get("nll/locomo/empty/conv-30")
    assert direct["state"] == "F0" and direct["rows"][0] == dict(
        id="q13", nll=8/3, nll_sum=8., target_tokens=3, answer_tokens=2, answer_nll=3., answer_nll_sum=6.)
    session.value = 5
    measure(session, plan(), "conv-30", session.memory_sha256(), journal)
    assert session.calls[-5:] == [(i, False) for i in (18, 19, 13, 14, 15)]
    before = list(session.calls)
    measure(session, plan(), "conv-30", session.memory_sha256(), journal)
    assert session.calls == before
    assert not list(tmp_path.glob(".measure-*"))


def test_resume_one_group_and_reject_changed_references(tmp_path):
    session = Session()
    journal = Journal(tmp_path, {"sample": 1}, storage)
    session.invalid = 10
    digest = session.memory_sha256()
    with pytest.raises(ValueError, match="teacher-forced"):
        measure(session, plan(), "F0", digest, journal)
    assert journal.done("drift/F0/math") and not journal.done("drift/F0/sme")
    assert not list(tmp_path.glob(".measure-*"))
    ref = tmp_path / "drift/F0/math/reference.pt"
    original = sha(ref)
    session.invalid, session.calls = None, []
    measure(session, plan(), "F0", digest, journal)
    assert sha(ref) == original and session.calls[0] == (9, True)
    session.value = 2
    with pytest.raises(RuntimeError, match="changed measurement"):
        measure(session, plan(), "F0", session.memory_sha256(), journal)
    ref.write_bytes(b"invalid")
    with pytest.raises(RuntimeError, match="corrupt artifact"):
        measure(session, plan(), "F1", session.memory_sha256(), journal)
    assert not journal.done("drift/F1/math")


def test_reject_mutating_read_or_invalid_answer_offset(tmp_path, monkeypatch):
    session = Session()
    journal = Journal(tmp_path, {"sample": 1}, storage)
    spec = plan()
    spec["nll"]["conv-30"]["locomo/donor/conv-26"][0]["start"] = 3
    with pytest.raises(ValueError, match="invalid answer span"):
        measure(session, spec, "conv-30", session.memory_sha256(), journal)
    original = session.probe

    def mutate(*args, **kwargs):
        session.value += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(session, "probe", mutate)
    with pytest.raises(ValueError, match="changed memory"):
        measure(session, plan(), "F0", session.memory_sha256(), journal)
    assert not journal.done("drift/F0/math")


def _worker(rank, rendezvous, folder):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=4,
                            timeout=timedelta(seconds=120))
    try:
        journal = Journal(Path(folder), {"sample": "distributed"}, storage) if not rank else None
        session = Session(rank, 4)
        session.invalid = 3 if rank == 2 else None
        with pytest.raises(ValueError, match="teacher-forced"):
            measure(session, plan(), "F0", session.memory_sha256(), journal)
        session.invalid, session.calls = None, []
        for i in range(2):
            session.value = i+1
            measure(session, plan(), f"F{i}", session.memory_sha256(), journal)
        # Two math waves, one task wave. Pad the final partial wave, scoring
        # only one occurrence of each real ID in the published result.
        used = [(1+rank, True), (5, True), (9+(rank if rank < 3 else 0), True)]
        assert session.calls == [*used, (13+(rank if rank < 3 else 0), False), *used]
        if rank == 0:
            for key, first, n in [("drift/F1/math", 1, 5), ("drift/F0/sme", 9, 3),
                                  ("nll/locomo/empty/conv-30", 13, 3)]:
                rows = journal.get(key)["rows"]
                assert [r["id"] for r in rows] == [f"q{x}" for x in range(first, first+n)]
            assert not list(Path(folder).glob(".measure-*"))
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(sys.platform != "linux" or not dist.is_available() or not dist.is_gloo_available(),
                    reason="requires Linux Gloo")
def test_interleaved_waves_and_root_publication(tmp_path):
    mp.spawn(_worker, args=((tmp_path / "rendezvous").as_uri(), str(tmp_path / "out")), nprocs=4, join=True)
