"""CPU tests of the TP driver, including wire-format prompt and loss observations."""
import struct
from types import SimpleNamespace as NS

import pytest

from looped_delta_ngram.qwen38.evaluation.live_engine import LiveSession


PREFIX = [248045, 846, 198]


class Workers:
    def __init__(self):
        self.calls = []
        self.fault = None
        self.busy = False

    def generate(self, prompts, params, *, use_tqdm):
        assert not use_tqdm and prompts == [dict(prompt_token_ids=self.ids)]
        assert params.max_tokens == 1 and params.ignore_eos and not params.detokenize
        self.busy = True
        return [NS(finished=self.fault != "partial", prompt_token_ids=self.ids, outputs=[NS(token_ids=[9])])]

    def collective_rpc(self, method, *, args, timeout):
        name = method.removeprefix("mean_slot_")
        self.calls.append((name, args))
        slot = "trajectory"
        if name == "live_reset_slot":
            assert args == (slot,)
            self.state = dict(epoch=0, writable=True, content_sha256="empty")
            result = dict(slot=slot, native_rows=0, unigram_rows=0, **self.state)
        elif name == "live_status":
            result = dict(quiescent=True, slots={slot: self.state})
        elif name == "live_begin":
            owner, self.kind, request, epoch, self.ids = args
            assert owner == slot and epoch == self.state["epoch"]
            self.request = dict(slot=slot, kind=self.kind, request_id=request, epoch=epoch)
            result = dict(self.request, identity_sha256="prior")
        elif name == "live_finish":
            assert not self.busy
            result = dict(self.request, previous_identity="prior", forward_calls=1)
            if self.fault == "reordered":
                result["request_id"] = "other"
        elif name == "live_commit":
            assert self.kind == "support"
            self.state = dict(epoch=self.state["epoch"] + 1, writable=True, content_sha256=str(self.ids))
            result = dict(slot=slot, **self.state)
            if self.fault == "skipped":
                result["epoch"] += 1
        elif name == "probe_begin":
            assert self.kind == "query"
            self.length, self.targets = args
            result = {}
        elif name == "probe_finish":
            result = {}
        elif name == "save_continuation":
            self.saved = self.state.copy()
            result = dict(slot=slot, sha256="writer-file", **self.state)
        elif name == "restore_continuation":
            self.state = self.saved.copy()
            result = dict(slot=slot, sha256="writer-file", **self.state)
        else:
            assert name == "export_bound"
            result = dict(slot=slot, sha256="frozen-file", **self.state)
        rows = [dict(result, rank=i) for i in range(8)]
        if name == "live_status":
            if self.busy:
                rows[7]["quiescent"] = False
                self.busy = False
            if self.fault == "missing":
                rows.pop()
            if self.fault == "duplicate":
                rows[7]["rank"] = 2
            if self.fault == "divergent":
                rows[7]["slots"] = {}
        if name == "live_finish" and self.kind == "support":
            rows[0]["hidden_sha256"] = "leader-only"
        if name == "probe_finish":
            losses = [.25] * len(self.targets)
            rows[0].update(prompt_tokens=self.length, target_tokens=len(losses), token_nll=losses,
                           nll_sum=sum(losses), nll=.25 if losses else None)
            if not losses:
                logits = bytearray(248320 * 4)
                struct.pack_into("f", logits, 9 * 4, 1.)
                rows[0].update(logits=bytes(logits), layers=bytes(48 * 10240 * 4), head=bytes(2560 * 4))
        return rows[::-1]


@pytest.fixture
def session():
    return LiveSession(Workers(), NS, dict(tp_size=8, prefix_ids=PREFIX), max_length=2048, sync="full")


def test_write_waits_for_all_ranks_and_queries_never_commit(session):
    session.write([40, 41])
    calls = session.llm.calls
    assert [name for name, _ in calls] == [
        "live_reset_slot", "live_begin", "live_status", "live_status", "live_finish", "live_commit"]
    assert calls[1][1][-1] == PREFIX + [40, 41]
    digest = session.memory_sha256()
    calls.clear()
    prompt, targets = [5, 6], [8, 11, 23]
    result = session.probe(prompt, targets, layers=True)
    assert [args[-1] for name, args in calls if name == "live_begin"] == [prompt, prompt + targets[:-1]]
    assert [args for name, args in calls if name == "probe_begin"] == [(2, []), (2, targets)]
    assert result["prompt_tokens"] == 2 and result["target_tokens"] == 3 and result["nll_sum"] == .75
    assert result["layers"].shape == (1, 48, 10240) and result["logits"].argmax().item() == 9
    loss = session.probe(prompt, [23], layers=False)
    assert "logits" not in loss and loss["token_nll"] == [.25]
    assert [name for name, _ in calls].count("probe_finish") == 3
    assert all(name != "live_commit" for name, _ in calls)
    assert session.memory_sha256() == digest and session.epoch == 1


@pytest.mark.parametrize("fault", ["missing", "duplicate", "divergent"])
def test_status_rejects_incomplete_or_inconsistent_workers(session, fault):
    session.llm.fault = fault
    with pytest.raises(ValueError, match="rank"):
        session.memory_sha256()


@pytest.mark.parametrize("change", [dict(epoch=3), dict(content_sha256="altered"), dict(writable=False)])
def test_status_rejects_uncommitted_or_read_only_state(session, change):
    session.llm.state.update(change)
    with pytest.raises(ValueError, match="changed outside"):
        session.memory_sha256()


@pytest.mark.parametrize("fault", ["partial", "reordered", "skipped"])
def test_bad_prefill_or_epoch_cannot_advance_driver(session, fault):
    session.llm.fault = fault
    with pytest.raises(ValueError, match="prefill|forward|epoch"):
        session.write([1])
    assert session.epoch == 0 and session.digest == "empty"
    if fault != "skipped":
        assert all(name != "live_commit" for name, _ in session.llm.calls)


def test_save_restore_rechecks_writable_identity_and_continues(session, tmp_path):
    session.write([1])
    state = session.memory_sha256()
    path = tmp_path / "trajectory.pt"
    identity = dict(epoch=1, state="F1", job_sha256="a" * 64)
    digest = session.save(path, identity)
    assert digest == "writer-file"
    assert session.llm.calls[-1] == ("save_continuation", ("trajectory", str(path.resolve()), identity))
    session.reset()
    assert session.restore(path, digest, identity) == state
    assert session.llm.calls[-2:] == [
        ("restore_continuation", ("trajectory", str(path.resolve()), digest, identity)), ("live_status", ())]
    session.write([2])
    assert session.epoch == 2
    frozen = tmp_path / "snapshot.pt"
    bound = dict(job_sha256=identity["job_sha256"], state="F2", state_content_sha256=session.digest)
    assert session.export(frozen, bound) == "frozen-file"
    assert session.llm.calls[-1] == ("export_bound", ("trajectory", str(frozen.resolve()), bound))
    for bad_sha, bad_epoch in (("frozen-file", 1), (digest, 2)):
        with pytest.raises(ValueError, match="wrong live continuation"):
            session.restore(path, bad_sha, dict(identity, epoch=bad_epoch))
        assert session.epoch == 2
