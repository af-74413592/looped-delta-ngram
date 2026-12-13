"""Exercise the production Tier-B probe on a synchronous CPU-only TP fixture."""
import json
import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS

import pytest
import torch

from looped_delta_ngram.qwen38.evaluation import engine
from looped_delta_ngram.qwen38.mean_slot.vllm_live import LIVE_PROTOCOL
from looped_delta_ngram.qwen38.mean_slot.vllm_ple import BINDING_SHA_ENV
from looped_delta_ngram.qwen38.mean_slot.vllm_snapshot import _file_sha256

run_live = runpy.run_path(str(Path(__file__).resolve().parents[2] / "tools/qwen38_live_probe.py"))["run_live"]
PREFIX = [248045, 846, 198]
CASES = ("babi_qa1/memory", "hotpotqa/memory", "babi_qa1/absent")


class Live:
    def __init__(self):
        self.closed = False
        self.fault = None
        self.writes = []
        self.states = {name: dict(epoch=0, content_sha256="empty", native_rows=0, unigram_rows=0,
                                  writable=name != "empty") for name in ("empty", "world_a", "world_b")}
        self.llm_engine = NS(vllm_config=None, engine_core=NS(shutdown=self.shutdown))

    def shutdown(self):
        self.closed = True

    def collective_rpc(self, method, args, timeout):
        name = method.removeprefix("mean_slot_live_")
        if name == "initialize":
            row = dict(tp_size=8, protocol=LIVE_PROTOCOL, binding_sha256=os.environ[BINDING_SHA_ENV],
                       qsa_layer_count=12, qsa_total_heads=24, cache_dtype="torch.float32", quiescent=True,
                       slots=list(self.states), prefix_ids=PREFIX)
        elif name == "status":
            row = dict(quiescent=True, slots=self.states.copy())
        elif name == "begin":
            slot, kind, request_id, epoch, self.ids = args
            assert self.states[slot]["epoch"] == epoch
            self.active = dict(slot=slot, kind=kind, request_id=request_id, epoch=epoch)
            row = dict(**self.active, identity_sha256="previous")
        elif name == "finish":
            row = dict(**self.active, previous_identity="previous", forward_calls=1)
        elif name == "commit":
            slot = self.active["slot"]
            assert self.active["kind"] == "support" and self.states[slot]["writable"]
            self.writes.append((slot, self.ids))
            epoch = self.states[slot]["epoch"] + 1
            self.states[slot] = dict(epoch=epoch, content_sha256=str(self.ids), native_rows=epoch,
                                     unigram_rows=epoch, writable=True)
            row = dict(slot=slot, **self.states[slot])
        elif name == "reset_slot":
            self.states[args[0]] = dict(self.states["empty"], writable=True)
            row = dict(slot=args[0], **self.states[args[0]])
        elif name == "export_snapshot":
            slot, path = args
            Path(path).write_text(json.dumps(self.states[slot]), encoding="utf8")
            row = dict(slot=slot, path=path, sha256=_file_sha256(Path(path)), **self.states[slot])
        else:
            assert name == "load_snapshot"
            slot, path, digest, epoch = args
            assert _file_sha256(Path(path)) == digest
            self.states[slot] = dict(json.loads(Path(path).read_bytes()), epoch=epoch, writable=self.fault == "writable")
            row = dict(slot=slot, readonly_until_reset=True, **self.states[slot])
        rows = [dict(row, rank=i) for i in range(8)]
        if name == "finish" and self.active["kind"] == "support":
            rows[0]["hidden_sha256"] = "rank-zero-only"
        if self.fault == name:
            rows[7]["content_sha256"] = "divergent"
        if self.fault == "rank":
            rows[7]["rank"] = 0
        return rows[::-1]

    def generate(self, prompts, params, *, use_tqdm):
        assert prompts == [{"prompt_token_ids": self.ids}]
        if self.active["kind"] == "support":
            assert params.max_tokens == 1 and params.ignore_eos and not params.detokenize
            outputs = [NS(token_ids=[999])]
        else:
            assert params.max_tokens == 256 and params.stop_token_ids == [248044]
            end = 248044 if self.active["slot"] == "empty" else 248046
            outputs = [NS(token_ids=[7, end], finish_reason="stop", text="Answer: correct")]
        return [NS(finished=True, prompt_token_ids=self.ids, outputs=outputs)]


@pytest.fixture
def job(monkeypatch):
    llm = Live()

    def load(**kwargs):
        assert kwargs["tensor_parallel_size"] == 8 and kwargs["max_num_seqs"] == 1
        return llm

    monkeypatch.delitem(sys.modules, "vllm", raising=False)
    monkeypatch.setattr(engine, "_verify_fork", lambda fork: {})
    monkeypatch.setattr(engine, "_load_vllm", lambda *a: (load, NS))
    monkeypatch.setattr(engine, "_check_config", lambda *a, **kw: None)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        prior = dict(head_offsets=list(range(16)), head_vocab_sizes=[1]*16, vocab_size=248320)
        (root / "calibration.json").write_text(json.dumps(dict(prior=dict(contract=prior))), encoding="utf8")
        torch.save(dict(contract=dict(prefix_ids=PREFIX)), root / "pool.pt")
        cases = {}
        for i, name in enumerate(CASES):
            record = dict(id=name, source_blocks=[[i], [i+10]], prompt_ids=[600+i],
                          reference=dict(answer="correct", kind=name.split("/")[1]))
            cases[name] = dict(record=record, native=dict(id=name, score={}, generation=dict(text="Answer: correct")))
        (root / "selected_cases.json").write_text(json.dumps(cases), encoding="utf8")
        yield llm, dict(model=root, calibration=root, checkpoint=root / "pool.pt", output=root,
                        fork=root, tp=8, max_length=512, gpu_memory_utilization=.8)


def test_sources_only_reset_replay_and_archived_eos(job):
    llm, args = job
    report = run_live(**args)
    assert llm.closed
    assert llm.writes == [(slot, PREFIX + [token]) for i, slot in enumerate(("world_a", "world_b", "world_a"))
                          for token in (i, i+10)]
    assert report["empty_babi_qa1"]["tokens"] == [7]
    assert report["live_load_snapshot_roundtrip"]["tokens"] == [7, 248046]
    assert report["live_load_snapshot_roundtrip"]["writable_after_load"] is False
    assert set(report["exports"]) == {"world_a.pt", "world_b.pt"}
    assert all(row["final_epoch"] == 2 and row["vllm_score"]["normalized_em"] for row in report["cases"].values())


@pytest.mark.parametrize("fault", ["rank", "commit", "reset_slot", "export_snapshot", "load_snapshot", "writable"])
def test_divergence_or_writable_reload_stops_engine(job, fault):
    llm, args = job
    llm.fault = fault
    with pytest.raises(ValueError, match="read-only" if fault == "writable" else fault):
        run_live(**args)
    assert llm.closed
