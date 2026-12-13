"""No GPU imports. Real two-bank files and a synchronous vLLM API fixture."""
from pathlib import Path
import json
import os
import sys
from types import SimpleNamespace as NS

import pytest

from looped_delta_ngram.qwen38.evaluation import engine
from looped_delta_ngram.qwen38.evaluation.compat.vllm import RUNNER_FIELD
from looped_delta_ngram.qwen38.mean_slot import vllm_fork, vllm_ple as ple, vllm_snapshot as snap
from looped_delta_ngram.qwen38.mean_slot.layout import PLELayout

EOS = [248044, 248046]


def _receipt(path):
    return dict(sha256=snap._file_sha256(path), bytes=path.stat().st_size, path=str(path))


def _fork(root):
    package = root / "vllm"
    for name in (*vllm_fork.PATCH_SHA256, "__init__.py", "scheduler.py", "test.so"):
        path = package / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")
    files = {p.relative_to(package).as_posix(): _receipt(p) for p in package.rglob("*") if p.is_file()}
    data = dict(package_root=str(package), upstream_release=vllm_fork.UPSTREAM_RELEASE,
                patched_files=list(vllm_fork.PATCH_SHA256), files=files,
                ple_helper=_receipt(Path(ple.__file__)), snapshot_helper=_receipt(Path(snap.__file__)))
    (root / "fork_manifest.json").write_text(json.dumps(data), encoding="utf8")


class FakeLLM:
    """Mirror the signatures of LLM.generate and LLM.collective_rpc in the prepared fork."""

    def __init__(self, **kwargs):
        self.options = kwargs
        self.closed = False
        self.pending = False
        self.status_waits = 0
        self.rpcs = []
        self.bad_field = None
        self.batches = []
        self.output = []
        self.binding = json.loads(Path(os.environ[ple.BINDING_ENV]).read_bytes())
        self.state = snap.load_vllm_snapshot(self.binding["snapshot_path"],
                                            expected_sha256=self.binding["snapshot_sha256"])
        self.swaps = 0
        self.tp = kwargs["tensor_parallel_size"]
        config = NS(model_config=NS(dtype="torch.bfloat16", enforce_eager=True, max_model_len=128, quantization=None),
                    scheduler_config=NS(enable_chunked_prefill=kwargs["enable_chunked_prefill"], max_num_seqs=2),
                    cache_config=NS(enable_prefix_caching=False, mamba_cache_mode="none"),
                    parallel_config=NS(tensor_parallel_size=self.tp, data_parallel_size=1, pipeline_parallel_size=1),
                    engram_config=NS(cpu_offload=True), speculative_config=None)
        setattr(config, RUNNER_FIELD, True)
        self.llm_engine = NS(vllm_config=config, engine_core=NS(shutdown=self._shutdown),
                             has_unfinished_requests=lambda: self.pending)

    def _shutdown(self):
        self.closed = True

    def get_tokenizer(self):
        return NS(eos_token_id=EOS[1], decode=lambda ids, skip_special_tokens: "".join(map(chr, ids)))

    def _identity(self, rank):
        state = self.state
        return dict(rank=rank, enabled=True, mode="fixed_snapshot", replacement_count=self.swaps,
                    binding_sha256=os.environ[ple.BINDING_SHA_ENV], allow_idle_replace=True,
                    snapshot_file_sha256=state.file_sha256, snapshot_content_sha256=state.content_sha256,
                    snapshot_identity=state.identity, native_rows=0, unigram_rows=0, vocab_size=state.vocab_size,
                    owner_id=0, ple_layer_id=2, precision_protocol=ple.PROTOCOL,
                    native_precision_protocol=ple.NATIVE_PRECISION_PROTOCOL, base_projection_dtype="torch.bfloat16",
                    delta_projection_dtype="torch.float32", cache_dtype="torch.float32",
                    worker_extension_source=_receipt(Path(ple.__file__).with_name("vllm_worker.py")),
                    helper_source=_receipt(Path(ple.__file__)), snapshot_helper_source=_receipt(Path(snap.__file__)))

    def collective_rpc(self, method, timeout=None, args=(), kwargs=None):
        self.rpcs.append(method)
        if method == "mean_slot_live_status":
            quiet = self.status_waits <= 0
            self.status_waits -= 1
            return [dict(rank=i, initialized=False, quiescent=i != 0 or quiet) for i in range(self.tp)]
        if method == "mean_slot_vllm_replace_snapshot":
            assert self.status_waits < 0
            path, sha, identity = args
            self.state = snap.load_vllm_snapshot(path, expected_sha256=sha, expected_identity=identity)
            self.swaps += 1
        else:
            assert method == "mean_slot_vllm_identity"
        rows = [self._identity(i) for i in range(self.tp)]
        if self.bad_field:
            rows[-1][self.bad_field] = 0 if self.bad_field == "rank" else "wrong"
        return rows

    def generate(self, prompts, sampling_params, *, use_tqdm):
        assert use_tqdm is False
        self.batches.append((prompts, sampling_params))
        return [NS(prompt_token_ids=p["prompt_token_ids"], finished=True, outputs=[self.output.pop(0)])
                for p in prompts]


@pytest.fixture
def job(tmp_path, monkeypatch):
    monkeypatch.delitem(sys.modules, "vllm", raising=False)
    monkeypatch.delenv(ple.BINDING_ENV, raising=False)
    monkeypatch.delenv(ple.BINDING_SHA_ENV, raising=False)
    instances = []

    def loader(**kwargs):
        llm = FakeLLM(**kwargs)
        instances.append(llm)
        return llm

    monkeypatch.setattr(engine, "_load_vllm", lambda fork, checked: (loader, NS))
    layout = PLELayout(tuple(range(0, 256, 16)), (16,) * 16)

    def world(name):
        state = snap.FrozenMeanSlotVLLMSnapshot.empty(layout=layout, identity=dict(stage=name))
        return snap.save_vllm_snapshot(tmp_path / (name + ".pt"), snapshot=state)

    start, target = world("F0"), world("F7")
    fork = tmp_path / "fork"
    _fork(fork)
    args = dict(model=tmp_path, fork=fork, initial=Path(start["path"]), initial_sha256=start["sha256"],
                work=tmp_path / "run", tp=2, max_length=128, batch_size=2, gpu_memory_utilization=.8)
    return args, target, instances


def test_switch_waits_for_idle_and_reuses_identical_snapshot(job):
    args, target, instances = job
    before = list(sys.path)
    with engine.SnapshotEngine(**args) as decoder:
        llm = instances[0]
        assert llm.options["enable_prefix_caching"] is False
        assert llm.options["mamba_cache_mode"] == "none"
        assert llm.options["enable_chunked_prefill"] is False
        assert llm.options["generation_config"] == "vllm"
        assert llm.options["enforce_eager"] and llm.binding["allow_idle_replace"]
        assert decoder.active["snapshot_identity"] == {"stage": "F0"}
        llm.status_waits = 1
        result = decoder.activate(target["path"], expected_sha256=target["sha256"])
        assert result["snapshot_identity"] == {"stage": "F7"}
        assert result["snapshot_file_sha256"] == target["sha256"] and result["replacement_count"] == 1
        result["snapshot_identity"].clear()
        assert decoder.active["snapshot_identity"] == {"stage": "F7"}
        assert llm.rpcs[-3:] == ["mean_slot_live_status"] * 2 + ["mean_slot_vllm_replace_snapshot"]
        decoder.activate(target["path"], expected_sha256=target["sha256"])
        assert llm.swaps == 1
        with pytest.raises(ValueError, match="SHA256"):
            decoder.activate(target["path"], expected_sha256="0"*64)
        assert llm.swaps == 1
    assert llm.closed and ple.BINDING_ENV not in os.environ and before == sys.path


@pytest.mark.parametrize("stops,winner,prefix", [
    (["abcd", "bc"], "bc", "a"),
    (["cd", "abcd"], "cd", "ab"),
    (["abcd", "cd"], "abcd", ""),
])
def test_stop_completion_position_then_list_order(job, stops, winner, prefix):
    args, _, instances = job
    with engine.SnapshotEngine(**args) as decoder:
        instances[0].output = [NS(token_ids=list(map(ord, "abcd")), finish_reason="stop", stop_reason=winner)]
        row, = decoder.generate([[11]], budget=8, stop_ids=EOS, stop_strings=stops)
        assert row["text"] == prefix and row["stop_string"] == winner


def test_live_and_fixed_scheduler_settings(job):
    args, _, instances = job
    with engine.SnapshotEngine(**args):
        config = instances[0].llm_engine.vllm_config
        config.scheduler_config.enable_chunked_prefill = True
        engine._check_config(config, 2, 128, 2, live=True)
        with pytest.raises(ValueError, match="scheduler"):
            engine._check_config(config, 2, 128, 2)


def test_batched_raw_ids_keep_order_and_exclude_final_eos(job):
    args, _, instances = job
    with engine.SnapshotEngine(**args) as decoder:
        llm = instances[0]
        llm.output = [
            NS(token_ids=[EOS[0]], finish_reason="stop", stop_reason=EOS[0]),
            NS(token_ids=[65, EOS[1]], finish_reason="stop", stop_reason=None),
            NS(token_ids=list(map(ord, "abc\ndef")), finish_reason="stop", stop_reason="\ndef"),
            NS(token_ids=[66]*7, finish_reason="length", stop_reason=None),
        ]
        prompts = [[10], [11, 42], [12], [13]]
        rows = decoder.generate(prompts, budget=7, stop_ids=EOS, stop_strings=["\ndef"])
        assert [r["text"] for r in rows] == ["", "A", "abc", "B"*7]
        assert [r["generated_tokens"] for r in rows] == [0, 1, 7, 7]
        assert [r["stop_token_id"] for r in rows] == [*EOS, None, None]
        assert [r["truncated"] for r in rows] == [False, False, False, True]
        assert rows[2]["stop_string"] == "\ndef" and rows[2]["completed"]
        assert rows[0]["stopped_on_eos"] and rows[1]["prompt_tokens"] == 2
        assert len(llm.batches) == 2
        assert [p["prompt_token_ids"] for batch, _ in llm.batches for p in batch] == prompts
        params = llm.batches[0][1]
        assert params.max_tokens == 7 and params.temperature == 0 and params.stop_token_ids == EOS
        assert params.stop == ["\ndef"] and params.n == 1 and params.ignore_eos is False
        with pytest.raises(ValueError, match="exceed context"):
            decoder.generate([[10]*122], budget=7, stop_ids=EOS, stop_strings=[])
        with pytest.raises(ValueError, match="EOS"):
            decoder.generate([[10]], budget=7, stop_ids=[EOS[0]], stop_strings=[])


@pytest.mark.parametrize("bad", ["rank", "snapshot_content_sha256", "snapshot_file_sha256", "snapshot_identity",
                                 "cache_dtype", "replacement_count"])
def test_partial_swap_poisons_reader(job, bad):
    args, target, instances = job
    with engine.SnapshotEngine(**args) as decoder:
        instances[0].bad_field = bad
        with pytest.raises(ValueError, match=bad):
            decoder.activate(target["path"], expected_sha256=target["sha256"])
        with pytest.raises(ValueError, match="closed or failed"):
            decoder.generate([[1]], budget=4, stop_ids=EOS, stop_strings=[])


def test_active_requests_prevent_swap(job):
    args, target, instances = job
    with engine.SnapshotEngine(**args) as decoder:
        instances[0].pending = True
        with pytest.raises(ValueError, match="unfinished requests"):
            decoder.activate(target["path"])
        assert instances[0].swaps == 0


def test_startup_failure_restores_environment(job, monkeypatch):
    args, _, instances = job
    before = list(sys.path)

    def reject(*a):
        raise ValueError("unexpected worker settings")

    monkeypatch.setattr(engine, "_check_config", reject)
    with pytest.raises(ValueError, match="unexpected worker settings"):
        engine.SnapshotEngine(**args)
    assert instances[0].closed and before == sys.path
    assert ple.BINDING_ENV not in os.environ and ple.BINDING_SHA_ENV not in os.environ


def test_tamper_fails_before_engine_start(job):
    args, _, instances = job
    with pytest.raises(ValueError, match="SHA256"):
        engine.SnapshotEngine(**{**args, "initial_sha256": "0"*64})
    (args["fork"] / "vllm/scheduler.py").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed vLLM fork"):
        engine.SnapshotEngine(**args)
    assert not instances


def test_empty_completion_by_text_marker_and_reordered_batch(job, monkeypatch):
    args, _, instances = job
    with engine.SnapshotEngine(**args) as decoder:
        llm = instances[0]
        llm.output = [NS(token_ids=list(map(ord, "\ndef")), finish_reason="stop", stop_reason="\ndef")]
        row, = decoder.generate([[1]], budget=4, stop_ids=EOS, stop_strings=["\ndef"])
        assert row["text"] == "" and row["generated_tokens"] == 4 and row["completed"]
        llm.output = [NS(token_ids=[EOS[1]], finish_reason="stop", stop_reason=None)] * 2
        generate = llm.generate
        monkeypatch.setattr(llm, "generate", lambda *a, **kw: generate(*a, **kw)[::-1])
        with pytest.raises(ValueError, match="reordered"):
            decoder.generate([[1], [2]], budget=1, stop_ids=EOS, stop_strings=[])


def test_worker_cache_and_parallel_checks(job):
    args, _, instances = job
    with engine.SnapshotEngine(**args):
        config = instances[0].llm_engine.vllm_config
        config.cache_config.enable_prefix_caching = True
        with pytest.raises(ValueError, match="unsafe prefix"):
            engine._check_config(config, 2, 128, 2)
        config.cache_config.enable_prefix_caching = False
        config.parallel_config.data_parallel_size = 2
        with pytest.raises(ValueError, match="topology"):
            engine._check_config(config, 2, 128, 2)


@pytest.mark.parametrize("finish,reason,ids", [
    ("abort", None, [65]),
    ("stop", 123, [65]),
    ("length", None, [65]),
    ("stop", "\ndef", [65]),
    ("stop", None, [EOS[1], EOS[1]]),
])
def test_reject_malformed_generation(job, finish, reason, ids):
    args, _, instances = job
    with engine.SnapshotEngine(**args) as decoder:
        instances[0].output = [NS(token_ids=ids, finish_reason=finish, stop_reason=reason)]
        with pytest.raises(ValueError):
            decoder.generate([[1]], budget=3, stop_ids=EOS, stop_strings=["\ndef"])
