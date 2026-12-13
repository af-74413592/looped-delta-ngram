"""Offline native chain, read-only observations, and EP4 continuation tests."""
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
import json
import sys

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn import functional as F

from looped_delta_ngram.qwen38.evaluation import native
from looped_delta_ngram.qwen38.mean_slot import evaluation as ev
from looped_delta_ngram.qwen38.mean_slot.distributed import DistributedTopology
from looped_delta_ngram.qwen38.mean_slot.vllm_snapshot import load_vllm_snapshot


@pytest.fixture(autouse=True)
def environment(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(old)


@pytest.fixture
def runtime():
    from native_collective_fixture import CollectiveRuntime
    value = CollectiveRuntime()
    value.identity = dict(model={"revision": "fixture"}, calibrated=True, gates=(1., 1., 1., 1.))
    try:
        yield value
    finally:
        value.close()


@pytest.fixture
def session(runtime):
    with ev.preserve_runtime(runtime):
        yield native.NativeSession(runtime, {"checkpoint": "fixture"})


def test_load_endpoint_with_native_receipt(runtime, monkeypatch, tmp_path):
    prepared, calibration = tmp_path / "prepared", tmp_path / "calibration"
    config = {"prepared": str(prepared), "calibration": str(calibration)}
    calls = []

    @contextmanager
    def loader(cfg, **kw):
        assert cfg == kw == config
        yield runtime

    def checkpoint(rt, path, prepared_dir, *, split, run):
        calls.append((rt, path, prepared_dir, split, run))
        return {"checkpoint_sha256": "f" * 64, "completed_updates": 9}

    monkeypatch.setattr(native, "build_runtime", loader)
    monkeypatch.setattr(native, "load_evaluation_checkpoint", checkpoint)
    path = tmp_path / "final.pt"
    with native.open_runtime(config, tmp_path, path) as (session, identity):
        assert calls == [(runtime, path, str(prepared), "test", tmp_path)]
        assert identity["model"] == runtime.identity["model"]
        assert identity["runtime"]["gates"] == [1., 1., 1., 1.]
        assert identity["step"] == 9 and identity["checkpoint_sha256"] == "f" * 64
        assert not runtime.module.training and not torch.is_grad_enabled()
        assert session.tokenizer is runtime.tokenizer
        assert (session.rank, session.size, session.group) == (0, 1, None)
    assert runtime.module.training
    with pytest.raises(ValueError, match="expert fallback"):
        with native.open_runtime(dict(config, expert_fallback=True), tmp_path, path):
            pass


def test_replicated_writer_and_effective_snapshot(session, tmp_path):
    blocks = [[1, 2, 1], [1, 4], [3, 2, 3, 2]]
    session.write([], reset=True)
    empty = session.memory_sha256()
    saved = tmp_path / "empty.pt"
    sha = session.export(saved, {"stage": 0})
    initial = load_vllm_snapshot(saved, expected_sha256=sha, expected_identity={"stage": 0})
    assert initial.unigram_row_count == initial.native_row_count == 0
    session.write(blocks[:2])
    session.write(blocks[2:])
    _, expected = ev.write_record(session.runtime, dict(id="evaluation", source_blocks=blocks))
    before = session.memory_sha256()
    assert before == ev.memory_sha256(expected) != empty
    sha = session.export(tmp_path / "state.pt", {"stage": 2})
    snapshot = load_vllm_snapshot(tmp_path / "state.pt", expected_sha256=sha, expected_identity={"stage": 2},
                                 expected_layout=session.runtime.adapter.layout, expected_vocab_size=16)
    tensors = snapshot.export_tensors()
    for name in ("native", "unigram"):
        bank = getattr(expected.memory, name)
        masked = bank.rows.delta * bank.masks[:, None]
        keep = masked.ne(0).any(dim=1)
        assert keep.any()
        assert torch.equal(tensors[name + "_rows"], bank.rows.row_ids[keep])
        assert torch.equal(tensors[name + "_values"], masked[keep])
    assert session.memory_sha256() == before
    session.write(blocks[:2], reset=True)
    assert session.memory_sha256() != before
    session.write([], reset=True)
    assert session.memory_sha256() == empty


@pytest.mark.parametrize("rank", [0, 1])
def test_write_progress_every_500_completed_blocks_on_rank_zero(session, monkeypatch, capsys, rank):
    session.rank = rank
    monkeypatch.setattr(session.backend, "source_batch", lambda inputs: None)
    monkeypatch.setattr(session.backend, "write_batch", lambda inputs, source: (inputs[0].state,))
    session.write([[1, 2, 3]] * 5000)
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [r["written_blocks"] for r in rows] == (list(range(500, 5001, 500)) if rank == 0 else [])
    assert all(r["total_blocks"] == 5000 and r["elapsed_seconds"] >= 0 for r in rows)


def test_restored_online_state_continues_exactly(session, tmp_path):
    session.write([[1, 2, 1], [1, 3, 3]])
    path = tmp_path / "resume.pt"
    before = session.memory_sha256()
    digest = session.save(path)
    tail = [[4, 1, 2], [3, 5, 6]]
    session.write(tail)
    final = session.memory_sha256()
    assert session.restore(path, digest) == before
    session.write(tail)
    assert session.memory_sha256() == final
    assert session.state.memory.controllers[0, "shared"].ledger.block_count == 4
    other = native.NativeSession(session.runtime, {"checkpoint": "unrelated"})
    with pytest.raises(ValueError, match="different run"):
        other.restore(path, digest)
    record = torch.load(path, weights_only=True)
    record["state"]["unigram"]["rows"]["delta"].add_(1)
    torch.save(record, path)
    with pytest.raises(ValueError, match="wrong native continuation"):
        session.restore(path, digest)
    with pytest.raises(ValueError, match="content changed"):
        session.restore(path, native.digest(path))
    assert session.memory_sha256() == final


def test_native_teacher_forcing_matches_dense_logits(session):
    session.write([[1, 2, 3]])
    before = session.memory_sha256()
    prompt, targets = [1, 2], [3, 1, 2] * 15
    result = session.probe(prompt, targets, layers=False)
    logits = ev.inference_logits(session.runtime, session.backend, session.state, prompt + targets[:-1])
    losses = F.cross_entropy(logits[0, len(prompt)-1:].float(), torch.tensor(targets), reduction="none")
    assert torch.equal(torch.tensor(result["token_nll"]), losses)
    assert result["nll_sum"] == sum(losses.tolist())
    assert result["nll"] == pytest.approx(losses.mean().item())
    assert result["target_tokens"] == len(targets)
    assert session.memory_sha256() == before
    for invalid in ([[]], [[1] * 129], [[True]], [[16]]):
        with pytest.raises(ValueError):
            session.write(invalid, reset=True)
    with pytest.raises(ValueError, match="context"):
        session.probe([1] * session.max_length, [1, 2])
    assert session.memory_sha256() == before


def test_native_hidden_observations_are_prompt_only(session, monkeypatch):
    # The small collective fixture calls PLE and the LM head but normally
    # bypasses the outer layer modules. Add observation sites around that PLE.
    session.write([[1, 4, 1]])
    model = session.runtime.model
    layers = model.decoder.layers
    head = model.output_layer
    with pytest.raises(ValueError, match="incomplete native"):
        session.probe([1, 2], [3], layers=True)
    assert not any(layer._forward_hooks for layer in layers)
    assert not head._forward_pre_hooks
    for layer in layers:
        monkeypatch.setattr(layer, "forward", lambda hidden: (hidden, None))
    ple = layers[1].ple
    first = ple.register_forward_pre_hook(lambda m, args: (layers[0](args[0])[0], *args[1:]))
    second = ple.register_forward_hook(lambda m, args, out: layers[1](out)[0])
    try:
        query = [1, 2, 3]
        result = session.probe(query, [4, 5], layers=True)
        other = session.probe(query, [7] * 16, layers=True)
        assert result["layers"].shape == (1, 2, 10240)
        assert result["head"].shape == (1, 2560)
        assert result["logits"].shape == (1, 16)
        for key in ("layers", "head", "logits"):
            assert torch.equal(result[key], other[key])
            assert result[key].device.type == "cpu"
        assert result["token_nll"] == session.probe(query, [4, 5])["token_nll"]
        assert not any(layer._forward_hooks for layer in layers)
        assert not head._forward_pre_hooks
    finally:
        first.remove()
        second.remove()


def _worker(rank, rendezvous, folder):
    from native_collective_fixture import CollectiveRuntime
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=4,
                            timeout=timedelta(seconds=120))
    runtime = CollectiveRuntime(topology=DistributedTopology(expert_parallel_size=4), collectives=True)
    try:
        with ev.preserve_runtime(runtime):
            session = native.NativeSession(runtime, {"source": "ep-test"})
            with pytest.raises(ValueError, match="different"):
                session.write([[rank, 2, 1]])
            session.write([[1, 2, 1]], reset=True)
            state = session.memory_sha256()
            checkpoint = Path(folder) / "state.pt"
            sha = session.save(checkpoint)
            # Non-root EP ranks must follow rank 0's canonical write even if their local
            # source forward or writer would have diverged numerically across multi-block writes.
            orig_source = session.backend.source_batch
            if rank != 0:
                def noisy_source(inputs):
                    out = orig_source(inputs)
                    out[0].observation.hidden.add_(float(rank) * 1e-3)
                    return out
                session.backend.source_batch = noisy_source
            session.write([[2, 3, 4], [1, 2, 2]])
            session.backend.source_batch = orig_source
            assert len(set(ev.gather_objects(runtime, session.memory_sha256()))) == 1
            divergent = Path(folder) / "divergent.pt"
            if rank == 2:
                session.state.memory.unigram.rows.delta.add_(1.)
            with pytest.raises(ValueError, match="different"):
                session.export(divergent, {"step": 2})
            assert not divergent.exists()
            assert session.restore(checkpoint, sha) == state
            snap = Path(folder) / "snapshot.pt"
            bound = session.export(snap, {"step": 1})
            assert native.digest(snap) == bound
            result = session.probe([1, 2] * (rank+1), [2, rank])
            assert len(set(ev.gather_objects(runtime, result["nll"]))) == 4
            with pytest.raises(ValueError, match="outside native"):
                session.probe([1, 2], [16 if rank == 0 else 1])
            assert session.memory_sha256() == state
    finally:
        runtime.close()
        dist.destroy_process_group()


@pytest.mark.skipif(sys.platform != "linux" or not dist.is_available() or not dist.is_gloo_available(),
                    reason="requires Linux Gloo")
def test_four_rank_export_resume_and_independent_probes(tmp_path):
    mp.spawn(_worker, args=((tmp_path / "rendezvous").as_uri(), str(tmp_path)), nprocs=4, join=True)
