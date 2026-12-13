"""Exercise the real memory, exposure ledger, snapshot and TP continuation RPCs on CPU."""
from datetime import timedelta
import sys
from types import SimpleNamespace as NS

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from looped_delta_ngram.evaluation.journal import sha
from looped_delta_ngram.qwen38.evaluation.live_state import LiveStateMixin
from looped_delta_ngram.qwen38.mean_slot.layout import PLELayout
from looped_delta_ngram.qwen38.mean_slot.online import BudgetPopulation, OnlineMemory, OnlinePolicy
from looped_delta_ngram.qwen38.mean_slot.vllm_live import MeanSlotLiveStore
from looped_delta_ngram.qwen38.mean_slot.vllm_snapshot import FrozenMeanSlotVLLMSnapshot, load_vllm_snapshot
from looped_delta_ngram.qwen38.mean_slot.vllm_worker import MeanSlotVLLMWorkerExtension
from looped_delta_ngram.qwen38.mean_slot.writer import BankWriteEvents, TwoBankWriteEvents


LAYOUT = PLELayout(tuple(range(0, 256, 16)), (16,) * 16)
POLICY = OnlinePolicy("a" * 64, (BudgetPopulation("shared", ("native", "unigram"), 34.),))
IDENTITY = dict(job_sha256="c" * 64, state="F1", epoch=1)


class Worker(LiveStateMixin, MeanSlotVLLMWorkerExtension):
    def __init__(self, rank=0, size=1):
        self.rank, self._tp_size, self.device = rank, size, torch.device("cpu")
        self._tp_control_group = self._tp_device_group = None
        self.model_runner = NS(req_states=NS(num_reqs=0), execute_model_state=None)
        self.store = MeanSlotLiveStore(LAYOUT, self.device)
        self.store.initialized = True
        self._live_rt = NS(store=self.store, binding_sha256="b" * 64)
        self._readonly_slots = {"empty"}
        self._live_calls, self._pending_support = [], None
        self._live_writer, self._live_memories = None, {}
        if rank == 0:
            self._live_writer = NS(policy=POLICY, checkpoint_sha256="f" * 64, prior_contract_sha256="a" * 64,
                                   addons=NS(features=NS(calibration_identity_sha256="1" * 64)),
                                   prefix_ids=self.store.prefix_ids, layout=LAYOUT, vocab_size=self.store.vocab_size)
            self._live_memories["default"] = OnlineMemory.empty(POLICY)

    def _live_check(self):
        for rec in self.store.slots.values():
            rec.snapshot.check_intact()

    def write(self, value):
        owner = torch.tensor([0])
        events = TwoBankWriteEvents(
            owner,
            BankWriteEvents("native", owner, torch.tensor([1]), torch.full((1, 160), value),
                            torch.ones(1), torch.full((1, 160), .5)),
            BankWriteEvents("unigram", owner, torch.tensor([7]), torch.full((1, 2560), value),
                            torch.ones(1), torch.zeros(1, 2560)))
        epoch = self.store.slots["default"].epoch
        memory = self._live_memories["default"].apply_block(
            events, block_indices={0: epoch}, prior_probabilities={("native", 1): .1, ("unigram", 7): .1},
            prior_contract_sha256="a" * 64).state
        snap = FrozenMeanSlotVLLMSnapshot.from_online_memory(memory, layout=LAYOUT)
        self.store.load_external_snapshot("default", snap, epoch=epoch + 1)
        self._live_memories["default"] = memory


def test_seal_precedes_checkpoint_and_export_without_advancing_writer(tmp_path):
    w = Worker()
    w.write(1.)
    rec = w.store.slots["default"]
    canonical = rec.snapshot.content_sha256
    memory = w._live_memories["default"]
    rec.snapshot = NS(content_sha256=None, check_intact=lambda: None)
    path = tmp_path / "state.pt"
    with pytest.raises(ValueError, match="unsealed"):
        w.mean_slot_save_continuation("default", path, IDENTITY)
    with pytest.raises(ValueError, match="unsealed"):
        w.mean_slot_export_bound("default", path, IDENTITY)
    assert not path.exists()
    with pytest.raises(ValueError, match="read-only"):
        w.mean_slot_seal("empty")
    with torch.inference_mode():
        result = w.mean_slot_seal("default")
        assert result == dict(rank=0, slot="default", epoch=1, content_sha256=canonical)
        assert w.mean_slot_seal("default") == result
    assert w._live_memories["default"] is memory
    assert w.mean_slot_save_continuation("default", path, IDENTITY)["content_sha256"] == canonical
    assert w.mean_slot_export_bound("default", tmp_path / "snapshot.pt", IDENTITY)["content_sha256"] == canonical
    w.write(2.)
    assert w.store.slots["default"].epoch == 2


def test_writable_resume_and_bound_snapshot(tmp_path):
    w = Worker()
    empty_path, state, frozen = [tmp_path / name for name in ("empty.pt", "state.pt", "snapshot.pt")]
    start = dict(IDENTITY, state="F0", epoch=0)
    empty = w.mean_slot_save_continuation("default", empty_path, start)
    w.write(1.)
    first = w.mean_slot_save_continuation("default", state, IDENTITY)
    assert first["sha256"] == sha(state)
    w.write(2.)
    end = dict(IDENTITY, epoch=2)
    direct = w.mean_slot_save_continuation("default", tmp_path / "direct.pt", end)
    with torch.inference_mode():
        assert w.mean_slot_restore_continuation("default", empty_path, empty["sha256"], start) == empty
        assert w.mean_slot_restore_continuation("default", state, first["sha256"], IDENTITY) == first
        binding = dict(job_sha256="d"*64, state="F1", state_content_sha256=first["content_sha256"])
        receipt = w.mean_slot_export_bound("default", frozen, binding)
    reloaded = load_vllm_snapshot(frozen, expected_sha256=receipt["sha256"], expected_identity=binding)
    assert reloaded.content_sha256 == first["content_sha256"]
    assert w._live_memories["default"].controllers[0, "shared"].ledger.block_count == 1
    w.write(2.)
    resumed = w.mean_slot_save_continuation("default", tmp_path / "resumed.pt", end)
    assert resumed["state_sha256"] == direct["state_sha256"]
    assert resumed["content_sha256"] == direct["content_sha256"]
    with pytest.raises(ValueError, match="format"):
        w.mean_slot_restore_continuation("default", frozen, receipt["sha256"], IDENTITY)
    assert w.store.slots["default"].epoch == 2


def test_resume_rejects_wrong_input_and_tampering_without_changing_live_state(tmp_path):
    w, state = Worker(), tmp_path / "state.pt"
    w.write(1.)
    first = w.mean_slot_save_continuation("default", state, IDENTITY)
    w.write(2.)
    before = w.store.slots["default"]
    memory = w._live_memories["default"]
    with pytest.raises(ValueError, match="epoch"):
        w.mean_slot_save_continuation("default", state, IDENTITY)
    with pytest.raises(ValueError, match="identity"):
        w.mean_slot_restore_continuation("default", state, first["sha256"], dict(IDENTITY, state="F2"))
    with pytest.raises(ValueError, match="epoch"):
        w.mean_slot_restore_continuation("default", state, first["sha256"], dict(IDENTITY, epoch=True))
    w._live_writer.addons.features.calibration_identity_sha256 = "2" * 64
    with pytest.raises(ValueError, match="calibration"):
        w.mean_slot_restore_continuation("default", state, first["sha256"], IDENTITY)
    w._live_writer.addons.features.calibration_identity_sha256 = "1" * 64
    data = torch.load(state, weights_only=True)
    data["state"]["native"]["scores"].add_(1.)
    torch.save(data, state)
    with pytest.raises(ValueError, match="SHA256"):
        w.mean_slot_restore_continuation("default", state, first["sha256"], IDENTITY)
    with pytest.raises(ValueError, match="state changed"):
        w.mean_slot_restore_continuation("default", state, sha(state), IDENTITY)
    with pytest.raises(ValueError, match="read-only"):
        w.mean_slot_restore_continuation("empty", state, first["sha256"], IDENTITY)
    w._pending_support = {}
    with pytest.raises(ValueError, match="idle"):
        w.mean_slot_export_bound("default", state, IDENTITY)
    assert w.store.slots["default"] is before and w._live_memories["default"] is memory


def _parallel(rank, rendezvous, path, digest):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=60))
    try:
        w = Worker(rank, 2)
        with torch.inference_mode():
            with pytest.raises(ValueError, match="SHA256"):
                w.mean_slot_restore_continuation("default", path, "a"*64, IDENTITY)
            assert w.store.slots["default"].epoch == 0
            result = w.mean_slot_restore_continuation("default", path, digest, IDENTITY)
            assert w.store.slots["default"].epoch == 1
            assert w.store.slots["default"].snapshot.content_sha256 == result["content_sha256"]
            assert bool(w._live_memories) == (rank == 0)
            rec = w.store.slots["default"]
            rec.snapshot = NS(content_sha256=None, check_intact=lambda: None)
            broadcast = w._tp_broadcast_tensor

            def corrupt(tensor):
                broadcast(tensor)
                if rank == 1 and tensor.dtype == torch.float32:
                    tensor.add_(1.)

            w._tp_broadcast_tensor = corrupt
            with pytest.raises(ValueError, match="corrupted TP snapshot"):
                w.mean_slot_seal("default")
            assert w.store.slots["default"] is rec
            w._tp_broadcast_tensor = broadcast
            sealed = w.mean_slot_seal("default")
            assert sealed == dict(rank=rank, slot="default", epoch=1, content_sha256=result["content_sha256"])
            assert w.store.slots["default"].snapshot.content_sha256 == result["content_sha256"]
            assert bool(w._live_memories) == (rank == 0)
            other = path.with_name("other.pt")
            with pytest.raises(ValueError, match="disagree"):
                w.mean_slot_save_continuation("default", other, dict(IDENTITY, stage=rank))
            assert not other.exists()
            out = w.mean_slot_save_continuation("default", other, IDENTITY)
            assert out["state_sha256"] == result["state_sha256"] and out["sha256"] == sha(other)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(sys.platform != "linux" or not dist.is_available() or not dist.is_gloo_available(),
                    reason="requires Linux Gloo")
def test_collective_restore_and_rejection(tmp_path):
    w, path = Worker(), tmp_path / "state.pt"
    w.write(1.)
    receipt = w.mean_slot_save_continuation("default", path, IDENTITY)
    mp.spawn(_parallel, args=((tmp_path / "group").as_uri(), path, receipt["sha256"]), nprocs=2, join=True)
