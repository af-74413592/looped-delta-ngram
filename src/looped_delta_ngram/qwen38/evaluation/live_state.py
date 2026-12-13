"""Writable TP continuations. Only rank zero owns the unmasked online memory."""
from dataclasses import asdict
import hashlib
from pathlib import Path

import torch

from ..mean_slot.checkpoint import _content_sha256
from ..mean_slot.vllm_live import LIVE_PROTOCOL, require
from ..mean_slot.vllm_snapshot import FrozenMeanSlotVLLMSnapshot, save_vllm_snapshot
from ..mean_slot.controller import BudgetController
from ..mean_slot.online import OnlineMemory, ScoredBank
from ..mean_slot.state import ActiveRowBank
from .native import _save_state

_FORMAT = "qwen38_live_continuation"
_TENSORS = (("native_rows", torch.int64), ("native_values", torch.float32),
            ("unigram_rows", torch.int64), ("unigram_values", torch.float32))


def _memory_payload(memory):
    # Keep the CPU tensors independent of any larger backing storages.
    def copy(t):
        return None if t is None else t.detach().to("cpu", copy=True).contiguous()

    data = dict(controllers={k: ctl.tensor_state_dict() for k, ctl in memory.controllers.items()})
    for name in ("native", "unigram"):
        bank = getattr(memory, name)
        data[name] = {key: copy(getattr(bank, key)) for key in ("scores", "masks", "priors")}
        data[name]["rows"] = {key: copy(getattr(bank.rows, key)) for key in
                              ("owner_ids", "row_ids", "delta", "counts", "base_rows")}
    return data


def _memory_from_payload(policy, device, data):
    budgets = {p.name: p.budget for p in policy.populations}
    controllers = {
        key: BudgetController.from_tensor_state_dict(
            value, expected_contract_sha256=policy.frequency_contract_sha256,
            expected_budget=budgets[key[1]], expected_kappa=policy.kappa)
        for key, value in data["controllers"].items()
    }

    def bank(part):
        rows = ActiveRowBank(**{k: v.to(device) for k, v in part["rows"].items()})
        return ScoredBank(rows, **{k: None if part[k] is None else part[k].to(device)
                                  for k in ("scores", "masks", "priors")})

    return OnlineMemory(policy, bank(data["native"]), bank(data["unigram"]), controllers)


def _collect(worker, produce, *, leader=False):
    """Propagate local failures before the next collective or state publication."""
    report = None
    if not leader or worker.rank == 0:
        try:
            report = (None, produce())
        except Exception as exc:
            report = (f"rank {worker.rank}: {exc}", None)
    reports = ([worker._tp_broadcast_object(report)] if leader else worker._tp_all_gather_objects(report))
    for error, _ in reports:
        if error is not None:
            raise ValueError(error)
    require(all(r == reports[0] for r in reports), "TP workers disagree on continuation or active slot")
    return reports[0][1]


def _admit(worker, slot, path=None, identity=None, *, restore=None, frozen=False, seal=False):
    def check():
        worker._live_check()
        store = worker._live_rt.store
        require(store.initialized and worker._vllm_idle() and not worker._live_calls
                and worker._pending_support is None and store.pending is None and store.active is None,
                "continuation requires idle workers and no pending support")
        require(slot in store.slots and (frozen or slot not in worker._readonly_slots),
                "unknown or read-only slot")
        rec = store.slots[slot]
        active = (slot, rec.epoch, rec.identity_sha256, rec.snapshot.content_sha256, worker._live_rt.binding_sha256)
        if seal:
            return active
        require(path.is_absolute() and not path.is_symlink(), "need an absolute non-symlink path")
        require(isinstance(identity, dict) and identity, "missing continuation identity")
        epoch = identity.get("epoch", rec.epoch if frozen else None)
        require(type(epoch) is int and epoch >= 0 and (restore is not None or epoch == rec.epoch),
                "wrong slot epoch")
        require(identity.get("slot", slot) == slot, "wrong continuation slot")
        if restore is None:
            require(rec.snapshot.content_sha256 is not None, "unsealed slot cannot be saved or exported")
            require(identity.get("state_content_sha256", rec.snapshot.content_sha256) == rec.snapshot.content_sha256,
                    "wrong active snapshot content")
        return active, str(path), _content_sha256(identity), restore, frozen

    _collect(worker, check)
    return worker._live_rt.store.slots[slot]


def _contract(writer, identity):
    checkpoint = writer.checkpoint_sha256
    require(checkpoint and identity.get("checkpoint_sha256", checkpoint) == checkpoint, "wrong writer checkpoint")
    return dict(checkpoint=checkpoint, prior=writer.prior_contract_sha256,
                pool=writer.addons.features.calibration_identity_sha256, policy=asdict(writer.policy),
                prefix=writer.prefix_ids, layout=asdict(writer.layout), vocab=writer.vocab_size)


def _materialize(writer, slot, epoch, memory, device):
    expected = {(0, pop.name): epoch for pop in writer.policy.populations} if epoch else {}
    require(memory.policy == writer.policy and
            {k: ctl.ledger.block_count for k, ctl in memory.controllers.items()} == expected,
            "writer policy or ledger clock differs from slot epoch")
    identity = dict(protocol=LIVE_PROTOCOL, slot=slot, epoch=epoch)
    if epoch:
        identity["checkpoint_sha256"] = writer.checkpoint_sha256
    return FrozenMeanSlotVLLMSnapshot.from_online_memory(
        memory, layout=writer.layout, vocab_size=writer.vocab_size, source_owner_id=0,
        identity=identity, device=device)


def _publish(worker, slot, epoch, source):
    """Materialize once on rank zero. Replace readers only after all TP hashes agree."""
    store = worker._live_rt.store
    memory, tensors, snapshot = None, {}, None

    def prepare():
        nonlocal memory, tensors
        memory, expected, state_sha = source()
        snap = _materialize(worker._live_writer, slot, epoch, memory, worker.device)
        require(expected is None or expected == snap.content_sha256, "wrong snapshot content")
        tensors = snap.export_tensors()
        return dict(identity=snap.identity, content_sha256=snap.content_sha256,
                    state_sha256=state_sha, shapes={k: tuple(t.shape) for k, t in tensors.items()})

    header = _collect(worker, prepare, leader=True)

    def allocate():
        if worker.rank:
            for name, dtype in _TENSORS:
                tensors[name] = torch.empty(header["shapes"][name], dtype=dtype, device=worker.device)

    _collect(worker, allocate)
    for name, _ in _TENSORS:
        if tensors[name].numel():
            worker._tp_broadcast_tensor(tensors[name])

    def rebuild():
        nonlocal snapshot
        snapshot = FrozenMeanSlotVLLMSnapshot.from_tensors(
            **tensors, layout=store.layout, vocab_size=store.vocab_size, identity=header["identity"],
            source_kind="online_memory", device=worker.device)
        require(snapshot.content_sha256 == header["content_sha256"], "corrupted TP snapshot broadcast")
        return snapshot.content_sha256

    _collect(worker, rebuild)
    store.load_external_snapshot(slot, snapshot, epoch=epoch)
    if worker.rank == 0:
        worker._live_memories[slot] = memory
    return header


class LiveStateMixin:
    """Add quiescent save, restore and bound export RPCs to the live vLLM extension."""

    @torch.inference_mode(False)
    @torch.no_grad()
    def mean_slot_seal(self, slot):
        """Replace interim readers with the canonical effective view without advancing the writer."""
        rec = _admit(self, slot, seal=True)
        header = _publish(self, slot, rec.epoch,
                          lambda: (self._live_memories[slot], rec.snapshot.content_sha256, None))
        return dict(rank=self.rank, slot=slot, epoch=rec.epoch, content_sha256=header["content_sha256"])

    @torch.inference_mode(False)
    @torch.no_grad()
    def mean_slot_save_continuation(self, slot, path, identity):
        rec = _admit(self, slot, Path(path), identity)

        def save():
            writer, memory = self._live_writer, self._live_memories[slot]
            contract = _contract(writer, identity)
            snap = _materialize(writer, slot, rec.epoch, memory, self.device)
            require(snap.content_sha256 == rec.snapshot.content_sha256,
                    "writer state differs from active snapshot")
            payload = _memory_payload(memory)
            state_sha = _content_sha256(payload)
            record = dict(format=_FORMAT, slot=slot, identity=identity, writer=contract,
                          state=payload, state_sha256=state_sha, content_sha256=snap.content_sha256)
            digest = _save_state(path, record)
            return dict(slot=slot, epoch=rec.epoch, sha256=digest, state_sha256=state_sha,
                        content_sha256=snap.content_sha256)

        return dict(rank=self.rank, **_collect(self, save, leader=True))

    @torch.inference_mode(False)
    @torch.no_grad()
    def mean_slot_restore_continuation(self, slot, path, sha256, identity):
        """Stage the writer and broadcast only effective tensors. Publish after all ranks verify."""
        path = Path(path)
        _admit(self, slot, path, identity, restore=sha256)
        epoch = identity["epoch"]

        def read():
            writer = self._live_writer
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                    digest.update(chunk)
                require(digest.hexdigest() == sha256, "wrong continuation SHA256")
                stream.seek(0)
                data = torch.load(stream, map_location="cpu", weights_only=True)
            require(data.get("format") == _FORMAT and data["slot"] == slot
                    and _content_sha256(data["identity"]) == _content_sha256(identity)
                    and data["writer"] == _contract(writer, identity),
                    "wrong continuation format, identity, slot, checkpoint or calibration")
            require(_content_sha256(data["state"]) == data["state_sha256"], "continuation state changed")
            memory = _memory_from_payload(writer.policy, self.device, data["state"])
            expected = data["content_sha256"]
            require(expected is not None and identity.get("state_content_sha256", expected) == expected,
                    "wrong restored snapshot content")
            return memory, expected, data["state_sha256"]

        header = _publish(self, slot, epoch, read)
        return dict(rank=self.rank, slot=slot, epoch=epoch, sha256=sha256,
                    content_sha256=header["content_sha256"], state_sha256=header["state_sha256"])

    @torch.inference_mode(False)
    @torch.no_grad()
    def mean_slot_export_bound(self, slot, path, identity):
        rec = _admit(self, slot, Path(path), identity, frozen=True)

        def publish():
            snap = rec.snapshot
            bound = FrozenMeanSlotVLLMSnapshot.from_tensors(
                **snap.to("cpu").export_tensors(), layout=snap.layout, vocab_size=snap.vocab_size,
                identity=identity, source_kind=snap.source_kind)
            require(bound.content_sha256 == snap.content_sha256, "snapshot content changed during binding")
            return save_vllm_snapshot(path, snapshot=bound)

        return dict(rank=self.rank, slot=slot, epoch=rec.epoch, **_collect(self, publish, leader=True))
