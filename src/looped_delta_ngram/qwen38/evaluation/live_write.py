"""Evaluation-only canonical writer. Materialize full snapshots only at boundaries."""
import torch

from ..mean_slot.native_capture import NativeBaseObservation
from ..mean_slot.successor import InputSuccessorObservation
from ..mean_slot.vllm_live import assemble_tp_attention_sum, require
from .live_reader import LiveReader
from .live_state import _collect


def _update(writer, memory, epoch, support, attention, embeddings):
    """Use the calibrated Tier-B feature, write and budget operations without an eager snapshot."""
    writer.check()
    framed = support["framed"]
    hidden, base = support["hidden"], support["base_embeddings"]
    n, device = framed.total_length, hidden.device
    require(framed.prefix_ids == writer.prefix_ids and hidden.shape == base.shape == (1, n, 2560)
            and support["native_ids"].shape == (1, n, 16) and attention.shape == (1, n, n)
            and attention.dtype == torch.float32 and embeddings.shape == (framed.body_length, 2560)
            and torch.isfinite(embeddings).all(), "invalid support capture")
    ids = torch.tensor([framed.input_ids], device=device, dtype=torch.long)
    address, write, features = (mask[None] for mask in framed.masks(device))
    native = support["native_ids"].long()
    owner = torch.zeros(1, dtype=torch.long, device=device)
    obs = NativeBaseObservation(
        base_rows=torch.where(address[..., None, None], base.reshape(1, n, 16, 160).float(), 0.),
        native_ids=torch.where(address[..., None], native, 0),
        physical_rows=writer.layout.physical_rows(native, address), owner_ids=owner,
        valid_mask=address, write_mask=write, native_dtype=str(base.dtype).removeprefix("torch."),
        lookup_backend="vllm_native_ple", mode="evidence")
    padded = embeddings.new_zeros((1, n, 2560))
    padded[0, framed.prefix_length:] = embeddings
    captured = writer.addons.features(hidden, features, summed_attention=attention)
    events = writer.addons.writer(captured, obs, ids, memory.memory, owner_ids=owner,
                                  successor=InputSuccessorObservation(padded, write),
                                  **writer.caps_provider(ids[write]))
    ctl = memory.controllers.get((0, writer.policy.populations[0].name))
    require(epoch == (0 if ctl is None else ctl.ledger.block_count), "writer ledger and epoch disagree")
    return memory.apply_block(events, block_indices={0: epoch}, prior_probabilities=writer.priors,
                              prior_contract_sha256=writer.prior_contract_sha256).state


class LiveWriteMixin:
    @torch.inference_mode(False)
    @torch.no_grad()
    def mean_slot_commit_rows(self):
        """Advance rank zero's trajectory and make the next lookup use its current masks."""
        store = self._live_rt.store

        def admission():
            self._live_check()
            require(self._vllm_idle() and store.active is None and store.pending is not None
                    and self._pending_support is not None, "expected one completed support request")
            req = store.pending
            rec = store.slots[req["slot"]]
            require(req["kind"] == "support" and req["slot"] not in self._readonly_slots
                    and rec.epoch == req["epoch"] and rec.identity_sha256 == req["previous_identity"]
                    and len(self._pending_support["qsa_probs"]) == len(self._qsa_layers),
                    "wrong active slot, epoch or QSA layers")
            return {k: req[k] for k in ("slot", "epoch", "input_sha256", "request_id", "previous_identity")}

        req = _collect(self, admission)
        slot, epoch = req["slot"], req["epoch"]
        support = self._pending_support
        framed = support["framed"]
        ids = torch.tensor(framed.body_tokens, device=self.device, dtype=torch.long)
        embeddings = self._live_backbone.embed_tokens(ids).detach().float()
        gathered = [self._tp_all_gather_qsa_layer(p) for p in support["qsa_probs"]]
        memory = None

        def write():
            nonlocal memory
            attention = assemble_tp_attention_sum(
                [list(rank) for rank in zip(*gathered, strict=True)],
                expected_layers=len(self._qsa_layers), expected_total_heads=self._qsa_total_heads,
                expected_length=framed.total_length, device=self.device)
            memory = _update(self._live_writer, self._live_memories[slot], epoch, support, attention, embeddings)
            return len(memory.native.rows), len(memory.unigram.rows)

        counts = _collect(self, write, leader=True)
        reader = LiveReader(self, memory, *counts)
        row = store.adopt_committed_snapshot(slot=slot, epoch=epoch + 1, request_id=req["request_id"],
                                             previous_identity=req["previous_identity"], snapshot=reader)
        if self.rank == 0:
            self._live_memories[slot] = memory
        self._pending_support = None
        self._live_check()
        return dict(rank=self.rank, **row)
