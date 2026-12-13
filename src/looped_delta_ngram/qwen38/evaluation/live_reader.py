"""Read a writable TP trajectory without materializing whole frozen banks per block."""
import torch

from ..mean_slot.online import OnlineMemory
from ..mean_slot.vllm_live import require
from ..mean_slot.vllm_snapshot import _check_owner


class LiveReader:
    """Only the leader owns rows. Every rank receives the same requested FP32 residuals."""

    content_sha256 = None  # Only a sealed snapshot has a content digest.
    owner_id = 0

    def __init__(self, worker, memory, native_rows: int, unigram_rows: int):
        store = worker._live_rt.store
        self.device, self.layout, self.vocab_size = store.device, store.layout, store.vocab_size
        self.native_row_count, self.unigram_row_count = native_rows, unigram_rows
        self._broadcast = worker._tp_broadcast_tensor
        self._memory = memory
        require(all(type(n) is int and n >= 0 for n in (native_rows, unigram_rows)), "invalid live row counts")
        if worker.rank == 0:
            require(isinstance(memory, OnlineMemory) and all(owner == 0 for owner, _ in memory.controllers),
                    "live reader requires the single owner-zero trajectory")
            # ActiveRowBank validates lexicographic ordering. With a single owner,
            # the physical row column is already strictly sorted for searchsorted.
            require(len(memory.native.rows) == native_rows and len(memory.unigram.rows) == unigram_rows
                    and memory.native.rows.device == memory.unigram.rows.device == self.device,
                    "live row counts or device differ from the online banks")
        else:
            require(memory is None, "only rank zero can own the live memory")
        # The head regions never change over a worker's trajectory. Keep the
        # tiny device table across commits instead of copying offsets per block.
        with torch.inference_mode(False):
            if not hasattr(store, "_reader_bounds"):
                offsets = self.layout.head_offsets
                ends = offsets[1:] + (self.layout.row_capacity,)
                store._reader_bounds = torch.tensor([offsets, ends], dtype=torch.long, device=self.device)
        self._bounds = store._reader_bounds
        self._versions = tuple(t._version for t in self._tensors())

    def _tensors(self):
        yield self._bounds
        if self._memory is not None:
            for bank in (self._memory.native, self._memory.unigram):
                yield from (bank.rows.owner_ids, bank.rows.row_ids, bank.rows.delta, bank.masks)

    def check_intact(self):
        if tuple(t._version for t in self._tensors()) != self._versions:
            raise RuntimeError("live reader tensors were mutated after commit")

    def to(self, device):
        require(torch.device(device) == self.device, "live reader must stay on the worker device")
        return self

    def lookup_native(self, native_ids, *, owner_id=0, valid_mask=None):
        return self._lookup(native_ids, owner_id, valid_mask, native=True)

    def lookup_unigram(self, input_ids, *, owner_id=0, valid_mask=None):
        return self._lookup(input_ids, owner_id, valid_mask, native=False)

    @torch.inference_mode(False)
    @torch.no_grad()
    def _lookup(self, ids, owner_id, mask, *, native):
        _check_owner(owner_id)
        self.check_intact()
        require(isinstance(ids, torch.Tensor) and ids.layout == torch.strided and ids.device == self.device
                and ids.dtype in (torch.int32, torch.int64)
                and ((ids.ndim == 2 and ids.shape[1] == 16) if native else ids.ndim == 1),
                "invalid native_ids or input_ids shape, device or dtype")
        n = len(ids)
        if mask is not None:
            require(isinstance(mask, torch.Tensor) and mask.layout == torch.strided and mask.device == self.device
                    and mask.dtype == torch.bool and mask.shape == (n,), "invalid valid_mask")
        lo, hi = self._bounds.unbind() if native else (0, self.vocab_size)
        valid = (ids >= lo) & (ids < hi)
        if mask is not None:
            valid |= ~(mask[:, None] if native else mask)
        error = "native ID outside PLE head region" if native else "token ID outside vocabulary range"
        if self.device.type == "cuda":
            torch._assert_async(valid.all(), error)
        else:
            require(bool(valid.all()), error)

        # NCCL may update the destination outside the model's inference-mode
        # scope. Both sender and receivers allocate ordinary tensors here.
        shape = (n, self.layout.input_dim)
        if self._memory is None:
            out = torch.empty(shape, dtype=torch.float32, device=self.device)
        else:
            bank = self._memory.native if native else self._memory.unigram
            keys = bank.rows.row_ids
            if not len(keys) or not n:
                out = bank.rows.delta.new_zeros(shape)
            else:
                query = ids.to(torch.long)
                if mask is not None:
                    query = torch.where(mask[:, None] if native else mask, query, 0)
                # Native zero is real, physical row zero is padding. Unigram
                # rows are the vocabulary token IDs themselves.
                query = query.reshape(-1) + 1 if native else query.contiguous()
                pos = torch.searchsorted(keys, query).clamp_max_(len(keys) - 1)
                hit = keys[pos] == query
                values = bank.masks[pos, None] * bank.rows.delta[pos]
                out = torch.where(hit[:, None], values, 0.).reshape(shape)
                if mask is not None:
                    out = torch.where(mask[:, None], out, 0.)
        return self._broadcast(out)
