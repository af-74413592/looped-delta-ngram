"""Explicit priors for second-layer native and newly added unigram memory.

Qwen3.8 already has pretrained bigram/trigram PLE rows. It has no pretrained
unigram table at this boundary. The unigram branch is therefore an independent
zero-base additive memory, not a second copy of token input embeddings.
This class binds state/update semantics; a native reader still owns fusion,
slot selection, precision, and distributed execution.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import math

import torch
from torch import Tensor

from .state import ActiveRowBank, COMPLETE_ROW_EMA, ZERO_BASE_BIAS_CORRECTED_EMA, StateCapPolicy


NATIVE_ROW_WIDTH = 160
UNIGRAM_ROW_WIDTH = 2560


@dataclass(frozen=True)
class Qwen38TrainingMemory:
    native: ActiveRowBank
    unigram: ActiveRowBank
    alpha: float = .99
    state_caps: StateCapPolicy = field(default_factory=StateCapPolicy)
    unigram_alpha: float | None = field(default=None, kw_only=True)

    def __post_init__(self):
        if self.native.width != NATIVE_ROW_WIDTH or self.unigram.width != UNIGRAM_ROW_WIDTH:
            raise ValueError("Qwen3.8 requires separate native-160 and unigram-2560 banks")
        if self.native.device != self.unigram.device:
            raise ValueError("both banks must use the writer device")
        if (type(self.alpha) not in (float, int) or not math.isfinite(self.alpha)
                or not 0 <= self.alpha < 1):
            raise ValueError("alpha must be finite and in [0, 1)")
        if (self.unigram_alpha is not None and
                (type(self.unigram_alpha) not in (float, int) or not 0 <= self.unigram_alpha <= 1)):
            raise ValueError("unigram_alpha must be finite and in [0, 1]")
        if bool(torch.count_nonzero(self.unigram.base_rows)):
            raise ValueError("the new second-layer unigram table has no pretrained base")
        if not isinstance(self.state_caps, StateCapPolicy):
            raise ValueError("state_caps must be an immutable StateCapPolicy")

    @classmethod
    def empty(cls, *, device="cpu", alpha: float = .99,
              state_caps: StateCapPolicy | None = None, unigram_alpha: float | None = None) -> Qwen38TrainingMemory:
        return cls(ActiveRowBank.empty(NATIVE_ROW_WIDTH, device),
                   ActiveRowBank.empty(UNIGRAM_ROW_WIDTH, device), alpha,
                   StateCapPolicy() if state_caps is None else state_caps, unigram_alpha=unigram_alpha)

    def write_native(self, owner_ids: Tensor, row_ids: Tensor,
                     complete_targets: Tensor, effective_base_rows: Tensor, *, diagnostics=None) -> Qwen38TrainingMemory:
        """Native T0 stays external and frozen; store one ordinary-EMA patch."""
        native = self.native.upsert_block(owner_ids, row_ids, complete_targets,
            effective_base_rows, mode=COMPLETE_ROW_EMA, alpha=self.alpha, state_cap=self.state_caps.native,
            diagnostics=diagnostics)
        return replace(self, native=native)

    def write_unigram(self, owner_ids: Tensor, row_ids: Tensor,
                      targets: Tensor, *, diagnostics=None) -> Qwen38TrainingMemory:
        """Update the new zero-base branch; no token-embedding prior is added.

        A row ID belongs to the caller's declared unigram address space. The
        per-row count is not permission to merge different normalized keys
        sharing a hash slot; the address adapter must resolve such collisions.
        """
        base = torch.zeros_like(targets, requires_grad=False)
        alpha = self.alpha if self.unigram_alpha is None else self.unigram_alpha
        unigram = self.unigram.upsert_block(owner_ids, row_ids, targets, base,
            mode=ZERO_BASE_BIAS_CORRECTED_EMA, alpha=alpha, state_cap=self.state_caps.unigram,
            diagnostics=diagnostics)
        return replace(self, unigram=unigram)

    def read_native(self, owner_ids: Tensor, row_ids: Tensor,
                    effective_base_rows: Tensor, *, mask=None, gamma=None) -> Tensor:
        return self.native.read(owner_ids, row_ids, effective_base_rows, mask=mask, gamma=gamma)

    def read_unigram(self, owner_ids: Tensor, row_ids: Tensor, *, mask=None, gamma=None) -> Tensor:
        """Only the online unigram contribution; it is exactly zero when empty."""
        zeros = self.unigram.delta.new_zeros((len(row_ids), UNIGRAM_ROW_WIDTH))
        return self.unigram.read(owner_ids, row_ids, zeros, mask=mask, gamma=gamma)
