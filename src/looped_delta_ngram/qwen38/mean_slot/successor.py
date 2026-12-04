"""Source-only successor observations for the Qwen3.8 two-layer writer.

The Mean-Slot feature rule is reused, but the count namespace is deliberately not
called exact-key equivalent: native counts belong to physical PLE buckets;
unigram counts belong to token IDs. E/U are detached observations, never an
embedding prior in either memory bank and never registered backbone tables.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass
import hashlib
import json
import torch
from torch import Tensor

@dataclass(frozen=True)
class SuccessorConfig:
    mode: str = 'input_embedding'
    embedding_width: int = 2560
    unigram_direct_bypass: bool = True

    def __post_init__(self):
        if self.mode != 'input_embedding' or self.embedding_width != 2560 or self.unigram_direct_bypass is not True:
            raise ValueError('Mean-Slot requires input embeddings and the unigram direct bypass')

    def contract(self) -> dict:
        if self.mode == 'input_embedding':
            return {'schema': 'qwen38_input_successor', **asdict(self), 'selection': 'frozen E[next] for every valid adjacent source token', 'feature': '2560-dimensional FP32 input embedding for both banks', 'missing_next': 'zero across source-mask gaps and block ends', 'projection': 'zero-initialized bias-free 2560-to-target-hidden before SiLU', 'embedding_tables_registered': False, 'embedding_memory_prior': False, 'direct_target_bypass': self.unigram_direct_bypass, 'direct_target_rule': 'unigram target += g * E[next] before the target cap' if self.unigram_direct_bypass else 'none'}
        return {'schema': 'qwen38_source_successor', **asdict(self), 'selection': 'E[next] when pre-block bank row count is zero; U[next] otherwise', 'feature': 'one selected 2560-vector plus first-write bit; raw FP32 observations', 'alignment': "adjacent t+1 within this lane's current source write block only", 'missing_next': 'zero vector and zero first-write bit; no cross-block lookahead', 'native_count_namespace': 'owner and observed physical PLE bucket, not collision-resolved exact key', 'unigram_count_namespace': 'owner and unigram token ID including token zero', 'same_block': 'all events use unchanged pre-block active-row counts', 'pruning': 'first-write follows the active bank count, not the independent exposure ledger', 'native_path': 'none' if self.mode == 'none' else 'zero bias-free 2561-to-target-hidden before SiLU', 'unigram_path': 'none' if self.mode == 'none' else 'zero bias-free 2561-to-target-hidden before SiLU', 'score': 'no extra feature; indirect effect through capped target minus old row', 'gradient': 'E/U observations detached; successor projection, enabled direct scalar and original writer trainable', 'embedding_tables_registered': False, 'embedding_memory_prior': False, 'exact_mean_slot_isomorphism': False, 'direct_target_bypass': self.unigram_direct_bypass, 'direct_target_rule': 'unigram only: shared unconstrained FP32 scalar initialized zero times selected E/U[next], before target cap; first-write bit excluded' if self.unigram_direct_bypass else 'none'}

    @property
    def sha256(self) -> str:
        return hashlib.sha256(json.dumps(self.contract(), sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')).hexdigest()

@dataclass(frozen=True)
class InputSuccessorObservation:
    """Frozen source-only E[input_ids] for the single-card writer."""
    input_embeddings: Tensor
    source_mask: Tensor

    def __post_init__(self):
        values, mask = (self.input_embeddings, self.source_mask)
        if not isinstance(values, Tensor) or values.layout != torch.strided or values.ndim != 3 or (values.shape[0] < 1) or (values.shape[-1] != 2560) or (values.dtype not in (torch.float16, torch.bfloat16, torch.float32)):
            raise ValueError('input embeddings must be FP16/BF16/FP32 [B,T,2560]')
        if not isinstance(mask, Tensor) or mask.layout != torch.strided or mask.dtype != torch.bool or (mask.shape != values.shape[:2]) or (mask.device != values.device):
            raise ValueError('source_mask must be boolean [B,T] on the embedding device')
        if not bool(torch.isfinite(values.detach()[mask]).all()):
            raise ValueError('input_embeddings contains nonfinite source observations')
        object.__setattr__(self, 'input_embeddings', torch.where(mask[..., None], values.detach().float(), 0.0))
        object.__setattr__(self, 'source_mask', mask.detach().clone())

    def next_embeddings(self) -> Tensor:
        values, mask = (self.input_embeddings.detach(), self.source_mask)
        following = torch.zeros_like(values)
        adjacent = mask[:, :-1] & mask[:, 1:]
        following[:, :-1] = torch.where(adjacent[..., None], values[:, 1:], 0.0)
        return following
