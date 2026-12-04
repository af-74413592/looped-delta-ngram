from __future__ import annotations
from dataclasses import dataclass
from typing import Mapping
import torch
from torch import Tensor
@dataclass(frozen=True)
class PLELayout:
    """Pinned single-PLE layout; offsets/sizes must come from native buffers."""
    head_offsets: tuple[int, ...]
    head_vocab_sizes: tuple[int, ...]
    input_dim: int = 2560
    row_width: int = 160
    heads_per_order: int = 8
    orders: tuple[int, ...] = (2, 3)
    hc_count: int = 4
    ple_layer_id: int = 2

    def __post_init__(self):
        if (self.input_dim, self.row_width, self.heads_per_order, self.orders, self.hc_count, self.ple_layer_id) != (2560, 160, 8, (2, 3), 4, 2):
            raise ValueError('layout differs from the audited Qwen3.8-Flash-Next text config')
        if len(self.head_offsets) != 16 or len(self.head_vocab_sizes) != 16:
            raise ValueError('native PLE requires 16 head offsets and sizes')
        end = 0
        for offset, size in zip(self.head_offsets, self.head_vocab_sizes):
            if type(offset) is not int or type(size) is not int or offset != end or (size < 1):
                raise ValueError('head regions must be positive, contiguous, and order-major')
            end = offset + size

    @classmethod
    def from_native(cls, config: Mapping, offsets: Tensor, sizes: Tensor):
        text = config.get('text_config', config)
        expected = {'hidden_size': 2560, 'ple_embed_dim': 2560, 'ngram_size': 3, 'heads_per_ngram': 8, 'hc_count': 4, 'ple_layer_ids': [2]}
        if any((text.get(key) != value for key, value in expected.items())):
            raise ValueError('model config does not match the audited native PLE interface')
        if offsets.dtype != torch.long or sizes.dtype != torch.long:
            raise ValueError('native addressing buffers must be int64')
        if offsets.ndim != 1 or sizes.ndim != 1:
            raise ValueError('native addressing buffers must be vectors')
        return cls(tuple(offsets.cpu().tolist()), tuple(sizes.cpu().tolist()))

    @property
    def row_capacity(self):
        return self.head_offsets[-1] + self.head_vocab_sizes[-1]

    def physical_rows(self, native_ids: Tensor, mask: Tensor) -> Tensor:
        """Map native row 0 (valid) to state row 1; only masked tokens become 0."""
        if native_ids.dtype != torch.long or native_ids.ndim != 3 or native_ids.shape[-1] != 16 or (mask.shape != native_ids.shape[:2]) or (mask.device != native_ids.device):
            raise ValueError('native IDs/mask must be int64 [B,T,16] and [B,T] on one device')
        offsets = native_ids.new_tensor(self.head_offsets)
        ends = offsets + native_ids.new_tensor(self.head_vocab_sizes)
        valid = mask.bool()[..., None]
        if bool((valid & ((native_ids < offsets) | (native_ids >= ends))).any()):
            raise ValueError('native ID lies outside its checkpoint-defined head region')
        return torch.where(valid, native_ids + 1, 0)
