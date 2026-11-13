"""Lossless two-byte storage for per-layer expert IDs.

PyTorch's uint16 shell dtype supports storage, copies and serialization but
not every indexing/comparison kernel. Keep it in persistent state; use an
int16 view for bit-preserving gathers and bounded int32 temporaries when IDs
must be interpreted numerically. Addresses and posting offsets are separate.
"""
from __future__ import annotations

import torch
from torch import Tensor


def code_storage_dtype(units: int) -> torch.dtype:
    """Local IDs are zero-based, so 65,536 units fit without truncation."""
    return torch.uint16 if units <= 65_536 else torch.int64


def code_storage_view(codes: Tensor) -> Tensor:
    """Indexable, zero-copy bit view; signed values are not numeric IDs."""
    return codes.view(torch.int16) if codes.dtype == torch.uint16 else codes


def code_ids(codes: Tensor) -> Tensor:
    """Numeric IDs for a caller-selected block; never retain a widened table."""
    return codes.to(torch.int32) if codes.dtype == torch.uint16 else codes


def stored_codes(codes: Tensor, units: int) -> Tensor:
    """Convert already-validated IDs to their canonical persistent dtype."""
    return codes.to(code_storage_dtype(units)).contiguous()


def take_code_rows(codes: Tensor, indices, *, dtype: torch.dtype) -> Tensor:
    """Gather first, then widen/convert only selected rows when necessary."""
    selected = code_storage_view(codes)[indices]
    if codes.dtype == torch.uint16:
        selected = selected.view(torch.uint16)
    return selected.to(dtype)
