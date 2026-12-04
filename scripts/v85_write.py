"""Scoped V8.5 successor observation: every valid event receives [E[next], 1].

The existing writer, projection, fixed EMA and frozen embedding tables are not
modified. Only v7_runtime's imported event feature binding changes in scope.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
from pathlib import Path
from threading import RLock

import torch

WRITER_SCHEMA = "v85_input_only_successor_v1"
FEATURE_MODE = "all_valid_input_constant_one"
_LOCK = RLock()


def input_only_successor_features(observed_embeddings, next_output_embeddings,
                                  positions, pre_counts):
    """Same four-argument ABI as V7.5, with no dependence on U or counts.

    Inputs are unshifted E[t]. The missing successor at the block boundary
    zeros the entire feature, including its bit. Malformed event indices fail.
    """
    if (observed_embeddings.ndim != 2
            or next_output_embeddings.shape != observed_embeddings.shape
            or next_output_embeddings.device != observed_embeddings.device):
        raise ValueError("V8.5 requires aligned input/output observations [tokens, hidden]")
    if (positions.ndim != 1 or positions.dtype != torch.long
            or pre_counts.shape != positions.shape
            or positions.device != observed_embeddings.device
            or pre_counts.device != positions.device):
        raise ValueError("V8.5 requires one position and pre-block count per event on the writer device")
    length, width = observed_embeddings.shape
    if not positions.numel():
        return observed_embeddings.new_zeros((positions.numel(), width + 1))
    if length == 0:
        raise ValueError("V8.5 cannot address an empty source block")
    # Runtime events are already valid indices. Keep a CPU-only defensive
    # check so this extension introduces no device-to-host sync per GPU write.
    if positions.device.type == "cpu" and torch.any((positions < 0) | (positions >= length)):
        raise ValueError("V8.5 event positions must address the current source block")
    valid = positions + 1 < length
    successors = observed_embeddings.detach()[(positions + 1).clamp(0, length - 1)]
    selected = torch.where(valid[:, None], successors, torch.zeros_like(successors))
    return torch.cat((selected, valid.to(selected.dtype)[:, None]), dim=-1)


def writer_identity():
    return {
        "schema": WRITER_SCHEMA,
        "feature_mode": FEATURE_MODE,
        "valid_event": "0 <= source_position < source_block_tokens - 1",
        "valid_feature": "concat(stopgrad(raw frozen E[token_t_plus_1]), one)",
        "invalid_feature": "all zeros, including the final coordinate",
        "output_embedding_U": "ignored; existing aligned argument retained for ABI parity",
        "pre_block_count": "ignored by this feature only; original counters and EMA remain intact",
        "projection": "reuse trained bias-free hidden_size+1 projection; do not reinitialize",
        "fixed_ema": "unchanged bias-corrected alpha=0.99",
        "patch_binding": "v7_runtime.event_successor_features",
        "lifecycle": "scoped through training, backward recomputation and evaluation; restore on exit",
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def assert_input_only_active(runtime=None):
    if runtime is None:
        import v7_runtime as runtime
    if runtime.event_successor_features is not input_only_successor_features:
        raise RuntimeError("V8.5 input-only writer scope is not active")


@contextmanager
def input_only_writes(*, runtime=None):
    """Patch only the runtime binding; nested calls and exceptions restore it.

    Unknown third-party replacements are refused, rather than being silently
    overwritten. Use one independent process per training arm as in V8. This
    is not thread-local isolation for unrelated legacy runners in one process.
    """
    if runtime is None:
        import v7_runtime as runtime
    from looped_delta_ngram.memory.next_token import event_successor_features
    with _LOCK:
        previous = runtime.event_successor_features
        if previous not in (event_successor_features, input_only_successor_features):
            raise RuntimeError("refusing to overwrite an unknown successor-feature binding")
        runtime.event_successor_features = input_only_successor_features
        try:
            yield
        finally:
            overwritten = runtime.event_successor_features is not input_only_successor_features
            runtime.event_successor_features = previous
            if overwritten:
                raise RuntimeError("V8.5 successor-feature binding changed inside its scope; original restored")


def e_only_writes(runner=None):
    """Compatibility spelling for evaluation callers; runner is not mutated."""
    return input_only_writes()
