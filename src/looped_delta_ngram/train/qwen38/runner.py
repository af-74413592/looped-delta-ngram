"""Resumable local update loop, with no live trajectory crossing a checkpoint.

The caller binds the model, native callbacks and explicit training recipe.
This module does not load weights, select a fusion point or launch GPUs.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from numbers import Real

from torch import Tensor, nn

from .adjoint import AdjointBackward, DirectBackward, MultiTensorAdjointBridge, StreamingAdjointBackward
from .checkpoint import CheckpointBoundary, restore_checkpoint, save_checkpoint
from .data import TokenizedUpdateStream
from .retention import RetentionUpdateStream
from .schedule import run_optimizer_update


@dataclass(frozen=True)
class StepSummary:
    """Detached plan statistics; query_input_tokens includes the unshifted tail.

    This is not a model-throughput measurement: framing, native token dropping
    and any model-binding work are not inferred from plan token counts.
    """
    completed_updates: int
    kind: str
    loss_sum: float
    target_count: int
    normalized_loss: float | None
    gradient_norm: float
    optimizer_step_applied: bool
    write_blocks: int
    written_tokens: int
    query_blocks: int
    query_input_tokens: int


class TrainingSession:
    """Advance a frozen stream only after one complete successful update.

    backend_factory(bridge) returns a fresh backend for each update; bridge is
    None for direct mode and the one registered bridge otherwise. The factory
    must not reuse online state or reader tickets. Local failure marks the
    session unusable until restore: even a failed forward may have consumed
    RNG or changed external runtime state. Restoring external native caches is
    not implemented; bindings must use stateless forwards without such caches.

    A completed zero-gradient update advances the data cursor but does not
    advance Adam. No graph-bearing states are included in returned summaries
    or checkpoints. CUDA RNG capture is opt-in and bound into the manifest.
    """
    def __init__(self, module: nn.Module, optimizer, stream: TokenizedUpdateStream | RetentionUpdateStream, *,
                 backend_factory, manifest: dict, backward_mode: str,
                 query_batch_size: int, clip_norm: float, include_cuda_rng: bool, expert_contract: dict | None = None):
        if not isinstance(module, nn.Module) or type(stream) not in (TokenizedUpdateStream, RetentionUpdateStream):
            raise TypeError("session needs an nn.Module and a frozen tokenized or retention stream")
        if not callable(backend_factory):
            raise TypeError("backend_factory must be callable")
        if backward_mode not in ("direct", "adjoint", "streaming"):
            raise ValueError("backward_mode must be direct, adjoint or streaming")
        if type(query_batch_size) is not int or query_batch_size < 1:
            raise ValueError("query_batch_size must be a positive integer")
        if backward_mode != "streaming" and query_batch_size != 1:
            raise ValueError("query_batch_size is only configurable for streaming mode")
        if (isinstance(clip_norm, bool) or not isinstance(clip_norm, Real)
                or not math.isfinite(clip_norm) or clip_norm <= 0):
            raise ValueError("clip_norm must be positive and finite")
        if type(include_cuda_rng) is not bool:
            raise ValueError("include_cuda_rng must explicitly be boolean")
        if not isinstance(manifest, dict) or not manifest:
            raise ValueError("a nonempty explicit model/runtime/recipe identity manifest is required")
        # JSON bytes freeze caller-owned nested configuration and reject NaNs.
        bound_manifest = json.loads(json.dumps(manifest, allow_nan=False, sort_keys=True))
        if "local_training_session" in bound_manifest:
            raise ValueError("local_training_session is a reserved manifest field")
        parameters = [p for group in optimizer.param_groups for p in group["params"]]
        trainable = {id(p) for p in module.parameters() if p.requires_grad}
        if (len(parameters) != len({id(p) for p in parameters})
                or {id(p) for p in parameters} != trainable or not trainable):
            raise ValueError("optimizer must cover exactly this module's trainable parameters once")
        if stream.completed_updates != 0:
            raise ValueError("construct from a fresh stream, then restore the complete checkpoint")
        bound_manifest["local_training_session"] = {
            "schema": "qwen38_local_update_session_v1", "dataset_sha256": stream.data.sha256,
            "stream_recipe": stream.recipe.state_dict(), "backward_mode": backward_mode,
            "query_batch_size": query_batch_size, "clip_norm": float(clip_norm),
            "include_cuda_rng": include_cuda_rng, "checkpoint_boundary": "completed_update_empty_trajectories",
            "execution_topology": "single_process", "native_forward_cache": "disabled",
        }
        if expert_contract is not None:
            if type(expert_contract) is not dict or not expert_contract:
                raise ValueError("expert_contract must be a complete frozen provider contract")
            bound_manifest["local_training_session"]["expert_address"] = json.loads(
                json.dumps(expert_contract, sort_keys=True, allow_nan=False))
        self.module, self.optimizer, self.stream = module, optimizer, stream
        self.backend_factory = backend_factory
        self._manifest = bound_manifest
        self.backward_mode, self.query_batch_size = backward_mode, query_batch_size
        self.clip_norm, self.include_cuda_rng = float(clip_norm), include_cuda_rng
        self._busy = self._failed = False

    @property
    def completed_updates(self):
        return self.stream.completed_updates

    @property
    def boundary(self):
        return CheckpointBoundary(self.completed_updates, busy=self._busy, failed=self._failed)

    @property
    def manifest(self):
        return json.loads(json.dumps(self._manifest))

    def step(self) -> StepSummary:
        if self._busy or self._failed:
            raise RuntimeError("session is busy or failed; failed sessions require checkpoint restore")
        plan = self.stream.peek()  # Exhaustion does not poison a clean boundary.
        self._busy = True
        try:
            bridge = None if self.backward_mode == "direct" else MultiTensorAdjointBridge()
            backward = (DirectBackward() if bridge is None else
                        AdjointBackward(bridge) if self.backward_mode == "adjoint" else
                        StreamingAdjointBackward(bridge, self.query_batch_size))
            backend = self.backend_factory(bridge)
            if getattr(backend, "expert_contract", None) != self._manifest["local_training_session"].get("expert_address"):
                raise ValueError("backend expert provider differs from the checkpoint-bound session contract")
            applied = run_optimizer_update(plan, backend, self.optimizer,
                                           backward=backward, clip_norm=self.clip_norm)
            result = applied.execution
            # Convert every statistic before committing the data cursor. No
            # autograd-bearing memory or loss escapes this local scope.
            def scalar(value):
                return float(value.detach()) if isinstance(value, Tensor) else float(value)
            values = dict(kind=plan.kind, loss_sum=scalar(result.loss_sum), target_count=result.target_count,
                normalized_loss=scalar(result.normalized_loss) if result.normalized_loss is not None else None,
                gradient_norm=applied.gradient_norm, optimizer_step_applied=applied.optimizer_step_applied,
                write_blocks=result.write_blocks, written_tokens=result.written_tokens,
                query_blocks=result.query_blocks, query_input_tokens=result.query_input_tokens)
            self.optimizer.zero_grad(set_to_none=True)
            self.stream.commit()
            return StepSummary(self.completed_updates, **values)
        except BaseException:
            self._failed = True
            self.optimizer.zero_grad(set_to_none=True)
            raise
        finally:
            self._busy = False

    def save(self, path):
        return save_checkpoint(path, self.module, self.optimizer, boundary=self.boundary,
            manifest=self._manifest, data_cursor=self.stream.state_dict(), include_cuda_rng=self.include_cuda_rng)

    def restore(self, path):
        if self._busy:
            raise RuntimeError("cannot restore while an update is running")
        candidates = []

        def validate_cursor(cursor):
            candidates.append(type(self.stream).from_state_dict(self.stream.data, self.stream.recipe, cursor))

        result = restore_checkpoint(path, self.module, self.optimizer, expected_manifest=self._manifest,
            validate_cursor=validate_cursor, restore_cuda_rng=self.include_cuda_rng)
        self.stream = candidates[-1]
        self.optimizer.zero_grad(set_to_none=True)
        self._failed = False
        return result
