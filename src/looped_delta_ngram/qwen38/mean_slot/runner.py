"""Resumable owner update loop, with no live trajectory crossing a checkpoint.

The caller binds the model, native callbacks and explicit training recipe.
This module does not load weights, select a fusion point or launch GPUs.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass, field, fields
import copy
import json
import math
from numbers import Real
from torch import Tensor, nn
from .adjoint import AdjointBackward, DirectBackward, MultiTensorAdjointBridge, StreamingAdjointBackward
from .checkpoint import CheckpointBoundary, restore_checkpoint, save_checkpoint
from .data import TokenizedUpdateStream
from .distributed import DistributedTopology, run_distributed_update
from .online import OnlinePolicy
from .retention import RetentionUpdateStream
from .writer import TwoBankWriter

def writer_parameter_diagnostics(module: nn.Module) -> dict[str, float]:
    """Detached current parameter values for the actual two-bank writer.

    The native/unigram_successor_projection_weight_norm fields are separate
    full-weight L2 norms; unigram_direct_g is the signed linear bypass scalar,
    not a sigmoid or magnitude. Disabled paths are omitted rather than zeroed.
    This also works before the first update for an explicit initialization log.
    """
    writer = module if isinstance(module, TwoBankWriter) else getattr(module, 'writer', None)
    result = {}
    if isinstance(writer, TwoBankWriter):
        for name in ('native', 'unigram'):
            projection = getattr(writer, name).successor_projection
            if projection is not None:
                result[f'{name}_successor_projection_weight_norm'] = float(projection.weight.detach().double().norm())
        direct = writer.unigram.direct_coefficient
        if direct is not None:
            result['unigram_direct_g'] = float(direct.detach())
    return result

def memory_diagnostics(module: nn.Module, backend=None) -> dict:
    """Numeric observations only; no acceptance thresholds or training decisions.

    Empty groups keep their counts but omit undefined rates/quantiles. The
    backend owns one update's detached samples; initialization has parameters
    only. This helper neither changes state nor participates in checkpoint
    identity, model inputs, routing, loss or optimizer control.
    """
    getter = getattr(backend, 'memory_diagnostics', None)
    observations = getter() if callable(getter) else {}
    result = {**observations, 'parameters': writer_parameter_diagnostics(module)}

    def omit_undefined(value):
        if isinstance(value, dict):
            return {key: omit_undefined(item) for key, item in value.items() if item is not None}
        if isinstance(value, (list, tuple)):
            return [omit_undefined(item) for item in value]
        return value
    return omit_undefined(result)

def bind_clean_method(session_contract, module, expert_contract):
    """Freeze the exact-only clean method independently of caller manifest labels."""
    if getattr(module, 'readout_mode', None) == 'mean_slot':
        if expert_contract is not None:
            raise ValueError('Mean-Slot training cannot bind a validation expert provider')
        session_contract['mean_slot_method'] = json.loads(json.dumps(module.contract(), sort_keys=True, allow_nan=False))

def validate_clean_backend_modules(backend, module):
    """The backend must use the same add-ons that the session optimizer owns."""
    if getattr(module, 'readout_mode', None) != 'mean_slot':
        return
    scope = getattr(backend, 'read_scope', None)
    for name, bound in (('writer', getattr(backend, 'writer', None)), ('features', getattr(backend, 'feature_producer', None)), ('fusion', getattr(scope, 'fusion', None))):
        if bound is not getattr(module, name):
            raise ValueError(f"Mean-Slot backend {name} is not the session module's {name} instance")

@dataclass(frozen=True)
class StepSummary:
    """Detached plan statistics; query_input_tokens includes the unshifted tail.

    This is not a model-throughput measurement: framing, native token dropping
    and any model-binding work are not inferred from plan token counts.
    memory_diagnostics replaces the earlier separate parameter/null logs.
    Its parameter snapshot is post-update; all write/read observations are
    from this update's original forwards. Compatibility properties below are
    not dataclass fields and therefore do not duplicate serialized logs.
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
    memory_diagnostics: dict = field(default_factory=dict)

    @property
    def writer_parameter_diagnostics(self):
        return self.memory_diagnostics.get('parameters', {})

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
    The Mean-Slot method also binds its online policy before the first write,
    via policy= or the caller's JSON manifest["online_policy"]. This covers
    budget populations, kappa, frequency-prior identity and native state cap.
    The explicit topology binds rank and both process groups into checkpoints.
    Every update validates the native schedule, then reduces writer gradients
    across owners after backward and before clipping or the optimizer step.
    """

    def __init__(self, module: nn.Module, optimizer, stream: TokenizedUpdateStream | RetentionUpdateStream, *, backend_factory, manifest: dict, backward_mode: str, query_batch_size: int, clip_norm: float, include_cuda_rng: bool, expert_contract: dict | None=None, policy: OnlinePolicy | None=None, topology: DistributedTopology | None=None):
        if not isinstance(module, nn.Module) or type(stream) not in (TokenizedUpdateStream, RetentionUpdateStream):
            raise TypeError('session needs an nn.Module and a frozen tokenized or retention stream')
        if not callable(backend_factory):
            raise TypeError('backend_factory must be callable')
        if backward_mode not in ('direct', 'adjoint', 'streaming'):
            raise ValueError('backward_mode must be direct, adjoint or streaming')
        if type(query_batch_size) is not int or query_batch_size < 1:
            raise ValueError('query_batch_size must be a positive integer')
        if backward_mode != 'streaming' and query_batch_size != 1:
            raise ValueError('query_batch_size is only configurable for streaming mode')
        if isinstance(clip_norm, bool) or not isinstance(clip_norm, Real) or (not math.isfinite(clip_norm)) or (clip_norm <= 0):
            raise ValueError('clip_norm must be positive and finite')
        if type(include_cuda_rng) is not bool:
            raise ValueError('include_cuda_rng must explicitly be boolean')
        if not isinstance(manifest, dict) or not manifest:
            raise ValueError('a nonempty explicit model/runtime/recipe identity manifest is required')
        bound_manifest = json.loads(json.dumps(manifest, allow_nan=False, sort_keys=True))
        if 'local_training_session' in bound_manifest:
            raise ValueError('local_training_session is a reserved manifest field')
        parameters = [p for group in optimizer.param_groups for p in group['params']]
        trainable = {id(p) for p in module.parameters() if p.requires_grad}
        if len(parameters) != len({id(p) for p in parameters}) or {id(p) for p in parameters} != trainable or (not trainable):
            raise ValueError("optimizer must cover exactly this module's trainable parameters once")
        if stream.completed_updates != 0:
            raise ValueError('construct from a fresh stream, then restore the complete checkpoint')
        topology = DistributedTopology() if topology is None else topology
        if not isinstance(topology, DistributedTopology):
            raise TypeError('topology must be a DistributedTopology')
        bound_manifest['local_training_session'] = {'schema': 'qwen38_local_update_session', 'dataset_sha256': stream.data.sha256, 'stream_recipe': stream.recipe.state_dict(), 'backward_mode': backward_mode, 'query_batch_size': query_batch_size, 'clip_norm': float(clip_norm), 'include_cuda_rng': include_cuda_rng, 'checkpoint_boundary': 'completed_update_empty_trajectories', 'execution_topology': topology.contract(), 'native_forward_cache': 'disabled'}
        bind_clean_method(bound_manifest['local_training_session'], module, expert_contract)
        if policy is not None:
            if not isinstance(policy, OnlinePolicy):
                raise TypeError('policy must be an OnlinePolicy')
            declared = json.loads(json.dumps(asdict(policy), allow_nan=False))
            if bound_manifest.setdefault('online_policy', declared) != declared:
                raise ValueError('caller manifest and supplied online policy differ')
        if 'mean_slot_method' in bound_manifest['local_training_session']:
            declared = bound_manifest.get('online_policy')
            if type(declared) is not dict or declared.get('readout') != 'mean_slot' or set(declared) != {item.name for item in fields(OnlinePolicy)}:
                raise ValueError('Mean-Slot training requires the complete online_policy in its checkpoint manifest')
        if expert_contract is not None:
            if type(expert_contract) is not dict or not expert_contract:
                raise ValueError('expert_contract must be a complete frozen provider contract')
            bound_manifest['local_training_session']['expert_address'] = json.loads(json.dumps(expert_contract, sort_keys=True, allow_nan=False))
        self.module, self.optimizer, self.stream = (module, optimizer, stream)
        self.backend_factory = backend_factory
        self.topology = topology
        self._manifest = bound_manifest
        self.backward_mode, self.query_batch_size = (backward_mode, query_batch_size)
        self.clip_norm, self.include_cuda_rng = (float(clip_norm), include_cuda_rng)
        self._busy = self._failed = False
        self._initial_diagnostics = memory_diagnostics(module)

    @property
    def initial_diagnostics(self):
        """Frozen construction-time numbers for the trial/formal startup log."""
        return copy.deepcopy(self._initial_diagnostics)

    @property
    def completed_updates(self):
        return self.stream.completed_updates

    @property
    def boundary(self):
        return CheckpointBoundary(self.completed_updates, busy=self._busy, failed=self._failed)

    @property
    def manifest(self):
        return json.loads(json.dumps(self._manifest))

    def _validate_topology(self, topology=None):
        topology = self.topology if topology is None else topology
        if not isinstance(topology, DistributedTopology):
            raise ValueError('backend must retain its explicit DistributedTopology')
        if topology.contract() != self._manifest['local_training_session']['execution_topology']:
            raise ValueError('execution topology differs from the checkpoint-bound session')

    def step(self) -> StepSummary:
        if self._busy or self._failed:
            raise RuntimeError('session is busy or failed; failed sessions require checkpoint restore')
        plan = self.stream.peek()
        self._busy = True
        try:
            self._validate_topology()
            bridge = None if self.backward_mode == 'direct' else MultiTensorAdjointBridge()
            backward = DirectBackward() if bridge is None else AdjointBackward(bridge) if self.backward_mode == 'adjoint' else StreamingAdjointBackward(bridge, self.query_batch_size)
            backend = self.backend_factory(bridge)
            backend_topology = getattr(backend, 'topology', None)
            if backend_topology is None:
                # Preserve custom single-process backends; distributed execution
                # must retain the actual groups rather than a string label.
                if (getattr(backend, 'execution_topology', 'single_process') != 'single_process'
                        or self.topology.contract()['world_size'] != 1):
                    raise ValueError('distributed backend must retain its explicit DistributedTopology')
            else:
                self._validate_topology(backend_topology)
            backend_clean = getattr(getattr(backend, 'policy', None), 'readout', None) == 'mean_slot'
            if backend_clean != ('mean_slot_method' in self._manifest['local_training_session']):
                raise ValueError('backend readout differs from the checkpoint-bound method')
            if backend_clean and json.loads(json.dumps(asdict(backend.policy))) != self._manifest['online_policy']:
                raise ValueError('backend online policy differs from the checkpoint-bound budget, cap or prior')
            if getattr(backend, 'expert_contract', None) != self._manifest['local_training_session'].get('expert_address'):
                raise ValueError('backend expert provider differs from the checkpoint-bound session contract')
            validate_clean_backend_modules(backend, self.module)
            applied = run_distributed_update(plan, backend, self.optimizer, topology=self.topology,
                                             backward=backward, clip_norm=self.clip_norm)
            result = applied.execution

            def scalar(value):
                return float(value.detach()) if isinstance(value, Tensor) else float(value)
            values = dict(kind=plan.kind, loss_sum=scalar(result.loss_sum), target_count=result.target_count, normalized_loss=scalar(result.normalized_loss) if result.normalized_loss is not None else None, gradient_norm=applied.gradient_norm, optimizer_step_applied=applied.optimizer_step_applied, write_blocks=result.write_blocks, written_tokens=result.written_tokens, query_blocks=result.query_blocks, query_input_tokens=result.query_input_tokens, memory_diagnostics=memory_diagnostics(self.module, backend))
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
        self._validate_topology()
        return save_checkpoint(path, self.module, self.optimizer, boundary=self.boundary, manifest=self._manifest, data_cursor=self.stream.state_dict(), include_cuda_rng=self.include_cuda_rng)

    def restore(self, path):
        if self._busy:
            raise RuntimeError('cannot restore while an update is running')
        self._validate_topology()
        candidates = []

        def validate_cursor(cursor):
            candidates.append(type(self.stream).from_state_dict(self.stream.data, self.stream.recipe, cursor))
        result = restore_checkpoint(path, self.module, self.optimizer, expected_manifest=self._manifest, validate_cursor=validate_cursor, restore_cuda_rng=self.include_cuda_rng)
        self.stream = candidates[-1]
        self.optimizer.zero_grad(set_to_none=True)
        self._failed = False
        return result
