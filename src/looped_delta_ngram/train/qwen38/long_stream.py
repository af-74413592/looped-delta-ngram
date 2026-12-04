"""Explicit finite TBPTT windows with persistent numerical memory.

This is the Qwen3.8 long-stream extension, not the original V7.5 objective.
Each successful optimizer boundary detaches all writer/EMA/mask/code history.
Later losses cannot train writes from earlier windows. Numerical memory,
source framing history, exposure counts, kappa and q continue unchanged.
Windows keep the existing four-QA-updates/one-raw-update schedule. Corpus
composition, task boundaries and old-task questions are explicit input plans;
this module never invents labels or concatenates independently named owners.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
import copy
import hashlib
import json
import math
from types import MappingProxyType

import torch
from torch import Tensor, nn

from .adjoint import AdjointBackward, DirectBackward, MultiTensorAdjointBridge, StreamingAdjointBackward
from .backend import NativeTrajectoryState
from .checkpoint import CheckpointBoundary, restore_checkpoint, save_checkpoint
from .controller import BudgetController
from .online import OnlineMemory, OnlinePolicy, ScoredBank
from .retrieval import RetrievalState
from .runner import StepSummary, bind_clean_method, memory_diagnostics, validate_clean_backend_modules
from .schedule import Trajectory, UpdatePlan, WriteBlock, run_optimizer_update
from .state import ActiveRowBank
from .expert_code import ExpertCodeIndex


_STATE_SCHEMA = "qwen38_detached_long_stream_state_v2"
_EXPERT_STATE_SCHEMA = "qwen38_detached_long_stream_state_v3"
# v1 stores the last block score and lacks the history needed for a cross-block mean.
_CLEAN_STATE_SCHEMA = "qwen38_v8_clean_detached_long_stream_state_v2"


def _hash(value):
    return hashlib.sha256(json.dumps(value, allow_nan=False, sort_keys=True,
                                    separators=(",", ":")).encode("utf-8")).hexdigest()


def _exact(value, keys, name):
    if type(value) is not dict or set(value) != set(keys):
        raise ValueError(f"{name} fields differ")


def _copy_tensor(value, *, device=None):
    if not isinstance(value, Tensor) or value.layout != torch.strided or value.device.type == "meta":
        raise ValueError("long-stream state requires materialized strided tensors")
    return value.detach().to(device=device or value.device).clone()


def _bank_record(bank):
    return {"rows": {field.name: _copy_tensor(getattr(bank.rows, field.name), device="cpu")
                     for field in fields(ActiveRowBank)},
            "scores": _copy_tensor(bank.scores, device="cpu"),
            "masks": _copy_tensor(bank.masks, device="cpu"),
            "priors": None if bank.priors is None else _copy_tensor(bank.priors, device="cpu")}


def _retrieval_record(state):
    if state is None:
        return None
    return {field.name: (state.bank if field.name == "bank" else
                         _copy_tensor(getattr(state, field.name), device="cpu"))
            for field in fields(RetrievalState)}


def trajectory_state_dict(state: NativeTrajectoryState) -> dict:
    """Independent CPU snapshot; never serialize a graph or runtime binding."""
    if not isinstance(state, NativeTrajectoryState):
        raise TypeError("persistent state must be NativeTrajectoryState")
    memory = state.memory
    clean = memory.policy.readout == "v8_clean"
    if clean and state.expert_index is not None:
        raise ValueError("V8 clean training state cannot carry a validation expert index")
    result = {"schema": _CLEAN_STATE_SCHEMA if clean else _STATE_SCHEMA, "policy": asdict(memory.policy),
            "owner_name": state.owner_name, "owner_id": state.owner_id,
            "source_history": list(state.source_history),
            "native": _bank_record(memory.native), "unigram": _bank_record(memory.unigram)}
    if not clean:
        for bank in ("native", "unigram"):
            result[bank + "_retrieval"] = _retrieval_record(getattr(memory, bank + "_retrieval"))
    result["controllers"] = [{"owner": owner, "population": name, "state": controller.tensor_state_dict()}
                             for (owner, name), controller in sorted(memory.controllers.items())]
    if state.expert_index is not None:
        state.expert_index.check_memory(memory)
        result["schema"] = _EXPERT_STATE_SCHEMA
        result["expert_index"] = state.expert_index.state_dict()
    return result


def restore_trajectory_state(record, *, policy: OnlinePolicy, history_tokens: int,
                             device="cpu") -> NativeTrajectoryState:
    """Validate into detached new storage; bind the actual backend afterwards."""
    clean = policy.readout == "v8_clean"
    accepted = (_CLEAN_STATE_SCHEMA,) if clean else (_STATE_SCHEMA, _EXPERT_STATE_SCHEMA)
    if type(record) is not dict or record.get("schema") not in accepted:
        raise ValueError("long-stream state schema differs from the readout policy")
    expert = record["schema"] == _EXPERT_STATE_SCHEMA
    keys = ("schema", "policy", "owner_name", "owner_id", "source_history", "native", "unigram", "controllers")
    if not clean:
        keys += ("native_retrieval", "unigram_retrieval")
    _exact(record, keys + (("expert_index",) if expert else ()), "trajectory state")
    if _hash(record["policy"]) != _hash(asdict(policy)):
        raise ValueError("long-stream state schema or policy differs")
    name, owner, history = record["owner_name"], record["owner_id"], record["source_history"]
    if (type(name) is not str or not name.strip() or type(owner) is not int or owner < 0
            or type(history) is not list or len(history) > history_tokens
            or any(type(token) is not int or token < 0 for token in history)):
        raise ValueError("invalid long-stream owner or source history")
    banks, retrievals = [], []
    for bank_name in ("native", "unigram"):
        value = record[bank_name]
        _exact(value, ("rows", "scores", "masks", "priors"), "scored bank")
        _exact(value["rows"], (field.name for field in fields(ActiveRowBank)), "active bank")
        bank = ActiveRowBank(**{key: _copy_tensor(tensor, device=device) for key, tensor in value["rows"].items()})
        if bool((bank.owner_ids != owner).any()):
            raise ValueError("persistent bank contains another owner's rows")
        banks.append(ScoredBank(bank, _copy_tensor(value["scores"], device=device),
                                _copy_tensor(value["masks"], device=device),
                                None if value["priors"] is None else _copy_tensor(value["priors"], device=device)))
        value = None if clean else record[bank_name + "_retrieval"]
        if value is None:
            retrievals.append(None)
        else:
            _exact(value, (field.name for field in fields(RetrievalState)), "retrieval")
            if value["bank"] != bank_name:
                raise ValueError("persistent retrieval bank differs")
            retrievals.append(RetrievalState(bank_name, **{
                key: _copy_tensor(tensor, device=device) for key, tensor in value.items() if key != "bank"}))
    if type(record["controllers"]) is not list:
        raise ValueError("controllers must be a record list")
    populations = {population.name: population for population in policy.populations}
    controllers = {}
    for value in record["controllers"]:
        _exact(value, ("owner", "population", "state"), "controller")
        key = (value["owner"], value["population"])
        if (type(value["owner"]) is not int or value["owner"] != owner
                or type(value["population"]) is not str or value["population"] not in populations
                or key in controllers):
            raise ValueError("persistent controller owner/population differs")
        controllers[key] = BudgetController.from_tensor_state_dict(value["state"],
            expected_contract_sha256=policy.frequency_contract_sha256,
            expected_budget=populations[value["population"]].budget, expected_kappa=policy.kappa)
    memory = OnlineMemory(policy, *banks, controllers, *retrievals)
    block_count = next(iter(controllers.values())).ledger.block_count if controllers else 0
    for bank_name, bank, retrieval in zip(("native", "unigram"), banks, retrievals):
        if bool((bank.rows.counts > block_count).any()):
            raise ValueError("row counts exceed the owner block clock")
        if retrieval is not None and bool((retrieval.occurrence_block_ids >= block_count).any()):
            raise ValueError("occurrence slots exceed the owner block clock")
        population = next(p.name for p in policy.populations if bank_name in p.banks)
        controller = controllers.get((owner, population))
        if controller is not None:
            codes = torch.full_like(bank.rows.row_ids, 0 if bank_name == "native" else 1, dtype=torch.int8)
            exposures = controller.ledger.lookup_counts_batch(codes, bank.rows.row_ids, device=bank.rows.device)
            if bool((exposures < bank.rows.counts).any()):
                raise ValueError("active row count exceeds its full exposure history")
    expert_index = ExpertCodeIndex.from_state_dict(record["expert_index"], device=device) if expert else None
    if expert_index is not None:
        expert_index.check_memory(memory)
        if policy.readout != "v75_slots":
            raise ValueError("expert state requires occurrence readout")
    return NativeTrajectoryState(name, owner, memory, tuple(history), object(), expert_index)


def detach_trajectory_state(state: NativeTrajectoryState) -> NativeTrajectoryState:
    """Cut TBPTT history on-device, without a host roundtrip or shared storage."""
    def bank(value):
        rows = ActiveRowBank(**{field.name: _copy_tensor(getattr(value.rows, field.name))
                                for field in fields(ActiveRowBank)})
        return ScoredBank(rows, _copy_tensor(value.scores), _copy_tensor(value.masks),
                          None if value.priors is None else _copy_tensor(value.priors))
    def retrieval(value):
        return None if value is None else RetrievalState(value.bank, **{
            field.name: _copy_tensor(getattr(value, field.name))
            for field in fields(RetrievalState) if field.name != "bank"})
    memory = state.memory
    detached = OnlineMemory(memory.policy, bank(memory.native), bank(memory.unigram), memory.controllers,
                            retrieval(memory.native_retrieval), retrieval(memory.unigram_retrieval))
    return replace(state, memory=detached, _binding=object(),
                   expert_index=None if state.expert_index is None else state.expert_index.clone())


def split_trajectory(trajectory: Trajectory, *, max_write_blocks: int) -> tuple[Trajectory, ...]:
    """Split only before the next write after the cap; retain exact query order.

    No query is synthesized at a cut. This low-level helper may yield a
    source-only chunk: the caller must schedule meaningful intermediate query
    targets before using such chunks in a FrozenLongStreamPlan.
    """
    if type(trajectory) is not Trajectory or type(max_write_blocks) is not int or max_write_blocks < 1:
        raise ValueError("a trajectory and positive write-block cap are required")
    chunks, current, writes = [], [], 0
    for operation in trajectory.operations:
        if isinstance(operation, WriteBlock) and writes == max_write_blocks:
            chunks.append(replace(trajectory, operations=tuple(current)))
            current, writes = [], 0
        current.append(operation)
        writes += isinstance(operation, WriteBlock)
    if current or not chunks:
        chunks.append(replace(trajectory, operations=tuple(current)))
    return tuple(chunks)


@dataclass(frozen=True)
class FrozenLongStreamPlan:
    """Complete, explicit windows; same name always means the same owner.

    Require whole 4QA+1raw cycles and original lane counts (4/1). Paused owners
    keep their state. Every window requires supervised targets; empty lanes
    are permitted, but owners cannot change
    qa/raw kind or world_id. No implicit reset, wrap, data shuffle or eviction.
    """
    windows: tuple[UpdatePlan, ...]
    max_write_blocks_per_owner: int

    def __post_init__(self):
        windows = tuple(self.windows)
        cap = self.max_write_blocks_per_owner
        if type(cap) is not int or cap < 1 or not windows or len(windows) % 5:
            raise ValueError("long-stream plan needs whole 4QA+1raw cycles and a positive window cap")
        identities = {}
        for index, plan in enumerate(windows):
            kind = "raw" if index % 5 == 4 else "qa"
            if (type(plan) is not UpdatePlan or plan.kind != kind
                    or len(plan.trajectories) != (1 if kind == "raw" else 4)):
                raise ValueError("long-stream windows require four QA updates with four lanes then one raw lane")
            if not plan.target_count:
                raise ValueError("every training window requires actual supervised query targets")
            for trajectory in plan.trajectories:
                identity = (kind, trajectory.world_id)
                if identities.setdefault(trajectory.id, identity) != identity:
                    raise ValueError("persistent owner cannot change kind or world identity")
                if sum(isinstance(op, WriteBlock) for op in trajectory.operations) > cap:
                    raise ValueError("trajectory exceeds its explicit TBPTT write-block cap")
        object.__setattr__(self, "windows", windows)

    @property
    def sha256(self):
        windows = [asdict(window) for window in self.windows]
        # Preserve legacy plan identities when no question labels were bound.
        # Explicit categories are hashed, so resume cannot relabel observations.
        for window in windows:
            for trajectory in window["trajectories"]:
                for operation in trajectory["operations"]:
                    if operation.get("question_kind", False) is None:
                        operation.pop("question_kind")
        return _hash({"schema": "qwen38_long_stream_windows_v1", "windows": windows,
                      "max_write_blocks_per_owner": self.max_write_blocks_per_owner})

    def expected_owners(self, completed_updates, history_tokens):
        """One replay at restore/inspection; normal steps use expected_owner_changes."""
        result = {}
        for index in range(completed_updates):
            result.update(self.expected_owner_changes(index, result, history_tokens))
        return result

    def expected_owner_changes(self, window_index, known, history_tokens):
        """Inspect only this window, retaining O(owners) session metadata.

        No table of every owner's history at every window is stored. The
        returned entries are committed only after execution and validation.
        """
        changed, following_owner = {}, len(known)
        for trajectory in self.windows[window_index].trajectories:
            if trajectory.id in known:
                owner, count, history = known[trajectory.id]
            else:
                owner, count, history = following_owner, 0, ()
                following_owner += 1
            for operation in trajectory.operations:
                if isinstance(operation, WriteBlock):
                    count += 1
                    history = ((history + operation.token_ids)[-history_tokens:] if history_tokens else ())
            changed[trajectory.id] = owner, count, history
        return changed


class LongStreamTrainingSession:
    """Single-process truncated-backprop session with one atomic resume bundle."""
    def __init__(self, module, optimizer, plan: FrozenLongStreamPlan, *, policy: OnlinePolicy,
                 history_tokens: int, backend_factory, manifest: dict, backward_mode: str,
                 query_batch_size: int, clip_norm: float, include_cuda_rng: bool, expert_contract: dict | None = None):
        if not isinstance(module, nn.Module) or type(plan) is not FrozenLongStreamPlan:
            raise TypeError("long stream needs a module and frozen window plan")
        if not isinstance(policy, OnlinePolicy) or not callable(backend_factory):
            raise TypeError("long stream needs an explicit policy and backend factory")
        clean = policy.readout == "v8_clean"
        if clean != (getattr(module, "readout_mode", None) == "v8_clean"):
            raise ValueError("V8 clean policy and trainable module must select the same method")
        if type(history_tokens) is not int or history_tokens < 0:
            raise ValueError("history_tokens must be an explicit nonnegative integer")
        if backward_mode not in ("direct", "adjoint", "streaming"):
            raise ValueError("invalid backward mode")
        if (type(query_batch_size) is not int or query_batch_size < 1
                or (backward_mode != "streaming" and query_batch_size != 1)):
            raise ValueError("query batching requires streaming mode")
        if type(clip_norm) not in (int, float) or not math.isfinite(clip_norm) or clip_norm <= 0:
            raise ValueError("clip_norm must be positive and finite")
        if type(include_cuda_rng) is not bool or type(manifest) is not dict or not manifest:
            raise ValueError("explicit RNG choice and nonempty identity manifest are required")
        trainable = {id(p) for p in module.parameters() if p.requires_grad}
        parameters = [p for group in optimizer.param_groups for p in group["params"]]
        if not trainable or len(parameters) != len(set(map(id, parameters))) or set(map(id, parameters)) != trainable:
            raise ValueError("optimizer must cover exactly all trainable module parameters once")
        devices = {p.device for p in module.parameters()}
        if len(devices) != 1:
            raise ValueError("long-stream session requires one parameter device")
        bound = json.loads(json.dumps(manifest, sort_keys=True, allow_nan=False))
        if "long_stream_session" in bound:
            raise ValueError("long_stream_session is a reserved manifest field")
        bound["long_stream_session"] = {"schema": "qwen38_tbptt_session_v2", "plan_sha256": plan.sha256,
            "policy": asdict(policy), "history_tokens": history_tokens, "backward_mode": backward_mode,
            "query_batch_size": query_batch_size, "clip_norm": float(clip_norm), "include_cuda_rng": include_cuda_rng,
            "gradient_history": "cut_after_each_completed_update", "state_lifetime": "entire_frozen_plan",
            "execution_topology": "single_process", "native_forward_cache": "disabled"}
        bind_clean_method(bound["long_stream_session"], module, expert_contract)
        if expert_contract is not None:
            if type(expert_contract) is not dict or not expert_contract:
                raise ValueError("expert_contract must be a complete frozen provider contract")
            bound["long_stream_session"]["expert_address"] = json.loads(
                json.dumps(expert_contract, sort_keys=True, allow_nan=False))
        self.module, self.optimizer, self.plan = module, optimizer, plan
        self.policy, self.history_tokens, self.device = policy, history_tokens, devices.pop()
        self.backend_factory = backend_factory
        self._manifest = json.loads(json.dumps(bound, sort_keys=True, allow_nan=False))
        self.backward_mode, self.query_batch_size = backward_mode, query_batch_size
        self.clip_norm, self.include_cuda_rng = float(clip_norm), include_cuda_rng
        self._completed_updates, self._states, self._expected = 0, {}, {}
        self._busy = self._failed = False
        self._initial_diagnostics = memory_diagnostics(module)

    @property
    def initial_diagnostics(self):
        """Frozen construction-time numbers for the trial/formal startup log."""
        return copy.deepcopy(self._initial_diagnostics)

    @property
    def completed_updates(self):
        return self._completed_updates

    @property
    def boundary(self):
        return CheckpointBoundary(self.completed_updates, busy=self._busy, failed=self._failed)

    @property
    def manifest(self):
        return json.loads(json.dumps(self._manifest))

    @property
    def states(self):
        """Read-only mapping; tensor contents are read-only by API."""
        return MappingProxyType(self._states)

    def _validate_states(self, states, expected):
        if set(states) != set(expected):
            raise ValueError("persistent owner set differs from the committed plan")
        for name, (owner, count, history) in expected.items():
            state = states[name]
            if state.memory.policy != self.policy:
                raise ValueError("persistent memory policy differs from the session")
            expert_contract = self._manifest["long_stream_session"].get("expert_address")
            if (state.expert_index is None) != (expert_contract is None):
                raise ValueError("persistent expert mode differs from the session manifest")
            if state.expert_index is not None:
                if state.expert_index.provider_identity_sha256 != _hash(expert_contract):
                    raise ValueError("persistent expert provider identity differs from the session manifest")
                if any(expert_contract.get(key) != value for key, value in state.expert_index.config.contract().items()):
                    raise ValueError("persistent expert configuration differs from the session manifest")
                state.expert_index.check_memory(state.memory)
            if state.owner_name != name or state.owner_id != owner or state.source_history != history:
                raise ValueError("persistent owner identity or source history differs from the plan")
            controllers = state.memory.controllers
            if (count and len(controllers) != len(self.policy.populations)) or (not count and controllers):
                raise ValueError("persistent controller clock is missing or premature")
            if any(c.ledger.block_count != count for c in controllers.values()):
                raise ValueError("persistent exposure clock differs from the committed window")

    def step(self) -> StepSummary:
        if self._busy or self._failed:
            raise RuntimeError("session is busy or failed; restore a completed boundary")
        if self.completed_updates == len(self.plan.windows):
            raise StopIteration
        window = self.plan.windows[self.completed_updates]
        self._busy = True
        try:
            bridge = None if self.backward_mode == "direct" else MultiTensorAdjointBridge()
            backward = (DirectBackward() if bridge is None else AdjointBackward(bridge)
                        if self.backward_mode == "adjoint" else StreamingAdjointBackward(bridge, self.query_batch_size))
            backend = self.backend_factory(bridge)
            if getattr(backend, "expert_contract", None) != self._manifest["long_stream_session"].get("expert_address"):
                raise ValueError("backend expert provider differs from the checkpoint-bound session contract")
            if backend.policy != self.policy or backend.framing.history_tokens != self.history_tokens:
                raise ValueError("backend policy/framing differs from the persistent-state contract")
            validate_clean_backend_modules(backend, self.module)
            backend.set_initial_states(self._states)
            applied = run_optimizer_update(window, backend, self.optimizer, backward=backward, clip_norm=self.clip_norm)
            result = applied.execution
            changed = {name: detach_trajectory_state(state) for name, state in result.final_states}
            expected_changes = self.plan.expected_owner_changes(self.completed_updates, self._expected,
                                                                  self.history_tokens)
            self._validate_states(changed, expected_changes)
            states = dict(self._states)
            states.update(changed)
            following = self.completed_updates + 1
            def scalar(value):
                return float(value.detach()) if isinstance(value, Tensor) else float(value)
            summary = StepSummary(following, window.kind, scalar(result.loss_sum), result.target_count,
                scalar(result.normalized_loss) if result.normalized_loss is not None else None,
                applied.gradient_norm, applied.optimizer_step_applied, result.write_blocks, result.written_tokens,
                result.query_blocks, result.query_input_tokens,
                memory_diagnostics=memory_diagnostics(self.module, backend))
            self.optimizer.zero_grad(set_to_none=True)
            self._expected.update(expected_changes)
            self._states, self._completed_updates = states, following
            return summary
        except BaseException:
            self._failed = True
            self.optimizer.zero_grad(set_to_none=True)
            raise
        finally:
            self._busy = False

    def _cursor(self):
        return {"schema": "qwen38_long_stream_cursor_v1", "plan_sha256": self.plan.sha256,
                "completed_updates": self.completed_updates}

    def save(self, path):
        self._validate_states(self._states, self._expected)
        schema = _CLEAN_STATE_SCHEMA if self.policy.readout == "v8_clean" else _STATE_SCHEMA
        return save_checkpoint(path, self.module, self.optimizer, boundary=self.boundary,
            manifest=self._manifest, data_cursor=self._cursor(), include_cuda_rng=self.include_cuda_rng,
            boundary_state={"schema": schema, "completed_updates": self.completed_updates,
                            "states": [trajectory_state_dict(state) for state in self._states.values()]})

    def restore(self, path):
        if self._busy:
            raise RuntimeError("cannot restore while an update is running")
        candidates = {}
        def validate_cursor(cursor):
            _exact(cursor, ("schema", "plan_sha256", "completed_updates"), "long-stream cursor")
            count = cursor["completed_updates"]
            if (cursor["schema"] != "qwen38_long_stream_cursor_v1" or cursor["plan_sha256"] != self.plan.sha256
                    or type(count) is not int or not 0 <= count <= len(self.plan.windows)):
                raise ValueError("invalid long-stream cursor")
            candidates["count"] = count
        def validate_state(record):
            _exact(record, ("schema", "completed_updates", "states"), "long-stream boundary")
            schema = _CLEAN_STATE_SCHEMA if self.policy.readout == "v8_clean" else _STATE_SCHEMA
            if (record["schema"] != schema or type(record["completed_updates"]) is not int
                    or record["completed_updates"] != candidates["count"] or type(record["states"]) is not list):
                raise ValueError("long-stream state boundary differs from cursor")
            states = {}
            for value in record["states"]:
                state = restore_trajectory_state(value, policy=self.policy, history_tokens=self.history_tokens,
                                                  device=self.device)
                if state.owner_name in states:
                    raise ValueError("duplicate persistent owner")
                states[state.owner_name] = state
            expected = self.plan.expected_owners(candidates["count"], self.history_tokens)
            self._validate_states(states, expected)
            candidates["states"] = states
            candidates["expected"] = expected
        result = restore_checkpoint(path, self.module, self.optimizer, expected_manifest=self._manifest,
            validate_cursor=validate_cursor, validate_boundary_state=validate_state, restore_cuda_rng=self.include_cuda_rng)
        self._states, self._completed_updates = candidates["states"], candidates["count"]
        self._expected = candidates["expected"]
        self._failed = False
        return result
