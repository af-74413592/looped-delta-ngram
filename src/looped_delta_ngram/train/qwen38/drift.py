"""Last-prompt-token representation drift and preregistered hard acceptance.

The native protocol fixes 48 concatenated four-stream layer outputs (10240)
and the LM-head input (2560), with separate math-128, code-64 and old-task
cohorts. Numeric bounds, probe/token identities and references are caller
artifacts, never chosen from candidate gains. Hook sites are explicit: this
module does not guess a model's layer names, precision path or memory state.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from contextvars import ContextVar
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from types import MappingProxyType
from typing import Any

import torch
from torch import Tensor, nn


def _json(value) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"),
                       allow_nan=False) + "\n").encode("utf-8")


def _sha(value: str) -> str:
    if type(value) is not str or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError("expected a lowercase SHA256 identity")
    return value


def _name(value: str) -> str:
    if type(value) is not str or not value or value.strip() != value:
        raise ValueError("names must be explicit nonempty strings")
    return value


def _digest(value) -> str:
    return hashlib.sha256(_json(value)).hexdigest()


@dataclass(frozen=True)
class DriftLocation:
    name: str
    width: int

    def __post_init__(self):
        _name(self.name)
        if type(self.width) is not int or self.width < 1:
            raise ValueError("representation width must be a positive integer")


NATIVE_LOCATIONS = tuple(DriftLocation(f"layer.{i}", 10240) for i in range(48)) + (
    DriftLocation("lm_head_input", 2560),)


@dataclass(frozen=True)
class DriftCohort:
    name: str
    kind: str
    probe_ids: tuple[str, ...]
    tokenization_sha256: str
    reference_state_sha256: str
    task_id: str | None = None

    def __post_init__(self):
        _name(self.name)
        if type(self.probe_ids) not in (tuple, list):
            raise ValueError("probe IDs must be an explicit ordered sequence")
        object.__setattr__(self, "probe_ids", tuple(self.probe_ids))
        if not self.probe_ids or len(set(self.probe_ids)) != len(self.probe_ids):
            raise ValueError("cohort probes must be nonempty and unique in frozen order")
        for probe in self.probe_ids:
            _name(probe)
        _sha(self.tokenization_sha256)
        _sha(self.reference_state_sha256)
        if self.kind not in ("big_math", "big_code", "small_task"):
            raise ValueError("unknown representation-drift cohort kind")
        if self.kind == "small_task":
            _name(self.task_id)
        elif self.task_id is not None:
            raise ValueError("general probes use empty memory, not a task reference")

    @property
    def reference_observation(self) -> str:
        return "empty_memory" if self.kind != "small_task" else "post_task:" + self.task_id


@dataclass(frozen=True)
class DriftBound:
    observation: str
    cohort: str
    location: str
    upper_bound: float

    def __post_init__(self):
        for value in (self.observation, self.cohort, self.location):
            _name(value)
        try:
            valid = type(self.upper_bound) in (int, float) and math.isfinite(self.upper_bound) and self.upper_bound >= 0
        except OverflowError:
            valid = False
        if not valid:
            raise ValueError("every drift upper bound must be explicit, finite and nonnegative")
        object.__setattr__(self, "upper_bound", float(self.upper_bound))

    @property
    def key(self):
        return self.observation, self.cohort, self.location


@dataclass(frozen=True)
class DriftProtocol:
    checkpoint_sha256: str
    training_contract_sha256: str
    precision_sha256: str
    capture_sha256: str
    cohorts: tuple[DriftCohort, ...]
    bounds: tuple[DriftBound, ...]
    locations: tuple[DriftLocation, ...] = NATIVE_LOCATIONS
    layout: str = "qwen38_native"

    def __post_init__(self):
        for key in ("checkpoint_sha256", "training_contract_sha256", "precision_sha256", "capture_sha256"):
            _sha(getattr(self, key))
        for key in ("cohorts", "bounds", "locations"):
            object.__setattr__(self, key, tuple(getattr(self, key)))
        if (not self.cohorts or not all(isinstance(c, DriftCohort) for c in self.cohorts)
                or len({c.name for c in self.cohorts}) != len(self.cohorts)):
            raise ValueError("cohort names must be unique")
        if (not self.locations or not all(isinstance(l, DriftLocation) for l in self.locations)
                or len({l.name for l in self.locations}) != len(self.locations)):
            raise ValueError("locations must be explicit and unique")
        if self.layout not in ("qwen38_native", "explicit_fixture"):
            raise ValueError("unknown capture layout")
        kinds = [c.kind for c in self.cohorts]
        if kinds.count("big_math") != 1 or kinds.count("big_code") != 1:
            raise ValueError("math and code need separate general-probe cohorts")
        general = [c for c in self.cohorts if c.kind != "small_task"]
        if len({c.reference_state_sha256 for c in general}) != 1:
            raise ValueError("general probes must share the same empty-memory reference state")
        tasks = [c.task_id for c in self.cohorts if c.kind == "small_task"]
        if len(set(tasks)) != len(tasks):
            raise ValueError("each old task must have one fixed cohort")
        if self.layout == "qwen38_native":
            if self.locations != NATIVE_LOCATIONS:
                raise ValueError("native drift requires all 48 four-stream outputs and the head input")
            counts = {c.kind: len(c.probe_ids) for c in general}
            if counts != {"big_math": 128, "big_code": 64}:
                raise ValueError("native general drift requires math-128 and code-64 separately")
        if not self.bounds or not all(isinstance(b, DriftBound) for b in self.bounds):
            raise ValueError("preregister at least one complete observation with explicit bounds")
        keys = [b.key for b in self.bounds]
        if len(set(keys)) != len(keys):
            raise ValueError("duplicate drift bound")
        cohorts, locations = {c.name for c in self.cohorts}, {l.name for l in self.locations}
        grouped = {}
        for b in self.bounds:
            if b.cohort not in cohorts or b.location not in locations:
                raise ValueError("bound refers to an unknown cohort or location")
            grouped.setdefault((b.observation, b.cohort), set()).add(b.location)
        if any(found != locations for found in grouped.values()):
            raise ValueError("every observed cohort needs a bound at every required location")
        general_names = {c.name for c in general}
        for observation in {b.observation for b in self.bounds}:
            if not general_names <= {c for point, c in grouped if point == observation}:
                raise ValueError("every observation must include both general-probe cohorts")
        if {c for _, c in grouped} != cohorts:
            raise ValueError("every declared old task must be checked at an observation")

    def state_dict(self) -> dict:
        return {"schema": "qwen38_drift_protocol_v1", **asdict(self)}

    def policy_state_dict(self) -> dict:
        """The invariant acceptance rule across checkpoints of one run.

        Each checkpoint has its own same-writer empty/task reference states.
        Their state hashes and the candidate checkpoint hash are bindings in
        the full protocol, not permissions to change probes or numeric limits.
        """
        state = self.state_dict()
        state["schema"] = "qwen38_drift_acceptance_policy_v1"
        state.pop("checkpoint_sha256")
        for cohort in state["cohorts"]:
            cohort.pop("reference_state_sha256")
        return state

    @property
    def policy_sha256(self) -> str:
        return _digest(self.policy_state_dict())

    @property
    def sha256(self) -> str:
        return _digest(self.state_dict())

    @classmethod
    def from_state_dict(cls, state: dict, *, expected_sha256: str):
        _sha(expected_sha256)
        expected = {"schema", "checkpoint_sha256", "training_contract_sha256", "precision_sha256",
                    "capture_sha256", "cohorts", "bounds", "locations", "layout"}
        if type(state) is not dict or set(state) != expected or state["schema"] != "qwen38_drift_protocol_v1":
            raise ValueError("invalid drift protocol state")
        try:
            protocol = cls(**{k: state[k] for k in expected - {"schema", "cohorts", "bounds", "locations"}},
                cohorts=tuple(DriftCohort(**c) for c in state["cohorts"]),
                bounds=tuple(DriftBound(**b) for b in state["bounds"]),
                locations=tuple(DriftLocation(**l) for l in state["locations"]))
        except (TypeError, KeyError) as error:
            raise ValueError("invalid drift protocol fields") from error
        if protocol.sha256 != expected_sha256:
            raise ValueError("preregistered drift protocol identity changed")
        return protocol

    def publish(self, path: str | Path) -> str:
        """Atomically freeze this manifest; reject later bound/probe changes."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = _json(self.state_dict())
        fd, name = tempfile.mkstemp(prefix=".drift-", dir=path.parent)
        temporary = Path(name)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            try:
                os.link(temporary, path)
            except FileExistsError:
                if path.read_bytes() != data:
                    raise ValueError("preregistered drift manifest cannot be replaced")
        finally:
            temporary.unlink(missing_ok=True)
        return self.sha256


class _FrozenArtifact:
    def __setattr__(self, name, value):
        if getattr(self, "_sealed", False):
            raise AttributeError("representation artifacts are immutable")
        object.__setattr__(self, name, value)

    def _seal(self):
        object.__setattr__(self, "_sealed", True)


class CapturedBatch(_FrozenArtifact):
    """Detached CPU copies; the public tensor accessor returns fresh copies."""

    def __init__(self, protocol_sha256: str, probe_ids, values: Mapping[str, Tensor]):
        self.protocol_sha256 = _sha(protocol_sha256)
        self.probe_ids = tuple(probe_ids)
        if not self.probe_ids or len(set(self.probe_ids)) != len(self.probe_ids):
            raise ValueError("batch probe IDs must be nonempty and unique")
        for probe in self.probe_ids:
            _name(probe)
        copied = {}
        for name, tensor in values.items():
            _name(name)
            if (not isinstance(tensor, Tensor) or tensor.layout != torch.strided
                    or tensor.ndim != 2 or tensor.shape[0] != len(self.probe_ids)
                    or not tensor.is_floating_point() or tensor.device.type == "meta"):
                raise ValueError("captured values must be dense floating [probes,width] tensors")
            copied[name] = tensor.detach().cpu().clone()
        self._values = MappingProxyType(copied)
        self._seal()

    def tensors(self) -> dict[str, Tensor]:
        return {name: value.clone() for name, value in self._values.items()}


@dataclass(frozen=True)
class CaptureSite:
    module: nn.Module
    kind: str
    layout: str
    extractor: Callable[[tuple, dict, Any], Tensor] | None = None

    def __post_init__(self):
        if not isinstance(self.module, nn.Module):
            raise ValueError("capture site requires a real nn.Module")
        if self.kind not in ("output", "input") or self.layout not in ("batch_first", "sequence_first"):
            raise ValueError("capture kind and tensor layout must be explicit")
        if self.extractor is not None and not callable(self.extractor):
            raise ValueError("extractor must be callable")


class LastTokenCollector:
    """Scoped read-only hooks for one prompt forward at a time.

    Site outputs may be [B,T,D] or [B,T,streams,D], or their sequence-first
    equivalents; trailing coordinates are concatenated without pooling. Input
    sites default to the first positional tensor. Nontrivial tuple/dict outputs
    require an explicit extractor. run() invokes under no_grad and requires
    eval-mode hook modules. Optional memory_identity detects source-state writes.
    Native distributed gathering and actual module bindings remain adapter work.
    """

    def __init__(self, protocol: DriftProtocol, sites: Mapping[str, CaptureSite]):
        self.protocol = protocol
        self.sites = dict(sites)
        if set(self.sites) != {l.name for l in protocol.locations}:
            raise ValueError("capture sites must cover exactly the registered locations")
        if not all(isinstance(site, CaptureSite) for site in self.sites.values()):
            raise ValueError("invalid capture site")
        if protocol.layout == "qwen38_native":
            if (any(site.kind != ("input" if name == "lm_head_input" else "output")
                    for name, site in self.sites.items())
                    or len({id(site.module) for site in self.sites.values()}) != len(self.sites)):
                raise ValueError("native drift requires distinct layer-output modules and the LM-head input")
        self._widths = {l.name: l.width for l in protocol.locations}
        self._handles = []
        self._request = ContextVar("qwen38_drift_capture", default=None)

    def __enter__(self):
        if self._handles:
            raise RuntimeError("collector is already installed")
        try:
            for name, site in self.sites.items():
                def hook(module, args, kwargs, output=None, *, name=name, site=site):
                    self._capture(name, site, args, kwargs, output)
                if site.kind == "output":
                    self._handles.append(site.module.register_forward_hook(hook, with_kwargs=True))
                else:
                    self._handles.append(site.module.register_forward_pre_hook(hook, with_kwargs=True))
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, exc_type, exc, traceback):
        for handle in reversed(self._handles):
            handle.remove()
        self._handles.clear()
        self._request.set(None)

    def _capture(self, name, site, args, kwargs, output):
        request = self._request.get()
        if request is None:
            return
        mask, values = request
        if name in values:
            raise RuntimeError("registered location executed more than once in a prompt forward: " + name)
        tensor = (site.extractor(args, kwargs, output) if site.extractor else
                  output if site.kind == "output" else args[0] if args else None)
        if not isinstance(tensor, Tensor) or tensor.ndim < 3 or not tensor.is_floating_point():
            raise ValueError("capture needs an explicit floating batch/sequence representation")
        if site.layout == "sequence_first":
            tensor = tensor.transpose(0, 1)
        if tuple(tensor.shape[:2]) != tuple(mask.shape) or math.prod(tensor.shape[2:]) != self._widths[name]:
            raise ValueError("capture representation shape differs from registered prompt/layout")
        positions = torch.arange(mask.shape[1], device=mask.device).expand_as(mask)
        last = positions.masked_fill(~mask, -1).max(dim=1).values.to(tensor.device)
        selected = tensor[torch.arange(mask.shape[0], device=tensor.device), last]
        values[name] = selected.reshape(mask.shape[0], self._widths[name]).detach().cpu().clone()

    def run(self, probe_ids, prompt_mask: Tensor, forward: Callable[[], Any], *,
            memory_identity: Callable[[], str] | None = None):
        if not self._handles or self._request.get() is not None:
            raise RuntimeError("run requires an installed, idle collector")
        ids = tuple(probe_ids)
        known = {p for c in self.protocol.cohorts for p in c.probe_ids}
        if not ids or len(set(ids)) != len(ids) or not set(ids) <= known:
            raise ValueError("capture requires distinct registered probe IDs")
        if (not isinstance(prompt_mask, Tensor) or prompt_mask.layout != torch.strided
                or prompt_mask.dtype != torch.bool or prompt_mask.ndim != 2
                or prompt_mask.shape[0] != len(ids) or prompt_mask.shape[1] == 0
                or not bool(prompt_mask.any(dim=1).all())):
            raise ValueError("prompt mask must contain at least one true token per probe")
        if any(site.module.training for site in self.sites.values()):
            raise ValueError("representation probes require eval-mode capture modules")
        if not callable(forward):
            raise ValueError("forward must be callable")
        before = memory_identity() if memory_identity else None
        values = {}
        token = self._request.set((prompt_mask.detach().clone(), values))
        try:
            with torch.no_grad():
                output = forward()
            if set(values) != set(self.sites):
                raise RuntimeError("prompt forward did not execute every registered location")
            if memory_identity and memory_identity() != before:
                raise RuntimeError("representation probe mutated the online-memory state")
            return output, CapturedBatch(self.protocol.sha256, ids, values)
        finally:
            self._request.reset(token)


class RepresentationSnapshot(_FrozenArtifact):
    """A complete aligned cohort at one state, with tensor-content identity."""

    def __init__(self, protocol: DriftProtocol, cohort: str, observation: str,
                 state_sha256: str, batches):
        self.protocol_sha256 = protocol.sha256
        self.checkpoint_sha256 = protocol.checkpoint_sha256
        self.cohort, self.observation = _name(cohort), _name(observation)
        self.state_sha256 = _sha(state_sha256)
        spec = next((c for c in protocol.cohorts if c.name == cohort), None)
        if spec is None:
            raise ValueError("unknown cohort")
        batches = tuple(batches)
        if (not batches or any(not isinstance(b, CapturedBatch) or b.protocol_sha256 != protocol.sha256 for b in batches)
                or tuple(p for b in batches for p in b.probe_ids) != spec.probe_ids):
            raise ValueError("snapshot batches must exactly match frozen probe identities and order")
        widths = {l.name: l.width for l in protocol.locations}
        if any(set(b._values) != set(widths) or any(b._values[n].shape[1] != w for n, w in widths.items()) for b in batches):
            raise ValueError("snapshot locations/widths differ from protocol")
        if any(len({b._values[name].dtype for b in batches}) != 1 for name in widths):
            raise ValueError("snapshot batches must preserve each representation's dtype")
        self.probe_ids = spec.probe_ids
        self._values = MappingProxyType({name: torch.cat([b._values[name] for b in batches]).clone() for name in widths})
        metadata = {"protocol_sha256": self.protocol_sha256, "cohort": cohort,
                    "observation": observation, "state_sha256": state_sha256,
                    "probe_ids": self.probe_ids}
        digest = hashlib.sha256(_json(metadata))
        for name, tensor in self._values.items():
            digest.update(_json([name, str(tensor.dtype), list(tensor.shape)]))
            digest.update(tensor.contiguous().view(torch.uint8).numpy().tobytes())
        self.sha256 = digest.hexdigest()
        self._seal()

    def tensors(self):
        return {name: value.clone() for name, value in self._values.items()}

    def state_dict(self):
        return {"schema": "qwen38_representation_snapshot_v1", "protocol_sha256": self.protocol_sha256,
                "cohort": self.cohort, "observation": self.observation, "state_sha256": self.state_sha256,
                "probe_ids": list(self.probe_ids), "values": self.tensors(), "sha256": self.sha256}

    @classmethod
    def from_state_dict(cls, state: dict, *, protocol: DriftProtocol):
        fields = {"schema", "protocol_sha256", "cohort", "observation", "state_sha256", "probe_ids", "values", "sha256"}
        if (type(state) is not dict or set(state) != fields
                or state["schema"] != "qwen38_representation_snapshot_v1"
                or state["protocol_sha256"] != protocol.sha256):
            raise ValueError("snapshot protocol or schema mismatch")
        batch = CapturedBatch(protocol.sha256, state["probe_ids"], state["values"])
        snapshot = cls(protocol, state["cohort"], state["observation"], state["state_sha256"], [batch])
        if snapshot.sha256 != state["sha256"]:
            raise ValueError("snapshot tensor content or identity changed")
        return snapshot


class ReferenceBank(_FrozenArtifact):
    """Freeze empty-memory and each task's own post-write references once."""

    def __init__(self, protocol: DriftProtocol, snapshots: Mapping[str, RepresentationSnapshot]):
        if set(snapshots) != {c.name for c in protocol.cohorts}:
            raise ValueError("reference bank needs exactly all registered cohorts")
        copied = {}
        for cohort in protocol.cohorts:
            snapshot = snapshots[cohort.name]
            if (not isinstance(snapshot, RepresentationSnapshot) or snapshot.protocol_sha256 != protocol.sha256
                    or snapshot.cohort != cohort.name or snapshot.state_sha256 != cohort.reference_state_sha256
                    or snapshot.observation != cohort.reference_observation):
                raise ValueError("reference must be the registered empty or task-post-write state")
            copied[cohort.name] = RepresentationSnapshot.from_state_dict(snapshot.state_dict(), protocol=protocol)
        self.protocol_sha256 = protocol.sha256
        self._snapshots = MappingProxyType(copied)
        self._seal()

    def state_dict(self):
        return {"schema": "qwen38_drift_references_v1", "protocol_sha256": self.protocol_sha256,
                "snapshots": {name: s.state_dict() for name, s in self._snapshots.items()}}

    @classmethod
    def from_state_dict(cls, state: dict, *, protocol: DriftProtocol):
        if (type(state) is not dict or set(state) != {"schema", "protocol_sha256", "snapshots"}
                or state["schema"] != "qwen38_drift_references_v1" or state["protocol_sha256"] != protocol.sha256):
            raise ValueError("reference bank identity changed")
        return cls(protocol, {name: RepresentationSnapshot.from_state_dict(s, protocol=protocol)
                              for name, s in state["snapshots"].items()})


@dataclass(frozen=True)
class DriftMeasurement:
    observation: str
    cohort: str
    location: str
    upper_bound: float
    relative_rms: float | None
    error: str | None
    reference_sha256: str
    candidate_sha256: str | None
    scaled_difference_energy: float | None = None
    scaled_reference_energy: float | None = None

    def __post_init__(self):
        for name in (self.observation, self.cohort, self.location):
            _name(name)
        DriftBound(self.observation, self.cohort, self.location, self.upper_bound)
        _sha(self.reference_sha256)
        if self.candidate_sha256 is not None:
            _sha(self.candidate_sha256)

    @property
    def verified_ratio(self) -> float | None:
        difference, reference = self.scaled_difference_energy, self.scaled_reference_energy
        if (self.error is not None or self.candidate_sha256 is None
                or type(difference) is not float or type(reference) is not float
                or not math.isfinite(difference) or not math.isfinite(reference)
                or difference < 0 or reference <= 0):
            return None
        ratio = math.sqrt(difference / reference)
        if (not math.isfinite(ratio) or type(self.relative_rms) is not float
                or ratio != self.relative_rms):
            return None
        return ratio

    @property
    def key(self):
        return self.observation, self.cohort, self.location


@dataclass(frozen=True)
class DriftReport:
    protocol_sha256: str
    checkpoint_sha256: str
    measurements: tuple[DriftMeasurement, ...]
    required_bounds: tuple[DriftBound, ...]
    errors: tuple[str, ...] = ()

    def __post_init__(self):
        _sha(self.protocol_sha256)
        _sha(self.checkpoint_sha256)
        for field in ("measurements", "required_bounds", "errors"):
            object.__setattr__(self, field, tuple(getattr(self, field)))
        if (not all(isinstance(m, DriftMeasurement) for m in self.measurements)
                or not all(isinstance(b, DriftBound) for b in self.required_bounds)):
            raise ValueError("invalid drift report rows")
        for error in self.errors:
            _name(error)

    @property
    def accepted(self) -> bool:
        actual = [(m.key, m.upper_bound) for m in self.measurements]
        expected = [(b.key, b.upper_bound) for b in self.required_bounds]
        return bool(expected) and actual == expected and not self.errors and all(
            m.verified_ratio is not None and m.verified_ratio <= m.upper_bound for m in self.measurements)

    def state_dict(self):
        return {"schema": "qwen38_drift_report_v1", **asdict(self), "accepted": self.accepted}

    @classmethod
    def from_state_dict(cls, state: dict):
        fields = {"schema", "protocol_sha256", "checkpoint_sha256", "measurements",
                  "required_bounds", "errors", "accepted"}
        if (type(state) is not dict or set(state) != fields
                or state["schema"] != "qwen38_drift_report_v1" or type(state["accepted"]) is not bool):
            raise ValueError("invalid drift report schema")
        try:
            report = cls(state["protocol_sha256"], state["checkpoint_sha256"],
                tuple(DriftMeasurement(**m) for m in state["measurements"]),
                tuple(DriftBound(**b) for b in state["required_bounds"]), tuple(state["errors"]))
        except (TypeError, KeyError) as error:
            raise ValueError("invalid drift report fields") from error
        if report.accepted != state["accepted"]:
            raise ValueError("stored drift acceptance differs from complete measured bounds")
        return report


def _relative_rms(candidate: Tensor, reference: Tensor):
    current, initial = candidate.double(), reference.double()
    if not bool(torch.isfinite(current).all() & torch.isfinite(initial).all()):
        return None, "nonfinite_representation", None, None
    if not bool(torch.count_nonzero(initial)):
        return None, "zero_reference_energy", None, None
    # Common scaling avoids squaring or subtracting huge unscaled FP64 values.
    scale = torch.maximum(current.abs().max(), initial.abs().max())
    current, initial = current / scale, initial / scale
    numerator = (current - initial).square().sum()
    denominator = initial.square().sum()
    if not bool(denominator > 0):
        return None, "reference_energy_underflow", None, None
    numerator, denominator = float(numerator), float(denominator)
    ratio = math.sqrt(numerator / denominator)
    return ((ratio, None, numerator, denominator) if math.isfinite(ratio)
            else (None, "unrepresentable_relative_rms", None, None))


def evaluate_drift(protocol: DriftProtocol, references: ReferenceBank,
                   observations: Mapping[tuple[str, str], RepresentationSnapshot]) -> DriftReport:
    """Measure every registered quantity; missing/invalid data never passes."""
    if references.protocol_sha256 != protocol.sha256:
        raise ValueError("reference bank belongs to a different drift protocol")
    expected = {(b.observation, b.cohort) for b in protocol.bounds}
    errors = []
    if set(observations) - expected:
        errors.append("unregistered_observation")
    for point in {p for p, _ in expected}:
        states = {s.state_sha256 for (p, c), s in observations.items()
                  if p == point and isinstance(s, RepresentationSnapshot)}
        if len(states) > 1:
            errors.append("cohorts_use_different_candidate_states:" + point)
    measurements = []
    for bound in protocol.bounds:
        reference = references._snapshots[bound.cohort]
        candidate = observations.get((bound.observation, bound.cohort))
        ratio, error, difference, energy = None, None, None, None
        if candidate is None:
            error = "missing_observation"
        elif (not isinstance(candidate, RepresentationSnapshot) or candidate.protocol_sha256 != protocol.sha256
                or candidate.cohort != bound.cohort or candidate.observation != bound.observation):
            error = "observation_identity_mismatch"
        else:
            if candidate._values[bound.location].dtype != reference._values[bound.location].dtype:
                error = "representation_dtype_mismatch"
            else:
                ratio, error, difference, energy = _relative_rms(candidate._values[bound.location], reference._values[bound.location])
        measurements.append(DriftMeasurement(bound.observation, bound.cohort, bound.location,
            bound.upper_bound, ratio, error, reference.sha256,
            candidate.sha256 if isinstance(candidate, RepresentationSnapshot) else None, difference, energy))
    return DriftReport(protocol.sha256, protocol.checkpoint_sha256, tuple(measurements), protocol.bounds, tuple(errors))


def require_accepted(protocol: DriftProtocol, report: DriftReport, *, checkpoint_sha256: str) -> None:
    """Validate coverage/identities/bounds before inspecting candidate benefits."""
    _sha(checkpoint_sha256)
    if (not isinstance(report, DriftReport) or report.protocol_sha256 != protocol.sha256
            or report.checkpoint_sha256 != protocol.checkpoint_sha256
            or checkpoint_sha256 != protocol.checkpoint_sha256):
        raise ValueError("drift report belongs to a different candidate or preregistration")
    actual = [(m.key, m.upper_bound) for m in report.measurements]
    expected = [(b.key, b.upper_bound) for b in protocol.bounds]
    if actual != expected or report.required_bounds != protocol.bounds or not report.accepted:
        raise ValueError("candidate fails the complete preregistered representation-drift bounds")


def assess_benefit(protocol: DriftProtocol, report: DriftReport, *, checkpoint_sha256: str,
                   measure: Callable[[], Any]):
    """Run the benefit callback only after the hard drift gate accepts."""
    require_accepted(protocol, report, checkpoint_sha256=checkpoint_sha256)
    return measure()
