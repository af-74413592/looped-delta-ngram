"""Transactional checkpoints at completed optimizer-update boundaries.

The caller supplies the parameter-owning module, never an unfinished adjoint
graph. Manifest and cursor are JSON-only contracts. Ordinary update sessions
have empty trajectories. Explicit TBPTT sessions may add a detached numerical
``boundary_state`` under a distinct schema, validated before any restore.
The cursor must name the same ``completed_updates`` as the boundary. Checkpoint
files contain only weights-only-loadable data; Python objects are not pickled
as executable checkpoint classes. CUDA RNG access is explicitly opt-in.

Callers must serialize access to the module/optimizer during save and restore.
Optimizer class, parameter membership/order and option structure must match;
saved option values (including a scheduler-adjusted learning rate) are restored.
Schedulers, AMP scalers and other stateful training components are outside this
bundle and must not be used without extending the caller's resume contract.
"""
from __future__ import annotations

from collections import OrderedDict
import copy
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
import struct
import tempfile
from typing import Callable

import numpy as np
import torch
from torch import Tensor, nn


_SCHEMA = "qwen38_optimizer_boundary_v1"
_STATE_SCHEMA = "qwen38_optimizer_boundary_with_state_v1"


@dataclass(frozen=True)
class CheckpointBoundary:
    completed_updates: int
    busy: bool = False
    failed: bool = False

    def __post_init__(self) -> None:
        if type(self.completed_updates) is not int or self.completed_updates < 0:
            raise ValueError("completed_updates must be a nonnegative integer")
        if type(self.busy) is not bool or type(self.failed) is not bool:
            raise ValueError("busy and failed must be booleans")


def _json_object(value, name: str) -> dict:
    def check(item):
        if item is None or type(item) in (str, bool, int):
            return
        if type(item) is float and math.isfinite(item):
            return
        if type(item) is list:
            for entry in item:
                check(entry)
            return
        if type(item) is dict and all(type(key) is str for key in item):
            for entry in item.values():
                check(entry)
            return
        raise ValueError(f"{name} must contain only finite JSON values")

    if type(value) is not dict:
        raise ValueError(f"{name} must be a JSON object")
    check(value)
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))


def _json_identity(value) -> str:
    # JSON identity distinguishes booleans, integers and floats (True != 1).
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _cursor(value, completed_updates: int) -> dict:
    result = _json_object(value, "data_cursor")
    count = result.get("completed_updates")
    if type(count) is not int or count != completed_updates:
        raise ValueError("data_cursor completed_updates differs from the boundary")
    return result


def _safe_copy(value, name: str, *, cpu: bool = True):
    if isinstance(value, Tensor):
        if value.layout != torch.strided or value.device.type == "meta":
            raise ValueError(f"{name} supports only materialized strided tensors")
        result = value.detach()
        return result.cpu().clone() if cpu else result.clone()
    if value is None or type(value) in (str, bool, int, float):
        return value
    if isinstance(value, dict):
        if any(type(key) not in (str, int) for key in value):
            raise ValueError(f"{name} has unsupported mapping keys")
        return {key: _safe_copy(item, name, cpu=cpu) for key, item in value.items()}
    if type(value) in (list, tuple):
        return type(value)(_safe_copy(item, name, cpu=cpu) for item in value)
    raise ValueError(f"{name} contains unsupported state type {type(value).__name__}")


def _tensor_spec(value: Tensor) -> dict:
    if (not isinstance(value, Tensor) or value.layout != torch.strided
            or value.device.type == "meta"):
        raise ValueError("module state must contain only materialized strided tensors")
    return {"shape": list(value.shape), "dtype": str(value.dtype)}


def _module_state(module: nn.Module) -> tuple[OrderedDict, dict]:
    if not isinstance(module, nn.Module):
        raise ValueError("module must be an nn.Module")
    state = module.state_dict()
    signature = {name: _tensor_spec(value) for name, value in state.items()}
    if any(type(name) is not str for name in state):
        raise ValueError("module state names must be strings")
    return state, signature


def _parameters(module: nn.Module) -> list[dict]:
    names = {}
    result = []
    for name, parameter in module.named_parameters(remove_duplicate=False):
        canonical = names.setdefault(id(parameter), name)
        result.append({"name": name, **_tensor_spec(parameter),
                       "requires_grad": parameter.requires_grad, "alias_of": canonical})
    return result


def _module_modes(module: nn.Module) -> dict[str, bool]:
    result = {name: child.training for name, child in module.named_modules()}
    if any(type(mode) is not bool for mode in result.values()):
        raise ValueError("module training flags must be boolean")
    return result


def _content_sha256(value) -> str:
    """Hash typed, length-framed content, independent of torch archive metadata.

    This detects accidental corruption, not a malicious author who can replace
    both a checkpoint and its digest. Tensor bytes retain dtype and shape, and
    state_dict's module-version metadata is included as well.
    """
    digest = hashlib.sha256()

    def frame(tag: bytes, data: bytes = b""):
        digest.update(tag)
        digest.update(struct.pack("!Q", len(data)))
        digest.update(data)

    def visit(item):
        if isinstance(item, Tensor):
            frame(b"tensor")
            visit(_tensor_spec(item))
            # Preserve the existing byte-framed digest without allocating a
            # second tensor-sized Python bytes object (potentially GiB for
            # occurrence rows). CPU/contiguous conversion may still copy the
            # tensor itself; save/restore snapshots are not constant-memory.
            data = memoryview(item.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())
            digest.update(b"bytes")
            digest.update(struct.pack("!Q", len(data)))
            for start in range(0, len(data), 1024 * 1024):
                digest.update(data[start:start + 1024 * 1024])
        elif isinstance(item, dict):
            frame(b"dict", str(len(item)).encode("ascii"))
            for key in sorted(item, key=lambda key: (type(key).__name__, str(key))):
                visit(key)
                visit(item[key])
            if hasattr(item, "_metadata"):
                frame(b"metadata")
                visit(item._metadata)
            else:
                frame(b"no_metadata")
        elif type(item) in (list, tuple):
            frame(type(item).__name__.encode("ascii"), str(len(item)).encode("ascii"))
            for entry in item:
                visit(entry)
        elif item is None:
            frame(b"none")
        elif type(item) is bool:
            frame(b"bool", b"1" if item else b"0")
        elif type(item) is int:
            frame(b"int", str(item).encode("ascii"))
        elif type(item) is float:
            frame(b"float", struct.pack("!d", item))
        elif type(item) is str:
            frame(b"str", item.encode("utf-8"))
        else:
            raise ValueError("checkpoint contains an unsupported content type")

    visit(value)
    return digest.hexdigest()


def _option_structure(value):
    if isinstance(value, Tensor):
        return {"tensor": _tensor_spec(value)}
    if isinstance(value, dict):
        return {str(key): _option_structure(item) for key, item in value.items()}
    if type(value) in (list, tuple):
        return {type(value).__name__: [_option_structure(item) for item in value]}
    if value is None or type(value) in (str, bool, int, float):
        return type(value).__name__
    raise ValueError("optimizer option contains unsupported state")


def _optimizer_contract(module: nn.Module, optimizer: torch.optim.Optimizer) -> dict:
    if not isinstance(optimizer, torch.optim.Optimizer):
        raise ValueError("optimizer must be a torch optimizer")
    names = {id(parameter): name for name, parameter in module.named_parameters()}
    seen = set()
    groups = []
    for group in optimizer.param_groups:
        ordered = []
        for parameter in group["params"]:
            key = id(parameter)
            if key not in names or key in seen:
                raise ValueError("optimizer parameters must be unique module parameters")
            seen.add(key)
            ordered.append(names[key])
        groups.append({"parameter_names": ordered,
                       "options": _option_structure({key: value for key, value in group.items()
                                                      if key != "params"})})
    cls = type(optimizer)
    return {"class": f"{cls.__module__}.{cls.__qualname__}", "groups": groups}


def _validate_optimizer_slots(state: dict, optimizer: torch.optim.Optimizer) -> None:
    adam = isinstance(optimizer, (torch.optim.Adam, torch.optim.AdamW))
    sgd = isinstance(optimizer, torch.optim.SGD)
    for saved_group, live_group in zip(state["param_groups"], optimizer.param_groups):
        for identifier, parameter in zip(saved_group["params"], live_group["params"]):
            slots = state["state"].get(identifier, {})
            if type(slots) is not dict:
                raise ValueError("optimizer parameter state must be a dictionary")
            if not slots:
                continue  # A parameter that has not received a gradient has no state.
            if adam:
                required = {"step", "exp_avg", "exp_avg_sq"}
                if saved_group["amsgrad"]:
                    required.add("max_exp_avg_sq")
                if not required <= set(slots) or set(slots) - (required | {"max_exp_avg_sq"}):
                    raise ValueError("invalid Adam optimizer slot layout")
                step = slots["step"]
                if (not isinstance(step, Tensor) or step.ndim != 0
                        or step.dtype not in (torch.float32, torch.float64)
                        or not bool(torch.isfinite(step)) or float(step) < 0
                        or not float(step).is_integer()):
                    raise ValueError("Adam optimizer step must be a finite nonnegative scalar count")
                moment_names = set(slots) - {"step"}
            elif sgd:
                if set(slots) != {"momentum_buffer"}:
                    raise ValueError("invalid SGD optimizer slot layout")
                moment_names = {"momentum_buffer"}
            else:
                continue  # Other classes retain structural group validation only.
            for name in moment_names:
                moment = slots[name]
                if (not isinstance(moment, Tensor) or moment.layout != torch.strided
                        or moment.shape != parameter.shape or moment.dtype != parameter.dtype
                        or not bool(torch.isfinite(moment).all())):
                    raise ValueError(f"optimizer {name} slot shape, dtype or finiteness differs")


def _validate_optimizer_state(state, contract: dict, optimizer: torch.optim.Optimizer) -> None:
    if type(state) is not dict or set(state) != {"state", "param_groups"}:
        raise ValueError("invalid optimizer state")
    if type(state["state"]) is not dict or type(state["param_groups"]) is not list:
        raise ValueError("invalid optimizer state containers")
    if len(state["param_groups"]) != len(contract["groups"]):
        raise ValueError("optimizer group count differs")
    parameter_ids = set()
    for saved, expected in zip(state["param_groups"], contract["groups"]):
        if type(saved) is not dict or type(saved.get("params")) is not list:
            raise ValueError("invalid optimizer group")
        ids = saved["params"]
        if len(ids) != len(expected["parameter_names"]):
            raise ValueError("optimizer group parameter count differs")
        if any(type(key) is not int or key < 0 or key in parameter_ids for key in ids):
            raise ValueError("invalid or duplicate optimizer parameter IDs")
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate optimizer parameter IDs")
        if ids != list(range(len(parameter_ids), len(parameter_ids) + len(ids))):
            raise ValueError("optimizer parameter IDs differ from canonical group order")
        parameter_ids.update(ids)
        options = _option_structure({key: value for key, value in saved.items() if key != "params"})
        if options != expected["options"]:
            raise ValueError("optimizer group option structure differs")
    if any(type(key) is not int or key not in parameter_ids for key in state["state"]):
        raise ValueError("optimizer state references an unknown parameter")
    _safe_copy(state, "optimizer")
    _validate_optimizer_slots(state, optimizer)


def _rng_state(include_cuda: bool) -> dict:
    numpy_state = np.random.get_state()
    result = {"python": random.getstate(),
              "numpy": {"algorithm": numpy_state[0], "keys": numpy_state[1].tolist(),
                        "position": numpy_state[2], "has_gauss": numpy_state[3],
                        "cached_gaussian": numpy_state[4]},
              "torch_cpu": torch.get_rng_state().clone(), "torch_cuda": None}
    if include_cuda:
        if not torch.cuda.is_available():
            raise ValueError("CUDA RNG requested but CUDA is unavailable")
        result["torch_cuda"] = [state.cpu().clone() for state in torch.cuda.get_rng_state_all()]
    return result


def _numpy_state(state: dict) -> tuple:
    return (state["algorithm"], np.array(state["keys"], dtype=np.uint32),
            state["position"], state["has_gauss"], state["cached_gaussian"])


def _validate_rng(state, restore_cuda: bool) -> None:
    if type(state) is not dict or set(state) != {"python", "numpy", "torch_cpu", "torch_cuda"}:
        raise ValueError("invalid RNG state")
    try:
        random.Random().setstate(state["python"])
        numpy_state = state["numpy"]
        if (type(numpy_state) is not dict
                or set(numpy_state) != {"algorithm", "keys", "position", "has_gauss", "cached_gaussian"}
                or numpy_state["algorithm"] != "MT19937"
                or type(numpy_state["keys"]) is not list or len(numpy_state["keys"]) != 624
                or any(type(key) is not int or not 0 <= key < 2**32 for key in numpy_state["keys"])
                or type(numpy_state["position"]) is not int or not 0 <= numpy_state["position"] <= 624
                or type(numpy_state["has_gauss"]) is not int or numpy_state["has_gauss"] not in (0, 1)
                or type(numpy_state["cached_gaussian"]) is not float
                or not math.isfinite(numpy_state["cached_gaussian"])):
            raise ValueError("invalid NumPy RNG state")
        np.random.RandomState().set_state(_numpy_state(numpy_state))
        cpu = state["torch_cpu"]
        if not isinstance(cpu, Tensor) or cpu.dtype != torch.uint8 or cpu.ndim != 1 or cpu.device.type != "cpu":
            raise ValueError("invalid torch CPU RNG state")
        torch.Generator(device="cpu").set_state(cpu)
        cuda = state["torch_cuda"]
        if cuda is not None and (type(cuda) is not list or any(
                not isinstance(item, Tensor) or item.dtype != torch.uint8 or item.ndim != 1
                or item.device.type != "cpu" for item in cuda)):
            raise ValueError("invalid CUDA RNG states")
        if restore_cuda:
            if cuda is None or not torch.cuda.is_available() or len(cuda) != torch.cuda.device_count():
                raise ValueError("CUDA RNG device count or availability differs")
            for index, item in enumerate(cuda):
                torch.Generator(device=f"cuda:{index}").set_state(item)
    except (TypeError, RuntimeError, KeyError, OverflowError) as error:
        raise ValueError("invalid checkpoint RNG state") from error


def _set_rng(state: dict, restore_cuda: bool) -> None:
    random.setstate(state["python"])
    np.random.set_state(_numpy_state(state["numpy"]))
    torch.set_rng_state(state["torch_cpu"])
    if restore_cuda:
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def save_checkpoint(path: str | Path, module: nn.Module, optimizer: torch.optim.Optimizer,
                    *, boundary: CheckpointBoundary, manifest: dict, data_cursor: dict,
                    include_cuda_rng: bool = False, boundary_state: dict | None = None) -> Path:
    """Atomically publish a new immutable bundle; existing paths always conflict.

    Optional boundary_state is copied into this same hashed bundle, never a
    separately published sidecar. Its caller owns application-specific state
    validation and must supply a matching validator when restoring it.
    """
    if not isinstance(boundary, CheckpointBoundary) or boundary.busy or boundary.failed:
        raise ValueError("checkpoint requires an idle, successful optimizer-update boundary")
    if type(include_cuda_rng) is not bool:
        raise ValueError("include_cuda_rng must be boolean")
    manifest = _json_object(manifest, "manifest")
    data_cursor = _cursor(data_cursor, boundary.completed_updates)
    state, signature = _module_state(module)
    contract = _optimizer_contract(module, optimizer)
    optimizer_state = _safe_copy(optimizer.state_dict(), "optimizer")
    _validate_optimizer_state(optimizer_state, contract, optimizer)
    copied_state = OrderedDict((name, _safe_copy(value, "module")) for name, value in state.items())
    if hasattr(state, "_metadata"):
        copied_state._metadata = _json_object(dict(state._metadata), "module metadata")
    bundle = {"schema": _SCHEMA, "completed_updates": boundary.completed_updates,
              "manifest": manifest, "data_cursor": data_cursor,
              "module": copied_state, "module_signature": signature,
              "module_modes": _module_modes(module),
              "parameters": _parameters(module), "optimizer_contract": contract,
              "optimizer": optimizer_state, "rng": _rng_state(include_cuda_rng)}
    if boundary_state is not None:
        if type(boundary_state) is not dict:
            raise ValueError("boundary_state must be a weights-only-loadable dictionary")
        bundle["schema"] = _STATE_SCHEMA
        bundle["boundary_state"] = _safe_copy(boundary_state, "boundary_state")
    bundle["payload_sha256"] = _content_sha256(bundle)
    destination = Path(path)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"checkpoint already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=".checkpoint-", suffix=".tmp",
                                                 dir=destination.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            torch.save(bundle, handle)
            handle.flush()
            os.fsync(handle.fileno())
        # A hard-link publication is atomic and never replaces an existing file,
        # including one created by another saver after the existence check.
        os.link(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def restore_checkpoint(path: str | Path, module: nn.Module, optimizer: torch.optim.Optimizer,
                       *, expected_manifest: dict,
                       validate_cursor: Callable[[dict], object] | None = None,
                       restore_cuda_rng: bool = False,
                       validate_boundary_state: Callable[[dict], object] | None = None) -> dict:
    """Validate first, then restore with rollback on any application failure.

    ``validate_cursor`` must be a pure validator (raise to reject, or return
    ``False``). It receives an independent JSON copy. The caller swaps its live
    data stream only after this function succeeds. Parameter gradients are not
    serialized and are cleared on success; they are preserved on failure.
    ``validate_boundary_state`` has the same pure-validator contract. It is
    required exactly when the bundle includes numerical continuation state;
    the cursor is validated first. Neither callback publishes live state.
    """
    if type(restore_cuda_rng) is not bool:
        raise ValueError("restore_cuda_rng must be boolean")
    expected_manifest = _json_object(expected_manifest, "expected_manifest")
    bundle = torch.load(Path(path), map_location="cpu", weights_only=True)
    fields = {"schema", "completed_updates", "manifest", "data_cursor", "module",
              "module_signature", "module_modes", "parameters", "optimizer_contract",
              "optimizer", "rng", "payload_sha256"}
    with_state = validate_boundary_state is not None
    if with_state:
        if not callable(validate_boundary_state):
            raise ValueError("validate_boundary_state must be callable")
        fields.add("boundary_state")
    expected_schema = _STATE_SCHEMA if with_state else _SCHEMA
    if type(bundle) is not dict or set(bundle) != fields or bundle["schema"] != expected_schema:
        raise ValueError("invalid checkpoint schema")
    boundary = CheckpointBoundary(bundle["completed_updates"])
    manifest = _json_object(bundle["manifest"], "manifest")
    if _json_identity(manifest) != _json_identity(expected_manifest):
        raise ValueError("checkpoint manifest differs")
    cursor = _cursor(bundle["data_cursor"], boundary.completed_updates)
    state, signature = _module_state(module)
    if (bundle["module_signature"] != signature or bundle["parameters"] != _parameters(module)
            or not isinstance(bundle["module"], dict) or set(bundle["module"]) != set(state)):
        raise ValueError("module parameter names, shapes or dtypes differ")
    if {name: _tensor_spec(value) for name, value in bundle["module"].items()} != signature:
        raise ValueError("checkpoint tensor names, shapes or dtypes differ")
    modes = _module_modes(module)
    if (type(bundle["module_modes"]) is not dict or set(bundle["module_modes"]) != set(modes)
            or any(type(mode) is not bool for mode in bundle["module_modes"].values())):
        raise ValueError("module training flag structure differs")
    contract = _optimizer_contract(module, optimizer)
    if bundle["optimizer_contract"] != contract:
        raise ValueError("optimizer class or parameter groups differ")
    _validate_optimizer_state(bundle["optimizer"], contract, optimizer)
    _validate_rng(bundle["rng"], restore_cuda_rng)
    saved_digest = bundle["payload_sha256"]
    if (type(saved_digest) is not str or len(saved_digest) != 64
            or saved_digest != _content_sha256({key: value for key, value in bundle.items()
                                               if key != "payload_sha256"})):
        raise ValueError("checkpoint payload integrity check failed")
    if validate_cursor is not None:
        if not callable(validate_cursor):
            raise ValueError("validate_cursor must be callable")
        # A validator cannot accidentally consume global RNG while inspecting a
        # cursor. It must not mutate module/optimizer state or external streams.
        previous_rng = _rng_state(restore_cuda_rng)
        try:
            if validate_cursor(_json_object(cursor, "data_cursor")) is False:
                raise ValueError("data cursor rejected by validator")
        finally:
            _set_rng(previous_rng, restore_cuda_rng)
    if with_state:
        if type(bundle["boundary_state"]) is not dict:
            raise ValueError("invalid checkpoint boundary state")
        previous_rng = _rng_state(restore_cuda_rng)
        try:
            if validate_boundary_state(_safe_copy(bundle["boundary_state"], "boundary_state")) is False:
                raise ValueError("boundary state rejected by validator")
        finally:
            _set_rng(previous_rng, restore_cuda_rng)
    previous_state = {name: value.detach().clone() for name, value in state.items()}
    parameters = list(module.parameters())
    previous_grads = [(parameter.grad, None if parameter.grad is None else parameter.grad.detach().clone())
                      for parameter in parameters]
    previous_optimizer_state = copy.copy(optimizer.state)
    for parameter, value in optimizer.state.items():
        previous_optimizer_state[parameter] = _safe_copy(value, "optimizer", cpu=False)
    previous_groups = [{key: list(value) if key == "params" else _safe_copy(value, "optimizer", cpu=False)
                        for key, value in group.items()} for group in optimizer.param_groups]
    previous_defaults = _safe_copy(optimizer.defaults, "optimizer", cpu=False)
    previous_rng = _rng_state(restore_cuda_rng)
    try:
        module.load_state_dict(bundle["module"], strict=True)
        optimizer.load_state_dict(bundle["optimizer"])
        for name, child in module.named_modules():
            child.training = bundle["module_modes"][name]
        for parameter in parameters:
            parameter.grad = None
        _set_rng(bundle["rng"], restore_cuda_rng)
    except BaseException:
        # Bypass loading hooks during rollback: a hook may be the original cause
        # of failure. Keep the existing Parameter objects and optimizer mapping.
        with torch.no_grad():
            for name, value in module.state_dict().items():
                value.copy_(previous_state[name])
            for parameter, (gradient, snapshot) in zip(parameters, previous_grads):
                parameter.grad = gradient
                if gradient is not None:
                    gradient.copy_(snapshot)
        optimizer.state = previous_optimizer_state
        optimizer.param_groups = previous_groups
        optimizer.defaults = previous_defaults
        for name, child in module.named_modules():
            child.training = modes[name]
        _set_rng(previous_rng, restore_cuda_rng)
        raise
    return {"completed_updates": boundary.completed_updates,
            "data_cursor": cursor, "manifest": manifest}
