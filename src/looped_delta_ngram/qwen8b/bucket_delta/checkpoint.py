"""Strict, independent checkpoint format for model and optional episode state.

Payloads contain only tensors and weights_only-compatible primitives. Hashes
bind the canonical config, training contract and complete payload; they are integrity checks,
not signatures. Publishing never replaces an existing checkpoint pathname.
Runtime state is explicitly detached at this persistence boundary.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import tempfile
from typing import Any

import torch
from torch import Tensor

from ...common.addressing import TokenNormalizer
from ...common.text import validate_arm
from .config import MemoryConfig
from .memory import MemoryState, RowState
from .modules import project_value


SCHEMA = "bucket_delta.checkpoint"
_COUNTERS = ("write_blocks", "events", "collision_dropped", "collision_replacements", "pruned_rows")
_PAYLOAD_KEYS = {"schema", "config", "config_sha256", "contract", "contract_sha256", "step",
                 "model", "h1_center_sha256", "training", "optimizer", "optimizer_class",
                 "optimizer_parameters", "rng", "state", "content_sha256"}


def _canonical(value: Any) -> bytes:
    def check(item):
        if item is None or type(item) in (str, bool, int):
            return
        if type(item) is float and math.isfinite(item):
            return
        if type(item) is list:
            for child in item:
                check(child)
            return
        if type(item) is dict and all(type(key) is str for key in item):
            for child in item.values():
                check(child)
            return
        raise ValueError("config and contract must contain finite JSON primitives")
    check(value)
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _content_hash(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _payload_hash(payload: dict) -> str:
    """Hash values, tensor metadata and logical bytes, independent of torch.save storage IDs."""
    digest = hashlib.sha256()

    def visit(item):
        if isinstance(item, Tensor):
            metadata = [str(item.dtype), list(item.shape)]
            digest.update(b"T" + _canonical(metadata) + b"\n")
            raw = item.detach().contiguous().reshape(-1).view(torch.uint8).numpy()
            digest.update(memoryview(raw))
        elif isinstance(item, dict):
            digest.update(f"D{len(item)}\n".encode())
            for key in sorted(item, key=lambda k: (type(k).__name__, k)):
                visit(key)
                visit(item[key])
        elif isinstance(item, (list, tuple)):
            digest.update(f"{type(item).__name__}{len(item)}\n".encode())
            for child in item:
                visit(child)
        else:
            digest.update(b"J" + _canonical(item) + b"\n")

    visit({key: value for key, value in payload.items() if key != "content_sha256"})
    return digest.hexdigest()


def _cpu_copy(value: Any) -> Any:
    if isinstance(value, Tensor):
        if value.layout != torch.strided:
            raise ValueError("checkpoint tensors must be dense strided tensors")
        if value.is_floating_point() or value.is_complex():
            if not bool(torch.isfinite(value).all()):
                raise ValueError("checkpoint tensors must be finite")
        return value.detach().cpu().clone()
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    if isinstance(value, dict) and all(type(key) in (str, int) for key in value):
        return {key: _cpu_copy(item) for key, item in value.items()}
    if type(value) in (list, tuple):
        items = [_cpu_copy(item) for item in value]
        return tuple(items) if type(value) is tuple else items
    raise ValueError("checkpoint payload requires finite primitive values or tensors")


def _integer(value, name: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _finite_number(value, name: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return float(value)


def _tensor(value, shape, dtype, name: str) -> Tensor:
    if (not isinstance(value, Tensor) or value.shape != shape or value.dtype != dtype
            or value.layout != torch.strided or value.device.type != "cpu"
            or not bool(torch.isfinite(value).all())):
        raise ValueError(f"{name} has invalid shape, dtype, device, or contents")
    return value


def _h1_center_hash(model, width: int) -> str:
    center = _tensor(model.get("reader.mu"), (width,), torch.float32, "frozen h1 center")
    if center.double().norm().item() > 1 + 8 * torch.finfo(torch.float32).eps:
        raise ValueError("frozen h1 center exceeds the unit ball")
    return hashlib.sha256(center.contiguous().numpy().tobytes()).hexdigest()


def _state_payload(state: MemoryState | None) -> dict | None:
    if state is None:
        return None
    if not isinstance(state, MemoryState):
        raise ValueError("state must be MemoryState or None")
    result = {name: getattr(state, name) for name in _COUNTERS}
    result["rows"] = [{"order_index": row_id[0], "bucket": row_id[1], "key": list(row.key),
                       "matrix": row.matrix, "mean": row.mean, "event_counts": row.event_counts,
                       "occupancy": row.occupancy, "blocks": row.blocks, "cap": row.cap,
                       "frequency": row.frequency, "score": row.score, "mask": row.mask}
                      for row_id, row in sorted(state.rows.items())]
    return _cpu_copy(result)


def _validated_state(payload: dict | None, memory, model: dict) -> MemoryState | None:
    if payload is None:
        return None
    if type(payload) is not dict or set(payload) != {*_COUNTERS, "rows"} or type(payload["rows"]) is not list:
        raise ValueError("invalid runtime state schema")
    counters = {name: _integer(payload[name], name) for name in _COUNTERS}
    cfg = memory.config
    dtype = model["writer.value_in.weight"].dtype
    weight = model["reader.up.weight"].double()
    bias = model["reader.up.bias"].double()
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("runtime memory must use FP32 or FP64")
    expected_fields = {"order_index", "bucket", "key", "matrix", "occupancy", "mean", "event_counts", "blocks", "cap",
                       "frequency", "score", "mask"}
    rows = {}
    mass = []
    required_events = 0
    for record in payload["rows"]:
        if type(record) is not dict or set(record) != expected_fields:
            raise ValueError("invalid runtime row schema")
        order = _integer(record["order_index"], "order_index")
        bucket = _integer(record["bucket"], "bucket")
        if order >= len(cfg.orders) or bucket >= cfg.buckets:
            raise ValueError("runtime row address is out of range")
        key = record["key"]
        if (type(key) is not list or len(key) != cfg.orders[order]
                or any(type(piece) is not str or TokenNormalizer.normalize_piece(piece) != piece for piece in key)):
            raise ValueError("runtime row key is not a normalized key of the required order")
        key = tuple(key)
        row_id = (order, bucket)
        if row_id in rows or memory.addressing.hash_key(key) != bucket:
            raise ValueError("runtime row has a duplicate address or mismatching hash")
        blocks = _integer(record["blocks"], "row blocks", 1)
        if blocks > counters["write_blocks"]:
            raise ValueError("row blocks exceed total write blocks")
        frequency = _finite_number(record["frequency"], "frequency")
        expected_frequency = float(memory.frequencies.probability(key))
        if not 0 < frequency <= 1 or not math.isclose(frequency, expected_frequency, rel_tol=1e-12, abs_tol=0):
            raise ValueError("runtime frequency differs from the configured fixed frequency table")
        cap = _finite_number(record["cap"], "cap")
        expected_cap = min(cfg.cap_max, cfg.cap_frequency_scale / frequency)
        if not 0 < cap <= cfg.cap_max or not math.isclose(cap, expected_cap, rel_tol=1e-12, abs_tol=0):
            raise ValueError("runtime cap differs from its frequency-based limit")
        matrix = _tensor(record["matrix"], cfg.state_shape, dtype, "runtime matrix")
        mean = _tensor(record["mean"], (cfg.heads, cfg.stored_value_dim), dtype, "runtime mean")
        counts = _tensor(record["event_counts"], (cfg.heads,), torch.int64, "runtime event counts")
        if bool((counts < 0).any()) or counts.max().item() > counters["events"]:
            raise ValueError("runtime event counts are inconsistent with total events")
        required_events += max(blocks, counts.max().item())
        projected_mean = project_value(mean.double(), weight, bias)
        if bool((projected_mean.norm(dim=-1) > cap * (1 + 128 * torch.finfo(dtype).eps)).any()):
            raise ValueError("projected runtime mean exceeds the row cap")
        occupancy = _tensor(record["occupancy"], (cfg.heads, cfg.key_dim, cfg.key_dim),
                            torch.float32, "runtime occupancy")
        empty_heads = counts == 0
        if bool(empty_heads.any()) and any(bool(t[empty_heads].any()) for t in (mean, matrix, occupancy)):
            raise ValueError("an unwritten runtime head must have zero mean, matrix and occupancy")
        if not torch.equal(occupancy, occupancy.transpose(-2, -1)):
            raise ValueError("runtime occupancy must be symmetric")
        # In exact arithmetic both O and I-O are positive semidefinite.
        spectrum = torch.linalg.eigvalsh(occupancy.double())
        tolerance = 32 * cfg.key_dim * torch.finfo(torch.float32).eps
        if bool(((spectrum < -tolerance) | (spectrum > 1 + tolerance)).any()):
            raise ValueError("runtime occupancy eigenvalues must lie in [0,1] within FP32 tolerance")
        score = _tensor(record["score"], (), dtype, "runtime score")
        mask = _tensor(record["mask"], (), dtype, "runtime mask")
        mask_value = float(mask)
        if not 0 < mask_value <= 1:
            raise ValueError("live runtime rows require masks in (0,1]")
        mass.append(frequency * mask_value)
        rows[row_id] = RowState(key=key, matrix=matrix.to(memory.device).detach(), blocks=blocks,
                                cap=cap, frequency=frequency, score=score.to(memory.device).detach(),
                                mask=mask.to(memory.device).detach(), occupancy=occupancy.to(memory.device).detach(),
                                mean=mean.to(memory.device).detach(), event_counts=counts.to(memory.device))
    tolerance = 32 * torch.finfo(dtype).eps * max(1., cfg.budget)
    if math.fsum(mass) > cfg.budget + tolerance:
        raise ValueError("runtime masks exceed the frequency budget")
    if required_events > counters["events"]:
        raise ValueError("runtime row writes exceed total events")
    if counters["write_blocks"] == 0 and any(counters.values()):
        raise ValueError("unwritten runtime state has nonzero counters")
    return MemoryState(rows=rows, **counters)


def _optimizer_identity(optimizer) -> str:
    cls = type(optimizer)
    return f"{cls.__module__}.{cls.__qualname__}"


def _optimizer_names(memory, optimizer) -> list[list[str]]:
    names = {id(parameter): name for name, parameter in memory.named_parameters()}
    try:
        return [[names[id(parameter)] for parameter in group["params"]] for group in optimizer.param_groups]
    except KeyError as error:
        raise ValueError("optimizer contains parameters outside this memory module") from error


def _validate_optimizer(payload, memory, optimizer):
    data = payload["optimizer"]
    if data is None:
        if payload["optimizer_class"] is not None or payload["optimizer_parameters"] is not None:
            raise ValueError("optimizer metadata exists without optimizer state")
        if optimizer is not None:
            raise ValueError("checkpoint has no optimizer state to resume")
        return
    if (type(data) is not dict or set(data) != {"state", "param_groups"}
            or type(data["state"]) is not dict or type(data["param_groups"]) is not list
            or type(payload["optimizer_class"]) is not str
            or type(payload["optimizer_parameters"]) is not list):
        raise ValueError("invalid optimizer schema")
    _cpu_copy(data)  # Reject unsafe values and nonfinite optimizer tensors.
    named = dict(memory.named_parameters())
    name_groups = payload["optimizer_parameters"]
    if (len(data["param_groups"]) != len(name_groups)
            or any(type(group) is not list or any(type(name) is not str or name not in named for name in group)
                   for group in name_groups)):
        raise ValueError("invalid optimizer parameter name groups")
    flat_names = [name for group in name_groups for name in group]
    if len(flat_names) != len(set(flat_names)):
        raise ValueError("duplicate optimizer parameter name")
    live_groups = None
    if optimizer is not None:
        if (_optimizer_identity(optimizer) != payload["optimizer_class"]
                or _optimizer_names(memory, optimizer) != name_groups):
            raise ValueError("optimizer class or parameter group ordering differs")
        live_groups = optimizer.state_dict()["param_groups"]
        if len(data["param_groups"]) != len(live_groups):
            raise ValueError("optimizer group count differs")
    identifiers = {}
    for index, (saved, names) in enumerate(zip(data["param_groups"], name_groups)):
        if (type(saved) is not dict or type(saved.get("params")) is not list or len(saved["params"]) != len(names)
                or (live_groups is not None and set(saved) != set(live_groups[index]))):
            raise ValueError("optimizer parameter group schema differs")
        for identifier, name in zip(saved["params"], names):
            _integer(identifier, "optimizer parameter identifier")
            if identifier in identifiers:
                raise ValueError("duplicate optimizer parameter identifier")
            identifiers[identifier] = named[name]
    if not set(data["state"]).issubset(identifiers):
        raise ValueError("optimizer state references an unknown parameter")
    for identifier, values in data["state"].items():
        if type(identifier) is not int or type(values) is not dict:
            raise ValueError("invalid per-parameter optimizer state")
        parameter = identifiers[identifier]
        for field in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq", "momentum_buffer"):
            if field in values:
                _tensor(values[field], parameter.shape, parameter.dtype, "optimizer " + field)
    # Validate optimizer-specific loading without modifying the live optimizer.
    if optimizer is not None:
        copy.deepcopy(optimizer).load_state_dict(data)


def _rng_payload(memory) -> dict:
    cuda = None
    if memory.device.type == "cuda":
        index = memory.device.index if memory.device.index is not None else torch.cuda.current_device()
        cuda = {"device_index": index, "state": torch.cuda.get_rng_state(index).cpu()}
    return {"torch_cpu": torch.get_rng_state().clone(), "torch_cuda": cuda, "python": random.getstate()}


def _validate_rng(rng, memory, restore: bool):
    if type(rng) is not dict or set(rng) != {"torch_cpu", "torch_cuda", "python"}:
        raise ValueError("invalid RNG schema")
    _cpu_copy(rng)
    cpu = rng["torch_cpu"]
    if not isinstance(cpu, Tensor) or cpu.dtype != torch.uint8 or cpu.ndim != 1 or cpu.device.type != "cpu":
        raise ValueError("invalid CPU RNG state")
    try:
        torch.Generator(device="cpu").set_state(cpu)
        random.Random().setstate(rng["python"])
    except (RuntimeError, TypeError, ValueError) as error:
        raise ValueError("invalid RNG state contents") from error
    cuda = rng["torch_cuda"]
    if cuda is not None:
        if type(cuda) is not dict or set(cuda) != {"device_index", "state"}:
            raise ValueError("invalid CUDA RNG schema")
        _integer(cuda["device_index"], "CUDA device index")
        if (not isinstance(cuda["state"], Tensor) or cuda["state"].dtype != torch.uint8
                or cuda["state"].ndim != 1 or cuda["state"].device.type != "cpu"):
            raise ValueError("invalid CUDA RNG state")
    if restore:
        if (cuda is not None) != (memory.device.type == "cuda"):
            raise ValueError("RNG device kind differs; use restore_rng=False for device migration")
        if cuda is not None:
            try:
                torch.Generator(device=memory.device).set_state(cuda["state"])
            except RuntimeError as error:
                raise ValueError("invalid CUDA RNG state contents") from error


def save_checkpoint(path, memory, optimizer=None, *, step: int, contract: dict,
                    state: MemoryState | None = None) -> dict:
    """Atomically publish a new checkpoint path, refusing any overwrite."""
    _integer(step, "step")
    if type(contract) is not dict or not isinstance(memory.config, MemoryConfig):
        raise ValueError("a MemoryConfig and a JSON-object contract are required")
    destination = Path(path).expanduser().resolve()
    if destination.exists():
        raise FileExistsError(destination)
    config = memory.config.to_dict()
    config_hash, contract_hash = _content_hash(config), _content_hash(contract)
    runtime = _state_payload(state)
    model = _cpu_copy(memory.state_dict())
    _validated_state(runtime, memory, model)
    payload = {"schema": SCHEMA, "config": config, "config_sha256": config_hash,
               "contract": copy.deepcopy(contract), "contract_sha256": contract_hash,
               "step": step, "model": model, "training": memory.training,
               "optimizer": _cpu_copy(optimizer.state_dict()) if optimizer is not None else None,
               "optimizer_class": _optimizer_identity(optimizer) if optimizer is not None else None,
               "optimizer_parameters": _optimizer_names(memory, optimizer) if optimizer is not None else None,
               "rng": _rng_payload(memory), "state": runtime}
    payload["h1_center_sha256"] = _h1_center_hash(payload["model"], memory.config.hidden_size)
    _validate_optimizer(payload, memory, optimizer)
    payload["content_sha256"] = _payload_hash(payload)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix="." + destination.name + ".", suffix=".tmp", dir=destination.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        if os.name == "nt":
            # Windows rename is atomic and refuses an existing destination.
            os.rename(temporary, destination)
        else:
            # POSIX rename overwrites; a same-filesystem hard link publishes the
            # fully written inode atomically with exclusive destination creation.
            os.link(temporary, destination)
            temporary.unlink()
    finally:
        if temporary.exists():
            temporary.unlink()
    return {"path": str(destination), "schema": SCHEMA, "step": step,
            "sha256": _file_hash(destination), "bytes": destination.stat().st_size,
            "config_sha256": config_hash, "contract_sha256": contract_hash, "content_sha256": payload["content_sha256"],
            "active_rows": len(state.rows) if state is not None else 0}


def load_checkpoint(path, memory, optimizer=None, *, expected_contract: dict | None = None,
                    expected_readout_arm: str | None = None,
                    restore_rng: bool = True, strict: bool = True) -> dict:
    """Validate the complete checkpoint before restoring model/optimizer/RNG."""
    if strict is not True:
        raise ValueError("checkpoint loading requires strict=True")
    if expected_readout_arm is not None:
        validate_arm(expected_readout_arm)
    source = Path(path).expanduser().resolve()
    payload = torch.load(source, map_location="cpu", weights_only=True)
    from ...compat.bucket_checkpoint import adapt_payload
    payload = adapt_payload(payload, schema=SCHEMA, content_hash=_content_hash, payload_hash=_payload_hash)
    if type(payload) is not dict or set(payload) != _PAYLOAD_KEYS or payload.get("schema") != SCHEMA:
        raise ValueError(f"checkpoint requires {SCHEMA}")
    _integer(payload["step"], "step")
    if type(payload["config"]) is not dict or type(payload["contract"]) is not dict:
        raise ValueError("invalid checkpoint config or contract")
    if (payload["config_sha256"] != _content_hash(payload["config"])
            or payload["contract_sha256"] != _content_hash(payload["contract"])):
        raise ValueError("checkpoint config or contract content hash differs")
    try:
        saved_config = MemoryConfig.from_dict(payload["config"])
    except (TypeError, ValueError) as error:
        raise ValueError("invalid checkpoint MemoryConfig") from error
    if saved_config != memory.config or payload["config"] != memory.config.to_dict():
        raise ValueError("checkpoint MemoryConfig differs")
    if expected_contract is not None and (type(expected_contract) is not dict
            or _content_hash(expected_contract) != payload["contract_sha256"]):
        raise ValueError("checkpoint training contract differs")
    current = memory.state_dict()
    model = payload["model"]
    if type(model) is not dict or set(model) != set(current) or type(payload["training"]) is not bool:
        raise ValueError("checkpoint model state keys or mode differ")
    for name, value in current.items():
        _tensor(model[name], value.shape, value.dtype, "model parameter " + name)
    if _h1_center_hash(model, memory.config.hidden_size) != payload["h1_center_sha256"]:
        raise ValueError("frozen h1 center digest differs")
    runtime = _validated_state(payload["state"], memory, model)
    _validate_optimizer(payload, memory, optimizer)
    _validate_rng(payload["rng"], memory, restore_rng)
    if _payload_hash(payload) != payload["content_sha256"]:
        raise ValueError("checkpoint payload content hash differs")
    if expected_readout_arm is not None:
        contract = payload["contract"]
        records = [contract]
        if isinstance(contract.get("config"), dict):
            records.append(contract["config"])
        declared = [record[name] for record in records for name in ("readout_arm", "arm") if name in record]
        if not declared:
            raise ValueError("checkpoint readout arm is missing")
        if any(arm != expected_readout_arm for arm in declared):
            raise ValueError("checkpoint readout arm differs from the requested runner")
    memory.load_state_dict(model, strict=True)
    memory.train(payload["training"])
    if optimizer is not None:
        optimizer.load_state_dict(payload["optimizer"])
    if restore_rng:
        torch.set_rng_state(payload["rng"]["torch_cpu"])
        random.setstate(payload["rng"]["python"])
        if payload["rng"]["torch_cuda"] is not None:
            torch.cuda.set_rng_state(payload["rng"]["torch_cuda"]["state"], memory.device)
    return {"path": str(source), "schema": SCHEMA, "step": payload["step"], "state": runtime,
            "contract": payload["contract"], "config": payload["config"],
            "optimizer_restored": optimizer is not None, "sha256": _file_hash(source),
            "content_sha256": payload["content_sha256"]}
