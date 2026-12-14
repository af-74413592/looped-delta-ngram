"""Public memory packages contain bounded JSON lines and contiguous CPU tensor bytes.

Never give an uploaded pickle, ZIP directory, shape, stride or storage size to
PyTorch. The native chain codec sees only local archives built from checked
primitives and tensors. Its evaluation snapshot format is unchanged.
"""
import copy
import hashlib
import io
import json
import math
import os
from pathlib import Path
import stat
from tempfile import TemporaryDirectory

import torch

from ..evaluation.compat.chain_format import BUCKET_DELTA_SCHEMA, MEAN_SLOT_SCHEMA

_MAGIC = b"QWEN8B-MEMORY\n"
_LINE_LIMIT = 8192
_MAX_BLOCKS = 2**31 - 1


def _check(ok, message="记忆包格式错误或内容损坏。"):
    if not ok:
        raise ValueError(message)


def _line(value):
    raw = (json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(",", ":")) + "\n").encode("utf-8")
    _check(len(raw) <= _LINE_LIMIT, "记忆文件为空或超过大小限制。")
    return raw


def _read_line(stream, digest=None):
    raw = stream.readline(_LINE_LIMIT + 1)
    _check(len(raw) <= _LINE_LIMIT and raw.endswith(b"\n"))
    value = json.loads(raw.decode("utf-8"))
    _check(_line(value) == raw)
    if digest is not None:
        digest.update(raw)
    return value


def _int(n, maximum, minimum=0):
    return type(n) is int and minimum <= n <= maximum


def _number(n):
    return type(n) in (int, float) and math.isfinite(n)


def _schema(chain, rows):
    config = chain.runner.memory.config
    if chain.method == "mean_slot":
        names = ("rows", "row_keys", "counts", "row_caps")
        shapes = dict(delta=(config.row_dim,), scores=(), masks=())
    else:
        names = ("rows", "keys", "blocks", "caps", "frequencies")
        h, k = config.heads, config.key_dim
        shapes = dict(matrix=config.state_shape, score=(), mask=(), occupancy=(h, k, k),
                      mean=(h, config.stored_value_dim), event_counts=(h,))
    # Both native codecs emit empty float32 vectors for every empty column.
    specs = {key: (torch.int64 if key == "event_counts" and rows else torch.float32,
                   (rows, *tail) if rows else (0,)) for key, tail in shapes.items()}
    return names, specs


def _header(chain, n, blocks, max_rows):
    _check(chain.method in ("mean_slot", "bucket_delta") and chain.arm == "R")
    checkpoint = chain.checkpoint_sha256
    _check(isinstance(checkpoint, str) and len(checkpoint) == 64
           and all(c in "0123456789abcdef" for c in checkpoint), "模型检查点标识无效。")
    _check(type(max_rows) is int and _int(n, min(max_rows, chain.runner.memory.config.buckets * 3)),
           "记忆活跃行数超过限制。")
    _check(_int(blocks, _MAX_BLOCKS), "记忆写入块数无效。")
    _check(n <= blocks * 128 * 3, "记忆行数与写入块数不一致。")
    return dict(format_version=1, method=chain.method, arm=chain.arm, checkpoint_sha256=checkpoint,
                row_count=n, write_blocks=blocks)


def _validate_meta(chain, header, p):
    mem = chain.runner.memory
    n, blocks = header["row_count"], header["write_blocks"]
    mean = chain.method == "mean_slot"
    limit = blocks * 128 * 3
    if mean:
        rest = {"owner", "commits", "events", "collision_replacements", "collision_dropped_events", "last_budget"}
        _check(p["schema"] == MEAN_SLOT_SCHEMA and p["owner"] == "content_only")
        for key in ("commits", "events"):
            counter = p[key]
            _check(type(counter) is dict and set(counter) == {"D1", "D2", "D3"}
                   and all(_int(v, limit if k == "D1" else 0) for k, v in counter.items()))
        _check(p["commits"]["D1"] == blocks and n <= p["events"]["D1"])
        _check(_int(p["collision_replacements"], limit) and _int(p["collision_dropped_events"], limit))
        budget = p["last_budget"]
        _check(type(budget) is dict)
        if budget:
            _check(set(budget) in ({"rows_before", "rows_after", "weighted_sum"},
                                   {"rows_before", "rows_after", "weighted_sum", "bound"})
                   and _int(budget["rows_before"], mem.config.buckets * 3, n)
                   and _int(budget["rows_after"], n, n) and _number(budget["weighted_sum"])
                   and 0 <= budget["weighted_sum"] <= mem.budget + 1e-5
                   and type(budget.get("bound", False)) is bool)
        else:
            _check(n == blocks == 0)
    else:
        rest = {"counters"}
        counters = p["counters"]
        _check(p["schema"] == BUCKET_DELTA_SCHEMA and type(counters) is dict and
               set(counters) == {"write_blocks", "events", "collision_dropped", "collision_replacements", "pruned_rows"}
               and counters["write_blocks"] == blocks and all(_int(v, limit) for v in counters.values())
               and n <= counters["events"])
    _check(set(p) == rest | {"schema"})


def _validate_tensors(p, specs, blocks):
    for name, (dtype, shape) in specs.items():
        t = p[name]
        _check(t.device.type == "cpu" and t.dtype == dtype and tuple(t.shape) == shape, "记忆张量形状或类型不匹配。")
        _check(torch.isfinite(t).all().item(), "记忆张量含 NaN 或 Inf。")
        if name in ("mask", "masks"):
            _check(((0 < t) & (t <= 1)).all().item())
        if name == "event_counts" and t.numel():
            _check(((t >= 0) & (t <= blocks * 128)).all().item())


def _valid_pieces(key):
    return all(isinstance(x, str) and len(x.encode("utf-8")) <= 1024 for x in key)


def _validate_row(chain, blocks, values, seen):
    mem = chain.runner.memory
    mean = chain.method == "mean_slot"
    addressing = mem if mean else mem.addressing
    orders = (1, 2, 3) if mean else mem.config.orders
    row, key, count, cap, *freq = values
    _check(type(row) is list and len(row) == 2 and _int(row[0], len(orders)-1)
           and _int(row[1], mem.config.buckets-1) and tuple(row) not in seen, "记忆行索引无效或重复。")
    seen.add(tuple(row))
    _check(type(key) is list and len(key) == orders[row[0]] and _valid_pieces(key)
           and addressing.hash_key(tuple(key)) == row[1], "记忆地址与键不匹配。")
    _check(_int(count, blocks, 1) and _number(cap) and cap > 0)
    if mean:
        _check(cap == mem.cap_for_key(tuple(key)))
    else:
        prob = mem._frequency(tuple(key))
        _check(_number(freq[0]) and freq[0] == prob
               and cap == min(mem.config.cap_max, mem.config.cap_frequency_scale / prob))


def _bytes(specs):
    return sum(math.prod(shape) * dtype.itemsize for dtype, shape in specs.values())


def _check_size(size, max_file_mb):
    _check(_number(max_file_mb) and 0 < size <= max_file_mb * 1024**2, "记忆文件为空或超过大小限制。")


def check_capacity(chain, state, write_blocks, *, max_rows, max_file_mb):
    """Keep an accepted write exportable, including its UTF-8 row metadata.

    Escaped keys may exceed the per-line limit even when the entire file
    fits. Count encoded metadata without moving or hashing any tensors.
    """
    mean = chain.method == "mean_slot"
    rows = state.delta if mean else state.rows
    header = _header(chain, len(rows), write_blocks, max_rows)
    size = len(_MAGIC) + _bytes(_schema(chain, len(rows))[1])
    maximum = max_file_mb * 1024**2
    if mean:
        meta = dict(schema=MEAN_SLOT_SCHEMA, owner=state.owner, commits=state.commits, events=state.events,
                    collision_replacements=state.collision_replacements,
                    collision_dropped_events=state.collision_dropped_events, last_budget=state.last_budget)
        entries = ((r, state.row_keys[r], state.counts[r], state.row_caps[r]) for r in rows)
    else:
        counters = {k: getattr(state, k) for k in ("write_blocks", "events", "collision_dropped",
                                                   "collision_replacements", "pruned_rows")}
        meta = dict(schema=BUCKET_DELTA_SCHEMA, counters=counters)
        entries = ((r, v.key, v.blocks, v.cap, v.frequency) for r, v in rows.items())
    size += len(_line({**header, "payload_sha256": "0" * 64})) + len(_line(meta))
    capacity_error = "本次写入将超出记忆包容量，原有记忆未变。请先导出再重置。"
    _check(size <= maximum, capacity_error)
    for entry in entries:
        _check(_valid_pieces(entry[1]), "记忆地址与键不匹配。")
        size += len(_line(entry))
        _check(size <= maximum, capacity_error)


def save_memory(chain, state, path, *, write_blocks, max_file_mb=128, max_rows=50000):
    """Export only the native sparse state. Do not include messages or model weights."""
    path = Path(path)
    n = len(state.delta if chain.method == "mean_slot" else state.rows)
    header = _header(chain, n, write_blocks, max_rows)
    fields, specs = _schema(chain, n)
    _check_size(len(_MAGIC) + _bytes(specs), max_file_mb)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as folder:
        local = Path(folder) / "local.pt"
        chain.save(state, local)
        p = torch.load(local, map_location="cpu", weights_only=True)
        meta = {k: v for k, v in p.items() if k not in fields and k not in specs}
        _check(all(type(p[k]) is list and len(p[k]) == n for k in fields))
        _validate_meta(chain, header, meta)
        _validate_tensors(p, specs, write_blocks)
        digest = hashlib.sha256(_line(header))
        target = Path(folder) / "export"
        with target.open("wb") as stream:
            stream.write(_MAGIC)
            stream.write(_line(dict(header, payload_sha256="0"*64)))

            def append(data):
                _check_size(stream.tell() + len(data), max_file_mb)
                digest.update(data)
                stream.write(data)

            append(_line(meta))
            seen = set()
            for row in zip(*(p[k] for k in fields)):
                _validate_row(chain, write_blocks, row, seen)
                append(_line(row))
            for name in specs:
                append(memoryview(p[name].contiguous().view(torch.uint8).reshape(-1).numpy()))
            stream.seek(len(_MAGIC))
            stream.write(_line(dict(header, payload_sha256=digest.hexdigest())))
        os.replace(target, path)
    return path


def _read(chain, stream, size, max_rows):
    _check(stream.read(len(_MAGIC)) == _MAGIC, "请上传本演示导出的记忆包。")
    header = _read_line(stream)
    _check(type(header) is dict)
    expected = header.pop("payload_sha256")
    n, blocks = header["row_count"], header["write_blocks"]
    target = _header(chain, n, blocks, max_rows)
    _check(_line(header) == _line(target), "记忆包的版本、方法、读出臂或检查点不匹配。")
    fields, specs = _schema(chain, n)
    _check(stream.tell() + _bytes(specs) <= size)
    digest = hashlib.sha256(_line(header))
    p = _read_line(stream, digest)
    _check(type(p) is dict)
    _validate_meta(chain, header, p)
    p.update({name: [] for name in fields})
    seen = set()
    for _ in range(n):
        row = _read_line(stream, digest)
        _check(type(row) is list and len(row) == len(fields))
        # Reject nested containers and oversized keys before accumulating rows.
        _validate_row(chain, blocks, row, seen)
        for name, value in zip(fields, row):
            p[name].append(value)
    _check(stream.tell() + _bytes(specs) == size)
    for name, (dtype, shape) in specs.items():
        buf = bytearray(math.prod(shape) * dtype.itemsize)
        _check(stream.readinto(buf) == len(buf))
        digest.update(buf)
        p[name] = torch.frombuffer(buf, dtype=dtype).reshape(shape) if n else torch.empty(0, dtype=dtype)
    _check(not stream.read(1) and digest.hexdigest() == expected, "记忆包 SHA-256 校验失败。")
    _validate_tensors(p, specs, blocks)
    # The upload never reaches the pickle parser. Reuse the native weights-only
    # loader on a fresh in-memory archive containing only validated local values.
    local = io.BytesIO()
    torch.save(p, local)
    del p, buf
    local.seek(0)
    cpu = copy.copy(chain)
    cpu.device = torch.device("cpu")
    return cpu.load(local), blocks


def load_memory(chain, path, *, max_file_mb=128, max_rows=50000):
    """Load a bounded package on CPU without trusting tensor metadata from the uploader."""
    try:
        file = Path(path)
        _check(not file.is_symlink() and file.is_file(), "请选择有效的记忆文件。")
        with file.open("rb") as stream:
            info = os.fstat(stream.fileno())
            _check(stat.S_ISREG(info.st_mode))
            _check_size(info.st_size, max_file_mb)
            return _read(chain, stream, info.st_size, max_rows)
    except ValueError as exc:
        if str(exc).isascii():
            raise ValueError("记忆包数据无效。") from exc
        raise
    except (OSError, TypeError, KeyError, OverflowError, RuntimeError, RecursionError) as exc:
        raise ValueError("无法读取记忆包，请确认文件完整且模型版本一致。") from exc
