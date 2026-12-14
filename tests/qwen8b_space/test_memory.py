from copy import copy
import hashlib
import json
import struct

import pytest
import torch

from looped_delta_ngram.qwen8b.webui import memory


def test_portable_memory(chain, tmp_path):
    path = tmp_path / "demo.mem.pt"
    state = chain.empty()
    for index in range(3):
        memory.save_memory(chain, state, path, write_blocks=index)
        cpu = copy(chain)
        cpu.device = torch.device("cuda")
        restored, blocks = memory.load_memory(cpu, path)
        assert blocks == index and chain.save(restored) == chain.save(state)
        state = chain.write(state, "Mary is in Rome.")
        continued = chain.write(restored, "Mary is in Rome.")
        assert chain.save(continued) == chain.save(state)


@pytest.fixture
def package(chain, tmp_path):
    path = tmp_path / "sample.mem.pt"
    state = chain.write(chain.empty(), "Mary is in London.")
    memory.save_memory(chain, state, path, write_blocks=1)
    return path, state


def test_invalid_upload(chain, package):
    path, state = package
    size = path.stat().st_size
    memory.check_capacity(chain, state, 1, max_rows=50000, max_file_mb=size / 1024**2)
    with pytest.raises(ValueError, match="容量"):
        memory.check_capacity(chain, state, 1, max_rows=50000, max_file_mb=(size - 1) / 1024**2)
    for field, value in [("method", "other"), ("arm", "X"), ("checkpoint_sha256", "f"*64)]:
        other = copy(chain)
        setattr(other, field, value)
        with pytest.raises(ValueError):
            memory.load_memory(other, path)
    for kw in (dict(max_file_mb=.00001), dict(max_rows=0)):
        with pytest.raises(ValueError):
            memory.load_memory(chain, path, **kw)
        with pytest.raises(ValueError):
            memory.save_memory(chain, state, path, write_blocks=1, **kw)
    raw = path.read_bytes()
    path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    with pytest.raises(ValueError, match="SHA-256"):
        memory.load_memory(chain, path)
    torch.save({"unknown": torch.zeros(1)}, path)
    with pytest.raises(ValueError):
        memory.load_memory(chain, path)


@pytest.mark.parametrize("piece", ["\x01" * 512, "中" * 342], ids=["escaped-line", "utf8-piece"])
def test_capacity_rejects_unexportable_keys(chain, tmp_path, monkeypatch, piece):
    # Three individually valid control-character pieces grow past 8192 bytes
    # when JSON-escaped. The CJK piece alone exceeds the 1024-byte key limit.
    mem = chain.runner.memory
    normalizer = mem.normalizer if chain.method == "mean_slot" else mem.addressing.normalizer
    monkeypatch.setitem(normalizer._pieces, ord("x"), piece)
    state = chain.write(chain.empty(), "xxx")
    with pytest.raises(ValueError):
        memory.save_memory(chain, state, tmp_path / "invalid.mem.pt", write_blocks=1)
    with pytest.raises(ValueError):
        memory.check_capacity(chain, state, 1, max_rows=50000, max_file_mb=128)


def test_line_limit_matches_import_and_export(chain, package, monkeypatch):
    path, state = package
    blob = path.read_bytes()
    n = json.loads(blob.split(b"\n", 2)[1])["row_count"]
    # Header, metadata and row lengths include their newline.
    longest = max(len(x) + 1 for x in blob.split(b"\n", n + 3)[1:-1])
    limits = dict(max_rows=50000, max_file_mb=len(blob) / 1024**2)
    monkeypatch.setattr(memory, "_LINE_LIMIT", longest)
    memory.check_capacity(chain, state, 1, **limits)
    memory.save_memory(chain, state, path, write_blocks=1, **limits)
    restored, _ = memory.load_memory(chain, path, **limits)
    assert chain.save(restored) == chain.save(state)
    monkeypatch.setattr(memory, "_LINE_LIMIT", longest - 1)
    with pytest.raises(ValueError):
        memory.check_capacity(chain, state, 1, **limits)
    with pytest.raises(ValueError):
        memory.save_memory(chain, state, path, write_blocks=1, **limits)
    with pytest.raises(ValueError):
        memory.load_memory(chain, path, **limits)
    assert path.read_bytes() == blob


def _encode(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n").encode()


def _unpack(path):
    magic, header, payload = path.read_bytes().split(b"\n", 2)
    assert magic == b"QWEN8B-MEMORY"
    header = json.loads(header)
    pieces = payload.split(b"\n", header["row_count"] + 1)
    expected = header.pop("payload_sha256")
    assert expected == hashlib.sha256(_encode(header) + payload).hexdigest()
    return header, [json.loads(part) for part in pieces[:-1]], pieces[-1]


def _repack(path, header, records, tensors):
    # Treat the uploader as able to recompute a perfectly valid checksum.
    payload = b"".join(map(_encode, records)) + tensors
    sha = hashlib.sha256(_encode(header) + payload).hexdigest()
    path.write_bytes(b"QWEN8B-MEMORY\n" + _encode(dict(header, payload_sha256=sha)) + payload)


def test_rehashed_tensor_attacks(chain, package, monkeypatch):
    path, _ = package
    header, records, data = _unpack(path)
    monkeypatch.setattr(torch, "load", lambda *a, **kw: pytest.fail("Unvalidated data reached torch.load"))
    for value in (float("nan"), float("inf"), float("-inf")):
        _repack(path, header, records, struct.pack("<f", value) + data[4:])
        with pytest.raises(ValueError, match="NaN"):
            memory.load_memory(chain, path)
    for wrong_size in (data[:-4], data + bytes(4)):
        _repack(path, header, records, wrong_size)
        with pytest.raises(ValueError):
            memory.load_memory(chain, path)


def test_rehashed_metadata_attacks(chain, package, monkeypatch):
    path, _ = package
    header, records, data = _unpack(path)
    monkeypatch.setattr(torch, "load", lambda *a, **kw: pytest.fail("Unvalidated data reached torch.load"))
    for field, value in [
        ("row_count", 10**100), ("row_count", False), ("write_blocks", -1), ("write_blocks", 2),
        ("format_version", True), ("arm", "X"), ("method", "unknown"), ("checkpoint_sha256", "f" * 64),
    ]:
        _repack(path, {**header, field: value}, records, data)
        with pytest.raises(ValueError):
            memory.load_memory(chain, path)
    first = records[1]
    for row in (
        records[2], [[0, -1], *first[1:]], [first[0], ["x" * 1025], *first[2:]],
        [*first[:2], 0, *first[3:]], [*first[:3], -1, *first[4:]], [[], [], [], []],
    ):
        _repack(path, header, [records[0], row, *records[2:]], data)
        with pytest.raises(ValueError):
            memory.load_memory(chain, path)
    for raw in (b"", b"QWEN8B-MEMORY\n" + bytes(8193), b"QWEN8B-MEMORY\n" + b"[" * 1200 + b"\n"):
        path.write_bytes(raw)
        with pytest.raises(ValueError):
            memory.load_memory(chain, path)


def test_cpu_only_weights_only(chain, tmp_path, monkeypatch):
    path = tmp_path / "multiblock.mem.pt"
    document = "First row. " * 24
    state = chain.write(chain.empty(), document)
    blocks = len(chain.source_chunks(document))
    assert blocks > 1
    load = torch.load
    calls = []

    def checked_load(source, **kwargs):
        assert kwargs == {"weights_only": True, "map_location": "cpu"}
        assert source != path
        calls.append(type(source))
        return load(source, **kwargs)

    monkeypatch.setattr(torch, "load", checked_load)
    memory.save_memory(chain, state, path, write_blocks=blocks)
    restored, count = memory.load_memory(chain, path)
    assert len(calls) == 2 and count == blocks
    assert chain.save(restored) == chain.save(state)
