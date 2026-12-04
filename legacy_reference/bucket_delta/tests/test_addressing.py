import hashlib
import json

import numpy as np
import pytest

from bucket_delta.addressing import (DictKeyFrequency, ExactAddressing,
    FREQUENCY_SCHEMA, MMapKeyFrequency, NORMALIZATION, TokenNormalizer)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def test_normalization_preserves_token_boundaries_and_non_ascii():
    norm = TokenNormalizer(pieces={0: "\u0120MARY", 1: "\u2581Home", 2: "  ", 3: "\u00c9"})
    assert norm([0, 1, 2, 3]) == ("mary", "home", "", "\u00c9")
    assert norm.vocabulary_fingerprint() == hashlib.sha256(canonical(
        [NORMALIZATION, [(0, "mary"), (1, "home"), (2, ""), (3, "\u00c9")]])).hexdigest()


def test_last_key_winner_retains_all_its_events_in_order():
    norm = TokenNormalizer(pieces={0: "A", 1: "B"})
    address = ExactAddressing(norm, buckets=1)
    resolved = address.resolve_writes([0, 1, 0])
    assert resolved.winners == {(0, 0): ("a",), (1, 0): ("b", "a"), (2, 0): ("a", "b", "a")}
    assert [(e.position, e.order_index) for e in resolved.events] == [(0, 0), (2, 0), (2, 1), (2, 2)]
    assert resolved.dropped_events == 2


def test_read_longest_checked_key_and_start_keeps_context():
    norm = TokenNormalizer(pieces={0: "A", 1: "B"})
    address = ExactAddressing(norm, buckets=1)
    keys = {(0, 0): ("a",), (1, 0): ("b", "a"), (2, 0): ("x", "y", "z")}
    assert address.read_rows([0, 1, 0], keys) == ((0, 0), None, (1, 0))
    assert address.read_rows([0, 1, 0], keys, start=2) == (None, None, (1, 0))
    key = ("a", "b")
    raw = json.dumps(key, ensure_ascii=False, separators=(",", ":")).encode()
    assert ExactAddressing(norm, 16384).hash_key(key) == int.from_bytes(
        hashlib.blake2b(raw, digest_size=8).digest(), "little") % 16384


def test_frequency_is_once_per_document_with_missing_add_one():
    norm = TokenNormalizer(pieces={0: "a", 1: "b"})
    frequency = DictKeyFrequency.from_documents(norm, [[0, 0, 0], [0, 1]])
    assert frequency.document_frequency(("a",)) == 2
    assert frequency.probability(("a",)) == 1
    assert frequency.probability(("missing",)) == 1 / 3
    assert ExactAddressing.cap(("a",), frequency, 32., .01) == .01
    assert ExactAddressing.cap(("x",), frequency, .02, .01) == .02


def make_manifest(root):
    root.mkdir(exist_ok=True)
    norm = TokenNormalizer(pieces={0: "a", 1: "b"})
    def record(name, data, dtype=None):
        path = root / name
        if dtype:
            np.save(path, np.asarray(data, dtype=dtype))
        else:
            path.write_bytes(canonical(data))
        result = {"file": name, "bytes": path.stat().st_size,
                  "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        if dtype:
            result["dtype"] = dtype
        return result
    pieces = record("pieces.json", ["a", "b"])
    pieces.update(count=2, content_sha256=hashlib.sha256(canonical(["a", "b"])).hexdigest())
    orders = {}
    for order, keys, dfs in ((1, [0, 1], [2, 1]), (2, [1], [1]), (3, [], [])):
        orders[str(order)] = {"keys": record(f"keys{order}.npy", keys, "uint64"),
            "df": record(f"df{order}.npy", dfs, "uint32"), "entries": len(keys)}
    m = dict(schema=FREQUENCY_SCHEMA, normalization=NORMALIZATION, smoothing="(df+1)/(N+1)",
        segment_length=128, complete_orders=[1, 2, 3], tracked_keys=None,
        encoding="fixed_radix_normalized_piece_ids_separate_order",
        df_definition="once_per_nonoverlapping_128_token_pool_segment", documents=2,
        pool=dict(documents=2, shape=[2, 128], segment_length=128, dtype="int32", sha256="pool", manifest_sha256="manifest"),
        tokenizer=dict(sha256="tokenizer", vocabulary_sha256=norm.vocabulary_fingerprint()),
        vocabulary_sha256=norm.vocabulary_fingerprint(), normalized_pieces=pieces, radix=2,
        token_id_to_piece_id=record("tokenmap.npy", [0, 1], "int32"), orders=orders, total_keys=3)
    m["content_sha256"] = hashlib.sha256(canonical(m)).hexdigest()
    path = root / "manifest.json"
    path.write_bytes(canonical(m))
    return path, norm


def test_mmap_format_matches_dict_and_rejects_file_tampering(tmp_path):
    path, norm = make_manifest(tmp_path)
    frequency = MMapKeyFrequency.load(path, norm)
    expected = DictKeyFrequency(2, {("a",): 2, ("b",): 1, ("a", "b"): 1})
    for key in (("a",), ("b",), ("a", "b"), ("a", "a", "a"), ("missing",)):
        assert frequency.probability(key) == expected.probability(key)
    assert isinstance(frequency.tables[1][0], np.memmap)
    assert not frequency.tables[1][0].flags.writeable
    with pytest.raises(ValueError, match="vocabulary"):
        MMapKeyFrequency.load(path, TokenNormalizer(pieces={0: "different"}))
    with (tmp_path / "keys1.npy").open("ab") as stream:
        stream.write(b"tamper")
    with pytest.raises(ValueError, match="identity"):
        MMapKeyFrequency.load(path)


def test_mmap_rejects_resigned_bad_contract(tmp_path):
    path, _ = make_manifest(tmp_path)
    m = json.loads(path.read_text())
    m["normalization"] = "wrong"
    m.pop("content_sha256")
    m["content_sha256"] = hashlib.sha256(canonical(m)).hexdigest()
    path.write_bytes(canonical(m))
    with pytest.raises(ValueError, match="contract"):
        MMapKeyFrequency.load(path)
