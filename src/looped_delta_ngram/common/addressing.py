"""Exact normalized token-piece addressing and fixed document frequencies.

Rows are (order_index, bucket). Hash collisions choose the last distinct key
in a block and retain all events of that winning key, in token order. Reading
requires the stored full normalized key and prefers the longest match.
``read_rows`` always returns len(tokens) entries; positions before ``start``
are None. They may still supply context for keys at later positions.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Mapping

import numpy as np

from ..compat.priors import prior_contract_matches, vocabulary_identity, normalizer_identity

Key = tuple[str, ...]
Row = tuple[int, int]
NORMALIZATION = "token_surface_strip_leading_space_markers_ascii_lower"
FREQUENCY_SCHEMA = "full_normalized_key_df"


def _canonical(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class TokenNormalizer:
    def __init__(self, tokenizer=None, pieces: Mapping[int, str] | None = None):
        if tokenizer is None and pieces is None:
            raise ValueError("provide a tokenizer or explicit token pieces")
        self.tokenizer = tokenizer
        self._pieces = {} if pieces is None else {
            int(i): self.normalize_piece(piece) for i, piece in pieces.items()}
        if any(i < 0 for i in self._pieces):
            raise ValueError("token IDs must be nonnegative")

    @staticmethod
    def normalize_piece(piece: str) -> str:
        if not isinstance(piece, str):
            raise TypeError("token pieces must be strings")
        return piece.lstrip(" \u0120\u2581").translate(
            str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz"))

    def token(self, token_id: int) -> str:
        token_id = int(token_id)
        if token_id < 0:
            raise ValueError("token IDs must be nonnegative")
        if token_id not in self._pieces:
            if self.tokenizer is None:
                raise KeyError(token_id)
            piece = self.tokenizer.convert_ids_to_tokens(token_id)
            if piece is None:
                raise ValueError(f"unknown tokenizer ID {token_id}")
            self._pieces[token_id] = self.normalize_piece(piece)
        return self._pieces[token_id]

    def __call__(self, token_ids) -> Key:
        return tuple(self.token(i) for i in token_ids)

    def vocabulary_fingerprint(self) -> str:
        if self.tokenizer is None:
            entries = sorted(self._pieces.items())
        else:
            entries = sorted((int(i), self.normalize_piece(p))
                             for p, i in self.tokenizer.get_vocab().items())
        return hashlib.sha256(_canonical([NORMALIZATION, entries])).hexdigest()


@dataclass(frozen=True)
class WriteEvent:
    position: int
    order_index: int
    bucket: int
    key: Key

    @property
    def row(self) -> Row:
        return self.order_index, self.bucket


@dataclass(frozen=True)
class ResolvedWrites:
    events: tuple[WriteEvent, ...]
    winners: dict[Row, Key]
    dropped_events: int


class ExactAddressing:
    def __init__(self, normalizer: TokenNormalizer, buckets: int = 16384,
                 orders: tuple[int, ...] = (1, 2, 3)):
        if type(buckets) is not int or buckets < 1:
            raise ValueError("buckets must be a positive integer")
        if (not isinstance(orders, tuple) or not orders
                or any(type(n) is not int or n not in (1, 2, 3) for n in orders)
                or orders != tuple(sorted(set(orders)))):
            raise ValueError("orders must be an increasing subset of (1, 2, 3)")
        self.normalizer, self.buckets, self.orders = normalizer, buckets, orders

    def hash_key(self, key: Key) -> int:
        digest = hashlib.blake2b(_canonical(tuple(key)), digest_size=8).digest()
        return int.from_bytes(digest, "little") % self.buckets

    def events(self, token_ids) -> tuple[WriteEvent, ...]:
        pieces = self.normalizer(token_ids)
        return tuple(WriteEvent(p, i, self.hash_key(pieces[p + 1 - n:p + 1]),
                                pieces[p + 1 - n:p + 1])
                     for p in range(len(pieces)) for i, n in enumerate(self.orders)
                     if p + 1 >= n)

    def resolve_writes(self, token_ids) -> ResolvedWrites:
        events = self.events(token_ids)
        winners = {event.row: event.key for event in events}
        kept = tuple(event for event in events if event.key == winners[event.row])
        return ResolvedWrites(kept, winners, len(events) - len(kept))

    def read_rows(self, token_ids, row_keys: Mapping[Row, Key], start: int = 0):
        pieces = self.normalizer(token_ids)
        if type(start) is not int or not 0 <= start <= len(pieces):
            raise ValueError("start must be a token position in this context")
        result = [None] * len(pieces)
        for p in range(start, len(pieces)):
            for i, n in reversed(tuple(enumerate(self.orders))):
                if p + 1 < n:
                    continue
                key = pieces[p + 1 - n:p + 1]
                row = (i, self.hash_key(key))
                if row_keys.get(row) == key:
                    result[p] = row
                    break
        return tuple(result)

    @staticmethod
    def cap(key, frequencies, cap_max: float, frequency_scale: float) -> float:
        if any(not math.isfinite(v) or v <= 0 for v in (cap_max, frequency_scale)):
            raise ValueError("cap parameters must be finite and positive")
        p = frequencies.probability(key)
        if not math.isfinite(p) or not 0 < p <= 1:
            raise ValueError("frequency probability must be in (0, 1]")
        return min(cap_max, frequency_scale / p)


class DictKeyFrequency:
    """Small fixed DF table; missing keys use df=0 and add-one smoothing."""
    def __init__(self, documents: int, counts: Mapping[Key, int],
                 vocabulary_sha256: str | None = None):
        if type(documents) is not int or documents < 1:
            raise ValueError("documents must be a positive integer")
        self.documents = documents
        self.counts = {tuple(k): value for k, value in counts.items()}
        for key, value in self.counts.items():
            if (not 1 <= len(key) <= 3 or any(not isinstance(p, str) for p in key)
                    or type(value) is not int or not 0 <= value <= documents):
                raise ValueError("invalid normalized document frequency")
            if any(TokenNormalizer.normalize_piece(p) != p for p in key):
                raise ValueError("frequency pieces must already be normalized")
        self.vocabulary_sha256 = vocabulary_sha256

    @classmethod
    def from_documents(cls, normalizer: TokenNormalizer, documents):
        counts, number = Counter(), 0
        for ids in documents:
            pieces = normalizer(ids)
            counts.update({pieces[p + 1 - n:p + 1] for p in range(len(pieces))
                           for n in (1, 2, 3) if p + 1 >= n})
            number += 1
        return cls(number, counts, normalizer.vocabulary_fingerprint())

    def document_frequency(self, key) -> int:
        return self.counts.get(tuple(key), 0)

    def probability(self, key) -> float:
        return (self.document_frequency(key) + 1.0) / (self.documents + 1.0)


class MMapKeyFrequency:
    """Read the existing complete sorted-array frequency artifact independently.

    Loading verifies manifest and file hashes, the normalization/vocabulary,
    array geometry, sorted keys and DF bounds. Arrays remain read-only mmap;
    no historical implementation is imported and no giant key dict is built.
    """
    @classmethod
    def load(cls, manifest_path, normalizer: TokenNormalizer | None = None):
        path = Path(manifest_path).resolve()
        manifest = json.loads(path.read_text(encoding="utf-8"))
        content = dict(manifest)
        signature = content.pop("content_sha256", None)
        if signature != hashlib.sha256(_canonical(content)).hexdigest():
            raise ValueError("frequency manifest content hash differs")
        expected = {
            "schema": FREQUENCY_SCHEMA, "normalization": NORMALIZATION,
            "smoothing": "(df+1)/(N+1)", "segment_length": 128,
            "complete_orders": [1, 2, 3], "tracked_keys": None,
            "encoding": "fixed_radix_normalized_piece_ids_separate_order",
            "df_definition": "once_per_nonoverlapping_128_token_pool_segment",
        }
        if not prior_contract_matches(manifest, expected):
            raise ValueError("frequency contract differs")
        documents = manifest.get("documents")
        if type(documents) is not int or not 1 <= documents <= np.iinfo(np.uint32).max:
            raise ValueError("invalid document count")
        pool = manifest.get("pool", {})
        if (pool.get("documents") != documents or pool.get("shape") != [documents, 128]
                or pool.get("segment_length") != 128 or pool.get("dtype") != "int32"
                or not pool.get("sha256") or not pool.get("manifest_sha256")):
            raise ValueError("frequency pool identity differs")

        def bound(record):
            name = record.get("file")
            if (not isinstance(name, str) or not name or Path(name).name != name
                    or name in (".", "..") or "/" in name or "\\" in name):
                raise ValueError("frequency array paths must be local filenames")
            target = path.parent / name
            if (not target.is_file() or target.stat().st_size != record.get("bytes")
                    or _sha256(target) != record.get("sha256")):
                raise ValueError("frequency file identity differs: " + name)
            return target

        piece_record = manifest["normalized_pieces"]
        pieces = json.loads(bound(piece_record).read_text(encoding="utf-8"))
        if (not isinstance(pieces, list) or not pieces
                or any(not isinstance(p, str) or TokenNormalizer.normalize_piece(p) != p for p in pieces)
                or any(a >= b for a, b in zip(pieces, pieces[1:]))
                or piece_record.get("count") != len(pieces)
                or piece_record.get("content_sha256") != hashlib.sha256(_canonical(pieces)).hexdigest()
                or manifest.get("radix") != len(pieces) or len(pieces) ** 3 > 2**64):
            raise ValueError("invalid normalized alphabet")
        mapping_record = manifest["token_id_to_piece_id"]
        mapping = np.load(bound(mapping_record), allow_pickle=False, mmap_mode="r")
        if (mapping_record.get("dtype") != "int32" or mapping.dtype != np.dtype("int32")
                or mapping.ndim != 1 or not len(mapping)
                or np.any(mapping < -1) or np.any(mapping >= len(pieces))):
            raise ValueError("invalid token-to-piece map")
        valid = np.flatnonzero(mapping >= 0)
        vocabulary = vocabulary_identity(manifest, [(int(i), pieces[int(mapping[i])]) for i in valid])
        tokenizer = manifest.get("tokenizer", {})
        if (vocabulary != manifest.get("vocabulary_sha256")
                or tokenizer.get("vocabulary_sha256") != vocabulary or not tokenizer.get("sha256")
                or len(np.unique(mapping[valid])) != len(pieces)
                or (normalizer is not None and normalizer_identity(manifest, normalizer) != vocabulary)):
            raise ValueError("tokenizer vocabulary identity differs")
        if set(manifest["orders"]) != {"1", "2", "3"}:
            raise ValueError("all three frequency orders are required")
        tables = {}
        for order in (1, 2, 3):
            record = manifest["orders"][str(order)]
            keys = np.load(bound(record["keys"]), allow_pickle=False, mmap_mode="r")
            dfs = np.load(bound(record["df"]), allow_pickle=False, mmap_mode="r")
            if (record["keys"].get("dtype") != "uint64" or keys.dtype != np.dtype("uint64")
                    or record["df"].get("dtype") != "uint32" or dfs.dtype != np.dtype("uint32")
                    or keys.ndim != 1 or dfs.ndim != 1 or len(keys) != len(dfs)
                    or record.get("entries") != len(keys)):
                raise ValueError("invalid frequency array geometry")
            for start in range(0, len(keys), 1_000_000):
                stop = min(start + 1_000_000, len(keys))
                segment = keys[max(0, start - 1):stop]
                if (np.any(segment[1:] <= segment[:-1])
                        or (len(segment) and int(segment[-1]) >= len(pieces)**order)
                        or np.any(dfs[start:stop] < 1) or np.any(dfs[start:stop] > documents)):
                    raise ValueError("invalid sorted frequency keys/counts")
            tables[order] = keys, dfs
        if manifest.get("total_keys") != sum(len(k) for k, _ in tables.values()):
            raise ValueError("frequency total count differs")
        result = cls()
        result.documents, result.manifest = documents, manifest
        result.manifest_path, result.source_sha256 = path, _sha256(path)
        result.vocabulary_sha256, result.normalized_pieces = vocabulary, pieces
        result.piece_to_id = {p: i for i, p in enumerate(pieces)}
        result.radix, result.tables = len(pieces), tables
        result.token_id_to_piece_id = mapping
        return result

    def document_frequency(self, key) -> int:
        key = tuple(key)
        if not 1 <= len(key) <= 3:
            raise ValueError("frequency lookup requires one to three pieces")
        code = 0
        for piece in key:
            digit = self.piece_to_id.get(piece)
            if digit is None:
                return 0
            code = code * self.radix + digit
        keys, dfs = self.tables[len(key)]
        position = int(np.searchsorted(keys, np.uint64(code)))
        return int(dfs[position]) if position < len(keys) and int(keys[position]) == code else 0

    def probability(self, key) -> float:
        return (self.document_frequency(key) + 1.0) / (self.documents + 1.0)
