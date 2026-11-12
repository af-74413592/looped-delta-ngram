"""Complete 1--3-token document frequencies in sorted, memory-mapped arrays.

The fixed-radix encoding is injective within each order. No probabilistic
hashing, target-key filter, training-world inventory, or zero-count dictionary
is involved. A missing key has df=0 under the original add-one formula.
"""
from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from looped_delta_ngram.memory.v4 import NORMALIZATION, TokenNormalizer

SCHEMA = "v7_full_normalized_key_df_v1"
SMOOTHING = "(df+1)/(N+1)"


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def file_sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            result.update(block)
    return result.hexdigest()


def file_record(path, *, dtype=None):
    path = Path(path)
    result = {"file": path.name, "sha256": file_sha(path), "bytes": path.stat().st_size}
    if dtype is not None:
        result["dtype"] = dtype
    return result


def write_manifest(path, payload):
    payload = dict(payload)
    payload.pop("content_sha256", None)
    payload["content_sha256"] = digest(payload)
    Path(path).write_text(canonical(payload) + "\n", encoding="utf-8")


def _bound_file(root, record):
    if not isinstance(record, dict):
        raise ValueError("invalid full frequency file record")
    name = record.get("file")
    if not isinstance(name, str) or not name or Path(name).name != name or name in (".", ".."):
        raise ValueError("full frequency paths must be local filenames")
    path = root / name
    if not path.is_file() or path.stat().st_size != record.get("bytes") or file_sha(path) != record.get("sha256"):
        raise ValueError("full frequency file hash/size differs: " + name)
    return path


class _Counts(Mapping):
    """Observed keys only; iteration decodes lazily, never materializes a dict."""
    def __init__(self, owner):
        self.owner = owner

    def __len__(self):
        return sum(len(keys) for keys, _ in self.owner.tables.values())

    def __getitem__(self, key):
        count = self.owner.document_frequency(key)
        if count == 0:
            raise KeyError(tuple(key))
        return count

    def get(self, key, default=None):
        count = self.owner.document_frequency(key)
        return count if count else default

    def __iter__(self):
        for order in (1, 2, 3):
            for code in self.owner.tables[order][0]:
                yield self.owner.decode(order, int(code))


class FullKeyFrequency:
    normalization = NORMALIZATION
    segment_length = 128
    tracked_keys = None

    def __init__(self):
        raise TypeError("use FullKeyFrequency.load(manifest_path, normalizer=None)")

    @classmethod
    def load(cls, manifest_path, normalizer=None):
        path = Path(manifest_path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        content = dict(payload)
        expected = content.pop("content_sha256", None)
        if expected != digest(content):
            raise ValueError("full frequency manifest content hash differs")
        if (payload.get("schema") != SCHEMA or payload.get("normalization") != NORMALIZATION
                or payload.get("smoothing") != SMOOTHING or payload.get("segment_length") != 128
                or payload.get("complete_orders") != [1, 2, 3]
                or payload.get("tracked_keys") is not None
                or payload.get("encoding") != "fixed_radix_normalized_piece_ids_separate_order"
                or payload.get("df_definition") != "once_per_nonoverlapping_128_token_pool_segment"):
            raise ValueError("invalid complete frequency contract")
        documents = payload.get("documents")
        if type(documents) is not int or not 1 <= documents <= np.iinfo(np.uint32).max:
            raise ValueError("invalid complete frequency document count")
        pool = payload.get("pool", {})
        if (pool.get("documents") != documents or pool.get("segment_length") != 128
                or pool.get("shape") != [documents, 128] or pool.get("dtype") != "int32"
                or not pool.get("sha256") or not pool.get("manifest_sha256")):
            raise ValueError("complete frequency pool identity differs")
        tokenizer = payload.get("tokenizer", {})
        if not tokenizer.get("sha256") or tokenizer.get("vocabulary_sha256") != payload.get("vocabulary_sha256"):
            raise ValueError("complete frequency tokenizer identity differs")
        pieces = json.loads(_bound_file(path.parent, payload["normalized_pieces"]).read_text(encoding="utf-8"))
        if (not isinstance(pieces, list) or not pieces or any(not isinstance(s, str) for s in pieces)
                or any(a >= b for a, b in zip(pieces, pieces[1:]))
                or any(TokenNormalizer.normalize_piece(s) != s for s in pieces)
                or payload["normalized_pieces"].get("count") != len(pieces)
                or payload["normalized_pieces"].get("content_sha256") != digest(pieces)
                or payload.get("radix") != len(pieces) or len(pieces) ** 3 > 2 ** 64):
            raise ValueError("invalid ordered normalized-piece alphabet")
        token_record = payload["token_id_to_piece_id"]
        token_map = np.load(_bound_file(path.parent, token_record), mmap_mode="r", allow_pickle=False)
        if (token_record.get("dtype") != "int32" or token_map.dtype != np.dtype("int32")
                or token_map.ndim != 1 or not len(token_map)
                or np.any(token_map < -1) or np.any(token_map >= len(pieces))):
            raise ValueError("invalid tokenizer-to-normalized-piece map")
        valid_ids = np.flatnonzero(token_map >= 0)
        fingerprint = hashlib.sha256(json.dumps([NORMALIZATION,
            [(int(i), pieces[int(token_map[i])]) for i in valid_ids]], ensure_ascii=False,
            separators=(",", ":")).encode("utf-8")).hexdigest()
        if (fingerprint != payload["vocabulary_sha256"]
                or (normalizer is not None and fingerprint != normalizer.vocabulary_fingerprint())
                or len(np.unique(token_map[valid_ids])) != len(pieces)):
            raise ValueError("complete frequency tokenizer vocabulary differs")
        tables = {}
        if set(payload["orders"]) != {"1", "2", "3"}:
            raise ValueError("complete frequency must contain all three orders")
        for order in (1, 2, 3):
            record = payload["orders"][str(order)]
            keys = np.load(_bound_file(path.parent, record["keys"]), mmap_mode="r", allow_pickle=False)
            counts = np.load(_bound_file(path.parent, record["df"]), mmap_mode="r", allow_pickle=False)
            if (record["keys"].get("dtype") != "uint64" or keys.dtype != np.dtype("uint64")
                    or record["df"].get("dtype") != "uint32" or counts.dtype != np.dtype("uint32")
                    or keys.ndim != 1 or counts.ndim != 1 or len(keys) != len(counts)
                    or record.get("entries") != len(keys)):
                raise ValueError("complete frequency array shape/dtype differs")
            for start in range(0, len(keys), 1_000_000):
                stop = min(start + 1_000_000, len(keys))
                selected = keys[max(0, start - 1):stop]
                if (np.any(selected[1:] <= selected[:-1])
                        or (len(selected) and int(selected[-1]) >= len(pieces) ** order)
                        or np.any(counts[start:stop] < 1) or np.any(counts[start:stop] > documents)):
                    raise ValueError("complete frequency keys/counts are invalid or unsorted")
            tables[order] = (keys, counts)
        if payload.get("total_keys") != sum(len(keys) for keys, _ in tables.values()):
            raise ValueError("complete frequency total-key count differs")
        check = payload.get("old_frequency_check")
        if check is not None:
            check = dict(check)
            audit = json.loads(_bound_file(path.parent, check.pop("audit_file")).read_text(encoding="utf-8"))
            if check != audit:
                raise ValueError("old frequency comparison receipt differs")
        result = object.__new__(cls)
        result.manifest = payload
        result.manifest_path = path.resolve()
        result.source_sha256 = file_sha(path)
        result.documents = documents
        result.vocabulary_sha256 = fingerprint
        result.normalized_pieces = pieces
        result.piece_to_id = {piece: index for index, piece in enumerate(pieces)}
        result.radix = len(pieces)
        result.token_id_to_piece_id = token_map
        result.tables = tables
        result.counts = _Counts(result)
        return result

    def encode(self, key):
        key = tuple(key)
        if not 1 <= len(key) <= 3 or any(not isinstance(piece, str) for piece in key):
            raise ValueError("frequency keys must contain one to three normalized pieces")
        code = 0
        for piece in key:
            digit = self.piece_to_id.get(piece)
            if digit is None:
                return len(key), None
            code = code * self.radix + digit
        return len(key), code

    def decode(self, order, code):
        pieces = []
        for _ in range(order):
            code, digit = divmod(code, self.radix)
            pieces.append(self.normalized_pieces[digit])
        return tuple(reversed(pieces))

    def lookup_codes(self, order, codes):
        """Vector lookup for streaming comparison; invalid/unknown codes use 0 df."""
        codes = np.asarray(codes, dtype=np.uint64)
        keys, counts = self.tables[order]
        result = np.zeros(codes.shape, dtype=np.uint32)
        if not len(keys):
            return result
        indices = np.searchsorted(keys, codes)
        clipped = np.minimum(indices, len(keys) - 1)
        found = (indices < len(keys)) & (keys[clipped] == codes)
        result[found] = counts[clipped[found]]
        return result

    def document_frequency(self, key):
        order, code = self.encode(key)
        if code is None:
            return 0
        keys, counts = self.tables[order]
        index = int(np.searchsorted(keys, np.uint64(code)))
        return int(counts[index]) if index < len(keys) and int(keys[index]) == code else 0

    def probability(self, key):
        return (self.document_frequency(key) + 1.) / (self.documents + 1.)

    def status(self, key):
        return "observed" if self.document_frequency(key) else "tracked_zero"
