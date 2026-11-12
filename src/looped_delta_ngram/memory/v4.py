"""V4 verified suffix memory with bounded targets and the released M1 writer.

This module is deliberately separate from the historical two-head runtime.
The table has one physical bucket per order, stores the full normalized key,
and injects only the longest verified suffix. Hash collisions replace a key;
they never mix differently keyed contents into a subsequently verified row.
Within a block the last encountered key wins a colliding bucket, and all
events for that winning key use the same pre-block value and are averaged.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
from typing import Iterable, Mapping

import torch
from torch import Tensor, nn

from .state import MemoryState, Row
from .writers import RowWriter


Key = tuple[str, ...]
NORMALIZATION = "token_surface_strip_leading_space_markers_ascii_lower_v2"


class TokenNormalizer:
    """Normalize individual tokenizer pieces without merging word boundaries.

    Qwen uses the byte-BPE leading-space marker U+0120; U+2581 supports the
    analogous SentencePiece marker. Only ASCII A-Z are lowercased for the
    current English level-1 data. All non-ASCII byte-alphabet symbols, including
    newline and partial UTF-8 pieces, are retained; Unicode str.lower() on raw
    byte-BPE pieces would silently conflate different byte values. This is not
    a Unicode word-level casefold. A token
    consisting only of spaces becomes an empty *piece*, not a removed token.
    Consequently key lengths still mean exactly one, two or three tokens.
    """

    def __init__(self, tokenizer=None, *, pieces: Mapping[int, str] | None = None):
        if tokenizer is None and pieces is None:
            raise ValueError("provide a tokenizer or an explicit token-piece map")
        self.tokenizer = tokenizer
        self._cache = {} if pieces is None else {
            int(k): self.normalize_piece(v) for k, v in pieces.items()
        }

    @staticmethod
    def normalize_piece(piece: str) -> str:
        if not isinstance(piece, str):
            raise TypeError("token surface must be a string")
        stripped = piece.lstrip(" \u0120\u2581")
        return stripped.translate(str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ",
                                               "abcdefghijklmnopqrstuvwxyz"))

    def token(self, token_id: int) -> str:
        token_id = int(token_id)
        if token_id < 0:
            raise ValueError("token IDs must be nonnegative")
        if token_id not in self._cache:
            if self.tokenizer is None:
                raise KeyError(f"unknown token ID: {token_id}")
            piece = self.tokenizer.convert_ids_to_tokens(token_id)
            if piece is None:
                raise ValueError(f"tokenizer has no piece for ID {token_id}")
            self._cache[token_id] = self.normalize_piece(piece)
        return self._cache[token_id]

    def __call__(self, token_ids: Iterable[int]) -> tuple[str, ...]:
        return tuple(self.token(i) for i in token_ids)

    def vocabulary_fingerprint(self) -> str:
        if self.tokenizer is not None:
            vocab = self.tokenizer.get_vocab()
            pieces = sorted((int(i), self.normalize_piece(p)) for p, i in vocab.items())
        else:
            pieces = sorted(self._cache.items())
        raw = json.dumps([NORMALIZATION, pieces], ensure_ascii=False,
                         separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()


@dataclass
class KeyFrequency:
    """Document frequency of normalized ngrams, with add-one smoothing.

    Documents must be the same fixed-length text segments used by the corpus
    manifest (128 tokens for the v4 experiment). Every key counts at most once
    per segment. Unseen keys use p=1/(N+1); observed keys use (df+1)/(N+1).
    Optional target-key filtering reduces storage without changing their df.
    """

    documents: int
    counts: dict[Key, int]
    normalization: str = NORMALIZATION
    vocabulary_sha256: str | None = None
    segment_length: int | None = None
    tracked_keys: set[Key] | None = None

    def __post_init__(self):
        if self.documents < 1:
            raise ValueError("frequency statistics require at least one segment")
        if self.normalization != NORMALIZATION:
            raise ValueError("frequency key normalization differs from v4")
        if any(not 1 <= len(k) <= 3 or not 0 <= v <= self.documents
               for k, v in self.counts.items()):
            raise ValueError("invalid ngram document frequency")

    @classmethod
    def from_documents(cls, normalizer: TokenNormalizer, documents: Iterable[Iterable[int]],
                       *, target_keys: Iterable[Key] | None = None,
                       segment_length: int | None = None) -> KeyFrequency:
        wanted = None if target_keys is None else set(target_keys)
        counts: Counter = Counter()
        total = 0
        for token_ids in documents:
            pieces = normalizer(token_ids)
            if segment_length is not None and len(pieces) != segment_length:
                raise ValueError("frequency segment length differs from its contract")
            unique = {pieces[pos + 1 - order:pos + 1]
                      for pos in range(len(pieces)) for order in (1, 2, 3)
                      if pos + 1 >= order}
            counts.update(unique if wanted is None else unique & wanted)
            total += 1
        return cls(total, dict(counts), vocabulary_sha256=normalizer.vocabulary_fingerprint(),
                   segment_length=segment_length, tracked_keys=wanted)

    def probability(self, key: Key) -> float:
        if self.tracked_keys is not None and tuple(key) not in self.tracked_keys:
            raise KeyError("key was not counted in this filtered frequency table")
        return (self.counts.get(tuple(key), 0) + 1.0) / (self.documents + 1.0)

    def save(self, path: str | Path) -> None:
        payload = {"schema": "v4_normalized_key_df_v1", "documents": self.documents,
                   "normalization": self.normalization,
                   "vocabulary_sha256": self.vocabulary_sha256,
                   "segment_length": self.segment_length,
                   "tracked_keys": None if self.tracked_keys is None else [list(k) for k in sorted(self.tracked_keys)],
                   "smoothing": "(df+1)/(N+1)",
                   "counts": [[list(k), v] for k, v in sorted(self.counts.items())]}
        Path(path).write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path, normalizer: TokenNormalizer | None = None) -> KeyFrequency:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if (payload.get("schema") != "v4_normalized_key_df_v1"
                or payload.get("smoothing") != "(df+1)/(N+1)"):
            raise ValueError("unsupported v4 frequency format")
        result = cls(documents=payload["documents"],
                     counts={tuple(k): v for k, v in payload["counts"]},
                     normalization=payload["normalization"],
                     vocabulary_sha256=payload.get("vocabulary_sha256"),
                     segment_length=payload.get("segment_length"),
                     tracked_keys=None if payload.get("tracked_keys") is None else
                         {tuple(k) for k in payload["tracked_keys"]})
        if (normalizer is not None and result.vocabulary_sha256 is not None
                and normalizer.vocabulary_fingerprint() != result.vocabulary_sha256):
            raise ValueError("frequency tokenizer vocabulary differs from the runtime")
        return result


@dataclass(frozen=True)
class V4Config:
    hidden_size: int = 1024
    row_dim: int = 1024
    buckets: int = 16384
    writer_width: int = 128
    head_dim: int = 32
    right_window: int = 4
    c_max: float = 32.0
    epsilon: float = 0.01
    idf_enabled: bool = True
    num_heads: int = field(default=3, init=False)
    delta_cap: None = field(default=None, init=False)
    update_mode: str = field(default="legacy_mean", init=False)

    def __post_init__(self):
        for name in ("hidden_size", "row_dim", "buckets", "writer_width", "head_dim"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.right_window < 0:
            raise ValueError("right_window must be nonnegative")
        for name in ("c_max", "epsilon"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")


@dataclass
class V4State(MemoryState):
    row_keys: dict[Row, Key] = field(default_factory=dict)
    row_caps: dict[Row, float] = field(default_factory=dict)
    collision_replacements: int = 0
    collision_dropped_events: int = 0
    cap_observations: list[tuple[Tensor, Tensor]] = field(default_factory=list)

    def fork(self) -> V4State:
        return V4State(owner=self.owner, delta=dict(self.delta), counts=dict(self.counts),
                       commits=dict(self.commits), events=dict(self.events),
                       beta_values={k: list(v) for k, v in self.beta_values.items()},
                       row_keys=dict(self.row_keys), row_caps=dict(self.row_caps),
                       collision_replacements=self.collision_replacements,
                       collision_dropped_events=self.collision_dropped_events,
                       cap_observations=list(self.cap_observations))

    def detach(self) -> V4State:
        result = self.fork()
        result.delta = {row: value.detach() for row, value in self.delta.items()}
        return result

    def metadata(self) -> dict:
        result = super().metadata()
        if self.cap_observations:
            norms = torch.cat([n.reshape(-1) for n, _ in self.cap_observations])
            caps = torch.cat([c.reshape(-1) for _, c in self.cap_observations])
            above = float((norms > caps).float().mean())
            count = norms.numel()
        else:
            above, count = 0.0, 0
        by_order = {}
        for order in (1, 2, 3):
            rows = [row for row in self.delta if row[0] == order - 1]
            if rows:
                norms = torch.stack([self.delta[r].detach().float().norm() for r in rows])
                caps = norms.new_tensor([self.row_caps[r] for r in rows])
                by_order[str(order)] = {"rows": len(rows), "mean_norm": float(norms.mean()),
                    "max_norm": float(norms.max()), "max_norm_over_cap": float((norms / caps).max())}
            else:
                by_order[str(order)] = {"rows": 0, "mean_norm": None,
                                        "max_norm": None, "max_norm_over_cap": None}
        result.update(collision_replacements=self.collision_replacements,
                      collision_dropped_events=self.collision_dropped_events,
                      target_cap={"events": count, "raw_target_above_cap_fraction": above},
                      by_order=by_order)
        return result


def smooth_target_cap(target: Tensor, caps: Tensor) -> Tensor:
    """C*tanh(||x||/C)*x/||x||, with identity derivative at the origin."""
    values = target.float()
    caps = caps.to(device=values.device, dtype=values.dtype).reshape(-1, 1)
    norms = values.norm(dim=-1, keepdim=True)
    scale = caps * torch.tanh(norms / caps) / norms.clamp_min(torch.finfo(values.dtype).tiny)
    return values * torch.where(norms > 0, scale, torch.ones_like(scale))


class V4Memory(nn.Module):
    def __init__(self, config: V4Config, normalizer: TokenNormalizer,
                 frequencies: KeyFrequency | None = None):
        super().__init__()
        if config.idf_enabled and frequencies is None:
            raise ValueError("IDF-enabled caps require normalized-key document frequencies")
        if (frequencies is not None and frequencies.vocabulary_sha256 is not None
                and frequencies.vocabulary_sha256 != normalizer.vocabulary_fingerprint()):
            raise ValueError("frequency tokenizer vocabulary differs from the runtime")
        self.config, self.normalizer, self.frequencies = config, normalizer, frequencies
        self.register_buffer("_zero_row", torch.zeros(config.row_dim))
        self.W1 = RowWriter(config)
        self.initialization_receipt = None

    @classmethod
    def from_m1(cls, writer: RowWriter, tokenizer, *, c_max: float, epsilon: float,
                frequencies: KeyFrequency | None = None, idf_enabled: bool = True,
                buckets: int | None = None) -> V4Memory:
        old = writer.config
        config = V4Config(hidden_size=old.hidden_size, row_dim=old.row_dim,
                          buckets=old.buckets if buckets is None else buckets,
                          writer_width=old.writer_width, head_dim=old.head_dim,
                          right_window=old.right_window, c_max=c_max, epsilon=epsilon,
                          idf_enabled=idf_enabled)
        normalizer = tokenizer if isinstance(tokenizer, TokenNormalizer) else TokenNormalizer(tokenizer)
        result = cls(config, normalizer, frequencies).to(next(writer.parameters()).device)
        result.migrate_m1_writer(writer.state_dict())
        return result

    def migrate_m1_writer(self, tensors: Mapping[str, Tensor]) -> dict:
        expected = self.W1.state_dict()
        if set(tensors) != set(expected):
            raise ValueError("M1 writer parameter names differ")
        adapted = {}
        for name, target in expected.items():
            source = tensors[name].detach()
            wanted = (2, self.config.head_dim) if name == "head_embedding.weight" else target.shape
            if source.shape != wanted or not bool(torch.isfinite(source).all()):
                raise ValueError(f"invalid M1 tensor: {name}")
            if name == "head_embedding.weight":
                source = torch.cat((source.mean(0, keepdim=True), source), dim=0)
            adapted[name] = source
        self.W1.load_state_dict(adapted, strict=True)
        self.initialization_receipt = {
            "schema": "v4_m1_writer_migration_v1", "source_orders": [2, 3],
            "target_orders": [1, 2, 3], "unigram_embedding": "mean_of_m1_2_and_3",
            "existing_parameters_preserved": True,
            "additional_parameters": self.config.head_dim,
            "base_table": "implicit_zero", "target_cap_before_gate": True,
        }
        return self.initialization_receipt

    def empty(self, owner: str = "content_only") -> V4State:
        return V4State(owner=owner)

    def hash_key(self, key: Key) -> int:
        packed = json.dumps(key, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        return int.from_bytes(hashlib.blake2b(packed, digest_size=8).digest(), "little") % self.config.buckets

    def cap_for_key(self, key: Key) -> float:
        if not self.config.idf_enabled:
            return self.config.c_max
        return min(self.config.c_max, self.config.epsilon / self.frequencies.probability(key))

    def events_for(self, token_ids: Iterable[int]) -> list[tuple[int, int, int, Key]]:
        pieces = self.normalizer(token_ids)
        return [(pos, order - 1, self.hash_key(pieces[pos + 1 - order:pos + 1]),
                 pieces[pos + 1 - order:pos + 1])
                for pos in range(len(pieces)) for order in (1, 2, 3) if pos + 1 >= order]

    def write(self, state: V4State, stage: str, token_ids: Iterable[int],
              hidden: Tensor, observed_embeddings: Tensor, *,
              feature_triples: Tensor | None = None) -> V4State:
        if stage != "D1":
            raise ValueError("v4 source memory implements D1 writes only")
        if not isinstance(state, V4State):
            raise TypeError("v4 writes require a V4State with verified row keys")
        tokens = list(token_ids)
        expected = (len(tokens), self.config.hidden_size)
        if tuple(hidden.shape) != expected or tuple(observed_embeddings.shape) != expected:
            raise ValueError(f"writer features must have shape {expected}")
        result = state.fork()
        all_events = self.events_for(tokens)
        winners = {(head, bucket): key for _, head, bucket, key in all_events}
        events = [event for event in all_events if event[3] == winners[(event[1], event[2])]]
        result.collision_dropped_events += len(all_events) - len(events)
        result.commits["D1"] += 1
        if not events:
            return result
        rows = sorted(winners)
        mapping = {row: i for i, row in enumerate(rows)}
        device = self._zero_row.device
        inverse = torch.tensor([mapping[(h, b)] for _, h, b, _ in events], device=device)
        positions = torch.tensor([p for p, _, _, _ in events], device=device)
        heads = torch.tensor([h for _, h, _, _ in events], device=device)
        same = [state.row_keys.get(row) == winners[row] for row in rows]
        old = torch.stack([state.delta.get(row, self._zero_row) if keep else self._zero_row
                           for row, keep in zip(rows, same)])
        counts = old.new_tensor([state.counts.get(row, 0) if keep else 0
                                 for row, keep in zip(rows, same)])
        caps_by_row = [self.cap_for_key(winners[row]) for row in rows]
        caps = old.new_tensor(caps_by_row)[inverse]
        triples = self.W1.block_features(hidden) if feature_triples is None else feature_triples
        if tuple(triples.shape) != (len(tokens), 3 * self.config.hidden_size):
            raise ValueError("feature_triples has the wrong shape")
        dtype = self.W1.head_embedding.weight.dtype
        features = torch.cat((triples[positions].to(dtype), self.W1.head_embedding(heads)), -1)
        raw_target = self.W1.target_head(features).float()
        target = smooth_target_cap(raw_target, caps)
        beta = self.W1.gate_head(torch.cat((features, old[inverse].to(dtype),
                    (target - old[inverse]).to(dtype), counts[inverse].to(dtype).log1p()[:, None]), -1))
        beta = beta.sigmoid().float().squeeze(-1)
        changes = beta[:, None] * (target - old[inverse])
        sums = torch.zeros_like(old).index_add(0, inverse, changes)
        multiplicity = torch.bincount(inverse, minlength=len(rows)).to(old.dtype)
        updated = old + sums / multiplicity[:, None]
        for i, row in enumerate(rows):
            if row in state.row_keys and not same[i]:
                result.collision_replacements += 1
            result.delta[row] = updated[i]
            result.row_keys[row] = winners[row]
            result.row_caps[row] = caps_by_row[i]
            result.counts[row] = (state.counts.get(row, 0) if same[i] else 0) + 1
        result.events["D1"] += len(events)
        result.beta_values["D1"].append(beta.detach())
        result.cap_observations.append((raw_target.detach().norm(dim=-1), caps.detach()))
        return result

    def write_block(self, state: V4State, token_ids: Iterable[int], hidden: Tensor,
                    observed_embeddings: Tensor, **kwargs) -> V4State:
        return self.write(state, "D1", token_ids, hidden, observed_embeddings, **kwargs)

    def read_trace(self, state: V4State, token_ids: Iterable[int], start: int = 0,
                   allowed_orders: Iterable[int] = (1, 2, 3)) -> list[dict]:
        pieces = self.normalizer(token_ids)
        if not 0 <= start <= len(pieces):
            raise ValueError("start must fall within the token sequence")
        orders = sorted(set(allowed_orders), reverse=True)
        if any(order not in (1, 2, 3) for order in orders):
            raise ValueError("read orders must be a subset of 1,2,3")
        traces = []
        for pos in range(start, len(pieces)):
            item = {"position": pos, "order": 0, "row": None, "key": None,
                    "collision_rejections": 0}
            for order in orders:
                if pos + 1 < order:
                    continue
                key = pieces[pos + 1 - order:pos + 1]
                row = (order - 1, self.hash_key(key))
                if row not in state.delta:
                    continue
                if state.row_keys.get(row) != key:
                    item["collision_rejections"] += 1
                    continue
                item.update(order=order, row=row, key=key)
                break
            traces.append(item)
        return traces

    def read(self, state: V4State, token_ids: Iterable[int], start: int = 0,
             allowed_orders: Iterable[int] = (1, 2, 3)) -> Tensor:
        trace = self.read_trace(state, token_ids, start=start, allowed_orders=allowed_orders)
        if not trace:
            return self._zero_row.new_empty((0, self.config.row_dim))
        return torch.stack([self._zero_row if item["row"] is None else state.delta[item["row"]]
                            for item in trace])
