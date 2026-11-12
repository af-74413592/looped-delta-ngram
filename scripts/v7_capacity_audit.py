"""CPU-only source-table audit; F is frequency-budget pressure, not fact capacity.

Replay the V7 tokenization and collision contract without learned masks. Natural
train sentences are appended in a fixed hash order, without consulting questions
or labels. The first complete-source prefix in each F band is reported; no source
is removed, reordered, or chosen by answer relevance. This does not generate a
training dataset or estimate the actual learned runtime's binding rate.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import sys

# This module never loads weights or uses a device. Importing its helpers must
# not change the environment of a caller; the standalone CLI disables CUDA.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from looped_delta_ngram.memory.v4 import KeyFrequency, TokenNormalizer, NORMALIZATION
from v7_text_contract import tokenize_source_blocks

BANDS = ("F_le_5", "F_gt_5_le_10", "F_gt_10_le_20", "F_gt_20")
BAND_ROLES = {BANDS[0]: "nonbinding_control", BANDS[1]: "nonbinding_control",
              BANDS[2]: "frequency_budget_pressure", BANDS[3]: "frequency_budget_pressure"}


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


def band_for(value):
    if not math.isfinite(value) or value < 0:
        raise ValueError("F must be finite and nonnegative")
    return BANDS[0] if value <= 5 else BANDS[1] if value <= 10 else BANDS[2] if value <= 20 else BANDS[3]


def hash_key(key, buckets=16384):
    # Exact V4/V6/V7 hash; order is a separate physical table dimension.
    packed = json.dumps(tuple(key), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(packed, digest_size=8).digest(), "little") % buckets


def events_for(token_ids, normalizer, buckets=16384):
    pieces = normalizer(token_ids)
    return [(pos, order - 1, hash_key(pieces[pos + 1 - order:pos + 1], buckets),
             pieces[pos + 1 - order:pos + 1])
            for pos in range(len(pieces)) for order in (1, 2, 3) if pos + 1 >= order]


@dataclass
class FrequencyView:
    """Exact frozen counts, optionally a small remote extract bound to its file.

    A missing *tracked* count is df=0. An untracked key is unsupported by the
    runtime and yields no authoritative F; it is never silently assigned df=0.
    """
    documents: int
    counts: dict
    tracked_keys: set | None
    vocabulary_sha256: str | None = None
    source_sha256: str | None = None
    extracted_keys: set | None = None

    def status(self, key):
        key = tuple(key)
        if self.extracted_keys is not None and key not in self.extracted_keys:
            raise KeyError("key was not requested in the frequency extract")
        return "untracked" if self.tracked_keys is not None and key not in self.tracked_keys else (
            "observed" if self.counts.get(key, 0) > 0 else "tracked_zero")

    def probability(self, key):
        if self.status(key) == "untracked":
            raise KeyError("key was not counted in this filtered frequency table")
        return (self.counts.get(tuple(key), 0) + 1.) / (self.documents + 1.)

    def with_patch(self, path):
        patch = json.loads(Path(path).read_text(encoding="utf-8"))
        if (patch.get("schema") != "v7_frequency_coverage_patch_v1"
                or patch.get("base_frequency_sha256") != self.source_sha256
                or patch.get("vocabulary_sha256") != self.vocabulary_sha256
                or patch.get("normalization") != NORMALIZATION or patch.get("smoothing") != "(df+1)/(N+1)"
                or patch.get("documents") != self.documents or patch.get("segment_length") != 128
                or not patch.get("pool_sha256") or not patch.get("pool_manifest_sha256")
                or patch.get("old_counts_modified") is not False):
            raise ValueError("frequency patch does not bind the original frequency/pool contract")
        entries = patch["new_counts"]
        keys = [tuple(key) for key, _ in entries]
        if len(set(keys)) != len(keys) or patch.get("new_key_count") != len(keys):
            raise ValueError("duplicate or miscounted frequency patch keys")
        counts = dict(self.counts)
        tracked = None if self.tracked_keys is None else set(self.tracked_keys)
        extracted = None if self.extracted_keys is None else set(self.extracted_keys)
        for key, count in entries:
            key = tuple(key)
            if not 1 <= len(key) <= 3 or type(count) is not int or not 0 <= count <= self.documents:
                raise ValueError("invalid exact frequency patch count")
            if tracked is None or key in tracked or key in counts:
                raise ValueError("frequency patch attempts to change an old tracked count")
            if extracted is not None and key not in extracted:
                raise ValueError("frequency patch key lacks original untracked evidence in this extract")
            counts[key] = count
            tracked.add(key)
            if extracted is not None:
                extracted.add(key)
        return FrequencyView(self.documents, counts, tracked, self.vocabulary_sha256,
                             self.source_sha256, extracted)

    @classmethod
    def load(cls, path, normalizer):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("schema") == "v7_full_normalized_key_df_v1":
            from v7_full_frequency import FullKeyFrequency
            return FullKeyFrequency.load(path, normalizer)
        if payload.get("schema") == "v7_capacity_frequency_extract_v1":
            if (payload.get("normalization") != NORMALIZATION
                    or payload.get("smoothing") != "(df+1)/(N+1)"
                    or not payload.get("source_frequency_sha256")
                    or payload.get("segment_length") != 128):
                raise ValueError("invalid extracted frequency contract")
            entries = payload["entries"]
            keys = [tuple(e["key"]) for e in entries]
            if len(set(keys)) != len(keys) or payload.get("requested_keys_sha256") != digest(sorted(keys)):
                raise ValueError("frequency extract key identities differ")
            result = cls(payload["documents"], {tuple(e["key"]): e["df"] for e in entries if e["tracked"]},
                         {tuple(e["key"]) for e in entries if e["tracked"]},
                         payload["vocabulary_sha256"], payload["source_frequency_sha256"], set(keys))
        else:
            original = KeyFrequency.load(path, normalizer)
            if original.segment_length != 128:
                raise ValueError("frequency segment length must be 128")
            result = cls(original.documents, original.counts, original.tracked_keys,
                         original.vocabulary_sha256, file_sha(path))
        if result.documents < 1 or any(not isinstance(n, int) or not 0 <= n <= result.documents
                                        for n in result.counts.values()):
            raise ValueError("invalid frozen document counts")
        if result.vocabulary_sha256 != normalizer.vocabulary_fingerprint():
            raise ValueError("frequency tokenizer vocabulary differs")
        return result


@dataclass
class ReferenceTable:
    normalizer: TokenNormalizer
    buckets: int = 16384
    row_keys: dict = field(default_factory=dict)
    row_origins: dict = field(default_factory=dict)
    seen_keys: set = field(default_factory=set)
    blocks: int = 0
    tokens: int = 0
    collision_replacements: int = 0
    collision_dropped_events: int = 0
    block_frequency_trace: list = field(default_factory=list)

    def write(self, token_ids, origin, *, frequencies=None):
        all_events = events_for(token_ids, self.normalizer, self.buckets)
        winners = {(head, bucket): key for _, head, bucket, key in all_events}
        self.collision_dropped_events += sum(key != winners[(head, bucket)]
                                            for _, head, bucket, key in all_events)
        self.seen_keys.update(e[3] for e in all_events)
        for row, key in winners.items():
            old = self.row_keys.get(row)
            if old is not None and old != key:
                self.collision_replacements += 1
            self.row_origins[row] = self.row_origins.get(row, set()) | {origin} if old == key else {origin}
            self.row_keys[row] = key
        self.blocks += 1
        self.tokens += len(token_ids)
        if frequencies is not None:
            keys = list(self.row_keys.values())
            untracked = sum(frequencies.status(key) == "untracked" for key in keys)
            value = None if untracked else math.fsum(frequencies.probability(key) for key in keys)
            self.block_frequency_trace.append({"token_block": self.blocks, "origin": origin,
                "F": value, "rows": len(keys), "untracked_resident_keys": untracked})

    def snapshot(self, frequencies, top_n=20):
        entries = []
        for row, key in self.row_keys.items():
            status = frequencies.status(key)
            entries.append({"key": list(key), "order": row[0] + 1, "bucket": row[1],
                "frequency_status": status, "df": None if status == "untracked" else frequencies.counts.get(key, 0),
                "p": None if status == "untracked" else frequencies.probability(key),
                "origins": sorted(self.row_origins[row])})
        known = [entry for entry in entries if entry["p"] is not None]
        mass = math.fsum(entry["p"] for entry in known)
        statuses = Counter(entry["frequency_status"] for entry in entries)
        unavailable = statuses["untracked"] > 0
        total = None if unavailable else mass
        ordered = sorted(known, key=lambda e: (-e["p"], e["key"]))
        top = [dict(e, fraction_of_F=None if total in (None, 0) else e["p"] / total) for e in ordered[:top_n]]
        by_order = {}
        for order in (1, 2, 3):
            rows = [e for e in entries if e["order"] == order]
            missing = sum(e["p"] is None for e in rows)
            by_order[str(order)] = {"rows": len(rows), "untracked": missing,
                "F": None if missing else math.fsum(e["p"] for e in rows)}
        provenance = {}
        for label, origins in (("base_only", ["base"]), ("natural_only", ["natural"]),
                               ("shared_same_key", ["base", "natural"])):
            rows = [e for e in entries if e["origins"] == origins]
            provenance[label] = {"rows": len(rows), "F": None if any(e["p"] is None for e in rows)
                                else math.fsum(e["p"] for e in rows)}
        seen_status = Counter(frequencies.status(key) for key in self.seen_keys)
        known_history = [row["F"] for row in self.block_frequency_trace if row["F"] is not None]
        history_complete = len(self.block_frequency_trace) == self.blocks and len(known_history) == self.blocks
        maximum = max(known_history, default=0.) if history_complete else None
        return {"F": total, "known_frequency_mass": mass, "F_is_available": not unavailable,
            "max_F_over_source_blocks": maximum,
            "max_known_F_over_source_blocks": max(known_history, default=None),
            "reference_history_frequency_complete": history_complete,
            "nonbinding_control_valid": total is not None and total <= 10 and maximum is not None and maximum <= 10,
            "band": None if total is None else band_for(total), "rows": len(entries),
            "token_blocks": self.blocks, "source_tokens": self.tokens,
            "collision_replacements": self.collision_replacements,
            "collision_dropped_events": self.collision_dropped_events,
            "frequency_coverage": {"resident": dict(statuses), "all_seen": dict(seen_status),
                "untracked_resident_fraction": statuses["untracked"] / len(entries) if entries else 0.,
                "runtime_frequency_compatible_for_all_writes": seen_status["untracked"] == 0},
            "by_order": by_order, "frequency_mass_by_source_origin": provenance,
            "top_frequency_keys": top,
            "top_key_mass": {str(k): {"p_sum": math.fsum(e["p"] for e in ordered[:k]),
                "fraction_of_F": None if total in (None, 0) else math.fsum(e["p"] for e in ordered[:k]) / total}
                for k in (1, 5, 10, 20)},
            "_diagnostic_rows": entries}


def read_worlds(path, *, family=None, limit=0):
    """Select public worlds in existing file order; never access question fields."""
    result = []
    with Path(path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if family is not None and row.get("family") != family:
                continue
            blocks = row.get("blocks")
            if not isinstance(blocks, list) or not blocks or any(not isinstance(s, str) or not s.strip() for s in blocks):
                raise ValueError(f"invalid source blocks at {path}:{line_number}")
            result.append({"id": str(row.get("id", f"line:{line_number}")),
                "group_id": row.get("group_id"), "split": row.get("split"),
                "family": row.get("family"), "blocks": blocks})
            if limit and len(result) >= limit:
                break
    if not result or len({r["id"] for r in result}) != len(result):
        raise ValueError("no selected worlds or duplicate world IDs")
    return result


def natural_candidates(path, *, family, seed, limit=512, world_limit=256):
    """Use only existing train source blocks; no target or support field access.

    The existing source blocks are already sentence units. A source block with
    an article title/prefix retains it; this tool does not invent new segmentation.
    Canonically deduplicate exact text, then retain the smallest seeded hashes.
    """
    unique = {}
    worlds_seen = 0
    with Path(path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("split") != "train" or (family and row.get("family") != family):
                continue
            worlds_seen += 1
            for index, text in enumerate(row.get("blocks", [])):
                if not isinstance(text, str) or not text.strip():
                    raise ValueError(f"invalid natural source at {path}:{line_number}")
                text_hash = digest(text)
                item = {"id": f"{row['id']}:block:{index}", "text": text,
                        "group_id": row.get("group_id"), "source_world_id": str(row["id"]),
                        "split": "train", "source_block_index": index, "text_sha256": text_hash}
                # Stable representative of repeated/counterfactual source text.
                if text_hash not in unique or item["id"] < unique[text_hash]["id"]:
                    unique[text_hash] = item
            if world_limit and worlds_seen >= world_limit:
                break
    ordered = sorted(unique.values(), key=lambda item: (digest([seed, item["text_sha256"]]), item["id"]))
    if not ordered:
        raise ValueError("no natural train source sentences match the requested family")
    return ordered[:limit] if limit else ordered


def prepare_sources(worlds, candidates, tokenizer):
    prepared_worlds = []
    for world in worlds:
        prepared_worlds.append({**world, "token_blocks": tokenize_source_blocks(tokenizer, world["blocks"])})
    prepared_candidates = [{**item, "token_blocks": tokenize_source_blocks(tokenizer, [item["text"]])}
                           for item in candidates]
    return prepared_worlds, prepared_candidates


def source_key_inventory(worlds, candidates, normalizer, buckets=16384):
    keys = set()
    for item in [*worlds, *candidates]:
        for block in item["token_blocks"]:
            keys.update(e[3] for e in events_for(block, normalizer, buckets))
    return sorted(keys)


def original_source_key_inventory(worlds, candidates, tokenizer, normalizer):
    """Comparison only: keys before V7 line-start canonicalization."""
    keys = set()
    texts = [text for world in worlds for text in world["blocks"]] + [c["text"] for c in candidates]
    for text in texts:
        ids = tokenizer.encode(text, add_special_tokens=False)
        for start in range(0, len(ids), 128):
            keys.update(e[3] for e in events_for(ids[start:start + 128], normalizer))
    return keys


def audit_world(world, candidates, normalizer, frequencies, *, seed=17, max_added=128, top_n=20, buckets=16384):
    table = ReferenceTable(normalizer, buckets)
    block_trace = []
    for ids in world["token_blocks"]:
        table.write(ids, "base", frequencies=frequencies)
        snap = table.snapshot(frequencies, top_n=0)
        block_trace.append({k: snap[k] for k in ("token_blocks", "F", "rows", "band")})
    baseline = table.snapshot(frequencies, top_n)
    variants = {}
    prefix = []
    trace = []
    if baseline["band"] is not None:
        variants[baseline["band"]] = {"added_sentences": 0, "added_source_ids": [], "snapshot": baseline}
    existing = {digest(text) for text in world["blocks"]}
    # Eligibility uses only source identity/group/text, never questions/gold.
    def candidate_worlds(candidate):
        return set(candidate.get("source_world_ids", [candidate.get("source_world_id")]))
    def candidate_groups(candidate):
        return set(candidate.get("source_group_ids", [candidate.get("group_id")]))
    available = [c for c in candidates if c["text_sha256"] not in existing
                 and world["id"] not in candidate_worlds(c)
                 and not (world.get("group_id") is not None and world["group_id"] in candidate_groups(c))]
    ordered = sorted(available, key=lambda c: (digest([seed, world["id"], c["text_sha256"]]), c["id"]))
    addition_limit = 0 if baseline["F"] is not None and baseline["F"] > 20 else max_added
    for candidate in ordered[:addition_limit]:
        for ids in candidate["token_blocks"]:
            table.write(ids, "natural", frequencies=frequencies)
        prefix.append(candidate["id"])
        snapshot = table.snapshot(frequencies, top_n)
        trace.append({"added_sentences": len(prefix), "added_source_id": candidate["id"],
                      **{k: snapshot[k] for k in ("F", "band", "rows", "source_tokens")}})
        if snapshot["band"] is not None and snapshot["band"] not in variants:
            variants[snapshot["band"]] = {"added_sentences": len(prefix), "added_source_ids": list(prefix),
                                           "snapshot": snapshot}
        # Stop at the first >20 complete-source prefix, or the explicit cap.
        if snapshot["F"] is not None and snapshot["F"] > 20:
            break
    final = table.snapshot(frequencies, top_n)
    return {"world_id": world["id"], "group_id": world.get("group_id"), "split": world.get("split"),
            "family": world.get("family"), "base_source_sha256": digest(world["blocks"]),
            "base_source_sentences": len(world["blocks"]), "baseline": baseline,
            "reference_base_block_trace": block_trace, "mixing_trace": trace,
            "reference_all_block_trace": list(table.block_frequency_trace),
            "first_prefix_by_band": variants, "unreached_bands": [b for b in BANDS if b not in variants],
            "added_sentence_order": prefix, "final": final}


def add_support_diagnostic(report, support_keys):
    """Post-hoc only: keys must be externally annotated, not inferred as facts."""
    wanted = {tuple(key) for key in support_keys}
    for snapshot in [report["baseline"], report["final"],
                     *(variant["snapshot"] for variant in report["first_prefix_by_band"].values())]:
        rows = [r for r in snapshot["_diagnostic_rows"] if tuple(r["key"]) in wanted]
        snapshot["support_key_diagnostic"] = {"annotation_keys": len(wanted), "resident_keys": len(rows),
            "resident_p_sum": None if any(r["p"] is None for r in rows) else math.fsum(r["p"] for r in rows),
            "used_for_source_selection": False,
            "meaning": "annotated key mass only; shared keys can carry unrelated facts"}


def strip_private(value):
    if isinstance(value, dict):
        return {key: strip_private(item) for key, item in value.items() if not key.startswith("_")}
    if isinstance(value, list):
        return [strip_private(item) for item in value]
    return value


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def main(argv=None):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--worlds", type=Path, required=True)
    parser.add_argument("--world-family")
    parser.add_argument("--limit-worlds", type=int, default=0)
    natural_input = parser.add_mutually_exclusive_group()
    natural_input.add_argument("--natural-train", type=Path)
    natural_input.add_argument("--natural-pool", type=Path,
                               help="verified prepare_v7_natural_pool directory; consume the frozen pool without resampling")
    parser.add_argument("--natural-family", help="exact family in existing train JSONL, e.g. hotpotqa")
    parser.add_argument("--max-natural-candidates", type=int, default=512)
    parser.add_argument("--natural-world-limit", type=int, default=256,
                        help="use the first N matching train source worlds; 0 means all")
    parser.add_argument("--max-added-sentences", type=int, default=128)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--top-n", type=int, default=20)
    parser.add_argument("--frequency", type=Path)
    parser.add_argument("--frequency-patch", type=Path, help="exact additive V7 coverage patch bound to the original pool")
    parser.add_argument("--export-keys", action="store_true", help="export source-only key inventory without loading frequencies")
    parser.add_argument("--support-keys", type=Path, help="optional JSON mapping world ID to annotated key lists, diagnostic only")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if any(n < 0 for n in (args.limit_worlds, args.max_added_sentences, args.max_natural_candidates,
                           args.natural_world_limit, args.top_n)):
        parser.error("limits must be nonnegative")
    if not args.export_keys and args.frequency is None:
        parser.error("--frequency is required unless --export-keys is used")
    if not args.tokenizer.is_dir() or args.out.exists():
        parser.error("tokenizer must be a local directory and output must not exist")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    normalizer = TokenNormalizer(tokenizer)
    worlds = read_worlds(args.worlds, family=args.world_family, limit=args.limit_worlds)
    pool_identity = None
    if args.natural_pool:
        from prepare_v7_natural_pool import load_pool
        candidates, pool_identity, _, _ = load_pool(args.natural_pool)
    else:
        candidates = [] if args.natural_train is None else natural_candidates(args.natural_train,
            family=args.natural_family, seed=args.seed, limit=args.max_natural_candidates,
            world_limit=args.natural_world_limit)
    worlds, candidates = prepare_sources(worlds, candidates, tokenizer)
    sources = {"worlds": {"path": str(args.worlds), "sha256": file_sha(args.worlds)},
               "tokenizer_json_sha256": file_sha(args.tokenizer / "tokenizer.json"),
               "vocabulary_sha256": normalizer.vocabulary_fingerprint(),
               "source_contract_sha256": file_sha(ROOT / "scripts/v7_text_contract.py"),
               "memory_hash_source_sha256": file_sha(ROOT / "src/looped_delta_ngram/memory/v4.py"),
               "audit_source_sha256": file_sha(__file__)}
    if args.natural_train:
        sources["natural_train"] = {"path": str(args.natural_train), "sha256": file_sha(args.natural_train)}
    if pool_identity is not None:
        sources["natural_pool"] = pool_identity
    inventory = source_key_inventory(worlds, candidates, normalizer)
    original_keys = original_source_key_inventory(worlds, candidates, tokenizer, normalizer)
    introduced_keys = set(inventory) - original_keys
    settings = {"seed": args.seed, "buckets_per_order": 16384, "budget": 10,
               "max_added_sentences": args.max_added_sentences, "max_natural_candidates": args.max_natural_candidates,
               "natural_world_limit": args.natural_world_limit,
               "natural_family": args.natural_family, "world_family": args.world_family, "limit_worlds": args.limit_worlds}
    settings["natural_selection"] = "frozen_pool_no_resampling" if pool_identity else "legacy_source_prefix_hash_sample"
    if args.export_keys:
        result = {"schema": "v7_capacity_key_inventory_v1", "sources": sources, "settings": settings,
                  "keys": inventory, "keys_sha256": digest(inventory),
                  "canonicalization_introduced_keys": sorted(introduced_keys),
                  "normalization": NORMALIZATION, "worlds": len(worlds), "natural_candidates": len(candidates)}
    else:
        frequencies = FrequencyView.load(args.frequency, normalizer)
        original_coverage = dict(Counter(frequencies.status(key) for key in inventory))
        if args.frequency_patch:
            frequencies = frequencies.with_patch(args.frequency_patch)
            sources["frequency_patch"] = {"path": str(args.frequency_patch), "sha256": file_sha(args.frequency_patch)}
        reports = [audit_world(world, candidates, normalizer, frequencies, seed=args.seed,
                    max_added=args.max_added_sentences, top_n=args.top_n) for world in worlds]
        # Deliberately read labels only after every source prefix has been fixed.
        if args.support_keys:
            annotations = json.loads(args.support_keys.read_text(encoding="utf-8"))
            for report in reports:
                if report["world_id"] in annotations:
                    add_support_diagnostic(report, annotations[report["world_id"]])
            sources["support_keys"] = {"path": str(args.support_keys), "sha256": file_sha(args.support_keys)}
        sources["frequency"] = {"path": str(args.frequency), "file_sha256": file_sha(args.frequency),
                                "original_frequency_sha256": frequencies.source_sha256}
        coverage = Counter(frequencies.status(key) for key in inventory)
        result = {"schema": "v7_capacity_audit_v1", "sources": sources, "settings": settings,
            "band_roles": BAND_ROLES, "worlds": reports,
            "summary": {"worlds": len(reports),
                "baseline_bands": dict(Counter(r["baseline"]["band"] or "unavailable" for r in reports)),
                "worlds_reaching_band": {band: sum(band in r["first_prefix_by_band"] for r in reports) for band in BANDS},
                "baseline_runtime_frequency_compatible_worlds": sum(
                    r["baseline"]["frequency_coverage"]["runtime_frequency_compatible_for_all_writes"] for r in reports),
                "baseline_valid_nonbinding_controls": sum(r["baseline"]["nonbinding_control_valid"] for r in reports)},
            "inventory_frequency_coverage": dict(coverage),
            "base_inventory_frequency_coverage": original_coverage,
            "canonicalization_introduced_key_coverage": dict(Counter(frequencies.status(k) for k in introduced_keys)),
            "untracked_key_sample": [list(k) for k in inventory if frequencies.status(k) == "untracked"][:50],
            "frequency_extension_required": coverage["untracked"] > 0,
            "natural_candidates": [{k: v for k, v in c.items() if k != "token_blocks"} for c in candidates],
            "contract": {"source_only_construction": True, "questions_or_gold_used_for_selection": False,
                "natural_split": "train only", "reference_masks": "not applied",
                "reference_meaning": "source replay with actual hash collisions; not learned runtime residency",
                "nonbinding_control_valid": "final F <=10 and complete reference trajectory max F <=10; final band alone is insufficient",
                "F_interpretation": "frequency-budget pressure; high F does not establish fact competition",
                "runtime_binding_rate": "unavailable without the learned per-block score/mask trajectory",
                "untracked_keys": "F unavailable; extend independent V7 frequency coverage from the same fixed pool, preserving all old counts",
                "mixing": "append complete natural source blocks in seeded hash order; first reached prefix per band; no retries, removal, or relevance filtering"}}
    write_new(args.out, strip_private(result))
    print(json.dumps({"out": str(args.out), "schema": result["schema"], "worlds": len(worlds),
                      "source_keys": len(inventory), "natural_candidates": len(candidates)}, ensure_ascii=True))


if __name__ == "__main__":
    main()
