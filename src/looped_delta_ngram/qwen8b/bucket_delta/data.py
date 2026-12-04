"""Lazy, immutable JSONL tables and ordered QA/raw reference resolution.

Exported tables carry offset/hash indexes, so startup hashes bytes without
JSON-decoding every large world. Only the current question/episode is decoded.
No model or historical runtime is imported here.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ...common.text import target_text, validate_arm


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _nonblank(value):
    return isinstance(value, str) and bool(value.strip())


def write_indexed_jsonl(path, records):
    """Write a new table and portable sidecar, streaming the input iterator."""
    path = Path(path)
    index_path = Path(str(path) + ".index.json")
    if path.exists() or index_path.exists():
        raise FileExistsError("indexed output already exists")
    path.parent.mkdir(parents=True, exist_ok=True)
    entries, digest = {}, hashlib.sha256()
    with path.open("xb") as stream:
        for record in records:
            identifier = record.get("id")
            if not _nonblank(identifier) or identifier in entries:
                raise ValueError("table requires unique nonempty record IDs")
            line = (json.dumps(record, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
            entries[identifier] = {"offset": stream.tell(), "bytes": len(line),
                                   "sha256": hashlib.sha256(line).hexdigest(), "split": record.get("split")}
            stream.write(line)
            digest.update(line)
    index = {"schema": "bucket_delta_jsonl_index", "file": path.name,
             "bytes": path.stat().st_size, "sha256": digest.hexdigest(), "entries": entries}
    with index_path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(index, stream, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        stream.write("\n")
    return {"path": str(path.resolve()), "sha256": index["sha256"],
            "index_path": str(index_path.resolve()), "index_sha256": file_sha256(index_path), "records": len(entries)}


class _IndexedStore:
    def __init__(self, path, index_path=None):
        self.path = Path(path).resolve()
        self.index_path = Path(index_path).resolve() if index_path else Path(str(self.path) + ".index.json")
        self.sha256 = file_sha256(self.path)
        if self.index_path.is_file():
            self.index_sha256 = file_sha256(self.index_path)
            payload = json.loads(self.index_path.read_text(encoding="utf-8"))
            from ...compat.bucket_checkpoint import accepts_index_schema
            if (not accepts_index_schema(payload.get("schema"))
                    or payload.get("file") != self.path.name or payload.get("sha256") != self.sha256
                    or payload.get("bytes") != self.path.stat().st_size):
                raise ValueError("table index identity differs from actual bytes")
            self.entries = payload.get("entries")
            if not isinstance(self.entries, dict):
                raise ValueError("table index entries must be a mapping")
            end = 0
            for identifier, spec in self.entries.items():
                if (not _nonblank(identifier) or not isinstance(spec, dict)
                        or type(spec.get("offset")) is not int or spec["offset"] != end
                        or type(spec.get("bytes")) is not int or spec["bytes"] < 1
                        or not isinstance(spec.get("sha256"), str) or len(spec["sha256"]) != 64):
                    raise ValueError("invalid indexed table offsets or identity")
                end += spec["bytes"]
            if end != payload["bytes"]:
                raise ValueError("table index does not cover all bytes")
        else:
            # Compatibility for small hand-authored tables; exported large
            # inputs always have a persistent index.
            self.index_path, self.index_sha256 = None, None
            self.entries = {}
            with self.path.open("rb") as stream:
                while True:
                    offset, line = stream.tell(), stream.readline()
                    if not line:
                        break
                    row = json.loads(line)
                    identifier = row.get("id")
                    if not _nonblank(identifier) or identifier in self.entries:
                        raise ValueError("duplicate or missing table ID")
                    self.entries[identifier] = {"offset": offset, "bytes": len(line),
                        "sha256": hashlib.sha256(line).hexdigest(), "split": row.get("split")}
        stat = self.path.stat()
        self._signature = (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)

    def __len__(self):
        return len(self.entries)

    def __contains__(self, key):
        return key in self.entries

    def __getitem__(self, identifier):
        spec = self.entries[identifier]
        stat = self.path.stat()
        if (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns) != self._signature:
            raise ValueError("external table changed during use")
        with self.path.open("rb") as stream:
            stream.seek(spec["offset"])
            line = stream.read(spec["bytes"])
        if hashlib.sha256(line).hexdigest() != spec["sha256"]:
            raise ValueError("external table row hash differs")
        row = json.loads(line)
        if row.get("id") != identifier or row.get("split") != spec.get("split"):
            raise ValueError("external table row identity differs")
        return row


class WorldStore(_IndexedStore):
    """World IDs resolve to unmodified source blocks and question objects."""


class EpisodeStore(_IndexedStore):
    """Episode IDs resolve to original token IDs without re-tokenization."""


def validate_qa_record(record, worlds=None):
    """Validate references cheaply; check full targets after resolving a row."""
    if "readout_arm" in record:
        validate_arm(record["readout_arm"])
    if "target_tokens_arm" in record:
        validate_arm(record["target_tokens_arm"])
    if "target_tokens_by_arm" in record:
        counts = record["target_tokens_by_arm"]
        if (not isinstance(counts, dict) or not counts or not set(counts).issubset({"R", "X"})
                or any(type(value) is not int or value < 1 for value in counts.values())):
            raise ValueError("target_tokens_by_arm requires positive arm-specific token counts")
    if "questions" in record:
        if "question" in record or "source_blocks" in record or "world_id" in record:
            raise ValueError("QA batch must not mix batch and single-question fields")
        questions = record["questions"]
        if not isinstance(questions, list) or not questions:
            raise ValueError("QA questions must be a nonempty ordered list")
    else:
        questions = [record]
    for item in questions:
        if not isinstance(item, dict):
            raise ValueError("QA question entries must be objects")
        if "world_id" in item:
            if not _nonblank(item["world_id"]) or "source_blocks" in item:
                raise ValueError("world_id must be nonempty and cannot override source_blocks")
            if worlds is not None and item["world_id"] not in worlds:
                raise ValueError("unknown world_id")
        elif not isinstance(item.get("source_blocks"), list) or any(not isinstance(s, str) for s in item["source_blocks"]):
            raise ValueError("question needs world_id or source_blocks")
        if "question_id" in item:
            if not _nonblank(item["question_id"]) or "world_id" not in item or "question" in item:
                raise ValueError("question_id requires world_id and forbids overriding question")
        else:
            question = item.get("question")
            if not isinstance(question, dict) or not _nonblank(question.get("question")):
                raise ValueError("QA requires public question text")
            target_text(question)


def target_tokens_for_arm(record, arm):
    """Read a frozen denominator only for its declared arm, never infer X from R.

Legacy unlabelled QA ``target_tokens`` belong to R. Raw target IDs and their
denominators are shared by both arms. Missing counts are computed at runtime.
    """
    arm = validate_arm(arm)
    declared = record.get("readout_arm")
    if declared is not None and validate_arm(declared) != arm:
        raise ValueError("record readout arm differs from the runner")
    if record.get("kind") == "raw":
        value = record.get("target_tokens")
    elif "target_tokens_by_arm" in record:
        counts = record["target_tokens_by_arm"]
        if not isinstance(counts, dict) or arm not in counts:
            raise ValueError("export has no target token count for this readout arm")
        value = counts[arm]
    elif "target_tokens" in record:
        count_arm = validate_arm(record.get("target_tokens_arm", declared or "R"))
        if count_arm != arm:
            raise ValueError("legacy R target_tokens cannot be used for X; re-export arm-specific counts")
        value = record["target_tokens"]
    else:
        value = None
    if value is not None and (type(value) is not int or value < 1):
        raise ValueError("frozen target token count must be a positive integer")
    return value


def resolve_questions(record, worlds=None):
    """Yield isolated single-question records in the frozen batch order."""
    validate_qa_record(record, worlds)
    for ordinal, item in enumerate(record.get("questions", [record])):
        world = None
        if "world_id" in item:
            if worlds is None:
                raise ValueError("world references require an external world table")
            world = worlds[item["world_id"]]
            if world.get("split") != record.get("split"):
                raise ValueError("world split differs from update split")
            blocks = world.get("source_blocks", world.get("blocks"))
        else:
            blocks = item["source_blocks"]
        if not isinstance(blocks, list) or any(not isinstance(s, str) for s in blocks):
            raise ValueError("resolved world blocks must be strings")
        if "question_id" in item:
            matches = [q for q in world.get("questions", []) if q.get("id") == item["question_id"]]
            if len(matches) != 1:
                raise ValueError("unknown or duplicated question_id")
            question = matches[0]
        else:
            question = item["question"]
        target_text(question)
        result = {**item, "id": item.get("id", f"{record['id']}/q{ordinal}"),
                  "kind": "qa", "split": record["split"], "source_blocks": blocks, "question": question}
        if world is not None:
            for key in ("family", "difficulty", "variant", "group_id", "metadata"):
                if key in world:
                    result.setdefault(key, world[key])
        yield result


def resolve_episodes(record, episodes=None):
    """Yield raw episodes preserving original token arrays and group order."""
    fields = [name for name in ("episode", "episodes", "episode_ids") if name in record]
    if len(fields) != 1:
        raise ValueError("raw update requires exactly one episode representation")
    values = [record["episode"]] if fields[0] == "episode" else record[fields[0]]
    if not isinstance(values, list) or not values:
        raise ValueError("raw episode group must be nonempty")
    seen = set()
    for value in values:
        if fields[0] == "episode_ids":
            if episodes is None or not _nonblank(value):
                raise ValueError("raw episode references require a table and nonempty IDs")
            value = episodes[value]
        if not isinstance(value, dict):
            raise ValueError("raw episode must be an object")
        if "split" in value and value["split"] != record["split"]:
            raise ValueError("raw episode split differs from update")
        if "id" in value:
            if value["id"] in seen:
                raise ValueError("raw update repeats an episode")
            seen.add(value["id"])
        result = {key: item for key, item in record.items() if key not in ("episode", "episodes", "episode_ids")}
        result.update(id=value.get("id", record["id"]), kind="raw", episode=value)
        yield result
