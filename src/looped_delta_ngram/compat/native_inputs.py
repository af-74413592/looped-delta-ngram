"""Read the frozen reference course and recover verified original source text."""
from __future__ import annotations

import hashlib
import gzip
import json
from pathlib import Path

from . import mean_slot_inputs as identities

TEST_MEMBERSHIP_SHA256 = "8e76455f7de88367da008185dc7034ce6096b3e0b98022264a1ae68bef25cb4d"
TEST_SOURCE_PLAN_SHA256 = "0a2a0b3fa9ab5ea3612824d8621de548a20a549dca4f079d0d6b9de3701a2d9c"
TEST_SOURCE_WORLDS_SHA256 = "4e1675f8d5f71b3311846421f0119a42d8f3feb151de5259ea3dd83ba40bb5d2"
DRIFT_FIXTURE_SHA256 = "49fd5323a464f46a462f658ee3169eaee9f76ee1d26b3b15509779f106978990"
DRIFT_PLAN_SHA256 = "764192e6804045c39e5bcbb3d0cfb5b1ace5cb22e89370b2a584dfd8f52ab945"


def _read(path):
    return json.loads(Path(path).read_bytes())


def _sha(path):
    from ..qwen8b.mean_slot.data import file_sha
    return file_sha(path)


def _checked(path, record):
    path = Path(path)
    if (_sha(path) != record["sha256"]
            or ("bytes" in record and path.stat().st_size != record["bytes"])):
        raise ValueError("archived source bytes or SHA256 differ")
    return path


def normalized_original_text(text):
    """The exact frozen mixed-corpus normalization, without case folding."""
    return "\n".join(line.rstrip() for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")).strip()


def recover_source_text(row, tokenizer=None):
    """Prefer supplied original text; otherwise require a lossless token round trip."""
    text = row.get("text")
    if text is None:
        if tokenizer is None:
            raise ValueError("original text is absent; explicitly enable verified archived tokenizer reconstruction")
        text = tokenizer.decode(row["token_ids"], skip_special_tokens=False)
        if tokenizer.encode(text, add_special_tokens=False).ids != row["token_ids"]:
            raise ValueError("archived document token reconstruction is not lossless: " + row.get("id", "unknown"))
    if not isinstance(text, str) or not text:
        raise ValueError("original document text must be nonempty")
    metadata = row["metadata"]
    for value, key in ((text, "text_sha256"), (normalized_original_text(text), "normalized_text_sha256")):
        if hashlib.sha256(value.encode("utf8")).hexdigest() != metadata.get(key):
            raise ValueError("original document text or normalized text SHA256 differs: " + row.get("id", "unknown"))
    return text


def archived_source_texts(path, identifiers):
    """Read original text only for already admitted document identities.

    The archive is a transport container, never admission authority. Its text
    is checked against the separately pinned source metadata by the caller.
    """
    path, identifiers = Path(path), set(identifiers)
    opener = gzip.open if path.suffix == ".gz" else open
    result = {}
    with opener(path, "rt", encoding="utf8") as stream:
        for line in stream:
            row = json.loads(line)
            identifier = row.get("id")
            if identifier not in identifiers:
                continue
            if identifier in result or not isinstance(row.get("text"), str) or not row["text"]:
                raise ValueError("original text archive has duplicate identities or missing text")
            result[identifier] = row
    if result.keys() != identifiers:
        raise ValueError("original text archive omits admitted document identities")
    return result


def attach_archived_text(row, original):
    """Keep the pinned token-source metadata as the authority for both text hashes."""
    if original.get("id") != row["id"]:
        raise ValueError("original text archive document identity differs")
    metadata = original.get("metadata")
    if not isinstance(metadata, dict) or any(metadata.get(key) != row["metadata"].get(key) for key in (
            "text_sha256", "normalized_text_sha256", "source_shard_sha256", "source_shard", "source_line")):
        raise ValueError("original text archive provenance differs from the frozen source")
    candidate = {**row, "text": original["text"]}
    recover_source_text(candidate)
    return candidate


def _plan(path):
    value = _read(path)
    return _verify_plan(value)


def _verify_plan(value):
    if value.get("plan_sha256") != identities.canonical({k: v for k, v in value.items() if k != "plan_sha256"}):
        raise ValueError("frozen evaluation plan digest differs")
    return value


def read_test_plan(path, sample_path=None):
    """Select the registered TEST membership in its frozen order, without sampling."""
    source = _plan(path)
    source_sha = _sha(path)
    if source.get("split") != "test":
        raise ValueError("frozen TEST source plan must have split=test")
    receipt = {"test_plan_sha256": source_sha, "test_sample_sha256": None,
               "test_source_plan_sha256": TEST_SOURCE_PLAN_SHA256}
    if sample_path is None:
        if len(source.get("items", [])) != 3095:
            raise ValueError("the full TEST source plan requires the frozen test_sample membership file")
        if source.get("source_plan_sha256") != TEST_SOURCE_PLAN_SHA256:
            raise ValueError("enriched TEST3095 plan lacks the registered original plan identity")
        sample_sha = source.get("source_sample_sha256")
        if (not isinstance(sample_sha, str) or len(sample_sha) != 64
                or any(char not in "0123456789abcdef" for char in sample_sha)):
            raise ValueError("enriched TEST3095 plan lacks its original sample file SHA256")
        receipt["test_sample_sha256"] = sample_sha
        ordinals = source.get("source_ordinals", [])
        if len(ordinals) != 3095:
            raise ValueError("enriched TEST3095 plan must retain the frozen source ordinals")
        sample = {"items": [{"ordinal": ordinal, **{key: item[key] for key in
            ("world_id", "question_id", "group_id", "family", "kind")}}
            for ordinal, item in zip(ordinals, source["items"])],
            "membership_sha256": source.get("membership_sha256")}
        result = source
    else:
        if source_sha != TEST_SOURCE_PLAN_SHA256:
            raise ValueError("frozen original TEST source plan file SHA256 differs")
        sample = _read(sample_path)
        receipt["test_sample_sha256"] = _sha(sample_path)
        result = {"schema": "native_fixed_test_plan", "split": "test", "seed": 17,
                  "source_plan_sha256": source_sha, "source_plan_content_sha256": source["plan_sha256"],
                  "source_sample_sha256": receipt["test_sample_sha256"]}
    items = sample.get("items", [])
    if (len(items) != 3095 or sample.get("membership_sha256") != TEST_MEMBERSHIP_SHA256
            or identities.canonical(items) != TEST_MEMBERSHIP_SHA256):
        raise ValueError("frozen TEST3095 membership digest or count differs")
    ordinals = [item.get("ordinal") for item in items]
    if (any(type(ordinal) is not int or ordinal < 0 for ordinal in ordinals)
            or sorted(set(ordinals)) != ordinals):
        raise ValueError("frozen TEST3095 ordinals must be unique and in original order")
    if sample_path is not None:
        selected = []
        for member in items:
            ordinal = member["ordinal"]
            if ordinal >= len(source["items"]):
                raise ValueError("frozen TEST3095 ordinal exceeds original plan")
            item = source["items"][ordinal]
            if (any(item.get(key) != value for key, value in member.items() if key != "ordinal")
                    or item.get("id") != item["world_id"] + "::" + item["question_id"]
                    or not item.get("world_sha256") or not item.get("question_sha256")):
                raise ValueError("frozen TEST3095 membership differs from original plan item")
            selected.append(item)
        result.update(items=selected, source_ordinals=ordinals, membership_sha256=TEST_MEMBERSHIP_SHA256)
        result["plan_sha256"] = identities.canonical(result)
    receipt.update(test_membership_sha256=TEST_MEMBERSHIP_SHA256,
                   selected_test_plan_sha256=result["plan_sha256"])
    return result, receipt


def read_drift_plan(config):
    """Read the registered VAL drift plan or its original immutable fixture."""
    fixture_path = config.get("drift_fixture")
    if fixture_path:
        if config.get("drift_plan") or config.get("drift_worlds"):
            raise ValueError("drift_fixture cannot be combined with separate drift_plan or drift_worlds")
        content = Path(fixture_path).read_bytes()
        if hashlib.sha256(content).hexdigest() != DRIFT_FIXTURE_SHA256:
            raise ValueError("frozen VAL drift fixture SHA256 differs")
        fixture = json.loads(gzip.decompress(content))
        plan, worlds = _verify_plan(fixture["plan"]), fixture["drift_worlds"]
        receipt = {"drift_fixture_sha256": DRIFT_FIXTURE_SHA256, "drift_plan_sha256": None}
    else:
        plan, worlds = _plan(config["drift_plan"]), []
        receipt = {"drift_fixture_sha256": None, "drift_plan_sha256": _sha(config["drift_plan"])}
    if (plan["plan_sha256"] != DRIFT_PLAN_SHA256 or plan.get("source_world_split") != "val"
            or plan.get("source_test_plan") is not None or len(plan.get("worlds", [])) != 16
            or len({item["world_id"] for item in plan["worlds"]}) != 16):
        raise ValueError("requires the registered sixteen-world VAL drift plan")
    if fixture_path:
        expected = {item["world_id"]: item["world_sha256"] for item in plan["worlds"]}
        if (len(worlds) != 16 or {world["id"] for world in worlds} != expected.keys()
                or any(world["split"] != "val" or identities.canonical(world) != expected[world["id"]]
                       for world in worlds)):
            raise ValueError("frozen VAL drift fixture world hashes differ")
    receipt["drift_plan_content_sha256"] = plan["plan_sha256"]
    return plan, worlds, receipt


def read_frozen_bundle(config):
    """Verify registered inputs, then expose source text and unchanged world dictionaries."""
    from ..qwen8b.mean_slot.data import load_inputs, read_config
    reference = config["reference_config"]
    reference = read_config(reference) if isinstance(reference, (str, Path)) else dict(reference)
    worlds, manifest, joint, validation, raw, receipt = load_inputs(reference)
    raw_manifest_path = Path(reference.get("raw_inputs_manifest") or
                             _read(reference["joint_inputs_manifest"])["raw_manifest"]["path"])
    raw_manifest = _read(raw_manifest_path)
    admission_path = _checked(config.get("raw_admission", raw_manifest["admission"]["path"]), raw_manifest["admission"])
    exclusions_path = _checked(config.get("entity_exclusions", raw_manifest["entity_exclusions"]["path"]), raw_manifest["entity_exclusions"])
    admission, exclusions = _read(admission_path), _read(exclusions_path)
    if exclusions.get("entities_sha256") != identities.canonical(exclusions["entities"]):
        raise ValueError("protected entity list digest differs")
    source_paths = {name: _checked(config.get("raw_sources", {}).get(name, info["path"]), info)
                    for name, info in raw_manifest["source_files"].items()}
    decoder = None
    if config.get("raw_text_reconstruction") == "verified_archived_tokenizer":
        from tokenizers import Tokenizer
        decoder_path = _checked(config.get("archived_tokenizer", raw_manifest["tokenizer_file"]["path"]),
                                raw_manifest["tokenizer_file"])
        decoder = Tokenizer.from_file(str(decoder_path))
    elif config.get("raw_text_reconstruction") is not None:
        raise ValueError("unsupported original-text reconstruction policy")
    selected = {}
    for split in ("train", "val"):
        for episode in raw[split]:
            origin = episode["origin"]
            key = origin["document_id"]
            info = {"split": split, "group_id": episode["group_id"], "source": episode["source"]}
            if key in selected and selected[key] != info:
                raise ValueError("original document has contradictory source admission")
            selected[key] = info

    overrides = config.get("raw_text_sources", {})
    if not isinstance(overrides, dict) or set(overrides) - source_paths.keys():
        raise ValueError("raw_text_sources must map known frozen source names to original-text archives")
    text_paths = {}
    for name, source_path in source_paths.items():
        inferred = source_path.parent / "selected_texts.jsonl.gz"
        candidate = Path(overrides[name]) if name in overrides else inferred
        if name in overrides or candidate.is_file():
            if not candidate.is_file():
                raise ValueError("original-text archive does not exist: " + str(candidate))
            text_paths[name] = candidate

    def documents():
        seen = set()
        for source, path in source_paths.items():
            original = (archived_source_texts(text_paths[source],
                {identifier for identifier, info in selected.items() if info["source"] == source})
                if source in text_paths else {})
            with path.open(encoding="utf8") as stream:
                for line in stream:
                    row = json.loads(line)
                    identifier = row["id"]
                    if identifier not in selected:
                        continue
                    info, admitted = selected[identifier], admission["documents"].get(identifier)
                    if (identifier in seen or admitted is None or info["source"] != source
                            or admitted["source"] != source or row["source"] != source
                            or row["tokenizer_identity"] != raw_manifest["tokenizer_identity"]
                            or identities.canonical(row["token_ids"]) != admitted["token_sha256"]
                            or len(row["token_ids"]) != admitted["tokens"]
                            or admitted["group_id"] != info["group_id"]):
                        raise ValueError("original document admission, group, or token hash differs")
                    seen.add(identifier)
                    recovery = "verified_archived_tokenizer"
                    if identifier in original:
                        row = attach_archived_text(row, original.pop(identifier))
                        recovery = "original_archived_text"
                    text = recover_source_text(row, decoder)
                    yield {"id": identifier, **info, "text": text,
                           "text_sha256": row["metadata"]["text_sha256"],
                           "normalized_text_sha256": row["metadata"]["normalized_text_sha256"],
                           "text_recovery": recovery}
        if seen != selected.keys():
            raise ValueError("admitted original documents are missing from local frozen sources")

    test, test_receipt = read_test_plan(config["test_plan"], config.get("test_sample"))
    drift, drift_worlds, drift_receipt = read_drift_plan(config)
    if (test.get("split") != "test" or len(test.get("items", [])) != 3095
            or len(drift.get("worlds", [])) != 16):
        raise ValueError("requires the complete frozen TEST and sixteen VAL drift worlds")
    all_worlds = {world["id"]: world for world in worlds}
    for world in drift_worlds:
        previous = all_worlds.setdefault(world["id"], world)
        if previous != world:
            raise ValueError("world identity has conflicting frozen contents")
    if _sha(config["test_worlds"]) != TEST_SOURCE_WORLDS_SHA256:
        raise ValueError("frozen original TEST worlds file SHA256 differs")
    extra_files = {str(config["test_worlds"])}
    if config.get("drift_worlds"):
        extra_files.add(str(config["drift_worlds"]))
    wanted = {item["world_id"] for item in test["items"] + drift["worlds"]}
    for filename in sorted(extra_files):
        with Path(filename).open(encoding="utf8") as stream:
            for line in stream:
                world = json.loads(line)
                if world["id"] in wanted:
                    previous = all_worlds.setdefault(world["id"], world)
                    if previous != world:
                        raise ValueError("world identity has conflicting frozen contents")
    if not wanted <= all_worlds.keys():
        raise ValueError("evaluation plan references an unavailable original world")
    return {"worlds": list(all_worlds.values()), "qa_entries": [item for item in joint["entries"]
            if item["update_kind"] == "qa"], "validation_plan": validation, "test_plan": test,
            "drift_plan": drift, "documents": documents, "entities": exclusions["entities"],
            "max_windows_per_document": raw_manifest["max_windows_per_document"],
            "raw_validation_groups": sorted({row["group_id"] for row in raw["val"]}),
            "receipt": {"reference": receipt, "dataset_sha256": manifest["dataset_sha256"],
                "raw_admission_sha256": _sha(admission_path), "entity_exclusions_sha256": _sha(exclusions_path),
                "raw_text_reconstruction": config.get("raw_text_reconstruction", "original_text"),
                "raw_text_policy": "prefer original archived text; use lossless tokenizer decode only when explicitly enabled and original text is unavailable",
                "raw_text_sources": {name: {"path": str(path.resolve()), "bytes": path.stat().st_size,
                                            "sha256": _sha(path)} for name, path in text_paths.items()},
                "archived_tokenizer_identity": raw_manifest["tokenizer_identity"],
                "archived_tokenizer_file_sha256": raw_manifest["tokenizer_file"]["sha256"],
                "normalization": "CRLF/CR to LF; rstrip each line; strip document",
                "raw_sources": {name: _sha(path) for name, path in source_paths.items()},
                **test_receipt, **drift_receipt,
                "extra_world_files": {path: _sha(path) for path in sorted(extra_files)}}}
