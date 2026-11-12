"""Freeze a source-only TRAIN natural pool before common-question pairing.

No questions, gold, support labels, filter outputs, or model are consulted.
Choose the first declared number of distinct verified Hotpot TRAIN source
groups in the frozen file order, exclude every synthetic TRAIN name, retain
all origins of each duplicate sentence, then take the fixed-seed hash prefix.
This prepares an offline donor pool, never a formal mixed training dataset.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
TITLE_NORMALIZATION = "unicode_nfkc_casefold_whitespace_v1"
NAME_MATCHING = "unicode_nfkc_casefold_whitespace_whole_name_v1"


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def file_sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            result.update(block)
    return result.hexdigest()


def verified_file(path, expected):
    path = Path(path)
    if (not path.is_file() or path.stat().st_size != expected["bytes"]
            or file_sha(path) != expected["sha256"]):
        raise ValueError("input bytes differ from the frozen source manifest: " + str(path))
    return {"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": expected["sha256"]}


def normalize_title(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("title/name must be a nonblank string")
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def name_matcher(names):
    normalized = sorted({normalize_title(name) for name in names}, key=lambda item: (-len(item), item))
    if not normalized:
        raise ValueError("empty protected TRAIN name pool")
    return re.compile(r"(?<!\w)(?:" + "|".join(re.escape(name) for name in normalized) + r")(?!\w)")


def matching_names(text, matcher):
    normalized = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
    return sorted({match.group() for match in matcher.finditer(normalized)})


def load_train_names(path, manifest):
    identity = verified_file(path, manifest["sources"]["retained_name_pools"])
    entries = json.loads(Path(path).read_text(encoding="utf-8"))["pools"]["train"]
    names = [entry["name"] if isinstance(entry, dict) else entry for entry in entries]
    if (not names or any(not isinstance(name, str) or not name.strip() or name != name.strip()
                         or any(char in name for char in "\r\n\t") for name in names)
            or len(set(names)) != len(names)):
        raise ValueError("invalid or duplicate protected TRAIN names")
    return sorted(names), {**identity, "pool": "train", "count": len(names),
                          "sorted_names_sha256": digest(sorted(names)), "matching": NAME_MATCHING}


def source_projection(row):
    """Allowlisted public fields only; no access to questions or label metadata."""
    if row.get("family") != "hotpotqa" or row.get("split") != "train":
        return None
    meta = row["metadata"]
    source_id = meta["source_id"]
    if (meta.get("official_split") != "train" or row.get("group_id") != "hotpot:" + source_id
            or row.get("variant") != "base"):
        raise ValueError("natural sources require original official/world TRAIN Hotpot groups")
    paragraphs = meta["paragraphs"]
    origin_titles = [p["title"] for p in paragraphs]
    if not origin_titles or any(not isinstance(title, str) or not title.strip() for title in origin_titles):
        raise ValueError("invalid public paragraph titles")
    flattened = [(p["title"], index, sentence) for p in paragraphs
                 for index, sentence in enumerate(p["sentences"])]
    expected = [f"{title}: {sentence}" for title, _, sentence in flattened]
    if row.get("blocks") != expected or any(not isinstance(text, str) or not text.strip() for text in expected):
        raise ValueError("natural blocks differ from the complete public paragraph projection")
    return {"source_id": source_id, "source_group_id": row["group_id"],
        "source_world_id": row["id"], "official_split": "train", "split": "train",
        "origin_titles": origin_titles, "blocks": expected,
        "block_locations": [{"origin_title": title, "sentence_index": index} for title, index, _ in flattened],
        "source_record_sha256": meta.get("source_record_sha256"),
        "source_file_sha256": meta.get("source_file_sha256"), "source_revision": meta.get("source_revision")}


def select_source_groups(rows, limit=64):
    if type(limit) is not int or limit < 1:
        raise ValueError("source group limit must be positive")
    selected, by_group = [], {}
    for row in rows:
        source = source_projection(row)
        if source is None:
            continue
        group = source["source_group_id"]
        if group in by_group:
            if digest(source["blocks"]) != digest(by_group[group]["blocks"]):
                raise ValueError("one original source group has conflicting public text")
            continue
        selected.append(source)
        by_group[group] = source
        if len(selected) == limit:
            break
    if not selected:
        raise ValueError("no eligible official/world TRAIN source groups")
    return selected


def make_pool(sources, names, *, seed=17, sentence_limit=256):
    if type(sentence_limit) is not int or sentence_limit < 1:
        raise ValueError("sentence limit must be positive")
    matcher = name_matcher(names)
    unique, rejected_names = {}, Counter()
    examined = rejected = 0
    for source in sources:
        for index, (text, location) in enumerate(zip(source["blocks"], source["block_locations"])):
            examined += 1
            matches = matching_names(text, matcher)
            if matches:
                rejected += 1
                rejected_names.update(matches)
                continue
            text_hash = digest(text)
            origin = {key: source[key] for key in ("source_id", "source_group_id", "source_world_id",
                "official_split", "split", "origin_titles", "source_record_sha256", "source_file_sha256", "source_revision")}
            origin.update(source_block_index=index, **location)
            item = unique.setdefault(text_hash, {"schema": "v7_natural_source_sentence_v1",
                "id": "v7:natural:" + text_hash, "split": "train",
                "text": text, "text_sha256": text_hash, "origins": []})
            item["origins"].append(origin)
    ordered = sorted(unique.values(), key=lambda item: (digest([seed, item["text_sha256"]]), item["id"]))
    selected = ordered[:sentence_limit]
    for item in selected:
        item["origins"].sort(key=lambda origin: (origin["source_group_id"], origin["source_world_id"], origin["source_block_index"]))
        item["source_group_ids"] = sorted({origin["source_group_id"] for origin in item["origins"]})
        item["source_world_ids"] = sorted({origin["source_world_id"] for origin in item["origins"]})
        item["origin_titles"] = sorted({title for origin in item["origins"] for title in origin["origin_titles"]})
        item["normalized_origin_titles"] = sorted({normalize_title(title) for title in item["origin_titles"]})
    if any(matching_names(item["text"], matcher) for item in selected):
        raise AssertionError("protected TRAIN name remains in natural pool")
    exclusions = {"schema": "v7_natural_pool_common_exclusions_v1", "title_normalization": TITLE_NORMALIZATION,
        "source_group_ids": sorted({group for item in selected for group in item["source_group_ids"]}),
        "source_ids": sorted({origin["source_id"] for item in selected for origin in item["origins"]}),
        "origin_titles": sorted({title for item in selected for title in item["origin_titles"]}),
        "normalized_origin_titles": sorted({title for item in selected for title in item["normalized_origin_titles"]}),
        "policy": "exclude common candidates sharing any source group or normalized origin title with this entire frozen pool; do not change frozen filter outputs"}
    counts = {"source_groups_considered": len(sources), "source_sentence_occurrences": examined,
        "occurrences_excluded_by_train_name": rejected, "eligible_unique_sentences": len(ordered),
        "selected_sentences": len(selected), "selected_sentence_origin_occurrences": sum(len(x["origins"]) for x in selected),
        "selected_origin_source_groups": len(exclusions["source_group_ids"]),
        "selected_origin_titles": len(exclusions["origin_titles"]),
        "selected_sentences_with_multiple_origins": sum(len(x["origins"]) > 1 for x in selected),
        "protected_name_hits_in_selected_text": 0,
        "excluded_name_occurrence_counts": dict(sorted(rejected_names.items()))}
    return selected, exclusions, counts


def check_source_generator_names(names, *, seed=17, world_count=400):
    """Exercise only source_graph; no retention fixtures or question builder."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from prepare_v7_sample import source_graph
    allowed, used, signatures = set(names), set(), []
    for index in range(world_count):
        graph = source_graph(names, seed=seed, index=index)
        identities = {graph[key] for key in ("focal_entity", "decoy_entity", "absent_entity")}
        identities.update(event["entity"] for event in graph["events"])
        if not identities <= allowed:
            raise ValueError("sample source generator uses a name outside the protected TRAIN pool")
        used.update(identities)
        signatures.append(digest(graph))
    return {"world_count": world_count, "all_source_and_potential_absent_names_protected": True,
        "distinct_generated_names": len(used), "source_graphs_sha256": digest(signatures),
        "sample_source_code_sha256": file_sha(ROOT / "scripts/prepare_v7_sample.py"),
        "questions_built": False, "retention_rows_read": False, "source_worlds_written": False}


def load_pool(pool_directory, *, expected_name_pool_sha=None):
    """Return rows, identity, excluded group IDs, and normalized title keys.

    This is the public sample/capacity adapter. It does not import the sample
    builder or read retention outputs, and never modifies any filter artifact.
    """
    folder = Path(pool_directory)
    manifest_path = folder / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "v7_natural_train_pool_v1" or manifest.get("status") != "complete":
        raise ValueError("natural pool is not complete")
    name_pool_sha = manifest["sources"]["protected_names"]["sha256"]
    if expected_name_pool_sha is not None and expected_name_pool_sha != name_pool_sha:
        raise ValueError("natural pool protected a different synthetic TRAIN name inventory")
    for filename in ("sentences.jsonl", "common_exclusions.json", "source_selection.json"):
        verified_file(folder / filename, manifest["files"][filename])
    exclusions = json.loads((folder / "common_exclusions.json").read_text(encoding="utf-8"))
    if (exclusions.get("schema") != "v7_natural_pool_common_exclusions_v1"
            or exclusions.get("title_normalization") != TITLE_NORMALIZATION):
        raise ValueError("natural/common title normalization differs")
    with (folder / "sentences.jsonl").open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if (len(rows) != manifest["counts"]["selected_sentences"]
            or len({row["id"] for row in rows}) != len(rows)):
        raise ValueError("natural pool row count or identities differ")
    groups, titles, raw_titles, source_ids = set(), set(), set(), set()
    for row in rows:
        if (row.get("schema") != "v7_natural_source_sentence_v1" or row.get("split") != "train"
                or row.get("text_sha256") != digest(row["text"])
                or row.get("id") != "v7:natural:" + digest(row["text"]) or not row.get("origins")):
            raise ValueError("natural pool sentence identity/provenance differs")
        for origin in row["origins"]:
            if (origin.get("split") != "train" or origin.get("official_split") != "train"
                    or origin.get("source_group_id") != "hotpot:" + origin["source_id"]):
                raise ValueError("natural pool origin is not an original TRAIN source group")
        row_groups = {origin["source_group_id"] for origin in row["origins"]}
        row_worlds = {origin["source_world_id"] for origin in row["origins"]}
        row_titles = {title for origin in row["origins"] for title in origin["origin_titles"]}
        normalized = {normalize_title(title) for title in row_titles}
        if (set(row["source_group_ids"]) != row_groups or set(row["source_world_ids"]) != row_worlds
                or set(row["origin_titles"]) != row_titles
                or set(row["normalized_origin_titles"]) != normalized):
            raise ValueError("natural pool lost a duplicate sentence origin group/title")
        groups.update(row_groups)
        titles.update(normalized)
        raw_titles.update(row_titles)
        source_ids.update(origin["source_id"] for origin in row["origins"])
    if (groups != set(exclusions["source_group_ids"]) or titles != set(exclusions["normalized_origin_titles"])
            or raw_titles != set(exclusions["origin_titles"]) or source_ids != set(exclusions["source_ids"])):
        raise ValueError("natural pool common-exclusion set differs from all sentence origins")
    identity = {"directory": str(folder.resolve()), "manifest_sha256": file_sha(manifest_path),
        "sentences_sha256": file_sha(folder / "sentences.jsonl"),
        "exclusions_sha256": file_sha(folder / "common_exclusions.json"), "seed": manifest["seed"],
        "sentence_count": len(rows), "title_normalization": TITLE_NORMALIZATION,
        "name_pool_sha256": name_pool_sha, "source_group_count": len(groups), "origin_title_count": len(titles)}
    return rows, identity, groups, titles


def load_common_exclusions(pool_directory, *, expected_name_pool_sha=None):
    _, identity, groups, titles = load_pool(pool_directory, expected_name_pool_sha=expected_name_pool_sha)
    return groups, titles, identity


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def prepare_pool(worlds_path, source_manifest, name_pool, out, *, seed=17, source_limit=64, sentence_limit=256):
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    manifest = json.loads(Path(source_manifest).read_text(encoding="utf-8"))
    source_identity = verified_file(worlds_path, manifest["files"][Path(worlds_path).name])
    names, name_identity = load_train_names(name_pool, manifest)
    with Path(worlds_path).open(encoding="utf-8") as stream:
        sources = select_source_groups((json.loads(line) for line in stream if line.strip()), limit=source_limit)
    sentences, exclusions, counts = make_pool(sources, names, seed=seed, sentence_limit=sentence_limit)
    generator_check = check_source_generator_names(names, seed=seed)
    out.mkdir(parents=True)
    with (out / "sentences.jsonl").open("x", encoding="utf-8") as stream:
        for row in sentences:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    write_json(out / "common_exclusions.json", exclusions)
    write_json(out / "source_selection.json", [{key: value for key, value in source.items()
        if key not in ("blocks", "block_locations")} for source in sources])
    result = {"schema": "v7_natural_train_pool_v1", "status": "complete", "seed": seed,
        "requested_source_limit": source_limit, "requested_sentence_limit": sentence_limit,
        "requested_limits_met": len(sources) == source_limit and len(sentences) == sentence_limit,
        "counts": counts, "sources": {"train_worlds": source_identity,
            "source_manifest": {"path": str(Path(source_manifest).resolve()), "sha256": file_sha(source_manifest)},
            "protected_names": name_identity}, "source_generator_name_check": generator_check,
        "selection": {"sources": "first N distinct eligible official/world TRAIN Hotpot source groups in frozen file order",
            "sentences": "after global TRAIN-name exclusion and exact-text deduplication, ascending sha256([seed, text_sha256]); first requested count",
            "text_sha256": "SHA256 of canonical JSON string, matching v7_capacity_audit.digest",
            "name_matching": NAME_MATCHING, "duplicate_origins": "retain every occurrence within the selected source groups",
            "title_normalization": TITLE_NORMALIZATION, "retry_or_refill_from_later_sources": False},
        "input_fields_used": ["id", "group_id", "split", "family", "variant", "blocks",
            "metadata.source_id", "metadata.official_split", "metadata.paragraphs", "metadata.source_record_sha256",
            "metadata.source_file_sha256", "metadata.source_revision", "name_pool.pools.train"],
        "questions_or_gold_used": False, "filter_outputs_read": False, "model_calls": 0, "gpu_used": False,
        "formal_worlds_written": False, "ready_for_training": False, "append_mix_performed": False,
        "dependency_policy": "all selected natural origin groups/titles remain TRAIN dependencies; later appended variants preserve base group and union donor dependencies",
        "files": {name: {"bytes": (out / name).stat().st_size, "sha256": file_sha(out / name)} for name in
            ("sentences.jsonl", "common_exclusions.json", "source_selection.json")},
        "source_code_sha256": file_sha(__file__)}
    write_json(out / "manifest.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worlds", type=Path, default=ROOT / "data/v5_rerun_20261102/train.jsonl")
    parser.add_argument("--source-manifest", type=Path, default=ROOT / "data/v5_rerun_20261102/manifest.json")
    parser.add_argument("--name-pool", type=Path, default=ROOT / "results/backattn_zero_check_20261029/dataset.json")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--source-limit", type=int, default=64)
    parser.add_argument("--sentence-limit", type=int, default=256)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    receipt = prepare_pool(args.worlds, args.source_manifest, args.name_pool, args.out,
                           seed=args.seed, source_limit=args.source_limit, sentence_limit=args.sentence_limit)
    print(json.dumps({"out": str(args.out.resolve()), "limits_met": receipt["requested_limits_met"],
        **{key: receipt["counts"][key] for key in ("source_groups_considered", "selected_sentences",
             "selected_origin_source_groups", "selected_origin_titles", "occurrences_excluded_by_train_name")}}))


if __name__ == "__main__":
    main()
