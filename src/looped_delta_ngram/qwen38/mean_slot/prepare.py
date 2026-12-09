"""Offline native tokenization, exact source-count seating and immutable inputs."""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import re
import tempfile
import unicodedata

import numpy as np

from ...common import drift, text
from ...compat.native_inputs import read_frozen_bundle
from .data import FrozenTokenizedData, StreamRecipe, TokenizedQA, TokenizedRaw, TokenizedUpdateStream
from .schedule import QueryBlock, ready_waves


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(",", ":"), allow_nan=False).encode("utf8")).hexdigest()


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _positive(name, value):
    if type(value) is not int or value < 1:
        raise ValueError(name + " must be a positive integer")
    return value


def _immutable_bytes(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError("immutable prepared artifact already has different contents: " + path.name)
        return
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".prepare-", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            if path.read_bytes() != payload:
                raise ValueError("concurrent prepared artifact differs")
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _save(path, value):
    payload = (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("utf8")
    if str(path).endswith(".gz"):
        payload = gzip.compress(payload, mtime=0)
    _immutable_bytes(path, payload)


def _read(path):
    payload = Path(path).read_bytes()
    return json.loads(gzip.decompress(payload) if str(path).endswith(".gz") else payload)


def _family(world):
    family = world["family"].lower()
    if family.startswith("babi"):
        return "babi"
    if family.startswith("controlled") or family in {
            "simple", "simple_color", "broad_color", "latest_value", "many_fact", "multi_attribute", "future_long_niah"}:
        return "controlled"
    if family.startswith("hotpot"):
        return "hotpot"
    raise ValueError("unknown source family: " + world["family"])


def dependency_groups(world):
    """Collect mother groups and nested provenance dependency groups."""
    result = set()
    scalar = {"group_id", "source_group_id", "original_source_group_id", "final_document_group_id",
              "dependency_group_id", "dependent_group_id", "mother_group_id"}
    plural = {"group_ids", "source_group_ids", "dependency_group_ids", "dependent_group_ids",
              "dependency_source_groups", "dependent_source_groups", "mother_group_ids"}
    def visit(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key in scalar and isinstance(item, str) and item:
                    result.add(item)
                elif key in plural and isinstance(item, (list, tuple)):
                    result.update(part for part in item if isinstance(part, str) and part)
                visit(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                visit(item)
    visit(world)
    if not world.get("group_id"):
        raise ValueError("every world requires a mother group")
    return result


def validate_isolation(worlds):
    groups = {split: set() for split in ("train", "val", "test")}
    seen = set()
    for world in worlds:
        if world["id"] in seen or world.get("split") not in groups:
            raise ValueError("world IDs must be unique with explicit TRAIN/VAL/TEST splits")
        seen.add(world["id"])
        groups[world["split"]].update(dependency_groups(world))
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        if groups[left] & groups[right]:
            raise ValueError("mother or dependency source groups leak across " + left + "/" + right)
    return groups


def native_tokenizer_contract(tokenizer, config):
    eos = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if type(eos) is not int or eos < 0 or tokenizer.encode("<|im_end|>", add_special_tokens=False) != [eos]:
        raise ValueError("native tokenizer must expose the chat-template end-of-message token")
    if getattr(tokenizer, "unk_token_id", None) == eos:
        raise ValueError("chat-template EOS cannot be an unknown token")
    vocab = tokenizer.get_vocab()
    if not vocab or any(type(value) is not int or value < 0 for value in vocab.values()):
        raise ValueError("native tokenizer requires an explicit vocabulary")
    files = {}
    if config.get("tokenizer_path"):
        root = Path(config["tokenizer_path"])
        for name in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "special_tokens_map.json"):
            if (root / name).is_file():
                files[name] = file_sha(root / name)
        from ...compat.mean_slot_inputs import TOKENIZER_FILE_SHA256
        if files.get("tokenizer.json") == TOKENIZER_FILE_SHA256:
            raise ValueError("native preparation cannot use the archived reference tokenizer")
    content = {"schema": "native_tokenizer_binding", "eos_token_id": eos,
        "vocabulary_sha256": canonical(vocab), "chat_template": getattr(tokenizer, "chat_template", None),
        "files": files, "revision": config.get("tokenizer_revision")}
    return {**content, "identity_sha256": canonical(content)}


def plan_signature(plan):
    """The exact ready-wave payload used by DistributedTopology.validate_plan."""
    signature, histories = [], {item.id: [] for item in plan.trajectories}
    for wave in ready_waves(plan):
        queries = [item for item in wave if isinstance(item.block, QueryBlock)]
        writes = [item.block for item in wave if not isinstance(item.block, QueryBlock)]
        signature.append((tuple((len(item.block.input_ids) > 1, item.block.target_count > 0,
                                 tuple(histories[item.owner_id])) for item in queries), len(writes)))
        for item in wave:
            histories[item.owner_id].append("query" if isinstance(item.block, QueryBlock) else "write")
    return signature


def verify_collective_alignment(datasets, recipe, planned_endpoint_updates):
    _positive("planned_endpoint_updates", planned_endpoint_updates)
    if len(datasets) != 4:
        raise ValueError("native preparation requires exactly four owner datasets")
    streams = [TokenizedUpdateStream(dataset, recipe) for dataset in datasets]
    digest, kinds = hashlib.sha256(), Counter()
    for step in range(1, planned_endpoint_updates + 1):
        plans = [stream.peek() for stream in streams]
        signatures = [plan_signature(plan) for plan in plans]
        if any(signature != signatures[0] for signature in signatures[1:]):
            raise ValueError("expert owner wave signatures differ at step " + str(step))
        if any(not nonempty or not targets for queries, _ in signatures[0] for nonempty, targets, _ in queries):
            raise ValueError("empty expert query lanes are not permitted")
        if plans[0].kind == "raw":
            worlds = [plan.trajectories[0].world_id for plan in plans]
            if len(set(worlds)) != 4:
                raise ValueError("a raw step repeats a fragment across owner ranks")
        kinds[plans[0].kind] += 1
        digest.update(bytes.fromhex(canonical([step, signatures[0]])))
        for stream in streams:
            stream.commit()
    return {"steps": planned_endpoint_updates, "ranks": 4, "all_wave_signatures_equal": True,
            "signature_sha256": digest.hexdigest(), "updates_by_kind": dict(kinds)}


def bucket_training_records(records, families, *, seed=17, window=128, qa_trajectories_per_update=1):
    """Group equal K, discard only incomplete buckets, then minimize prefix deficits.

    Integer synchronous groups cannot have arbitrary exact real-valued family
    proportions at every prefix. Each choice minimizes the squared discrepancy
    from the original course; the receipt exposes measured prefix error, never
    claims impossible exact proportions. Hash ordering supplies deterministic
    randomness within each composition stratum and each reporting window.
    """
    _positive("qa_trajectories_per_update", qa_trajectories_per_update)
    group_size = 4 * qa_trajectories_per_update
    buckets = defaultdict(list)
    for record in records:
        if not record.source_blocks:
            raise ValueError("every QA trajectory must contain at least one source block")
        buckets[len(record.source_blocks)].append(record)
    totals = Counter(families[record.id] for record in records)
    names = sorted(totals)
    queues, discarded, group_total = defaultdict(list), {}, 0
    for size, values in sorted(buckets.items()):
        values.sort(key=lambda item: (canonical([seed, "bucket", size, item.id]), item.id))
        tail = len(values) % group_size
        discarded[str(size)] = {"input_questions": len(values), "dropped": tail,
            "dropped_ids": [item.id for item in values[len(values) - tail:]] if tail else []}
        for start in range(0, len(values) - tail, group_size):
            group = tuple(values[start:start + group_size])
            vector = tuple(sum(families[item.id] == family for item in group) for family in names)
            queues[vector].append(group)
            group_total += 1
    if not group_total:
        raise ValueError("no complete four-rank QA bucket remains")
    queues = {vector: deque(sorted(groups, key=lambda group: canonical([seed, "group", [q.id for q in group]])))
              for vector, groups in queues.items()}
    count = [0] * len(names)
    result, maximum, windows = [], [0.] * len(names), []
    total = len(records)
    for index in range(group_total):
        def priority(vector):
            errors = [(count[j] + vector[j]) * total - (index + 1) * group_size * totals[name]
                      for j, name in enumerate(names)]
            return (sum(error * error for error in errors),
                canonical([seed, "window", index // window, vector, [q.id for q in queues[vector][0]]]))
        chosen = min(queues, key=priority)
        result.append(queues[chosen].popleft())
        if not queues[chosen]:
            del queues[chosen]
        for j, name in enumerate(names):
            count[j] += chosen[j]
            maximum[j] = max(maximum[j], abs(count[j] - (index + 1) * group_size * totals[name] / total))
        if (index + 1) % window == 0 or index + 1 == group_total:
            windows.append({"qa_steps": index + 1, "cumulative_questions": dict(zip(names, count))})
    receipt = {"seed": seed, "window_steps": window, "original_questions": len(records),
        "retained_questions": group_total * group_size, "synchronous_qa_steps": group_total,
        "buckets": discarded, "original_family_counts": dict(totals),
        "retained_family_counts": dict(zip(names, count)),
        "maximum_absolute_prefix_deviation_questions": dict(zip(names, maximum)),
        "prefix_measurement_scope": "one retained QA pass",
        "prefix_policy": "minimum squared count discrepancy from original proportions; exact integer prefixes are not assumed",
        "windows": windows, "seating_sha256": canonical([[q.id for q in group] for group in result])}
    return result, receipt


def planned_prefix_receipt(seats, families, original_counts, qa_updates):
    """Measure the exact original-proportion discrepancy through every planned QA prefix."""
    group_size = len(seats[0]) if seats else 4
    counts = Counter()
    maximum = {name: 0. for name in original_counts}
    total = sum(original_counts.values())
    for index in range(qa_updates):
        counts.update(families[item.id] for item in seats[index % len(seats)])
        for name, original in original_counts.items():
            maximum[name] = max(maximum[name], abs(counts[name] - (index + 1) * group_size * original / total))
    return {"qa_steps": qa_updates, "question_exposures": group_size * qa_updates,
        "family_exposures": dict(counts), "maximum_absolute_prefix_deviation_questions": maximum,
        "reference_proportions": "original frozen course before bucket-tail removal",
        "includes_all_cyclic_replays": True}


def _normalize_entities(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def _raw_records(bundle, tokenizer, world_groups):
    entities = [_normalize_entities(entity) for entity in bundle["entities"]]
    pattern = re.compile(r"(?<!\w)(?:" + "|".join(re.escape(entity) for entity in sorted(set(entities)) if entity) + r")(?!\w)") if entities else None
    train, validation, seen_documents, rejected = [], defaultdict(list), set(), Counter()
    group_sets, token_sets = {"train": set(), "val": set()}, {"train": set(), "val": set()}
    provenance = []
    for document in bundle["documents"]():
        identity, split, group = document["id"], document["split"], document["group_id"]
        if identity in seen_documents or split not in ("train", "val") or not group:
            raise ValueError("invalid or duplicate admitted natural document")
        seen_documents.add(identity)
        forbidden = world_groups["test"] | (world_groups["val"] if split == "train" else world_groups["train"])
        if group in forbidden:
            raise ValueError("raw source group overlaps a held-out QA mother group")
        group_sets[split].add(group)
        ids = list(tokenizer.encode(document["text"], add_special_tokens=False))
        if any(type(value) is not int or value < 0 or value > np.iinfo(np.int32).max for value in ids):
            raise ValueError("native source tokens must fit nonnegative int32")
        def candidates(starts):
            result = []
            for start in starts:
                chunk = ids[start:start + 2048]
                surface = tokenizer.decode(chunk, skip_special_tokens=False)
                if pattern and pattern.search(_normalize_entities(surface)):
                    rejected["protected_entity_window"] += 1
                    continue
                result.append((start, chunk))
            return result

        primary_starts = range(0, len(ids) - 2047, 2048)
        eligible = candidates(primary_starts)
        fallback = not eligible and len(ids) >= 2048
        shifted_candidates = 0
        if fallback:
            shifted_starts = set(range(128, len(ids) - 2047, 128)) | {len(ids) - 2048}
            shifted_starts.difference_update(primary_starts)
            shifted_candidates = len(shifted_starts)
            eligible = candidates(sorted(shifted_starts))
        eligible.sort(key=lambda pair: canonical([17, "native-raw-window", identity, pair[0]]))
        selected = []
        for start, chunk in eligible:
            if len(selected) >= bundle["max_windows_per_document"]:
                break
            if fallback and any(abs(start - previous) < 2048 for previous, _ in selected):
                continue
            selected.append((start, chunk))
        retained_starts = []
        for start, chunk in selected:
            digest = canonical(chunk)
            if digest in token_sets[split]:
                rejected["duplicate_window"] += 1
                continue
            token_sets[split].add(digest)
            retained_starts.append(start)
            record = {"id": "native-raw:" + canonical([identity, start, start + 2048]),
                "token_ids": chunk, "group_id": group, "source": document["source"], "split": split,
                "origin": {"document_id": identity, "native_token_start": start, "native_token_end": start + 2048,
                    "text_sha256": document["text_sha256"], "normalized_text_sha256": document["normalized_text_sha256"]}}
            (train if split == "train" else validation[group]).append(record)
        provenance.append({"id": identity, "group_id": group, "split": split, "native_tokens": len(ids),
            "eligible_windows": len(eligible), "text_sha256": document["text_sha256"],
            "window_selection": "shifted_fallback" if fallback else "primary_stride",
            "primary_candidates": len(primary_starts), "shifted_candidates": shifted_candidates,
            "selected_native_token_starts": retained_starts,
            "text_recovery": document.get("text_recovery", "original_text")})
    if group_sets["train"] & group_sets["val"] or token_sets["train"] & token_sets["val"]:
        raise ValueError("native raw TRAIN and VAL groups or exact token windows overlap")
    expected = set(bundle["raw_validation_groups"])
    if len(expected) != 24 or set(validation) != expected or any(not values for values in validation.values()):
        raise ValueError("all twenty-four frozen Raw validation groups need an eligible native fragment")
    val = [min(validation[group], key=lambda item: canonical([17, "raw-val", item["id"]])) for group in sorted(expected)]
    train.sort(key=lambda item: canonical([17, "raw-train", item["id"]]))
    remainder = len(train) % 4
    discarded = [item["id"] for item in train[len(train) - remainder:]] if remainder else []
    if remainder:
        train = train[:-remainder]
    if not train:
        raise ValueError("native raw TRAIN needs at least four distinct eligible fragments")
    return train, val, {"documents": provenance, "rejections": dict(rejected), "discarded_rank_tail_ids": discarded,
        "train_fragments": len(train), "validation_fragments": len(val), "max_windows_per_document": bundle["max_windows_per_document"],
        "window_policy": {"tokens": 2048, "primary_stride": 2048, "fallback_stride": 128,
            "fallback_includes_final_contiguous_window": True,
            "fallback_trigger": "no eligible primary window", "entity_filter_unchanged": True,
            "selection": "sha256 order; cap per document; selected fallback windows never overlap"},
        "shifted_fallback_documents": sum(row["window_selection"] == "shifted_fallback" for row in provenance),
        "train_val_group_overlap": 0, "train_val_exact_window_overlap": 0}


def prepare(config, out, tokenizer=None):
    """Build all four native owner streams and verify every planned update on CPU."""
    config = dict(config)
    endpoint = _positive("planned_endpoint_updates", config.get("planned_endpoint_updates"))
    if config.get("seed", 17) != 17 or type(config.get("seed", 17)) is not int or config.get("arm", "R") != "R":
        raise ValueError("native preparation requires the single R arm and seed 17")
    if tokenizer is None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(config["tokenizer_path"], local_files_only=True, trust_remote_code=False)
    tokenizer_binding = native_tokenizer_contract(tokenizer, config)
    eos = tokenizer_binding["eos_token_id"]
    bundle = read_frozen_bundle(config)
    worlds = {world["id"]: world for world in bundle["worlds"]}
    groups = validate_isolation(bundle["worlds"])
    source_cache = {}
    def source(world):
        if world["id"] not in source_cache:
            blocks = text.tokenize_source_blocks(tokenizer, world["blocks"], max_block_tokens=128)
            if not blocks:
                raise ValueError("every native world must contain at least one source block")
            source_cache[world["id"]] = tuple(tuple(block) for block in blocks)
        return source_cache[world["id"]]
    def encode(world, question):
        prompt = text.question_prompt(tokenizer, question["question"], arm="R")
        return text.encode_target(tokenizer, prompt, text.target_text(question, arm="R"), arm="R", eos_token_id=eos)
    question_index = {wid: {question["id"]: question for question in world["questions"]} for wid, world in worlds.items()}
    qa, families = [], {}
    for step, entry in enumerate(bundle["qa_entries"], 1):
        if len(entry["questions"]) != 4:
            raise ValueError("the frozen course requires intact original four-question entries")
        for lane, ref in enumerate(entry["questions"]):
            world = worlds[ref["world_id"]]
            if world["split"] != "train":
                raise ValueError("QA training references a held-out world")
            question = question_index[world["id"]][ref["question_id"]]
            encoded = encode(world, question)
            identifier = "qa:" + str(step) + ":" + str(lane) + ":" + canonical(ref)
            qa.append(TokenizedQA(identifier, world["id"], source(world), tuple(encoded["prompt_ids"]),
                                  tuple(encoded["target_ids"]), question["kind"]))
            families[identifier] = _family(world)
    qa_per_update = _positive("qa_trajectories_per_update", config.get("qa_trajectories_per_update", 1))
    seats, qa_receipt = bucket_training_records(qa, families, qa_trajectories_per_update=qa_per_update)
    raw, raw_val, raw_receipt = _raw_records(bundle, tokenizer, groups)
    for document in raw_receipt["documents"]:
        groups[document["split"]].add(document["group_id"])
    recipe = StreamRecipe(seed=17, order="fixed", exhaustion="cycle", raw_prefix_tokens=128,
                          qa_trajectories_per_update=qa_per_update)
    datasets = [FrozenTokenizedData(
        tuple(item for group in seats for item in group[rank * qa_per_update:(rank + 1) * qa_per_update]),
        tuple(TokenizedRaw(item["id"], tuple(item["token_ids"])) for item in raw[rank::4])) for rank in range(4)]
    alignment = verify_collective_alignment(datasets, recipe, endpoint)
    root = Path(out).resolve()
    files = []
    for rank, dataset in enumerate(datasets):
        name = "rank_" + str(rank) + ".json.gz"
        _save(root / name, {"qa": [item._content() for item in dataset.qa], "raw": [item._content() for item in dataset.raw]})
        files.append(name)

    def evaluation(plan, split):
        result, seen = [], set()
        for item in plan["items"]:
            world = worlds[item["world_id"]]
            question = question_index[world["id"]][item["question_id"]]
            if (world["split"] != split or item["id"] in seen or item.get("world_sha256") != canonical(world)
                    or item.get("question_sha256") != canonical(question)):
                raise ValueError("evaluation identity differs from its frozen plan")
            seen.add(item["id"])
            encoded = encode(world, question)
            result.append({**item, "split": split, "family": world["family"], "kind": question["kind"],
                "group_id": world["group_id"], "reference": question, "stratum": world["family"] + "/" + question["kind"],
                "source_blocks": source(world), "prompt_ids": encoded["prompt_ids"], "target_ids": encoded["target_ids"],
                "eos_token_id": eos})
        return result
    for split, plan in (("val", bundle["validation_plan"]), ("test", bundle["test_plan"])):
        name = split + ".json.gz"
        _save(root / name, evaluation(plan, split))
        files.append(name)
    _save(root / "raw_validation.json.gz", raw_val)
    files.append("raw_validation.json.gz")
    segments = [item["token_ids"][start:start + 128] for item in raw_val for start in range(0, 2048, 128)]
    pool = np.asarray(segments, dtype=np.int32)
    buffer = io.BytesIO()
    np.save(buffer, pool, allow_pickle=False)
    _immutable_bytes(root / "validation.npy", buffer.getvalue())
    manifest = {"schema": "native_natural_pool", "tokenizer": tokenizer_binding,
        "validation": {"segments": len(pool), "tokens": int(pool.size)},
        "outputs": {"validation.npy": {"bytes": (root / "validation.npy").stat().st_size,
                                         "sha256": file_sha(root / "validation.npy")}},
        "groups": sorted(bundle["raw_validation_groups"]), "raw_validation_sha256": file_sha(root / "raw_validation.json.gz")}
    _save(root / "pool_manifest.json", manifest)
    pool, pool_receipt = drift.validate_pool(root / "validation.npy", root / "pool_manifest.json")
    drift_worlds = []
    for item in bundle["drift_plan"]["worlds"]:
        world = worlds[item["world_id"]]
        if canonical(world) != item["world_sha256"] or world["split"] != "val":
            raise ValueError("drift world differs from the frozen validation plan")
        indices = sorted(range(len(pool)), key=lambda index: canonical([17, "drift", world["id"], index]))[:16]
        drift_worlds.append({"world_id": world["id"], "world_sha256": canonical(world), "family": world["family"],
                            "group_id": world["group_id"], "segment_indices": indices})
    plan = {"schema": "natural_drift_plan", "dataset_sha256": bundle["receipt"]["dataset_sha256"],
        "pool_sha256": pool_receipt["sha256"], "pool_manifest_sha256": pool_receipt["manifest_sha256"],
        "pool_segments": len(pool), "segment_tokens": 128, "worlds": drift_worlds,
        "total_segments": len(drift_worlds) * 16, "total_tokens": len(drift_worlds) * 16 * 128}
    plan["plan_sha256"] = canonical(plan)
    records = drift.load_frozen_drift_records(plan, bundle["worlds"], pool, pool_receipt,
                                             dataset_sha256=bundle["receipt"]["dataset_sha256"])
    for record in records:
        record["source_blocks"] = source(worlds[record["world_id"]])
    _save(root / "drift.json.gz", records)
    _save(root / "drift_plan.json", plan)
    files.extend(("validation.npy", "pool_manifest.json", "drift.json.gz", "drift_plan.json"))
    raw_updates = endpoint // 5
    qa_updates = endpoint - raw_updates
    qa_receipt["planned_prefixes"] = planned_prefix_receipt(
        seats, families, qa_receipt["original_family_counts"], qa_updates)
    replay = lambda consumed, capacity: {"consumed": consumed, "single_pass_capacity": capacity,
        "complete_passes": consumed // capacity, "partial_pass_records": consumed % capacity,
        "exact_replay_ratio": {"numerator": consumed, "denominator": capacity}}
    prepared = {"schema": "native_mean_slot_prepared", "arm": "R", "seed": 17,
        "planned_endpoint_updates": endpoint, "tokenizer": tokenizer_binding, "eos_token_id": eos,
        "recipe": recipe.state_dict(), "recipe_sha256": recipe.sha256,
        "dataset_sha256_by_rank": [dataset.sha256 for dataset in datasets],
        "frozen_inputs": bundle["receipt"], "qa": qa_receipt, "raw": raw_receipt,
        "protected_groups": {split: sorted(values) for split, values in groups.items()},
        "isolation": {"train_val_dependency_overlap": 0, "train_test_dependency_overlap": 0, "val_test_dependency_overlap": 0},
        "collective_alignment": alignment,
        "replay_by_rank": {"qa": replay(qa_updates * qa_per_update, len(seats) * qa_per_update),
            "raw": replay(raw_updates, len(raw) // 4)},
        "files": {name: {"sha256": file_sha(root / name), "bytes": (root / name).stat().st_size} for name in files}}
    prepared["binding_sha256"] = canonical(prepared)
    _save(root / "prepared.json", prepared)
    return prepared


@dataclass(frozen=True)
class PreparedRank:
    root: Path
    rank: int
    prepared: dict
    data: FrozenTokenizedData
    recipe: StreamRecipe
    stream: TokenizedUpdateStream


def read_prepared(out):
    root = Path(out).resolve()
    prepared = _read(root / "prepared.json")
    if (prepared.get("schema") != "native_mean_slot_prepared"
            or prepared.get("binding_sha256") != canonical({k: v for k, v in prepared.items() if k != "binding_sha256"})):
        raise ValueError("prepared manifest identity differs")
    for name, info in prepared["files"].items():
        if Path(name).name != name or not name or name in (".", ".."):
            raise ValueError("prepared artifact path must be a local basename")
        path = root / name
        if path.stat().st_size != info["bytes"] or file_sha(path) != info["sha256"]:
            raise ValueError("prepared artifact bytes or SHA256 differ: " + name)
    return prepared


def load_prepared(out, rank):
    if type(rank) is not int or not 0 <= rank < 4:
        raise ValueError("native owner rank must be in zero through three")
    root = Path(out).resolve()
    prepared = read_prepared(root)
    value = _read(root / ("rank_" + str(rank) + ".json.gz"))
    dataset = FrozenTokenizedData(tuple(TokenizedQA(**item) for item in value["qa"]),
                                 tuple(TokenizedRaw(**item) for item in value["raw"]))
    qa_per_update = _positive("qa_trajectories_per_update",
                              prepared.get("recipe", {}).get("qa_trajectories_per_update", 1))
    recipe = StreamRecipe(seed=17, order="fixed", exhaustion="cycle", raw_prefix_tokens=128,
                          qa_trajectories_per_update=qa_per_update)
    if (dataset.sha256 != prepared["dataset_sha256_by_rank"][rank] or recipe.sha256 != prepared["recipe_sha256"]
            or recipe.state_dict() != prepared["recipe"]):
        raise ValueError("prepared owner dataset or recipe differs")
    return PreparedRank(root, rank, prepared, dataset, recipe, TokenizedUpdateStream(dataset, recipe))


def load_evaluation_records(out, split):
    split = {"VAL320": "val", "TEST3095": "test"}.get(split, split)
    if split not in ("val", "test"):
        raise ValueError("evaluation split must be val or test")
    read_prepared(out)
    return _read(Path(out) / (split + ".json.gz"))


def load_drift_records(out):
    read_prepared(out)
    return _read(Path(out) / "drift.json.gz")


def load_raw_validation_records(out):
    read_prepared(out)
    return _read(Path(out) / "raw_validation.json.gz")
