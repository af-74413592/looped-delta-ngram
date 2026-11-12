"""CPU-only, source-selected natural pressure prefixes for frozen V7 worlds.

Selection sees only public source identity, split, family and complete blocks.
Gold/query checks happen after a fixed prefix has been selected; a failed check
rejects that prefix and never retries with more convenient filler sentences.
"""
from __future__ import annotations

from collections import Counter
import copy
import re
import unicodedata

from v7_capacity_audit import BANDS, ReferenceTable, FrequencyView, digest, strip_private
from v7_text_contract import tokenize_source_blocks
from v7_question_contract import render_babi_question, resolve_babi_query, validate_controlled_surface

SCHEMA = "v7_pressure_source_interleaved_v2"
POOL_SCHEMA = "v7_natural_40m_sentence_v1"
CONTROLLED = {"controlled_relation_time", "simple_color", "broad_color", "multi_attribute", "many_fact", "latest_value"}
BABI = {"babi_qa1", "babi_qa2"}


def source_projection(world):
    """The complete allowlist used by pressure planning; never access labels."""
    source = {key: world[key] for key in ("id", "group_id", "split", "family", "blocks")}
    if (source["split"] not in ("train", "val", "test") or not isinstance(source["blocks"], list)
            or not source["blocks"] or any(not isinstance(text, str) or not text.strip() for text in source["blocks"])):
        raise ValueError("pressure source requires a split and nonempty complete public blocks")
    if source["family"] not in CONTROLLED | BABI | {"hotpotqa"}:
        raise ValueError("unsupported pressure-source family")
    return source


class _FrequencyAdapter:
    """Report missing extract entries as unavailable, never as a zero df."""
    def __init__(self, original):
        self.original = original if hasattr(original, "status") else FrequencyView(
            original.documents, original.counts, original.tracked_keys,
            getattr(original, "vocabulary_sha256", None))
        self.counts = self.original.counts
        self.missing = {}

    def status(self, key):
        key = tuple(key)
        try:
            result = self.original.status(key)
        except KeyError:
            self.missing[key] = "absent_from_frequency_extract"
            return "untracked"
        if result == "untracked":
            self.missing[key] = "not_counted_in_frequency_table"
        return result

    def probability(self, key):
        return self.original.probability(key)


def _ordered_candidates(source, candidates, seed):
    base_hash = digest(source["blocks"])
    existing = {digest(text) for text in source["blocks"]}
    rows, seen_ids, seen_hashes, excluded = [], set(), set(), Counter()
    for candidate in candidates:
        if candidate.get("schema") != POOL_SCHEMA:
            raise ValueError("pressure fillers require the formal 40M sentence schema")
        identifier, text = candidate.get("id"), candidate.get("text")
        if (not isinstance(identifier, str) or not identifier or not isinstance(text, str) or not text.strip()
                or candidate.get("text_sha256") != digest(text) or not candidate.get("origins")):
            raise ValueError("invalid natural sentence identity or provenance")
        if identifier in seen_ids or candidate["text_sha256"] in seen_hashes:
            raise ValueError("natural pool must contain unique sentence IDs and exact text")
        seen_ids.add(identifier)
        seen_hashes.add(candidate["text_sha256"])
        groups = {origin["source_group_id"] for origin in candidate["origins"]}
        documents = {origin["source_document_id"] for origin in candidate["origins"]}
        if (groups != set(candidate["source_group_ids"]) or documents != set(candidate["source_document_ids"])
                or any(origin["filler_split"] != candidate["split"] for origin in candidate["origins"])):
            raise ValueError("natural sentence lost a source origin or crosses filler splits")
        if candidate["split"] != source["split"]:
            excluded["different_split"] += 1
        elif candidate["text_sha256"] in existing:
            excluded["exact_base_text"] += 1
        elif source["group_id"] in groups:
            excluded["same_source_group"] += 1
        else:
            rows.append(candidate)
    rows.sort(key=lambda row: (digest([seed, base_hash, row["text_sha256"]]), row["id"]))
    return rows, dict(excluded)


def _valid_snapshot(snapshot):
    if (not snapshot["reference_history_frequency_complete"] or
            not snapshot["frequency_coverage"]["runtime_frequency_compatible_for_all_writes"]):
        return False
    if snapshot["band"] in BANDS[:2]:
        return snapshot["nonbinding_control_valid"]
    return snapshot["band"] in BANDS[2:]


def _source_events(source):
    """Public event fragments; concatenating each original block is exact."""
    events = []
    for block_index, block in enumerate(source["blocks"]):
        if source["family"] not in BABI:
            events.append({"text": block, "block_index": block_index})
            continue
        pieces, pending = [], ""
        for line in block.splitlines(keepends=True):
            if line.strip():
                pieces.append(pending + line)
                pending = ""
            elif pieces:
                pieces[-1] += line
            else:
                pending += line
        if pending:
            if not pieces:
                raise ValueError("bAbI source block contains no public event")
            pieces[-1] += pending
        if "".join(pieces) != block:
            raise AssertionError("event decomposition changed original bytes")
        events.extend({"text": text, "block_index": block_index} for text in pieces)
    return events


def interleave_source_blocks(world, additions, *, seed=17):
    """Stable source-only placement, without inspecting questions or metadata.

    Packed bAbI blocks split only where a filler is inserted. The index map
    reconstructs every original block exactly, including its line endings.
    Every candidate keeps its gap and same-gap order when a prefix grows.
    """
    source = source_projection(world)
    events = _source_events(source)
    base_hash = digest(source["blocks"])
    by_gap = {}
    for candidate in additions:
        rank = digest(["v7_source_interleave_gap_v2", seed, base_hash, candidate["text_sha256"]])
        gap = 1 + int(rank, 16) % (len(events) - 1) if len(events) > 1 else int(rank, 16) % 2
        order = (digest([seed, base_hash, candidate["text_sha256"]]), candidate["id"])
        by_gap.setdefault(gap, []).append((order, candidate))
    blocks, mapping, insertions = [], [[] for _ in source["blocks"]], []
    pending, pending_block = [], None

    def flush():
        nonlocal pending, pending_block
        if pending:
            mapping[pending_block].append(len(blocks))
            blocks.append("".join(pending))
            pending, pending_block = [], None

    for gap in range(len(events) + 1):
        if gap in by_gap:
            flush()
            for _, candidate in sorted(by_gap[gap], key=lambda item: item[0]):
                insertions.append({"sentence_id": candidate["id"], "text_sha256": candidate["text_sha256"],
                    "gap_after_event_count": gap, "output_block_index": len(blocks),
                    "strictly_between_original_events": 0 < gap < len(events)})
                blocks.append(candidate["text"])
        if gap < len(events):
            event = events[gap]
            if pending_block != event["block_index"]:
                flush()
                pending_block = event["block_index"]
            pending.append(event["text"])
    flush()
    if ["".join(blocks[index] for index in indices) for indices in mapping] != source["blocks"]:
        raise AssertionError("interleaving cannot reconstruct the original source blocks")
    return blocks, {"base_source_block_index_map": mapping,
        "base_source_block_indices": [index for indices in mapping for index in indices],
        "inserted_source_block_indices": [item["output_block_index"] for item in insertions],
        "insertions": insertions, "base_source_event_count": len(events),
        "placement_rule": "fixed source/candidate hash gap strictly between original events; single-event source uses a fixed boundary fallback",
        "single_event_boundary_fallback": len(events) == 1 and bool(additions),
        "source_order_and_bytes_preserved": True}


def _replay_source(source, additions, tokenizer, normalizer, view, *, seed, buckets):
    blocks, layout = interleave_source_blocks(source, additions, seed=seed)
    table = ReferenceTable(normalizer, buckets)
    natural_indices = set(layout["inserted_source_block_indices"])
    for index, block in enumerate(blocks):
        for ids in tokenize_source_blocks(tokenizer, [block], max_block_tokens=128):
            table.write(ids, "natural" if index in natural_indices else "base", frequencies=view)
    return table, strip_private(table.snapshot(view, top_n=0)), blocks, layout


def plan_pressure_sources(world, candidates, tokenizer, normalizer, frequencies, *,
                          seed=17, max_added=128, buckets=16384):
    """Return first qualified complete-sentence prefixes in four reference F bands.

    This function intentionally accepts a world without a questions field.
    Source-equivalent worlds receive the same filler sequence even when their
    IDs, questions, labels or support annotations differ.
    """
    if type(seed) is not int or type(max_added) is not int or max_added < 0 or type(buckets) is not int or buckets < 1:
        raise ValueError("invalid deterministic pressure settings")
    source = source_projection(world)
    identity = getattr(frequencies, "vocabulary_sha256", None)
    if identity is not None and identity != normalizer.vocabulary_fingerprint():
        raise ValueError("frequency/tokenizer vocabulary identity differs")
    view = _FrequencyAdapter(frequencies)
    base_tokens = tokenize_source_blocks(tokenizer, source["blocks"], max_block_tokens=128)
    table, baseline, _, layout = _replay_source(source, [], tokenizer, normalizer, view, seed=seed, buckets=buckets)
    baseline_trace = copy.deepcopy(table.block_frequency_trace)
    variants, added_ids, sentence_trace = {}, [], []

    def register(snapshot):
        if _valid_snapshot(snapshot) and snapshot["band"] not in variants:
            variants[snapshot["band"]] = {"added_sentence_ids": list(added_ids),
                "added_sentences": len(added_ids), "reference": snapshot,
                "reference_all_block_trace": copy.deepcopy(table.block_frequency_trace),
                "interleaving": copy.deepcopy(layout)}

    register(baseline)
    if source["family"] == "hotpotqa":
        ordered, excluded = [], {}
        stop = "hotpot_preserved_without_mixing"
    else:
        ordered, excluded = _ordered_candidates(source, candidates, seed)
        stop = "candidate_prefix_exhausted"
        if baseline["F"] is not None and baseline["F"] > 20:
            stop = "base_already_above_20"
        else:
            for prefix_size, candidate in enumerate(ordered[:max_added], 1):
                added_ids.append(candidate["id"])
                table, snapshot, _, layout = _replay_source(source, ordered[:prefix_size], tokenizer,
                    normalizer, view, seed=seed, buckets=buckets)
                sentence_trace.append({"sentence_id": candidate["id"], "added_sentences": len(added_ids),
                    **{key: snapshot[key] for key in ("F", "band", "max_F_over_source_blocks", "rows", "token_blocks")},
                    "qualified_band_prefix": _valid_snapshot(snapshot),
                    "interleaving_sha256": digest(layout)})
                register(snapshot)
                if snapshot["F"] is not None and snapshot["F"] > 20:
                    stop = "first_complete_sentence_prefix_above_20"
                    break
            else:
                if len(ordered) > max_added:
                    stop = "declared_max_added_reached"
    final = strip_private(table.snapshot(view, top_n=0))
    missing = [{"key": list(key), "reason": reason} for key, reason in sorted(view.missing.items())]
    return {"schema": SCHEMA, "status": "complete" if not missing else "frequency_coverage_incomplete",
        "base_world_id": source["id"], "base_group_id": source["group_id"], "split": source["split"],
        "family": source["family"], "base_source_sha256": digest(source["blocks"]),
        "base_source_tokens_sha256": digest(base_tokens), "base_source_blocks": len(source["blocks"]),
        "seed": seed, "buckets": buckets, "max_added": max_added,
        "ordering": "sha256([seed,sha256(raw complete source blocks),candidate text sha256]), then candidate ID",
        "placement": "source-only fixed hash between original events; replay each complete interleaved prefix from an empty reference table",
        "baseline_all_block_trace": baseline_trace,
        "candidate_order_sha256": digest([row["id"] for row in ordered]),
        "eligible_candidates": len(ordered), "candidate_exclusions": excluded,
        "baseline": baseline, "first_prefix_by_band": variants,
        "unreached_bands": [band for band in BANDS if band not in variants],
        "added_sentence_order": added_ids, "sentence_prefix_trace": sentence_trace,
        "reference_all_block_trace": copy.deepcopy(table.block_frequency_trace),
        "final": final, "missing_frequency_keys": missing, "stop_reason": stop,
        "question_gold_or_support_used_for_selection": False, "learned_mask_applied": False,
        "budget": 10, "frequency_is_reference_pressure_not_fact_capacity": True}


def _babi_lines(blocks):
    return [line.strip() for block in blocks for line in block.splitlines() if line.strip()]


def adapt_original_babi_world(world):
    """Explicitly adapt only original official question grammar, outside planning.

    The regex extracts a target, not an answer. Answers come from the complete
    public event simulation, and existing independent gold must agree.
    """
    if world["family"] not in BABI:
        raise ValueError("official question adapter requires QA1 or QA2")
    result = copy.deepcopy(world)
    task = world["family"]
    pattern = r"Where is (\w+)\?" if task == "babi_qa1" else r"Where is the (\w+)\?"
    for question in result["questions"]:
        if question["kind"] == "common":
            continue
        if "query" not in question:
            original = question.get("original_question", question["question"])
            match = re.fullmatch(pattern, original.strip())
            if match is None:
                raise ValueError("only original official Where is question syntax can be adapted")
            question["query"] = {"entity": match.group(1), "relation": "location", "time": "latest",
                "target_kind": "person" if task == "babi_qa1" else "object"}
            question.setdefault("original_question", original)
            question.setdefault("semantic_group_id", question["id"])
        render_babi_question(question["query"], task=task, split=world["split"], template_id="T1", scoped=True)
        if resolve_babi_query(_babi_lines(world["blocks"]), question["query"], task=task) != question["answer"]:
            raise ValueError("official bAbI source simulation disagrees with independent gold")
    result.setdefault("metadata", {})["babi_query_adapter"] = {
        "schema": "v7_original_babi_query_adapter_v1", "source_gold_verified": True,
        "source_changed": False, "question_wording_changed": False}
    return result


def _entity_hits(text, entities):
    normalized = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
    return [entity for entity in sorted(entities) if re.search(r"(?<!\w)" + re.escape(
        " ".join(unicodedata.normalize("NFKC", entity).casefold().split())) + r"(?!\w)", normalized)]


def _remapped_questions(original, mapping):
    questions = copy.deepcopy(original["questions"])
    for question in questions:
        if "support_block_indices" not in question:
            continue
        old = question["support_block_indices"]
        if any(type(index) is not int or not 0 <= index < len(mapping) for index in old):
            raise ValueError("support index lies outside original source")
        question["original_support_block_indices"] = list(old)
        question["support_block_indices"] = list(dict.fromkeys(index for old_index in old for index in mapping[old_index]))
    return questions


def _validate_selected_world(original, result, additions, layout):
    """Post-selection checks cannot choose, skip, reorder or refill candidates."""
    mapping = layout["base_source_block_index_map"]
    reconstructed = ["".join(result["blocks"][index] for index in indices) for indices in mapping]
    if reconstructed != original["blocks"] or result["questions"] != _remapped_questions(original, mapping):
        raise AssertionError("pressure mixing altered original source or questions")
    protected = set()
    for event in original.get("metadata", {}).get("source_events", []):
        protected.add(event["entity"])
    if original["family"] in BABI:
        for line in _babi_lines(original["blocks"]):
            match = re.fullmatch(r"(.+?) (?:moved|journeyed|travelled|went|went back) to the (\w+)\.", line)
            interaction = re.fullmatch(r"(.+?) (?:took|got|grabbed|picked up|left|discarded|dropped|put down) the (\w+)(?: there)?\.", line)
            if match:
                protected.add(match.group(1))
            elif interaction:
                protected.update(interaction.groups())
            else:
                raise ValueError("unrecognized original bAbI event")
    verified = 0
    for question in original["questions"]:
        if question["kind"] == "common":
            continue
        query = question.get("query")
        if query is not None:
            protected.add(query["entity"].removeprefix("the "))
        if original["family"] in BABI:
            if query is None:
                raise ValueError("adapt original bAbI questions before pressure mixing")
            render_babi_question(query, task=original["family"], split=original["split"], template_id="T1", scoped=True)
            if resolve_babi_query(_babi_lines(original["blocks"]), query, task=original["family"]) != question["answer"]:
                raise ValueError("bAbI source simulation disagrees with independent gold")
            surface = question.get("question_surface")
            if surface:
                text, expected = render_babi_question(query, task=original["family"], split=original["split"],
                    template_id=surface["template_id"], scoped=surface["scoped"], synonym_index=surface["synonym_index"])
                if text != question["question"] or expected != surface:
                    raise ValueError("rewritten bAbI surface differs from structured query")
            verified += 1
        elif original["family"] == "controlled_relation_time":
            from prepare_v7_sample import resolve_query
            validate_controlled_surface(question, split=original["split"])
            answer, support = resolve_query(original["metadata"]["source_events"], query)
            if answer != question["answer"] or support != question["support_event_ids"]:
                raise ValueError("controlled source graph disagrees with independent gold/support")
            verified += 1
        for index in question.get("support_block_indices", []):
            if type(index) is not int or not 0 <= index < len(original["blocks"]):
                raise ValueError("support index lies outside original source")
    for addition in additions:
        hits = _entity_hits(addition["text"], protected)
        if hits:
            raise ValueError("fixed filler prefix contains protected source/query entities; reject pool without reselection: " + ", ".join(hits))
    return {"questions_and_gold_unchanged": True, "original_source_order_and_bytes_preserved": True,
        "support_indices_remapped": True,
        "source_simulated_questions": verified, "post_selection_entity_guard": True,
        "used_for_source_selection": False}


def prepare_pressure_source(world, candidates, tokenizer, normalizer, frequencies, *,
                            seed=17, requested_band, max_added=128, buckets=16384, pool_identity=None):
    """Return a complete copied world; an unreached requested band is explicit.

    Callers must not train/evaluate an ``unreached`` result as the requested
    pressure condition. Its original blocks remain intact for inspection.
    """
    if requested_band not in BANDS:
        raise ValueError("unknown requested reference F band")
    candidates = list(candidates) if world["family"] != "hotpotqa" else []
    report = plan_pressure_sources(world, candidates, tokenizer, normalizer, frequencies,
                                   seed=seed, max_added=max_added, buckets=buckets)
    return _materialize_pressure_source(world, candidates, tokenizer, report,
        requested_band=requested_band, pool_identity=pool_identity)


def _materialize_pressure_source(world, candidates, tokenizer, report, *, requested_band, pool_identity):
    seed, max_added, buckets = (report[key] for key in ("seed", "max_added", "buckets"))
    result = copy.deepcopy(world)
    chosen = report["first_prefix_by_band"].get(requested_band)
    hotpot = world["family"] == "hotpotqa"
    status = "not_mixed" if hotpot else "selected" if chosen is not None else "unreached"
    if hotpot:
        chosen = {"added_sentence_ids": [], "reference": report["baseline"],
                  "reference_all_block_trace": report["baseline_all_block_trace"]}
    added_ids = [] if chosen is None else chosen["added_sentence_ids"]
    by_id = {candidate["id"]: candidate for candidate in candidates}
    additions = [copy.deepcopy(by_id[identifier]) for identifier in added_ids]
    result["blocks"], layout = interleave_source_blocks(world, additions, seed=seed)
    result["questions"] = _remapped_questions(world, layout["base_source_block_index_map"]) if not hotpot else copy.deepcopy(world["questions"])
    metadata = result.setdefault("metadata", {})
    for event in metadata.get("source_events", []):
        if "source_block_index" in event:
            old_index = event["source_block_index"]
            mapped = layout["base_source_block_index_map"][old_index]
            if len(mapped) != 1:
                raise ValueError("event annotation points at a split packed block; explicit event-level source index is required")
            event["original_source_block_index"] = old_index
            event["source_block_index"] = mapped[0]
    reference = report["baseline"] if chosen is None else chosen["reference"]
    trace = report["baseline_all_block_trace"] if chosen is None else chosen["reference_all_block_trace"]
    if chosen is not None and chosen.get("interleaving") is not None and chosen["interleaving"] != layout:
        raise AssertionError("materialized insertion order differs from the selected reference replay")
    receipt = {"schema": SCHEMA, "status": status, "requested_band": requested_band,
        "base_world_id": world["id"], "base_group_id": world["group_id"],
        "base_source_sha256": report["base_source_sha256"], "base_source_blocks": len(world["blocks"]),
        **layout,
        "reference": reference, "reference_all_block_trace": trace,
        "source_tokens_sha256": digest(tokenize_source_blocks(tokenizer, result["blocks"])),
        "added_sentence_ids": added_ids, "added_sources": additions,
        "source_provenance_sha256": digest(additions), "pool_identity": copy.deepcopy(pool_identity),
        "seed": seed, "buckets": buckets, "max_added": max_added,
        "candidate_order_sha256": report["candidate_order_sha256"], "eligible_candidates": report["eligible_candidates"],
        "candidate_exclusions": report["candidate_exclusions"], "stop_reason": report["stop_reason"],
        "available_bands": list(report["first_prefix_by_band"]), "unreached_bands": report["unreached_bands"],
        "missing_frequency_keys": report["missing_frequency_keys"],
        "question_gold_or_support_used_for_selection": False, "learned_mask_applied": False, "budget": 10}
    if status == "unreached":
        receipt["unreached_reason"] = "frequency_coverage_incomplete" if report["missing_frequency_keys"] else "no_qualified_complete_sentence_prefix"
        receipt["search_final_reference"] = report["final"]
    if not hotpot and chosen is not None:
        result["id"] = world["id"] + ":pressure:" + requested_band
    if not hotpot and status == "selected":
        receipt["semantic_validation"] = _validate_selected_world(world, result, additions, layout)
    dependencies = set(metadata.get("dependency_group_ids", []))
    dependencies.update(group for row in additions for group in row["source_group_ids"])
    metadata["dependency_group_ids"] = sorted(dependencies)
    metadata["pressure_sources"] = receipt
    if status == "selected":
        metadata["measured_frequency_band"] = reference["band"]
        metadata["frequency_band_is_measured"] = True
        metadata["natural_source_mixing"] = "fixed formal 40M candidate prefix interleaved between original events; actual source-order reference pressure"
    return result


def prepare_pressure_variants(world, candidates, tokenizer, normalizer, frequencies, **kwargs):
    """Plan all prefixes once, then materialize four independent world copies."""
    candidates = list(candidates) if world["family"] != "hotpotqa" else []
    settings = dict(kwargs)
    pool_identity = settings.pop("pool_identity", None)
    report = plan_pressure_sources(world, candidates, tokenizer, normalizer, frequencies, **settings)
    return {band: _materialize_pressure_source(world, candidates, tokenizer, report,
        requested_band=band, pool_identity=pool_identity) for band in BANDS}
