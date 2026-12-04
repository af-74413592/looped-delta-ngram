"""Actual source-write keys versus actual controlled Recall query vectors.

The observer keeps only detached keys at verified event positions. It never
re-encodes source text or substitutes a key computed from a different state.
Every measured focal/decoy key must belong to the read row's surviving exact
key lifetime. Missing source annotations, observations or directions stay null.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import inspect
import re

import numpy as np
import torch

from ...common.text import canonical_source_text, target_text


class MissingEvidence(ValueError):
    pass


def _unique_span(text, value, label):
    if not isinstance(value, str) or not value.strip() or "\n" in value or "\r" in value:
        raise MissingEvidence(f"missing_or_invalid_{label}")
    matches = list(re.finditer(r"(?<!\w)" + re.escape(value) + r"(?!\w)", text))
    if len(matches) != 1:
        raise MissingEvidence(f"nonunique_{label}_character_span")
    return [matches[0].start(), matches[0].end()]


def _token_span(text, offsets, span, label):
    start, end = span
    indices = [i for i, (left, right) in enumerate(offsets) if left < end and right > start]
    if not indices:
        raise MissingEvidence(f"missing_{label}_token_span")
    left, right = offsets[indices[0]][0], offsets[indices[-1]][1]
    if text[left:start].strip() or text[end:right].strip():
        raise MissingEvidence(f"{label}_token_crosses_nonwhitespace_boundary")
    covered = [False] * (end - start)
    for i in indices:
        a, b = offsets[i]
        for c in range(max(a, start), min(b, end)):
            covered[c - start] = True
    if any(not seen and not char.isspace() for seen, char in zip(covered, text[start:end])):
        raise MissingEvidence(f"incomplete_{label}_token_coverage")
    return indices


def _event_layout(runner, record, event, *, relation_phrase=None):
    index, relation = event.get("source_block_index"), event.get("relation")
    if type(index) is not int or not 0 <= index < len(record["source_blocks"]):
        raise MissingEvidence("missing_or_invalid_source_block_index")
    if not isinstance(relation, str) or not relation or type(event.get("year")) is not int:
        raise MissingEvidence("missing_or_invalid_relation_year")
    text = canonical_source_text(record["source_blocks"][index])
    spans = {name: _unique_span(text, value, name) for name, value in (
        ("entity", event.get("entity")), ("place", event.get(relation)), ("year", str(event["year"])))}
    left, right = spans["entity"][1], spans["place"][0]
    # Validate the declared relation against the actual source clause; a
    # metadata label alone cannot establish same-relation interference.
    phrase = (re.escape(relation) + r"\s+address" if relation_phrase is None
              else r"\s+".join(map(re.escape, relation_phrase.split())))
    if not re.fullmatch(r"\s+had\s+" + phrase + r"\s+", text[left:right]):
        raise MissingEvidence("source_relation_clause_not_verified")
    line_start = text.rfind("\n", 0, spans["place"][0]) + 1
    line_end = text.find("\n", spans["place"][1])
    line_end = len(text) if line_end < 0 else line_end
    if any(not line_start <= a < b <= line_end for a, b in spans.values()):
        raise MissingEvidence("entity_place_year_not_on_one_line")
    if spans["year"][0] < spans["place"][1]:
        raise MissingEvidence("source_year_not_after_place")
    encoded = runner.backbone.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = list(encoded["input_ids"]), [tuple(pair) for pair in encoded["offset_mapping"]]
    if (len(ids) != len(offsets) or ids != list(runner.backbone.tokenizer.encode(text, add_special_tokens=False))
            or any(not 0 <= a < b <= len(text) for a, b in offsets)):
        raise MissingEvidence("invalid_source_token_offsets")
    token_spans = {name: _token_span(text, offsets, span, name) for name, span in spans.items()}
    position = token_spans["place"][0] - 1
    if position < 0 or offsets[position][1] > spans["place"][0]:
        raise MissingEvidence("no_answer_free_event_position")
    chunk_start = position // runner.write_block_tokens * runner.write_block_tokens
    chunk_end = min(chunk_start + runner.write_block_tokens, len(ids))
    if min(token_spans["entity"]) < chunk_start or token_spans["place"][0] >= chunk_end:
        raise MissingEvidence("entity_or_first_place_crosses_actual_write_chunk")
    return {"source_event_id": event["event_id"], "source_block_index": index,
        "entity": event["entity"], "relation": relation, "place": event[relation], "year": event["year"],
        "source_text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "char_spans": spans, "token_spans": token_spans, "event_token_position": position,
        "write_chunk_token_span": [chunk_start, chunk_end], "body_ids": tuple(ids[chunk_start:chunk_end])}


class SourceKeyTrace:
    """Compact callback over the exact keys supplied to sequential Delta writes."""
    def __init__(self, runner, record):
        self.record, self.layouts, self.errors = record, {}, {}
        self.observations = defaultdict(list)
        self.reason = None
        self.observer_supported = "key_observer" in inspect.signature(runner.write_sources).parameters
        metadata = record.get("metadata", {})
        events = metadata.get("source_events") if isinstance(metadata, dict) else None
        support = record["question"].get("support_event_ids")
        if (not isinstance(events, list) or not isinstance(support, list) or not support
                or any(not isinstance(i, str) or not i for i in support) or len(set(support)) != len(support)):
            self.reason = "explicit_source_events_or_support_event_ids_missing"
            return
        self.support_ids = support
        self.source_events = events
        counts = Counter(e.get("event_id") for e in events if isinstance(e, dict) and isinstance(e.get("event_id"), str))
        for event in events:
            if not isinstance(event, dict) or not isinstance(event.get("event_id"), str):
                continue
            identifier = event["event_id"]
            try:
                if not identifier or counts[identifier] != 1:
                    raise MissingEvidence("source_event_id_missing_or_ambiguous")
                self.layouts[identifier] = _event_layout(runner, record, event)
            except MissingEvidence as error:
                self.errors[identifier] = str(error)
        if not self.observer_supported:
            self.reason = "actual_write_key_observer_unavailable"

    @property
    def enabled(self):
        return self.observer_supported and self.reason is None and bool(self.layouts)

    def observe_write(self, write, source_block_index, chunk_token_offset, body_ids):
        events, keys = write.events, write.keys
        if not torch.is_tensor(keys) or keys.ndim != 3 or len(keys) != len(events):
            raise RuntimeError("actual write-key observer received inconsistent keys/events")
        for identifier, layout in self.layouts.items():
            if (layout["source_block_index"] != source_block_index
                    or layout["write_chunk_token_span"][0] != chunk_token_offset):
                continue
            if tuple(body_ids) != layout["body_ids"]:
                self.errors[identifier] = "observed_source_chunk_differs_from_verified_tokenization"
                continue
            for i, event in enumerate(events):
                if event.position + chunk_token_offset != layout["event_token_position"]:
                    continue
                row_id, exact_key = (event.order_index, event.bucket), tuple(event.key)
                live = write.state.rows.get(row_id)
                if live is None or tuple(live.key) != exact_key:
                    continue  # This key was pruned before the chunk committed.
                self.observations[identifier].append({"row_id": row_id, "row_key": exact_key,
                    "write_index": live.blocks, "keys": keys[i].detach().float().cpu().clone()})

    def verified_key(self, identifier, row_id, row_key, trace):
        if identifier in self.errors:
            raise MissingEvidence(self.errors[identifier])
        layout = self.layouts.get(identifier)
        if layout is None:
            raise MissingEvidence("source_event_id_missing_or_ambiguous")
        provenance = trace.resolve(row_id, [layout["source_block_index"]])
        if provenance["status"] != "verified":
            raise MissingEvidence("source_key_lifetime_" + provenance["status"])
        if tuple(provenance["row_key"]) != tuple(row_key):
            raise MissingEvidence("source_key_exact_row_mismatch")
        matches = [value for value in self.observations[identifier] if value["row_id"] == row_id
            and value["row_key"] == tuple(row_key) and value["write_index"] == provenance["support_write_index"]]
        if len(matches) != 1:
            raise MissingEvidence("actual_source_key_missing_or_ambiguous_in_read_row")
        evidence = {key: value for key, value in layout.items() if key != "body_ids"}
        evidence.update(row_id=list(row_id), row_key=list(row_key),
                        support_write_index=provenance["support_write_index"])
        return matches[0]["keys"], evidence


def _cosines(keys, query):
    if keys.shape != query.shape or keys.ndim != 2:
        raise RuntimeError("actual source keys and query have different head geometry")
    norms = keys.norm(dim=-1) * query.norm(dim=-1)
    cosine = (keys * query).sum(-1) / norms.clamp_min(torch.finfo(torch.float32).tiny)
    return [float(cosine[h].clamp(-1, 1)) if norms[h] > 0 and torch.isfinite(cosine[h]) else None
            for h in range(len(norms))]


def _verify_recall_probe(record, probe, layout):
    target = target_text(record["question"], arm="R")
    start, end = probe.get("target_char_start"), probe.get("target_char_end")
    recall_end = target.rfind("\nAnswer: ")
    if (type(start) is not int or type(end) is not int or not target.startswith("Recall:\n")
            or not len("Recall:\n") <= start < end <= recall_end
            or not target[start:end].startswith(layout["place"])):
        raise MissingEvidence("controlled_probe_does_not_start_at_focal_Recall_place")
    line_start = target.rfind("\n", 0, start) + 1
    prefix = target[line_start:start].strip()
    clause = re.escape(layout["entity"]) + r"\s+had\s+" + re.escape(layout["relation"]) + r"\s+address"
    if re.fullmatch(clause, prefix) is None:
        raise MissingEvidence("controlled_Recall_probe_entity_relation_not_verified")


def evaluate_key_query_alignment(record, probes, collector, trace, *, arm):
    family = record.get("family", str(record.get("stratum", "")).split("/")[0])
    if arm != "R":
        return {"status": "not_applicable", "reason": "X_has_no_Recall_probe", "probes": []}
    selected = [p for p in probes if p["kind"] == "controlled_recall_first_place_token"]
    if family != "controlled_relation_time" or record["question"].get("kind") != "memory" or not selected:
        return {"status": "not_applicable", "reason": "requires_controlled_memory_Recall_probe", "probes": []}
    if collector is None or collector.reason:
        return {"status": "missing", "reason": collector.reason if collector else "source_key_observer_missing", "probes": []}
    results = []
    for probe in selected:
        result = {"probe_name": probe["name"], "status": "missing", "reason": None,
                  "focal": None, "decoys": [], "decoy_missing_reasons": {}}
        try:
            if len(collector.support_ids) != 1:
                raise MissingEvidence("focal_support_event_not_unique")
            identifier = collector.support_ids[0]
            if identifier in collector.errors:
                raise MissingEvidence(collector.errors[identifier])
            layout = collector.layouts.get(identifier)
            if layout is None:
                raise MissingEvidence("source_event_id_missing_or_ambiguous")
            _verify_recall_probe(record, probe, layout)
            provenance = probe["support_provenance"]
            if trace is None or provenance["status"] != "verified":
                raise MissingEvidence("focal_support_lifetime_" + provenance["status"])
            values = probe["read"].get("query_vectors")
            if values is None:
                raise MissingEvidence("actual_query_vector_missing")
            query = torch.tensor(values, dtype=torch.float32)
            if query.ndim != 2 or not bool(torch.isfinite(query).all()):
                raise MissingEvidence("invalid_actual_query_vector")
            question = record["question"]
            declared = question.get("query", {})
            if not isinstance(declared, dict):
                raise MissingEvidence("structured_query_missing")
            when = declared.get("time")
            if (layout["entity"] != declared.get("entity") or layout["relation"] != declared.get("relation")
                    or layout["source_block_index"] not in question.get("support_block_indices", [])
                    or layout["place"] != question.get("answer")
                    or not (when == "latest" or type(when) is int and when == layout["year"])):
                raise MissingEvidence("focal_entity_relation_answer_year_support_not_verified")
            if when == "latest":
                declared_events = [event for event in collector.source_events if isinstance(event, dict)
                    and event.get("entity") == layout["entity"] and event.get("relation") == layout["relation"]]
                if any(not isinstance(event.get("event_id"), str)
                       or event["event_id"] not in collector.layouts or event["event_id"] in collector.errors
                       for event in declared_events):
                    raise MissingEvidence("latest_source_event_evidence_incomplete")
                relevant = [value for value in collector.layouts.values()
                    if value["entity"] == layout["entity"] and value["relation"] == layout["relation"]]
                if max(value["year"] for value in relevant) != layout["year"]:
                    raise MissingEvidence("focal_latest_year_not_verified")
                if sum(value["year"] == layout["year"] for value in relevant) != 1:
                    raise MissingEvidence("focal_latest_event_not_unique")
            row_id, row_key = tuple(provenance["row_id"]), tuple(provenance["row_key"])
            keys, evidence = collector.verified_key(identifier, row_id, row_key, trace)
            result["focal"] = {**evidence, "cosine_per_head": _cosines(keys, query)}
            rejected = Counter()
            for candidate in collector.source_events:
                if (isinstance(candidate, dict) and candidate.get("relation") == layout["relation"]
                        and candidate.get("entity") != layout["entity"]
                        and isinstance(candidate.get("event_id"), str)
                        and candidate.get("event_id") in collector.errors):
                    rejected[collector.errors[candidate["event_id"]]] += 1
            for decoy_id, candidate in collector.layouts.items():
                if candidate["entity"] == layout["entity"] or candidate["relation"] != layout["relation"]:
                    continue
                try:
                    decoy_keys, decoy_evidence = collector.verified_key(decoy_id, row_id, row_key, trace)
                    result["decoys"].append({**decoy_evidence, "cosine_per_head": _cosines(decoy_keys, query)})
                except MissingEvidence as error:
                    rejected[str(error)] += 1
            result["decoy_missing_reasons"] = dict(rejected)
            complete = (all(value is not None for value in result["focal"]["cosine_per_head"])
                and result["decoys"] and all(all(v is not None for v in d["cosine_per_head"]) for d in result["decoys"]))
            result.update(status="measured" if complete else "partial",
                reason=None if complete else ("no_verified_same_row_other_entity_decoy" if not result["decoys"] else "zero_direction_head"))
        except MissingEvidence as error:
            result["reason"] = str(error)
        results.append(result)
    statuses = {result["status"] for result in results}
    status = "measured" if statuses == {"measured"} else "missing" if statuses == {"missing"} else "partial"
    return {"status": status, "reason": None, "probes": results}


def aggregate_key_query_alignment(results):
    results = list(results)
    probes = [probe for result in results for probe in result["probes"]]
    def heads(values):
        values = list(values)
        width = len(values[0]) if values else 0
        counts = [sum(value[h] is not None for value in values) for h in range(width)]
        return {"count_per_head": counts, "mean_per_head": [
            sum(value[h] for value in values if value[h] is not None) / counts[h] if counts[h] else None
            for h in range(width)] or None}
    focal = [p["focal"]["cosine_per_head"] for p in probes if p["focal"] is not None]
    decoys = [d["cosine_per_head"] for p in probes for d in p["decoys"]]
    # Equal weight per focal probe; worlds with more decoys do not dominate.
    per_probe_decoys, margins = [], []
    for probe in probes:
        if probe["focal"] is None or not probe["decoys"]:
            continue
        mean = heads(d["cosine_per_head"] for d in probe["decoys"])["mean_per_head"]
        per_probe_decoys.append(mean)
        margins.append([a - b if a is not None and b is not None else None
                        for a, b in zip(probe["focal"]["cosine_per_head"], mean)])
    return {"questions_by_status": dict(Counter(r["status"] for r in results)),
        "probes_by_status": dict(Counter(p["status"] for p in probes)),
        "missing_reasons": dict(Counter([r["reason"] for r in results if r.get("reason") and r["status"] in ("missing", "partial")]
                                       + [p["reason"] for p in probes if p.get("reason")])),
        "focal_cosine": heads(focal), "decoy_cosine_probe_mean": heads(per_probe_decoys),
        "focal_minus_decoy_cosine_probe_mean": heads(margins), "decoy_pair_cosine": heads(decoys)}


_PAIR_GROUPS = ("adjacent_writes", "target_vs_other_entity", "target_vs_other_year", "target_vs_repeated_value")
_RELATION_PHRASES = {"home": "home address", "work": "work address", "workplace": "workplace",
                     "school": "alma mater", "childhood_home": "childhood home",
                     "birthplace": "birthplace", "training_site": "training site"}


def _training_labels(runner, record):
    """Only source annotations verified against actual text/chunk tokens may label a key."""
    question = record.get("question", {})
    if record.get("family") != "controlled_relation_time" or question.get("kind") != "memory":
        return {}, "no_controlled_memory_question"
    events = record.get("metadata", {}).get("source_events")
    support = question.get("support_event_ids")
    query = question.get("query")
    if (not isinstance(events, list) or not isinstance(support, list) or len(support) != 1
            or not isinstance(support[0], str) or not isinstance(query, dict)):
        return {}, "no_unique_annotated_target"
    relation = query.get("relation")
    phrase = _RELATION_PHRASES.get(relation)
    if phrase is None:
        return {}, "unverified_relation"
    counts = Counter(e["event_id"] for e in events
                     if isinstance(e, dict) and isinstance(e.get("event_id"), str))
    layouts = []
    for event in events:
        if not isinstance(event, dict) or event.get("relation") != relation:
            continue
        try:
            if not isinstance(event.get("event_id"), str) or counts[event["event_id"]] != 1:
                raise MissingEvidence("ambiguous_event")
            layouts.append(_event_layout(runner, record, event, relation_phrase=phrase))
        except MissingEvidence:
            # An unverified sister event could invalidate a "latest" target.
            if event.get("event_id") == support[0] or (query.get("time") == "latest"
                    and event.get("entity") == query.get("entity")):
                return {}, "unverified_target"
    target = next((layout for layout in layouts if layout["source_event_id"] == support[0]), None)
    if (not target or target["entity"] != query.get("entity") or target["place"] != question.get("answer")
            or target["source_block_index"] not in (question.get("support_block_indices") or [])):
        return {}, "unverified_target"
    when = query.get("time")
    entity_years = [layout["year"] for layout in layouts if layout["entity"] == target["entity"]]
    if (when != "latest" and (type(when) is not int or when != target["year"])
            or when == "latest" and target["year"] != max(entity_years)
            or entity_years.count(target["year"]) != 1):
        return {}, "unverified_target_year"
    positions = Counter((layout["source_block_index"], layout["event_token_position"]) for layout in layouts)
    labels = defaultdict(dict)
    for layout in layouts:
        block, pos = layout["source_block_index"], layout["event_token_position"]
        if positions[block, pos] != 1:
            if layout is target:
                return {}, "ambiguous_target_position"
            continue
        if layout is target:
            role = "target"
        elif layout["entity"] != target["entity"]:
            role = "target_vs_other_entity"
        elif layout["year"] != target["year"] and layout["place"] != target["place"]:
            role = "target_vs_other_year"
        elif layout["place"] == target["place"]:
            role = "target_vs_repeated_value"
        else:
            continue
        offset = layout["write_chunk_token_span"][0]
        labels[block, offset][pos - offset] = (layout["body_ids"], role)
    return dict(labels), "verified_target"


def _pair_stats(keys, pairs, heads):
    count = np.zeros(heads, dtype=np.int64)
    total = np.zeros(heads, dtype=np.float64)
    squared = np.zeros(heads, dtype=np.float64)
    absolute = np.zeros(heads, dtype=np.float64)
    histogram = np.zeros((heads, 101), dtype=np.int64)
    # Bound scratch memory for long episodes. All observations are detached FP32 CPU keys.
    for start in range(0, len(pairs), 1024):
        left, right = np.asarray(pairs[start:start + 1024]).T
        a, b = keys[left], keys[right]
        denom = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
        dots = (a * b).sum(axis=-1)
        valid = (denom > 0) & np.isfinite(denom) & np.isfinite(dots)
        cosine = np.divide(dots, denom, where=valid, out=np.zeros_like(dots)).clip(-1, 1)
        count += valid.sum(0)
        total += cosine.sum(0, dtype=np.float64)
        squared += (cosine * cosine).sum(0, dtype=np.float64)
        magnitude = np.abs(cosine)
        absolute += magnitude.sum(0, dtype=np.float64)
        bins = np.ceil(magnitude.astype(np.float64) * 100).astype(np.int64)
        for h in range(heads):
            histogram[h] += np.bincount(bins[valid[:, h], h], minlength=101)
    bins_by_head = [{str(i): int(row[i]) for i in np.flatnonzero(row)} for row in histogram]
    return _pair_report(len(pairs), count.tolist(), total.tolist(), squared.tolist(), absolute.tolist(), bins_by_head)


def _pair_report(candidates, count, total, squared, absolute, histograms):
    p90 = []
    for n, histogram in zip(count, histograms):
        seen, quantile = 0, None
        for upper, frequency in sorted((int(k), v) for k, v in histogram.items()):
            seen += frequency
            if seen * 10 >= 9 * n:
                quantile = upper / 100
                break
        p90.append(quantile)
    return {"pair_count": candidates, "count_per_head": count, "sum_per_head": total,
            "sum_squares_per_head": squared, "sum_abs_per_head": absolute,
            "abs_cosine_histogram_ceil_100": histograms, "p90_abs_upper_per_head": p90,
            "mean_abs_per_head": [s / n if n else None for n, s in zip(count, absolute)],
            "mean_per_head": [s / n if n else None for n, s in zip(count, total)],
            "mean_cos2_per_head": [s / n if n else None for n, s in zip(count, squared)]}


class TrainingKeyCosines:
    """One example. Compare actual writes in the same exact-key row lifetime.

    Adjacent pairs include all committed writes. Labeled target/decoy pairs must
    still coexist at the end of the world. A new collector starts each example.
    """
    def __init__(self, runner, record):
        self.heads = runner.memory.config.heads
        self.labels, self.label_status = _training_labels(runner, record)
        self.chunks, self.adjacent = [], []
        self.last, self.live_roles = {}, {}
        self.key_count = 0

    @torch.no_grad()
    def observe_write(self, write, source_block_index, chunk_token_offset, body_ids):
        live = write.state.rows
        # Drop labeled history even when a budget eviction hits an untouched row.
        for row in tuple(self.live_roles):
            if row not in live:
                del self.live_roles[row]
        if not write.events:
            return
        keys = write.keys
        if (not torch.is_tensor(keys) or keys.ndim != 3 or keys.shape[0] != len(write.events)
                or keys.shape[1] != self.heads):
            raise ValueError("training key observations require one key per actual write")
        # One transfer per commit. Diagnostic storage is independent of the graph and GPU.
        block = len(self.chunks)
        self.chunks.append(keys.detach().to(device="cpu", dtype=torch.float32, copy=True).numpy())
        labels = self.labels.get((source_block_index, chunk_token_offset), {})
        for local_i, event in enumerate(write.events):
            row_id = event.row
            row = live.get(row_id)
            if row is None or row.key != event.key:
                continue
            i = self.key_count + local_i
            last = self.last.get(row_id)
            # Rebuilt rows have blocks==1, including reappearance of the same exact key.
            same = last is not None and last[0] == event.key and (last[1] == block or row.blocks > 1)
            if same:
                self.adjacent.append((last[2], i))
            else:
                self.live_roles.pop(row_id, None)
            self.last[row_id] = (event.key, block, i)
            label = labels.get(event.position)
            if label is not None and tuple(body_ids) == label[0]:
                self.live_roles.setdefault(row_id, defaultdict(list))[label[1]].append(i)
        self.key_count += len(keys)

    def summary(self):
        keys = np.concatenate(self.chunks) if self.chunks else None
        pairs = {group: [] for group in _PAIR_GROUPS}
        pairs["adjacent_writes"] = self.adjacent
        for roles in self.live_roles.values():
            targets = roles.get("target", [])
            if len(targets) == 1:
                for group in _PAIR_GROUPS[1:]:
                    pairs[group].extend((targets[0], other) for other in roles.get(group, ()))
        return {"examples": 1, "label_status": {self.label_status: 1},
                **{group: _pair_stats(keys, pairs[group], self.heads) for group in _PAIR_GROUPS}}


def merge_training_key_cosines(records):
    """Pair-weighted, associative CPU summary for either steps or log windows."""
    result = None
    for record in records:
        if record is None:
            continue
        if result is None:
            heads = len(record["adjacent_writes"]["count_per_head"])
            result = {"examples": 0, "label_status": Counter(), **{group:
                _pair_report(0, [0] * heads, [0.] * heads, [0.] * heads, [0.] * heads, [{} for _ in range(heads)])
                for group in _PAIR_GROUPS}}
        result["examples"] += record["examples"]
        result["label_status"].update(record["label_status"])
        for group in _PAIR_GROUPS:
            old, new = result[group], record[group]
            if len(new["count_per_head"]) != heads:
                raise ValueError("same-row cosine head counts differ")
            result[group] = _pair_report(old["pair_count"] + new["pair_count"],
                *[[x + y for x, y in zip(old[key], new[key], strict=True)]
                  for key in ("count_per_head", "sum_per_head", "sum_squares_per_head", "sum_abs_per_head")],
                [dict(Counter(x) + Counter(y)) for x, y in zip(old["abs_cosine_histogram_ceil_100"],
                                                                new["abs_cosine_histogram_ceil_100"], strict=True)])
    if result is not None:
        result["label_status"] = dict(result["label_status"])
    return result
