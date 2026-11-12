"""Observe actual V7 row lifetimes; never infer K2 retention from sentence age.

The observer delegates the original write unchanged, including autograd. The
separate structural replay is tokenizer/chunk/collision aware but explicitly
does not predict learned budget deletions. A retain label establishes only
absence of support provenance from the focal key's occurrence slots. It does
not establish that the mixed value retains useful information, or that other
keys cannot supply the answer.
"""
from __future__ import annotations

from collections import Counter
import copy
import hashlib
import json
import math
import re
import threading

from v7_text_contract import canonical_source_text


SCHEMA = "v7_slot_retention_write_trace_v1"
QUESTION_SCHEMA = "v7_slot_retention_question_audit_v1"
_MISSING = object()


def _require(value, message):
    if not value:
        raise ValueError(message)


def _digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def source_layout(runner, world):
    """Map raw support indices to the exact chunks passed to the writer."""
    limit = runner.max_block_tokens
    _require(type(limit) is int and 1 <= limit <= 128, "invalid V7 chunk bound")
    raw = world.get("blocks")
    _require(isinstance(raw, list) and all(isinstance(text, str) for text in raw),
             "world requires raw string blocks")
    chunks, raw_blocks = [], []
    for raw_index, text in enumerate(raw):
        rendered = canonical_source_text(text)
        ids = list(runner.pilot.tokenizer.encode(rendered, add_special_tokens=False))
        _require(all(type(token) is int and token >= 0 for token in ids), "invalid source token IDs")
        block_ids = []
        for start in range(0, len(ids), limit):
            block_id = len(chunks)
            block_ids.append(block_id)
            tokens = ids[start:start + limit]
            chunks.append({"block_id": block_id, "raw_block_index": raw_index,
                "token_start": start, "token_end": start + len(tokens),
                "token_ids": tokens, "token_sha256": _digest(tokens)})
        raw_blocks.append({"raw_block_index": raw_index, "raw_sha256": _digest(text),
            "rendered_sha256": _digest(rendered), "token_count": len(ids), "block_ids": block_ids})
    actual = [list(ids) for ids in runner.source_blocks(world)]
    _require(actual == [chunk["token_ids"] for chunk in chunks],
             "runner source chunks differ from canonical tokenized raw blocks")
    return {"world_id": world.get("id"), "source_sha256": _digest(raw),
        "source_chunks_sha256": _digest(actual), "max_block_tokens": limit,
        "raw_blocks": raw_blocks, "chunks": chunks}


def _events(memory, tokens):
    events = [(int(p), int(h), int(b), tuple(k)) for p, h, b, k in memory.events_for(tokens)]
    winners = {(h, b): key for _, h, b, key in events}
    retained = [event for event in events if event[3] == winners[event[1:3]]]
    return events, winners, retained


def _snapshot(state):
    import torch
    from v7_runtime import V7State
    _require(type(state) is V7State, "actual capture requires V7State")
    rows = set(state.delta)
    for name in ("row_keys", "counts", "row_caps", "codes", "weight_sums", "scores", "masks", "last_block_ids"):
        _require(set(getattr(state, name)) == rows, "runtime row dictionaries disagree: " + name)
    _require(set(state.appearance_slots) <= rows and set(state.pending_appearance_slots) <= rows,
             "deleted rows retain occurrence slots")
    result = {}
    ordered = sorted(rows)
    masks = torch.stack([state.masks[row].detach() for row in ordered]).cpu().tolist() if ordered else []
    for row, mask in zip(ordered, masks):
        _require(math.isfinite(mask) and 0 < mask <= 1, "resident row has invalid/zero budget mask")
        result[row] = {"key": tuple(state.row_keys[row]), "count": state.counts[row],
            "last_block_id": state.last_block_ids[row],
            "appearance_slot_block_ids": [slot.block_id for slot in state.appearance_slots.get(row, ())],
            "pending_appearance_slot_block_id": (state.pending_appearance_slots[row].block_id
                if row in state.pending_appearance_slots else None), "mask": mask}
    return result


class _Trajectory:
    def __init__(self, memory, layout, *, actual):
        self.memory, self.layout, self.actual = memory, layout, actual
        self.rows, self.active, self.run_numbers = {}, {}, Counter()
        self.lifetimes, self.blocks = [], []

    def advance(self, tokens, after=None):
        block_id = len(self.blocks)
        _require(block_id < len(self.layout["chunks"])
                 and tokens == self.layout["chunks"][block_id]["token_ids"],
                 "actual write tokens/order differ from source layout")
        events, winners, retained = _events(self.memory, tokens)
        positions = {}
        for pos, head, bucket, _ in retained:
            positions.setdefault((head, bucket), []).append(pos)
        # Metadata records are replaced, never mutated, on a winning write.
        # A shallow table copy avoids cloning every historical slot list for
        # every chunk of a long natural-text world.
        candidate = dict(self.rows)
        replacements, updates = [], []
        for row, key in sorted(winners.items()):
            prior = self.rows.get(row)
            same = prior is not None and prior["key"] == key
            if prior is not None and not same:
                old = self.active.pop(row)
                old.update(end_block_id=block_id, end_reason="collision_replacement")
                replacements.append({"row": list(row), "old_key": list(prior["key"]), "new_key": list(key)})
            if not same:
                self.run_numbers[row] += 1
                lifetime = {"row": list(row), "key": list(key), "run_id": self.run_numbers[row],
                    "write_block_ids": [], "end_block_id": None, "end_reason": None}
                self.active[row] = lifetime
                self.lifetimes.append(lifetime)
            lifetime = self.active[row]
            lifetime["write_block_ids"].append(block_id)
            writes = lifetime["write_block_ids"]
            count = len(writes)
            candidate[row] = {"key": key, "count": count, "last_block_id": block_id,
                "appearance_slot_block_ids": writes[-2:] if count >= 2 else [],
                "pending_appearance_slot_block_id": block_id if count == 1 else None, "mask": 1.}
            updates.append({"row": list(row), "key": list(key), "run_id": lifetime["run_id"],
                "same_key_as_previous_block_state": same, "event_count": len(positions[row]),
                "event_positions": positions[row]})
        if after is None:
            after = candidate
        _require(set(after) <= set(candidate), "runtime created a row without a winning key event")
        for row, observed in after.items():
            for field in ("key", "count", "last_block_id", "appearance_slot_block_ids", "pending_appearance_slot_block_id"):
                _require(observed[field] == candidate[row][field],
                         "runtime write/slot provenance differs at " + str(row) + ": " + field)
        removed = []
        for row in sorted(set(candidate) - set(after)):
            lifetime = self.active.pop(row)
            lifetime.update(end_block_id=block_id, end_reason="budget_deletion")
            removed.append({"row": list(row), "key": list(candidate[row]["key"]), "run_id": lifetime["run_id"]})
        for update in updates:
            update["post_budget_resident"] = tuple(update["row"]) in after
        self.blocks.append({"block_id": block_id,
            "raw_block_index": self.layout["chunks"][block_id]["raw_block_index"],
            "events": len(events), "retained_events": len(retained),
            "collision_dropped_events": len(events) - len(retained),
            "updates": updates, "collision_replacements": replacements, "budget_deletions": removed})
        self.rows = after

    def finish(self):
        _require(len(self.blocks) == len(self.layout["chunks"]), "not every source chunk was written")
        final = []
        for row, value in sorted(self.rows.items()):
            lifetime = self.active[row]
            final.append({"row": list(row), **value, "key": list(value["key"]),
                "run_id": lifetime["run_id"], "run_write_block_ids": list(lifetime["write_block_ids"])})
        return copy.deepcopy({"schema": SCHEMA,
            "evidence_kind": "actual_runtime_write_states" if self.actual else "tokenizer_event_replay_no_learned_budget",
            "budget_observed": self.actual, "slot_limit": 2, "layout": self.layout,
            "blocks": self.blocks, "lifetimes": self.lifetimes, "final_rows": final,
            "scope": "row/slot provenance only; no claim that a value encodes or can recover its historical support"})


class SlotRetentionCapture:
    """Observe one fresh serial world write, preserving the original graph.

    ``with SlotRetentionCapture(runner, world) as capture: ...`` delegates each
    write_block once and checks its returned slots/counters against winning
    key events. Call finish with the exact final state after leaving the context.
    Existing instance overrides are restored even after an exception. No model
    parameter, source feature, gate input, or state tensor is replaced/detached.
    """
    def __init__(self, runner, world):
        from v7_runtime import V7Memory
        _require(type(runner.memory) is V7Memory and runner.writer.readout_gate.slots == 2,
                 "capture requires current V7 memory with K2 slots")
        self.runner, self.memory = runner, runner.memory
        self.layout = source_layout(runner, world)
        self._trajectory = _Trajectory(self.memory, self.layout, actual=True)
        self._entered = self._closed = self._failed = False
        self._writing = False
        self._last = None

    def __enter__(self):
        if self._entered or getattr(self.memory, "_slot_retention_capture", None) is not None:
            raise RuntimeError("nested/concurrent/reused slot captures are not supported")
        self._entered, self._thread = True, threading.get_ident()
        self._saved = vars(self.memory).get("write_block", _MISSING)
        self._original = self.memory.write_block
        self.memory._slot_retention_capture = self

        def observe(state, token_ids, *args, **kwargs):
            if self._failed or self._writing or threading.get_ident() != self._thread:
                self._failed = True
                raise RuntimeError("capture requires one uninterrupted serial write chain")
            self._writing = True
            try:
                index = len(self._trajectory.blocks)
                _require(state.commits["D1"] == index, "write commit sequence differs")
                if self._last is None:
                    before = _snapshot(state)
                    _require(not before and not any(state.commits.values()) and not any(state.events.values())
                             and state.collision_replacements == state.collision_dropped_events == 0,
                             "capture must start with a fresh empty world")
                else:
                    _require(state is self._last,
                             "write chain does not use unchanged preceding returned state")
                tokens = list(token_ids)
                result = self._original(state, tokens, *args, **kwargs)
                _require(result.commits["D1"] == index + 1, "writer did not commit exactly one block")
                self._trajectory.advance(tokens, _snapshot(result))
                block = self._trajectory.blocks[-1]
                _require(result.events["D1"] - state.events["D1"] == block["retained_events"]
                         and result.collision_dropped_events - state.collision_dropped_events == block["collision_dropped_events"]
                         and result.collision_replacements - state.collision_replacements == len(block["collision_replacements"]),
                         "runtime event/collision counters differ from key events")
                self._last = result
                return result
            except BaseException:
                self._failed = True
                raise
            finally:
                self._writing = False
        self._wrapper = observe
        self.memory.write_block = observe
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        altered = self.memory.write_block is not self._wrapper
        self._failed |= exc_type is not None or altered
        if self._saved is _MISSING:
            delattr(self.memory, "write_block")
        else:
            self.memory.write_block = self._saved
        delattr(self.memory, "_slot_retention_capture")
        # The observer closes over this capture. Keeping it on the capture
        # would form a Python reference cycle that also retains _last and its
        # differentiable memory state until cyclic GC, possibly into a later
        # training update. The context no longer needs the installed wrapper;
        # finish() still checks the caller-owned final state without changing
        # any state tensor or autograd edge.
        self._wrapper = None
        self._closed = True
        if altered and exc_type is None:
            raise RuntimeError("write observer changed while capture was active")
        return False

    def finish(self, state):
        _require(self._closed and not self._failed, "capture did not finish successfully")
        _require(state is self._last or (not self.layout["chunks"] and not _snapshot(state)),
                 "capture final state identity differs")
        _require(_snapshot(state) == self._trajectory.rows, "final slot state changed after capture")
        return self._trajectory.finish()


def structural_trace(runner, world, *, layout=None):
    """Tokenizer-only replay. Budget survival is deliberately unverified."""
    layout = source_layout(runner, world) if layout is None else layout
    _require(layout["source_sha256"] == _digest(world["blocks"]), "layout/source identity differs")
    trajectory = _Trajectory(runner.memory, layout, actual=False)
    for chunk in layout["chunks"]:
        trajectory.advance(chunk["token_ids"])
    return trajectory.finish()


def _focal_key(runner, question):
    entity = question.get("focal_entity")
    _require(isinstance(entity, str) and entity.strip() == entity and bool(entity), "question requires focal_entity")
    text = canonical_source_text(entity)
    encoded = runner.pilot.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = list(encoded["input_ids"]), list(encoded["offset_mapping"])
    _require(ids == list(runner.pilot.tokenizer.encode(text, add_special_tokens=False)) and len(ids) == len(offsets),
             "focal entity tokenizer offsets disagree with encoding")
    start = text.index(entity)
    selected = [token for token, (left, right) in zip(ids, offsets) if right > start and left < start + len(entity)]
    pieces = tuple(runner.memory.normalizer(selected))
    declared = question.get("focal_key")
    if declared is not None:
        _require(isinstance(declared, list) and 1 <= len(declared) <= 3
                 and all(isinstance(piece, str) for piece in declared), "invalid explicit focal_key")
        key = tuple(declared)
        _require(pieces[-len(key):] == key, "explicit focal_key is not an aligned entity token suffix")
    else:
        key = pieces
    return entity, key, pieces, declared is not None


def _prompt_bypass(runner, question, final_rows, support_blocks, focal_row):
    """Longest native matches on observed question input only; no gold answer."""
    if not callable(getattr(runner, "prompt_text", None)):
        return {"available": False, "reason": "runner has no question-only prompt renderer"}
    prompt = runner.prompt_text(question["question"])
    ids = list(runner.pilot.tokenizer.encode(prompt, add_special_tokens=False))
    pieces = tuple(runner.memory.normalizer(ids))
    rows = {tuple(row["row"]): row for row in final_rows}
    hits = []
    focal_hits = 0
    for position in range(len(ids)):
        for order in (3, 2, 1):
            if position + 1 < order:
                continue
            key = pieces[position + 1 - order:position + 1]
            row_id = (order - 1, runner.memory.hash_key(key))
            row = rows.get(row_id)
            if row is None or tuple(row["key"]) != key:
                continue
            focal_hits += int(row_id == focal_row)
            support = set(row["appearance_slot_block_ids"]) & support_blocks
            if row_id != focal_row and support:
                hits.append({"position": position, "row": list(row_id), "key": list(key),
                             "public_support_block_ids": sorted(support)})
            break
    return {"available": True, "scope": "question-only observed input; not generated Recall/answer",
        "focal_key_read_positions": focal_hits, "other_key_public_support_hits": hits}


def writes_after_support_bucket(count):
    if count is None:
        return "unavailable"
    _require(type(count) is int and count >= 0, "write age must be a nonnegative integer")
    return ("[0,2)" if count < 2 else "[2,4)" if count < 4 else "[4,8)" if count < 8
            else "[8,16)" if count < 16 else "[16,32)" if count < 32 else "[32,+inf)")


def _aligned_support_blocks(runner, world, support, key, entity, layout):
    """Confirm a winning event ends at a complete focal entity in the source."""
    found = set()
    pattern = re.compile(r"(?<!\w)" + re.escape(entity) + r"(?!\w)", re.I)
    for raw_index in support:
        text = canonical_source_text(world["blocks"][raw_index])
        encoded = runner.pilot.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        ids, offsets = list(encoded["input_ids"]), list(encoded["offset_mapping"])
        _require(ids == list(runner.pilot.tokenizer.encode(text, add_special_tokens=False))
                 and len(ids) == len(offsets), "support tokenizer offsets disagree with encoding")
        for match in pattern.finditer(text):
            indices = [index for index, (left, right) in enumerate(offsets)
                       if right > match.start() and left < match.end()]
            if not indices or offsets[indices[-1]][1] != match.end():
                continue
            if tuple(runner.memory.normalizer(ids[index] for index in indices))[-len(key):] != key:
                continue
            end = indices[-1]
            for chunk_id in layout["raw_blocks"][raw_index]["block_ids"]:
                chunk = layout["chunks"][chunk_id]
                if not chunk["token_start"] <= end < chunk["token_end"]:
                    continue
                _, _, events = _events(runner.memory, chunk["token_ids"])
                if any(position == end - chunk["token_start"] and event_key == key
                       for position, _, _, event_key in events):
                    found.add(chunk_id)
    return found


def _semantic_latest(world, question):
    """Check relation-specific latest against the independent source graph."""
    from prepare_v7_sample import resolve_query
    from v7_slot_retention_data import render_event
    query, events = question.get("query"), world.get("metadata", {}).get("source_events")
    receipt = {"verified": False, "reason": None,
               "scope": "relation-specific independent event graph, with each event bound to its raw source block"}
    try:
        _require(isinstance(query, dict) and query.get("time") == "latest"
                 and query.get("entity") == question["focal_entity"], "missing_or_nonlatest_query")
        _require(isinstance(events, list) and bool(events), "missing_source_event_graph")
        _require(len({event["event_id"] for event in events}) == len(events), "duplicate_source_event_ids")
        for event in events:
            index = event["source_block_index"]
            _require(type(index) is int and 0 <= index < len(world["blocks"])
                     and world["blocks"][index] == render_event(event), "source_event_raw_text_differs")
        candidates = [event for event in events if event["entity"] == query["entity"] and query["relation"] in event]
        _require(bool(candidates), "no_source_fact_for_latest_query")
        year = max(event["year"] for event in candidates)
        _require(sum(event["year"] == year for event in candidates) == 1, "ambiguous_latest_source_fact")
        answer, event_ids = resolve_query(events, query)
        selected = [event for event in events if event["event_id"] in event_ids]
        _require(answer == question["answer"] == question["original_gold"]
                 and event_ids == question["support_event_ids"]
                 and [event["source_block_index"] for event in selected] == question["support_block_indices"]
                 and [render_event(event) for event in selected] == question["recall"],
                 "latest_answer_or_support_differs_from_source_graph")
        receipt.update(verified=True, reason="latest_relation_fact_matches_source_graph", support_event_ids=event_ids)
    except (KeyError, TypeError, ValueError, IndexError) as error:
        receipt["reason"] = str(error)
    return receipt


def audit_question(runner, world, question, trace):
    """Classify actual provenance without rejecting model-dependent row loss."""
    _require(trace.get("schema") == SCHEMA and trace["layout"]["source_sha256"] == _digest(world["blocks"]),
             "trace/source identity differs")
    role = question.get("memory_role")
    _require(role in ("latest", "slot", "retain"), "question requires memory_role latest/slot/retain")
    support = question.get("support_block_indices")
    _require(isinstance(support, list) and bool(support) and len(set(support)) == len(support)
             and all(type(index) is int and 0 <= index < len(world["blocks"]) for index in support),
             "support_block_indices must be unique raw block indices")
    entity, key, full_key, explicit = _focal_key(runner, question)
    result = {"schema": QUESTION_SCHEMA, "world_id": world.get("id"), "question_id": question.get("id"),
        "evidence_kind": trace["evidence_kind"], "budget_observed": trace["budget_observed"],
        "declared_memory_role": role, "actual_memory_role": None, "actual_slot_position": None, "role_matches": False,
        "writes_after_eviction": None, "writes_after_support": None,
        "current_run_writes_after_support": None, "structural_writes_after_eviction": None,
        "structural_eviction_write_block_id": None, "support_write_valid": False,
        "writes_after_support_bucket": "unavailable", "current_run_survives": False,
        "long_form": bool(question.get("long_form", world.get("long_form", world.get("metadata", {}).get("long_form", False))))
            or world.get("metadata", {}).get("length_form") == "long"
            or world.get("metadata", {}).get("memory_length_class") == "long",
        "classification_reason": None, "focal_entity": entity, "focal_key": list(key),
        "full_entity_normalized_pieces": list(full_key), "explicit_focal_suffix": explicit,
        "support_raw_block_indices": list(support), "only_mixed_evidence_claim": "not_asserted",
        "retention_scope": "focal-key support provenance absent from K2 public/pending slots; information retention unproven",
        "focal_key_age_metric": "legacy single-name-key pressure; not the minimum age of a read path",
        "source_age_scope": "all collision-resolved same-exact-key updates after last required support; includes deleted/reborn lifetimes and is independent of final residency",
        "structural_eviction_scope": "K2 age under uninterrupted residency; not evidence of an actual slot eviction when a lifetime ended earlier"}
    if not 1 <= len(key) <= 3:
        result["classification_reason"] = "full_entity_has_no_1_to_3_token_native_key"
        return result
    row_id = (len(key) - 1, runner.memory.hash_key(key))
    support_chunks = {chunk for index in support for chunk in trace["layout"]["raw_blocks"][index]["block_ids"]}
    writes = [block["block_id"] for block in trace["blocks"] for update in block["updates"]
              if tuple(update["row"]) == row_id and tuple(update["key"]) == key]
    support_writes = sorted(support_chunks & set(writes))
    aligned_support = _aligned_support_blocks(runner, world, support, key, entity, trace["layout"])
    final = next((row for row in trace["final_rows"] if tuple(row["row"]) == row_id and tuple(row["key"]) == key), None)
    lifetimes = [run for run in trace["lifetimes"] if tuple(run["row"]) == row_id and tuple(run["key"]) == key]
    result.update(focal_row=list(row_id), focal_write_block_ids=writes, support_write_block_ids=support_writes,
        aligned_support_write_block_ids=sorted(aligned_support),
        focal_lifetimes=lifetimes, current_run_survives=final is not None,
        public_slot_block_ids=[] if final is None else final["appearance_slot_block_ids"],
        pending_appearance_slot_block_id=None if final is None else final["pending_appearance_slot_block_id"],
        current_run_write_block_ids=[] if final is None else final["run_write_block_ids"],
        support_in_current_run=False, support_absent_from_focal_slots=None, eviction_block_id=None)
    bypass = {"other_key_public_slot_support_rows": [], "other_key_pending_support_rows": [],
              "other_key_mixed_support_provenance_rows": []}
    for row in trace["final_rows"]:
        if tuple(row["row"]) == row_id and tuple(row["key"]) == key:
            continue
        entry = {"row": row["row"], "key": row["key"], "run_id": row["run_id"]}
        for field, ids in (("other_key_public_slot_support_rows", row["appearance_slot_block_ids"]),
                          ("other_key_pending_support_rows", [row["pending_appearance_slot_block_id"]]),
                          ("other_key_mixed_support_provenance_rows", row["run_write_block_ids"])):
            overlap = support_chunks & set(ids)
            if overlap:
                bypass[field].append({**entry, "support_block_ids": sorted(overlap)})
    bypass["prompt"] = _prompt_bypass(runner, question, trace["final_rows"], support_chunks, row_id)
    bypass["scope"] = "block provenance only; public-slot rows are possible bypasses, pending slots are not readable"
    result["bypass_diagnostics"] = bypass
    raw_has_entity = all(re.search(r"(?<!\w)" + re.escape(entity) + r"(?!\w)", world["blocks"][index], re.I)
                         for index in support)
    support_valid = (raw_has_entity
        and all(len(trace["layout"]["raw_blocks"][index]["block_ids"]) == 1 for index in support)
        and set(support_writes) == support_chunks and aligned_support == support_chunks)
    if support_valid:
        # Curve denominators must retain budget-deleted/collision-replaced
        # failures. Source age is independent of the final surviving lifetime.
        later_writes = [block for block in writes if block > max(support_writes)]
        result["support_write_valid"] = True
        result["writes_after_support"] = len(later_writes)
        result["writes_after_support_bucket"] = writes_after_support_bucket(len(later_writes))
        if len(later_writes) >= 2:
            result["structural_eviction_write_block_id"] = later_writes[1]
            result["structural_writes_after_eviction"] = len(later_writes) - 2
    if not raw_has_entity:
        reason = "support_raw_block_does_not_contain_focal_entity"
    elif any(len(trace["layout"]["raw_blocks"][index]["block_ids"]) != 1 for index in support):
        reason = "support_spans_multiple_or_zero_actual_chunks"
    elif set(support_writes) != support_chunks or aligned_support != support_chunks:
        reason = "support_focal_key_missing_or_lost_within_block_collision"
    elif final is None:
        reason = "focal_key_not_resident_after_collision_or_budget_deletion"
    elif not set(support_writes) <= set(final["run_write_block_ids"]):
        reason = "support_not_in_current_surviving_run"
    else:
        result["support_in_current_run"] = True
        active = set(final["appearance_slot_block_ids"])
        pending = final["pending_appearance_slot_block_id"]
        if pending is not None:
            active.add(pending)
        result["support_absent_from_focal_slots"] = not bool(active & set(support_writes))
        run_writes = final["run_write_block_ids"]
        last_support_index = max(run_writes.index(block) for block in support_writes)
        result["current_run_writes_after_support"] = len(run_writes) - 1 - last_support_index
        if support_writes == [run_writes[-1]]:
            actual, reason = "latest", "support_is_latest_actual_key_write"
        elif set(support_writes) <= set(final["appearance_slot_block_ids"]):
            actual, reason = "slot", "support_is_in_current_public_K2_slots"
        elif not active & set(support_writes):
            actual, reason = "retain", "support_evicted_from_focal_slots_with_current_run_surviving"
            eviction_index = last_support_index + 2
            _require(eviction_index < len(run_writes), "slot eviction has no third actual write")
            result["eviction_block_id"] = run_writes[eviction_index]
            result["writes_after_eviction"] = len(run_writes) - 1 - eviction_index
        else:
            actual, reason = None, "support_mixes_current_slots_and_older_writes"
        result["actual_slot_position"] = actual
        result["actual_memory_role"] = actual
        result["role_matches"] = actual == role
    result["classification_reason"] = reason
    if role == "latest":
        semantic = _semantic_latest(world, question)
        result["semantic_latest_validation"] = semantic
        result["slot_position_reason"] = reason
        if not semantic["verified"]:
            result.update(actual_memory_role=None, role_matches=False,
                          classification_reason="latest_semantics_not_verified_from_source_events")
        elif result["support_in_current_run"]:
            result.update(actual_memory_role="latest", role_matches=True,
                          classification_reason="latest_relation_fact_verified_with_current_run_provenance")
    return result


def structural_question_audit(runner, world, question, *, layout=None):
    return audit_question(runner, world, question, structural_trace(runner, world, layout=layout))


def summarize_trace(trace):
    """Small training-log receipt; retain the full trace only for selected audits."""
    return {"schema": SCHEMA, "evidence_kind": trace["evidence_kind"],
        "budget_observed": trace["budget_observed"], "source_sha256": trace["layout"]["source_sha256"],
        "source_chunks_sha256": trace["layout"]["source_chunks_sha256"],
        "raw_blocks": len(trace["layout"]["raw_blocks"]), "actual_write_blocks": len(trace["blocks"]),
        "retained_key_events": sum(block["retained_events"] for block in trace["blocks"]),
        "actual_row_updates": sum(len(block["updates"]) for block in trace["blocks"]),
        "collision_dropped_events": sum(block["collision_dropped_events"] for block in trace["blocks"]),
        "collision_replacements": sum(len(block["collision_replacements"]) for block in trace["blocks"]),
        "budget_deletions": sum(len(block["budget_deletions"]) for block in trace["blocks"]),
        "surviving_rows": len(trace["final_rows"]), "row_lifetimes": len(trace["lifetimes"])}


def audit_slot_retention(runner, world, question):
    """Run one ordinary differentiable write and return (state, audit, trace)."""
    with SlotRetentionCapture(runner, world) as capture:
        state = runner.write_blocks([chunk["token_ids"] for chunk in capture.layout["chunks"]])
    trace = capture.finish(state)
    return state, audit_question(runner, world, question, trace), trace
