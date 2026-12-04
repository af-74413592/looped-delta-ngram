"""Terminal V8/control validation, compact provenance counts, and frozen drift.

This module never constructs a model or starts training. The caller supplies
an already restored runner. No TEST entry point is provided. Per-position
tensors/traces are consumed immediately and never written to disk.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import contextmanager
import bisect
import copy
import hashlib
import json
import math
from pathlib import Path
import re
import time

import torch

from train_v4_e01 import tensor_hash
from looped_delta_ngram import memory_qa_scoring as scoring
from v7_curriculum_inputs import verify_validation_plan
from v7_runtime import V7Runner, render_question, state_fingerprint
from v7_slot_retention_trace import SlotRetentionCapture, source_layout
from v7_read_path_age import source_index
from v7_text_contract import canonical_source_text
from v8_readout import V8Runner, V8_MARGIN, observe_v8_reads, qa_scope

SCHEMA = "v8_terminal_selector_validation_v1"
DELTA_EDGES = (0., .025, .05, .075, .1, .15, .2, .3, .5, .75, 1., 1.5, 2., 3., 4.)
RECORD_CAP = 32 * 1024
MISSING = object()


def canonical(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def ratio(numerator, denominator):
    return {"numerator": numerator, "denominator": denominator,
            "rate": numerator / denominator if denominator else None}


class Counts:
    """Constant-size additive sufficient statistics, never a position list."""
    def __init__(self):
        self.n = Counter()
        self.delta_bins = [0] * (len(DELTA_EDGES) + 1)
        self.delta_sum = self.delta_square_sum = 0.
        self.delta_min = self.delta_max = None

    def add(self, selected, delta, support_state, target):
        self.n["two_slot_reads"] += 1
        self.n["selected_" + ("mixed", "old", "new")[selected]] += 1
        self.n[support_state] += 1
        absolute = abs(delta)
        self.delta_bins[bisect.bisect_right(DELTA_EDGES, absolute)] += 1
        self.delta_sum += absolute
        self.delta_square_sum += absolute * absolute
        self.delta_min = absolute if self.delta_min is None else min(self.delta_min, absolute)
        self.delta_max = absolute if self.delta_max is None else max(self.delta_max, absolute)
        if support_state in ("support_in_slots", "ambiguous_both_support_slots"):
            self.n["in_slots"] += 1
            self.n["mixed_in_slots"] += selected == 0
        if support_state == "support_evicted_from_slots":
            self.n["evicted"] += 1
            self.n["mixed_evicted"] += selected == 0
        if target in (1, 2):
            self.n["unique_support"] += 1
            self.n["support_correct"] += selected == target
            self.n["high_margin_support"] += absolute >= V8_MARGIN
            self.n["high_margin_correct"] += absolute >= V8_MARGIN and selected == target

    def merge(self, other):
        self.n.update(other.n)
        self.delta_bins = [a+b for a, b in zip(self.delta_bins, other.delta_bins)]
        self.delta_sum += other.delta_sum
        self.delta_square_sum += other.delta_square_sum
        if other.delta_min is not None:
            self.delta_min = other.delta_min if self.delta_min is None else min(self.delta_min, other.delta_min)
            self.delta_max = other.delta_max if self.delta_max is None else max(self.delta_max, other.delta_max)

    def result(self):
        n, total = self.n, self.n["two_slot_reads"]
        return {"counts": dict(sorted(n.items())),
            "pick_accuracy": ratio(n["support_correct"], n["unique_support"]),
            "high_margin_pick_accuracy": ratio(n["high_margin_correct"], n["high_margin_support"]),
            "mixed_when_support_in_slots": ratio(n["mixed_in_slots"], n["in_slots"]),
            "mixed_when_support_evicted": ratio(n["mixed_evicted"], n["evicted"]),
            "absolute_delta": {"count": total, "sum": self.delta_sum,
                "square_sum": self.delta_square_sum, "mean": self.delta_sum / total if total else None,
                "min": self.delta_min, "max": self.delta_max,
                "edges": list(DELTA_EDGES), "bin_counts": self.delta_bins,
                "bins": "[-inf,e0), [e0,e1), ..., [e_last,+inf); equality enters right bin"}}


def question_type(world, question):
    if question.get("kind") != "memory":
        return question.get("kind", "unknown")
    if world.get("family") in ("babi_qa1", "babi_qa2"):
        return "babi"
    if world.get("family") != "controlled_relation_time":
        return "other"
    query = question.get("query", {})
    focus = world.get("metadata", {}).get("focal_entity")
    entity = question.get("focal_entity", query.get("entity"))
    if focus and entity and entity != focus:
        return "decoy"
    if question.get("memory_role") == "retain":
        return "retain"
    if type(query.get("time")) is int:
        return "year"
    if question.get("memory_role") == "latest" and query.get("time") == "latest":
        return "latest"
    return "unlabelled"


def support_provenance(runner, world, question, layout):
    """Map certified support sentences to exact collision-resolved key events.

    bAbI blocks may contain several sentences. A whole containing block is
    therefore insufficient: support_sentence_indices and exact Recall text
    bind the token spans before key events are labelled. Multi-support rows
    can have a unique relevant public slot or an explicitly ambiguous pair.
    """
    result = {"status": "unavailable", "reason": None, "required_support_sentences": 0,
              "by_key": {}, "multi_support_question": False}
    if question.get("kind") != "memory":
        return {**result, "reason": "not_a_memory_question"}
    family, support = world.get("family"), question.get("support_block_indices")
    if family not in ("controlled_relation_time", "babi_qa1", "babi_qa2"):
        return {**result, "reason": "no_certified_support_mapping_for_family"}
    if (not isinstance(support, list) or not support or len(set(support)) != len(support)
            or any(type(i) is not int or not 0 <= i < len(world["blocks"]) for i in support)):
        return {**result, "reason": "missing_or_invalid_support_indices"}
    ranges = defaultdict(list)
    if family.startswith("babi_"):
        proof = question.get("babi_fact_proof", {})
        indices, recalls = question.get("support_sentence_indices"), question.get("recall")
        if (not proof.get("prefix_replay_verified") or not proof.get("support_only_replay_verified")
                or not isinstance(indices, list) or not indices or len(set(indices)) != len(indices)
                or not isinstance(recalls, list) or len(indices) != len(recalls)):
            return {**result, "reason": "babi_sentence_proof_unavailable"}
        sentences = []
        for raw, block in enumerate(world["blocks"]):
            original = [line for line in block.splitlines() if line.strip()]
            rendered = canonical_source_text(block)
            offset, local = 0, 0
            for line in rendered.splitlines(keepends=True):
                if line.strip():
                    sentences.append((raw, offset, offset+len(line.rstrip("\r\n")), original[local]))
                    local += 1
                offset += len(line)
        if (any(type(i) is not int or not 0 <= i < len(sentences) for i in indices)
                or [sentences[i][3] for i in indices] != recalls
                or sorted({sentences[i][0] for i in indices}) != sorted(support)):
            return {**result, "reason": "babi_support_sentence_alignment_differs"}
        for i in indices:
            raw, start, end, _ = sentences[i]
            ranges[raw].append((start, end))
        required = len(indices)
    else:
        recalls = question.get("recall")
        if (not isinstance(recalls, list) or recalls != [world["blocks"][i] for i in support]
                or len(question.get("support_event_ids", [])) != len(support)):
            return {**result, "reason": "controlled_support_proof_unavailable"}
        for raw in support:
            ranges[raw].append((0, len(canonical_source_text(world["blocks"][raw]))))
        required = len(support)
    by_key = defaultdict(set)
    chunks = {row["block_id"]: row for row in layout["chunks"]}
    for raw, spans in ranges.items():
        text = canonical_source_text(world["blocks"][raw])
        encoded = runner.pilot.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        ids, offsets = list(encoded["input_ids"]), list(encoded["offset_mapping"])
        if ids != runner.pilot.ids(text) or len(ids) != len(offsets):
            raise ValueError("support tokenizer offset alignment differs")
        for block_id in layout["raw_blocks"][raw]["block_ids"]:
            chunk = chunks[block_id]
            events = runner.memory.events_for(chunk["token_ids"])
            winners = {(head, bucket): tuple(key) for _, head, bucket, key in events}
            for pos, head, bucket, key in events:
                key = tuple(key)
                if winners[(head, bucket)] != key:
                    continue
                end = chunk["token_start"] + pos
                begin = end - len(key) + 1
                if begin < chunk["token_start"]:
                    continue
                if any(offsets[begin][0] >= start and offsets[end][1] <= stop for start, stop in spans):
                    by_key[((head, bucket), key)].add(block_id)
    return {"status": "verified", "reason": None, "required_support_sentences": required,
            "multi_support_question": required > 1, "by_key": dict(by_key)}


def classify_support(trace, state, index, support):
    if support["status"] != "verified":
        return "support_unknown", None
    row = trace.get("row")
    if row is None:
        return "no_hit", None
    row = tuple(row)
    key = tuple(trace["key"])
    if tuple(state.row_keys[row]) != key:
        raise RuntimeError("read provenance key differs from current state")
    relevant = support["by_key"].get((row, key), set())
    if not relevant:
        return "support_never_on_key", None
    public = [slot.block_id for slot in state.appearance_slots.get(row, ())]
    if len(public) != 2 or public != sorted(set(public)):
        raise RuntimeError("two-slot read lacks two chronological public slots")
    matches = [i+1 for i, block in enumerate(public) if block in relevant]
    if len(matches) == 1:
        return "support_in_slots", matches[0]
    if len(matches) == 2:
        return "ambiguous_both_support_slots", None
    final = index["final"].get((row, key))
    if final is None:
        raise RuntimeError("read is missing from captured row lifetime")
    if set(final["run_write_block_ids"]) & relevant:
        return "support_evicted_from_slots", None
    return "support_lost_before_current_lifetime", None


class SelectorObserver:
    def __init__(self, world, question, index, support, prompt_tokens):
        self.kind = question_type(world, question)
        self.family = world["family"]
        self.index, self.support, self.prompt_tokens = index, support, prompt_tokens
        self.buckets = defaultdict(Counts)
        self.coverage = Counter()
        self.next_position = 0

    def __call__(self, payload):
        positions = payload["position"].detach().cpu().tolist()
        hits = payload["hits"].detach().cpu().tolist()
        two = payload["two_slots"].detach().cpu().tolist()
        selected = payload["selected"].detach().cpu().tolist()
        deltas = payload["delta"].detach().float().cpu().tolist()
        traces, state = payload["traces"], payload["state"]
        if positions != list(range(self.next_position, self.next_position+len(positions))):
            raise RuntimeError("observer requires one complete ordered causal sequence")
        if not all(len(values) == len(positions) for values in (hits, two, selected, deltas, traces)):
            raise RuntimeError("read observer batch lengths differ")
        self.next_position += len(positions)
        for position, hit, eligible, selection, delta, trace in zip(positions, hits, two, selected, deltas, traces):
            phase = "generation" if position >= self.prompt_tokens else "prompt"
            self.coverage[phase + "/positions"] += 1
            self.coverage[phase + "/hits"] += hit
            if not eligible:
                self.coverage[phase + "/single_or_no_slot"] += hit
                continue
            if selection not in (0, 1, 2) or not math.isfinite(delta):
                raise ValueError("nonfinite or invalid selector observation")
            status, target = classify_support(trace, state, self.index, self.support)
            content = any(re.fullmatch(r"[a-z]{3,}", piece) for piece in trace["key"])
            slot = {1: "old", 2: "new"}.get(target, "unresolved")
            # Mutually exclusive leaves can be summed without double counting.
            label = (phase, self.kind, self.family, "content" if content else "other_key", slot,
                     "multi_support" if self.support["multi_support_question"] else "single_support")
            self.buckets[label].add(selection, delta, status, target)

    def result(self):
        return {"coverage": dict(sorted(self.coverage.items())),
            "support_mapping": {k: v for k, v in self.support.items() if k != "by_key"},
            "buckets": [{"phase": key[0], "question_type": key[1], "family": key[2],
                         "key_type": key[3], "target_slot": key[4], "support_multiplicity": key[5],
                         **value.result()} for key, value in sorted(self.buckets.items())]}


def summarize_observers(observers):
    combined, coverage, support_coverage = defaultdict(Counts), Counter(), Counter()
    for observer in observers:
        coverage.update(observer.coverage)
        support_coverage[observer.support["reason"] or "verified"] += 1
        for key, value in observer.buckets.items():
            combined[key].merge(value)
    def aggregate(predicate):
        result = Counts()
        for key, value in combined.items():
            if predicate(key):
                result.merge(value)
        return result.result()
    groups = {}
    for phase in ("generation", "prompt"):
        for keys in ("content", "all_keys"):
            selector = lambda k: k[0] == phase and (keys == "all_keys" or k[3] == "content")
            groups[phase + "/" + keys] = {"overall": aggregate(selector),
                "by_target_slot": {slot: aggregate(lambda k, slot=slot: selector(k) and k[4] == slot)
                                   for slot in ("old", "new")},
                "by_question_type": {kind: {"overall": aggregate(lambda k, kind=kind: selector(k) and k[1] == kind),
                    "by_target_slot": {slot: aggregate(lambda k, kind=kind, slot=slot: selector(k) and k[1] == kind and k[4] == slot)
                                       for slot in ("old", "new")}}
                    for kind in ("latest", "year", "retain", "decoy", "babi", "other", "unlabelled")}}
    return {"coverage": dict(coverage), "support_mapping_question_counts": dict(support_coverage),
        "groups": groups,
        "definitions": {"pick_denominator": "two public slots with exactly one slot carrying a certified required-support key event; mixed is incorrect",
            "multi_support": "multiple required sentences retained as a separate leaf label; two supporting slots are ambiguous and excluded from pick accuracy",
            "mixed_in_slots_denominator": "two-slot reads with one or both public slots carrying certified support",
            "mixed_evicted_denominator": "two-slot reads with support key event in the current row lifetime but absent from both public slots",
            "lost_before_current_lifetime": "separate from slot eviction; support lost by collision/deletion/rebirth cannot certify mixed support",
            "margin_denominator": "unique-support reads with absolute delta >= fixed 0.1; no threshold fitting",
            "phase": "input position >= prompt token count is generation; final consumed output token is included even at budget end",
            "content_key": "any normalized key token matches ASCII [a-z]{3,}; same lexical proxy as historical audit",
            "historical_52_percent": "187/357 historical controlled generation-content positions only; current free-generated positions are not the same paired cohort",
            "provenance_limit": "a source key event in a slot does not prove its value retains recoverable semantic information"}}


@contextmanager
def observe_control_reads(runner, callback):
    """Delegate original V7 route exactly; wrap native only to attach metadata."""
    if type(runner) is not V7Runner:
        raise TypeError("control observation requires unmodified V7Runner")
    gate = runner.writer.readout_gate
    previous_native = vars(runner).get("native", MISSING)
    previous_route = vars(gate).get("route", MISSING)
    original_native, original_route = runner.native, gate.route
    active = {}
    def native(state, ids, start=0, orders=(1, 2, 3)):
        result = original_native(state, ids, start=start, orders=orders)
        if runner._gate_encoding_depth:
            return result
        active.clear()
        active.update(state=state, traces=runner.memory.read_trace(state, ids, start=start, allowed_orders=orders),
                      start=start, residual=result)
        return result
    def route(codes, hidden, available):
        result = original_route(codes, hidden, available)
        if not active:
            raise RuntimeError("control route has no matching native read metadata")
        residual = active["residual"]
        if len(hidden) != len(active["traces"]):
            raise RuntimeError("control read batch shape differs")
        # The common occurrence bias cancels. Returned logits retain the exact
        # legacy arithmetic; the original return tuple is never replaced.
        logits = result[2]
        two = residual.hits & available[:, 1] & available[:, 2]
        delta = torch.where(two, logits[:, 2]-logits[:, 1], torch.zeros_like(logits[:, 0]))
        callback({"position": torch.arange(active["start"], active["start"]+len(hidden), device=hidden.device),
            "hits": residual.hits.detach(), "available": available.detach(), "two_slots": two.detach(),
            "selected": result[1].detach(), "delta": delta.detach(),
            "traces": active["traces"], "state": active["state"]})
        active.clear()
        return result
    runner.native, gate.route = native, route
    try:
        yield
    finally:
        for obj, name, value in ((runner, "native", previous_native), (gate, "route", previous_route)):
            if value is MISSING:
                delattr(obj, name)
            else:
                setattr(obj, name, value)


def observe_reads(runner, callback):
    return observe_v8_reads(runner, callback) if isinstance(runner, V8Runner) else observe_control_reads(runner, callback)


@contextmanager
def suppress_legacy_trace(runner):
    previous = getattr(runner, "_read_path_source_index", MISSING)
    runner._read_path_source_index = None
    try:
        yield
    finally:
        if previous is MISSING:
            delattr(runner, "_read_path_source_index")
        else:
            runner._read_path_source_index = previous


@contextmanager
def zero_ages(runner):
    gate = runner.writer.readout_gate
    old, new = gate.e_old.detach().clone(), gate.e_new.detach().clone()
    try:
        with torch.no_grad():
            gate.e_old.zero_(); gate.e_new.zero_()
        yield
    finally:
        with torch.no_grad():
            gate.e_old.copy_(old); gate.e_new.copy_(new)


@torch.no_grad()
def write_with_provenance(runner, world):
    layout = source_layout(runner, world)
    if world.get("metadata", {}).get("controlled_task_revision") == "v7_slot_retention_controlled_v1":
        state = runner.write_world(world)
        index = runner._read_path_source_index
        if index is None:
            raise RuntimeError("controlled runtime did not expose its observed write provenance")
    else:
        with SlotRetentionCapture(runner, world) as capture:
            state = runner.write_world(world)
        index = source_index(capture.finish(state))
    if index["world_id"] != world["id"] or index["source_sha256"] != canonical(world["blocks"]):
        raise RuntimeError("captured write provenance belongs to a different source")
    return state.detach(), layout, index


def compact_generation(generated, limit):
    if (generated.get("provided_action_prefix") != "" or generated.get("vocabulary_mask") is not False
            or generated.get("memory_readonly") is not True or type(generated.get("completed")) is not bool
            or not isinstance(generated.get("tokens"), list) or len(generated["tokens"]) > limit):
        raise ValueError("generation violated the unforced, read-only EOS/token protocol")
    keys = ("text", "tokens", "completed", "prompt_tokens", "first_generated_token_id",
            "first_generated_token_text", "generated_tokens", "read_positions", "read_hits",
            "memory_readonly", "provided_action_prefix", "vocabulary_mask", "v8_selector_schema")
    result = {k: generated[k] for k in keys if k in generated}
    count = len(result["tokens"])
    result["termination"] = {"max_new_tokens": limit, "non_eos_tokens": count,
        "sampled_tokens_including_eos": count+int(result["completed"]),
        "normally_ended": result["completed"], "hit_max_new_tokens": not result["completed"] and count == limit}
    return result


def parameter_snapshot(runner):
    return {"writer": tensor_hash(runner.writer.state_dict().items()),
        "gradients": tensor_hash((n, p.grad) for n, p in runner.writer.named_parameters() if p.grad is not None),
        "backbone_versions": {n: p._version for n, p in runner.pilot.base.named_parameters()}}


@torch.no_grad()
def evaluate_selector_plan(runner, worlds, plan, out, metadata):
    """One free generation per frozen VAL item; optional same-path age ablation."""
    indexed = verify_validation_plan(plan, worlds, dataset_sha256=metadata["dataset_sha256"], split="val")
    if getattr(runner, "readout_arm", None) != "R" or metadata.get("readout_arm") != "R":
        raise ValueError("this fork is registered only for R")
    if metadata.get("fork_mode") != ("v8" if isinstance(runner, V8Runner) else "control"):
        raise ValueError("fork mode and actual reader differ")
    from eval_v6_readout import preflight_targets
    limit = metadata.get("max_new_tokens", 256)
    preflight = preflight_targets(runner, worlds, plan, max_new_tokens=limit, arm="R")
    out = Path(out)
    if out.exists():
        raise FileExistsError("validation outputs already exist")
    before = parameter_snapshot(runner)
    if metadata.get("writer_sha256") != before["writer"]:
        raise ValueError("terminal writer identity differs")
    out.mkdir(parents=True)
    write_json(out / "manifest.json", {"schema": SCHEMA, "status": "started", "metadata": metadata,
        "plan_sha256": plan["plan_sha256"], "preflight": preflight, "test_access": False,
        "record_byte_cap": RECORD_CAP, "per_position_trace_persisted": False})
    rows, observers, ablations = [], [], []
    current_world, state, layout, index = None, None, None, None
    started = time.monotonic()
    bytes_written, maximum_bytes = 0, 0
    try:
        with (out / "outputs.jsonl").open("xb") as stream:
            for item in plan["items"]:
                world = indexed[item["world_id"]]
                question = next(q for q in world["questions"] if q["id"] == item["question_id"])
                if current_world != world["id"]:
                    state, layout, index = write_with_provenance(runner, world)
                    current_world = world["id"]
                fingerprint = state_fingerprint(state)
                view = render_question(question, arm="R")
                prompt_ids = runner.pilot.ids(runner.prompt_text(view["question"]))
                support = support_provenance(runner, world, question, layout)
                observed = SelectorObserver(world, question, index, support, len(prompt_ids))
                with suppress_legacy_trace(runner), observe_reads(runner, observed):
                    generated = runner.generate_question(state, view["question"], limit=limit)
                generated = compact_generation(generated, limit)
                expected_positions = len(prompt_ids) + len(generated["tokens"])
                if observed.next_position != expected_positions or generated["prompt_tokens"] != len(prompt_ids):
                    raise RuntimeError("observed reads do not cover the actual causal generation path")
                generated.update(read_positions=expected_positions,
                    read_hits=sum(v for k, v in observed.coverage.items() if k.endswith("/hits")))
                observers.append(observed)
                ablated = None
                if isinstance(runner, V8Runner) and question_type(world, question) == "year":
                    ablated = SelectorObserver(world, question, index, support, len(prompt_ids))
                    ids = prompt_ids + generated["tokens"]
                    with zero_ages(runner), qa_scope(runner), observe_reads(runner, ablated):
                        runner.pilot.run_base(runner.pilot.embeddings(ids), residual=runner.native(state, ids))
                    if ablated.next_position != expected_positions:
                        raise RuntimeError("age ablation omitted an observed normal-path read position")
                    ablations.append(ablated)
                if state_fingerprint(state) != fingerprint:
                    raise RuntimeError("validation mutated historical memory")
                row = {**item, "readout_arm": "R", "question": question["question"],
                    "reference": {k: view[k] for k in ("answer", "kind", "needs_recall")},
                    "generation": generated, "selector": observed.result(),
                    "year_age_zero_same_path": None if ablated is None else ablated.result()}
                row["score"] = scoring.score_row(row, arm="R")
                encoded = (json.dumps(row, separators=(",", ":"), ensure_ascii=False, allow_nan=False)+"\n").encode()
                if len(encoded) > RECORD_CAP:
                    raise ValueError("compact validation row exceeds fixed 32 KiB cap")
                stream.write(encoded); stream.flush()
                bytes_written += len(encoded); maximum_bytes = max(maximum_bytes, len(encoded))
                rows.append({k: v for k, v in row.items() if k not in ("selector", "year_age_zero_same_path")})
                # Only the small sufficient statistics survive this question.
                # Retaining observer.index would keep every source world's
                # per-key metadata alive until the end of val320.
                for finished in (observed, ablated):
                    if finished is not None:
                        finished.index = None
                        finished.support = {**finished.support, "by_key": {}}
        if before != parameter_snapshot(runner):
            raise RuntimeError("evaluation modified model parameters or gradient buffers")
        summary = {"schema": SCHEMA, "status": "complete", "questions": len(rows),
            "readout_arm": "R", "fork_mode": metadata["fork_mode"], "plan_sha256": plan["plan_sha256"],
            "writer_sha256": before["writer"], "scoring": scoring.summarize_outputs(rows, arm="R", plan=plan, full_plan=True),
            "selector": summarize_observers(observers),
            "year_age_zero": {"method": "teacher-forced replay of each normal free generation's exact prompt+output token path; no second free generation and no answer score",
                "questions": len(ablations), "selector": summarize_observers(ablations)},
            "parameters_unchanged": True, "gradients_unchanged": True, "memory_readonly": True,
            "storage": {"outputs_bytes": bytes_written, "max_record_bytes": maximum_bytes,
                "mean_record_bytes": bytes_written/len(rows), "record_byte_cap": RECORD_CAP,
                "per_position_traces": False},
            "outputs_sha256": file_sha(out / "outputs.jsonl"), "elapsed_seconds": time.monotonic()-started,
            "selection_rule": "terminal checkpoint only; no tuning m/mu, validation checkpoint search, or TEST access"}
        write_json(out / "summary.json", summary)
        return summary
    except Exception as error:
        write_json(out / "failure.json", {"schema": SCHEMA, "status": "failed", "error": str(error),
            "completed_questions": len(rows), "original_outputs_preserved": True})
        raise


@torch.no_grad()
def evaluate_drift_segment(runner, state, segment, index):
    """Original KL arithmetic; independent QA contexts for all three passes."""
    import numpy as np
    from eval_v4_natural_drift import distribution_metrics, read_counts
    ids = [int(value) for value in segment]
    embeddings = runner.pilot.embeddings(ids)
    with qa_scope(runner):
        base_hidden, _ = runner.pilot.run_base(embeddings)
    with qa_scope(runner):
        empty_hidden, _ = runner.pilot.run_base(embeddings, residual=runner.native(runner.empty(), ids))
    if not torch.equal(base_hidden, empty_hidden):
        raise RuntimeError("empty memory changed natural drift hidden states")
    with qa_scope(runner):
        memory_hidden, _ = runner.pilot.run_base(embeddings, residual=runner.native(state, ids))
    total = {"kl_sum": 0., "kl_max": float("-inf"), "top1_flips": 0}
    for start in range(0, len(ids), 32):
        metrics = distribution_metrics(runner.pilot.logit(base_hidden[start:start+32]),
                                       runner.pilot.logit(memory_hidden[start:start+32]))
        total["kl_sum"] += metrics["kl_sum"]
        total["kl_max"] = max(total["kl_max"], metrics["kl_max"])
        total["top1_flips"] += metrics["top1_flips"]
    return {"segment_index": int(index), "tokens": len(ids),
        "segment_ids_sha256": hashlib.sha256(np.asarray(ids, dtype="<i4").tobytes()).hexdigest(),
        "empty_hidden_exact": True, "base_to_memory": total, "reads": read_counts(runner, state, ids)}


def prepare_drift_inputs(worlds, metadata):
    """Read/verify existing frozen inputs without constructing a model."""
    from eval_v7_campaign import (read_frozen_plan, verify_drift_plan, FROZEN_PLAN_FILES,
                                 evaluation_plan, bind_evaluation_dataset)
    from eval_v5_natural_drift import validate_pool
    import eval_hotpot_natural_drift as drift
    config = metadata.get("drift")
    if not isinstance(config, dict) or not all(config.get(k) for k in ("plan_path", "pool_path", "pool_manifest_path")):
        raise ValueError("terminal evaluation requires explicit frozen drift plan, pool, and pool manifest")
    plan = read_frozen_plan(config["plan_path"], "drift")
    pool, receipt = validate_pool(config["pool_path"], config["pool_manifest_path"])
    dataset_sha = metadata["dataset_sha256"]
    if config.get("evaluation_dataset"):
        selected, manifest = evaluation_plan.load_evaluation_worlds(config["evaluation_dataset"])
        runtime = bind_evaluation_dataset({"dataset_sha256": dataset_sha}, worlds, selected, manifest,
            config["evaluation_dataset"], plan)
        worlds, dataset_sha = selected, runtime["dataset_sha256"]
    historical = None
    if config.get("historical_plan_path"):
        if file_sha(config["historical_plan_path"]) != FROZEN_PLAN_FILES["drift"]:
            raise ValueError("historical drift plan differs from frozen bytes")
        historical = json.loads(Path(config["historical_plan_path"]).read_text(encoding="utf-8"))
    indexed = verify_drift_plan(plan, worlds, dataset_sha, receipt, historical)
    if plan["thresholds"] != drift.THRESHOLDS or plan["total_segments"] != 256 or plan["total_tokens"] != 32768:
        raise ValueError("fork drift must preserve the 256-segment/32768-token original check line")
    hashes = {key: file_sha(path) for key, path in config.items() if key.endswith("_path") or key == "evaluation_dataset" if path}
    expected = config.get("file_sha256")
    if expected is not None and expected != hashes:
        raise ValueError("drift input hashes differ from the prepared fork contract")
    return indexed, plan, pool, receipt, hashes


@torch.no_grad()
def evaluate_frozen_drift(runner, prepared, out):
    import eval_hotpot_natural_drift as drift
    indexed, plan, pool, receipt, hashes = prepared
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    before = parameter_snapshot(runner)
    rows, by_family = [], defaultdict(list)
    with (out / "segments.jsonl").open("x", encoding="utf-8", newline="\n") as stream:
        for item in plan["worlds"]:
            state = runner.write_world(indexed[item["world_id"]]).detach()
            fingerprint = state_fingerprint(state)
            for index in item["segment_indices"]:
                row = evaluate_drift_segment(runner, state, pool[index], index)
                row.update(world_id=item["world_id"], group_id=item["group_id"], family=item["family"])
                if state_fingerprint(state) != fingerprint:
                    raise RuntimeError("natural drift mutated stored memory")
                stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False)+"\n")
                stream.flush(); rows.append(row); by_family[item["family"]].append(row)
    if before != parameter_snapshot(runner):
        raise RuntimeError("natural drift modified parameters or gradient buffers")
    if len(rows) != plan["total_segments"] or sum(row["tokens"] for row in rows) != plan["total_tokens"]:
        raise RuntimeError("natural drift omitted its frozen budget")
    metrics = drift.aggregate(rows)
    summary = {"schema": "v8_frozen_natural_drift_v1", "status": "complete", "plan_sha256": plan["plan_sha256"],
        "input_file_sha256": hashes, "pool": receipt, "global_token_weighted": metrics,
        "by_family": {key: drift.aggregate(value) for key, value in sorted(by_family.items())},
        "review_thresholds": plan["thresholds"],
        "within_sample_review_thresholds": metrics["empty_hidden_exact"] and all(metrics[k] <= v for k, v in plan["thresholds"].items()),
        "threshold_interpretation": plan["threshold_role"], "parameters_unchanged": True, "memory_readonly": True,
        "read_scope": "independent QA scope per base/empty/filled segment, V8 uses its QA selector",
        "raw_sha256": file_sha(out / "segments.jsonl"), "per_position_traces": False}
    write_json(out / "summary.json", summary)
    return summary


def verify_terminal_update_contract(metadata):
    """Bind terminal progress to the prepared final-stage tail contract."""
    contract = metadata.get("fork_contract")
    if (not isinstance(contract, dict)
            or canonical(contract) != metadata.get("fork_contract_sha256")
            or contract.get("schema") != "v8_final_r_fork_v3"):
        raise ValueError("terminal evaluation requires the hash-bound prepared fork contract")
    stage = contract.get("final_stage")
    if not isinstance(stage, dict):
        raise ValueError("prepared fork contract lacks the final curriculum stage")
    requested, actual, shortfall, parent = (contract.get(key) for key in
        ("requested_updates", "updates", "shortfall_updates", "parent_step"))
    available = stage.get("available_updates")
    if (any(type(value) is not int for value in (requested, actual, available, shortfall, parent))
            or requested != 12288 or parent != 48322 or not 0 < available <= parent
            or actual != min(requested, available) or shortfall != requested - actual
            or type(stage.get("index")) is not int or stage["index"] < 0
            or not isinstance(stage.get("name"), str) or not stage["name"]
            or type(stage.get("original_first_step")) is not int
            or type(stage.get("original_last_step")) is not int
            or stage.get("original_first_step") != parent - available + 1
            or stage.get("original_last_step") != parent
            or contract.get("tail_slice") != [parent - actual, parent]
            or contract.get("new_global_step_range") != [parent + 1, parent + actual]):
        raise ValueError("prepared fork contract must use the final-stage tail up to 12288 updates")
    if (type(metadata.get("fork_updates")) is not int
            or type(metadata.get("fork_expected_updates")) is not int
            or metadata["fork_updates"] != actual or metadata["fork_expected_updates"] != actual
            or metadata.get("step") != parent + actual
            or contract.get("fork_mode") not in ("control", "v8")
            or metadata.get("fork_mode") != contract.get("fork_mode")):
        raise ValueError("terminal evaluation requires every update in the prepared fork contract")
    for name, expected in (("fork_requested_updates", requested),
                           ("fork_final_stage_available_updates", available),
                           ("fork_shortfall_updates", shortfall)):
        if name in metadata and (type(metadata[name]) is not int or metadata[name] != expected):
            raise ValueError("terminal update metadata differs from the prepared fork contract")
    return {"requested_updates": requested, "updates": actual,
            "final_stage_available_updates": available, "shortfall_updates": shortfall}


def evaluate_fork_terminal(runner, worlds, val_plan, out, metadata):
    """Trainer API: exactly one terminal val320 plus the frozen drift line."""
    update_contract = verify_terminal_update_contract(metadata)
    if len(val_plan.get("items", [])) != 320:
        raise ValueError("terminal fork evaluation requires frozen val320")
    expected = scoring.V75_VALIDATION_COUNTS
    planned = {(item["world_id"], item["question_id"]) for item in val_plan["items"]}
    counts = Counter(q["kind"] for world in worlds for q in world["questions"]
        if (world["id"], q["id"]) in planned)
    if dict(counts) != {"memory": expected["memory"], "absent": expected["unknown"], "common": expected["common"]}:
        raise ValueError("terminal validation group denominators differ")
    prepared_drift = prepare_drift_inputs(worlds, metadata)
    out = Path(out)
    if out.exists():
        raise FileExistsError("terminal evaluation has already been started; no silent rerun")
    out.mkdir(parents=True)
    was_training = runner.writer.training
    runner.writer.eval()
    try:
        validation = evaluate_selector_plan(runner, worlds, val_plan, out / "val320", metadata)
        drift = evaluate_frozen_drift(runner, prepared_drift, out / "drift")
    finally:
        runner.writer.train(was_training)
    result = {"schema": SCHEMA, "status": "complete", "validation": validation, "drift": drift,
              "test_access": False, "terminal_checkpoint_only": True, "validation_calls": 1,
              "update_contract": update_contract}
    write_json(out / "summary.json", result)
    return result
