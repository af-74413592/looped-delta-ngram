"""Separate fixed potential read pressure from observed, output-dependent reads.

Reference prefixes are tokenized only to freeze strata. They are never passed
to the language model. Actual branch observations delegate the original gate
and record its returned choices without recomputing or changing them.
"""
from __future__ import annotations

import hashlib
import json
import math
import re

from v6_readout_contract import validate_arm
from v7_answer_contract import canonical_numeric_answer
from v7_text_contract import target_text


SCHEMA = "v7_fixed_potential_read_path_age_v1"
OBSERVATION_SCHEMA = "v7_actual_read_branch_observation_v1"
ACTUAL_SCHEMA = "v7_output_dependent_read_path_age_v1"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def source_index(trace):
    """Counts use source events, independent of learned deletion or rebirth."""
    writes = {}
    for block in trace["blocks"]:
        for update in block["updates"]:
            identity = (tuple(update["row"]), tuple(update["key"]))
            writes.setdefault(identity, []).append(block["block_id"])
    return {"source_sha256": trace["layout"]["source_sha256"],
        "world_id": trace["layout"]["world_id"], "writes": writes,
        "raw_blocks": trace["layout"]["raw_blocks"],
        "final": {(tuple(row["row"]), tuple(row["key"])): row for row in trace["final_rows"]}}


def _answer_match(text, answer):
    # Match the first complete answer phrase, including inside R Recall.
    parts = re.split(r"\s+", canonical_numeric_answer(answer))
    pattern = r"(?<!\w)" + r"\s+".join(re.escape(part) for part in parts) + r"(?!\w)"
    return re.search(pattern, text, flags=re.IGNORECASE)


def fixed_prefix(runner, question, arm):
    """Only tokenizer operations. No forward receives these reference IDs."""
    validate_arm(arm)
    if getattr(runner, "readout_arm", arm) != arm:
        raise ValueError("runner and fixed prefix arm differ")
    prompt = runner.prompt_text(question["question"])
    continuation = target_text(question, arm=arm)
    match = _answer_match(continuation, question["answer"])
    if match is None:
        raise ValueError("reference answer boundary is unavailable")
    tokenizer = runner.pilot.tokenizer
    first = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
    full = tokenizer(prompt + continuation, add_special_tokens=False, return_offsets_mapping=True)
    prompt_ids, ids = list(first["input_ids"]), list(full["input_ids"])
    offsets = [tuple(pair) for pair in full["offset_mapping"]]
    if ids[:len(prompt_ids)] != prompt_ids or len(ids) != len(offsets):
        raise ValueError("reference continuation changed prompt tokenization")
    boundary = len(prompt) + match.start()
    cut = next((i for i in range(len(prompt_ids), len(ids)) if offsets[i][1] > boundary), len(ids))
    if cut == len(ids) or offsets[cut][0] < len(prompt):
        raise ValueError("reference answer token boundary is unavailable")
    prefix_ids = ids[:cut]
    return prefix_ids, {"prompt_tokens": len(prompt_ids), "reference_prefix_tokens": cut - len(prompt_ids),
        "reference_prefix_text": continuation[:match.start()], "answer_start_character": match.start(),
        "reference_target_sha256": digest(continuation), "prefix_ids_sha256": digest(prefix_ids),
        "boundary": "before the first token overlapping answer content anywhere in the reference target, including Recall",
        "reference_prefix_used_for_model_forward": False}


def fixed_potential_audit(runner, world, question, index, *, arm):
    """Pre-outcome min pressure over all support-carrying native candidates.

All 1..3-gram alternatives are included: deletion of a longer match can expose
a shorter one. Collision/deletion never removes a predefined question from
its stratum. This is a conservative potential route, not causal attribution.
"""
    validate_arm(arm)
    result = {"schema": SCHEMA, "readout_arm": arm, "world_id": world.get("id"),
        "question_id": question.get("id"), "source_sha256": index["source_sha256"],
        "status": "unknown", "minimum_writes_after_support": None, "candidate_keys": [],
        "support_chunk_ids": [], "prefix": None,
        "scope": "fixed source/reference potential paths; no predictions, learned gates or final residency select the cohort",
        "key_eligibility": "native 1..3-gram in the arm-specific pre-answer prefix with a collision-resolved write in a required support chunk",
        "component_scope": "potential mixed row or public occurrence slot; block provenance does not prove information retention",
        "failure_policy": "runtime deletion, collision and missing reads stay in the same fixed source-age stratum"}
    try:
        support = question.get("support_block_indices")
        if (not isinstance(support, list) or not support or len(set(support)) != len(support)
                or any(type(i) is not int or not 0 <= i < len(index["raw_blocks"]) for i in support)):
            raise ValueError("required support block metadata is unavailable")
        chunks = {chunk for i in support for chunk in index["raw_blocks"][i]["block_ids"]}
        if not chunks:
            raise ValueError("required support has no source tokens")
        ids, prefix = fixed_prefix(runner, question, arm)
        result.update(prefix=prefix, support_chunk_ids=sorted(chunks))
        pieces = tuple(runner.memory.normalizer(ids))
        possible = {}
        for position in range(len(pieces)):
            for order in (1, 2, 3):
                if position + 1 < order:
                    continue
                key = pieces[position + 1 - order:position + 1]
                row = (order - 1, runner.memory.hash_key(key))
                writes = index["writes"].get((row, key), [])
                relevant = sorted(chunks.intersection(writes))
                if not relevant:
                    continue
                identity = (row, key)
                if identity not in possible:
                    possible[identity] = {"row": list(row), "key": list(key), "prefix_positions": [],
                        "support_write_block_ids": relevant,
                        "writes_after_support": sum(block > max(relevant) for block in writes)}
                possible[identity]["prefix_positions"].append(position)
        candidates = sorted(possible.values(), key=lambda item: (item["writes_after_support"], item["row"], item["key"]))
        result.update(status="measured" if candidates else "no_support_path", candidate_keys=candidates,
            minimum_writes_after_support=min((row["writes_after_support"] for row in candidates), default=None))
        if not candidates:
            result["reason"] = "no pre-answer native candidate has a required support write"
    except (KeyError, TypeError, ValueError) as error:
        result["reason"] = str(error)
    # Runtime residency is deliberately absent from this identity.
    result["fixed_cohort_sha256"] = digest(result)
    return result


class ReadPathObserver:
    """Read-only recording of exact gate-selected components and openings."""
    def __init__(self, index):
        self.index, self.keys, self.records = index, {}, []

    def record(self, traces, state, selected, openings, injected):
        if selected is None or openings is None or len(traces) != len(selected):
            raise RuntimeError("actual read branch observation is incomplete")
        selections = selected.detach().cpu().tolist()
        opening_values = openings.detach().cpu().tolist()
        norms = injected.detach().float().norm(dim=-1).cpu().tolist()
        for item, selection, opening, norm in zip(traces, selections, opening_values, norms):
            if not math.isfinite(opening) or not math.isfinite(norm):
                raise ValueError("nonfinite observed read branch")
            row = item["row"]
            key_id = None
            if row is not None:
                identity = (tuple(row), tuple(item["key"]))
                key_id = digest([list(row), list(item["key"])])
                final = self.index["final"].get(identity)
                if final is None:
                    raise RuntimeError("read row is absent from its observed write trajectory")
                self.keys.setdefault(key_id, {"row": list(row), "key": list(item["key"]),
                    "source_write_block_ids": self.index["writes"].get(identity, []),
                    "mixed_provenance_block_ids": list(final["run_write_block_ids"]),
                    "public_occurrence_block_ids": [slot.block_id for slot in state.appearance_slots.get(row, ())]})
            self.records.append({"position": item["position"], "key_id": key_id,
                "selected_index": selection, "selected_component": "mixed" if selection == 0 else "occurrence",
                "opening": opening, "injected_norm": norm})

    def finish(self, generated, tokenizer, *, arm):
        tokens = generated.get("tokens")
        text = generated.get("text")
        offsets, alignment = None, "unavailable"
        if isinstance(tokens, list) and isinstance(text, str):
            encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
            if list(encoded["input_ids"]) == tokens:
                offsets = [list(pair) for pair in encoded["offset_mapping"]]
                alignment = "exact retokenization of actual generated text"
        return {"schema": OBSERVATION_SCHEMA, "readout_arm": arm,
            "source_sha256": self.index["source_sha256"], "world_id": self.index["world_id"],
            "prompt_tokens": generated.get("prompt_tokens"), "generated_tokens_sha256": digest(tokens),
            "generated_text_sha256": digest(text), "generated_token_offsets": offsets,
            "token_offset_alignment": alignment, "keys": self.keys, "reads": self.records,
            "scope": "exact native matches, hard selected mixed/K2 branch, opening and injected norm; no claim of causal contribution"}


def observed_path_audit(generated, fixed, *, arm):
    """Output-dependent descriptive strata; unknown cases retain a denominator."""
    result = {"schema": ACTUAL_SCHEMA, "readout_arm": validate_arm(arm), "status": "unknown",
        "minimum_writes_after_support": None, "eligible_reads": [],
        "scope": "output-dependent actual selected branches; descriptive only, never the fixed comparison cohort"}
    observed = generated.get("read_path_observation")
    if not isinstance(observed, dict) or observed.get("schema") != OBSERVATION_SCHEMA:
        return {**result, "reason": "legacy or missing per-position branch observation; plot-only rebucketing is unsupported"}
    if observed.get("readout_arm") != arm or fixed.get("readout_arm") != arm:
        raise ValueError("actual read path arm differs")
    if observed.get("source_sha256") != fixed.get("source_sha256"):
        raise ValueError("actual read observation and fixed source differ")
    if (observed.get("generated_text_sha256") != digest(generated.get("text"))
            or observed.get("generated_tokens_sha256") != digest(generated.get("tokens"))):
        raise ValueError("actual read observation belongs to different generated tokens")
    text, offsets = generated.get("text"), observed.get("generated_token_offsets")
    prompt_tokens = observed.get("prompt_tokens")
    if not isinstance(text, str) or not isinstance(offsets, list) or type(prompt_tokens) is not int:
        return {**result, "reason": "actual output token alignment is unavailable"}
    if arm == "X":
        boundary, rule = len(text) - len(text.lstrip()), "X first output content, whether correct or incorrect"
    elif text.startswith("Answer:") and "\n" not in text:
        boundary, rule = len("Answer:") + len(text[7:]) - len(text[7:].lstrip(" \t")), "R explicit answer-only form"
    else:
        prefix = (fixed.get("prefix") or {}).get("reference_prefix_text")
        if not isinstance(prefix, str) or not text.startswith(prefix) or len(text) <= len(prefix):
            return {**result, "reason": "R output diverged before a certified pre-answer boundary; do not use later Recall/Answer keys"}
        boundary, rule = len(prefix), "R matches the frozen prefix before the first answer content inside Recall or Answer"
    if boundary >= len(text):
        return {**result, "reason": "no output content at a certified boundary"}
    cut = next((i for i, (_, right) in enumerate(offsets) if right > boundary), None)
    if cut is None:
        return {**result, "reason": "answer boundary has no aligned token"}
    cutoff = prompt_tokens + cut
    support = set(fixed.get("support_chunk_ids", []))
    if not support:
        return {**result, "reason": "required support provenance is unavailable"}
    result.update(cutoff_input_position_exclusive=cutoff, boundary_rule=rule,
        answer_content_character=boundary, reads_after_answer_excluded=True)
    for item in observed.get("reads", []):
        if item["position"] >= cutoff or item["key_id"] is None or item["opening"] <= 0 or item["injected_norm"] <= 0:
            continue
        key = observed["keys"][item["key_id"]]
        choice = item["selected_index"]
        if choice == 0:
            provenance = key["mixed_provenance_block_ids"]
        else:
            slots = key["public_occurrence_block_ids"]
            if not 1 <= choice <= len(slots):
                raise ValueError("observed selected occurrence is unavailable")
            provenance = [slots[choice - 1]]
        relevant = support.intersection(provenance)
        if not relevant:
            continue
        age = sum(block > max(relevant) for block in key["source_write_block_ids"])
        result["eligible_reads"].append({**item, "key": key["key"], "row": key["row"],
            "support_block_ids": sorted(relevant), "writes_after_support": age})
    ages = [row["writes_after_support"] for row in result["eligible_reads"]]
    result.update(status="measured" if ages else "no_support_path",
        minimum_writes_after_support=min(ages, default=None))
    if not ages:
        result["reason"] = "no nonzero selected support-bearing branch before answer content"
    return result


def observed_residual(residual, observer, traces, state):
    """Wrap only residual metadata; delegate unchanged tensors and gate calls."""
    from v6_rolling_gate_runtime import RollingResidual

    class ObservedResidual(RollingResidual):
        def __call__(self, hidden, *, record_stats=True):
            gate = self.gate
            if getattr(gate, "_read_path_active", None) is not None:
                raise RuntimeError("nested read path observations are unsupported")
            active = {"selected": None, "openings": None}
            gate._read_path_active = active
            try:
                result = super().__call__(hidden, record_stats=record_stats)
                observer.record(traces, state, active["selected"], active["openings"], result)
                return result
            finally:
                del gate._read_path_active

    return ObservedResidual(residual.values, residual.codes, residual.hits, residual.gate, residual.available)
