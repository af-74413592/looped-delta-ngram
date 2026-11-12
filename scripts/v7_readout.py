"""V7-only answer and Recall scoring without changing frozen V6 evidence.

Raw generations and references are retained. Numeric sentence punctuation and
the deliberate single Recall-line prefix are the only new equivalences. The
old scorer's complete result accompanies each score for paired re-analysis.
"""
from __future__ import annotations

import copy
from collections import defaultdict
from types import FunctionType

import eval_v6_readout as v6
from v7_answer_contract import normalized_answer
from v7_text_contract import canonical_source_text, strip_one_boundary_space, target_text


MEMORY_ROLES = ("latest", "slot", "retain")
FORGETTING_BINS = ((0, 2), (2, 4), (4, 8), (8, 16), (16, 32), (32, None))
LEGACY_FORGETTING_BINS = FORGETTING_BINS[1:]


def memory_role_metadata(question, audit=None, *, world=None):
    """Keep the declared task separate from its observed write-path coverage.

    Missing legacy labels are not inferred from years, names or generation.
    A retain label alone never establishes that a value has only a mixed-row
    path; the independent runtime audit is copied verbatim when available.
    """
    if question.get("kind") != "memory":
        return {}
    role = question.get("memory_role")
    if role is not None and role not in MEMORY_ROLES:
        raise ValueError("unknown declared V7 memory role")
    result = {"memory_role": role or "unlabelled"}
    if world is not None:
        metadata = world.get("metadata", {})
        length = metadata.get("memory_length_class")
        if length is not None and length not in ("short", "long"):
            raise ValueError("unknown memory length class")
        if length is not None:
            result["memory_length_class"] = length
        if "tokenized_source_chunks" in metadata:
            result["tokenized_source_chunks"] = metadata["tokenized_source_chunks"]
    for name in ("focal_entity", "support_block_indices"):
        if name in question:
            result[name] = copy.deepcopy(question[name])
    if audit is not None:
        if not isinstance(audit, dict):
            raise ValueError("slot/retention audit must be an object")
        actual = audit.get("actual_memory_role")
        count = audit.get("writes_after_eviction")
        if actual is not None and actual not in MEMORY_ROLES:
            raise ValueError("unknown observed V7 memory role")
        if count is not None and (type(count) is not int or count < 0):
            raise ValueError("writes after eviction must be a nonnegative integer or null")
        since_support = audit.get("writes_after_support")
        if since_support is not None and (type(since_support) is not int or since_support < 0):
            raise ValueError("writes after support must be a nonnegative integer or null")
        if audit.get("declared_memory_role") not in (None, role):
            raise ValueError("runtime audit and declared memory role differ")
        result["slot_retention_audit"] = copy.deepcopy(audit)
    return result


def memory_role_group_keys(reference):
    """Return declared role, observed role and an honest eviction-count bin."""
    if reference.get("kind") != "memory":
        return None
    role = reference.get("memory_role", "unlabelled")
    if role not in (*MEMORY_ROLES, "unlabelled"):
        raise ValueError("unknown declared V7 memory role")
    audit = reference.get("slot_retention_audit")
    actual = "unverified" if audit is None else audit.get("actual_memory_role") or "unavailable"
    if actual not in (*MEMORY_ROLES, "unverified", "unavailable"):
        raise ValueError("unknown observed V7 memory role")
    count = None if audit is None else audit.get("writes_after_eviction")
    if count is not None and (type(count) is not int or count < 0):
        raise ValueError("writes after eviction must be a nonnegative integer or null")
    if role != "retain":
        bucket = None
    elif audit is None:
        bucket = "unverified"
    elif actual != "retain":
        bucket = "unavailable_or_role_mismatch"
    else:
        bucket = "unavailable_count" if count is None else str(count)
    return role, actual, bucket


def summarize_memory_roles(rows, metric):
    """Group already observed outcomes without dropping unavailable paths."""
    declared, actual, evicted = defaultdict(list), defaultdict(list), defaultdict(list)
    memory_rows = []
    for row in rows:
        reference = row.get("reference", row)
        keys = memory_role_group_keys(reference)
        if keys is None:
            continue
        memory_rows.append(row)
        role, observed, bucket = keys
        declared[role].append(row)
        actual[observed].append(row)
        if bucket is not None:
            evicted[bucket].append(row)
    return {
        "memory_questions": len(memory_rows),
        "by_memory_role": {role: metric(declared.get(role, [])) for role in (*MEMORY_ROLES, "unlabelled")},
        "by_actual_memory_role": {role: metric(values) for role, values in sorted(actual.items())},
        "retain_by_writes_after_eviction": {key: metric(values) for key, values in sorted(evicted.items(),
            key=lambda item: (not item[0].isdigit(), int(item[0]) if item[0].isdigit() else item[0]))},
        "grouping_scope": "declared roles retain every question, including collision/deletion/unverified failures; observed roles and eviction counts come only from runtime write-path audit",
        "eviction_count_definition": "exact subsequent same-key writes after the support leaves K=2; zero is the eviction write itself; missing/reset lifetimes are separate bins",
        "retain_is_not_exclusive_mixed_row_evidence": True,
    }


def summarize_memory_role_generations(rows, *, arm):
    """Strict, unforced free-generation accuracy, never teacher-forced top-1."""
    scored = []
    for incoming in rows:
        row = copy.deepcopy(incoming)
        reference, generated = row["reference"], row["generation"]
        row["score"] = score_output(generated["text"], generated["completed"], reference["answer"],
            arm=arm, kind=reference["kind"], needs_recall=reference["needs_recall"],
            support=reference.get("recall"), family=row.get("family"))
        scored.append(row)
    def metric(values):
        count = len(values)
        correct = sum(row["score"]["strict_answer_correct"] for row in values)
        return {"questions": count, "strict_answer_correct": correct,
            "free_generation_strict_accuracy": correct / count if count else None,
            "completed": sum(bool(row["generation"]["completed"]) for row in values)}
    return {"schema": "v7_memory_role_free_generation_v1",
        "metric_scope": "unforced free generation; EOS, output grammar and V7 answer equality required; no gold Recall or gold target prefix supplied",
        **summarize_memory_roles(scored, metric)}


def summarize_legacy_focal_key_curve(rows, *, arm):
    """Historical-task free-generation curves on actual same-key write age.

    Latest questions remain in the role table, not in a historical retention
    curve. An unmeasured source-event age stays in coverage; budget deletion
    or a reset lifetime does not remove a question with a measured write age.
    Empty bins have null accuracy. Length class is frozen source metadata,
    never guessed from the number of unsplit strings in ``world['blocks']``.
    """
    grouped, role_groups = defaultdict(list), defaultdict(list)
    coverage = {"historical_questions": 0, "missing_actual_write_age": 0,
        "below_first_bin": 0, "binned_questions": 0, "unclassified_length_questions": 0}
    for row in rows:
        reference = row["reference"]
        if reference.get("kind") != "memory" or reference.get("memory_role") not in ("slot", "retain"):
            continue
        coverage["historical_questions"] += 1
        audit = reference.get("slot_retention_audit") or {}
        age = audit.get("writes_after_support")
        if age is None:
            coverage["missing_actual_write_age"] += 1
            continue
        if type(age) is not int or age < 0:
            raise ValueError("forgetting curve requires a nonnegative integer actual write age")
        if age < LEGACY_FORGETTING_BINS[0][0]:
            coverage["below_first_bin"] += 1
            continue
        length = reference.get("memory_length_class", "unclassified")
        if length not in ("short", "long", "unclassified"):
            raise ValueError("unknown memory length class")
        coverage["unclassified_length_questions"] += length == "unclassified"
        coverage["binned_questions"] += 1
        bucket = next((left, right) for left, right in LEGACY_FORGETTING_BINS if age >= left and (right is None or age < right))
        generated = row["generation"]
        score = score_output(generated["text"], generated["completed"], reference["answer"],
            arm=arm, kind=reference["kind"], needs_recall=reference["needs_recall"],
            support=reference.get("recall"), family=row.get("family"))
        correct = bool(score["strict_answer_correct"])
        grouped[(length, bucket)].append(correct)
        role_groups[(reference["memory_role"], length, bucket)].append(correct)
    def bins_for(role=None):
        bins = []
        for length in ("short", "long", "unclassified"):
            for left, right in LEGACY_FORGETTING_BINS:
                values = (grouped[(length, (left, right))] if role is None
                          else role_groups[(role, length, (left, right))])
                count, correct = len(values), sum(values)
                bins.append({"memory_length_class": length, "writes_after_support_min": left,
                    "writes_after_support_max_exclusive": right,
                    "bin": f"[{left},{right if right is not None else '+inf'})",
                    "questions": count, "correct": correct,
                    "free_generation_strict_accuracy": correct / count if count else None})
        return bins
    return {"schema": "v7_legacy_focal_key_forgetting_curve_v1", "readout_arm": arm,
        "metric_scope": "LEGACY single-name-key pressure; not effective read-path age; historical reproduction only",
        "age_definition": "actual collision-resolved subsequent writes of the focal exact normalized name key after support; source-event age spans budget deletion/rebirth and does not require a surviving row",
        "empty_bin_policy": "null accuracy with zero denominator; never impute zero accuracy",
        "coverage": coverage, "bins": bins_for(),
        "by_memory_role": {role: {"bins": bins_for(role)} for role in ("slot", "retain")}}


def _path_curve(rows, *, arm, actual=False):
    from v7_read_path_age import SCHEMA, observed_path_audit
    grouped, special, roles = defaultdict(list), defaultdict(list), defaultdict(list)
    coverage = {"historical_questions": 0, "binned_questions": 0,
        "special_stratum_questions": 0, "legacy_only_questions": 0,
        "unclassified_length_questions": 0}
    observations = []
    for row in rows:
        reference = row["reference"]
        role = reference.get("memory_role")
        if reference.get("kind") != "memory" or role not in ("slot", "retain"):
            continue
        if row.get("readout_arm", arm) != arm:
            raise ValueError("forgetting curves cannot mix R/X read paths")
        coverage["historical_questions"] += 1
        fixed = (reference.get("slot_retention_audit") or {}).get("read_path_age")
        if fixed is None:
            coverage["legacy_only_questions"] += 1
            audit = {"status": "legacy_only", "minimum_writes_after_support": None,
                "reason": "old name-key age cannot be relabelled as a read-path age"}
        else:
            if not isinstance(fixed, dict) or fixed.get("schema") != SCHEMA or fixed.get("readout_arm") != arm:
                raise ValueError("fixed read-path schema or arm differs")
            audit = observed_path_audit(row["generation"], fixed, arm=arm) if actual else fixed
        status, age = audit.get("status"), audit.get("minimum_writes_after_support")
        if status not in ("measured", "unknown", "no_support_path", "legacy_only"):
            raise ValueError("unknown read-path observation status")
        if ((status == "measured" and (type(age) is not int or age < 0))
                or (status != "measured" and age is not None)):
            raise ValueError("measured read-path age requires a nonnegative integer; missing paths require null")
        length = reference.get("memory_length_class", "unclassified")
        if length not in ("short", "long", "unclassified"):
            raise ValueError("unknown memory length class")
        coverage["unclassified_length_questions"] += length == "unclassified"
        generated = row["generation"]
        correct = bool(score_output(generated["text"], generated["completed"], reference["answer"],
            arm=arm, kind=reference["kind"], needs_recall=reference["needs_recall"],
            support=reference.get("recall"), family=row.get("family"))["strict_answer_correct"])
        if status == "measured":
            bucket = next((lo, hi) for lo, hi in FORGETTING_BINS if lo <= age and (hi is None or age < hi))
            grouped[(length, bucket)].append(correct)
            roles[(role, length, bucket)].append(correct)
            coverage["binned_questions"] += 1
        else:
            special[(length, status)].append(correct)
            coverage["special_stratum_questions"] += 1
        if actual:
            observations.append({"id": row.get("id"), "world_id": row.get("world_id"),
                "question_id": row.get("question_id"), "audit": audit})
    def metric(values):
        return {"questions": len(values), "correct": sum(values),
            "free_generation_strict_accuracy": sum(values) / len(values) if values else None}
    def bins_for(role=None):
        return [{"memory_length_class": length, "writes_after_support_min": lo,
            "writes_after_support_max_exclusive": hi, "bin": f"[{lo},{hi if hi is not None else '+inf'})",
            **metric(grouped[(length, (lo, hi))] if role is None else roles[(role, length, (lo, hi))])}
            for length in ("short", "long", "unclassified") for lo, hi in FORGETTING_BINS]
    extra = [{"memory_length_class": length, "bin": status, **metric(values)}
             for (length, status), values in sorted(special.items())]
    result = {"coverage": coverage, "bins": bins_for(), "special_strata": extra,
        "by_memory_role": {role: {"bins": bins_for(role)} for role in ("slot", "retain")},
        "denominator_check": {"all_historical_questions": coverage["historical_questions"],
            "numeric_plus_explicit_special_strata": sum(row["questions"] for row in bins_for() + extra)},
        "grouping_depends_on_generated_output": actual}
    if actual:
        result["per_question"] = observations
    return result


def summarize_forgetting_curve(rows, *, arm):
    """Fixed weakest-potential-key strata, with separate actual-route evidence."""
    rows = list(rows)
    fixed = _path_curve(rows, arm=arm)
    return {"schema": "v7_read_path_forgetting_curve_v2", "readout_arm": arm,
        "metric_scope": "free-generation accuracy on fixed potential-path strata; reference prefixes are only tokenized, never provided to generation",
        "age_definition": "minimum subsequent collision-resolved same-key source writes among support-bearing native candidates in this arm's fixed pre-answer prefix",
        "fixed_potential_is_not_actual_route_or_causal_contribution": True,
        "empty_bin_policy": "null accuracy; [0,2), no_support_path, unknown and legacy_only remain explicit",
        **fixed,
        "actual_trajectory": {"scope": "output-dependent selected mixed/K2 branches before a certified actual answer-content boundary; descriptive, not the primary comparison cohort",
            **_path_curve(rows, arm=arm, actual=True)},
        "legacy_focal_key_curve": summarize_legacy_focal_key_curve(rows, arm=arm)}


def scoring_contract():
    return {
        "schema": "v7_answer_and_recall_scoring_v2",
        "answer": "case/whitespace normalization; remove one terminal period only on a pure numeric short answer",
        "recall": "ignore at most the one prescribed ASCII leading space per physical Recall line",
        "raw_generation_and_reference_preserved": True,
        "original_v6_score_preserved": True,
        "hotpot_official_em_f1_unchanged": True,
    }


def score_output(text, completed, answer, *, arm, kind, needs_recall,
                 support=None, family=None):
    original = v6.score_output(text, completed, answer, arm=arm, kind=kind,
                               needs_recall=needs_recall, support=support, family=family)
    result = copy.deepcopy(original)
    field = result["answer_field"]
    correct = field is not None and normalized_answer(field) == normalized_answer(answer)
    loose = result["loose_answer_field"]
    loose_correct = loose is not None and normalized_answer(loose) == normalized_answer(answer)
    result.update(field_answer_correct=correct,
        strict_answer_correct=bool(completed and result["format_valid"] and result["unique_final_answer"] and correct),
        loose_field_answer_correct=loose_correct,
        loose_completed_answer_correct=bool(completed and loose_correct),
        original_v6_score=original,
        scoring_contract=scoring_contract()["schema"])
    if support and result["recall_body"] is not None:
        # The old Recall diagnostic strips the body as a whole, losing the
        # first line's indentation. Parse this span from the original text.
        lines = v6._text(text).split("\n")
        inline = lines[0][len("Recall:"):]
        raw_body = "\n".join(([inline] if inline else []) + lines[1:-1])
        body = strip_one_boundary_space(raw_body)
        # Raw supports retain their spelling. Existing source indentation is
        # first rendered according to the V7 one-space line-prefix contract.
        expected = [strip_one_boundary_space(canonical_source_text(sentence)) for sentence in support]
        result["recall_body_before_boundary_normalization"] = raw_body
        result["recall_body_exact"] = body == "\n".join(expected)
        result["recall_support_ordered_exact"] = v6.v5._ordered_support(body, expected)
    return result


def _local_function(template, replacements):
    result = FunctionType(template.__code__, {**template.__globals__, **replacements},
                          name=template.__name__, argdefs=template.__defaults__, closure=template.__closure__)
    result.__kwdefaults__ = copy.copy(template.__kwdefaults__)
    return result


def summarize_outputs(rows, *, plan, full_plan, arm):
    result = _local_function(v6.summarize_outputs, {"score_output": score_output})(
        rows, plan=plan, full_plan=full_plan, arm=arm)
    result["metric_definitions"].update(
        field_answer_correct="R final Answer field / X full trimmed output; casefold and whitespace folding, with numeric-only terminal-period normalization",
        strict_answer_correct="EOS plus unchanged R/X output grammar and V7 normalized answer-field equality",
        recall_quality_scope="R literal support coverage and Recall-body identity after removing only the prescribed one ASCII word-boundary space per line; not a selection criterion")
    original = v6.summarize_outputs(rows, plan=plan, full_plan=full_plan, arm=arm)
    result["original_v6_metrics"] = {k: original[k] for k in ("overall", "strata", "macro_strict_accuracy", "macro_selection_accuracy")}
    result["memory_role_metrics"] = summarize_memory_role_generations(rows, arm=arm)
    result["forgetting_curve"] = summarize_forgetting_curve(rows, arm=arm)
    return result


def adapt_evaluator(template, schema, *, worlds=None, runner=None):
    """Bind scoring and optional reference metadata without altering V6.

    The frozen evaluator appends the same row object to its in-memory list
    immediately before publishing it. Enrich that reference at publication,
    retaining original plan bytes and the strict original occurrence checks.
    Cached generations carry their own write audit; never substitute the live
    runner's last world when replaying a previously generated occurrence.
    """
    bindings = {"EVAL_SCHEMA": schema, "target_text": target_text,
        "score_output": score_output, "summarize_outputs": summarize_outputs}
    if worlds is not None:
        sources = {world["id"]: world for world in worlds}
        questions = {(world["id"], question["id"]): question for world in worlds
                     for question in world["questions"]}
        append = template.__globals__.get("append", v6.append)

        def append_with_metadata(path, row):
            if "reference" in row and "generation" in row:
                question = questions[(row["world_id"], row["question_id"])]
                cached = row["generation"].get("v7_diagnostics")
                if cached is not None:
                    write = cached.get("write", {})
                else:
                    write = getattr(runner, "last_write_diagnostics", None) or {}
                    if write.get("world_id") != row["world_id"]:
                        write = {}
                audit = write.get("slot_retention_by_question", {}).get(row["question_id"])
                row["reference"].update(memory_role_metadata(question, audit, world=sources[row["world_id"]]))
            return append(path, row)

        bindings["append"] = append_with_metadata
    return _local_function(template, bindings)
