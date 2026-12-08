"""Shared, model-free R/X scoring for offline shared and native QA evaluation.

The lenient rule reads the last Answer: field, or the whole trimmed output
if there is no label. The field can start on the next nonblank line.
All three accuracy metrics require normal EOS completion.
"""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import string

POLICY_SCHEMA = "memory_qa_shared_three_metrics"
VALIDATION_STRATA = tuple(sorted(
    [f"{family}/{kind}" for family in ("babi_qa1", "babi_qa2", "controlled_relation_time")
     for kind in ("memory", "absent", "common")] + ["hotpotqa/memory"]))
VALIDATION_COUNTS = {"memory": 208, "unknown": 56, "common": 56}
_NUMBER = re.compile(r"[+-]?(?:(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_DELETE_PUNCTUATION = str.maketrans("", "", string.punctuation)
_ARTICLES = re.compile(r"\b(a|an|the)\b")
_GROUPS = {"memory": "memory", "absent": "unknown", "common": "common"}
_LABELS = {"memory": "\u8bb0\u5fc6\u9898\u5408\u8ba1", "unknown": "\u8be5\u7b54 unknown", "common": "\u5e38\u8bc6\u9898"}


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def policy_contract():
    return {"schema": POLICY_SCHEMA,
        "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "lenient_parser": "same R/X parser: last Answer: field, inline or on the next nonblank non-label line; otherwise whole trimmed output if no label",
        "normalization": "casefold and whitespace folding; remove one terminal period only on a pure numeric answer",
        "termination": "generation.completed must be boolean and certify normal EOS; incomplete output scores zero",
        "strict": "R requires a unique final Answer field, direct or preceded by a Recall header and nonempty body. The Recall header permits trailing spaces and tabs. X uses whole-output equality. EOS required",
        "normalized_em": "normal EOS and exact equality of the lenient answer field and reference.answer after lowercasing, deleting ASCII punctuation, removing whole-word English articles and folding whitespace",
        "duplicate_answer_and_trailing_text": "diagnostic only for lenient scoring",
        "headline": "memory; unknown and common separately; strict, lenient and normalized EM side by side",
        "primary_metric": "normalized_em_macro", "checkpoint_policy": "fixed_endpoint",
        "macro": "equal weight over every registered stratum; complete validation only",
        "hotpot": "same normalized-answer equality for new lenient macro; historical official EM remains a separate diagnostic/old-rule input"}


def policy_sha256():
    return hashlib.sha256(_canonical(policy_contract())).hexdigest()


def normalized_answer(value):
    if not isinstance(value, str):
        return None
    value = value.strip()
    if value.endswith(".") and _NUMBER.fullmatch(value[:-1]):
        value = value[:-1]
    return " ".join(value.split()).casefold()


def normalize_squad_answer(value):
    """SQuAD/HotpotQA normalization for the standalone shared scorer."""
    return " ".join(_ARTICLES.sub(" ", value.lower().translate(_DELETE_PUNCTUATION)).split())


def _answer_value(lines, header):
    """Return the field's text and the last line consumed by the field."""
    value = lines[header][len("Answer:"):].strip()
    if not value:
        for pos in range(header + 1, len(lines)):
            candidate = lines[pos].strip()
            if candidate:
                if not candidate.startswith(("Answer:", "Recall:")):
                    return candidate, pos
                break
    return value, header


def score_output(text, completed, answer, *, arm, kind=None, needs_recall=None):
    if arm not in ("R", "X"):
        raise ValueError("readout arm must be R or X")
    if not isinstance(text, str) or not isinstance(answer, str) or not answer.strip():
        raise ValueError("generated text and nonempty reference answer must be strings")
    if type(completed) is not bool:
        raise ValueError("completed must be an explicit normal-EOS boolean")
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    lines = text.split("\n") if text else []
    headers = [i for i, line in enumerate(lines) if line.startswith("Answer:")]
    header = headers[-1] if headers else None
    loose, end = _answer_value(lines, header) if headers else (text, None)
    unique_final = len(headers) == 1 and end == len(lines) - 1
    direct = unique_final and header == 0
    recall_body = lines[1:header] if unique_final else []
    recall = (bool(recall_body) and lines[0].rstrip(" \t") == "Recall:"
              and any(line.strip() for line in recall_body)
              and all(line.rstrip(" \t") != "Recall:" for line in recall_body))
    field = text if arm == "X" else (loose if headers else None)
    valid = bool(field and (direct or recall)) if arm == "R" else bool(text)
    unique = unique_final if arm == "R" else bool(text)
    correct = field is not None and normalized_answer(field) == normalized_answer(answer)
    loose_correct = normalized_answer(loose) == normalized_answer(answer)
    return {"completed": completed, "readout_arm": arm, "answer_field": field,
        "format_valid": valid, "unique_final_answer": unique,
        "field_answer_correct": correct,
        "strict_answer_correct": bool(completed and valid and unique and correct),
        "loose_answer_field": loose, "loose_field_answer_correct": loose_correct,
        "loose_completed_answer_correct": bool(completed and loose_correct),
        "lenient_answer_correct": bool(completed and loose_correct),
        "normalized_em": completed and normalize_squad_answer(loose) == normalize_squad_answer(answer),
        "answer_line_count": len(headers), "duplicate_answer_lines": len(headers) > 1,
        "trailing_text_after_answer": bool(headers and end != len(lines) - 1),
        "explicit_recall": bool(lines and lines[0].startswith("Recall:"))}


def score_row(row, *, arm):
    if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"]:
        raise ValueError("each raw row needs a nonempty occurrence id")
    if not isinstance(row.get("stratum"), str) or not row["stratum"]:
        raise ValueError("each raw row needs a stratum")
    if row.get("readout_arm", arm) != arm:
        raise ValueError("cannot mix readout arms")
    reference, generation = row.get("reference"), row.get("generation")
    if not isinstance(reference, dict) or reference.get("kind") not in _GROUPS or not isinstance(generation, dict):
        raise ValueError("raw reference/generation or question kind is invalid")
    if generation.get("completed") is True and (
            generation.get("truncated") is True
            or generation.get("finish_reason") in ("length", "max_tokens", "max_new_tokens", "error", "cancelled")):
        raise ValueError("completed EOS flag conflicts with explicit truncation/failure metadata")
    return score_output(generation.get("text"), generation.get("completed"), reference.get("answer"),
                        arm=arm, kind=reference["kind"], needs_recall=reference.get("needs_recall"))


def _metrics(scores):
    total = len(scores)
    def metric(key):
        correct = sum(s[key] for s in scores)
        return {"correct": correct, "total": total, "rate": correct / total if total else None}
    return {"total": total, "strict": metric("strict_answer_correct"),
            "lenient": metric("lenient_answer_correct"), "normalized_em": metric("normalized_em")}


def summarize_outputs(rows, *, arm, plan=None, full_plan=True, expected_strata=None, expected_counts=None):
    if arm not in ("R", "X") or type(full_plan) is not bool:
        raise ValueError("arm and full_plan must be explicit")
    rows = list(rows)
    ids = [row.get("id") for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate occurrence id")
    if plan is not None:
        planned = {item["id"]: item for item in plan["items"]}
        if len(planned) != len(plan["items"]):
            raise ValueError("duplicate plan occurrence")
        for row in rows:
            item = planned.get(row.get("id"))
            if item is None or any(row.get(k) != v for k, v in item.items()):
                raise ValueError("raw occurrence differs from the registered plan")
        if full_plan and set(ids) != set(planned):
            raise ValueError("full-plan evaluation omitted an occurrence")
        registered = tuple(plan["strata"])
        if expected_strata is not None and set(expected_strata) != set(registered):
            raise ValueError("expected strata differ from the plan")
        expected_strata = registered
    if expected_strata is None:
        if full_plan:
            raise ValueError("full-plan macro requires registered expected_strata or plan")
        expected_strata = sorted({row.get("stratum") for row in rows})
    expected_strata = tuple(expected_strata)
    if (not expected_strata or len(set(expected_strata)) != len(expected_strata)
            or any(not isinstance(s, str) or not s for s in expected_strata)):
        raise ValueError("expected strata must be unique nonempty names")
    groups, strata, scored = defaultdict(list), defaultdict(list), []
    for row in rows:
        score = score_row(row, arm=arm)
        if row["stratum"] not in expected_strata:
            raise ValueError("unregistered stratum")
        groups[_GROUPS[row["reference"]["kind"]]].append(score)
        strata[row["stratum"]].append(score)
        scored.append(score)
    if full_plan and set(strata) != set(expected_strata):
        raise ValueError("full-plan evaluation omitted a selection stratum")
    if expected_counts is not None:
        if (set(expected_counts) != set(_LABELS)
                or any(type(n) is not int or n < 0 for n in expected_counts.values())):
            raise ValueError("expected counts require memory/unknown/common nonnegative integers")
        if full_plan and any(len(groups[k]) != n for k, n in expected_counts.items()):
            raise ValueError("question-group denominators differ from the registered counts")
    group_metrics = {k: {"label": label, **_metrics(groups[k])} for k, label in _LABELS.items()}
    stratum_metrics = {name: _metrics(strata[name]) for name in expected_strata}
    def macro(key):
        return sum(s[key]["rate"] for s in stratum_metrics.values()) / len(expected_strata) if full_plan else None
    return {"schema": POLICY_SCHEMA, "scoring_policy_sha256": policy_sha256(),
        "readout_arm": arm, "full_plan": full_plan, "questions": len(rows),
        "headline": {"group": "memory", **group_metrics["memory"]},
        "groups": group_metrics, "strata": stratum_metrics,
        "overall_diagnostic": _metrics(scored), "strict_macro": macro("strict"),
        "lenient_macro": macro("lenient"), "normalized_em_macro": macro("normalized_em"),
        "primary_metric": "normalized_em_macro", "checkpoint_policy": "fixed_endpoint",
        "macro_strata": list(expected_strata), "macro_weighting": "equal per registered stratum",
        "diagnostics": {"incomplete": sum(not s["completed"] for s in scored),
            "duplicate_answer_lines": sum(s["duplicate_answer_lines"] for s in scored),
            "trailing_text_after_answer": sum(s["trailing_text_after_answer"] for s in scored)}}
