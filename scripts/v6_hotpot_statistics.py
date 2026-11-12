"""Pre-registered, descriptive V6 HotpotQA termination and paired statistics.

No statistic in this module is a validation or checkpoint-selection metric.
"""
from __future__ import annotations

import copy
import hashlib
import json

import numpy as np


SCHEMA = "v6_hotpot_statistics_v1"
MAX_NEW_TOKENS = 256
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 17
SCORE_FIELDS = ("hotpot_official_f1", "loose_hotpot_official_f1")


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False).encode("utf-8")).hexdigest()


def analysis_contract():
    return {
        "schema": SCHEMA, "max_new_tokens": MAX_NEW_TOKENS,
        "groups": ["all", "bridge", "comparison"],
        "f1_scale": "0 to 1; multiply means, differences and interval endpoints by 100 for F1 points",
        "score_fields": list(SCORE_FIELDS),
        "score_parser": "arm-specific official HotpotQA F1 plus the common loose parser; unchanged V6 scoring",
        "hit_max_new_tokens": "256 non-EOS output tokens and no EOS; generation exhausted its budget",
        "sampled_budget_reached": "256 sampled tokens including EOS when emitted; includes normal EOS at the final step",
        "normally_ended": "completed=True: EOS emitted within the 256-step generation budget, including at step 256",
        "normal_subset_pairing": "select candidate EOS-completed IDs only, then use the closed-book output on exactly those IDs regardless of its termination; descriptive conditional subset",
        "bootstrap": {"replicates": BOOTSTRAP_REPLICATES, "seed": BOOTSTRAP_SEED,
            "confidence_level": .95, "method": "paired percentile bootstrap of candidate-minus-closed-book per-question F1 differences",
            "sampling": "IID question IDs with replacement within each reported type and subset; same resampled indices for both outputs; sorted IDs, NumPy PCG64",
            "percentiles": [2.5, 97.5], "quantile_method": "linear"},
        "empty_subset": "n=0 with null mean/difference/interval; never zero-filled",
        "inference_scope": "test-question resampling conditional on this trained seed; not training-seed uncertainty; no multiplicity correction",
        "selection_uses_results": False,
    }


def termination_receipt(generated, *, max_new_tokens=MAX_NEW_TOKENS, eos_token_id=None):
    """Count generation steps while respecting the existing EOS-excluded tokens."""
    if type(max_new_tokens) is not int or max_new_tokens < 1:
        raise ValueError("invalid generation budget")
    tokens, completed = generated.get("tokens"), generated.get("completed")
    if (not isinstance(tokens, list) or any(type(t) is not int for t in tokens)
            or type(completed) is not bool):
        raise ValueError("termination analysis requires token IDs and a boolean EOS completion flag")
    count, sampled = len(tokens), len(tokens) + int(completed)
    if sampled > max_new_tokens or (not completed and count != max_new_tokens):
        raise ValueError("generation stopped without EOS or exceeded its frozen token budget")
    if generated.get("generated_tokens", count) != count:
        raise ValueError("reported output token count differs from token IDs")
    if generated.get("max_new_tokens", max_new_tokens) != max_new_tokens:
        raise ValueError("generation uses a different max_new_tokens")
    if generated.get("eos_emitted", completed) != completed:
        raise ValueError("EOS receipt differs from the completion flag")
    eos = generated.get("eos_token_id", eos_token_id)
    if eos_token_id is not None and eos != eos_token_id:
        raise ValueError("generation EOS token identity differs")
    if eos is not None:
        if type(eos) is not int or eos in tokens:
            raise ValueError("stored content tokens must exclude EOS")
        if generated.get("sampled_token_ids", tokens + ([eos] if completed else [])) != tokens + ([eos] if completed else []):
            raise ValueError("sampled-token receipt differs from content tokens and EOS")
    elif "sampled_token_ids" in generated:
        raise ValueError("sampled-token evidence requires an EOS token identity")
    return {"max_new_tokens": max_new_tokens, "non_eos_tokens": count,
        "sampled_tokens_including_eos": sampled, "normally_ended": completed,
        "hit_max_new_tokens": not completed and count == max_new_tokens,
        "sampled_budget_reached": sampled == max_new_tokens,
        "eos_at_final_budget_step": completed and sampled == max_new_tokens}


def hotpot_rows(rows, worlds, *, arm):
    """Bind type, answers and F1 to the held-out source; reject changed receipts."""
    from eval_v6_readout import score_output
    from v6_readout_contract import validate_arm
    validate_arm(arm)
    lookup, selected, seen = {w["id"]: w for w in worlds}, [], set()
    for incoming in rows:
        if incoming.get("family") != "hotpotqa":
            continue
        if (incoming.get("stratum") != "official_base/hotpotqa"
                or incoming.get("role") != "base" or incoming.get("variant") != "base"):
            raise ValueError("HotpotQA analysis requires official-base occurrences")
        if incoming["id"] in seen or incoming.get("readout_arm") != arm:
            raise ValueError("duplicated HotpotQA occurrence or mixed readout instructions")
        seen.add(incoming["id"])
        world = lookup[incoming["world_id"]]
        if (world["split"] != "test" or world["variant"] != "base"
                or world["family"] != "hotpotqa" or canonical(world) != incoming["world_sha256"]):
            raise ValueError("HotpotQA source world identity differs")
        kind = world["metadata"].get("type")
        if kind not in ("bridge", "comparison"):
            raise ValueError("unknown official HotpotQA question type")
        questions = [q for q in world["questions"] if q["id"] == incoming["question_id"]]
        if len(questions) != 1:
            raise ValueError("HotpotQA question identity is ambiguous")
        question, ref, generated = questions[0], incoming["reference"], incoming["generation"]
        if incoming["question"] != question["question"] or any(
                ref[k] != question[k] for k in ("answer", "kind", "needs_recall", "recall")):
            raise ValueError("HotpotQA question or scoring target differs from its source")
        scored = score_output(generated["text"], generated["completed"], question["answer"],
            arm=arm, kind=question["kind"], needs_recall=question["needs_recall"],
            support=question["recall"], family="hotpotqa")
        if any(incoming["score"].get(key) != scored[key] for key in SCORE_FIELDS):
            raise ValueError("stored HotpotQA F1 differs from the declared scorer")
        row = copy.deepcopy(incoming)
        row["hotpot_type"] = kind
        row["termination"] = termination_receipt(generated)
        selected.append(row)
    return sorted(selected, key=lambda r: r["id"])


def _f1(rows):
    return {key: {"n": len(rows), "mean": float(np.mean([r["score"][key] for r in rows])) if rows else None}
            for key in SCORE_FIELDS}


def _condition_group(rows):
    normal = [r for r in rows if r["termination"]["normally_ended"]]
    counts = {name: sum(r["termination"][name] for r in rows) for name in
              ("hit_max_new_tokens", "sampled_budget_reached", "eos_at_final_budget_step", "normally_ended")}
    return {"questions": len(rows),
        **{name: {"count": count, "denominator": len(rows), "rate": count / len(rows) if rows else None}
           for name, count in counts.items()},
        "all_questions": _f1(rows), "normally_ended_questions": _f1(normal)}


def condition_statistics(rows, worlds, *, arm):
    selected = hotpot_rows(rows, worlds, arm=arm)
    return {"contract": analysis_contract(), "readout_arm": arm,
            "groups": {name: _condition_group(selected if name == "all" else
                       [r for r in selected if r["hotpot_type"] == name])
                       for name in ("all", "bridge", "comparison")}}


def paired_bootstrap(candidate, reference):
    """Bootstrap aligned question-level differences, never independent means."""
    left, right = np.asarray(candidate, dtype=np.float64), np.asarray(reference, dtype=np.float64)
    if left.ndim != 1 or left.shape != right.shape or not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("paired bootstrap requires equal finite one-dimensional scores")
    if np.any((left < 0) | (left > 1)) or np.any((right < 0) | (right > 1)):
        raise ValueError("HotpotQA F1 must be in [0, 1]")
    if not len(left):
        return {"n": 0, "candidate_mean": None, "closed_book_mean_on_same_ids": None,
                "mean_difference": None, "ci95": None}
    differences = left - right
    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    means = np.empty(BOOTSTRAP_REPLICATES, dtype=np.float64)
    # Bound memory even if a future test set has many more questions.
    for start in range(0, BOOTSTRAP_REPLICATES, 100):
        stop = min(start + 100, BOOTSTRAP_REPLICATES)
        indices = rng.integers(0, len(left), size=(stop-start, len(left)))
        means[start:stop] = differences[indices].mean(axis=1)
    return {"n": len(left), "candidate_mean": float(left.mean()),
            "closed_book_mean_on_same_ids": float(right.mean()),
            "mean_difference": float(differences.mean()),
            "ci95": np.percentile(means, [2.5, 97.5], method="linear").tolist()}


def paired_statistics(candidate_rows, closed_rows, worlds, *, arm):
    candidate = hotpot_rows(candidate_rows, worlds, arm=arm)
    closed = hotpot_rows(closed_rows, worlds, arm=arm)
    if [r["id"] for r in candidate] != [r["id"] for r in closed]:
        raise ValueError("paired HotpotQA comparison must use identical complete occurrence IDs")
    identity = ("id", "world_id", "question_id", "world_sha256", "question", "reference", "hotpot_type")
    for left, right in zip(candidate, closed):
        if any(left[k] != right[k] for k in identity):
            raise ValueError("paired HotpotQA question/target identity differs")
    groups = {}
    for name in ("all", "bridge", "comparison"):
        pairs = [(a, b) for a, b in zip(candidate, closed) if name == "all" or a["hotpot_type"] == name]
        groups[name] = {}
        for subset in ("all_questions", "normally_ended_questions"):
            chosen = [(a, b) for a, b in pairs if subset == "all_questions" or a["termination"]["normally_ended"]]
            ids = [a["id"] for a, _ in chosen]
            groups[name][subset] = {"n": len(chosen), "paired_ids_sha256": canonical(ids),
                "scores": {key: paired_bootstrap([a["score"][key] for a, _ in chosen],
                                                  [b["score"][key] for _, b in chosen])
                           for key in SCORE_FIELDS}}
    return {"contract": analysis_contract(), "readout_arm": arm, "groups": groups}
