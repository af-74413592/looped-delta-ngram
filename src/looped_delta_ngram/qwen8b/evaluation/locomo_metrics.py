"""Native R readout with LoCoMo category scores and paired conversation bootstrap."""
from collections import defaultdict
import math
import re

from ...common.scoring import normalized_answer, score_output
from . import locomo_data as ld
from .journal import require


FLAGS = ("normal_eos", "truncated", "recall_header", "valid_recall_answer", "explicit_answer",
         "format_valid", "unknown", "official_abstention", "abstention")
RECALL_FLAGS = ("recall_hit", "recall_literal_hit")


def _recall_hits(text, reference, header):
    """Diagnostic only. The body ends at the first Answer label, even if duplicated."""
    if not header:
        return False, False
    body = re.split(r"\bAnswer\s*:", text.strip()[len("Recall:"):], maxsplit=1, flags=re.I)[0]
    needle = " ".join(reference.casefold().split())
    haystack = " ".join(body.casefold().split())
    match = re.search(r"(?<!\w)" + re.escape(needle) + r"(?!\w)", haystack)
    return match is not None, reference in body


def _score(row, probe):
    """Only an explicit final parsed field at normal EOS enters the primary score."""
    eos = row["completed"] and row["stopped_on_eos"] and not row["truncated"]
    ref = "unknown" if probe["category"] == 5 else probe["refs"][0]
    parsed = score_output(row["text"], eos, ref, arm="R")
    field = parsed["answer_field"] or ""
    answer = field if eos else ""
    unknown = normalized_answer(answer) == "unknown"
    score = ld.score_prediction(answer, probe)
    official = bool(ld.score_prediction(answer, {"category": 5}))
    if probe["category"] == 5:
        score = float(unknown or official)
    out = {k: row[k] for k in ("id", "conversation_id", "category", "condition", "truncated")}
    out.update(answer_field=parsed["answer_field"], score=score, normal_eos=eos,
               recall_header=parsed["explicit_recall"], explicit_answer=bool(field),
               format_valid=parsed["format_valid"], strict_score=score if parsed["format_valid"] else 0.0,
               valid_recall_answer=eos and parsed["explicit_recall"] and parsed["format_valid"],
               official_abstention=official, unknown=unknown, abstention=unknown or official)
    if probe["category"] != 5:
        out["recall_hit"], out["recall_literal_hit"] = _recall_hits(row["text"], ref, out["recall_header"])
    return out


def _aggregate(scored, conditions, replicates):
    def boot(field):
        return ld.summarize((dict(r, score=float(r[field])) for r in scored),
                            conditions=conditions, replicates=replicates)

    report = boot("score")
    if "adversarial" in report["metrics"]:
        # Preserve the same conversation population and draws for both refusal rules.
        for name, field in (("r_unknown", "unknown"), ("official_abstention", "official_abstention")):
            other = boot(field)
            report["metrics"][name] = other["metrics"]["adversarial"]
            for sid, groups in report["per_conversation"].items():
                groups[name] = other["per_conversation"][sid]["adversarial"]
    report["sensitivity"] = {"strict": boot("strict_score")["metrics"]}
    return report


def _diagnostics(rows, main):
    out = {"n": len(rows)}
    for key in FLAGS + (RECALL_FLAGS if main else ()):
        out[key] = sum(r[key] for r in rows)
        out[key + "_rate"] = out[key] / len(rows) if rows else None
        if key in RECALL_FLAGS:
            out[key + "_given_header_rate"] = out[key] / out["recall_header"] if out["recall_header"] else None
    return out


def _nll(rows):
    result = {"n": len(rows)}
    for prefix, tokens in (("", "target_tokens"), ("answer_", "answer_tokens")):
        total = average = count = 0
        for r in rows:
            n, loss, mean = r[tokens], r[prefix + "nll_sum"], r[prefix + "nll"]
            if (type(n) is not int or n <= 0 or not math.isfinite(loss) or loss < 0
                    or not math.isclose(loss / n, mean, rel_tol=1e-6, abs_tol=1e-8)):
                raise ValueError("invalid LoCoMo NLL")
            total += loss
            average += mean
            count += n
        result[tokens] = count
        result[prefix + "token_nll"] = total / count
        result[prefix + "question_nll"] = average / len(rows)
    return result


def summarize(rows, conversations, conditions, replicates=10000):
    conditions = tuple(conditions)
    if not conditions or len(set(conditions)) != len(conditions) or set(conditions) - {"self", "empty", "donor"}:
        raise ValueError("expected distinct R memory conditions")
    targets = {q["id"]: q for c in conversations for q in c["questions"]}
    expected = {(uid, tag) for uid in targets for tag in conditions}
    if len(rows) != len(expected) or {(r["id"], r["condition"]) for r in rows} != expected:
        raise ValueError("LoCoMo population mismatch")
    scores, prompts, losses, groups = [], {}, defaultdict(list), defaultdict(list)
    for row in rows:
        uid, tag = row["id"], row["condition"]
        probe = targets[uid]
        if any(row[k] != probe[k] for k in ("conversation_id", "category")):
            raise ValueError("LoCoMo metadata mismatch")
        main = probe["category"] != 5
        if prompts.setdefault(uid, row["prompt_sha256"]) != row["prompt_sha256"]:
            raise ValueError("memory conditions used different prompts")
        if main:
            losses[tag].append(row)
        record = _score(row, probe)
        scores.append(record)
        groups[tag, "main" if main else "adversarial"].append(record)
    summary = _aggregate(scores, conditions, replicates)
    summary["diagnostics"] = {tag: {part: _diagnostics(groups[tag, part], part == "main")
                                     for part in ("main", "adversarial")} for tag in conditions}
    summary["nll"] = {tag: _nll(group) for tag, group in losses.items()}
    return summary, scores


def nll_pairs(rows, tags, field):
    by = {tag: {r["id"]: r for r in rows if r["condition"] == tag and r["category"] != 5}
          for tag in tags}
    pairs = {}
    for tag in tags:
        if tag == "self" or "self" not in by:
            continue
        a, b = by["self"], by[tag]
        token = "target_tokens" if field == "nll" else "answer_tokens"
        require(len(a) == 1540 and a.keys() == b.keys() and all(a[i][token] == b[i][token] for i in a),
                "NLL target mismatch")
        diffs = [a[i][field] - b[i][field] for i in a]
        win = sum(d < 0 for d in diffs)
        pairs["self-" + tag] = dict(n=len(diffs), self_lower=win, self_lower_fraction=win/len(diffs),
            ties=sum(d == 0 for d in diffs), question_mean_delta=sum(diffs)/len(diffs),
            token_weighted_delta=sum(a[i][field + "_sum"] - b[i][field + "_sum"] for i in a) /
                                 sum(a[i][token] for i in a))
    return pairs
