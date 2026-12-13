"""Dated LoCoMo10 conversations, registered donor pairs and category-aware scores."""
from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re
import string

DATA_SHA256 = "79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4"
DONOR_SHA256 = "4a79fe05cab451ae7109c0eda3768808714707e404b8813246210c59f0cb9a00"
# Fixed symmetric pairing of conversations with adjacent source lengths.
PAIRS = (("conv-30", "conv-26"), ("conv-49", "conv-42"), ("conv-48", "conv-47"),
         ("conv-50", "conv-44"), ("conv-43", "conv-41"))
CATEGORIES = {1: "multi_hop", 2: "temporal", 3: "open_domain", 4: "single_hop", 5: "adversarial"}
COUNTS = {1: 282, 2: 321, 3: 96, 4: 841, 5: 446}


def _text(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("expected nonempty text")
    return value


def render_conversation(conversation):
    """Dated sessions and captions only, never summaries or QA."""
    nums = sorted(int(m[1]) for k in conversation if (m := re.fullmatch(r"session_(\d+)", k)))
    if not nums or nums != list(range(1, len(nums) + 1)):
        raise ValueError("nonconsecutive session numbers")
    lines = []
    for n in nums:
        key = f"session_{n}"
        date = _text(conversation.get(key + "_date_time"))
        lines.append(f"Session {n} | Date: {date}\n")
        for turn in conversation[key]:
            line = _text(turn["speaker"]) + ": " + turn["text"]
            if turn.get("blip_caption"):
                line += " [Image caption: " + _text(turn["blip_caption"]) + "]"
            lines.append(line + "\n")
        lines.append("\n")
    return "".join(lines)


def _refs(raw):
    # Two category 5 records have incidental "answer" fields. Neither these
    # nor the adversarial answers are reference targets for NLL.
    if raw["category"] == 5:
        return []
    answer = raw["answer"]
    if type(answer) not in (str, int):
        raise ValueError("expected scalar answer")
    text = str(answer)
    return [_text(text.partition(";")[0].strip() if raw["category"] == 3 else text)]


def load_locomo(path):
    """Return ten independent conversations with the original 0-based QA IDs."""
    blob = Path(path).read_bytes()
    if hashlib.sha256(blob).hexdigest() != DATA_SHA256:
        raise ValueError("LoCoMo10 release checksum differs")
    donors = {a: b for a, b in PAIRS} | {b: a for a, b in PAIRS}
    encoded = json.dumps(donors, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(encoded).hexdigest() != DONOR_SHA256:
        raise ValueError("LoCoMo donor mapping differs")
    samples = json.loads(blob)
    if len(samples) != 10 or {s["sample_id"] for s in samples} != set(donors):
        raise ValueError("unexpected conversation set")
    result, counts = [], Counter()
    for sample in samples:
        sid = sample["sample_id"]
        probes = []
        for i, raw in enumerate(sample["qa"]):
            cat = raw["category"]
            counts[cat] += 1
            probes.append(dict(id=f"{sid}:qa{i:04d}", conversation_id=sid, question=_text(raw["question"]),
                               category=cat, refs=_refs(raw), foil=_text(raw["adversarial_answer"]) if cat == 5 else None))
        result.append(dict(id=sid, donor_id=donors[sid], rendered=render_conversation(sample["conversation"]),
                           questions=probes))
    if counts != COUNTS:
        raise ValueError("unexpected LoCoMo category counts")
    return result


@lru_cache(maxsize=1)
def _stemmer():
    from nltk.stem import PorterStemmer
    return PorterStemmer()


_PUNCT = str.maketrans("", "", string.punctuation)


@lru_cache(maxsize=32768)
def _tokens(text):
    import regex
    cleaned = regex.sub(r"\b(a|an|the|and)\b", " ", text.lower().translate(_PUNCT))
    return tuple(_stemmer().stem(word) for word in cleaned.split())


def _f1(prediction, answer):
    pred, gold = _tokens(prediction), _tokens(answer)
    overlap = sum((Counter(pred) & Counter(gold)).values())
    if not overlap:
        return 0.0
    precision, recall = overlap / len(pred), overlap / len(gold)
    return 2 * precision * recall / (precision + recall)


def score_prediction(prediction, probe):
    """Official category-aware score on a parsed answer field."""
    cat = probe["category"]
    if not isinstance(prediction, str) or type(cat) is not int or cat not in CATEGORIES:
        raise ValueError("expected decoded text and a LoCoMo category")
    if cat == 5:
        return float(any(phrase in prediction.lower() for phrase in ("no information available", "not mentioned")))
    if len(probe["refs"]) != 1:
        raise ValueError("expected one canonical answer")
    answer = _text(probe["refs"][0])
    if cat == 1:
        guesses = [guess.strip() for guess in prediction.split(",")]
        gold = [item.strip() for item in answer.split(",")]
        return sum(max(_f1(guess, item) for guess in guesses) for item in gold) / len(gold)
    if cat == 3:
        answer = answer.partition(";")[0].strip()
    return _f1(prediction, answer)


def summarize(rows, *, conditions=None, replicates=10000, seed=20261022):
    """Resample paired conversations, preserving per-question weighting.

    Each row contains id, conversation_id, category, condition, score (0..1).
    Pass explicit conditions to detect an entirely absent arm. Small pilots
    use the same summary with their own sample sizes.
    """
    import numpy as np

    if type(replicates) is not int or replicates <= 0:
        raise ValueError("replicates must be a positive integer")
    keys, scores = {}, defaultdict(dict)
    for row in rows:
        key, sid, tag = (_text(row[k]) for k in ("id", "conversation_id", "condition"))
        cat, score = row["category"], row["score"]
        if type(cat) is not int or cat not in CATEGORIES:
            raise ValueError("invalid category")
        if isinstance(score, bool) or not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("invalid score")
        if keys.setdefault(key, (sid, cat)) != (sid, cat) or tag in scores[key]:
            raise ValueError("mismatched or duplicate question/condition")
        scores[key][tag] = float(score)
    if not keys:
        raise ValueError("empty evaluation")
    if conditions is None:
        conditions = sorted({tag for item in scores.values() for tag in item})
    tags = tuple(conditions)
    if len(set(tags)) != len(tags) or any(set(item) != set(tags) for item in scores.values()):
        raise ValueError("incomplete paired conditions")
    ids = sorted({sid for sid, _ in keys.values()})
    indexes = {sid: i for i, sid in enumerate(ids)}
    draws = np.random.default_rng(seed).integers(0, len(ids), size=(replicates, len(ids)))
    per_conversation, metrics = {sid: {} for sid in ids}, {}
    groups = {"main_f1": (1, 2, 3, 4), **{name: (cat,) for cat, name in CATEGORIES.items()}}
    for group, cats in groups.items():
        count = np.zeros(len(ids), dtype=np.int64)
        totals = {tag: np.zeros(len(ids), dtype=np.float64) for tag in tags}
        for key in sorted(keys):
            sid, cat = keys[key]
            if cat in cats:
                i = indexes[sid]
                count[i] += 1
                for tag in tags:
                    totals[tag][i] += scores[key][tag]
        if not count.sum():
            continue
        denom = count[draws].sum(axis=1)
        valid = denom > 0

        def interval(values):
            samples = values[draws].sum(axis=1)[valid] / denom[valid] * 100
            return dict(score_percent=float(values.sum() / count.sum() * 100),
                        cluster_bootstrap_95ci_percent=np.percentile(samples, [2.5, 97.5]).tolist()
                        if len(samples) and len(ids) >= 2 else None,
                        valid_bootstrap_replicates=int(valid.sum()))

        paired = {"self-" + tag: interval(totals["self"] - totals[tag])
                  for tag in tags if tag != "self" and "self" in totals}
        metrics[group] = dict(question_count=int(count.sum()), conditions={tag: interval(totals[tag]) for tag in tags},
                              paired_differences=paired)
        for sid, i in indexes.items():
            per_conversation[sid][group] = dict(
                question_count=int(count[i]),
                score_percent={tag: float(totals[tag][i] / count[i] * 100) if count[i] else None for tag in tags})
    return dict(metrics=metrics, per_conversation=per_conversation,
                bootstrap=dict(cluster="conversation", cluster_count=len(ids), replicates=replicates, seed=seed,
                               weighting="question-weighted ratio after resampling conversations",
                               paired=True, percentile=[2.5, 97.5]))
