"""Stage schedules, answer-field scoring and paired seven-task statistics."""
from collections import Counter, defaultdict
import unicodedata

from .prepare_inputs import TASKS

STAGES = len(TASKS) + 1
INPUTS_SHA256 = "77e9cef61dedb9d2b6f2cd8e98fd7df0fdfd338378f8e27c71dbb9d2bb7bbe14"


def nfc(text):
    return unicodedata.normalize("NFC", text.strip())


def score(arm, generation, references):
    """Answer field by the shared lenient parser; the seven-task exact rule is
    NFC/outer-whitespace equality with any reference (case and accents count);
    normalized EM uses SQuAD normalization. Both require normal EOS."""
    from ..common.scoring import normalize_squad_answer, score_output
    completed = generation["completed"]
    base = score_output(generation["text"], completed, references[0], arm=arm)
    field = base["loose_answer_field"]
    exact = bool(completed and any(nfc(field) == nfc(r) for r in references))
    return {"answer_field": field,
            "exact": exact, "valid_exact": exact and base["format_valid"],
            "raw_exact": any(nfc(generation["text"]) == nfc(r) for r in references),
            "truncated": not completed,
            "normalized_em": bool(completed and any(
                normalize_squad_answer(field) == normalize_squad_answer(r) for r in references)),
            "format_valid": bool(base["format_valid"]), "explicit_recall": bool(base["explicit_recall"]),
            "answer_lines": base["answer_line_count"]}


def summarize(rows):
    groups = defaultdict(Counter)
    for row in rows:
        for key in ((row["set"], row["task"]), (row["set"], "total")):
            group = groups[key]
            group["n"] += 1
            for name in ("exact", "normalized_em", "valid_exact", "raw_exact", "truncated", "completed", "format_valid", "explicit_recall"):
                group[name] += int(row[name])
            if "prompt_hits" in row:
                group["prompt_hit_questions"] += int(row["prompt_hits"] > 0)
            group["generated_tokens"] += row["generated_tokens"]
    result = defaultdict(dict)
    for (name, task), counts in groups.items():
        result[name][task] = dict(counts)
    return {name: dict(tasks) for name, tasks in result.items()}


def stage_probes(tasks, stage):
    probes = [probe for task in tasks for probe in task["test"]]
    written = tasks if stage == 0 else tasks[:stage]
    probes += [probe for task in written for probe in task["seen"]]
    if 0 < stage < len(tasks):
        probes.extend({**p, "set": "pre"} for p in tasks[stage]["seen"])
    return probes


def retention_summary(stages):
    if len(stages) != STAGES:
        raise ValueError("expected a complete seven-task chain")
    triangle = {}
    for name in ("test", "seen"):
        for metric in ("exact", "normalized_em"):
            triangle[f"{name}_{metric}"] = [
                {task: s["scores"].get(name, {}).get(task, {}).get(metric) for task in (*TASKS, "total")}
                for s in stages]
    acquisition = []
    for index, task in enumerate(TASKS, 1):
        cell = lambda k, metric: stages[k]["scores"]["test"][task][metric]  # noqa: E731
        acquisition.append({"task": task, "before_exact": cell(index - 1, "exact"),
                            "after_exact": cell(index, "exact"), "final_exact": cell(STAGES - 1, "exact"),
                            "before_normalized_em": cell(index - 1, "normalized_em"),
                            "after_normalized_em": cell(index, "normalized_em"),
                            "final_normalized_em": cell(STAGES - 1, "normalized_em")})
    seen = []
    for i, task in enumerate(TASKS, 1):
        pre = stages[i-1]["scores"]["seen" if i==1 else "pre"][task]
        seen.append({"task":task, "before":pre, "after":stages[i]["scores"]["seen"][task],
                     "final":stages[-1]["scores"]["seen"][task]})
    return {"stages": STAGES, "triangle": triangle, "test_before_after_final": acquisition,
            "seen_before_after_final": seen}
