"""Deterministic annotations for the frozen controlled Recall first-place probe.

No answer/query classification is inferred from wording, no source writing or
model execution occurs here, and support-write ordinals are never invented.
"""
from __future__ import annotations

import hashlib
import re

from looped_delta_ngram.common.text import canonical_numeric_answer, canonical_source_text, encode_target, question_prompt, target_text


def build_controlled_probe(record, world, tokenizer=None):
    """Return probes, evidence-backed tags, and annotation metadata.

    record may contain the resolved question or a question_id reference. The
    primary probe starts at the unique word-boundary answer occurrence inside
    rendered Recall, using the fixed rendered-target convention.
    Its end is the Recall boundary, allowing a first token containing trailing
    punctuation. The exact answer span is recorded separately in metadata.

    A tokenizer is optional: exports need only stable character annotations;
    evaluation validates their actual jointly-tokenized boundary before use.
    """
    if not isinstance(record, dict) or not isinstance(world, dict):
        raise TypeError("probe record and world must be objects")
    if world.get("split") != "val" or record.get("split", "val") != "val":
        raise ValueError("controlled evaluation probes require VAL worlds")
    if record.get("world_id", world.get("id")) != world.get("id"):
        raise ValueError("probe world identity differs")
    question = record.get("question")
    if question is None:
        matches = [q for q in world.get("questions", []) if q.get("id") == record.get("question_id")]
        if len(matches) != 1:
            raise ValueError("probe requires exactly one referenced question")
        question = matches[0]
    if not isinstance(question, dict):
        raise ValueError("probe requires a structured question")
    if record.get("question_id", question.get("id")) != question.get("id"):
        raise ValueError("probe question identity differs")
    family, kind = world.get("family"), question.get("kind")
    if record.get("family", family) != family:
        raise ValueError("probe family differs from source world")
    original_tags = record.get("tags", [])
    if not isinstance(original_tags, list) or any(not isinstance(tag, str) or not tag for tag in original_tags):
        raise ValueError("probe tags must be nonempty strings")
    tags = list(original_tags)
    evidence = {tag: "record.tags" for tag in tags}
    for label, source in ((family, "world.family"), (kind, "question.kind"),
                          (record.get("stratum"), "record.stratum")):
        if isinstance(label, str) and label:
            tags.append(label)
            evidence[label] = source
    query = question.get("query", {})
    surface = question.get("question_surface", {})
    query = query if isinstance(query, dict) else {}
    surface = surface if isinstance(surface, dict) else {}
    when = query.get("time")
    if when == "latest":
        tags.append("latest")
        evidence["latest"] = "question.query.time == latest"
    elif type(when) is int:
        tags.extend(("year", f"year:{when}"))
        evidence["year"] = evidence[f"year:{when}"] = "question.query.time is an integer"
    time_kind = surface.get("time_kind")
    if time_kind in ("latest", "history"):
        if (when == "latest" and time_kind == "history") or (type(when) is int and time_kind == "latest"):
            raise ValueError("structured query time conflicts with question surface metadata")
        tags.append(time_kind)
        evidence.setdefault(time_kind, "question.question_surface.time_kind")
    for value, namespace, source in ((query.get("relation"), "relation", "question.query.relation"),
            (question.get("memory_role"), "memory_role", "question.memory_role")):
        if isinstance(value, str) and value:
            label = namespace + ":" + value
            tags.append(label)
            evidence[label] = source
    metadata = {"schema": "bucket_delta_controlled_recall_probe", "tags_evidence": evidence,
        "source_support_annotations": {key: question[key] for key in
            ("support_event_ids", "support_block_indices", "gold_provenance") if key in question},
        "support_provenance": {"status": "not_measured",
            "reason": "a target character span does not establish the addressed row's actual write lifetime or support ordinal"}}
    result = {"probes": [], "tags": list(dict.fromkeys(tags)), "probe_metadata": metadata}
    if family != "controlled_relation_time" or kind != "memory" or question.get("needs_recall") is not True:
        metadata.update(status="not_applicable", reason="requires controlled_relation_time memory with Recall")
        return result

    target = target_text(question, arm="R")
    body = "\n".join(canonical_source_text(fact) for fact in question["recall"])
    answer = canonical_numeric_answer(question["answer"])
    if target != "Recall:\n" + body + "\nAnswer: " + answer:
        raise ValueError("controlled target differs from the rendered Recall contract")
    matches = list(re.finditer(r"(?<!\w)" + re.escape(answer) + r"(?!\w)", body))
    if len(matches) != 1:
        raise ValueError("controlled answer must appear exactly once at word boundaries inside Recall")
    start = len("Recall:\n") + matches[0].start()
    answer_end = len("Recall:\n") + matches[0].end()
    recall_end = len("Recall:\n") + len(body)
    result["probes"] = [{"name": "recall_first_place_token", "kind": "controlled_recall_first_place_token",
        "target_char_start": start, "target_char_end": recall_end}]
    metadata.update(status="annotated", answer=answer, answer_char_span=[start, answer_end],
        recall_char_span=[len("Recall:\n"), recall_end],
        target_sha256=hashlib.sha256(target.encode("utf-8")).hexdigest(),
        matching_rule="exact case-sensitive unique word-boundary answer match within rendered Recall only",
        probe_end_rule="Recall boundary, permitting the first place token to include trailing punctuation",
        token_alignment="deferred_to_evaluation")
    if tokenizer is not None:
        prompt = question_prompt(tokenizer, question["question"], arm="R")
        encoded = encode_target(tokenizer, prompt, target, arm="R")
        candidates = [(i, left, right) for i, (left, right) in enumerate(encoded["target_offsets"])
                      if left <= start < right]
        if len(candidates) != 1:
            raise ValueError("first place character lacks a unique token boundary")
        index, left, right = candidates[0]
        if target[left:start].strip() or right > recall_end:
            raise ValueError("first place token crosses non-whitespace prefix or Recall boundary")
        metadata.update(token_alignment="verified", target_token_index=index,
            prediction_position=len(encoded["prompt_ids"]) - 1 + index,
            gold_token_id=encoded["target_ids"][index], token_char_span=[left, right])
    return result
