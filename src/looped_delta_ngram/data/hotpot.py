"""Lossless, label-isolated HotpotQA bridge episode preparation.

The official train split supplies training episodes. Independently ranked official
dev rows supply validation and held-out evaluation after excluding the feasibility
probe. Ranking depends only on the source ID, split and seed, never on labels,
support annotations, passage lengths or model predictions.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from typing import Any, Iterable, Mapping


SCHEMA_VERSION = "hotpot_bridge_episode_v1"
RANK_NAMESPACE = "hotpot_bridge_training_v1"
SCORING_PROFILE = "hotpot_answer_v1"
QUESTION_INSTRUCTION = "Give only the short answer, with no explanation."
MODEL_INPUT_KEYS = frozenset(("id", "split", "question", "paragraphs"))
PARAGRAPH_KEYS = frozenset(("idx", "title", "sentences"))
LABEL_KEYS = frozenset(("id", "split", "answer", "type", "level", "supporting_facts"))


def canonical_sha256(value: Any) -> str:
    """Hash canonical UTF-8 JSON without changing any source string."""
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def source_id(record: Mapping[str, Any]) -> str:
    """Accept the official JSON ID and its official HF mirror spelling."""
    identifier = record.get("id", record.get("_id"))
    if not isinstance(identifier, str) or not identifier:
        raise ValueError("Hotpot source rows require a nonempty id or _id")
    if "id" in record and "_id" in record and record["id"] != record["_id"]:
        raise ValueError("source id and _id disagree")
    return identifier


def rank_key(identifier: str, official_split: str, seed: int = 17) -> tuple[str, str]:
    if official_split not in ("train", "dev"):
        raise ValueError("official_split must be train or dev")
    digest = hashlib.sha256(
        f"{RANK_NAMESPACE}:{seed}:{official_split}:{identifier}".encode("utf-8")
    ).hexdigest()
    return digest, identifier


def select_bridge_splits(
    train_records: Iterable[Mapping[str, Any]],
    dev_records: Iterable[Mapping[str, Any]],
    *, excluded_dev_ids: Iterable[str] = (), seed: int = 17,
    train_count: int = 1600, validation_count: int = 64, test_count: int = 256,
) -> dict[str, list[dict[str, Any]]]:
    """Choose source rows using ID/type-only metadata; retain the chosen order.

    Lightweight rows containing just ``id`` and ``type`` are sufficient. A caller
    can load full passages only after selection. Invalid selected source data is
    an error when projected, never a reason to replace a selected row.
    """
    counts = (train_count, validation_count, test_count)
    if any(type(count) is not int or count < 0 for count in counts):
        raise ValueError("selection counts must be nonnegative integers")
    indexed = {}
    for split, records in (("train", train_records), ("dev", dev_records)):
        table = {}
        for record in records:
            identifier = source_id(record)
            if identifier in table:
                raise ValueError(f"duplicate {split} source ID: {identifier}")
            if record.get("type") not in ("bridge", "comparison"):
                raise ValueError("source type must be bridge or comparison")
            table[identifier] = record
        indexed[split] = table
    overlap = set(indexed["train"]) & set(indexed["dev"])
    if overlap:
        raise ValueError(f"official train/dev source IDs overlap: {sorted(overlap)[:3]}")
    excluded = list(excluded_dev_ids)
    if len(set(excluded)) != len(excluded) or not all(isinstance(i, str) for i in excluded):
        raise ValueError("excluded dev IDs must be unique strings")
    if set(excluded) - set(indexed["dev"]):
        raise ValueError("excluded probe IDs must belong to official dev")
    candidates = {}
    for split, table in indexed.items():
        eligible = [identifier for identifier, record in table.items()
                    if record["type"] == "bridge"
                    and not (split == "dev" and identifier in excluded)]
        candidates[split] = sorted(eligible, key=lambda i: rank_key(i, split, seed))
    if len(candidates["train"]) < train_count or len(candidates["dev"]) < validation_count + test_count:
        raise ValueError("insufficient bridge rows for the requested fixed splits")
    selections = {
        "train": ("train", candidates["train"][:train_count]),
        "validation": ("dev", candidates["dev"][:validation_count]),
        "test": ("dev", candidates["dev"][validation_count:validation_count + test_count]),
    }
    return {split: [deepcopy(dict(indexed[official][identifier])) for identifier in ids]
            for split, (official, ids) in selections.items()}


def _context_pairs(context: Any) -> list[tuple[str, list[str]]]:
    if isinstance(context, dict):
        titles, sentences = context.get("title"), context.get("sentences")
        if not isinstance(titles, list) or not isinstance(sentences, list) or len(titles) != len(sentences):
            raise ValueError("HF context must contain equally sized title/sentences lists")
        pairs = list(zip(titles, sentences))
    elif isinstance(context, list):
        if not all(isinstance(pair, (list, tuple)) and len(pair) == 2 for pair in context):
            raise ValueError("official context must contain title/sentences pairs")
        pairs = [(pair[0], pair[1]) for pair in context]
    else:
        raise ValueError("missing official context")
    if not pairs:
        raise ValueError("distractor episodes require a nonempty source paragraph list")
    for title, sentences in pairs:
        if (not isinstance(title, str) or not title or not isinstance(sentences, list)
                or not sentences or not all(isinstance(s, str) for s in sentences)):
            raise ValueError("context titles and original sentence strings are required")
    return pairs


def _support_pairs(support: Any) -> list[list[Any]]:
    if isinstance(support, dict):
        titles, indices = support.get("title"), support.get("sent_id")
        if not isinstance(titles, list) or not isinstance(indices, list) or len(titles) != len(indices):
            raise ValueError("HF supporting facts must have equally sized title/sent_id lists")
        pairs = [list(pair) for pair in zip(titles, indices)]
    elif isinstance(support, list):
        if not all(isinstance(pair, (list, tuple)) and len(pair) == 2 for pair in support):
            raise ValueError("supporting facts must contain title/sentence-index pairs")
        pairs = [list(pair) for pair in support]
    else:
        raise ValueError("supporting facts are required for the audit archive")
    if not all(isinstance(title, str) and type(index) is int and index >= 0 for title, index in pairs):
        raise ValueError("invalid audit support annotation")
    return pairs


def project_record(record: Mapping[str, Any], *, split: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Separate public model inputs from answer and support annotations."""
    if split not in ("train", "validation", "test"):
        raise ValueError("curated split must be train, validation or test")
    identifier = source_id(record)
    if record.get("type") != "bridge":
        raise ValueError("this adapter accepts only bridge rows")
    for field in ("question", "answer", "level"):
        if not isinstance(record.get(field), str) or not record[field]:
            raise ValueError(f"source row requires a nonempty {field}")
    paragraphs = [dict(idx=index, title=title, sentences=list(sentences))
                  for index, (title, sentences) in enumerate(_context_pairs(record.get("context")))]
    model_input = dict(id=identifier, split=split, question=record["question"], paragraphs=paragraphs)
    label = dict(id=identifier, split=split, answer=record["answer"], type=record["type"],
                 level=record["level"], supporting_facts=_support_pairs(record.get("supporting_facts")))
    return model_input, label


def validate_projection(model_input: Mapping[str, Any], label: Mapping[str, Any]) -> None:
    if set(model_input) != MODEL_INPUT_KEYS or set(label) != LABEL_KEYS:
        raise ValueError("model inputs and labels must match their separate field allowlists")
    if (model_input["id"] != label["id"] or model_input["split"] != label["split"]
            or not isinstance(model_input["id"], str) or not model_input["id"]
            or model_input["split"] not in ("train", "validation", "test")):
        raise ValueError("model input/label identity or split mismatch")
    if label["type"] != "bridge":
        raise ValueError("only bridge labels are supported")
    if (not isinstance(model_input["question"], str) or not model_input["question"]
            or not isinstance(label["answer"], str) or not label["answer"]
            or not isinstance(label["level"], str) or not label["level"]):
        raise ValueError("question, answer and level must be nonempty strings")
    paragraphs = model_input["paragraphs"]
    if (not isinstance(paragraphs, list) or not paragraphs
            or not all(isinstance(p, dict) and set(p) == PARAGRAPH_KEYS for p in paragraphs)):
        raise ValueError("a nonempty list of allowlisted paragraphs is required")
    if [p["idx"] for p in paragraphs] != list(range(len(paragraphs))) or any(type(p["idx"]) is not int for p in paragraphs):
        raise ValueError("paragraph indices must preserve original source order")
    _context_pairs([[p["title"], p["sentences"]] for p in paragraphs])
    _support_pairs(label["supporting_facts"])


def build_episode(model_input: Mapping[str, Any], label: Mapping[str, Any], *,
                  source_provenance: Mapping[str, Any]) -> dict[str, Any]:
    """Build one generic episode; gold support remains only in question audit.

    The acknowledgement instruction uses a JSON string literal so quotes,
    backslashes, newlines and Unicode round-trip. Its decoded content, and the
    assistant target, preserve the public title verbatim. Baseline passages omit
    the acknowledgement instruction. The runner adds EOS to each target.
    """
    validate_projection(model_input, label)
    required = ("official_split", "revision", "source_file_sha256", "source_record_sha256")
    if any(not isinstance(source_provenance.get(key), str) or not source_provenance[key] for key in required):
        raise ValueError("source provenance requires split, revision, file and record hashes")
    expected_source = "train" if model_input["split"] == "train" else "dev"
    if source_provenance["official_split"] != expected_source:
        raise ValueError("official source split cannot cross train/dev boundaries")
    for field in ("source_file_sha256", "source_record_sha256"):
        value = source_provenance[field]
        if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
            raise ValueError(f"{field} must be a lowercase SHA-256 digest")
    # Build public strings before touching the answer/support fields.
    baseline_facts = [f'Title: {p["title"]}\n' + "\n".join(p["sentences"])
                      for p in model_input["paragraphs"]]
    targets = [f'Noted: {p["title"]}.' for p in model_input["paragraphs"]]
    facts = [passage + "\n\nReply only with " + json.dumps(target, ensure_ascii=False)
             for passage, target in zip(baseline_facts, targets)]
    identifier = f'hotpot:{model_input["id"]}'
    return {
        "id": identifier, "episode_id": identifier, "world_id": identifier,
        "split": model_input["split"], "episode_format": "generic",
        "schema_version": SCHEMA_VERSION, "loss_aggregation": "balanced_turn_types",
        "facts": facts, "fact_targets": targets, "baseline_facts": baseline_facts,
        "questions": [{
            "id": f"{identifier}:q0", "question": model_input["question"] + "\n" + QUESTION_INSTRUCTION,
            "source_question": model_input["question"], "target": label["answer"],
            "answer": label["answer"], "allowed_answers": [label["answer"]],
            "scoring_profile": SCORING_PROFILE, "family": "hotpot_bridge", "hop": 2,
            "output_style": "short_answer", "final_answer_prefix": None,
            "audit": {"supporting_facts": deepcopy(label["supporting_facts"]), "level": label["level"]},
        }],
        "metadata": {
            "source_dataset": "hotpotqa/hotpot_qa", "source_config": "distractor",
            "source_id": model_input["id"], **deepcopy(dict(source_provenance)),
            "input_projection_sha256": canonical_sha256(model_input),
            "label_projection_sha256": canonical_sha256(label),
            "title_instruction_encoding": "JSON string literal; decoded text equals verbatim fact_target",
        },
    }
