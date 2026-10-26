from copy import deepcopy
import hashlib
import json

import pytest

from looped_delta_ngram.data.hotpot import (
    QUESTION_INSTRUCTION, build_episode, canonical_sha256, project_record,
    rank_key, select_bridge_splits, validate_projection,
)
from looped_delta_ngram.data.schema import normalize_document


def record(identifier="source-1", *, hf=False):
    titles = [f"Public title {i}" for i in range(10)]
    titles[1] = 'Quoted "name" \\ path\nStraße 日本語'
    sentences = [[f" Original sentence {i}. ", f"Second\nline {i}."] for i in range(10)]
    result = {
        "_id": identifier, "type": "bridge", "level": "hard",
        "question": "Which place did the writer visit?", "answer": "GOLD_SENTINEL",
        "context": [[title, text] for title, text in zip(titles, sentences)],
        "supporting_facts": [["SUPPORT_SENTINEL", 7]],
    }
    if hf:
        result["id"] = result.pop("_id")
        result["context"] = {"title": titles, "sentences": sentences}
        result["supporting_facts"] = {"title": ["SUPPORT_SENTINEL"], "sent_id": [7]}
    return result


def provenance(source="train"):
    return {"official_split": source, "revision": "pinned-revision",
            "source_file_sha256": "a" * 64, "source_record_sha256": "b" * 64}


def make_episode(raw=None, split="train"):
    inputs, labels = project_record(raw or record(), split=split)
    return build_episode(inputs, labels, source_provenance=provenance("train" if split == "train" else "dev"))


def metadata(prefix, count):
    return [{"id": f"{prefix}-{i}", "type": "comparison" if i == 0 else "bridge"}
            for i in range(count)]


def test_official_json_and_hf_projection_equal_and_lossless():
    official, hf = record(), record(hf=True)
    before = deepcopy((official, hf))
    assert project_record(official, split="train") == project_record(hf, split="train")
    inputs, labels = project_record(official, split="train")
    for index, paragraph in enumerate(inputs["paragraphs"]):
        assert paragraph == {"idx": index, "title": official["context"][index][0],
                             "sentences": official["context"][index][1]}
    assert labels["supporting_facts"] == official["supporting_facts"]
    assert (official, hf) == before


def test_public_projection_omits_labels_and_refuses_injected_extra_fields():
    inputs, labels = project_record(record(), split="validation")
    public = json.dumps(inputs, ensure_ascii=False)
    assert "GOLD_SENTINEL" not in public and "SUPPORT_SENTINEL" not in public
    for key in ("answer", "supporting_facts", "question_decomposition", "is_supporting"):
        corrupt = deepcopy(inputs)
        corrupt[key] = "leak"
        with pytest.raises(ValueError, match="allowlists"):
            validate_projection(corrupt, labels)
    corrupt = deepcopy(inputs)
    corrupt["paragraphs"][0]["is_supporting"] = True
    with pytest.raises(ValueError, match="allowlisted"):
        validate_projection(corrupt, labels)


def test_episode_prompt_is_independent_of_answer_support_and_difficulty():
    original = record()
    changed = deepcopy(original)
    changed.update(answer="OTHER_ANSWER", level="easy", supporting_facts=[["OTHER_SUPPORT", 42]])
    first, second = make_episode(original), make_episode(changed)
    for key in ("facts", "baseline_facts", "fact_targets"):
        assert first[key] == second[key]
    assert first["questions"][0]["question"] == second["questions"][0]["question"]
    prompt = "\n".join(first["facts"] + [first["questions"][0]["question"]])
    assert "GOLD_SENTINEL" not in prompt and "SUPPORT_SENTINEL" not in prompt
    assert first["questions"][0]["audit"]["supporting_facts"] == [["SUPPORT_SENTINEL", 7]]


def test_titles_json_escape_roundtrip_and_baseline_is_raw_public_text():
    raw = record()
    episode = make_episode(raw)
    for index, (fact, target, baseline) in enumerate(zip(episode["facts"], episode["fact_targets"], episode["baseline_facts"])):
        title, sentences = raw["context"][index]
        assert baseline == "Title: " + title + "\n" + "\n".join(sentences)
        assert target == "Noted: " + title + "."
        assert json.loads(fact[len(baseline + "\n\nReply only with "):]) == target
        assert fact.startswith(baseline + "\n\nReply only with ")
        assert "Reply only with" not in baseline
    assert '\\"' in episode["facts"][1] and "\\n" in episode["facts"][1]


def test_generic_episode_contract_and_normalizer_preserve_all_fields():
    episode = make_episode(split="test")
    assert episode["episode_format"] == "generic"
    assert episode["loss_aggregation"] == "balanced_turn_types"
    assert len(episode["facts"]) == len(episode["fact_targets"]) == 10
    assert len(episode["questions"]) == 1
    qa = episode["questions"][0]
    assert qa["question"] == qa["source_question"] + "\n" + QUESTION_INSTRUCTION
    assert qa["target"] == qa["answer"] == "GOLD_SENTINEL"
    assert qa["allowed_answers"] == [qa["answer"]]
    assert qa["scoring_profile"] == "hotpot_answer_v1"
    assert qa["family"] == "hotpot_bridge" and qa["hop"] == 2
    assert qa["final_answer_prefix"] is None
    normalized = normalize_document([episode], ["test"])[0]
    for key, value in episode.items():
        assert normalized[key] == value or key == "questions"
    for key, value in qa.items():
        assert normalized["questions"][0][key] == value
    assert "decomposition" not in json.dumps(episode)


def test_rank_matches_independent_specification():
    expected = hashlib.sha256(b"hotpot_bridge_training_v1:17:dev:row").hexdigest()
    assert rank_key("row", "dev") == (expected, "row")
    assert rank_key("row", "train") != rank_key("row", "dev")
    assert rank_key("row", "dev", 18) != rank_key("row", "dev", 17)


def test_selection_excludes_probe_and_splits_one_dev_rank_without_overlap():
    train, dev = metadata("tr", 12), metadata("dv", 14)
    selection = select_bridge_splits(train, dev, excluded_dev_ids=["dv-3", "dv-5"],
                                     train_count=4, validation_count=3, test_count=5)
    expected = sorted([r["id"] for r in dev if r["type"] == "bridge" and r["id"] not in {"dv-3", "dv-5"}],
                      key=lambda i: (hashlib.sha256(f"hotpot_bridge_training_v1:17:dev:{i}".encode()).hexdigest(), i))
    assert [r["id"] for r in selection["validation"]] == expected[:3]
    assert [r["id"] for r in selection["test"]] == expected[3:8]
    id_sets = [set(r["id"] for r in rows) for rows in selection.values()]
    assert not any(a & b for index, a in enumerate(id_sets) for b in id_sets[index + 1:])
    assert all(r["type"] == "bridge" for rows in selection.values() for r in rows)


def test_selection_does_not_depend_on_input_order_answer_length_support_or_level():
    train, dev = metadata("tr", 12), metadata("dv", 14)
    original = select_bridge_splits(train, dev, train_count=4, validation_count=3, test_count=5)
    decorated = [[dict(r, answer="changed", context="x" * (index + 1), level="adversarial",
                      supporting_facts=[index]) for index, r in enumerate(reversed(rows))] for rows in (train, dev)]
    changed = select_bridge_splits(*decorated, train_count=4, validation_count=3, test_count=5)
    assert {k: [r["id"] for r in v] for k, v in original.items()} == {k: [r["id"] for r in v] for k, v in changed.items()}
    original["train"][0]["id"] = "mutated"
    assert all(r["id"] != "mutated" for r in train)


@pytest.mark.parametrize("failure", ["duplicate", "overlap", "missing_probe", "insufficient"])
def test_invalid_split_selection_fails_instead_of_replacing_rows(failure):
    train, dev = metadata("tr", 8), metadata("dv", 8)
    kwargs = dict(train_count=2, validation_count=2, test_count=2)
    if failure == "duplicate":
        train.append(deepcopy(train[-1]))
    elif failure == "overlap":
        dev[-1]["id"] = train[-1]["id"]
    elif failure == "missing_probe":
        kwargs["excluded_dev_ids"] = ["not-dev"]
    else:
        kwargs["test_count"] = 8
    with pytest.raises(ValueError):
        select_bridge_splits(train, dev, **kwargs)


@pytest.mark.parametrize("failure", ["no_paragraphs", "bad_type", "bad_support", "mismatched_context"])
def test_malformed_selected_record_is_not_silently_trimmed_or_repaired(failure):
    raw = record(hf=True)
    if failure == "no_paragraphs":
        raw["context"]["title"].clear()
        raw["context"]["sentences"].clear()
    elif failure == "bad_type":
        raw["type"] = "comparison"
    elif failure == "bad_support":
        raw["supporting_facts"]["sent_id"] = [-1]
    else:
        raw["context"]["sentences"].pop()
    with pytest.raises(ValueError):
        project_record(raw, split="train")


@pytest.mark.parametrize("count", [2, 5, 7])
def test_official_short_contexts_are_preserved_without_padding_or_reselection(count):
    raw = record()
    raw["context"] = raw["context"][:count]
    inputs, label = project_record(raw, split="train")
    episode = build_episode(inputs, label, source_provenance=provenance())
    assert len(inputs["paragraphs"]) == len(episode["facts"]) == len(episode["fact_targets"]) == count
    assert len(episode["baseline_facts"]) == count
    for index, paragraph in enumerate(inputs["paragraphs"]):
        assert [paragraph["title"], paragraph["sentences"]] == raw["context"][index]


def test_provenance_blocks_official_split_crossing_and_bad_hash():
    inputs, labels = project_record(record(), split="validation")
    with pytest.raises(ValueError, match="train/dev"):
        build_episode(inputs, labels, source_provenance=provenance("train"))
    bad = provenance("dev")
    bad["source_file_sha256"] = "unknown"
    with pytest.raises(ValueError, match="SHA-256"):
        build_episode(inputs, labels, source_provenance=bad)


def test_canonical_source_hash_is_stable_but_sensitive_to_original_whitespace():
    assert canonical_sha256({"b": "Straße", "a": 1}) == canonical_sha256({"a": 1, "b": "Straße"})
    assert canonical_sha256({"text": " a "}) != canonical_sha256({"text": "a"})
