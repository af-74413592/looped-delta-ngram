import copy

import pytest

from bucket_delta.probes import build_controlled_probe
from bucket_delta.text import target_text, encode_target, question_prompt
from bucket_delta.evaluation import _align_probe, evaluate_records
from test_evaluation import CharacterTokenizer, FakeRunner


def fixture(*, when=2020):
    question = {"id": "q", "question": "Where did Ada live?", "answer": "Paris",
        "kind": "memory", "needs_recall": True, "recall": ["Ada had home address Paris in 2020."],
        "query": {"entity": "Ada", "relation": "home_address", "time": when}}
    world = {"id": "world", "split": "val", "family": "controlled_relation_time",
        "blocks": question["recall"][:], "questions": [question]}
    record = {"id": "world::q", "split": "val", "kind": "qa", "world_id": "world", "question_id": "q",
        "stratum": "controlled_relation_time/memory"}
    return record, world, question


def test_unique_recall_answer_probe_real_span_and_no_fake_support():
    record, world, question = fixture()
    before = copy.deepcopy((record, world))
    annotation = build_controlled_probe(record, world, CharacterTokenizer())
    probe, meta = annotation["probes"][0], annotation["probe_metadata"]
    target = target_text(question)
    start, end = meta["answer_char_span"]
    assert target[start:end] == "Paris" and start < target.index("\nAnswer:")
    assert probe["target_char_start"] == start
    assert probe["target_char_end"] == target.index("\nAnswer:")
    assert "year" in annotation["tags"] and "year:2020" in annotation["tags"]
    assert "support_write_index" not in probe
    assert meta["support_provenance"]["status"] == "not_measured"
    encoded = encode_target(CharacterTokenizer(), question_prompt(CharacterTokenizer(), question["question"]), target)
    aligned = _align_probe(probe, target, encoded)
    assert aligned["token_id"] == ord("P")
    assert meta["target_token_index"] == aligned["token_index"]
    assert meta["prediction_position"] == len(encoded["prompt_ids"]) - 1 + aligned["token_index"]
    assert (record, world) == before


def test_annotation_reaches_actual_first_recall_place_probability_and_norm():
    record, world, question = fixture(when="latest")
    annotation = build_controlled_probe(record, world)
    resolved = {**record, "source_blocks": world["blocks"], "question": question, **annotation}
    rows, summary = evaluate_records(FakeRunner(), [resolved], generate=False)
    probe = rows[0]["probes"][0]
    assert probe["name"] == "recall_first_place_token" and probe["token_id"] == ord("P")
    assert probe["read"]["query_head_norms"] == pytest.approx([.3, .4])
    assert probe["read"]["query_joint_norm"] == pytest.approx(.5)
    assert probe["support_write_index"] is None
    assert summary["by_tag"]["latest"]["probes_by_name"]["recall_first_place_token"]["count"] == 1


@pytest.mark.parametrize("recall", [["Ada lives in Paris. Paris is old."], ["Ada lives in Parisian district."]])
def test_ambiguous_or_subword_answer_match_is_rejected(recall):
    record, world, question = fixture()
    question["recall"] = recall
    with pytest.raises(ValueError, match="exactly once"):
        build_controlled_probe(record, world)


def test_tags_never_classify_question_wording_or_world_global_time():
    record, world, question = fixture()
    question.pop("query")
    question["question"] = "What was the latest address in the year 2020?"
    world["metadata"] = {"time": "latest", "year": 2020}
    result = build_controlled_probe(record, world)
    assert "latest" not in result["tags"] and "year" not in result["tags"]
    question["question_surface"] = {"time_kind": "history"}
    assert "history" in build_controlled_probe(record, world)["tags"]


def test_nonmemory_and_other_families_have_no_controlled_probe():
    record, world, question = fixture()
    question.update(kind="absent", needs_recall=False, answer="unknown")
    result = build_controlled_probe(record, world)
    assert result["probes"] == [] and "absent" in result["tags"]
    assert result["probe_metadata"]["status"] == "not_applicable"
    world["family"] = "hotpotqa"
    question.update(kind="memory", needs_recall=True)
    assert build_controlled_probe(record, world)["probes"] == []


def test_explicit_time_conflict_and_test_split_fail_closed():
    record, world, question = fixture(when="latest")
    question["question_surface"] = {"time_kind": "history"}
    with pytest.raises(ValueError, match="conflicts"):
        build_controlled_probe(record, world)
    world["split"] = "test"
    with pytest.raises(ValueError, match="VAL"):
        build_controlled_probe(record, world)
