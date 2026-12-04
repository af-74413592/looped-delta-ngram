import copy
import json
from types import SimpleNamespace

import pytest
import torch

from looped_delta_ngram.common.addressing import WriteEvent
from looped_delta_ngram.qwen8b.bucket_delta.key_diagnostics import SourceKeyTrace, evaluate_key_query_alignment, aggregate_key_query_alignment
from looped_delta_ngram.qwen8b.bucket_delta.key_diagnostics import TrainingKeyCosines, merge_training_key_cosines
from looped_delta_ngram.qwen8b.bucket_delta.source_trace import SourceWriteTrace
from looped_delta_ngram.common.text import target_text

ROW = (2, 19)
KEY = ("had", "home", "address")


def fixture():
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast
    words = ["[UNK]", "[EOS]", "Ada", "Bob", "had", "home", "work", "address", "Paris", "Lima", "in", "2020", "2021", "."]
    engine = Tokenizer(WordLevel({word: i for i, word in enumerate(words)}, unk_token="[UNK]"))
    engine.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=engine, unk_token="[UNK]", eos_token="[EOS]")
    runner = SimpleNamespace(write_block_tokens=128, backbone=SimpleNamespace(tokenizer=tokenizer),
        write_sources=lambda blocks, *, key_observer=None: None)
    record = {"id": "q", "family": "controlled_relation_time", "source_blocks": [
        "Ada had home address Paris in 2020.", "Bob had home address Lima in 2021."],
        "metadata": {"source_events": [
            {"event_id": "e0", "source_block_index": 0, "entity": "Ada", "relation": "home", "home": "Paris", "year": 2020},
            {"event_id": "e1", "source_block_index": 1, "entity": "Bob", "relation": "home", "home": "Lima", "year": 2021}]},
        "question": {"kind": "memory", "answer": "Paris", "needs_recall": True,
            "recall": ["Ada had home address Paris in 2020."],
            "query": {"entity": "Ada", "relation": "home", "time": 2020},
            "support_event_ids": ["e0"], "support_block_indices": [0]}}
    return runner, record


def observe(collector, trace, source_index, *, key=KEY, row=ROW, count=None, keys=None, body_ids=None):
    layout = collector.layouts.get(f"e{source_index}")
    if layout is None:
        return
    keys = torch.tensor([[1., 0.], [0., 1.]] if source_index == 0 else [[-1., 0.], [1., 0.]]) if keys is None else keys
    count = source_index + 1 if count is None else count
    state = SimpleNamespace(rows={row: SimpleNamespace(key=key, blocks=count)})
    event = WriteEvent(layout["event_token_position"], *row, key)
    write = SimpleNamespace(keys=keys.unsqueeze(0), events=(event,), state=state)
    collector.observe_write(write, source_index, 0, layout["body_ids"] if body_ids is None else body_ids)
    trace.observe(state, source_index)


def measured(collector, trace, *, query=((.3, 0.), (0., .4)), arm="R"):
    target = target_text(collector.record["question"], arm="R")
    probe = {"name": "recall_first_place_token", "kind": "controlled_recall_first_place_token",
        "target_char_start": target.index("Paris"), "target_char_end": target.rfind("\nAnswer: "),
        "support_provenance": trace.resolve(ROW, [0]), "read": {"query_vectors": query}}
    return evaluate_key_query_alignment(collector.record, [probe], collector, trace, arm=arm)


def test_cosines_use_actual_observed_write_keys_and_actual_query_not_recomputed_vectors():
    runner, record = fixture()
    original = copy.deepcopy(record)
    collector, trace = SourceKeyTrace(runner, record), SourceWriteTrace()
    rng = torch.get_rng_state().clone()
    keys = torch.tensor([[1., 0.], [0., 1.]], requires_grad=True)
    observe(collector, trace, 0, keys=keys)
    observe(collector, trace, 1)
    with torch.no_grad():
        keys.fill_(999)
    result = measured(collector, trace)
    probe = result["probes"][0]
    assert result["status"] == "measured"
    assert probe["focal"]["cosine_per_head"] == pytest.approx([1, 1])
    assert probe["decoys"][0]["cosine_per_head"] == pytest.approx([-1, 0])
    assert probe["focal"]["support_write_index"] == 1 and probe["decoys"][0]["support_write_index"] == 2
    assert probe["decoys"][0]["row_key"] == list(KEY)
    assert record == original and torch.equal(rng, torch.get_rng_state()) and keys.grad is None
    summary = aggregate_key_query_alignment([result])
    assert summary["focal_minus_decoy_cosine_probe_mean"]["mean_per_head"] == pytest.approx([2, 1])
    json.dumps({"result": result, "summary": summary}, allow_nan=False)


def _training_probe(record=None):
    runner, original = fixture()
    runner.memory = SimpleNamespace(config=SimpleNamespace(heads=2))
    return runner, TrainingKeyCosines(runner, original if record is None else record)


def _observe_training(probe, block, count, vector, *, key=KEY, ids=None, position=None):
    labels = probe.labels.get((block, 0), {})
    if position is None:
        position = next(iter(labels), 0)
    if ids is None:
        ids = labels.get(position, ((), None))[0]
    data = torch.tensor([vector], dtype=torch.float32, requires_grad=True)
    probe.observe_write(SimpleNamespace(
        events=(WriteEvent(position, *ROW, key),), keys=data,
        state=SimpleNamespace(rows={ROW: SimpleNamespace(key=key, blocks=count)})), block, 0, ids)
    assert data.grad is None


def test_training_cosine_checks_ids_entity_time_and_target_conflict_and_counts_zero_heads():
    _, record = fixture()
    for idx, (year, place) in enumerate([(2019, "Lima"), (2018, "Paris")], 2):
        record["source_blocks"].append(f"Ada had home address {place} in {year}.")
        record["metadata"]["source_events"].append(dict(event_id=f"e{idx}", entity="Ada",
            relation="home", home=place, year=year, source_block_index=idx))
    _, probe = _training_probe(record)
    _observe_training(probe, 0, 1, [[1, 0], [0, 1]])
    _observe_training(probe, 1, 2, [[-1, 0], [1, 0]])
    _observe_training(probe, 2, 3, [[.6, .8], [0, 0]])
    _observe_training(probe, 3, 4, [[1, 0], [0, 1]])
    summary = probe.summary()
    assert summary["label_status"] == {"verified_target": 1}
    assert summary["adjacent_writes"]["pair_count"] == 3
    assert summary["target_vs_other_entity"]["mean_per_head"] == [-1., 0.]
    assert summary["target_vs_other_entity"]["mean_abs_per_head"] == [1., 0.]
    assert summary["target_vs_repeated_value"]["mean_per_head"] == [1., 1.]
    other = summary["target_vs_other_year"]
    assert other["count_per_head"] == [1, 0]
    assert other["mean_per_head"][0] == pytest.approx(.6)
    assert other["mean_per_head"][1] is None and other["p90_abs_upper_per_head"][1] is None
    assert 0 <= other["p90_abs_upper_per_head"][0] - other["mean_abs_per_head"][0] < .01001
    assert not any(torch.is_tensor(chunk) for chunk in probe.chunks)
    json.dumps(summary, allow_nan=False)


@pytest.mark.parametrize("action", ["evict_then_same_key", "collide_then_same_key", "mismatch_tokens"])
def test_training_cosine_never_bridges_row_lifetimes_or_attributes_wrong_tokenization(action):
    _, probe = _training_probe()
    _observe_training(probe, 0, 1, [[1, 0], [1, 0]])
    if action == "evict_then_same_key":
        probe.observe_write(SimpleNamespace(state=SimpleNamespace(rows={}), events=()), 2, 0, ())
    elif action == "collide_then_same_key":
        _observe_training(probe, 2, 1, [[1, 0], [1, 0]], key=("collision",))
    count = 2 if action == "mismatch_tokens" else 1
    _observe_training(probe, 1, count, [[0, 1], [0, 1]], ids=(-999,) if count == 2 else None)
    result = probe.summary()
    assert result["target_vs_other_entity"]["pair_count"] == 0
    assert result["adjacent_writes"]["pair_count"] == int(count == 2)


def test_unlabeled_training_keys_are_only_geometry_and_window_weights_actual_pairs():
    from looped_delta_ngram.qwen8b.bucket_delta.diagnostics import TrainingWindowMetrics
    _, probe = _training_probe({"kind": "raw"})
    _observe_training(probe, 0, 1, [[1, 0], [1, 0]])
    _observe_training(probe, 1, 2, [[1, 0], [1, 0]])
    first = probe.summary()
    _, probe = _training_probe({"kind": "raw"})
    for i in range(4):
        _observe_training(probe, i, i + 1, [[1-i%2, i%2], [1-i%2, i%2]])
    second = probe.summary()
    assert second["target_vs_other_entity"]["pair_count"] == 0
    merged = merge_training_key_cosines([first, second])
    assert merged["adjacent_writes"]["mean_per_head"] == [.25, .25]
    assert merged["adjacent_writes"]["p90_abs_upper_per_head"] == [1, 1]
    assert merged["label_status"] == {"no_controlled_memory_question": 2}
    assert merge_training_key_cosines([first, merge_training_key_cosines([second])]) == merged
    window = TrainingWindowMetrics(next_step=1, resume_step=0, segment_id="a")
    for i, value in enumerate((first, second), 1):
        window.add(i, {"kind": "raw", "episodes": [{"same_row_key_cosine": value}]})
    assert window.flush(reasons=["checkpoint"])["same_row_key_cosine"] == merged


@pytest.mark.parametrize("mutation,reason", [
    (lambda r: r["metadata"].pop("source_events"), "explicit_source_events"),
    (lambda r: r["question"].update(support_block_indices=[1]), "focal_entity_relation"),
    (lambda r: r["source_blocks"].__setitem__(0, "Ada had home address Paris in 2020. Paris."), "nonunique_place"),
    (lambda r: r["source_blocks"].__setitem__(0, "Ada had work address Paris in 2020."), "source_relation_clause"),
    (lambda r: r["source_blocks"].__setitem__(0, "Ada had home address Paris.\nin 2020."), "not_on_one_line"),
    (lambda r: r["question"]["query"].update(entity="Bob"), "focal_entity_relation"),
    (lambda r: r["metadata"]["source_events"].append(copy.deepcopy(r["metadata"]["source_events"][0])), "ambiguous"),
])
def test_missing_or_inconsistent_annotations_never_invent_focal_keys(mutation, reason):
    runner, record = fixture()
    mutation(record)
    collector, trace = SourceKeyTrace(runner, record), SourceWriteTrace()
    observe(collector, trace, 0)
    observe(collector, trace, 1)
    result = measured(collector, trace)
    assert result["status"] == "missing"
    assert reason in str(result)


def test_query_direction_and_observer_are_mandatory_and_zero_heads_remain_null():
    runner, record = fixture()
    collector, trace = SourceKeyTrace(runner, record), SourceWriteTrace()
    observe(collector, trace, 0)
    observe(collector, trace, 1)
    assert measured(collector, trace, query=None)["probes"][0]["reason"] == "actual_query_vector_missing"
    result = measured(collector, trace, query=((0., 0.), (0., .2)))
    assert result["status"] == "partial" and result["probes"][0]["focal"]["cosine_per_head"] == [None, 1.]
    runner.write_sources = lambda blocks: None
    assert SourceKeyTrace(runner, record).reason == "actual_write_key_observer_unavailable"


def test_actual_chunk_and_write_position_must_match_verified_source():
    runner, record = fixture()
    collector, trace = SourceKeyTrace(runner, record), SourceWriteTrace()
    observe(collector, trace, 0, body_ids=(999,))
    observe(collector, trace, 1)
    assert "observed_source_chunk_differs" in str(measured(collector, trace))
    runner.write_block_tokens = 4
    collector = SourceKeyTrace(runner, record)
    assert collector.errors["e0"] == "entity_or_first_place_crosses_actual_write_chunk"


def test_evicted_focal_and_ambiguous_support_are_excluded_even_if_old_key_was_observed():
    runner, record = fixture()
    collector, trace = SourceKeyTrace(runner, record), SourceWriteTrace()
    observe(collector, trace, 0)
    trace.observe(SimpleNamespace(rows={}), 1)
    observe(collector, trace, 1, count=1)
    assert "focal_support_lifetime_lost" in str(measured(collector, trace))
    collector, trace = SourceKeyTrace(runner, record), SourceWriteTrace()
    observe(collector, trace, 0)
    observe(collector, trace, 0, count=2)
    assert "focal_support_lifetime_ambiguous" in str(measured(collector, trace))


def test_decoys_require_different_entity_same_relation_same_actual_exact_row():
    runner, record = fixture()
    collector, trace = SourceKeyTrace(runner, record), SourceWriteTrace()
    observe(collector, trace, 0)
    layout = collector.layouts["e1"]
    second_row = (2, 88)
    state = SimpleNamespace(rows={ROW: SimpleNamespace(key=KEY, blocks=1), second_row: SimpleNamespace(key=KEY, blocks=1)})
    write = SimpleNamespace(keys=torch.tensor([[[-1., 0.], [1., 0.]]]),
        events=(WriteEvent(layout["event_token_position"], *second_row, KEY),), state=state)
    collector.observe_write(write, 1, 0, layout["body_ids"])
    trace.observe(state, 1)
    result = measured(collector, trace)
    assert result["status"] == "partial" and not result["probes"][0]["decoys"]
    assert result["probes"][0]["focal"]["cosine_per_head"] == [1., 1.]


def test_bare_answer_x_and_noncontrolled_records_never_create_recall_alignment():
    runner, record = fixture()
    collector, trace = SourceKeyTrace(runner, record), SourceWriteTrace()
    assert measured(collector, trace, arm="X")["reason"] == "X_has_no_Recall_probe"
    record["family"] = "babi_qa1"
    assert measured(collector, trace)["status"] == "not_applicable"


def test_focal_Recall_entity_and_relation_cannot_be_taken_from_metadata_alone():
    runner, record = fixture()
    record["question"]["recall"] = ["Bob had home address Paris in 2020."]
    collector, trace = SourceKeyTrace(runner, record), SourceWriteTrace()
    observe(collector, trace, 0)
    observe(collector, trace, 1)
    assert "controlled_Recall_probe_entity_relation_not_verified" in str(measured(collector, trace))


def test_latest_support_requires_unique_verified_max_year_for_same_entity_relation():
    runner, record = fixture()
    record["question"]["query"]["time"] = "latest"
    record["metadata"]["source_events"][1].update(entity="Ada")
    record["source_blocks"][1] = "Ada had home address Lima in 2021."
    collector, trace = SourceKeyTrace(runner, record), SourceWriteTrace()
    observe(collector, trace, 0)
    observe(collector, trace, 1)
    assert "focal_latest_year_not_verified" in str(measured(collector, trace))


def test_actual_tiny_runner_capture_connects_source_lifetime_and_query_vectors():
    from bucket_fixture import tiny_runner
    from looped_delta_ngram.qwen8b.bucket_delta.evaluation import evaluate_records
    from bucket_cases import build_controlled_probe
    runner = tiny_runner()
    _, sample = fixture()
    sample.update(split="val", kind="qa", world_id="w", stratum="controlled_relation_time/memory")
    sample["question"].update(id="q", question="Where was Ada in 2020?", needs_recall=True,
        recall=[sample["source_blocks"][0]])
    sample.update(build_controlled_probe(sample, {"id": "w", "split": "val", "family": sample["family"]}))
    rows, summary = evaluate_records(runner, [sample], generate=False)
    alignment = rows[0]["key_query_alignment"]
    assert alignment["status"] == "measured", alignment
    assert alignment["probes"][0]["focal"]["support_write_index"] == 1
    assert alignment["probes"][0]["decoys"][0]["support_write_index"] == 2
    assert summary["query_norms_by_kind"]["memory"]["recall_probe"]["positions"] == 1
    assert summary["key_query_alignment"]["focal_cosine"]["count_per_head"] == [1, 1]
