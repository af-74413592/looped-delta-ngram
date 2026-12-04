import copy
from types import SimpleNamespace

import pytest
import torch

from bucket_delta.evaluation import evaluate_records
from bucket_delta.probes import build_controlled_probe
from test_evaluation import FakeRunner


def record(support=0, *, identifier="q"):
    question = {"id": identifier, "question": "Where is Ada?", "answer": "Paris", "kind": "memory",
        "needs_recall": True, "recall": ["Ada had home address Paris."],
        "query": {"entity": "Ada", "relation": "home", "time": 2020},
        "support_block_indices": [support], "original_support_block_indices": [999]}
    blocks = ["Ada had home address Paris.", "Bob had home address Lima.", "filler"]
    world = {"id": "world", "split": "val", "family": "controlled_relation_time",
             "questions": [question], "blocks": blocks}
    result = {"id": identifier, "split": "val", "kind": "qa", "question": question,
              "source_blocks": blocks, "world_id": "world"}
    result.update(build_controlled_probe(result, world))
    return result


class TracedRunner(FakeRunner):
    def __init__(self, *, history=((0, "key", 1), (1, "key", 2)), hit=True):
        super().__init__()
        self.history, self.hit = history, hit
        self.trace_calls = 0

    def write_sources(self, blocks, *, trace=None):
        self.trace_calls += trace is not None
        if trace is not None:
            trace.reset(SimpleNamespace(rows={}))
            for source_index, key, count in self.history:
                rows = {} if key is None else {(2, 19): SimpleNamespace(key=(key,), blocks=count)}
                trace.observe(SimpleNamespace(rows=rows), source_index)
        return super().write_sources(blocks)

    def _forward(self, state, ids):
        output, read = super()._forward(state, ids)
        read.hits.fill_(bool(state and self.hit))
        read.rows = ((2, 19) if state and self.hit else None,) * len(ids)
        return output, read


def test_measured_first_and_repeated_are_actual_row_lifetime_not_caller_annotation():
    first, repeated = record(0, identifier="first"), record(1, identifier="repeated")
    first["probes"][0]["support_write_index"] = 77  # Deliberate independent caller claim.
    rows, summary = evaluate_records(TracedRunner(), [first, repeated], generate=False)
    a, b = rows[0]["probes"][0], rows[1]["probes"][0]
    assert a["read"]["row_id"] == [2, 19]
    assert a["support_write_index"] == 77 and a["measured_support_write_index"] == 1
    assert b["measured_support_write_index"] == 2
    assert a["support_provenance"]["source_block_indices"] == [0, 1]
    assert a["support_provenance"]["support_block_indices"] == [0]
    assert summary["probes_by_measured_support_write"]["first"]["count"] == 1
    assert summary["probes_by_measured_support_write"]["repeated"]["count"] == 1
    assert summary["probes_by_annotated_support_write"]["repeated"]["count"] == 1
    assert summary["probes_by_support_provenance_status"]["verified"]["count"] == 2


@pytest.mark.parametrize("history,hit,status", [
    (((0, "key", 1), (0, "key", 2)), True, "ambiguous"),
    (((0, "old", 1), (1, "replacement", 1)), True, "lost"),
    (((0, "key", 1), (1, None, 0), (2, "key", 1)), True, "lost"),
    (((0, "key", 1),), False, "no_hit"),
])
def test_unverified_support_is_excluded_with_explicit_status(history, hit, status):
    rows, summary = evaluate_records(TracedRunner(history=history, hit=hit), [record()], generate=False)
    probe = rows[0]["probes"][0]
    assert probe["support_provenance"]["status"] == status
    assert probe["measured_support_write_index"] is None
    assert summary["probes_by_measured_support_write"] == {}
    assert summary["probes_by_support_provenance_status"][status]["count"] == 1


def test_missing_provenance_does_not_enable_trace_or_guess_from_original_indices():
    sample = record()
    sample["question"].pop("support_block_indices")
    runner = TracedRunner()
    rows, _ = evaluate_records(runner, [sample], generate=False)
    assert runner.trace_calls == 0
    assert rows[0]["probes"][0]["support_provenance"]["status"] == "missing_support"


@pytest.mark.parametrize("indices", [[-1], [3], [True], [0, 0], "0"])
def test_bad_source_support_index_rejected_before_any_write(indices):
    sample, runner = record(), TracedRunner()
    sample["question"]["support_block_indices"] = indices
    with pytest.raises(ValueError, match="0-based"):
        evaluate_records(runner, [sample], generate=False)
    assert runner.writes == 0


def test_tiny_qwen_real_write_and_read_route_measures_first_and_later():
    from bucket_delta.audit import tiny_runner
    runner = tiny_runner()
    first = record(0, identifier="first")
    later = record(1, identifier="later")
    later["question"].update(question="Where is Bob?", answer="Lima", recall=["Bob had home address Lima."])
    later["question"]["query"]["entity"] = "Bob"
    later.update(build_controlled_probe(later, {"id": "world", "split": "val", "family": "controlled_relation_time"}))
    # Identical relation key in two different source blocks. Both the read
    # address and write ordinals below come from the actual memory execution.
    first["source_blocks"] = first["source_blocks"][:2]
    later["source_blocks"] = later["source_blocks"][:2]
    rows, summary = evaluate_records(runner, [first, later], generate=False)
    assert [row["probes"][0]["measured_support_write_index"] for row in rows] == [1, 2]
    assert all(row["probes"][0]["support_provenance"]["row_key"] == ["s", "s", ""] for row in rows)
    assert summary["probes_by_measured_support_write"]["first"]["count"] == 1
    assert summary["probes_by_measured_support_write"]["repeated"]["count"] == 1
