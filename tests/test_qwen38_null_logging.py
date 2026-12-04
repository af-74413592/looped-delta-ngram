"""Actual null choices, explicit question metadata, and detached step logs."""
from dataclasses import asdict, replace
import copy
import hashlib
import json

import pytest
import torch

from looped_delta_ngram.train.qwen38.data import (
    FrozenTokenizedData, StreamRecipe, TokenizedQA, TokenizedRaw, TokenizedUpdateStream,
)
from looped_delta_ngram.train.qwen38.long_stream import FrozenLongStreamPlan, LongStreamTrainingSession
from looped_delta_ngram.train.qwen38.retention import (
    RetentionCurriculum, RetentionObservation, RetentionQuery, RetentionTask, build_retention_update,
)
from looped_delta_ngram.train.qwen38.routing_diagnostics import QueryRoutingAccumulator
from looped_delta_ngram.train.qwen38.runner import TrainingSession, writer_parameter_diagnostics
from looped_delta_ngram.train.qwen38.schedule import (
    QueryBlock, QueryInput, SourceInput, Trajectory, UpdatePlan, WriteBlock, make_raw_trajectory,
)
from looped_delta_ngram.train.qwen38.v75 import make_v75_backend
from test_qwen38_v75_integration import (
    bound_stack, FixtureTokenizer, fixture_caps, FREQUENCY_ID,
)


@pytest.fixture(scope="module", autouse=True)
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def data(kinds=("memory", "absent", "common", None)):
    return FrozenTokenizedData(tuple(TokenizedQA(str(index), "world", ((0, 1, 2),),
        (0, 1), (2, 3), question_kind=kind) for index, kind in enumerate(kinds)),
        (TokenizedRaw("raw", (0, 1, 2, 3) * 130),))


def stream(records=None):
    return TokenizedUpdateStream(records or data(), StreamRecipe(seed=17, order="fixed",
        exhaustion="cycle", raw_prefix_tokens=1))


def test_explicit_kinds_change_data_identity_without_changing_numeric_inputs():
    original = data()
    changed = replace(original, qa=(replace(original.qa[0], question_kind="common"), *original.qa[1:]))
    assert original.sha256 != changed.sha256
    unknown = replace(original, qa=(original.qa[0], replace(original.qa[1], question_kind="unknown"), *original.qa[2:]))
    assert unknown.sha256 == original.sha256
    before, after = stream(original).peek(), stream(changed).peek()
    assert [lane.operations[-1].question_kind for lane in before.trajectories] == ["memory", "unknown", "common", None]
    for first, second in zip(before.trajectories, after.trajectories):
        assert first.operations[:-1] == second.operations[:-1]
        assert first.operations[-1].pre_shifted() == second.operations[-1].pre_shifted()
    legacy = data((None,) * 4)
    assert all("question_kind" not in row._content() for row in legacy.qa)
    for invalid in ("guess_from_answer", "raw", True):
        with pytest.raises(ValueError):
            replace(original.qa[0], question_kind=invalid)
    raw = make_raw_trajectory("raw", (0, 1) * 260)
    assert all(op.question_kind == "raw" for op in raw.operations if isinstance(op, QueryBlock))


def test_retention_queries_and_long_stream_hash_bind_each_explicit_category():
    args = dict(owner_id="shared", tasks=(RetentionTask("task", ((0, 1, 2),)),),
        queries=tuple(RetentionQuery(kind, "task", (0, 1), (2, 3), question_kind=kind)
                      for kind in ("memory", "absent", "common")),
        observations=(RetentionObservation("after", "task", ("memory", "common", "absent", "memory")),))
    result = build_retention_update(**args)
    assert [op.question_kind for op in result.plan.trajectories[0].operations if isinstance(op, QueryBlock)] == [
        "memory", "common", "unknown", "memory"]
    assert RetentionCurriculum((result,)).updates[0] == result
    altered = build_retention_update(**{**args, "queries": (replace(args["queries"][0], question_kind="common"),
                                                            *args["queries"][1:])})
    assert altered.manifest_sha256 != result.manifest_sha256
    qa = stream().peek()
    raw = UpdatePlan("raw", (Trajectory("raw", (QueryBlock((0, 1), (-100, 1), "raw"),)),))
    plan = FrozenLongStreamPlan((qa,) * 4 + (raw,), 1)
    changed_lane = replace(qa.trajectories[0], operations=(*qa.trajectories[0].operations[:-1],
        replace(qa.trajectories[0].operations[-1], question_kind="common")))
    changed_qa = replace(qa, trajectories=(changed_lane, *qa.trajectories[1:]))
    assert replace(plan, windows=(changed_qa, *plan.windows[1:])).sha256 != plan.sha256
    # A pre-metadata v1 window has identical bytes when every kind is absent.
    legacy_windows = tuple(replace(window, trajectories=tuple(replace(lane, operations=tuple(
        replace(op, question_kind=None) if isinstance(op, QueryBlock) else op for op in lane.operations))
        for lane in window.trajectories)) for window in plan.windows)
    legacy = replace(plan, windows=legacy_windows)
    content = [asdict(window) for window in legacy_windows]
    for window in content:
        for lane in window["trajectories"]:
            for operation in lane["operations"]:
                operation.pop("question_kind", None)
    old_hash = hashlib.sha256(json.dumps({"schema": "qwen38_long_stream_windows_v1", "windows": content,
        "max_write_blocks_per_owner": 1}, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert legacy.sha256 == old_hash


def test_query_denominators_exclude_padding_and_replay_and_keep_missing_labels_visible():
    accumulator = QueryRoutingAccumulator()
    selected = torch.tensor([True, False, True, True, False])
    hits = torch.tensor([True, True, True, False, False])
    valid = torch.tensor([True, True, False, True, True])
    observer = accumulator.observer("memory")
    observer("native", selected, hits, valid)  # Not inside the live forward.
    assert accumulator.snapshot() == {}
    with observer:
        observer("native", selected, hits, valid)
        observer("native", selected, hits, valid)  # Same bank/frame cannot count twice.
    observer("native", selected, hits, valid)  # Backward/recompute after forward.
    summary = accumulator.snapshot()["native"]
    assert summary["overall"] == {"routing_opportunities": 4, "null_selected": 2, "null_selection_ratio": .5,
        "memory_hit_opportunities": 2, "null_selected_on_hits": 1, "null_selection_ratio_on_hits": .5}
    assert summary["by_question_kind"]["common"]["null_selection_ratio"] is None
    with accumulator.observer(None) as unclassified:
        unclassified("unigram", selected, hits, valid)
    assert accumulator.snapshot()["unigram"]["by_question_kind"]["unclassified"]["routing_opportunities"] == 4
    assert accumulator.snapshot()["unigram"]["by_question_kind"]["memory"]["routing_opportunities"] == 0
    assert accumulator.snapshot()["native"] == summary


def test_native_query_counts_are_actual_choices_and_never_include_source_or_backward():
    with bound_stack() as (_, addons, _, backend, _):
        state = backend.create_state("owner")
        source = SourceInput("owner", state, WriteBlock((0, 1, 2)))
        with torch.no_grad():
            encoded = backend.source_batch((source,))
        assert encoded[0].frame.routing_observer is None
        state, = backend.write_batch((source,), encoded)
        assert backend.null_routing_statistics() == {}
        frames = []
        forward = backend.query_forward
        def observed(frame, unigram):
            frames.append(frame)
            return forward(frame, unigram)
        backend.query_forward = observed
        with torch.no_grad():
            addons.native_readout.b_null.fill_(1000.)
            addons.unigram_readout.b_null.fill_(1000.)
        losses = []
        for kind in ("memory", "unknown", "common"):
            item = QueryInput("owner", state, QueryBlock((0, 1, 2, 3), (-100, -100, 2, 3), kind))
            result, = backend.query_batch((item,))
            losses.append(result.loss_sum)
        assert [frame.question_kind for frame in frames] == ["memory", "unknown", "common"]
        assert all(torch.equal(loss.detach(), losses[0].detach()) for loss in losses)
        before = backend.null_routing_statistics()
        for bank, amount in (("native", 48), ("unigram", 3)):
            assert before[bank]["overall"]["routing_opportunities"] == 3 * amount
            for kind in ("memory", "unknown", "common"):
                counts = before[bank]["by_question_kind"][kind]
                assert counts["routing_opportunities"] == counts["null_selected"] == amount
                assert counts["memory_hit_opportunities"] == amount
                assert counts["null_selection_ratio"] == counts["null_selection_ratio_on_hits"] == 1.
        class ReplayDuringBackward(torch.autograd.Function):
            @staticmethod
            def forward(ctx, loss):
                return loss.clone()
            @staticmethod
            def backward(ctx, grad):
                for frame in frames:
                    for bank, heads in (("native", 16), ("unigram", 1)):
                        mask = torch.ones(frame.input_ids.numel() * heads, dtype=torch.bool)
                        frame.routing_observer(bank, mask, mask, mask)
                return grad
        ReplayDuringBackward.apply(sum(losses)).backward()
        assert backend.null_routing_statistics() == before


@pytest.mark.parametrize("persistent", [False, True])
def test_both_session_logs_show_per_update_ratios_and_actual_signed_null_biases(persistent):
    with bound_stack() as (model, addons, adapter, template, capture):
        initial = writer_parameter_diagnostics(addons)
        assert initial["native_b_null"] == initial["unigram_b_null"] == -1.
        with torch.no_grad():
            addons.native_readout.b_null.fill_(-2.5)
            addons.unigram_readout.b_null.fill_(.75)
        observed = writer_parameter_diagnostics(addons)
        assert observed["native_b_null"] == -2.5 and observed["unigram_b_null"] == .75
        assert all(type(value) is float for value in observed.values())
        with torch.no_grad():
            addons.native_readout.b_null.fill_(-1.)
            addons.unigram_readout.b_null.fill_(-1.)
        def factory(bridge):
            return make_v75_backend(addons, model, adapter, attention_capture=capture,
                tokenizer=FixtureTokenizer(), policy=template.policy, prior_probabilities=template.priors,
                prior_contract_sha256=FREQUENCY_ID, caps_provider=fixture_caps, bridge=bridge, expert_mode="disabled_control")
        kwargs = dict(backend_factory=factory, manifest={"fixture": "explicit-null-query-logging"},
            backward_mode="streaming", query_batch_size=1, clip_norm=.1, include_cuda_rng=False)
        optimizer = torch.optim.AdamW(addons.parameters(), lr=.001, foreach=False)
        if persistent:
            qa = stream().peek()
            raw = UpdatePlan("raw", (Trajectory("raw", (QueryBlock((0, 1), (-100, 1), "raw"),)),))
            plan = FrozenLongStreamPlan((qa,) * 4 + (raw,), 1)
            session = LongStreamTrainingSession(addons, optimizer, plan,
                policy=template.policy, history_tokens=0, **kwargs)
        else:
            session = TrainingSession(addons, optimizer, stream(), **kwargs)
        first = session.step()
        saved = copy.deepcopy(asdict(first))
        for bank in ("native", "unigram"):
            assert first.null_routing_statistics[bank]["overall"]["null_selection_ratio"] == 0.
        with torch.no_grad():
            addons.native_readout.b_null.fill_(1000.)
            addons.unigram_readout.b_null.fill_(1000.)
        second = session.step()
        assert asdict(first) == saved
        for bank, amount in (("native", 48), ("unigram", 3)):
            stats = second.null_routing_statistics[bank]
            assert stats["overall"]["routing_opportunities"] == 4 * amount  # This update only.
            assert stats["overall"]["null_selection_ratio"] == 1.
            for kind in ("memory", "unknown", "common", "unclassified"):
                assert stats["by_question_kind"][kind]["routing_opportunities"] == amount
            assert second.writer_parameter_diagnostics[bank + "_b_null"] == float(getattr(addons, bank + "_readout").b_null.detach())
        json.dumps(asdict(second), allow_nan=False)
