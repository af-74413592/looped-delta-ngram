"""CPU streaming-reader gradient/accounting and actual saved-tensor release checks."""
import copy
from dataclasses import replace
import gc
import math
import weakref

import pytest
import torch

from looped_delta_ngram.train.qwen38.adjoint import (
    AdjointBackward, DirectBackward, MultiTensorAdjointBridge, StreamingAdjointBackward,
)
from looped_delta_ngram.train.qwen38.schedule import (
    QueryBlock, QueryResult, Trajectory, UpdatePlan, WriteBlock, make_raw_trajectory,
    ready_waves, run_optimizer_update,
)
from test_qwen38_schedule import (
    TinyBackend, TinyModel, TicketBackend, assert_optimizer_unchanged,
    optimizer_snapshot, qa_plan,
)
from test_qwen38_training_integration import Backend, ToyModel, assert_equal, plans


@pytest.mark.parametrize("query_batch_size", [1, 2, 4])
def test_four_qa_one_raw_streamed_all_fields_gradients_and_adam_match_direct(query_batch_size):
    torch.manual_seed(241)
    direct = ToyModel()
    streamed = copy.deepcopy(direct)
    direct_optimizer = torch.optim.Adam(direct.parameters(), lr=.001, weight_decay=.01, foreach=False)
    streamed_optimizer = torch.optim.Adam(streamed.parameters(), lr=.001, weight_decay=.01, foreach=False)
    for plan in plans()[:5]:
        rng = torch.get_rng_state()
        expected = run_optimizer_update(plan, Backend(direct, False), direct_optimizer,
            backward=DirectBackward(), clip_norm=.03)
        next_rng = torch.get_rng_state()
        torch.set_rng_state(rng)
        backend = Backend(streamed, True)
        actual = run_optimizer_update(plan, backend, streamed_optimizer,
            backward=StreamingAdjointBackward(backend.bridge, query_batch_size), clip_norm=.03)
        assert actual.optimizer_step_applied
        assert actual.gradient_norm > .03
        assert actual.gradient_norm == pytest.approx(expected.gradient_norm, rel=3e-5)
        expected_calls = sum(math.ceil(sum(isinstance(item.block, QueryBlock) for item in wave)
                                       / query_batch_size) for wave in ready_waves(plan))
        assert actual.backward_report["mode"] == "streaming_adjoint"
        assert actual.backward_report["query_backward_calls"] == expected_calls
        assert actual.backward_report["history_backward_calls"] == 1
        assert actual.backward_report["query_tickets"] == actual.execution.query_blocks
        assert actual.backward_report["payloads_with_grad"] == 6 * actual.execution.query_blocks
        assert actual.execution.loss_sum.grad_fn is None
        assert actual.execution.normalized_loss.grad_fn is None
        assert actual.execution.target_count == plan.target_count
        assert_equal(actual.execution.loss_sum, expected.execution.loss_sum)
        assert_equal(actual.execution.normalized_loss, expected.execution.normalized_loss)
        torch.testing.assert_close(torch.get_rng_state(), next_rng, rtol=0, atol=0)
        assert backend.history[0][0].grad.abs().sum() > 0
        assert backend.history[0][1].grad.abs().sum() > 0
        assert all(ticket.released for ticket in backend.tickets)
        assert_equal({name: parameter.grad for name, parameter in direct.named_parameters()},
                     {name: parameter.grad for name, parameter in streamed.named_parameters()})
        assert_equal(direct.state_dict(), streamed.state_dict())
        assert_equal(direct_optimizer.state_dict(), streamed_optimizer.state_dict())
    assert all(int(state["step"]) == 5 for state in streamed_optimizer.state.values())


def test_unequal_owners_and_zero_target_query_share_one_full_target_divisor():
    plan = qa_plan()
    zero = Trajectory("zero", (WriteBlock((1,)), QueryBlock((1, 2), (-100, -100))))
    plan = UpdatePlan("qa", plan.trajectories + (zero,))
    torch.manual_seed(93)
    direct = TinyModel()
    streamed = copy.deepcopy(direct)
    reference = run_optimizer_update(plan, TinyBackend(direct), torch.optim.Adam(direct.parameters()),
        backward=DirectBackward(), clip_norm=.05)
    bridge = MultiTensorAdjointBridge()
    backend = TicketBackend(streamed, bridge)
    result = run_optimizer_update(plan, backend, torch.optim.Adam(streamed.parameters()),
        backward=StreamingAdjointBackward(bridge), clip_norm=.05)
    assert result.execution.target_count == 10
    assert dict(result.execution.targets_by_owner) == {
        "sample:0": 1, "sample:1": 2, "sample:2": 3, "sample:3": 4, "zero": 0}
    assert result.backward_report["query_backward_calls"] == 4
    assert result.backward_report["query_tickets"] == 5
    assert result.gradient_norm == pytest.approx(reference.gradient_norm, rel=1e-11)
    for a, b in zip(direct.parameters(), streamed.parameters()):
        torch.testing.assert_close(a.grad, b.grad, rtol=1e-11, atol=1e-11)
        torch.testing.assert_close(a, b, rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("query_batch_size", [1, 2])
def test_zero_target_lane_cannot_add_a_gradient_even_in_a_nonempty_chunk(query_batch_size):
    # The malformed zero-loss expression has a nonzero derivative. A lane with
    # no supervised token must not affect optimization at either chunk size.
    plan = UpdatePlan("qa", (
        Trajectory("valid", (WriteBlock((1,)), QueryBlock((1, 2), (-100, 2)))),
        Trajectory("zero", (WriteBlock((1,)), QueryBlock((1, 2), (-100, -100)))),
    ))
    torch.manual_seed(51)
    reference = TinyModel()
    actual_model = copy.deepcopy(reference)
    bridge = MultiTensorAdjointBridge()

    class ConnectedZeroBackend(TicketBackend):
        def query_batch(self, inputs):
            results = super().query_batch(inputs)
            fake_zero = self.model.reader.weight.sum()
            return tuple(QueryResult(fake_zero - fake_zero.detach(), 0)
                         if not result.target_count else result for result in results)

    run_optimizer_update(plan, TinyBackend(reference), torch.optim.Adam(reference.parameters()),
                         backward=DirectBackward())
    run_optimizer_update(plan, ConnectedZeroBackend(actual_model, bridge),
                         torch.optim.Adam(actual_model.parameters()),
                         backward=StreamingAdjointBackward(bridge, query_batch_size))
    for a, b in zip(reference.parameters(), actual_model.parameters()):
        torch.testing.assert_close(a.grad, b.grad, rtol=1e-11, atol=1e-11)


class SavedReaderActivation(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, references):
        # A real autograd saved tensor, not a manually cleared backend counter.
        activation = value.new_ones(64, 64)
        ctx.save_for_backward(activation)
        references.append(weakref.ref(activation))
        return value.clone()

    @staticmethod
    def backward(ctx, gradient):
        activation, = ctx.saved_tensors
        assert activation.shape == (64, 64)
        return gradient, None


class LifetimeBackend(TicketBackend):
    def __init__(self, model, bridge, *, expect_release):
        super().__init__(model, bridge)
        self.expect_release = expect_release
        self.activation_refs, self.leaf_refs, self.loss_refs = [], [], []
        self.peak_activations = 0

    def check_released(self):
        gc.collect()
        if self.expect_release:
            assert all(ref() is None for ref in self.activation_refs)
            assert all(ref() is None for ref in self.leaf_refs)
            assert all(ref() is None for ref in self.loss_refs)

    def source_batch(self, inputs):
        self.check_released()
        return super().source_batch(inputs)

    def query_batch(self, inputs):
        self.check_released()
        results = super().query_batch(inputs)
        for ticket in self.tickets[-len(inputs):]:
            self.leaf_refs.extend(weakref.ref(value) for value in ticket.reader_payload.values())
        observed = []
        for result in results:
            loss = SavedReaderActivation.apply(result.loss_sum, self.activation_refs)
            self.loss_refs.append(weakref.ref(loss))
            observed.append(QueryResult(loss, result.target_count))
        self.peak_activations = max(self.peak_activations,
                                    sum(ref() is not None for ref in self.activation_refs))
        return tuple(observed)


def test_each_reader_graph_and_leaf_are_freed_before_next_query_or_write():
    plan = UpdatePlan("raw", (make_raw_trajectory("raw", [1, 2, 3, 4] * 512),))
    torch.manual_seed(29)
    original = TinyModel()
    for streaming in (False, True):
        model = copy.deepcopy(original)
        bridge = MultiTensorAdjointBridge()
        backend = LifetimeBackend(model, bridge, expect_release=streaming)
        recipe = StreamingAdjointBackward(bridge) if streaming else AdjointBackward(bridge)
        result = run_optimizer_update(plan, backend, torch.optim.Adam(model.parameters()), backward=recipe)
        assert result.execution.query_blocks == 3
        assert backend.peak_activations == (1 if streaming else 3)
        if streaming:
            backend.check_released()
        assert all(ref() is None for ref in backend.activation_refs)


def test_streaming_keeps_source_binding_guards_after_releasing_reader():
    parameter = torch.tensor(.7, requires_grad=True)
    payload = {"values": parameter.square(), "mask": torch.tensor(1.)}
    bridge = MultiTensorAdjointBridge()
    ticket = bridge.prepare_query(payload)
    leaf = ticket.reader_payload["values"]
    leaf.backward()
    bridge.collect_query_cotangents()
    assert ticket.released and parameter.grad is None
    payload["values"] = payload["values"].clone()
    with pytest.raises(RuntimeError, match="bindings changed"):
        bridge.backward_to_history()
    assert parameter.grad is None
    assert not bridge._source_snapshots and not bridge._accumulated


def test_collected_alias_cotangents_sum_and_history_is_backpropagated_once():
    parameter = torch.tensor(.4, dtype=torch.float64, requires_grad=True)
    source = parameter.square()
    bridge = MultiTensorAdjointBridge()
    for weight in (2., 3., 5.):
        ticket = bridge.prepare_query({"left": source, "right": source})
        payload = ticket.reader_payload
        (weight * (payload["left"] + .5 * payload["right"])).backward()
        bridge.collect_query_cotangents()
        assert ticket.released and parameter.grad is None
    report = bridge.backward_to_history()
    torch.testing.assert_close(parameter.grad, torch.tensor(12., dtype=torch.float64))
    assert report["query_tickets"] == 3
    assert report["payloads_with_grad"] == 6
    assert report["history_tensors_with_grad"] == report["history_backward_calls"] == 1


@pytest.mark.parametrize("mutation", ["tensor", "constant"])
def test_collected_sources_still_reject_inplace_mutations(mutation):
    parameter = torch.tensor(.4, requires_grad=True)
    payload = {"tensor": parameter.square(), "constant": torch.tensor(2.)}
    bridge = MultiTensorAdjointBridge()
    ticket = bridge.prepare_query(payload)
    ticket.reader_payload["tensor"].backward()
    bridge.collect_query_cotangents()
    with torch.no_grad():
        payload[mutation].add_(1)
    with pytest.raises(RuntimeError, match="changed in place"):
        bridge.backward_to_history()
    assert parameter.grad is None


@pytest.mark.parametrize("failure", ["count", "nonfinite", "later_forward", "mutate_source", "reuse_leaf"])
def test_late_failure_discards_partial_query_grads_and_preserves_adam(failure):
    torch.manual_seed(19)
    model = TinyModel()
    optimizer = torch.optim.Adam(model.parameters(), weight_decay=.1)
    run_optimizer_update(qa_plan(), TinyBackend(model), optimizer, backward=DirectBackward())
    before = optimizer_snapshot(model, optimizer)
    bridge = MultiTensorAdjointBridge()

    class FailedBackend(TicketBackend):
        query_calls = 0
        cached_leaf = None

        def query_batch(self, inputs):
            self.query_calls += 1
            if self.query_calls == 2:
                assert model.reader.weight.grad is not None  # First query was already consumed.
                assert model.writer.weight.grad is None  # History VJP is still delayed.
                if failure == "later_forward":
                    raise RuntimeError("later query failed")
                if failure == "mutate_source":
                    self.payloads[0]["state"] = self.payloads[0]["state"].clone()
                if failure == "reuse_leaf":
                    return TinyBackend.query_batch(self, tuple(
                        replace(item, state=self.cached_leaf) for item in inputs))
            results = super().query_batch(inputs)
            if self.query_calls == 1:
                self.cached_leaf = self.tickets[-1].reader_payload["state"]
            if self.query_calls == 2 and failure in ("count", "nonfinite"):
                first = results[0]
                return (QueryResult(first.loss_sum * (float("nan") if failure == "nonfinite" else 1),
                                    first.target_count + (failure == "count")), *results[1:])
            return results

    backend = FailedBackend(model, bridge)
    with pytest.raises((RuntimeError, ValueError), match="target_count|finite|later query|bindings changed|released"):
        run_optimizer_update(qa_plan(), backend, optimizer, backward=StreamingAdjointBackward(bridge))
    assert backend.query_calls >= 2
    assert_optimizer_unchanged(before, model, optimizer)
    assert all(parameter.grad is None for parameter in model.parameters())
    assert all(ticket.released for ticket in backend.tickets)
    assert not bridge._tickets and not bridge._source_snapshots and not bridge._accumulated
    with pytest.raises(RuntimeError, match="already been flushed"):
        bridge.backward_to_history()


@pytest.mark.parametrize("action", ["collect", "backward", "flush", "swallowed"])
def test_backend_cannot_consume_or_flush_a_managed_stream(action):
    model = TinyModel()
    optimizer = torch.optim.Adam(model.parameters())
    bridge = MultiTensorAdjointBridge()

    class EarlyBackend(TicketBackend):
        def query_batch(self, inputs):
            results = super().query_batch(inputs)
            if action == "collect":
                bridge.collect_query_cotangents()
            elif action == "backward":
                results[0].loss_sum.backward()
            elif action == "flush":
                bridge.backward_to_history()
            else:
                try:
                    bridge.collect_query_cotangents()
                except RuntimeError:
                    pass
            return results

    backend = EarlyBackend(model, bridge)
    with pytest.raises(RuntimeError, match="not allowed|invalidated"):
        run_optimizer_update(qa_plan(), backend, optimizer, backward=StreamingAdjointBackward(bridge))
    assert not optimizer.state
    assert all(parameter.grad is None for parameter in model.parameters())
    assert all(ticket.released for ticket in backend.tickets)


@pytest.mark.parametrize("empty", [False, True])
def test_zero_grad_or_zero_target_stream_does_not_advance_existing_adam(empty):
    model = TinyModel()
    optimizer = torch.optim.Adam(model.parameters(), weight_decay=.1)
    run_optimizer_update(qa_plan(), TinyBackend(model), optimizer, backward=DirectBackward())
    before = optimizer_snapshot(model, optimizer)
    bridge = MultiTensorAdjointBridge()

    class ZeroBackend(TicketBackend):
        def query_batch(self, inputs):
            return tuple(QueryResult(result.loss_sum * 0, result.target_count)
                         for result in super().query_batch(inputs))

    backend = ZeroBackend(model, bridge)
    plan = (UpdatePlan("qa", (Trajectory("empty", (WriteBlock((1,)),
             QueryBlock((1, 2), (-100, -100)))),)) if empty else qa_plan())
    result = run_optimizer_update(plan, backend, optimizer, backward=StreamingAdjointBackward(bridge))
    assert result.gradient_norm == 0 and not result.optimizer_step_applied
    assert result.backward_report["history_backward_calls"] == (0 if empty else 1)
    assert result.backward_report["query_backward_calls"] == (0 if empty else 4)
    assert_optimizer_unchanged(before, model, optimizer)
    assert all(ticket.released for ticket in backend.tickets)


@pytest.mark.parametrize("batch_size", [0, -1, True, 1.5, None])
def test_invalid_batch_size_rejected_before_execution(batch_size):
    with pytest.raises(ValueError, match="positive integer"):
        StreamingAdjointBackward(MultiTensorAdjointBridge(), batch_size)


def test_precollected_bridge_is_not_a_fresh_optimizer_bridge():
    bridge = MultiTensorAdjointBridge()
    bridge.prepare_query({})
    bridge.collect_query_cotangents()
    model = TinyModel()
    with pytest.raises(RuntimeError, match="fresh, unused"):
        run_optimizer_update(qa_plan(), TicketBackend(model, bridge), torch.optim.Adam(model.parameters()),
                             backward=StreamingAdjointBackward(bridge))
    bridge.discard()
