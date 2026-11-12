"""CPU causal batching checks without an original-repository/runtime dependency."""
import copy
from dataclasses import FrozenInstanceError, replace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from looped_delta_ngram.train.qwen38.adjoint import (
    AdjointBackward, DirectBackward, MultiTensorAdjointBridge, QueryTicket,
)
from looped_delta_ngram.train.qwen38.schedule import (
    QueryBlock, QueryResult, Trajectory, UpdatePlan, WriteBlock, execute_update,
    make_qa_trajectory, make_raw_trajectory, ready_waves, run_optimizer_update,
)


def test_native_pre_shifted_inputs_have_one_shift_and_no_extra_tail_token():
    query = QueryBlock((1, 2, 3, 4, 5), (-100, -100, 3, 4, 5))
    native_inputs, native_labels = query.pre_shifted()
    assert native_inputs == (1, 2, 3, 4)
    assert native_labels == (-100, 3, 4, 5)
    assert sum(label != -100 for label in native_labels) == query.target_count == 3
    single = QueryBlock((1,), (-100,))
    assert single.pre_shifted() == ((), ()) and single.target_count == 0


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.writer = nn.Linear(3, 2, dtype=torch.float64)
        self.reader = nn.Linear(2, 16, dtype=torch.float64)


class TinyBackend:
    """Real batched tensor operations; source observations have no write graph."""
    def __init__(self, model):
        self.model = model
        self.writes = {}
        self.history = []
        self.query_writes = []
        self.snapshots = []

    def create_state(self, owner_id):
        self.history.append(("create", owner_id))
        self.writes[owner_id] = 0
        return torch.zeros(2, dtype=torch.float64)

    def source_batch(self, inputs):
        assert not torch.is_grad_enabled()
        self.history.append(("source", tuple(item.owner_id for item in inputs)))
        encoded = torch.stack([
            torch.stack((item.state.new_tensor(sum(item.block.token_ids) / len(item.block.token_ids) / 10),
                         item.state.sum(), item.state.new_tensor(len(item.block.token_ids) / 128)))
            for item in inputs
        ])
        assert not encoded.requires_grad
        return encoded.unbind(0)

    def write_batch(self, inputs, encoded):
        assert torch.is_grad_enabled()
        self.history.append(("write", tuple(item.owner_id for item in inputs)))
        updated = .7 * torch.stack([item.state for item in inputs]) + self.model.writer(torch.stack(encoded))
        states = updated.unbind(0)
        for item, state in zip(inputs, states):
            self.writes[item.owner_id] += 1
            state.retain_grad()
            self.snapshots.append(state)
        return states

    def query_batch(self, inputs):
        self.history.append(("query", tuple(item.owner_id for item in inputs)))
        self.query_writes.extend((item.owner_id, self.writes[item.owner_id]) for item in inputs)
        length = max(len(item.block.input_ids) for item in inputs)
        ids = torch.zeros(len(inputs), length, dtype=torch.long)
        labels = torch.full_like(ids, -100)
        for row, item in enumerate(inputs):
            size = len(item.block.input_ids)
            ids[row, :size] = torch.tensor(item.block.input_ids)
            labels[row, :size] = torch.tensor(item.block.labels)
        logits = self.model.reader(torch.stack([item.state for item in inputs]))[:, None, :]
        logits = logits + .01 * ids[:, :, None] * torch.arange(16, dtype=torch.float64)
        # Exactly the HF shift: first label ignored, last input predicts no label.
        losses = F.cross_entropy(logits[:, :-1].reshape(-1, 16), labels[:, 1:].reshape(-1),
                                 ignore_index=-100, reduction="none").reshape(len(inputs), -1)
        return tuple(QueryResult(loss.sum(), int((labels[row, 1:] != -100).sum()))
                     for row, loss in enumerate(losses))


def qa_plan():
    return UpdatePlan("qa", tuple(
        make_qa_trajectory(f"sample:{index}", [[1, 2, index + 3]] * (index % 3 + 1),
                           [2, 3], [4 + index] * (index + 1), world_id="same-world")
        for index in range(4)
    ))


def serial_loss(plan, backend):
    losses = []
    for trajectory in plan.trajectories:
        state = backend.create_state(trajectory.id)
        for block in trajectory.operations:
            if isinstance(block, WriteBlock):
                from looped_delta_ngram.train.qwen38.schedule import SourceInput
                inputs = (SourceInput(trajectory.id, state, block),)
                with torch.no_grad():
                    encoded = backend.source_batch(inputs)
                state, = backend.write_batch(inputs, encoded)
            else:
                from looped_delta_ngram.train.qwen38.schedule import QueryInput
                result, = backend.query_batch((QueryInput(trajectory.id, state, block),))
                assert result.target_count == block.target_count
                losses.append(result.loss_sum)
    return sum(losses)


def test_same_world_qa_owners_are_independent_and_waves_preserve_each_order():
    plan = qa_plan()
    assert len({item.world_id for item in plan.trajectories}) == 1
    assert len({item.id for item in plan.trajectories}) == 4
    assert plan.target_count == 10
    observed = {item.id: [] for item in plan.trajectories}
    for wave in ready_waves(plan):
        assert len({item.owner_id for item in wave}) == len(wave)
        for item in wave:
            observed[item.owner_id].append((item.operation_index, item.block))
    for trajectory in plan.trajectories:
        assert observed[trajectory.id] == list(enumerate(trajectory.operations))
    with pytest.raises(ValueError, match="unique"):
        UpdatePlan("qa", (plan.trajectories[0], plan.trajectories[0]))
    with pytest.raises(FrozenInstanceError):
        plan.kind = "raw"


@pytest.mark.parametrize("kind", ["qa", "raw"])
def test_real_serial_and_wave_loss_all_gradients_and_adam_state_match(kind):
    torch.manual_seed(3)
    serial_model = TinyModel()
    wave_model = copy.deepcopy(serial_model)
    plan = qa_plan() if kind == "qa" else UpdatePlan("raw", (
        make_raw_trajectory("raw:0", [1, 2, 3, 4] * 350),
        make_raw_trajectory("raw:1", [3, 4, 5] * 180),
    ))
    serial_backend, wave_backend = TinyBackend(serial_model), TinyBackend(wave_model)
    serial_optimizer = torch.optim.Adam(serial_model.parameters(), lr=.001, foreach=False)
    wave_optimizer = torch.optim.Adam(wave_model.parameters(), lr=.001, foreach=False)
    serial_optimizer.zero_grad(set_to_none=True)
    total = serial_loss(plan, serial_backend)
    (total / plan.target_count).backward()
    norm = torch.nn.utils.clip_grad_norm_(serial_model.parameters(), 1.)
    serial_optimizer.step()
    result = run_optimizer_update(plan, wave_backend, wave_optimizer, backward=DirectBackward())
    assert result.optimizer_step_applied
    assert result.gradient_norm == pytest.approx(float(norm), rel=1e-11)
    torch.testing.assert_close(result.execution.loss_sum, total, rtol=1e-11, atol=1e-11)
    assert result.execution.target_count == plan.target_count
    for left, right in zip(serial_model.parameters(), wave_model.parameters()):
        assert left.grad is not None and right.grad is not None
        torch.testing.assert_close(left.grad, right.grad, rtol=1e-11, atol=1e-11)
        torch.testing.assert_close(left, right, rtol=1e-11, atol=1e-11)
        for key in ("step", "exp_avg", "exp_avg_sq"):
            torch.testing.assert_close(serial_optimizer.state[left][key], wave_optimizer.state[right][key],
                                       rtol=1e-11, atol=1e-11)
    assert wave_backend.snapshots[0].grad is not None
    assert wave_backend.snapshots[0].grad.abs().sum() > 0


def test_raw_2048_layout_and_actual_query_state_chronology():
    trajectory = make_raw_trajectory("raw", tuple(index % 14 + 1 for index in range(2048)))
    plan = UpdatePlan("raw", (trajectory,))
    assert plan.target_count == 1536
    writes = [op for op in trajectory.operations if isinstance(op, WriteBlock)]
    queries = [op for op in trajectory.operations if isinstance(op, QueryBlock)]
    assert len(writes) == 12 and all(len(block.token_ids) == 128 for block in writes)
    assert len(queries) == 3
    assert all(len(block.input_ids) == 640 and block.labels[:128] == (-100,) * 128
               and block.target_count == 512 for block in queries)
    assert all(isinstance(op, WriteBlock) for op in trajectory.operations[:4])
    assert isinstance(trajectory.operations[-1], QueryBlock)
    backend = TinyBackend(TinyModel())
    result = execute_update(plan, backend)
    assert backend.query_writes == [("raw", 4), ("raw", 8), ("raw", 12)]
    assert (result.target_count, result.write_blocks, result.written_tokens,
            result.query_blocks, result.query_input_tokens) == (1536, 12, 1536, 3, 1920)


def test_partial_raw_and_qa_source_boundaries_and_shift_counts():
    raw = make_raw_trajectory("raw", [3] * 513)
    assert sum(isinstance(op, WriteBlock) for op in raw.operations) == 4
    assert raw.operations[-1].target_count == 1
    assert len(raw.operations[-1].input_ids) == 129
    qa = make_qa_trajectory("qa", [[1] * 129, [2] * 3], [3], [4, 5], world_id="world")
    assert [len(op.token_ids) for op in qa.operations[:-1]] == [128, 1, 3]
    assert qa.operations[1].token_ids == (1,)  # Never merge/look ahead into the next source block.
    assert qa.operations[-1] == QueryBlock((3, 4, 5), (-100, 4, 5))
    assert qa.operations[-1].target_count == 2


def test_update_boundaries_are_explicit_and_empty_targets_do_not_step_adam():
    model = TinyModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    backend = TinyBackend(model)
    first = UpdatePlan("qa", (make_qa_trajectory("owner", [[1, 2]], [3], [4]),))
    second = UpdatePlan("raw", (make_raw_trajectory("owner", [5] * 513),))
    with pytest.raises(TypeError, match="exactly one"):
        execute_update((first, second), backend)
    assert not backend.history
    assert run_optimizer_update(first, backend, optimizer, backward=DirectBackward()).optimizer_step_applied
    assert run_optimizer_update(second, backend, optimizer, backward=DirectBackward()).optimizer_step_applied
    assert sum(item == ("create", "owner") for item in backend.history) == 2
    assert all(int(item["step"]) == 2 for item in optimizer.state.values())
    before = copy.deepcopy(optimizer.state_dict())
    parameters = [item.detach().clone() for item in model.parameters()]
    empty = run_optimizer_update(UpdatePlan("qa", (Trajectory("empty", (WriteBlock((1,)),)),)),
                                 backend, optimizer, backward=DirectBackward())
    assert empty.execution.normalized_loss is None and not empty.optimizer_step_applied
    for before_parameter, after_parameter in zip(parameters, model.parameters()):
        torch.testing.assert_close(before_parameter, after_parameter, rtol=0, atol=0)
    for key, state in before["state"].items():
        for name, value in state.items():
            torch.testing.assert_close(value, optimizer.state_dict()["state"][key][name], rtol=0, atol=0)


def test_nonempty_zero_gradient_update_does_not_advance_existing_adam_state():
    class ZeroGradientBackend(TinyBackend):
        def query_batch(self, inputs):
            return tuple(QueryResult(item.loss_sum * 0, item.target_count)
                         for item in super().query_batch(inputs))
    model = TinyModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=.1)
    plan = qa_plan()
    run_optimizer_update(plan, TinyBackend(model), optimizer, backward=DirectBackward())
    before = copy.deepcopy(optimizer.state_dict())
    parameters = [value.detach().clone() for value in model.parameters()]
    result = run_optimizer_update(plan, ZeroGradientBackend(model), optimizer, backward=DirectBackward())
    assert result.execution.target_count == 10
    assert result.gradient_norm == 0 and not result.optimizer_step_applied
    for old, current in zip(parameters, model.parameters()):
        torch.testing.assert_close(old, current, rtol=0, atol=0)
    for key, state in before["state"].items():
        for name, value in state.items():
            torch.testing.assert_close(value, optimizer.state_dict()["state"][key][name], rtol=0, atol=0)


@pytest.mark.parametrize("bad", ["count", "non_scalar", "nonfinite"])
def test_bad_backend_query_accounting_rejected(bad):
    class BadBackend(TinyBackend):
        def query_batch(self, inputs):
            results = super().query_batch(inputs)
            value = results[0]
            if bad == "count":
                value = QueryResult(value.loss_sum, value.target_count + 1)
            elif bad == "non_scalar":
                value = QueryResult(value.loss_sum[None], value.target_count)
            else:
                value = QueryResult(value.loss_sum * float("nan"), value.target_count)
            return (value, *results[1:])
    with pytest.raises(ValueError, match="target_count|scalar and finite"):
        execute_update(qa_plan(), BadBackend(TinyModel()))


@pytest.mark.parametrize("factory", [
    lambda: WriteBlock(()), lambda: WriteBlock((1,) * 129), lambda: WriteBlock((True,)),
    lambda: QueryBlock((1, 2), (1, 2)), lambda: QueryBlock((1, 2), (-100, 3)),
    lambda: QueryBlock((1,), (-100, 2)), lambda: Trajectory("", ()),
    lambda: UpdatePlan("mixed", ()), lambda: make_raw_trajectory("raw", (1,) * 512),
    lambda: make_raw_trajectory("raw", (1,) * 513, prefix_tokens=0),
    lambda: make_qa_trajectory("qa", (), (), (1,)),
])
def test_invalid_plans_fail_before_execution(factory):
    with pytest.raises(ValueError):
        factory()


class TicketBackend(TinyBackend):
    """A private bridge exercises actual API use, without backend introspection."""
    def __init__(self, model, bridge):
        super().__init__(model)
        self._private_bridge = bridge
        self.tickets = []
        self.payloads = []

    def query_batch(self, inputs):
        readers = []
        for item in inputs:
            payload = {"state": item.state}
            self.payloads.append(payload)
            ticket = self._private_bridge.prepare_query(payload)
            self.tickets.append(ticket)
            readers.append(replace(item, state=ticket.reader_payload["state"]))
        return super().query_batch(tuple(readers))


def optimizer_snapshot(model, optimizer):
    return ([parameter.detach().clone() for parameter in model.parameters()],
            copy.deepcopy(optimizer.state_dict()))


def assert_optimizer_unchanged(before, model, optimizer):
    parameters, state_dict = before
    for old, current in zip(parameters, model.parameters()):
        torch.testing.assert_close(old, current, rtol=0, atol=0)
    current = optimizer.state_dict()
    assert current["param_groups"] == state_dict["param_groups"]
    assert current["state"].keys() == state_dict["state"].keys()
    for key, state in state_dict["state"].items():
        for name, value in state.items():
            torch.testing.assert_close(value, current["state"][key][name], rtol=0, atol=0)


@pytest.mark.parametrize("recipe", [None, "direct", object()])
def test_explicit_backward_recipe_is_required_before_execution(recipe):
    model = TinyModel()
    backend = TinyBackend(model)
    optimizer = torch.optim.Adam(model.parameters())
    with pytest.raises(TypeError, match="backward"):
        run_optimizer_update(qa_plan(), backend, optimizer)
    with pytest.raises(TypeError, match="backward"):
        run_optimizer_update(qa_plan(), backend, optimizer, backward=recipe)
    with pytest.raises(TypeError, match="MultiTensorAdjointBridge"):
        AdjointBackward(object())
    assert not backend.history and not optimizer.state


@pytest.mark.parametrize("kind", ["qa", "raw"])
def test_managed_adjoint_matches_direct_gradients_clipping_and_adam(kind):
    torch.manual_seed(32)
    direct = TinyModel()
    adjoint = copy.deepcopy(direct)
    direct_optimizer = torch.optim.Adam(direct.parameters(), lr=.003, foreach=False)
    adjoint_optimizer = torch.optim.Adam(adjoint.parameters(), lr=.003, foreach=False)
    plan = qa_plan() if kind == "qa" else UpdatePlan("raw", (
        make_raw_trajectory("raw", [1, 2, 3, 4] * 512),))
    for _ in range(2):
        bridge = MultiTensorAdjointBridge()
        backend = TicketBackend(adjoint, bridge)
        expected = run_optimizer_update(plan, TinyBackend(direct), direct_optimizer,
                                        backward=DirectBackward(), clip_norm=.03)
        actual = run_optimizer_update(plan, backend, adjoint_optimizer,
                                      backward=AdjointBackward(bridge), clip_norm=.03)
        assert expected.gradient_norm > .03  # Both recipes must clip after all VJPs.
        assert actual.gradient_norm == pytest.approx(expected.gradient_norm, rel=1e-11)
        assert actual.optimizer_step_applied and actual.backward_report["mode"] == "adjoint"
        assert actual.backward_report["query_backward_calls"] == 1
        assert actual.backward_report["history_backward_calls"] == 1
        assert actual.backward_report["query_tickets"] == actual.execution.query_blocks
        assert all(ticket.released for ticket in backend.tickets)
        assert backend.snapshots[0].grad is not None
        assert backend.snapshots[0].grad.abs().sum() > 0
        for left, right in zip(direct.parameters(), adjoint.parameters()):
            assert left.grad is not None and right.grad is not None
            torch.testing.assert_close(left.grad, right.grad, rtol=1e-11, atol=1e-11)
            torch.testing.assert_close(left, right, rtol=1e-11, atol=1e-11)
            for key in ("step", "exp_avg", "exp_avg_sq"):
                torch.testing.assert_close(direct_optimizer.state[left][key],
                                           adjoint_optimizer.state[right][key],
                                           rtol=1e-11, atol=1e-11)
        with pytest.raises(RuntimeError, match="already been flushed"):
            bridge.backward_to_history()


@pytest.mark.parametrize("mode", ["direct", "wrong_bridge", "standalone"])
def test_optimizer_rejects_unregistered_ticket_creation_without_step(mode):
    model = TinyModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=.1)
    run_optimizer_update(qa_plan(), TinyBackend(model), optimizer, backward=DirectBackward())
    before = optimizer_snapshot(model, optimizer)
    registered = MultiTensorAdjointBridge()
    used = MultiTensorAdjointBridge()
    recipe = DirectBackward() if mode == "direct" else AdjointBackward(registered)
    backend = TicketBackend(model, used)
    if mode == "standalone":
        class StandaloneBackend(TinyBackend):
            def query_batch(self, inputs):
                QueryTicket({"state": inputs[0].state})
                return super().query_batch(inputs)
        backend = StandaloneBackend(model)
    with pytest.raises(RuntimeError, match="forbids|unregistered"):
        run_optimizer_update(qa_plan(), backend, optimizer, backward=recipe)
    assert_optimizer_unchanged(before, model, optimizer)
    assert all(parameter.grad is None for parameter in model.parameters())
    if mode != "direct":
        with pytest.raises(RuntimeError, match="already been flushed"):
            registered.backward_to_history()
    # The failed context is gone; the next independent update is usable.
    assert run_optimizer_update(qa_plan(), TinyBackend(model), optimizer,
                                backward=DirectBackward()).optimizer_step_applied


@pytest.mark.parametrize("mode", ["direct", "adjoint"])
def test_cached_reader_leaf_cannot_bypass_scope_by_skipping_ticket_access(mode):
    model = TinyModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    outside = MultiTensorAdjointBridge()
    ticket = outside.prepare_query({"state": model.writer(torch.ones(3, dtype=torch.float64))})
    cached_leaf = ticket.reader_payload["state"]
    class CachedBackend(TinyBackend):
        def query_batch(self, inputs):
            return super().query_batch(tuple(replace(item, state=cached_leaf) for item in inputs))
    registered = MultiTensorAdjointBridge()
    recipe = DirectBackward() if mode == "direct" else AdjointBackward(registered)
    before = optimizer_snapshot(model, optimizer)
    with pytest.raises(RuntimeError, match="forbids|unregistered"):
        run_optimizer_update(qa_plan(), CachedBackend(model), optimizer, backward=recipe)
    assert_optimizer_unchanged(before, model, optimizer)
    assert all(parameter.grad is None for parameter in model.parameters())
    assert not ticket.released  # This scope owns only the registered bridge.
    outside.discard()
    assert ticket.released


@pytest.mark.parametrize("action", ["reader_backward", "flush", "discard", "swallowed"])
def test_backend_cannot_own_backward_or_suppress_a_protocol_violation(action):
    model = TinyModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    bridge = MultiTensorAdjointBridge()
    class EarlyBackend(TicketBackend):
        def query_batch(self, inputs):
            result = super().query_batch(inputs)
            if action == "reader_backward":
                result[0].loss_sum.backward()
            elif action == "flush":
                bridge.backward_to_history()
            elif action == "discard":
                bridge.discard()
            else:
                try:
                    bridge.backward_to_history()
                except RuntimeError:
                    pass
            return result
    backend = EarlyBackend(model, bridge)
    before = optimizer_snapshot(model, optimizer)
    with pytest.raises(RuntimeError, match="not allowed|invalidated"):
        run_optimizer_update(qa_plan(), backend, optimizer, backward=AdjointBackward(bridge))
    assert_optimizer_unchanged(before, model, optimizer)
    assert all(parameter.grad is None for parameter in model.parameters())
    assert backend.tickets and all(ticket.released for ticket in backend.tickets)


@pytest.mark.parametrize("phase", ["forward", "history", "nonfinite_gradient"])
def test_failed_managed_update_clears_partial_gradients_and_releases_tickets(phase):
    model = TinyModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=.1)
    run_optimizer_update(qa_plan(), TinyBackend(model), optimizer, backward=DirectBackward())
    before = optimizer_snapshot(model, optimizer)
    bridge = MultiTensorAdjointBridge()
    class FailedBackend(TicketBackend):
        def query_batch(self, inputs):
            result = super().query_batch(inputs)
            if phase == "forward":
                raise RuntimeError("forward failed")
            if phase == "history":
                self.payloads[-1]["state"] = inputs[-1].state.clone()
            return result
    backend = FailedBackend(model, bridge)
    hook = None
    if phase == "nonfinite_gradient":
        hook = model.writer.weight.register_hook(lambda gradient: gradient * float("nan"))
    try:
        with pytest.raises(RuntimeError, match="forward failed|bindings changed|non-finite"):
            run_optimizer_update(qa_plan(), backend, optimizer, backward=AdjointBackward(bridge))
    finally:
        if hook is not None:
            hook.remove()
    assert_optimizer_unchanged(before, model, optimizer)
    assert all(parameter.grad is None for parameter in model.parameters())
    assert backend.tickets and all(ticket.released for ticket in backend.tickets)
    with pytest.raises(RuntimeError, match="already been flushed"):
        bridge.backward_to_history()


@pytest.mark.parametrize("empty", [True, False])
def test_managed_adjoint_no_targets_or_zero_gradient_preserves_existing_adam(empty):
    model = TinyModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=.1)
    run_optimizer_update(qa_plan(), TinyBackend(model), optimizer, backward=DirectBackward())
    before = optimizer_snapshot(model, optimizer)
    bridge = MultiTensorAdjointBridge()
    class ZeroBackend(TicketBackend):
        def query_batch(self, inputs):
            return tuple(QueryResult(item.loss_sum * 0, item.target_count)
                         for item in super().query_batch(inputs))
    backend = ZeroBackend(model, bridge)
    plan = (UpdatePlan("qa", (Trajectory("empty", (WriteBlock((1,)),
            QueryBlock((2, 3), (-100, -100)))),)) if empty else qa_plan())
    result = run_optimizer_update(plan, backend, optimizer, backward=AdjointBackward(bridge))
    assert result.gradient_norm == 0 and not result.optimizer_step_applied
    assert result.backward_report["query_backward_calls"] == (0 if empty else 1)
    assert result.backward_report["history_backward_calls"] == (0 if empty else 1)
    assert_optimizer_unchanged(before, model, optimizer)
    assert backend.tickets and all(ticket.released for ticket in backend.tickets)
    assert all(parameter.grad is None if empty else not bool(parameter.grad.any())
               for parameter in model.parameters())
    with pytest.raises(RuntimeError, match="fresh, unused"):
        run_optimizer_update(plan, backend, optimizer, backward=AdjointBackward(bridge))


def test_prepopulated_bridge_is_rejected_before_forward_and_remains_caller_owned():
    model = TinyModel()
    optimizer = torch.optim.Adam(model.parameters())
    bridge = MultiTensorAdjointBridge()
    ticket = bridge.prepare_query({"state": model.writer(torch.ones(3, dtype=torch.float64))})
    backend = TicketBackend(model, bridge)
    with pytest.raises(RuntimeError, match="fresh, unused"):
        run_optimizer_update(qa_plan(), backend, optimizer, backward=AdjointBackward(bridge))
    assert not backend.history and not ticket.released and not optimizer.state
    bridge.discard()
