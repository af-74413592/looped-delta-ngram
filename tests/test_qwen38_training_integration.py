"""CPU model-interface parity only: no real Qwen3.8/GPU or performance claim.

The width-3 token bank deliberately uses a zero-base toy policy. Its policy,
source features and reader are test fixtures, not a proposed native architecture.
"""
import copy
import io

import torch
from torch import nn
from torch.nn import functional as F

from looped_delta_ngram.train.qwen38.adjoint import AdjointBackward, MultiTensorAdjointBridge
from looped_delta_ngram.train.qwen38.schedule import (
    QueryResult, UpdatePlan, execute_update, make_qa_trajectory, make_raw_trajectory,
    run_optimizer_update,
)
from looped_delta_ngram.train.qwen38.state import (
    ActiveRowBank, COMPLETE_ROW_EMA, ZERO_BASE_BIAS_CORRECTED_EMA,
)


class ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.writer = nn.Linear(3, 12)
        self.reader = nn.Linear(5, 8)
        self.gate = nn.Parameter(torch.tensor([.2, -.1]))


class Backend:
    def __init__(self, model, bridged):
        self.model = model
        self.bridge = MultiTensorAdjointBridge() if bridged else None
        self.owners = {}
        self.history = []
        self.tickets = []

    def create_state(self, owner_id):
        owner = len(self.owners)
        self.owners[owner_id] = owner
        return {"owner": torch.tensor([owner]), "row": torch.tensor([1]),
                "native": ActiveRowBank.empty(2), "token": ActiveRowBank.empty(3),
                "base": torch.tensor([[.5, -.2]]), "mask": torch.ones(1),
                "code": torch.zeros(1, 2), "occ_value": torch.zeros(1, 2),
                "occ_code": torch.zeros(1, 2)}

    def source_batch(self, inputs):
        assert not torch.is_grad_enabled()
        encoded = []
        for item in inputs:
            state = item.state
            native = state["native"].read(state["owner"], state["row"], state["base"], mask=state["mask"])
            token = state["token"].read(state["owner"], state["row"], torch.zeros(1, 3))
            # RNG use makes save/restore of the actual training RNG observable.
            encoded.append(torch.stack((native.mean() + token.mean(),
                native.new_tensor(sum(item.block.token_ids) / len(item.block.token_ids) / 8),
                torch.rand(()) * .01)))
        assert all(not value.requires_grad for value in encoded)
        return tuple(encoded)

    def write_batch(self, inputs, encoded):
        assert torch.is_grad_enabled()
        outputs = self.model.writer(torch.stack(encoded))
        states = []
        for item, output in zip(inputs, outputs):
            old = item.state
            native = old["native"].upsert_block(old["owner"], old["row"], output[:2][None],
                old["base"], mode=COMPLETE_ROW_EMA, alpha=.8)
            token = old["token"].upsert_block(old["owner"], old["row"], output[2:5][None],
                torch.zeros(1, 3), mode=ZERO_BASE_BIAS_CORRECTED_EMA, alpha=.8)
            assert native.width == 2 and token.width == 3
            assert not native.base_rows.requires_grad and not token.base_rows.requires_grad
            state = {**old, "native": native, "token": token,
                     "mask": output[5:6].sigmoid(),
                     "code": .7 * old["code"] + .3 * output[6:8][None],
                     "occ_value": output[8:10][None], "occ_code": output[10:12][None]}
            native.delta.retain_grad()
            token.delta.retain_grad()
            self.history.append((native.delta, token.delta))
            states.append(state)
        return tuple(states)

    def query_batch(self, inputs):
        contexts = []
        for item in inputs:
            state = item.state
            payload = {"native_values": state["native"].delta,
                       "token_values": state["token"].delta,
                       **{name: state[name] for name in ("mask", "code", "occ_value", "occ_code")}}
            if self.bridge:
                ticket = self.bridge.prepare_query(payload)
                self.tickets.append(ticket)
                payload = ticket.reader_payload
            mask = payload["mask"][:, None]
            route = torch.sigmoid(((payload["code"] + payload["occ_code"]) * self.model.gate).sum(-1))
            native = state["base"] + mask * payload["native_values"]
            native = native + route[:, None] * payload["occ_value"]
            contexts.append(torch.cat((native, mask * payload["token_values"]), -1).squeeze(0))
        logits = self.model.reader(torch.stack(contexts)) * self.model.gate.sum().sigmoid()
        results = []
        for item, lane_logits in zip(inputs, logits):
            labels = torch.tensor(item.block.labels)[1:]
            loss = F.cross_entropy(lane_logits.expand(len(labels), -1), labels,
                                   ignore_index=-100, reduction="sum")
            results.append(QueryResult(loss, int(labels.ne(-100).sum())))
        return tuple(results)


def plans():
    qa = [UpdatePlan("qa", tuple(make_qa_trajectory(
        f"q:{lane}", [[1, 2, step + 1], [3, 4]], [1, 2],
        [lane + 1] * (lane + 1), world_id="repeated-world") for lane in range(4)))
        for step in range(4)]
    raw = UpdatePlan("raw", (make_raw_trajectory("raw", [1, 2, 3, 4] * 512),))
    return (*qa, raw, qa[0])


def step(plan, model, optimizer, bridged):
    backend = Backend(model, bridged)
    optimizer.zero_grad(set_to_none=True)
    execution = execute_update(plan, backend)
    execution.normalized_loss.backward()
    assert model.gate.grad is not None and model.gate.grad.abs().sum() > 0
    if bridged:
        assert model.writer.weight.grad is None  # Writer VJP has not happened yet.
        direct_gate_gradient = model.gate.grad.clone()
        for ticket in backend.tickets:
            assert all(value.grad is not None and value.grad.abs().sum() > 0
                       for value in ticket.reader_payload.values())
        report = backend.bridge.backward_to_history()  # Mandatory before clipping/step.
        assert report["history_backward_calls"] == 1
        assert all(ticket.released for ticket in backend.tickets)
        torch.testing.assert_close(model.gate.grad, direct_gate_gradient, rtol=0, atol=0)
    assert all(value.grad is not None and value.grad.abs().sum() > 0 for value in backend.history[0])
    gradients = {name: value.grad.clone() for name, value in model.named_parameters()}
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    if plan.kind == "raw":
        assert (execution.target_count, execution.write_blocks, execution.written_tokens) == (1536, 12, 1536)
    return float(execution.loss_sum.detach()), execution.target_count, gradients


def assert_equal(left, right, *, exact=False):
    if isinstance(left, torch.Tensor):
        torch.testing.assert_close(left, right, rtol=0 if exact else 3e-5, atol=0 if exact else 3e-7)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_equal(left[key], right[key], exact=exact)
    elif isinstance(left, (tuple, list)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            assert_equal(a, b, exact=exact)
    elif isinstance(left, float) and not exact:
        torch.testing.assert_close(torch.tensor(left), torch.tensor(right), rtol=3e-5, atol=3e-7)
    else:
        assert left == right


def test_four_qa_then_raw_direct_bridge_and_saved_resume_are_equivalent():
    torch.manual_seed(31)
    direct = ToyModel()
    bridged = copy.deepcopy(direct)
    direct_optimizer = torch.optim.Adam(direct.parameters(), lr=.001, foreach=False)
    bridge_optimizer = torch.optim.Adam(bridged.parameters(), lr=.001, foreach=False)
    sequence = plans()
    for plan in sequence[:5]:
        rng = torch.get_rng_state()
        reference = step(plan, direct, direct_optimizer, False)
        next_rng = torch.get_rng_state()
        torch.set_rng_state(rng)
        observed = step(plan, bridged, bridge_optimizer, True)
        torch.testing.assert_close(torch.get_rng_state(), next_rng, rtol=0, atol=0)
        assert_equal(reference, observed)
        assert_equal(direct.state_dict(), bridged.state_dict())
        assert_equal(direct_optimizer.state_dict(), bridge_optimizer.state_dict())
    assert all(int(state["step"]) == 5 for state in bridge_optimizer.state.values())
    saved = io.BytesIO()
    torch.save({"model": bridged.state_dict(), "optimizer": bridge_optimizer.state_dict(),
                "rng": torch.get_rng_state(), "cursor": 5}, saved)
    expected = step(sequence[5], bridged, bridge_optimizer, True)
    saved.seek(0)
    checkpoint = torch.load(saved, weights_only=True)
    resumed = ToyModel()
    resumed_optimizer = torch.optim.Adam(resumed.parameters(), lr=.001, foreach=False)
    resumed.load_state_dict(checkpoint["model"])
    resumed_optimizer.load_state_dict(checkpoint["optimizer"])
    torch.set_rng_state(checkpoint["rng"])
    actual = step(sequence[checkpoint["cursor"]], resumed, resumed_optimizer, True)
    assert_equal(expected, actual, exact=True)
    assert_equal(bridged.state_dict(), resumed.state_dict(), exact=True)
    assert_equal(bridge_optimizer.state_dict(), resumed_optimizer.state_dict(), exact=True)


def test_managed_adjoint_matches_full_graph_with_all_memory_fields_and_reader_gradients():
    torch.manual_seed(91)
    reference = ToyModel()
    managed = copy.deepcopy(reference)
    reference_optimizer = torch.optim.Adam(reference.parameters(), lr=.001, foreach=False)
    managed_optimizer = torch.optim.Adam(managed.parameters(), lr=.001, foreach=False)
    for plan in (plans()[0], plans()[4]):
        rng = torch.get_rng_state()
        expected_loss, expected_count, _ = step(plan, reference, reference_optimizer, False)
        next_rng = torch.get_rng_state()
        torch.set_rng_state(rng)
        backend = Backend(managed, True)
        result = run_optimizer_update(plan, backend, managed_optimizer,
                                      backward=AdjointBackward(backend.bridge))
        assert result.optimizer_step_applied
        assert result.backward_report["query_backward_calls"] == 1
        assert result.backward_report["history_backward_calls"] == 1
        assert_equal(float(result.execution.loss_sum.detach()), expected_loss)
        assert result.execution.target_count == expected_count
        torch.testing.assert_close(torch.get_rng_state(), next_rng, rtol=0, atol=0)
        # Values, differentiable masks/codes and occurrence slots all contribute
        # through the same writer, while reader/gate gradients remain direct.
        assert backend.history[0][0].grad.abs().sum() > 0
        assert backend.history[0][1].grad.abs().sum() > 0
        assert all(ticket.released for ticket in backend.tickets)
        assert_equal({name: value.grad for name, value in reference.named_parameters()},
                     {name: value.grad for name, value in managed.named_parameters()})
        assert_equal(reference.state_dict(), managed.state_dict())
        assert_equal(reference_optimizer.state_dict(), managed_optimizer.state_dict())
