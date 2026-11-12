"""CPU gradient parity against ordinary full-graph memory/readout computation."""
from __future__ import annotations

import pytest
import torch
from torch.nn import functional as F

from looped_delta_ngram.train.qwen38.adjoint import MultiTensorAdjointBridge


def _parameters():
    values = {
        "early_write": [[0.2, -0.3, 0.7], [0.6, 0.1, -0.4]],
        "late_write": [[-0.5, 0.4, 0.1], [0.3, -0.2, 0.8]],
        "code_projection": [[0.2, 0.4], [-0.3, 0.5], [0.6, -0.2]],
        "mask_parameter": [0.1, -0.3],
        "unused_parameter": [0.7, -0.1],
        "readout_gate": 0.7,
    }
    return {name: torch.tensor(value, dtype=torch.float64, device="cpu", requires_grad=True)
            for name, value in values.items()}


def _history(parameters):
    first = parameters["early_write"].sin()
    second = 0.9 * first + 0.1 * parameters["late_write"].tanh()
    first_code = (first @ parameters["code_projection"]).tanh()
    second_code = 0.8 * first_code + 0.2 * (second @ parameters["code_projection"]).tanh()
    unused = parameters["unused_parameter"].square()
    snapshots = []
    for values, codes in ((first, first_code), (second, second_code)):
        snapshots.append({
            "values": values,
            "masks": (parameters["mask_parameter"] + values.mean(-1)).sigmoid(),
            "codes": codes,
            "occurrence_values": torch.stack((first, values * 0.7)),
            "occurrence_codes": torch.stack((first_code, codes * 0.6)),
            "valid": torch.tensor([True, True], device="cpu"),
            "row_ids": torch.tensor([1, 4], dtype=torch.long, device="cpu"),
            "unused_payload": unused,
        })
    return snapshots


def _query_logits(payload, gate, query_index):
    direction = payload["codes"].new_tensor([0.3, -0.6]) * (query_index + 1)
    weights = (payload["occurrence_codes"] * direction).sum(-1).softmax(0)
    occurrence = (payload["occurrence_values"] * weights[..., None]).sum(0)
    context = ((payload["values"] + 0.3 * occurrence)
               * payload["masks"][:, None] * payload["valid"][:, None]).sum(0)
    score = gate.tanh() * (context @ context.new_tensor([0.4, -0.2, 0.7])
                           + 0.2 * (payload["codes"] * direction).sum())
    return torch.stack((score, -0.4 * score + gate.square(),
                        context.sum() * 0.1 + 0.2 * query_index))


def _batched_loss(payloads, gate):
    logits = torch.stack([_query_logits(payload, gate, i) for i, payload in enumerate(payloads)])
    targets = torch.tensor([0, 2, 1], dtype=torch.long, device="cpu")
    # Arbitrary upstream weights and one explicit denominator must survive as-is.
    losses = F.cross_entropy(logits, targets, reduction="none")
    return (losses * losses.new_tensor([2., 3., 5.])).sum() / 17


def test_batched_times_all_payload_gradients_match_full_graph_and_keep_readout_gradients():
    reference = _parameters()
    original = _history(reference)
    direct_loss = _batched_loss((original[0], original[1], original[0]), reference["readout_gate"])
    direct_loss.backward()

    parameters = _parameters()
    snapshots = _history(parameters)
    bridge = MultiTensorAdjointBridge()
    tickets = [bridge.prepare_query(snapshot) for snapshot in (snapshots[0], snapshots[1], snapshots[0])]
    loss = _batched_loss([ticket.reader_payload for ticket in tickets], parameters["readout_gate"])
    torch.testing.assert_close(loss, direct_loss)
    loss.backward()
    torch.testing.assert_close(parameters["readout_gate"].grad, reference["readout_gate"].grad)
    assert all(parameter.grad is None for name, parameter in parameters.items() if name != "readout_gate")
    for ticket in tickets:
        for key in ("values", "masks", "codes", "occurrence_values", "occurrence_codes"):
            assert ticket.reader_payload[key].grad is not None, key

    report = bridge.backward_to_history()
    for name, parameter in parameters.items():
        if name == "unused_parameter":
            assert parameter.grad is None and reference[name].grad is None
        else:
            torch.testing.assert_close(parameter.grad, reference[name].grad, rtol=1e-12, atol=1e-12)
    assert parameters["early_write"].grad.abs().sum() > 0
    assert report["query_tickets"] == 3
    assert report["payloads_with_grad"] == 15
    assert report["history_backward_calls"] == 1
    assert all(ticket.released for ticket in tickets)
    with pytest.raises(RuntimeError, match="released"):
        _ = tickets[0].reader_payload
    with pytest.raises(RuntimeError, match="already been flushed"):
        bridge.backward_to_history()
    with pytest.raises(RuntimeError, match="already been flushed"):
        bridge.prepare_query(snapshots[0])


def test_aliases_and_repeated_reader_backwards_accumulate_once_per_source(monkeypatch):
    parameter = torch.tensor([0.3, -0.8], dtype=torch.float64, device="cpu", requires_grad=True)
    source = parameter.square()
    bridge = MultiTensorAdjointBridge()
    first = bridge.prepare_query({"values": source, "codes": source})
    second = bridge.prepare_query({"occurrence_values": source})
    assert first.reader_payload["values"] is not first.reader_payload["codes"]
    (2 * first.reader_payload["values"].sum() / 7).backward()
    (3 * first.reader_payload["values"].sum() / 7
     + 5 * first.reader_payload["codes"].sum() / 7).backward()
    (11 * second.reader_payload["occurrence_values"].sum() / 7).backward()

    calls = []
    backward = torch.autograd.backward

    def observed_backward(tensors, grad_tensors):
        calls.append((tuple(tensors), tuple(grad_tensors)))
        return backward(tensors, grad_tensors)

    monkeypatch.setattr(torch.autograd, "backward", observed_backward)
    report = bridge.backward_to_history()
    assert len(calls) == 1 and len(calls[0][0]) == 1
    assert calls[0][0][0] is source
    torch.testing.assert_close(calls[0][1][0], torch.full_like(source, 3.))
    torch.testing.assert_close(parameter.grad, 6 * parameter.detach())
    assert report["history_tensors_with_grad"] == 1


def test_late_query_alone_reaches_early_write_history():
    parameter = torch.tensor(0.4, dtype=torch.float64, device="cpu", requires_grad=True)
    reference = parameter.detach().clone().requires_grad_()
    direct = (0.8 * reference.sin() + 0.2 * reference.square()).square()
    direct.backward()
    early = parameter.sin()
    late = 0.8 * early + 0.2 * parameter.square()
    bridge = MultiTensorAdjointBridge()
    ticket = bridge.prepare_query({"values": late})
    ticket.reader_payload["values"].square().backward()
    bridge.backward_to_history()
    torch.testing.assert_close(parameter.grad, reference.grad)


def test_leaf_history_and_existing_direct_gradient_are_added_not_replaced():
    parameter = torch.tensor(0.3, dtype=torch.float64, device="cpu", requires_grad=True)
    bridge = MultiTensorAdjointBridge()
    ticket = bridge.prepare_query({"values": parameter})
    (2 * parameter + 3 * ticket.reader_payload["values"]).backward()
    assert parameter.grad == 2
    bridge.backward_to_history()
    assert parameter.grad == 5


def test_constants_unused_fields_and_empty_payloads_do_not_materialize_history_gradients():
    parameter = torch.tensor([0.4, -0.2], dtype=torch.float64, device="cpu", requires_grad=True)
    gate = torch.tensor(0.5, dtype=torch.float64, device="cpu", requires_grad=True)
    source = {
        "values": parameter.sin(),
        "masks": torch.tensor([True, False], device="cpu"),
        "ids": torch.tensor([2, 3], dtype=torch.long, device="cpu"),
        "constant_code": torch.tensor([0.2, -0.1], dtype=torch.float64, device="cpu"),
    }
    bridge = MultiTensorAdjointBridge()
    ticket = bridge.prepare_query(source)
    empty = bridge.prepare_query({})
    for name, value in source.items():
        leaf = ticket.reader_payload[name]
        assert leaf.dtype == value.dtype and leaf.shape == value.shape
        assert leaf.requires_grad == value.requires_grad
        assert leaf.is_leaf and leaf.data_ptr() != value.data_ptr()
    with pytest.raises(TypeError):
        ticket.reader_payload["added"] = source["ids"]
    gate.square().backward()
    report = bridge.backward_to_history()
    assert parameter.grad is None
    assert gate.grad == 1
    assert report["history_backward_calls"] == 0
    assert report["differentiable_payloads"] == 1
    assert ticket.released and empty.released


@pytest.mark.parametrize("side", ["source", "reader"])
@pytest.mark.parametrize("field", ["values", "constant"])
def test_in_place_mutations_are_rejected_before_history_backward(side, field):
    parameter = torch.tensor([0.4], dtype=torch.float64, device="cpu", requires_grad=True)
    source = {"values": parameter.square(), "constant": torch.tensor([1], device="cpu")}
    bridge = MultiTensorAdjointBridge()
    ticket = bridge.prepare_query(source)
    ticket.reader_payload["values"].sum().backward()
    target = source[field] if side == "source" else ticket.reader_payload[field]
    with torch.no_grad():
        target.add_(1)
    with pytest.raises(RuntimeError, match="changed in place"):
        bridge.backward_to_history()
    assert parameter.grad is None
    assert ticket.released
    with pytest.raises(RuntimeError, match="already been flushed"):
        bridge.backward_to_history()


@pytest.mark.parametrize("change", ["replace", "add", "remove"])
def test_source_mapping_mutation_is_rejected(change):
    parameter = torch.tensor(0.4, dtype=torch.float64, device="cpu", requires_grad=True)
    payload = {"values": parameter.square()}
    bridge = MultiTensorAdjointBridge()
    ticket = bridge.prepare_query(payload)
    ticket.reader_payload["values"].backward()
    if change == "replace":
        payload["values"] = payload["values"].clone()
    elif change == "add":
        payload["codes"] = parameter.sin()
    else:
        payload.clear()
    with pytest.raises(RuntimeError, match="bindings changed"):
        bridge.backward_to_history()
    assert parameter.grad is None
    assert ticket.released


def test_all_snapshots_are_checked_before_any_history_backward():
    first = torch.tensor(0.2, dtype=torch.float64, device="cpu", requires_grad=True)
    second = torch.tensor(0.4, dtype=torch.float64, device="cpu", requires_grad=True)
    bridge = MultiTensorAdjointBridge()
    left = bridge.prepare_query({"values": first.square()})
    right_source = {"values": second.sin()}
    right = bridge.prepare_query(right_source)
    (left.reader_payload["values"] + right.reader_payload["values"]).backward()
    with torch.no_grad():
        right_source["values"].zero_()
    with pytest.raises(RuntimeError, match="changed in place"):
        bridge.backward_to_history()
    assert first.grad is None and second.grad is None
    assert left.released and right.released


def test_empty_bridge_can_flush_once():
    bridge = MultiTensorAdjointBridge()
    report = bridge.backward_to_history()
    assert report["query_tickets"] == report["history_backward_calls"] == 0
    with pytest.raises(RuntimeError, match="already been flushed"):
        bridge.backward_to_history()


@pytest.mark.parametrize("payload", [[torch.tensor(1.)], {1: torch.tensor(1.)}, {"values": [1.]}])
def test_invalid_payload_types(payload):
    with pytest.raises(TypeError, match="payload"):
        MultiTensorAdjointBridge().prepare_query(payload)


def test_inference_tensors_or_inference_context_cannot_bypass_version_checks():
    bridge = MultiTensorAdjointBridge()
    with torch.inference_mode():
        source = torch.tensor([1.], device="cpu")
        with pytest.raises(RuntimeError, match="inference_mode"):
            bridge.prepare_query({"values": source})
    with pytest.raises(ValueError, match="version counters"):
        bridge.prepare_query({"values": source})
