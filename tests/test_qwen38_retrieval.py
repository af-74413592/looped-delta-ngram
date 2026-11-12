"""Numerical/gradient parity with original V7.5 and CPU native-row adapters."""
import copy
from dataclasses import replace
from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from v7_runtime import V7ReadoutGate, attach_v7
from looped_delta_ngram.memory.next_token import FEATURE_MODE, output_successors
from looped_delta_ngram.memory.v4 import KeyFrequency, smooth_target_cap
from looped_delta_ngram.train.qwen38.adjoint import MultiTensorAdjointBridge
from looped_delta_ngram.train.qwen38.retrieval import RetrievalState, V75ReadoutGate
from looped_delta_ngram.train.qwen38.state import (
    ActiveRowBank, COMPLETE_ROW_EMA, ZERO_BASE_BIAS_CORRECTED_EMA,
)
from test_v6_runtime import tiny_runner


@pytest.fixture(scope="module", autouse=True)
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _write(state, values, codes, *, owners=None, rows=None, block=0, alpha=.99, base=None):
    owners = torch.zeros(len(values), dtype=torch.long) if owners is None else torch.tensor(owners)
    rows = torch.full((len(values),), 1 if state.bank == "native" else 0, dtype=torch.long) if rows is None else torch.tensor(rows)
    return state.write_block(owners, rows, values, codes,
        block_indices={owner: block for owner in owners.tolist()}, alpha=alpha, base_rows=base,
        mode=COMPLETE_ROW_EMA if state.bank == "native" else ZERO_BASE_BIAS_CORRECTED_EMA)


@pytest.mark.parametrize("width,hidden,code_dim", [(16, 16, 4), (160, 2560, 64), (2560, 2560, 64)])
def test_gate_outputs_routes_gamma_and_all_gradients_match_original_v7(width, hidden, code_dim):
    torch.manual_seed(107)
    reference = V7ReadoutGate(12, hidden, code_dim=code_dim, seed=41)
    gate = V75ReadoutGate(12, hidden, code_dim=code_dim, seed=41)
    for name, value in reference.state_dict().items():
        torch.testing.assert_close(gate.state_dict()[name], value, rtol=0, atol=0)
    with torch.no_grad():
        reference.tau.fill_(.2)
        reference.bias_mixed.fill_(-.15)
        reference.bias_occurrence.fill_(.25)
    gate.load_state_dict(reference.state_dict())
    values = torch.randn(5, 3, width, requires_grad=True)
    codes = torch.randn(5, 3, code_dim, requires_grad=True)
    query = torch.randn(5, hidden, requires_grad=True)
    other = [tensor.detach().clone().requires_grad_() for tensor in (values, codes, query)]
    available = torch.tensor([[True, False, False], [True, True, True], [True, True, False],
                              [True, True, True], [True, False, False]])
    hits = torch.tensor([False, True, True, True, True])
    expected = reference(values, codes, query, hits, available, record_stats=False)
    actual, details = gate(*other, hits, available, return_details=True)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    reference_weights, selected, logits = reference.route(codes, query, available)
    gamma, ell = reference.openings(codes[:, 0], query)
    for name, value in {"weights": reference_weights, "selected": selected, "logits": logits,
                         "gamma": gamma, "ell": ell}.items():
        torch.testing.assert_close(details[name], value, rtol=0, atol=0)
    left = torch.autograd.grad(expected.square().mean(), [values, codes, query, *reference.parameters()], allow_unused=True)
    right = torch.autograd.grad(actual.square().mean(), [*other, *gate.parameters()], allow_unused=True)
    for expected_gradient, actual_gradient in zip(left, right):
        if expected_gradient is None:
            assert actual_gradient is None
        else:
            torch.testing.assert_close(actual_gradient, expected_gradient, rtol=0, atol=0)
    assert query.grad is None and bool(left[2].abs().sum() > 0)  # autograd.grad, not hidden.detach()


def test_gate_encoding_and_rng_initialization_match_reference():
    torch.manual_seed(21)
    before = torch.get_rng_state().clone()
    gate = V75ReadoutGate(12, 16, code_dim=4, seed=17)
    assert torch.equal(before, torch.get_rng_state())
    reference = V7ReadoutGate(12, 16, code_dim=4, seed=17)
    features = torch.randn(7, 12, requires_grad=True)
    actual, expected = gate.encode(features), reference.encode(features)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual.requires_grad and actual.shape == (7, 4)
    torch.testing.assert_close(actual.norm(dim=-1), torch.ones(7))
    assert gate.contract()["code_role"] == "routing_not_expert"


def test_initial_clamped_gamma_has_reference_ste_gradient_and_force_mixed_keeps_gamma():
    gate = V75ReadoutGate(4, 4, code_dim=4)
    values = torch.ones(2, 3, 4)
    codes = torch.randn(2, 3, 4)
    hidden = torch.randn(2, 4, requires_grad=True)
    available = torch.ones(2, 3, dtype=torch.bool)
    result, details = gate(values, codes, hidden, torch.ones(2, dtype=torch.bool), available, return_details=True)
    assert torch.equal(details["gamma"], torch.ones(2))
    result.sum().backward()
    assert gate.tau.grad is not None and float(gate.tau.grad.abs()) > 0
    assert gate.rho_a.grad is not None and float(gate.rho_a.grad.abs()) > 0
    gate.force_mixed = True
    with torch.no_grad():
        gate.tau.fill_(.3)
    result, details = gate(values, codes, hidden, torch.ones(2, dtype=torch.bool), available, return_details=True)
    assert details["selected"].eq(0).all()
    assert bool((details["gamma"] < 1).all())
    torch.testing.assert_close(result, details["gamma"][:, None] * values[:, 0])


def test_first_tie_wins_gamma_uses_mixed_code_and_mask_is_not_a_router_input():
    gate = V75ReadoutGate(3, 3, code_dim=3)
    with torch.no_grad():
        gate.query_projection.weight.copy_(torch.eye(3))
        gate.bias_mixed.zero_()
        gate.bias_occurrence.zero_()
        gate.tau.zero_()
    hidden = torch.tensor([[1., 0., 0.]])
    codes = torch.tensor([[[1., 0., 0.], [1., 0., 0.], [1., 0., 0.]]])
    available = torch.ones(1, 3, dtype=torch.bool)
    weights, selected, _ = gate.route(codes, hidden, available)
    assert selected.item() == 0 and weights.tolist() == [[1., 0., 0.]]
    with torch.no_grad():
        gate.bias_occurrence.fill_(5.)
    codes[:, 1] = torch.tensor([0., 1., 0.])
    codes[:, 2] = torch.tensor([-1., 0., 0.])
    values = torch.tensor([[[1., 2.], [3., 4.], [7., 8.]]])
    output, details = gate(values, codes, hidden, torch.tensor([True]), available, return_details=True)
    assert details["selected"].item() == 1
    expected_gamma, _ = gate.openings(codes[:, 0], hidden)
    occurrence_gamma, _ = gate.openings(codes[:, 1], hidden)
    torch.testing.assert_close(details["gamma"], expected_gamma)
    assert not torch.equal(expected_gamma, occurrence_gamma)
    torch.testing.assert_close(output, expected_gamma[:, None] * values[:, 1])


@pytest.mark.parametrize("bank,width", [("native", 160), ("unigram", 2560)])
def test_pending_first_write_second_public_and_fifo_slots_are_unweighted(bank, width):
    state = RetrievalState.empty(bank, width)
    row = 1 if bank == "native" else 0
    values = torch.stack((torch.ones(width), torch.full((width,), 3.)))
    codes = torch.stack((torch.ones(64), torch.full((64,), 3.)))
    first = _write(state, values, codes, block=2)
    assert not len(state) and first.counts.tolist() == [1]
    torch.testing.assert_close(first.occurrence_values[0, 0], torch.full((width,), 2.))
    torch.testing.assert_close(first.occurrence_codes[0, 0], torch.full((64,), 2.))
    assert first.occurrence_block_ids.tolist() == [[2, -1]]
    initial_weight = .01 if bank == "native" else 1.
    torch.testing.assert_close(first.codes[0], torch.full((64,), 2. * initial_weight))
    candidate = first.candidates(torch.tensor([0]), torch.tensor([row]), torch.ones(1, width), mask=torch.tensor([.4]))
    assert candidate.available.tolist() == [[True, False, False]]
    assert not candidate.values[:, 1:].any() and not candidate.codes[:, 1:].any()
    second = _write(first, torch.full((1, width), 5.), torch.full((1, 64), 7.), block=8)
    assert second.occurrence_block_ids.tolist() == [[2, 8]]
    assert second.counts.tolist() == [2]
    torch.testing.assert_close(second.occurrence_values[0, :, 0], torch.tensor([2., 5.]))
    candidate = second.candidates(torch.tensor([0]), torch.tensor([row]), torch.ones(1, width), mask=torch.tensor([.4]))
    assert candidate.available.tolist() == [[True, True, True]]
    torch.testing.assert_close(candidate.values[0, :, 0], torch.tensor([.4, .8, 2.]))
    third = _write(second, torch.full((1, width), 11.), torch.full((1, 64), 13.), block=20)
    assert third.occurrence_block_ids.tolist() == [[8, 20]]
    torch.testing.assert_close(third.occurrence_values[0, :, 0], torch.tensor([5., 11.]))
    torch.testing.assert_close(second.occurrence_values[0, :, 0], torch.tensor([2., 5.]))


def test_native_aggregates_complete_targets_before_subtracting_detached_base():
    state = RetrievalState.empty("native", 160, code_dim=4)
    base = torch.full((3, 160), 1e8, requires_grad=True)
    target = (base.detach() + torch.tensor([8., 16., 16.])[:, None]).requires_grad_()
    codes = torch.randn(3, 4, requires_grad=True)
    updated = _write(state, target, codes, base=base)
    expected = target.mean(0) - base.detach()[0]
    torch.testing.assert_close(updated.occurrence_values[0, 0], expected, rtol=0, atol=0)
    assert not torch.equal(expected, (target - base.detach()).mean(0))
    updated.occurrence_values.sum().backward()
    assert base.grad is None
    torch.testing.assert_close(target.grad, torch.full_like(target, 1 / 3))
    with pytest.raises(ValueError, match="agree"):
        _write(state, target.detach(), codes, base=base.detach() + torch.tensor([0., 8., 0.])[:, None])


def test_owner_isolation_prune_by_active_keys_and_rebirth_reset_every_field():
    state = RetrievalState.empty("unigram", 3, code_dim=2)
    values = torch.tensor([[1., 2., 3.], [4., 5., 6.]])
    codes = torch.tensor([[.1, .2], [.3, .4]])
    state = _write(state, values, codes, owners=[9, 2], rows=[4, 4], block=0)
    state = _write(state, values + 1, codes + 1, owners=[9, 2], rows=[4, 4], block=1)
    survivor = state.prune_to(torch.tensor([9]), torch.tensor([4]))
    assert survivor.owner_ids.tolist() == [9]
    for name, tensor in survivor.reader_payload().items():
        torch.testing.assert_close(tensor, state.reader_payload()[name][1:])
    reborn = _write(survivor, torch.full((1, 3), 8.), torch.full((1, 2), 9.), owners=[2], rows=[4], block=6)
    assert reborn.owner_ids.tolist() == [2, 9] and reborn.counts.tolist() == [1, 2]
    assert reborn.occurrence_block_ids[0].tolist() == [6, -1]
    torch.testing.assert_close(reborn.codes[0], torch.full((2,), 9.))
    assert reborn.weight_sums[0] == 1 and not reborn.occurrence_values[0, 1].any()
    for name, tensor in survivor.reader_payload().items():
        torch.testing.assert_close(reborn.reader_payload()[name][1:], tensor)


def test_original_v75_state_occurrence_and_code_history_match_actual_runtime():
    runner = tiny_runner()
    runner.memory.frequencies = KeyFrequency(1, {})
    attach_v7(runner, code_dim=4, write_mode="fixed_bias_corrected_ema", next_token_feature=FEATURE_MODE)
    runner.memory.budget = 1000.
    state, current = runner.empty(), RetrievalState.empty("unigram", 16, code_dim=4)
    captured, features_history = {}, []
    handles = [runner.writer.target_head[2].register_forward_hook(
                   lambda module, inputs, output: captured.__setitem__("raw_target", output)),
               runner.writer.readout_gate.code_projection.register_forward_hook(
                   lambda module, inputs, output: captured.__setitem__("projected_code", output))]
    try:
        for block, text in enumerate(("aaa", "aba", "aaa", "aa")):
            ids = runner.pilot.ids(text)
            features = torch.randn(len(ids), 64, requires_grad=True)
            features_history.append(features)
            hidden = torch.zeros(len(ids), 16)
            state = runner.memory.write_block(state, ids, hidden, runner.pilot.embeddings(ids),
                feature_quadruples=features, next_output_embeddings=output_successors(runner.pilot, ids))
            events = runner.memory.events_for(ids)
            winners = {(head, bucket): key for _, head, bucket, key in events}
            events = [event for event in events if event[3] == winners[(event[1], event[2])]]
            rows = torch.tensor([head * runner.memory.config.buckets + bucket for _, head, bucket, _ in events])
            caps = torch.tensor([runner.memory.cap_for_key(key) for *_, key in events])
            targets = smooth_target_cap(captured["raw_target"], caps)
            codes = runner.writer.readout_gate.normalize(captured["projected_code"])
            current = current.write_block(torch.zeros(len(rows), dtype=torch.long), rows, targets, codes,
                block_indices={0: block}, mode=ZERO_BASE_BIAS_CORRECTED_EMA, alpha=.99)
            for index, row_id in enumerate(current.row_ids.tolist()):
                row = divmod(row_id, runner.memory.config.buckets)
                assert current.counts[index] == state.counts[row]
                torch.testing.assert_close(current.codes[index], state.codes[row], rtol=0, atol=0)
                torch.testing.assert_close(current.weight_sums[index], state.weight_sums[row], rtol=0, atol=0)
                slots = state.appearance_slots.get(row, (state.pending_appearance_slots.get(row),))
                for slot_index, slot in enumerate(slots):
                    assert slot is not None
                    assert current.occurrence_block_ids[index, slot_index] == slot.block_id
                    torch.testing.assert_close(current.occurrence_values[index, slot_index], slot.value, rtol=0, atol=0)
                    torch.testing.assert_close(current.occurrence_codes[index, slot_index], slot.code, rtol=0, atol=0)
        assert state.collision_replacements == 0
        reference_loss = sum(code.sum() for code in state.codes.values())
        for slots in state.appearance_slots.values():
            reference_loss = reference_loss + sum(slot.value.sum() + slot.code.sum() for slot in slots)
        reference_loss = reference_loss + sum(slot.value.sum() + slot.code.sum() for slot in state.pending_appearance_slots.values())
        actual_loss = current.codes.sum() + current.occurrence_values.sum() + current.occurrence_codes.sum()
        expected_gradients = torch.autograd.grad(reference_loss, features_history, retain_graph=True)
        actual_gradients = torch.autograd.grad(actual_loss, features_history, retain_graph=True)
        for actual, expected in zip(actual_gradients, expected_gradients):
            torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-7)
        assert bool(actual_gradients[0].abs().sum() > 0)
        query_ids = runner.pilot.ids("aaaz")
        traces = runner.memory.read_trace(state, query_ids)
        for row in state.masks:
            state.masks[row] = torch.tensor(.37, requires_grad=True)
        expected = runner.memory.gated_read(state, query_ids)
        rows = torch.tensor([999999 if item["row"] is None else item["row"][0] * 1024 + item["row"][1]
                             for item in traces])
        mixed = torch.stack([torch.zeros(16) if item["row"] is None else state.delta[item["row"]] for item in traces])
        masks = torch.stack([torch.tensor(0.) if item["row"] is None else state.masks[item["row"]] for item in traces])
        actual = current.candidates(torch.zeros(len(rows), dtype=torch.long), rows, mixed, mask=masks)
        for name in ("values", "codes", "hits", "available"):
            torch.testing.assert_close(getattr(actual, name), getattr(expected, name), rtol=0, atol=0)
    finally:
        for handle in handles:
            handle.remove()
        runner.close()


def _differentiable_history():
    torch.manual_seed(400)
    gate = V75ReadoutGate(5, 4, code_dim=3)
    with torch.no_grad():
        gate.tau.fill_(.3)
        gate.bias_occurrence.fill_(1.2)
    values = torch.randn(3, 2, 4, requires_grad=True)
    features = torch.randn(3, 2, 5, requires_grad=True)
    mask_parameter = torch.tensor([-.2], requires_grad=True)
    hidden = torch.randn(1, 4, requires_grad=True)
    state = RetrievalState.empty("unigram", 4, code_dim=3)
    bank = ActiveRowBank.empty(4)
    owners, rows = torch.zeros(2, dtype=torch.long), torch.zeros(2, dtype=torch.long)
    for block in range(3):
        target = values[block].tanh()
        state = state.write_block(owners, rows, target, gate.encode(features[block]),
            block_indices={0: block}, mode=ZERO_BASE_BIAS_CORRECTED_EMA, alpha=.99)
        bank = bank.upsert_block(owners, rows, target, torch.zeros_like(target), mode=ZERO_BASE_BIAS_CORRECTED_EMA)
    return gate, state, bank.delta, mask_parameter.sigmoid(), hidden, [values, features, mask_parameter, hidden, *gate.parameters()]


@pytest.mark.parametrize("force_mixed", [False, True])
def test_flat_reader_payload_and_adjoint_match_direct_history_all_gradients(force_mixed):
    reference_gate, reference_state, mixed, mask, hidden, reference_parameters = _differentiable_history()
    reference_gate.force_mixed = force_mixed
    ids = torch.tensor([0])
    candidate = reference_state.candidates(ids, ids, mixed, mask=mask)
    expected = reference_gate(candidate.values, candidate.codes, hidden, candidate.hits, candidate.available)
    expected.square().sum().backward()
    gate, state, mixed, mask, hidden, parameters = _differentiable_history()
    gate.force_mixed = force_mixed
    payload = dict(state.reader_payload())
    assert all(isinstance(value, torch.Tensor) for value in payload.values())
    payload.update(mixed_delta=mixed, budget_mask=mask)
    bridge = MultiTensorAdjointBridge()
    ticket = bridge.prepare_query(payload)
    read = ticket.reader_payload
    view = state.reader_view({name: read[name] for name in state.reader_payload()})
    candidate = view.candidates(ids, ids, read["mixed_delta"], mask=read["budget_mask"])
    actual = gate(candidate.values, candidate.codes, hidden, candidate.hits, candidate.available)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual.square().sum().backward()
    assert parameters[0].grad is None and parameters[1].grad is None
    bridge.backward_to_history()
    for parameter, original in zip(parameters, reference_parameters):
        if original.grad is None:
            assert parameter.grad is None
        else:
            torch.testing.assert_close(parameter.grad, original.grad, rtol=3e-6, atol=3e-7)
    if force_mixed:
        assert bool(parameters[0].grad[0].abs().sum() > 0)
    else:
        # Hard-forward occurrence selection need not send a value gradient to
        # an old target that has left the two public slots. Code/route history
        # still trains through the mixed-code EMA and straight-through route.
        assert bool(parameters[0].grad[1:].abs().sum() > 0)
    assert bool(parameters[1].grad[0].abs().sum() > 0)
    assert bool(parameters[2].grad.abs().sum() > 0)


def test_native160_query_residual_adapter_preserves_t0_and_applies_mask_once():
    from test_qwen38_native_bridge import BoundaryPLE, adapter_context
    from looped_delta_ngram.train.qwen38.native_bridge import build_native_read_batch

    native = pytest.importorskip("delta_ngram.qwen38_native")
    layout = native.Qwen38PLELayout(tuple(4 * head for head in range(16)), (4,) * 16)
    ple = BoundaryPLE()
    base = ple.ple_embedding.table[0].detach()[None]
    state = RetrievalState.empty("native", 160)
    target1 = (base + 1).requires_grad_()
    target2 = (base + 3).requires_grad_()
    code = torch.ones(1, 64)
    state = _write(state, target1, code, owners=[3], rows=[1], block=0, base=base)
    state = _write(state, target2, code, owners=[3], rows=[1], block=1, base=base)
    gate = V75ReadoutGate(8, 2560)
    with torch.no_grad():
        gate.bias_occurrence.fill_(10.)
    mask = torch.tensor([.3], requires_grad=True)
    candidates = state.candidates(torch.tensor([3]), torch.tensor([1]), torch.full((1, 160), .0399), mask=mask)
    residual, details = gate(candidates.values, candidates.codes, torch.ones(1, 2560),
                             candidates.hits, candidates.available, return_details=True)
    assert details["selected"].item() == 1 and details["gamma"].item() == 1.
    torch.testing.assert_close(residual, torch.full((1, 160), .3))
    bank = ActiveRowBank(torch.tensor([3]), torch.tensor([1]), residual, torch.tensor([2]), base)
    binding = build_native_read_batch(bank, torch.ones(1), torch.tensor([3]), layout, detach=False)
    tokens = torch.tensor([[0]])
    with adapter_context(ple, layout) as adapter:
        output, _ = adapter.run_native(lambda: ple(tokens), input_ids=tokens,
            valid_mask=torch.ones_like(tokens, dtype=torch.bool), owner_ids=binding.local_owner_ids,
            mode="query", state=binding.state)
    expected = ple.ple_embedding.table[torch.arange(16) * 4].reshape(1, 1, 2560).clone()
    expected[..., :160] += .3
    torch.testing.assert_close(output, expected, rtol=0, atol=1e-7)
    output.sum().backward()
    assert mask.grad.item() == pytest.approx(160.)
    assert target1.grad is not None and bool(target1.grad.abs().sum() > 0)


def test_empty_missing_padding_queries_and_explicit_detach_are_safe():
    for bank, row in (("native", 0), ("unigram", 0)):
        state = RetrievalState.empty(bank, 4, code_dim=3)
        candidates = state.candidates(torch.tensor([0]), torch.tensor([row]), torch.zeros(1, 4), mask=torch.ones(1))
        assert candidates.available.tolist() == [[True, False, False]]
        assert not candidates.hits.any() and not candidates.values.any()
        gate = V75ReadoutGate(5, 4, code_dim=3)
        output = gate(candidates.values, candidates.codes, torch.ones(1, 4), candidates.hits, candidates.available)
        assert not output.any()
        ids = torch.empty(0, dtype=torch.long)
        candidates = state.candidates(ids, ids, torch.empty(0, 4), mask=torch.empty(0))
        output = gate(candidates.values, candidates.codes, torch.empty(0, 4), candidates.hits, candidates.available)
        assert output.shape == (0, 4)
    state = _write(RetrievalState.empty("unigram", 4, code_dim=3), torch.ones(1, 4, requires_grad=True),
                   torch.ones(1, 3, requires_grad=True))
    assert state.occurrence_values.requires_grad and state.codes.requires_grad
    assert not any(value.requires_grad for value in state.detach().reader_payload().values())


@pytest.mark.parametrize("problem", ["schema", "slots", "unknown", "bank", "width", "missing_tensor", "count", "clock"])
def test_reader_metadata_and_static_fields_reject_mismatch(problem):
    state = _write(RetrievalState.empty("unigram", 4, code_dim=3), torch.ones(1, 4), torch.ones(1, 3))
    metadata = state.metadata()
    payload = {key: value.clone() for key, value in state.reader_payload().items()}
    if problem == "schema":
        metadata["schema"] = "other"
    elif problem == "slots":
        metadata["occurrence_slots"] = True
    elif problem == "unknown":
        metadata["extra"] = 1
    elif problem == "bank":
        metadata["bank"] = "expert"
    elif problem == "width":
        metadata["row_width"] = 5
    elif problem == "missing_tensor":
        del payload["codes"]
    elif problem == "count":
        payload["counts"].zero_()
    else:
        payload["occurrence_block_ids"][0, 1] = 0
    with pytest.raises(ValueError):
        RetrievalState.from_reader_payload(metadata, payload)
    mutated = {key: value.clone() for key, value in state.reader_payload().items()}
    mutated["owner_ids"].add_(1)
    with pytest.raises(ValueError, match="static"):
        state.reader_view(mutated)


@pytest.mark.parametrize("problem", ["wrong_mode", "alpha", "missing_clock", "duplicate_block", "native_zero", "base_on_uni", "nan"])
def test_invalid_updates_fail_without_modifying_original_state(problem):
    bank = "native" if problem == "native_zero" else "unigram"
    state = _write(RetrievalState.empty(bank, 4, code_dim=3), torch.ones(1, 4), torch.ones(1, 3), block=0)
    previous = {key: value.clone() for key, value in state.reader_payload().items()}
    owners, rows = torch.tensor([0]), torch.tensor([1 if bank == "native" else 0])
    values, codes = torch.ones(1, 4), torch.ones(1, 3)
    args = dict(block_indices={0: 1}, mode=COMPLETE_ROW_EMA if bank == "native" else ZERO_BASE_BIAS_CORRECTED_EMA, alpha=.99)
    if problem == "wrong_mode":
        args["mode"] = COMPLETE_ROW_EMA
    elif problem == "alpha":
        args["alpha"] = 1.
    elif problem == "missing_clock":
        args["block_indices"] = {}
    elif problem == "duplicate_block":
        args["block_indices"] = {0: 0}
    elif problem == "native_zero":
        rows.zero_()
    elif problem == "base_on_uni":
        args["base_rows"] = torch.zeros_like(values)
    else:
        values[0, 0] = float("nan")
    with pytest.raises(ValueError):
        state.write_block(owners, rows, values, codes, **args)
    for key, value in previous.items():
        torch.testing.assert_close(state.reader_payload()[key], value, rtol=0, atol=0)
