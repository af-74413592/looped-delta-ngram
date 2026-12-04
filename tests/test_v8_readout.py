"""CPU checks of all V8 reads, explicit auxiliary returns, and source isolation."""
import os
from pathlib import Path
import sys

import pytest
import torch
from torch.utils.checkpoint import checkpoint

ROOT = Path(os.environ.get("V8_TEST_REPO_ROOT", Path(__file__).resolve().parents[1]))
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "tests")]
from looped_delta_ngram.memory.v4 import KeyFrequency
from v6_rolling_gate_runtime import AppearanceSlot, RollingResidual
from v7_runtime import attach_v7, state_fingerprint
from test_v6_runtime import tiny_runner, question
from test_v7_runtime import add_row
from v8_readout import (V8_MARGIN, V8_MU, PrefixState, V8Residual, attach_v8, causal_prefix_summary,
                        margin_weights, observe_v8_reads, qa_scope)


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def runner(*, checkpointing=False, attach=True):
    value = tiny_runner("R", recompute=checkpointing)
    value.memory.frequencies = KeyFrequency(1, {})
    attach_v7(value, code_dim=4, write_mode="fixed_bias_corrected_ema",
              next_token_feature="first_input_then_output")
    if attach:
        attach_v8(value)
    return value


def populated_state(value):
    """Controlled, valid V7 rows with distinct old/new codes and values."""
    state = value.empty()
    encoded = value.target_encoding(question())
    ids = encoded["prompt_ids"] + encoded["target_ids"]
    generator = torch.Generator().manual_seed(918)
    for key in sorted({event[3] for event in value.memory.events_for(ids)}):
        row = add_row(value, state, key, score=torch.tensor(1.), value=.07)
        code = torch.randn(4, generator=generator)
        old = torch.randn(4, generator=generator)
        new = torch.randn(4, generator=generator)
        state.codes[row] = code
        state.appearance_slots[row] = (
            AppearanceSlot(0, state.delta[row].clone() * .5, old),
            AppearanceSlot(1, state.delta[row].clone() * 1.5, new))
    return state


def serial_prefix_reference(normalized_hidden, attention, prefix=None):
    """The original deployed token loop, retained only as a CPU test oracle."""
    x, a = normalized_hidden.float(), attention.float()
    if prefix is None:
        prefix = PrefixState(x.new_tensor(-torch.inf), x.new_zeros(()), x.new_zeros(x.shape[1]), 0)
    maximum, total, weighted, count = prefix.maximum, prefix.normalizer, prefix.weighted_sum, prefix.count
    outputs = []
    for value, score in zip(x.unbind(0), (x * a).sum(-1).unbind(0)):
        if count == 0:
            maximum, total, weighted = score, score.new_ones(()), value
        else:
            next_maximum = torch.maximum(maximum, score)
            old_scale, new_scale = torch.exp(maximum - next_maximum), torch.exp(score - next_maximum)
            total = old_scale * total + new_scale
            weighted = old_scale * weighted + new_scale * value
            maximum = next_maximum
        count += 1
        outputs.append(weighted / total)
    result = torch.stack(outputs) if outputs else x.new_empty(x.shape)
    return result, PrefixState(maximum, total, weighted, count)


def test_attachment_preserves_parameters_rng_state_and_uses_v8_direct_forward():
    value = runner(attach=False)
    try:
        parameters = dict(value.writer.named_parameters())
        state_before = {k: v.detach().clone() for k, v in value.writer.state_dict().items()}
        gate = value.writer.readout_gate
        values, codes, hidden = torch.randn(5, 3, 16), torch.randn(5, 3, 4), torch.randn(5, 16)
        available, hits = torch.ones(5, 3, dtype=torch.bool), torch.ones(5, dtype=torch.bool)
        rng = torch.get_rng_state().clone()
        receipt = attach_v8(value)
        assert torch.equal(rng, torch.get_rng_state())
        assert value.writer.readout_gate is gate
        for name, parameter in parameters.items():
            assert dict(value.writer.named_parameters())[name] is parameter
            assert torch.equal(value.writer.state_dict()[name], state_before[name])
        assert receipt["receipt"]["new_parameter_count"] == 16 * 4 + 16 + 2 * 4
        assert len(receipt["new_parameters"]) == 4
        assert all(torch.count_nonzero(p) == 0 for p in receipt["new_parameters"])
        actual = gate(values, codes, hidden, hits, available, record_stats=False)
        expected = gate.read_forward(values, codes, hidden, hits, available, record_stats=False)[0]
        assert torch.equal(expected, actual)
        assert receipt["receipt"]["qa_only"] is False
        assert receipt["receipt"]["read_scope"] == "all non-source reads"
        with pytest.raises(RuntimeError, match="legacy route"):
            gate.route(codes, hidden, available)
        with pytest.raises(RuntimeError, match="legacy read gamma"):
            gate.openings(codes[:, 0], hidden)
        with pytest.raises(TypeError, match="restored"):
            attach_v8(value)
    finally:
        value.close()


def test_zero_additions_preserve_old_query_and_content_cosines_exactly():
    value = runner()
    try:
        gate = value.writer.readout_gate
        hidden, codes, values = torch.randn(19, 16), torch.randn(19, 3, 4), torch.randn(19, 3, 16)
        q = gate.query_projection(gate.normalize(hidden).to(gate.query_projection.weight.dtype))
        old = (gate.normalize(codes) * gate.normalize(q)[:, None, :]).sum(-1).clamp(-1., 1.)
        result, aux, prefix, diagnostic = gate.qa_forward(values, codes, hidden,
            torch.ones(19, dtype=torch.bool), torch.ones(19, 3, dtype=torch.bool), record_stats=False)
        assert torch.equal(diagnostic["q"], q)
        assert torch.equal(diagnostic["u"], old[:, 1:])
        assert torch.equal(diagnostic["s"], old[:, 1:])
        selected = diagnostic["selected"]
        assert torch.equal(result, values[torch.arange(19), selected])
        assert prefix.count == 19 and aux.requires_grad
    finally:
        value.close()


def test_margin_boundaries_missing_hits_and_single_write_rows():
    deltas = torch.tensor([-.2, -.1, -.099, 0., .099, .1, .2, .7, -.7])
    scores = torch.stack((torch.zeros_like(deltas), deltas), -1).requires_grad_()
    available = torch.ones(9, 3, dtype=torch.bool)
    available[-1, 1:] = False
    hits = torch.ones(9, dtype=torch.bool)
    hits[-2] = False
    weights, selected, _, two, attraction, _ = margin_weights(scores, hits, available)
    assert selected.tolist() == [1, 1, 0, 0, 0, 2, 2, 0, 0]
    assert torch.equal(weights, torch.nn.functional.one_hot(selected, 3).float())
    assert two.sum() == 7
    torch.testing.assert_close(attraction, V8_MU / 2 * deltas[:7].square().sum())
    attraction.backward()
    assert torch.count_nonzero(scores.grad[-2:]) == 0
    available[0, 2] = False
    with pytest.raises(ValueError, match="both public"):
        margin_weights(scores, hits, available)


def test_window_uses_position_weights_excludes_nonhits_and_survives_update_resets():
    value = runner()
    try:
        gate = value.writer.readout_gate
        with torch.no_grad():
            gate.query_projection.weight.zero_()
            gate.query_projection.weight[0, 0] = 1.

        def read(deltas, hits, available, *, record_stats=True):
            d = torch.tensor(deltas)
            hidden = torch.zeros(len(d), 16)
            hidden[:, 0] = 1.
            codes = torch.zeros(len(d), 3, 4)
            codes[:, 0, 0] = 1.
            codes[:, 1, 1] = 1.
            codes[:, 2, 0] = d
            codes[:, 2, 1] = (1 - d.square()).sqrt()
            return gate.read_forward(torch.ones(len(d), 3, 16), codes, hidden,
                torch.tensor(hits), torch.tensor(available), record_stats=record_stats)

        empty = gate.window_diagnostics()
        assert empty['eligible_two_slot_read_positions'] == 0
        assert empty['mixed_fraction'] is None and empty['mean_abs_delta'] is None
        read([0., .2, -.2], [True] * 3, [[True] * 3] * 3)
        gate.reset_stats()  # The production QA updater does this every update.
        read([.05, .8, .9], [True, False, True],
             [[True] * 3, [True] * 3, [True, False, False]])
        read([.8], [True], [[True] * 3], record_stats=False)
        result = gate.window_diagnostics()
        assert result['eligible_two_slot_read_positions'] == 4
        assert result['mixed_selected_two_slot_read_positions'] == 2
        assert result['abs_delta_sum'] == pytest.approx(.45)
        assert result['mixed_fraction'] == .5
        assert result['mean_abs_delta'] == pytest.approx(.45 / 4)
        assert not gate._v8_window_totals.requires_grad
        assert not any('window' in name for name in gate.state_dict())
        assert gate.window_diagnostics(reset=True) == result
        assert gate.window_diagnostics() == empty
        with pytest.raises(TypeError, match='bool'):
            gate.window_diagnostics(reset=1)
    finally:
        value.close()


@pytest.mark.parametrize('inner_checkpointing', [False, True])
@pytest.mark.parametrize('outer_checkpointing', [False, True])
def test_window_counts_once_through_nested_checkpoint_replay(inner_checkpointing, outer_checkpointing):
    value = runner(checkpointing=inner_checkpointing)
    try:
        state, ids = populated_state(value), value.pilot.ids('A red key.')
        gate = value.writer.readout_gate
        # Encoding reads mask*M and must never enter the diagnostic denominator.
        value.encode(ids, state)
        assert gate.window_diagnostics()['eligible_two_slot_read_positions'] == 0
        residual = value.native(state, ids)
        expected = int((residual.hits & residual.available[:, 1] & residual.available[:, 2]).sum())
        calls = 0

        def read():
            nonlocal calls
            first = calls == 0
            calls += 1
            hidden, _, aux, _ = value.pilot.run_read_base(value.pilot.embeddings(ids), residual,
                                                         record_stats=first)
            return hidden.square().sum(), aux

        hidden_loss, aux = (checkpoint(read, use_reentrant=False, preserve_rng_state=True)
                            if outer_checkpointing else read())
        before = gate.window_diagnostics()
        assert before['eligible_two_slot_read_positions'] == expected > 0
        (hidden_loss + aux).backward()
        assert gate.window_diagnostics() == before
        assert gate.context_projection.weight.grad is not None
        assert torch.isfinite(gate.context_projection.weight.grad).all()
        if outer_checkpointing:
            assert calls > 1
    finally:
        value.close()


def test_parameter_norms_are_current_post_optimizer_snapshots():
    value = runner()
    try:
        gate = value.writer.readout_gate
        initial = gate.parameter_norms()
        assert initial == {'wp_frobenius_norm': 0., 'e_old_l2_norm': 0., 'e_new_l2_norm': 0.}
        optimizer = torch.optim.SGD([gate.context_projection.weight, gate.e_old, gate.e_new], lr=.1)
        (gate.context_projection.weight.sum() + gate.e_old.sum() + 2 * gate.e_new.sum()).backward()
        optimizer.step()
        grads = [parameter.grad.detach().clone() for parameter in
                 (gate.context_projection.weight, gate.e_old, gate.e_new)]
        updated = gate.parameter_norms()
        assert updated['wp_frobenius_norm'] == pytest.approx(.8)
        assert updated['e_old_l2_norm'] == pytest.approx(.2)
        assert updated['e_new_l2_norm'] == pytest.approx(.4)
        for parameter, grad in zip((gate.context_projection.weight, gate.e_old, gate.e_new), grads):
            assert torch.equal(parameter.grad, grad)
    finally:
        value.close()


def test_straight_through_gradient_detaches_only_mixed_mass():
    scores = torch.tensor([[.08, .25]], requires_grad=True)
    w, _, delta, _, aux, _ = margin_weights(scores, torch.tensor([True]),
                                            torch.ones(1, 3, dtype=torch.bool))
    values = torch.tensor([[9., -2., 5.]])
    loss = (w * values).sum() + aux
    gradient, = torch.autograd.grad(loss, scores)
    d = delta.detach()[0]
    p0 = torch.exp(torch.tensor(V8_MARGIN / 2)) / (torch.exp(torch.tensor(V8_MARGIN / 2)) + 2 * torch.cosh(d / 2))
    expected = (1 - p0) * torch.sigmoid(d) * torch.sigmoid(-d) * 7 + V8_MU * d
    torch.testing.assert_close(gradient, torch.stack((-expected, expected))[None])
    assert torch.equal(gradient.sum(-1), torch.zeros(1))
    # A loss placed only on the mixed component cannot escape mixed via p0.
    mixed_scores = scores.detach().clone().requires_grad_()
    mixed, *_ = margin_weights(mixed_scores, torch.tensor([True]), torch.ones(1, 3, dtype=torch.bool))
    mixed_gradient, = torch.autograd.grad(mixed[:, 0].sum(), mixed_scores)
    assert torch.count_nonzero(mixed_gradient) == 0


@pytest.mark.parametrize("magnitude", [0., 2., 10000.])
def test_stable_prefix_matches_explicit_causal_attention_and_incremental(magnitude):
    generator = torch.Generator().manual_seed(37)
    hidden = torch.randn(23, 16, generator=generator)
    hidden = hidden / hidden.norm(dim=-1, keepdim=True)
    attention = (torch.randn(16, generator=generator) * magnitude).requires_grad_()
    full, state = causal_prefix_summary(hidden, attention)
    expected = torch.stack([((hidden[:i+1] @ attention).softmax(0)[:, None] * hidden[:i+1]).sum(0)
                            for i in range(len(hidden))])
    torch.testing.assert_close(full, expected, atol=2e-6, rtol=2e-5)
    pieces, prefix = [], None
    for start, end in [(0, 5), (5, 6), (6, 17), (17, 23)]:
        part, prefix = causal_prefix_summary(hidden[start:end], attention, prefix)
        pieces.append(part)
    # Tree reduction and chunked reduction use different FP32 addition orders.
    torch.testing.assert_close(full, torch.cat(pieces), atol=2e-6, rtol=2e-5)
    assert state.count == prefix.count == len(hidden)
    assert torch.isfinite(state.normalizer) and state.normalizer >= 1
    assert all(t.dtype == torch.float32 for t in (state.maximum, state.normalizer, state.weighted_sum))
    g1, = torch.autograd.grad(full.square().sum(), attention, retain_graph=True)
    g2, = torch.autograd.grad(expected.square().sum(), attention)
    torch.testing.assert_close(g1, g2, atol=3e-6, rtol=3e-4)


@pytest.mark.parametrize('length', [0, 1, 2, 3, 5, 7, 9, 63, 65, 639])
@pytest.mark.parametrize('magnitude', [0., 2., 10000., 1e20])
def test_parallel_scan_matches_original_serial_and_owns_only_final_cache(length, magnitude):
    generator = torch.Generator().manual_seed(742)
    hidden = torch.randn(length, 16, generator=generator)
    hidden = torch.nn.functional.normalize(hidden, dim=-1)
    attention = torch.randn(16, generator=generator) * magnitude
    with torch.no_grad():
        actual, state = causal_prefix_summary(hidden, attention)
        expected, reference_state = serial_prefix_reference(hidden, attention)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    assert state.count == length
    for actual_value, expected_value in zip((state.maximum, state.normalizer, state.weighted_sum),
                                           (reference_state.maximum, reference_state.normalizer, reference_state.weighted_sum)):
        assert actual_value.dtype == torch.float32
        torch.testing.assert_close(actual_value, expected_value, atol=3e-6, rtol=3e-5)
    assert state.maximum.untyped_storage().nbytes() == 4
    assert state.normalizer.untyped_storage().nbytes() == 4
    assert state.weighted_sum.untyped_storage().nbytes() == 16 * 4


@pytest.mark.parametrize('length', [1, 2, 3, 7, 16, 65])
@pytest.mark.parametrize('magnitude', [0., 2., 10000., 1e20])
@pytest.mark.parametrize('with_prefix', [False, True])
def test_parallel_scan_matches_serial_hidden_attention_and_prior_gradients(length, magnitude, with_prefix):
    generator = torch.Generator().manual_seed(489)
    original_hidden = torch.nn.functional.normalize(torch.randn(length, 8, generator=generator), dim=-1)
    original_attention = torch.randn(8, generator=generator) * magnitude
    upstream = torch.randn(length, 8, generator=generator)

    def inputs():
        hidden = original_hidden.clone().requires_grad_()
        attention = original_attention.clone().requires_grad_()
        if with_prefix:
            prefix = PrefixState(torch.tensor(.7, requires_grad=True),
                torch.tensor(1.3, requires_grad=True), torch.full((8,), .1, requires_grad=True), 3)
            variables = (hidden, attention, prefix.maximum, prefix.normalizer, prefix.weighted_sum)
        else:
            prefix, variables = None, (hidden, attention)
        return hidden, attention, prefix, variables

    left_hidden, left_attention, left_prefix, left_variables = inputs()
    right_hidden, right_attention, right_prefix, right_variables = inputs()
    left, _ = causal_prefix_summary(left_hidden, left_attention, left_prefix)
    right, _ = serial_prefix_reference(right_hidden, right_attention, right_prefix)
    torch.testing.assert_close(left, right, atol=2e-6, rtol=2e-5)
    left_gradients = torch.autograd.grad((left * upstream).sum(), left_variables, allow_unused=True)
    right_gradients = torch.autograd.grad((right * upstream).sum(), right_variables, allow_unused=True)
    for actual, expected in zip(left_gradients, right_gradients):
        if expected is None:
            assert actual is None or torch.count_nonzero(actual) == 0
        elif actual is None:
            assert torch.count_nonzero(expected) == 0
        else:
            assert torch.isfinite(actual).all()
            torch.testing.assert_close(actual, expected, atol=3e-6, rtol=3e-4)


@pytest.mark.parametrize('magnitude', [10000., 1e20, 1e30])
def test_extreme_later_scores_do_not_underflow_early_causal_prefixes(magnitude):
    hidden = torch.tensor([[-1., 0., 0.], [-.5, .8660254, 0.], [0., 1., 0.],
                           [.5, 0., .8660254], [1., 0., 0.]])
    attention = torch.tensor([magnitude, 0., 0.])
    actual, state = causal_prefix_summary(hidden, attention)
    scores = (hidden * attention).sum(-1).double()
    expected = torch.stack([(scores[:i+1].softmax(0)[:, None] * hidden[:i+1].double()).sum(0)
                            for i in range(len(hidden))]).float()
    assert torch.isfinite(actual).all() and torch.isfinite(state.normalizer)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    assert torch.equal(actual[0], hidden[0])


def test_empty_prefix_and_single_token_decode_keep_original_behavior():
    hidden = torch.nn.functional.normalize(torch.randn(9, 7), dim=-1)
    attention = torch.randn(7) * 2
    _, prefix = causal_prefix_summary(hidden[:5], attention)
    empty, unchanged = causal_prefix_summary(hidden[:0], attention, prefix)
    assert empty.shape == (0, 7) and unchanged is prefix
    actual, next_prefix = causal_prefix_summary(hidden[5:6], attention, prefix)
    expected, reference_prefix = serial_prefix_reference(hidden[5:6], attention, prefix)
    assert torch.equal(actual, expected)
    for name in ('maximum', 'normalizer', 'weighted_sum'):
        assert torch.equal(getattr(next_prefix, name), getattr(reference_prefix, name))
    assert next_prefix.count == prefix.count + 1
    # Empty chunks do not reset the saved history, and a non-power-of-two
    # continuation sees exactly the same earlier tokens.
    suffix, continued = causal_prefix_summary(hidden[6:], attention, next_prefix)
    reference_suffix, _ = serial_prefix_reference(hidden[6:], attention, reference_prefix)
    torch.testing.assert_close(suffix, reference_suffix, atol=2e-6, rtol=2e-5)
    assert continued.count == len(hidden)
    with pytest.raises(ValueError, match='positions'):
        causal_prefix_summary(hidden[None], attention)


def test_age_terms_are_content_gated_bounded_and_learnable():
    value = runner()
    try:
        gate = value.writer.readout_gate
        with torch.no_grad():
            gate.context_projection.weight.normal_(std=.04)
            gate.e_old.fill_(100.)
            gate.e_new.fill_(-100.)
        hidden = torch.randn(13, 16)
        codes, values = torch.randn(13, 3, 4), torch.randn(13, 3, 16)
        _, aux, _, info = gate.qa_forward(values, codes, hidden,
            torch.ones(13, dtype=torch.bool), torch.ones(13, 3, dtype=torch.bool), record_stats=False)
        assert torch.equal(info["s"][info["u"] <= 0], info["u"][info["u"] <= 0])
        assert info["s"].min() >= -1 and info["s"].max() <= 2
        aux.backward()
        assert gate.context_attention.grad is not None and torch.isfinite(gate.context_attention.grad).all()
        assert gate.e_old.grad is not None and gate.e_new.grad is not None
    finally:
        value.close()


def test_only_source_encoding_stays_legacy_all_other_reads_use_v8():
    left, right = runner(attach=False), runner()
    try:
        state_left, state_right = populated_state(left), populated_state(right)
        ids = left.pilot.ids("A red key.")
        with torch.no_grad():
            gate = right.writer.readout_gate
            gate.context_projection.weight.normal_(std=.3)
            gate.context_attention.normal_(std=2.)
            gate.e_old.fill_(.4)
            gate.e_new.fill_(-.4)
            gate.bias_mixed.fill_(100.)
            gate.bias_occurrence.fill_(-100.)
            gate.rho_a.fill_(-100.)
            gate.tau.fill_(100.)
            h_left, _ = left.encode(ids, state_left)
            with qa_scope(right):
                h_right, _ = right.encode(ids, state_right)
                assert right._v8_qa_context.prefix is None
            assert torch.equal(h_left, h_right)
            no_scope_source, _ = right.encode(ids, state_right)
            assert torch.equal(h_left, no_scope_source)
            b = right.native(state_right, ids)
            assert isinstance(b, V8Residual) and b.context is None
            generic, _ = right.pilot.run_base(right.pilot.embeddings(ids), residual=b)
            explicit, _, _, _ = right.pilot.run_read_base(right.pilot.embeddings(ids), b)
            assert torch.equal(generic, explicit)
            direct_memory = right.memory.gated_read(state_right, ids)
            assert type(direct_memory) is RollingResidual
            direct, _ = right.pilot.run_base(right.pilot.embeddings(ids), residual=direct_memory)
            assert torch.equal(direct, explicit)
            with qa_scope(right):
                assert isinstance(right.native(state_right, ids), V8Residual)
            assert right._v8_qa_context is None
    finally:
        left.close()
        right.close()


@pytest.mark.parametrize("checkpointing", [False, True])
def test_generic_read_returns_aux_and_record_stats_can_be_disabled(checkpointing):
    value = runner(checkpointing=checkpointing)
    try:
        state, ids = populated_state(value), value.pilot.ids("A red key.")
        records = []
        gate = value.writer.readout_gate
        gate.reset_stats()
        with observe_v8_reads(value, records.append):
            residual = value.native(state, ids)
            hidden, _, aux, prefix = value.pilot.run_read_base(value.pilot.embeddings(ids), residual)
            assert aux.requires_grad and float(aux.detach()) > 0
            if not checkpointing:
                assert prefix.count == len(ids)
            matched = gate.stats()["matched_read_positions"]
            quiet_hidden, _, quiet_aux, _ = value.pilot.run_read_base(
                value.pilot.embeddings(ids), residual, record_stats=False)
            torch.testing.assert_close(hidden, quiet_hidden, rtol=0, atol=0)
            torch.testing.assert_close(aux, quiet_aux, rtol=0, atol=0)
            assert gate.stats()["matched_read_positions"] == matched
            quiet_aux.backward()
            assert gate.stats()["matched_read_positions"] == matched
            assert len(records) == 1
        assert value._v8_qa_context is None
        assert gate.context_projection.weight.grad is not None
        assert torch.count_nonzero(gate.context_projection.weight.grad) > 0
        assert not list(value.pilot.base.model.layers[1]._forward_pre_hooks)
    finally:
        value.close()


def test_obsolete_bias_and_gamma_never_affect_any_read_or_receive_gradients():
    value = runner()
    try:
        gate = value.writer.readout_gate
        state, ids = populated_state(value), value.pilot.ids("A red key.")
        hidden, codes, values = torch.randn(7, 16), torch.randn(7, 3, 4), torch.randn(7, 3, 16)
        hits, available = torch.ones(7, dtype=torch.bool), torch.ones(7, 3, dtype=torch.bool)
        with torch.no_grad():
            direct_before = gate(values, codes, hidden, hits, available, record_stats=False)
            base_before, _ = value.pilot.run_base(value.pilot.embeddings(ids), residual=value.native(state, ids))
            qa_before = value.question_loss(state, question()).loss_sum
            for index, name in enumerate(("bias_mixed", "bias_occurrence", "rho_a", "tau")):
                getattr(gate, name).fill_(100. if index % 2 else -100.)
            direct_after = gate(values, codes, hidden, hits, available, record_stats=False)
            base_after, _ = value.pilot.run_base(value.pilot.embeddings(ids), residual=value.native(state, ids))
            qa_after = value.question_loss(state, question()).loss_sum
        assert torch.equal(direct_before, direct_after)
        assert torch.equal(base_before, base_after)
        assert torch.equal(qa_before, qa_after)
        output, aux, _, _ = gate.read_forward(values, codes, hidden, hits, available)
        _, _, generic_aux, _ = value.pilot.run_read_base(value.pilot.embeddings(ids), value.native(state, ids))
        (output.square().sum() + aux + generic_aux + value.question_loss(state, question()).loss_sum).backward()
        for name in ("bias_mixed", "bias_occurrence", "rho_a", "tau"):
            parameter = getattr(gate, name)
            assert parameter.requires_grad and parameter.grad is None, name
        assert torch.count_nonzero(gate.context_projection.weight.grad) > 0
    finally:
        value.close()


def test_full_qa_prefill_and_incremental_decode_agree_and_scopes_reset():
    value = runner()
    try:
        with torch.no_grad():
            gate = value.writer.readout_gate
            gate.context_projection.weight.normal_(std=.05)
            gate.context_attention.normal_(std=3.)
            gate.e_old.normal_(std=.2)
            gate.e_new.normal_(std=.2)
        state = populated_state(value)
        ids = value.pilot.ids("A red key.")
        recorded = []
        with torch.no_grad(), observe_v8_reads(value, recorded.append):
            with qa_scope(value) as full_context:
                full, _ = value.pilot.run_base(value.pilot.embeddings(ids), residual=value.native(state, ids))
                assert full_context.prefix.count == len(ids)
            with qa_scope(value) as incremental:
                first, cache = value.pilot.run_base(value.pilot.embeddings(ids[:4]), residual=value.native(state, ids[:4]))
                outputs = [first]
                for i in range(4, len(ids)):
                    hidden, cache = value.pilot.run_base(value.pilot.embeddings(ids[i:i+1]), cache,
                        residual=value.native(state, ids[:i+1], start=i))
                    outputs.append(hidden)
                assert incremental.prefix.count == len(ids)
            torch.testing.assert_close(full, torch.cat(outputs), atol=2e-6, rtol=2e-5)
            with qa_scope(value) as again:
                repeat, _ = value.pilot.run_base(value.pilot.embeddings(ids), residual=value.native(state, ids))
                assert again.prefix.count == len(ids)
            assert torch.equal(full, repeat)
        assert value._v8_qa_context is None and value.v8_read_observer is None
        assert recorded[0]["position"].tolist() == list(range(len(ids)))
        assert all(not record["s"].requires_grad for record in recorded)
    finally:
        value.close()


def test_actual_question_loss_checkpoint_gradient_and_observation_parity():
    direct, replay = runner(), runner(checkpointing=True)
    try:
        with torch.no_grad():
            direct.writer.readout_gate.context_projection.weight.normal_(std=.03)
            direct.writer.readout_gate.context_attention.normal_(std=.2)
            direct.writer.readout_gate.e_old.normal_(std=.1)
            direct.writer.readout_gate.e_new.normal_(std=.1)
        replay.writer.load_state_dict(direct.writer.state_dict(), strict=True)
        state1, state2 = populated_state(direct), populated_state(replay)
        seen1, seen2 = [], []
        with observe_v8_reads(direct, seen1.append):
            loss1 = direct.question_loss(state1, question())
        with observe_v8_reads(replay, seen2.append):
            loss2 = replay.question_loss(state2, question())
        assert loss1.format_diagnostics["two_slot_reads"] > 0
        assert loss1.format_diagnostics["aux_loss_sum"] > 0
        assert loss1.target_tokens == loss2.target_tokens
        torch.testing.assert_close(loss1.loss_sum, loss1.full_loss_sum + loss1.format_diagnostics["aux_loss_sum"])
        torch.testing.assert_close(loss1.loss_sum, loss2.loss_sum, atol=1e-6, rtol=1e-6)
        loss1.loss_sum.backward()
        loss2.loss_sum.backward()
        for (name1, p1), (name2, p2) in zip(direct.writer.named_parameters(), replay.writer.named_parameters()):
            assert name1 == name2
            assert (p1.grad is None) == (p2.grad is None), name1
            if p1.grad is not None:
                torch.testing.assert_close(p1.grad, p2.grad, atol=2e-6, rtol=2e-5, msg=name1)
        assert len(seen1) == len(seen2) == 1
        assert direct._v8_qa_context is None and replay._v8_qa_context is None
        assert all(p.grad is None for p in direct.pilot.base.parameters())
        assert all(p.grad is None for p in replay.pilot.base.parameters())
        assert not list(replay.pilot.base.model.layers[1]._forward_pre_hooks)
        assert not hasattr(replay.writer.readout_gate, "aux_loss_sum")
    finally:
        direct.close()
        replay.close()


def test_zero_wp_keeps_first_attention_gradient_zero_but_context_projection_learns():
    value = runner()
    try:
        loss = value.question_loss(populated_state(value), question())
        loss.loss_sum.backward()
        gate = value.writer.readout_gate
        assert torch.count_nonzero(gate.context_attention.grad) == 0
        assert torch.count_nonzero(gate.context_projection.weight.grad) > 0
        assert gate.query_projection.weight.grad is not None
        assert torch.count_nonzero(gate.query_projection.weight.grad) > 0
    finally:
        value.close()


def test_real_v75_source_write_graph_reaches_value_and_code_parameters():
    value = runner(checkpointing=True)
    try:
        blocks = [value.pilot.ids("A red key."), value.pilot.ids("A blue key.")]
        state = value.write_blocks(blocks)
        assert any(len(slots) == 2 for slots in state.appearance_slots.values())
        before = state_fingerprint(state)
        loss = value.question_loss(state, question())
        assert loss.format_diagnostics["two_slot_reads"] > 0
        loss.loss_sum.backward()
        for parameter in (value.writer.target_head[-1].weight,
                          value.writer.readout_gate.code_projection.weight,
                          value.writer.readout_gate.query_projection.weight):
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
            assert torch.count_nonzero(parameter.grad) > 0
        assert state_fingerprint(state) == before
        assert all(p.grad is None for p in value.pilot.base.parameters())
    finally:
        value.close()


def test_generation_runs_real_qa_path_keeps_state_and_uses_compact_default():
    value = runner()
    try:
        state = populated_state(value)
        before = state_fingerprint(state)
        records = []
        with observe_v8_reads(value, records.append):
            generated = value.generate_question(state, question()["question"], limit=3)
        assert generated["memory_readonly"] and generated["provided_action_prefix"] == ""
        assert generated["vocabulary_mask"] is False
        assert "read_trace" not in generated
        assert generated["read_positions"] == generated["prompt_tokens"] + generated["generated_tokens"]
        assert len(records) == 1 + generated["generated_tokens"]
        assert state_fingerprint(state) == before
        assert value._v8_qa_context is None
        with pytest.raises(ValueError, match="positive"):
            value.generate_question(state, "A?", limit=0)
    finally:
        value.close()
