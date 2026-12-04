"""Independent 8B clean row equations and real two-layer Qwen CPU forwards."""
import math
from pathlib import Path
import sys

import pytest
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from looped_delta_ngram.memory.v4 import KeyFrequency
from test_v6_runtime import tiny_runner, question
from v8_clean_runtime import attach_v8_clean, protocol_contract


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def clean(arm="R", *, recompute=False):
    runner = tiny_runner(arm, recompute=recompute)
    runner.memory.frequencies = KeyFrequency(1, {})
    return attach_v8_clean(runner)


def known_writer(writer):
    with torch.no_grad():
        for layer in (writer.target_head, writer.gate_head, writer.next_token_projection):
            for parameter in layer.parameters():
                parameter.zero_()
        writer.target_head[0].weight[0, 0] = 1.
        writer.target_head[2].weight[0, 0] = 1.
        writer.next_token_projection.weight[0, 0] = 1.
        writer.gate_head[0].weight[0, 0] = 1.
        writer.gate_head[2].weight[0, 0] = 1.


def block(runner, state, text, h, e):
    ids = runner.pilot.ids(text)
    width = runner.memory.config.hidden_size
    source = torch.zeros(len(ids), 4 * width)
    source[:, 0] = torch.tensor(h)
    embeds = torch.zeros(len(ids), width)
    embeds[:, 0] = torch.tensor(e)
    embeds.requires_grad_()
    return runner.memory.write_block(state, ids, embeds, embeds,
                                     feature_quadruples=source.requires_grad_()), embeds


def target(values, cap=3.):
    return cap * torch.tanh(F.silu(torch.tensor(values, dtype=torch.float32)) / cap)


def test_successors_block_averages_scores_history_gradients_and_zero_tail():
    runner = clean()
    try:
        known_writer(runner.writer)
        row = (0, runner.memory.hash_key(("a",)))
        state, first_e = block(runner, runner.empty(), "aaa", [1., 2., 3.], [9., 4., 6.])
        first = state.delta[row]
        torch.testing.assert_close(first[0], target([5, 8, 3]).mean())
        assert state.counts[row] == 1
        torch.testing.assert_close(state.scores[row], F.silu(torch.tensor([1., 2., 3.])).mean())
        second, second_e = block(runner, state, "aa", [1., 2.], [7., -1.])
        third, third_e = block(runner, second, "a", [-2.], [100.])
        expected = (target([5, 8, 3]).mean() + target([0, 2]).mean() + target([-2]).mean()) / 3
        assert third.counts[row] == 3 and state.counts[row] == 1
        torch.testing.assert_close(third.delta[row][0], expected)
        block_scores = [F.silu(torch.tensor(v)).mean() for v in ([1., 2., 3.], [1., 2.], [-2.])]
        torch.testing.assert_close(second.scores[row], sum(block_scores[:2]) / 2)
        torch.testing.assert_close(third.scores[row], sum(block_scores) / 3)
        assert not third.delta[row][1:].count_nonzero()
        first_grad, projection_grad = torch.autograd.grad(third.delta[row][0],
            (first, runner.writer.next_token_projection.weight), retain_graph=True)
        assert first_grad[0] == pytest.approx(1 / 3)
        assert projection_grad.abs().sum() > 0
        third.delta[row].sum().backward()
        assert all(e.grad is None for e in (first_e, second_e, third_e))
        detached = third.detach()
        assert not any(t.requires_grad for group in (detached.delta, detached.scores, detached.masks)
                       for t in group.values())
        continued, _ = block(runner, detached, "a", [.7], [0.])
        torch.testing.assert_close(continued.scores[row], (sum(block_scores) + F.silu(torch.tensor(.7))) / 4)
        assert torch.autograd.grad(continued.scores[row], third.scores[row], allow_unused=True) == (None,)
    finally:
        runner.close()


def test_collision_pruning_and_longest_exact_masked_read():
    runner = clean("X")
    try:
        known_writer(runner.writer)
        mem = runner.memory
        mem.hash_key = lambda key: 0  # All keys in each order share one physical row.
        state, _ = block(runner, runner.empty(), "aaa", [1.] * 3, [0.] * 3)
        new, _ = block(runner, state, "abb", [1., 2., 3.], [0.] * 3)
        assert new.row_keys[(0, 0)] == ("b",) and new.counts[(0, 0)] == 1
        assert new.collision_replacements == 3 and new.collision_dropped_events == 2
        torch.testing.assert_close(new.delta[(0, 0)][0], target([2., 3.]).mean())
        torch.testing.assert_close(new.scores[(0, 0)], F.silu(torch.tensor([2., 3.])).mean())
        assert torch.autograd.grad(new.scores[(0, 0)], state.scores[(0, 0)], allow_unused=True) == (None,)
        query = runner.pilot.ids("abb")
        hits = mem.read_trace(new, query)
        assert [h["order"] for h in hits] == [0, 1, 3]
        new.masks[(2, 0)] = new.masks[(2, 0)].new_tensor(.25)
        torch.testing.assert_close(runner.native(new, query)[-1], .25 * new.delta[(2, 0)])
        assert not runner.native(new, query)[0].count_nonzero()
        mem.budget = 0.
        pruned, _ = block(runner, new, "b", [1.], [0.])
        assert not any((pruned.delta, pruned.counts, pruned.scores, pruned.masks, pruned.row_keys, pruned.row_caps))
        assert pruned.last_budget["weighted_sum"] == 0.
        mem.budget = .25
        reborn, _ = block(runner, pruned, "b", [4.], [0.])
        assert reborn.counts[(0, 0)] == 1
        assert float(reborn.masks[(0, 0)].detach()) == pytest.approx(.5)
        torch.testing.assert_close(reborn.delta[(0, 0)][0], target([4.])[0])
        torch.testing.assert_close(reborn.scores[(0, 0)], F.silu(torch.tensor(4.)))
        assert torch.autograd.grad(reborn.scores[(0, 0)], new.scores[(0, 0)], allow_unused=True) == (None,)
    finally:
        runner.close()


def test_active_budget_read_backpropagates_to_scores_and_raw_rows():
    runner = clean()
    try:
        known_writer(runner.writer)
        runner.memory.budget = .75
        state, _ = block(runner, runner.empty(), "ab", [.5, .6], [.3, .4])
        keys = sorted(state.delta)
        assert all(0 < float(state.masks[k].detach()) < 1 for k in keys)
        assert state.last_budget["weighted_sum"] == pytest.approx(.75, abs=1e-6)
        read = runner.native(state, runner.pilot.ids("a"))[0, 0]
        grads = torch.autograd.grad(read, [state.scores[k] for k in keys], retain_graph=True)
        assert all(grad.abs() > 0 for grad in grads)
        read.backward()
        assert runner.writer.gate_head[-1].weight.grad.abs().sum() > 0
        assert runner.writer.target_head[-1].weight.grad.abs().sum() > 0
    finally:
        runner.close()


def test_query_backpropagates_through_two_block_score_to_first_gate_head_call():
    runner = clean()
    try:
        known_writer(runner.writer)
        runner.memory.budget = .75
        early_logits = []
        with runner.writer.gate_head.register_forward_hook(lambda module, inputs, output: early_logits.append(output)):
            first, _ = block(runner, runner.empty(), "a", [.5], [.3])
        second, _ = block(runner, first, "ab", [.6, .7], [.3, .4])
        ids = runner.pilot.ids("a")
        row = (0, runner.memory.hash_key(("a",)))
        assert second.counts[row] == 2
        assert second.last_budget["bound"] and len(second.masks) == 3
        assert all(0. < m.detach().item() < 1. for m in second.masks.values())
        read = runner.native(second, ids)[0, 0]
        final_score_grad, first_logits_grad = torch.autograd.grad(
            read, (second.scores[row], early_logits[0]), retain_graph=True)
        # Three interior rows with equal frequency and T=1 give dm_a/dz_a=2/3;
        # the first block's one event gets half of this shared score gradient.
        torch.testing.assert_close(final_score_grad, second.delta[row][0].detach() * (2 / 3))
        torch.testing.assert_close(first_logits_grad.squeeze(), final_score_grad / 2)
        early_weight_grad, = torch.autograd.grad(early_logits[0], runner.writer.gate_head[-1].weight,
                                                grad_outputs=first_logits_grad)
        assert early_weight_grad.abs().sum() > 0
    finally:
        runner.close()


@pytest.mark.parametrize("arm", ["R", "X"])
def test_source_prefix_QA_and_raw_score_use_the_same_exact_reader(arm):
    from v7_raw_lm import _score_block
    runner = clean(arm, recompute=True)
    try:
        state = runner.write_world({"id": "world", "blocks": ["A red key."]})
        assert not any(hasattr(state, field) for field in (
            "codes", "weight_sums", "appearance_slots", "pending_appearance_slots"))
        assert not hasattr(runner.writer, "readout_gate")
        memory_calls = runner.memory_encoder_calls
        seen = []
        original = runner.native
        def observed(state, ids, *args, **kwargs):
            seen.append(tuple(ids))
            return original(state, ids, *args, **kwargs)
        runner.native = observed
        body = runner.pilot.ids("A red key.")
        hidden, embeddings = runner.encode(body, state)
        assert seen == [tuple(body)] and runner.memory_encoder_calls == memory_calls + 1
        assert not hidden.requires_grad and not embeddings.requires_grad
        qa = runner.question_loss(state, question())
        encoded = runner.target_encoding(question())
        assert seen[-1] == tuple(encoded["prompt_ids"] + encoded["target_ids"][:-1])
        raw, diagnostics = _score_block(runner, state, body[:2], body[2:],
                                        checkpoint_reader=True, lm_head_chunk_tokens=2)
        assert seen[-1] == tuple(body[:-1]) and diagnostics["target_tokens"] == len(body) - 2
        assert math.isfinite(float(qa.loss_sum.detach())) and math.isfinite(float(raw.detach()))
        (qa.loss_sum + raw).backward()
        assert runner.writer.target_head[2].weight.grad.abs().sum() > 0
        assert runner.writer.next_token_projection.weight.grad.abs().sum() > 0
        assert all(p.grad is None for p in runner.pilot.base.parameters())
        generated = runner.generate_question(state, question()["question"], limit=2)
        assert generated["memory_readonly"] and generated["provided_action_prefix"] == ""
    finally:
        runner.close()


def test_fresh_seed17_identical_across_arms_no_successor_flag():
    r, x = clean("R"), clean("X")
    try:
        assert protocol_contract()["row_dim"] == 4096 and protocol_contract()["writer_width"] == 128
        assert r.memory.initialization_receipt == x.memory.initialization_receipt
        projection = r.writer.next_token_projection
        assert projection.in_features == r.memory.config.hidden_size and projection.bias is None
        assert not projection.weight.count_nonzero()
        with pytest.raises(TypeError):
            attach_v8_clean(r)
        with pytest.raises(ValueError):
            r.set_readout_condition("force_mixed")
    finally:
        r.close()
        x.close()


@pytest.mark.parametrize("native_dtype", [torch.float32, torch.bfloat16])
def test_empty_source_cache_preserves_native_precision_and_bf16_storage(native_dtype):
    runner = clean()
    try:
        runner.pilot.base.to(dtype=native_dtype)
        ids = runner.pilot.ids("A red key.")
        first = runner.encode(ids, runner.empty())
        first_attention = runner.last_attention.clone()
        cached = next(iter(runner.sources.values()))
        assert [tensor.dtype for tensor in cached] == [native_dtype, native_dtype, torch.float32]
        hits = runner.cache_hits
        replay = runner.encode(ids, runner.empty())
        assert runner.cache_hits == hits + 1
        assert all(torch.equal(a, b) for a, b in zip(first, replay))
        assert torch.equal(runner.last_attention, first_attention)
        runner.sources.clear()
        cold = runner.encode(ids, runner.empty())
        assert all(torch.equal(a, b) for a, b in zip(replay, cold))
    finally:
        runner.close()
