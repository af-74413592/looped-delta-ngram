"""Batch objective parity, graph lifetime and optimizer no-op audits."""
from copy import deepcopy
import weakref
from unittest.mock import patch

import pytest
import torch

from looped_delta_ngram.qwen8b.bucket_delta.data import resolve_episodes, resolve_questions
from looped_delta_ngram.qwen8b.bucket_delta.training import train_update
from test_bucket_runner import tiny_runner


def mixed_batch():
    return {"id": "two-memory-common-absent", "split": "train", "kind": "qa", "loss_weight": .7,
        "questions": [
            {"id": "m1", "source_blocks": ["aba", "cab"], "question": {
                "question": "a?", "answer": "b", "needs_recall": True, "recall": ["aba", "cab"]}},
            {"id": "m2", "source_blocks": ["cab", "aba"], "question": {
                "question": "b?", "answer": "c", "needs_recall": True, "recall": ["cab"]}},
            {"id": "c", "source_blocks": ["aba"], "question": {
                "question": "c?", "answer": "a", "needs_recall": False}},
            {"id": "a", "source_blocks": [], "question": {
                "question": "missing?", "answer": "unknown", "needs_recall": False}},
        ]}


@pytest.mark.parametrize("checkpoint_reader", [False, True])
def test_four_question_sequential_backward_matches_joint_token_objective(checkpoint_reader):
    actual = tiny_runner(checkpoint_reader=checkpoint_reader)
    reference = deepcopy(actual)
    record = mixed_batch()
    actual_optimizer = torch.optim.SGD(actual.memory.parameters(), lr=.03)
    expected_optimizer = torch.optim.SGD(reference.memory.parameters(), lr=.03)

    # Deliberately retain all four tiny graphs in this independent reference.
    # The production path must obtain these gradients without retaining them.
    losses = [reference.qa_loss(example) for example in resolve_questions(record)]
    count = sum(result.target_tokens for result in losses)
    assert len({result.target_tokens for result in losses}) > 1
    joint = sum(result.loss_sum for result in losses) / count * record["loss_weight"]
    expected_optimizer.zero_grad(set_to_none=True)
    joint.backward()
    norm = torch.nn.utils.clip_grad_norm_(reference.memory.parameters(), 100.)
    expected_optimizer.step()

    with patch.object(actual_optimizer, "step", wraps=actual_optimizer.step) as step:
        measured = train_update(actual, actual_optimizer, record, gradient_clip=100.)
    assert step.call_count == 1
    assert measured["question_exposures"] == 4 and measured["target_tokens"] == count
    assert measured["objective"] == pytest.approx(float(joint.detach()), rel=2e-6)
    assert measured["gradient_norm"] == pytest.approx(float(norm), rel=3e-6)
    assert [row["id"] for row in measured["questions"]] == ["m1", "m2", "c", "a"]
    for (name, parameter), (_, expected) in zip(actual.memory.named_parameters(), reference.memory.named_parameters()):
        assert (parameter.grad is None) == (expected.grad is None), name
        if parameter.grad is not None:
            torch.testing.assert_close(parameter.grad, expected.grad, atol=3e-7, rtol=3e-5)
        torch.testing.assert_close(parameter, expected, atol=3e-7, rtol=3e-6)


@pytest.mark.parametrize("checkpoint_reader", [False, True])
def test_question_graphs_are_released_before_next_forward_without_gc(checkpoint_reader):
    runner = tiny_runner(checkpoint_reader=checkpoint_reader)
    optimizer = torch.optim.SGD(runner.memory.parameters(), lr=.03)
    previous = []
    count = 0
    actual_loss = runner.loss

    def observe(example):
        nonlocal count
        # Do not call gc.collect(): a GC-dependent release is too late for a
        # four-long-world GPU update. Only detached scalar logs may remain.
        assert all(reference() is None for reference in previous)
        result = actual_loss(example)
        previous[:] = [weakref.ref(result), weakref.ref(result.state), weakref.ref(result.loss_sum)]
        previous.extend(weakref.ref(row.matrix) for row in result.state.rows.values())
        count += 1
        return result

    with patch.object(runner, "loss", side_effect=observe):
        train_update(runner, optimizer, mixed_batch())
    assert count == 4
    assert all(reference() is None for reference in previous)


def test_zero_gradient_batch_preserves_weights_and_existing_adamw_momentum():
    runner = tiny_runner()
    optimizer = torch.optim.AdamW(runner.memory.parameters(), lr=.003, weight_decay=.1)
    warmed = train_update(runner, optimizer, mixed_batch())
    assert warmed["optimizer_step_applied"]
    weights = {key: value.clone() for key, value in runner.memory.state_dict().items()}
    momentum = deepcopy(optimizer.state_dict())
    zero = {"id": "zero", "kind": "qa", "split": "train", "source_blocks": [],
            "question": {"question": "absent?", "answer": "unknown", "needs_recall": False}}
    with patch.object(optimizer, "step", wraps=optimizer.step) as step:
        measured = train_update(runner, optimizer, zero)
    assert step.call_count == 0
    assert measured["gradient_norm"] == 0 and not measured["optimizer_step_applied"]
    assert measured["skipped_no_gradient"] and measured["target_tokens"] > 0
    for name, value in runner.memory.state_dict().items():
        torch.testing.assert_close(value, weights[name], atol=0, rtol=0)
    after = optimizer.state_dict()
    assert after["param_groups"] == momentum["param_groups"]
    assert after["state"].keys() == momentum["state"].keys()
    for identifier, values in momentum["state"].items():
        for name, value in values.items():
            if torch.is_tensor(value):
                torch.testing.assert_close(after["state"][identifier][name], value, atol=0, rtol=0)
            else:
                assert after["state"][identifier][name] == value


def test_empty_no_grad_reads_skip_neural_reader_and_preserve_native_capture():
    runner = tiny_runner()
    state = runner.memory.empty()
    with torch.no_grad():
        native = runner.backbone([97, 98, 99], capture_attention=True)
        with patch.object(runner.memory, "read", side_effect=AssertionError("empty no-grad read must bypass MLP")):
            actual, read = runner._forward(state, [97, 98, 99], capture_attention=True)
        torch.testing.assert_close(actual.hidden, native.hidden, atol=0, rtol=0)
        torch.testing.assert_close(actual.attention_sum, native.attention_sum, atol=0, rtol=0)
        assert read.residual.count_nonzero() == 0 and not read.hits.any()
    # Bypass is restricted to no_grad. A grad-enabled read still builds its
    # normal graph, even when this example contributes exactly zero gradient.
    with patch.object(runner.memory, "read", wraps=runner.memory.read) as read:
        result = runner.score_tokens(state, [97, 98], [99, 2])
    assert read.call_count == 1 and result.loss_sum.requires_grad


def raw_batch():
    return {"id": "two-raw-episodes", "kind": "raw", "split": "train", "loss_weight": .4,
        "prediction_block_tokens": 3, "prefix_tokens": 2,
        "episodes": [
            {"id": "document", "kind": "document", "articles": [
                {"token_ids": [97, 98, 97, 99, 97, 98, 97, 98]}]},
            {"id": "stream", "kind": "event_stream", "articles": [
                {"token_ids": [99, 97, 98, 99]},
                {"token_ids": [97, 99, 98, 97, 98, 99, 97]}]},
        ]}


def test_raw_episodes_release_each_graph_and_match_joint_token_denominator():
    actual = tiny_runner(checkpoint_reader=True)
    reference = deepcopy(actual)
    record = raw_batch()
    optimizer = torch.optim.SGD(actual.memory.parameters(), lr=.03)
    expected_optimizer = torch.optim.SGD(reference.memory.parameters(), lr=.03)
    joint_results = [reference.raw_loss(example) for example in resolve_episodes(record)]
    assert [result.target_tokens for result in joint_results] == [5, 7]
    objective = sum(result.loss_sum for result in joint_results) / 12 * record["loss_weight"]
    objective.backward()
    expected_norm = torch.nn.utils.clip_grad_norm_(reference.memory.parameters(), 100.)
    expected_optimizer.step()

    previous, seen = [], []
    original = actual.loss
    def observe(example):
        assert all(ref() is None for ref in previous)
        if seen:
            assert any(parameter.grad is not None and bool(parameter.grad.abs().sum() > 0)
                       for parameter in actual.memory.parameters())
        result = original(example)
        previous[:] = [weakref.ref(result), weakref.ref(result.state), weakref.ref(result.loss_sum)]
        previous.extend(weakref.ref(row.matrix) for row in result.state.rows.values())
        seen.append(example["id"])
        return result
    with patch.object(actual, "loss", side_effect=observe):
        measured = train_update(actual, optimizer, record, gradient_clip=100.)
    assert seen == ["document", "stream"] and all(ref() is None for ref in previous)
    assert measured["episode_exposures"] == 2 and measured["question_exposures"] == 0
    assert measured["target_tokens"] == 12
    assert measured["objective"] == pytest.approx(float(objective.detach()), rel=2e-6)
    assert measured["gradient_norm"] == pytest.approx(float(expected_norm), rel=3e-6)
    for (name, parameter), (_, expected) in zip(actual.memory.named_parameters(), reference.memory.named_parameters()):
        assert (parameter.grad is None) == (expected.grad is None), name
        if parameter.grad is not None:
            torch.testing.assert_close(parameter.grad, expected.grad, atol=3e-7, rtol=3e-5)
        torch.testing.assert_close(parameter, expected, atol=3e-7, rtol=3e-6)


@pytest.mark.parametrize("factory", [mixed_batch, raw_batch])
def test_frozen_target_count_mismatch_rejects_before_forward_or_gradient_reset(factory):
    runner = tiny_runner()
    optimizer = torch.optim.AdamW(runner.memory.parameters(), lr=.001)
    record = factory()
    record["target_tokens"] = 1
    parameter = next(runner.memory.parameters())
    parameter.grad = torch.ones_like(parameter)
    previous_gradient = parameter.grad
    with patch.object(runner.backbone, "forward", side_effect=AssertionError("model ran before count validation")):
        with patch.object(optimizer, "zero_grad", side_effect=AssertionError("gradients reset before count validation")):
            with pytest.raises(ValueError, match="denominator.*frozen export"):
                train_update(runner, optimizer, record)
    assert parameter.grad is previous_gradient and parameter.grad.eq(1).all()
    assert not optimizer.state
