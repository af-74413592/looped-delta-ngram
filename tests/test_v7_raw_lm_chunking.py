"""LM-head loss slices preserve causal context and complete writer gradients."""
from __future__ import annotations

import copy

import pytest
import torch

from test_v7_raw_lm import build, data, episode, gradients, raw
from test_v6_runtime import tiny_runner
from looped_delta_ngram.memory.v4 import KeyFrequency
from v7_runtime import attach_v7


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def observe_first_write(runner):
    first = []
    original = runner.memory.write_block

    def write(*args, **kwargs):
        state = original(*args, **kwargs)
        if not first:
            first.extend(state.delta.values())
            for value in first:
                value.retain_grad()
        return state

    runner.memory.write_block = write
    return first


def compare_rows(left, right):
    for key in ("target_tokens", "measurement_tokens", "top1_correct_tokens",
                "teacher_forced_top1_rate", "source_write_calls", "source_written_tokens",
                "optimizer_step_applied", "backward_calls", "question_exposures", "gate"):
        assert left[key] == right[key], key
    assert left["full_token_loss_sum"] == pytest.approx(right["full_token_loss_sum"], rel=3e-7)
    assert left["optimization_nats_per_target_token"] == pytest.approx(
        right["optimization_nats_per_target_token"], rel=3e-7)
    assert len(left["raw_blocks"]) == len(right["raw_blocks"])
    for a, b in zip(left["raw_blocks"], right["raw_blocks"]):
        assert {k: v for k, v in a.items() if k != "loss_sum"} == {
            k: v for k, v in b.items() if k != "loss_sum"}
        if "loss_sum" in a:
            assert a["loss_sum"] == pytest.approx(b["loss_sum"], rel=3e-7)


def compare_gradients(left, right):
    a, b = gradients(left), gradients(right)
    assert a.keys() == b.keys()
    for key in a:
        if a[key] is None:
            assert b[key] is None, key
        else:
            torch.testing.assert_close(a[key], b[key], rtol=3e-5, atol=3e-6, msg=key)


@pytest.mark.parametrize("arm", ["R", "X"])
def test_fixed_ema_loss_slices_keep_earliest_state_gradient_and_all_writer_gradients(arm):
    runners = []
    try:
        for _ in range(2):
            runner = tiny_runner(arm, recompute=True)
            runner.memory.frequencies = KeyFrequency(1, {})
            attach_v7(runner, code_dim=4, write_mode="fixed_bias_corrected_ema")
            runner.memory.budget = 10000.
            runner.cache_sources = 0
            runner.sources.clear()
            runners.append(runner)
        direct, sliced = runners
        optimizers = [torch.optim.AdamW([p for p in r.writer.parameters() if p.requires_grad],
                                       lr=0.) for r in runners]
        first_direct, first_sliced = observe_first_write(direct), observe_first_write(sliced)
        item = data(direct, blocks=4)
        options = dict(prediction_block_tokens=16, prefix_tokens=4, clip_norm=1e6)
        left = raw.raw_train_update(direct, optimizers[0], item, **options)
        right = raw.raw_train_update(sliced, optimizers[1], item, lm_head_chunk_tokens=5, **options)
        compare_rows(left, right)
        compare_gradients(direct, sliced)
        assert any(v.grad is not None and v.grad.abs().sum() > 0 for v in first_sliced)
        for a, b in zip(first_direct, first_sliced):
            if a.grad is None:
                assert b.grad is None
            else:
                torch.testing.assert_close(a.grad, b.grad, rtol=3e-5, atol=3e-6)
    finally:
        for runner in runners:
            runner.close()


@pytest.mark.parametrize("arm", ["R", "X"])
@pytest.mark.parametrize("inner_checkpoint", [False, True])
@pytest.mark.parametrize("outer_checkpoint", [False, True])
def test_head_slices_preserve_all_writer_and_earliest_state_gradients(
        arm, inner_checkpoint, outer_checkpoint):
    direct, direct_opt = build(arm, recompute=inner_checkpoint)
    sliced, sliced_opt = build(arm, recompute=inner_checkpoint)
    first_direct, first_sliced = observe_first_write(direct), observe_first_write(sliced)
    try:
        item = data(direct, blocks=4)
        options = dict(prediction_block_tokens=16, prefix_tokens=4,
                       checkpoint_reader=outer_checkpoint, clip_norm=1e6)
        left = raw.raw_train_update(direct, direct_opt, item, **options)
        right = raw.raw_train_update(sliced, sliced_opt, item,
                                    lm_head_chunk_tokens=5, **options)
        compare_rows(left, right)
        compare_gradients(direct, sliced)
        assert len(first_direct) == len(first_sliced)
        assert any(v.grad is not None and v.grad.abs().sum() > 0 for v in first_sliced)
        for a, b in zip(first_direct, first_sliced):
            if a.grad is None:
                assert b.grad is None
            else:
                torch.testing.assert_close(a.grad, b.grad, rtol=3e-5, atol=3e-6)
        assert right["protocol"]["lm_head_chunk_tokens"] == 5
        assert right["protocol"]["lm_head_chunk_checkpointing"] is True
        assert right["protocol"]["memory_state_detached"] is False
        assert "lm_head_chunk_tokens" not in left["protocol"]
        assert all(p.grad is None and not p.requires_grad for p in sliced.pilot.base.parameters())
    finally:
        direct.close()
        sliced.close()


def test_128_head_slices_keep_full_639_context_512_targets_and_twelve_writes(monkeypatch):
    direct, direct_opt = build(recompute=True)
    sliced, sliced_opt = build(recompute=True)
    reader_lengths, head_lengths, checkpoints = [], [], []
    original_base, original_head, original_checkpoint = (
        sliced.pilot.run_base, sliced.pilot.logit, raw.checkpoint)

    def observe_base(embeddings, *args, **kwargs):
        if not sliced._gate_encoding_depth:
            reader_lengths.append(len(embeddings))
        return original_base(embeddings, *args, **kwargs)

    def observe_head(hidden):
        head_lengths.append(len(hidden))
        return original_head(hidden)

    def observe_checkpoint(function, *args, **kwargs):
        if args:  # Outer score checkpoint captures its inputs in a closure.
            checkpoints.append({"length": len(args[0]), **kwargs})
        return original_checkpoint(function, *args, **kwargs)

    try:
        tokens = direct.pilot.ids(" A red key. A blue book. ")
        ids = (tokens * (2048 // len(tokens) + 1))[:2048]
        item = episode(ids)
        left = raw.raw_train_update(direct, direct_opt, item, clip_norm=1e6)
        monkeypatch.setattr(sliced.pilot, "run_base", observe_base)
        monkeypatch.setattr(sliced.pilot, "logit", observe_head)
        monkeypatch.setattr(raw, "checkpoint", observe_checkpoint)
        right = raw.raw_train_update(sliced, sliced_opt, item, clip_norm=1e6,
                                     lm_head_chunk_tokens=128)
        compare_rows(left, right)
        compare_gradients(direct, sliced)
        assert reader_lengths and set(reader_lengths) == {639}
        assert len(reader_lengths) >= 6  # Three real forwards plus outer replay.
        assert head_lengths and set(head_lengths) == {128}
        assert len(checkpoints) >= 12
        assert all(c == {"length": 128, "use_reentrant": False,
                          "preserve_rng_state": True} for c in checkpoints)
        assert right["target_tokens"] == 1536 and right["source_write_calls"] == 12
        assert [b.get("target_tokens", 0) for b in right["raw_blocks"]] == [0, 512, 512, 512]
        assert right["raw_blocks"][-1]["state_write_calls_before_score"] == 12
        assert right["raw_blocks"][-1]["state_write_calls_after_block"] == 12
    finally:
        direct.close()
        sliced.close()


def test_evaluation_slices_preserve_tokens_top1_parameters_and_existing_gradients(monkeypatch):
    runner, _ = build(recompute=True)
    try:
        item = data(runner, blocks=4, split="val")
        for parameter in runner.writer.parameters():
            if parameter.requires_grad:
                parameter.grad = torch.ones_like(parameter)
        before_parameters = copy.deepcopy(runner.writer.state_dict())
        before_gradients = gradients(runner)
        left = raw.raw_evaluate_episode(runner, item, prediction_block_tokens=16, prefix_tokens=4)

        def forbid_checkpoint(*args, **kwargs):
            raise AssertionError("no-grad validation must not build checkpoint graphs")

        monkeypatch.setattr(raw, "checkpoint", forbid_checkpoint)
        right = raw.raw_evaluate_episode(runner, item, prediction_block_tokens=16,
                                        prefix_tokens=4, lm_head_chunk_tokens=7)
        for key in ("target_tokens", "measurement_tokens", "top1_correct_tokens",
                    "teacher_forced_top1_rate", "source_write_calls", "source_written_tokens"):
            assert left[key] == right[key]
        assert left["raw_loss_sum"] == pytest.approx(right["raw_loss_sum"], rel=3e-7)
        assert right["lm_head_chunk_tokens"] == 7 and right["lm_head_chunk_checkpointing"] is False
        assert right["parameters_and_gradients_unchanged"] is True
        for name, value in runner.writer.state_dict().items():
            torch.testing.assert_close(value, before_parameters[name], rtol=0, atol=0)
        for name, value in gradients(runner).items():
            if value is None:
                assert before_gradients[name] is None
            else:
                torch.testing.assert_close(value, before_gradients[name], rtol=0, atol=0)
    finally:
        runner.close()


def test_event_boundary_and_partial_final_block_keep_identical_loss_and_gradients():
    direct, direct_opt = build(recompute=True)
    sliced, sliced_opt = build(recompute=True)
    try:
        ids = direct.pilot.ids(" A red key. A blue book. " * 10)
        item = episode([ids[:23], ids[23:56]], event=True)
        options = dict(prediction_block_tokens=16, prefix_tokens=4, clip_norm=1e6)
        left = raw.raw_train_update(direct, direct_opt, item, **options)
        right = raw.raw_train_update(sliced, sliced_opt, item, lm_head_chunk_tokens=5, **options)
        compare_rows(left, right)
        compare_gradients(direct, sliced)
        scored = [row for row in right["raw_blocks"] if row["scored"]]
        assert [row["target_tokens"] for row in scored] == [16, 16, 1]
        assert scored[0]["prefix_is_article_boundary"] is True
        assert right["target_tokens"] == 33
    finally:
        direct.close()
        sliced.close()


@pytest.mark.parametrize("invalid", [0, -1, 513, True, False, 1.5, "128"])
def test_invalid_head_chunk_width_fails_before_touching_runner(invalid):
    with pytest.raises(ValueError, match="lm_head_chunk_tokens"):
        raw.raw_train_update(None, None, None, lm_head_chunk_tokens=invalid)
    with pytest.raises(ValueError, match="lm_head_chunk_tokens"):
        raw.raw_evaluate_episode(None, None, lm_head_chunk_tokens=invalid)
    with pytest.raises(ValueError, match="lm_head_chunk_tokens"):
        raw._score_block(None, None, None, None, checkpoint_reader=True,
                         lm_head_chunk_tokens=invalid)


@pytest.mark.parametrize("width", [1, 512])
def test_head_slice_width_boundaries_are_supported(width):
    runner, optimizer = build(recompute=True)
    try:
        row = raw.raw_train_update(runner, optimizer, data(runner),
            prediction_block_tokens=16, prefix_tokens=4, lm_head_chunk_tokens=width)
        assert row["target_tokens"] == 32 and row["optimizer_step_applied"] is True
        assert row["protocol"]["lm_head_chunk_tokens"] == width
    finally:
        runner.close()
