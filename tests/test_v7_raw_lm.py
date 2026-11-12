"""Causal raw-text chronology, complete write gradients and group accounting."""
import copy
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import v7_raw_lm as raw
from test_v7_runtime import make_runner, set_constant_writer


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def episode(ids, *, identity="doc", split="train", event=False):
    articles = ids if event else [ids]
    return {"schema": raw.EPISODE_SCHEMA, "id": identity, "group_id": identity + ":group",
        "split": split, "kind": "event_stream" if event else "document",
        "articles": [{"id": identity + ":article:" + str(i), "token_ids": list(tokens),
            "token_ids_sha256": raw.canonical(list(tokens))} for i, tokens in enumerate(articles)]}


def build(arm="R", *, recompute=False):
    runner = make_runner(arm, recompute=recompute)
    runner.memory.budget = 10000.
    runner.cache_sources = 0
    runner.sources.clear()
    set_constant_writer(runner, alpha=.7, beta=.2)
    optimizer = torch.optim.AdamW([p for p in runner.writer.parameters() if p.requires_grad],
                                 lr=0., weight_decay=.01)
    return runner, optimizer


def data(runner, blocks=3, *, identity="doc", split="train"):
    # Repeated raw words exercise actual memory reads from the earliest write.
    ids = runner.pilot.ids(" A red key. A red key. " * 6)[:blocks * 16]
    return episode(ids, identity=identity, split=split)


def gradients(runner):
    return {name: None if p.grad is None else p.grad.detach().clone()
            for name, p in runner.writer.named_parameters() if p.requires_grad}


def test_default_document_separates_prediction_blocks_from_actual_writes():
    item = episode(list(range(2048)))
    plan = raw.plan_episode(item)
    assert len(plan) == 4
    assert [p["scored"] for p in plan] == [False, True, True, True]
    assert [p["actual_write_chunks"] for p in plan] == [4, 4, 4, 0]
    assert sum(len(p["target_ids"]) for p in plan if p["scored"]) == 1536
    assert plan[1]["prefix_ids"] == tuple(range(384, 512))
    assert plan[3]["target_ids"] == tuple(range(1536, 2048))
    assert not plan[-1]["write_after_score"]


def test_event_whole_first_article_warmup_and_article_local_prefix():
    item = episode([list(range(700)), list(range(1000, 1550))], event=True)
    plan = raw.plan_episode(item)
    assert [p["scored"] for p in plan] == [False, False, True, True]
    assert [p["actual_write_chunks"] for p in plan] == [4, 2, 4, 0]
    assert plan[2]["prefix_ids"] == ()
    assert plan[2]["target_ids"][0] == 1000
    assert plan[3]["prefix_ids"] == tuple(range(1384, 1512))
    assert sum(len(p["target_ids"]) for p in plan if p["scored"]) == 550


@pytest.mark.parametrize("change", [
    lambda e: e.update(split="test"),
    lambda e: e["articles"][0]["token_ids"].__setitem__(0, True),
    lambda e: e["articles"][0].update(token_ids_sha256="0" * 64),
    lambda e: e.update(kind="event_stream"),
    lambda e: e.update(articles=[]),
])
def test_malformed_or_heldout_training_episode_is_rejected(change):
    item = episode(list(range(1024)))
    change(item)
    with pytest.raises(ValueError):
        raw.plan_episode(item)


def test_one_block_document_has_no_target_and_fails():
    with pytest.raises(ValueError, match="no scored continuation"):
        raw.plan_episode(episode([7] * 512))


@pytest.mark.parametrize("arm", ["R", "X"])
def test_actual_v7_update_is_raw_causal_and_reaches_earliest_write(arm):
    runner, optimizer = build(arm)
    before = {name: p.detach().clone() for name, p in runner.pilot.base.named_parameters()}
    native, write = runner.native, runner.memory.write_block
    reads, writes, first_values = [], [], []

    def observe_native(state, ids, *args, **kwargs):
        if not runner._gate_encoding_depth:
            reads.append((state.commits["D1"], tuple(ids)))
        return native(state, ids, *args, **kwargs)

    def observe_write(state, ids, *args, **kwargs):
        writes.append(tuple(ids))
        result = write(state, ids, *args, **kwargs)
        if not first_values:
            first_values.extend(result.delta.values())
            for value in first_values:
                value.retain_grad()
        return result

    runner.native, runner.memory.write_block = observe_native, observe_write
    try:
        item = data(runner)
        row = raw.raw_train_update(runner, optimizer, item, prediction_block_tokens=16,
                                  prefix_tokens=4, checkpoint_reader=True)
        ids = item["articles"][0]["token_ids"]
        assert reads == [(1, tuple(ids[12:31])), (2, tuple(ids[28:47]))]
        assert writes == [tuple(ids[:16]), tuple(ids[16:32])]
        assert row["target_tokens"] == row["measurement_tokens"] == 32
        assert row["source_write_calls"] == 2 and row["source_written_tokens"] == 32
        assert row["question_exposures"] == 0 and row["questions"] == []
        assert row["optimizer_step_applied"] and row["backward_calls"] == 1
        assert row["protocol"]["provided_qa_or_recall_prefix"] is False
        assert row["protocol"]["memory_state_detached"] is False
        assert any(value.grad is not None and value.grad.abs().sum() > 0 for value in first_values)
        for name, parameter in runner.pilot.base.named_parameters():
            assert parameter.grad is None and not parameter.requires_grad
            torch.testing.assert_close(parameter, before[name], rtol=0, atol=0)
        # Real alpha-head gradients, not just a graph-exists assertion.
        assert runner.writer.gate_head[-1].bias.grad[0].abs() > 0
    finally:
        runner.close()


def test_event_first_scored_token_uses_boundary_not_gold_bootstrap():
    runner, optimizer = build()
    native, reads = runner.native, []

    def observe(state, ids, *args, **kwargs):
        if not runner._gate_encoding_depth:
            reads.append((state.commits["D1"], tuple(ids)))
        return native(state, ids, *args, **kwargs)

    runner.native = observe
    try:
        first = runner.pilot.ids(" A red key. A red key. A.")
        second = runner.pilot.ids(" A red key. A red key.")
        item = episode([first, second], event=True)
        row = raw.raw_train_update(runner, optimizer, item, prediction_block_tokens=16,
                                  prefix_tokens=4, checkpoint_reader=True)
        assert reads[0][0] == 2  # Whole first article, including its short tail.
        assert reads[0][1] == tuple([runner.pilot.eos] + second[:15])
        assert reads[0][1][0] != second[0]
        assert row["protocol"]["article_boundary_token_origin"] == "tokenizer_eos_as_bos_fallback"
        assert row["target_tokens"] == len(second)
        assert row["raw_blocks"][2]["prefix_is_article_boundary"]
    finally:
        runner.close()


def test_default_2048_token_document_runs_twelve_real_writes_and_updates_writer():
    runner, optimizer = build()
    optimizer.param_groups[0]["lr"] = 1e-4
    before = {name: p.detach().clone() for name, p in runner.writer.named_parameters()}
    try:
        ids = runner.pilot.ids(" A red key. A tall tree. " * 100)[:2048]
        assert len(ids) == 2048
        row = raw.raw_train_update(runner, optimizer, episode(ids))
        assert row["measurement_tokens"] == row["target_tokens"] == 1536
        assert row["source_written_tokens"] == 1536 and row["source_write_calls"] == 12
        assert row["raw_blocks"][-1]["state_write_calls_before_score"] == 12
        assert row["raw_blocks"][-1]["state_write_calls_after_block"] == 12
        assert row["optimizer_step_applied"] and row["backward_calls"] == 1
        assert any(not torch.equal(p, before[name]) for name, p in runner.writer.named_parameters())
        assert all(p.grad is None for p in runner.pilot.base.parameters())
    finally:
        runner.close()


@pytest.mark.parametrize("inner_checkpoint", [False, True])
def test_loss_checkpoint_preserves_full_gradients_and_read_stats(inner_checkpoint):
    direct, opt_direct = build(recompute=inner_checkpoint)
    checked, opt_checked = build(recompute=inner_checkpoint)
    try:
        item = data(direct, blocks=4)
        left = raw.raw_train_update(direct, opt_direct, item, prediction_block_tokens=16,
            prefix_tokens=4, checkpoint_reader=False, clip_norm=1e6)
        right = raw.raw_train_update(checked, opt_checked, item, prediction_block_tokens=16,
            prefix_tokens=4, checkpoint_reader=True, clip_norm=1e6)
        assert left["raw_blocks"] == right["raw_blocks"]
        assert left["full_token_loss_sum"] == pytest.approx(right["full_token_loss_sum"], rel=1e-7)
        assert left["gate"] == right["gate"]
        left_grad, right_grad = gradients(direct), gradients(checked)
        assert left_grad.keys() == right_grad.keys()
        for name in left_grad:
            a, b = left_grad[name], right_grad[name]
            if a is None:
                assert b is None, name
            else:
                torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-6, msg=name)
    finally:
        direct.close()
        checked.close()


def test_group_normalizes_once_by_all_tokens_not_mean_of_episode_means():
    combined, combined_opt = build()
    separate, separate_opt = build()
    try:
        items = [data(combined, blocks=2, identity="short"), data(combined, blocks=4, identity="long")]
        row = raw.raw_train_update(combined, combined_opt, items, prediction_block_tokens=16,
                                  prefix_tokens=4, checkpoint_reader=True, clip_norm=1e6)
        separate_rows, separate_gradients = [], []
        for item in items:
            separate_rows.append(raw.raw_train_update(separate, separate_opt, item,
                prediction_block_tokens=16, prefix_tokens=4, checkpoint_reader=True, clip_norm=1e6))
            separate_gradients.append(gradients(separate))
        assert row["target_tokens"] == 64
        # FP32 group summation and summing Python-converted episode sums have
        # different rounding orders; the independent gradient check is below.
        assert row["full_token_loss_sum"] == pytest.approx(sum(r["full_token_loss_sum"] for r in separate_rows), rel=2e-7)
        assert row["backward_calls"] == 1
        for name, actual in gradients(combined).items():
            a, b = (g[name] for g in separate_gradients)
            if actual is None:
                assert a is None and b is None
            else:
                expected = (torch.zeros_like(actual) if a is None else a * 16 / 64)
                expected = expected + (torch.zeros_like(actual) if b is None else b * 48 / 64)
                torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6, msg=name)
    finally:
        combined.close()
        separate.close()


def test_loss_weight_changes_objective_not_measured_tokens_or_raw_loss():
    full, full_opt = build()
    weighted, weighted_opt = build()
    try:
        item = data(full)
        left = raw.raw_train_update(full, full_opt, item, prediction_block_tokens=16,
                                   prefix_tokens=4, loss_weight=1., clip_norm=1e6)
        right = raw.raw_train_update(weighted, weighted_opt, item, prediction_block_tokens=16,
                                    prefix_tokens=4, loss_weight=.25, clip_norm=1e6)
        assert left["measurement_tokens"] == right["measurement_tokens"] == 32
        assert left["raw_loss_sum"] == right["raw_loss_sum"]
        assert right["optimization_loss_sum"] == left["optimization_loss_sum"] / 4
        assert right["writer_gradient_norm_before_clip"] == pytest.approx(left["writer_gradient_norm_before_clip"] / 4, rel=1e-6)
    finally:
        full.close()
        weighted.close()


def test_zero_weight_does_not_apply_adamw_decay_or_reuse_stale_gradients():
    runner, optimizer = build()
    optimizer.param_groups[0]["lr"] = .1
    before = {name: p.detach().clone() for name, p in runner.writer.named_parameters()}
    for p in runner.writer.parameters():
        if p.requires_grad:
            p.grad = torch.ones_like(p)
    try:
        row = raw.raw_train_update(runner, optimizer, data(runner), prediction_block_tokens=16,
                                  prefix_tokens=4, loss_weight=0.)
        assert row["raw_loss_sum"] > 0 and row["target_tokens"] == 32
        assert row["optimization_loss_sum"] == 0 and row["writer_gradient_norm_before_clip"] == 0
        assert row["skipped_no_gradient"] and not row["optimizer_step_applied"]
        assert not optimizer.state
        for name, p in runner.writer.named_parameters():
            torch.testing.assert_close(p, before[name], rtol=0, atol=0)
    finally:
        runner.close()


def test_validation_reuses_identical_causal_loss_without_parameter_or_grad_changes():
    runner, optimizer = build()
    try:
        item = data(runner)
        trained = raw.raw_train_update(runner, optimizer, item, prediction_block_tokens=16,
                                       prefix_tokens=4, checkpoint_reader=False)
        before = {name: p.detach().clone() for name, p in runner.writer.named_parameters()}
        grads = gradients(runner)
        heldout = copy.deepcopy(item)
        heldout["split"] = "val"
        measured = raw.raw_evaluate_episode(runner, heldout, prediction_block_tokens=16, prefix_tokens=4)
        assert measured["target_tokens"] == trained["target_tokens"]
        assert measured["raw_loss_sum"] == pytest.approx(trained["raw_loss_sum"], rel=1e-7)
        assert measured["optimizer_steps"] == 0 and measured["parameters_and_gradients_unchanged"]
        for name, p in runner.writer.named_parameters():
            torch.testing.assert_close(p, before[name], rtol=0, atol=0)
        for name, value in gradients(runner).items():
            if value is None:
                assert grads[name] is None
            else:
                torch.testing.assert_close(value, grads[name], rtol=0, atol=0)
        with pytest.raises(ValueError, match="required val split"):
            raw.raw_evaluate_episode(runner, item)
    finally:
        runner.close()


def test_trainable_backbone_or_mismatched_optimizer_is_rejected_before_update():
    runner, optimizer = build()
    try:
        base_parameter = next(runner.pilot.base.parameters())
        base_parameter.requires_grad_(True)
        with pytest.raises(ValueError, match="frozen, gradient-free"):
            raw.raw_train_update(runner, optimizer, data(runner), prediction_block_tokens=16)
        base_parameter.requires_grad_(False)
        incomplete = torch.optim.AdamW([next(p for p in runner.writer.parameters() if p.requires_grad)], lr=.01)
        with pytest.raises(ValueError, match="exactly the trainable"):
            raw.raw_train_update(runner, incomplete, data(runner), prediction_block_tokens=16)
    finally:
        runner.close()
