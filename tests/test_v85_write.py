"""CPU numerical and real tiny-Qwen tests of the only V8.5 write change."""
import copy
from types import SimpleNamespace

import pytest
import torch

from looped_delta_ngram.memory.next_token import event_successor_features as original
import v7_runtime
import v85_write as write


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_every_valid_event_uses_raw_E_constant_one_and_detaches():
    inputs = torch.arange(8, dtype=torch.float32).reshape(4, 2).requires_grad_()
    outputs = (inputs.detach() + 100).requires_grad_()
    positions = torch.tensor([0, 1, 2, 3, 0, 3])
    counts = torch.tensor([0, 1, 9, 0, 2, 8])
    actual = write.input_only_successor_features(inputs, outputs, positions, counts)
    expected = torch.tensor([[2., 3., 1.], [4., 5., 1.], [6., 7., 1.],
                             [0., 0., 0.], [2., 3., 1.], [0., 0., 0.]])
    assert torch.equal(actual, expected)
    assert not actual.requires_grad
    assert inputs.grad is outputs.grad is None
    changed = write.input_only_successor_features(inputs, outputs * float("nan"), positions, counts + 99)
    assert torch.equal(changed, actual)
    first = original(inputs, outputs, positions, torch.zeros_like(counts))
    assert torch.equal(actual, first)


def test_empty_single_token_and_malformed_input_contracts():
    empty = torch.empty((0, 3))
    no_events = torch.empty(0, dtype=torch.long)
    assert write.input_only_successor_features(empty, empty, no_events, no_events).shape == (0, 4)
    with pytest.raises(ValueError, match="empty source"):
        write.input_only_successor_features(empty, empty, torch.tensor([0]), torch.tensor([0]))
    one = torch.ones(1, 3, dtype=torch.bfloat16, requires_grad=True)
    actual = write.input_only_successor_features(one, one * 2, torch.tensor([0]), torch.tensor([99]))
    assert actual.dtype == torch.bfloat16 and torch.count_nonzero(actual) == 0
    for positions in (torch.tensor([-1]), torch.tensor([1])):
        with pytest.raises(ValueError, match="positions"):
            write.input_only_successor_features(one, one, positions, torch.tensor([0]))
    with pytest.raises(ValueError, match="aligned"):
        write.input_only_successor_features(one, torch.zeros(2, 3), torch.tensor([0]), torch.tensor([0]))


def test_scope_is_nested_and_restores_original_on_failure():
    assert v7_runtime.event_successor_features is original
    with pytest.raises(LookupError):
        with write.input_only_writes():
            write.assert_input_only_active()
            with write.input_only_writes():
                write.assert_input_only_active()
            write.assert_input_only_active()
            raise LookupError("simulated training failure")
    assert v7_runtime.event_successor_features is original
    with pytest.raises(RuntimeError, match="not active"):
        write.assert_input_only_active()


def test_scope_refuses_unknown_binding_and_detects_overwrite():
    unknown = lambda *args: None
    runtime = SimpleNamespace(event_successor_features=unknown)
    with pytest.raises(RuntimeError, match="unknown"):
        with write.input_only_writes(runtime=runtime):
            pytest.fail("unknown patch was accepted")
    assert runtime.event_successor_features is unknown
    runtime.event_successor_features = original
    with pytest.raises(RuntimeError, match="changed inside"):
        with write.input_only_writes(runtime=runtime):
            runtime.event_successor_features = unknown
    assert runtime.event_successor_features is original


def test_real_repeated_key_preserves_counts_EMA_and_legacy_restore():
    from test_v75_runtime import (make_runner, direct_write,
        capture_added_features, added_for_key)
    runner = make_runner(arm="R")
    try:
        with torch.no_grad():
            runner.writer.next_token_projection.weight.fill_(.05)
        parameters = copy.deepcopy(runner.writer.state_dict())
        inputs = torch.arange(64, dtype=torch.float32).reshape(4, 16) / 100
        outputs = inputs + 5
        text = "abac"
        with capture_added_features(runner) as recorded:
            with write.input_only_writes():
                first = direct_write(runner, runner.empty(), text, inputs=inputs, outputs=outputs)
                second = direct_write(runner, first, text, inputs=inputs, outputs=outputs)
                same = direct_write(runner, first, text, inputs=inputs, outputs=outputs * 99)
            legacy = direct_write(runner, first, text, inputs=inputs, outputs=outputs)
        a0 = added_for_key(runner, text, recorded[0], ("a",))
        a1 = added_for_key(runner, text, recorded[1], ("a",))
        assert torch.equal(a0, a1)
        assert torch.equal(a1[:, :-1], inputs[[1, 3]])
        assert torch.equal(a1[:, -1], torch.ones(2))
        a3 = added_for_key(runner, text, recorded[3], ("a",))
        assert torch.equal(a3[:, :-1], outputs[[0, 2]])
        assert torch.count_nonzero(a3[:, -1]) == 0
        row = (0, runner.memory.hash_key(("a",)))
        assert first.counts[row] == 1 and second.counts[row] == 2
        assert v7_runtime.state_fingerprint(second) == v7_runtime.state_fingerprint(same)
        assert not torch.equal(second.delta[row], legacy.delta[row])
        assert torch.equal(second.codes[row], legacy.codes[row])
        assert all(torch.equal(value, runner.writer.state_dict()[name]) for name, value in parameters.items())
        assert v7_runtime.event_successor_features is original
    finally:
        runner.close()


@pytest.mark.parametrize("v8_reader", [False, True])
def test_raw_backward_replay_keeps_E_only_scope(v8_reader):
    from test_v8_raw_lm import build
    from test_v7_raw_lm import data
    from test_v75_runtime import capture_added_features
    import v7_raw_lm
    import v8_raw_lm
    runner, optimizer = build(inner=True, v8=v8_reader, lr=3e-4)
    try:
        with torch.no_grad():
            runner.writer.next_token_projection.weight.fill_(.02)
        base = {name: p.detach().clone() for name, p in runner.pilot.base.named_parameters()}
        trainer = v8_raw_lm if v8_reader else v7_raw_lm
        with write.input_only_writes(), capture_added_features(runner) as recorded:
            row = trainer.raw_train_update(runner, optimizer, data(runner, blocks=4),
                prediction_block_tokens=16, prefix_tokens=4,
                checkpoint_reader=True, lm_head_chunk_tokens=5)
            write.assert_input_only_active()
        assert row["optimizer_step_applied"] and len(recorded) >= 3
        for features in recorded:
            zero = features[:, -1] == 0
            assert torch.count_nonzero(features[zero]) == 0
            assert torch.count_nonzero(features[:, -1]) > 0
        gradient = runner.writer.next_token_projection.weight.grad
        assert gradient is not None and torch.isfinite(gradient).all()
        assert torch.count_nonzero(gradient[:, :-1]) > 0
        assert torch.count_nonzero(gradient[:, -1]) > 0
        assert all(p.grad is None and torch.equal(base[name], p)
                   for name, p in runner.pilot.base.named_parameters())
        assert v7_runtime.event_successor_features is original
    finally:
        runner.close()


@pytest.mark.parametrize("v8_reader", [False, True])
def test_QA_backward_keeps_E_only_scope_and_projection_gradient(v8_reader):
    from test_v8_raw_lm import build
    from test_v6_runtime import question
    from test_v75_runtime import capture_added_features
    runner, optimizer = build(inner=True, v8=v8_reader, lr=3e-4)
    try:
        with torch.no_grad():
            runner.writer.next_token_projection.weight.fill_(.02)
        ids = runner.pilot.ids("A red key.")
        with write.input_only_writes(), capture_added_features(runner) as recorded:
            state = runner.write_blocks([ids, ids])
            loss = runner.question_loss(state, question()).loss_sum
            loss.backward()
            write.assert_input_only_active()
        assert len(recorded) >= 2
        assert torch.count_nonzero(recorded[1][:, -1]) > 0
        gradient = runner.writer.next_token_projection.weight.grad
        assert gradient is not None and torch.isfinite(gradient).all()
        assert torch.count_nonzero(gradient[:, :-1]) > 0
        assert torch.count_nonzero(gradient[:, -1]) > 0
        assert v7_runtime.event_successor_features is original
    finally:
        runner.close()
