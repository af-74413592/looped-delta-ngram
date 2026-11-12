"""CPU checks of V7.5 observation routing and real frozen-Qwen write paths."""
from contextlib import contextmanager
from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from looped_delta_ngram.memory.next_token import (
    FEATURE_MODE, event_successor_features, output_successors,
)
from looped_delta_ngram.memory.v4 import KeyFrequency
from test_v6_runtime import question, tiny_runner
from test_v7_runtime import add_row
from train_v4_e01 import ENCODING_PREFIX
import v7_raw_lm as raw
import v7_runtime as runtime


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def make_runner(*, enabled=True, arm="X", recompute=False):
    runner = tiny_runner(arm, recompute=recompute)
    runner.memory.frequencies = KeyFrequency(1, {})
    runtime.attach_v7(runner, code_dim=4, write_mode="fixed_bias_corrected_ema",
                      next_token_feature=FEATURE_MODE if enabled else "none")
    runner.memory.budget = 1000.
    return runner


@pytest.fixture
def runner():
    value = make_runner()
    try:
        yield value
    finally:
        value.close()


@contextmanager
def capture_added_features(runner):
    observations = []
    handle = runner.writer.next_token_projection.register_forward_pre_hook(
        lambda module, args: observations.append(args[0].detach().clone()))
    try:
        yield observations
    finally:
        handle.remove()


def direct_write(runner, state, text, *, inputs=None, outputs=None):
    ids = runner.pilot.ids(text)
    hidden = torch.zeros(len(ids), runner.memory.config.hidden_size)
    inputs = runner.pilot.embeddings(ids) if inputs is None else inputs
    outputs = output_successors(runner.pilot, ids) if outputs is None else outputs
    return runner.memory.write_block(
        state, ids, hidden, inputs, feature_quadruples=torch.zeros(len(ids), 64),
        next_output_embeddings=outputs)


def added_for_key(runner, text, recorded, key):
    events = runner.memory.events_for(runner.pilot.ids(text))
    # These fixtures deliberately have no within-block hash collisions.
    assert len(events) == recorded.shape[0]
    selected = [i for i, event in enumerate(events) if event[3] == key]
    assert selected
    return recorded[selected]


def raw_write(runner, state, ids):
    runner.pool_features, runner.pool_diagnostics = [], []
    return raw._write_chunk(runner, state, ids,
                            len(runner.pilot.ids(ENCODING_PREFIX)))


def test_event_feature_alignment_detaches_both_tables_and_masks_the_whole_tail():
    inputs = torch.tensor([[10., 11.], [20., 21.], [30., 31.], [40., 41.]],
                          requires_grad=True)
    outputs = torch.tensor([[110., 111.], [120., 121.], [130., 131.], [900., 901.]],
                           requires_grad=True)
    positions = torch.tensor([0, 1, 2, 3, 0, 3])
    counts = torch.tensor([0, 1, 9, 0, 2, 8])
    actual = event_successor_features(inputs, outputs, positions, counts)
    expected = torch.tensor([[20., 21., 1.], [120., 121., 0.], [130., 131., 0.],
                             [0., 0., 0.], [110., 111., 0.], [0., 0., 0.]])
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert not actual.requires_grad
    assert inputs.grad is outputs.grad is None


def test_output_lookup_uses_successor_ids_and_never_runs_lm_head(runner):
    ids = runner.pilot.ids("abcd")
    head = runner.pilot.base.get_output_embeddings()
    calls = []
    handle = head.register_forward_pre_hook(lambda module, args: calls.append(args))
    try:
        actual = output_successors(runner.pilot, ids)
        expected = torch.stack([head.weight[ids[1]], head.weight[ids[2]],
                                head.weight[ids[3]], torch.zeros(16)]).detach().float()
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        assert not actual.requires_grad and calls == []
        assert output_successors(runner.pilot, []).shape == (0, 16)
        assert torch.count_nonzero(output_successors(runner.pilot, [ids[0]])) == 0
    finally:
        handle.remove()


def test_repeated_key_uses_one_preblock_phase_and_switches_to_output_next_block(runner):
    text = "abac"
    inputs = torch.arange(64, dtype=torch.float32).reshape(4, 16) / 100.
    outputs = inputs + 5.
    with capture_added_features(runner) as recorded:
        first = direct_write(runner, runner.empty(), text, inputs=inputs, outputs=outputs)
        second = direct_write(runner, first, text, inputs=inputs, outputs=outputs)
    first_a = added_for_key(runner, text, recorded[0], ("a",))
    second_a = added_for_key(runner, text, recorded[1], ("a",))
    torch.testing.assert_close(first_a[:, :-1], inputs[[1, 3]], atol=0, rtol=0)
    torch.testing.assert_close(first_a[:, -1], torch.ones(2), atol=0, rtol=0)
    torch.testing.assert_close(second_a[:, :-1], outputs[[0, 2]], atol=0, rtol=0)
    assert torch.count_nonzero(second_a[:, -1]) == 0
    row = (0, runner.memory.hash_key(("a",)))
    assert first.counts[row] == 1 and second.counts[row] == 2
    assert first.events["D1"] > len(first.counts)


def test_existing_numerically_zero_row_still_uses_output_branch(runner):
    state = runner.empty()
    row = add_row(runner, state, ("a",), score=torch.tensor(1.), value=0., count=7)
    assert torch.count_nonzero(state.delta[row]) == 0
    with capture_added_features(runner) as recorded:
        result = direct_write(runner, state, "ab")
    actual = added_for_key(runner, "ab", recorded[0], ("a",))[0]
    token_b = runner.pilot.ids("b")[0]
    torch.testing.assert_close(actual[:-1], runner.pilot.base.lm_head.weight[token_b],
                               atol=0, rtol=0)
    assert actual[-1] == 0 and result.counts[row] == 8


def test_collision_replacement_uses_first_input_branch(runner, monkeypatch):
    original_hash = runner.memory.hash_key
    collision_bucket = original_hash(("a",))
    monkeypatch.setattr(runner.memory, "hash_key",
                        lambda key: collision_bucket if key in (("a",), ("b",))
                        else original_hash(key))
    state = runner.empty()
    for _ in range(3):
        state = direct_write(runner, state, "aq")
    row = (0, collision_bucket)
    assert state.counts[row] == 3
    before = runtime.state_fingerprint(state)
    with capture_added_features(runner) as recorded:
        replaced = direct_write(runner, state, "bq")
    actual = added_for_key(runner, "bq", recorded[0], ("b",))[0]
    torch.testing.assert_close(actual[:-1], runner.pilot.embeddings(runner.pilot.ids("q"))[0],
                               atol=0, rtol=0)
    assert actual[-1] == 1
    assert replaced.row_keys[row] == ("b",) and replaced.counts[row] == 1
    assert replaced.collision_replacements > state.collision_replacements
    assert runtime.state_fingerprint(state) == before


def test_budget_deletion_resets_the_phase_on_rebirth(runner):
    memory, state = runner.memory, runner.empty()
    keys = [("a",), ("b",), ("c",)]
    memory.frequencies = KeyFrequency(1, {key: 1 for key in keys})
    memory.budget = 1.5
    rows = [add_row(runner, state, key, score=torch.tensor(score), count=40)
            for key, score in zip(keys, [-10., 10., 9.])]
    projected = memory._apply_budget(state.fork())
    assert rows[0] not in projected.delta and rows[0] not in projected.counts
    memory.budget = 1000.
    with capture_added_features(runner) as recorded:
        reborn = direct_write(runner, projected, "ax")
    actual = added_for_key(runner, "ax", recorded[0], ("a",))[0]
    torch.testing.assert_close(actual[:-1], runner.pilot.embeddings(runner.pilot.ids("x"))[0],
                               atol=0, rtol=0)
    assert actual[-1] == 1 and reborn.counts[rows[0]] == 1
    assert rows[0] in reborn.pending_appearance_slots


@pytest.mark.parametrize("arm", ["R", "X"])
def test_zero_projection_preserves_rng_multiblock_native_forward_and_common_gradients(arm, monkeypatch):
    old, new = tiny_runner(arm), tiny_runner(arm)
    try:
        for runner, mode in ((old, "none"), (new, FEATURE_MODE)):
            runner.memory.frequencies = KeyFrequency(1, {})
            before = torch.get_rng_state().clone()
            runtime.attach_v7(runner, code_dim=4, write_mode="fixed_bias_corrected_ema",
                              next_token_feature=mode)
            assert torch.equal(before, torch.get_rng_state())
            runner.memory.budget = 1000.
        projection = new.writer.next_token_projection
        assert projection.bias is None and projection.weight.shape == (12, 17)
        assert torch.count_nonzero(projection.weight) == 0
        old_parameters = dict(old.writer.named_parameters())
        new_parameters = dict(new.writer.named_parameters())
        assert set(new_parameters) - set(old_parameters) == {"next_token_projection.weight"}
        for name, tensor in old.writer.state_dict().items():
            torch.testing.assert_close(new.writer.state_dict()[name], tensor, atol=0, rtol=0)
        actual_lookup = runtime.output_successors
        looked_up = []

        def lookup(pilot, ids):
            assert pilot is new.pilot, "legacy mode must not look up output observations"
            looked_up.append(tuple(ids))
            return actual_lookup(pilot, ids)

        monkeypatch.setattr(runtime, "output_successors", lookup)
        blocks = [old.pilot.ids(text) for text in ("A red key.", "A tall tree.", "A red key.")]
        states = []
        for runner in (old, new):
            before = torch.get_rng_state().clone()
            states.append(runner.write_blocks(blocks))
            assert torch.equal(before, torch.get_rng_state())
        assert looked_up == [tuple(ids) for ids in blocks]
        assert runtime.state_fingerprint(states[0]) == runtime.state_fingerprint(states[1])
        assert new.memory_encoder_calls == old.memory_encoder_calls == 2
        losses = [runner.question_loss(state, question()).loss_sum
                  for runner, state in zip((old, new), states)]
        torch.testing.assert_close(losses[0], losses[1], atol=0, rtol=0)
        for loss in losses:
            loss.backward()
        for name, parameter in old_parameters.items():
            actual = new_parameters[name].grad
            assert (parameter.grad is None) == (actual is None), name
            if actual is not None:
                torch.testing.assert_close(actual, parameter.grad, atol=0, rtol=0)
        assert projection.weight.grad is not None
        assert torch.isfinite(projection.weight.grad).all()
        assert torch.count_nonzero(projection.weight.grad) > 0
        assert all(p.grad is None and not p.requires_grad for p in new.pilot.base.parameters())
    finally:
        old.close()
        new.close()


@pytest.mark.parametrize("rewrite", [False, True])
def test_qa_gradient_reaches_selected_observation_branch_without_unfreezing_backbone(rewrite):
    runner = make_runner(recompute=True)
    try:
        ids = runner.pilot.ids("A red key.")
        before = {name: p.detach().clone() for name, p in runner.pilot.base.named_parameters()}
        state = runner.empty()
        if rewrite:
            state = runner.write_blocks([ids]).detach()
        runner.writer.zero_grad(set_to_none=True)
        with capture_added_features(runner) as recorded:
            state = raw_write(runner, state, ids)
        phase = recorded[0][:, -1]
        if rewrite:
            assert torch.count_nonzero(phase) == 0
        else:
            assert torch.count_nonzero(phase) > 0
        loss = runner.question_loss(state, question()).loss_sum
        loss.backward()
        gradient = runner.writer.next_token_projection.weight.grad
        assert gradient is not None and torch.isfinite(gradient).all()
        assert torch.count_nonzero(gradient[:, :-1]) > 0
        assert bool(torch.count_nonzero(gradient[:, -1])) is (not rewrite)
        assert runner.writer.target_head[-1].weight.grad.abs().sum() > 0
        for name, parameter in runner.pilot.base.named_parameters():
            assert not parameter.requires_grad and parameter.grad is None
            torch.testing.assert_close(parameter, before[name], atol=0, rtol=0)
    finally:
        runner.close()


def test_active_projection_changes_targets_but_keeps_routing_code_inputs_original(runner):
    state = runner.empty()
    baseline = direct_write(runner, state, "ab")
    with torch.no_grad():
        runner.writer.next_token_projection.weight.fill_(.05)
    changed = direct_write(runner, state, "ab")
    row = (0, runner.memory.hash_key(("a",)))
    assert not torch.equal(baseline.delta[row], changed.delta[row])
    torch.testing.assert_close(baseline.codes[row], changed.codes[row], atol=0, rtol=0)
    assert runner.writer.readout_gate.code_projection.in_features == 68
    assert all(value.norm() <= changed.row_caps[key] + 1e-6
               for key, value in changed.delta.items())


def test_raw_chunk_and_cached_source_keep_body_alignment_and_do_not_peek_next_chunk(runner, monkeypatch):
    first_ids, second_ids = runner.pilot.ids("ab"), runner.pilot.ids("cd")
    lookup = runtime.output_successors
    calls = []

    def record_lookup(pilot, ids):
        calls.append(tuple(ids))
        return lookup(pilot, ids)

    monkeypatch.setattr(runtime, "output_successors", record_lookup)
    with capture_added_features(runner) as recorded:
        first = raw_write(runner, runner.empty(), first_ids)
        hits = runner.cache_hits
        raw_write(runner, runner.empty(), first_ids)
        assert runner.cache_hits == hits + 1
        raw_write(runner, first, second_ids)
    assert calls == [tuple(first_ids), tuple(first_ids), tuple(second_ids)]
    for text, features in zip(("ab", "ab", "cd"), recorded):
        last = added_for_key(runner, text, features, (text[-1],))
        assert torch.count_nonzero(last) == 0
        start = added_for_key(runner, text, features, (text[0],))[0]
        assert start[-1] == 1
        expected = runner.pilot.embeddings(runner.pilot.ids(text[-1]))[0]
        # The existing source cache stores the native BF16 observations.
        if features is recorded[1]:
            expected = expected.bfloat16().float()
        torch.testing.assert_close(start[:-1], expected, atol=0, rtol=0)
    assert runner.memory_encoder_calls == 1


def test_enabled_writer_requires_explicit_aligned_output_observations(runner):
    ids = runner.pilot.ids("ab")
    zeros = torch.zeros(2, 16)
    with pytest.raises(ValueError, match="next_output_embeddings"):
        runner.memory.write_block(runner.empty(), ids, zeros, zeros,
                                  feature_quadruples=torch.zeros(2, 64))
