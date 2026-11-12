"""Capture observers must not extend a completed update's state lifetime."""
import gc
from pathlib import Path
import sys
import weakref

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import train_v7_curriculum as training
import v7_slot_retention_trace as trace_module
from looped_delta_ngram.memory.v4 import KeyFrequency, TokenNormalizer
from test_v6_runtime import tiny_runner
from test_v7_runtime import set_constant_writer
from test_v7_slot_retention_trace import WordTokenizer, world
from v7_runtime import attach_v7


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(params=["learned_simplex", "fixed_bias_corrected_ema"])
def runner(request):
    value = tiny_runner("X", recompute=True)
    value.memory.frequencies = KeyFrequency(1, {})
    attach_v7(value, code_dim=4, write_mode=request.param)
    value.pilot.tokenizer = WordTokenizer()
    value.memory.normalizer = TokenNormalizer(value.pilot.tokenizer)
    value.memory.budget = 10000.
    value.cache_sources = 0
    value.sources.clear()
    if request.param == "learned_simplex":
        set_constant_writer(value, alpha=.7, beta=.2)
    try:
        yield value
    finally:
        value.close()


@pytest.fixture
def without_cyclic_gc():
    gc.collect()
    previous = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if previous:
            gc.enable()
        gc.collect()


def test_capture_dies_before_full_chain_backward_without_detaching_state(runner, without_cyclic_gc):
    sample = world(["A"] * 150)
    row = (0, runner.memory.hash_key(("a",)))

    def capture():
        with trace_module.SlotRetentionCapture(runner, sample) as observer:
            state, first = runner.empty(), None
            for tokens in runner.source_blocks(sample):
                hidden = torch.zeros(len(tokens), runner.memory.config.hidden_size)
                features = torch.zeros(len(tokens), 4 * runner.memory.config.hidden_size)
                state = runner.memory.write_block(state, tokens, hidden, hidden,
                                                  feature_quadruples=features)
                if first is None:
                    first = state.delta[row]
        trace = observer.finish(state)
        # finish retains its previous read-only, repeatable contract.
        assert observer.finish(state) == trace
        return state, first, trace, weakref.ref(observer)

    state, first, trace, reference = capture()
    assert reference() is None
    assert state.delta[row].requires_grad and len(trace["blocks"]) == 150
    gradient = torch.autograd.grad(state.delta[row].sum(), first)[0]
    if runner.memory.write_mode == "learned_simplex":
        expected = .7 ** 149
    else:
        # The first bias-corrected EMA write has unit weight; after 150
        # same-key writes its retained contribution is alpha^149/sum(alpha^j).
        expected = .99 ** 149 / sum(.99 ** i for i in range(150))
    torch.testing.assert_close(gradient, torch.full_like(gradient, expected),
                               atol=1e-25, rtol=2e-5)
    assert torch.count_nonzero(gradient) == gradient.numel()


def test_actual_qa_updates_release_observers_states_and_kind_gradients(runner, without_cyclic_gc, monkeypatch):
    captures, states, diagnostics, buffers = [], [], [], []
    original_capture = trace_module.SlotRetentionCapture
    original_diagnostics = training._TrainingDiagnosticsRunner

    class TrackedCapture(original_capture):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            captures.append(weakref.ref(self))

    class TrackedDiagnostics(original_diagnostics):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            diagnostics.append(weakref.ref(self))

        def gradient_values(self, *args, **kwargs):
            result = super().gradient_values(*args, **kwargs)
            for values in self.gradient_sums.values():
                buffers.extend(weakref.ref(value) for value in values if value is not None)
            return result

    original_write = runner.write_world

    def observe_state(source):
        state = original_write(source)
        states.append(weakref.ref(state))
        return state

    monkeypatch.setattr(trace_module, "SlotRetentionCapture", TrackedCapture)
    monkeypatch.setattr(training, "_TrainingDiagnosticsRunner", TrackedDiagnostics)
    monkeypatch.setattr(runner, "write_world", observe_state)
    sample = {**world(["A work red.", "A home blue.", "A home green."]),
        "family": "controlled_relation_time", "difficulty": 1, "questions": [],
        "metadata": {"controlled_task_revision": "v7_slot_retention_controlled_v1", "long_form": False}}
    question = {"id": "q", "question": "Where does A work?", "kind": "memory",
        "needs_recall": True, "answer": "red", "recall": ["A work red."]}
    optimizer = torch.optim.AdamW([p for p in runner.writer.parameters() if p.requires_grad],
                                 lr=0., weight_decay=.01)
    for index in range(2):
        result = training.train_update(runner, optimizer, [(sample, question)] * 4, arm="X")
        assert result["question_exposures"] == 4 and result["optimizer_step_applied"]
        assert len(captures) == len(states) == 4 * (index + 1)
        assert all(ref() is None for refs in (captures, states, diagnostics, buffers) for ref in refs)
        assert "_slot_retention_capture" not in vars(runner.memory)
        assert "write_block" not in vars(runner.memory)


def test_exception_exit_breaks_observer_cycle_and_restores_writer(runner, without_cyclic_gc):
    sample = world(["A work red."])
    references = []

    def fail():
        try:
            with trace_module.SlotRetentionCapture(runner, sample) as observer:
                state = runner.write_blocks(runner.source_blocks(sample))
                references.extend((weakref.ref(observer), weakref.ref(state)))
                raise RuntimeError("intentional capture failure")
        except RuntimeError as error:
            assert str(error) == "intentional capture failure"

    fail()
    assert all(reference() is None for reference in references)
    assert "_slot_retention_capture" not in vars(runner.memory)
    assert "write_block" not in vars(runner.memory)
