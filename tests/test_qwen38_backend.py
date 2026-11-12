"""Real optional adapter -> backend -> writer -> query integration on CPU.

The native 16-head/160-row and 2560-feature interfaces are retained. The PLE,
trainable head, unigram addition, framing IDs, priors and budgets below are
small explicit fixtures, not a Qwen3.8 fusion recipe or a full-model claim.
"""
from contextlib import contextmanager
import copy
from dataclasses import replace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from looped_delta_ngram.train.qwen38.adjoint import (
    AdjointBackward, DirectBackward, MultiTensorAdjointBridge, StreamingAdjointBackward,
)
from looped_delta_ngram.train.qwen38.backend import (
    NativeForwardFrame, NativeTrainingBackend, SourceFraming, pre_shifted_token_losses,
)
from looped_delta_ngram.train.qwen38.online import BudgetPopulation, OnlinePolicy
from looped_delta_ngram.train.qwen38.schedule import (
    QueryBlock, QueryInput, SourceInput, Trajectory, UpdatePlan, WriteBlock,
    run_optimizer_update,
)
from looped_delta_ngram.train.qwen38.writer import (
    BankWriterConfig, SourceContextFeatures, TwoBankWriter,
)
from test_qwen38_native_bridge import BoundaryPLE, adapter_context


CONTRACT = "b" * 64
VOCAB = 8


@pytest.fixture(scope="module", autouse=True)
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def layout():
    native = pytest.importorskip("delta_ngram.qwen38_native")
    return native.Qwen38PLELayout(tuple(4 * head for head in range(16)), (4,) * 16)


def policy(budget=2.):
    return OnlinePolicy(CONTRACT, (BudgetPopulation("shared", ("native", "unigram"), budget),))


def config(cap="none"):
    return BankWriterConfig(8, 6, .03, .02, .1, cap)


def frame_copy(frame):
    return {name: None if getattr(frame, name) is None else getattr(frame, name).detach().clone()
            for name in ("input_ids", "attention_mask", "address_mask", "labels", "write_mask", "feature_mask")}


class TinyBinding(nn.Module):
    def __init__(self, *, host=False, cap="none"):
        super().__init__()
        self.ple = BoundaryPLE(host)
        self.head = nn.Linear(2560, VOCAB)
        self.features = SourceContextFeatures(input_dim=2560, right_window=2)
        self.writer = TwoBankWriter(feature_dim=self.features.feature_dim, native_head_dim=3,
            vocab_size=VOCAB, native=config(cap), unigram=config(cap))
        self.source_calls, self.query_calls, self.feature_calls = [], [], []

    def source(self, frame, unigram):
        assert not torch.is_grad_enabled() and not unigram.requires_grad
        saved = frame_copy(frame)
        saved["unigram"] = unigram.detach().clone()
        self.source_calls.append(saved)
        # Explicit fixture fusion only. The source encoder stops at this head.
        return self.head((self.ple(frame.input_ids) + 3 * unigram).transpose(0, 1))

    def query(self, frame, unigram):
        assert torch.is_grad_enabled()
        hidden = self.ple(frame.input_ids) + 3 * unigram
        logits = self.head(hidden.transpose(0, 1))
        saved = frame_copy(frame)
        saved["logits"] = logits.detach().clone()
        saved["unigram"] = unigram.detach().clone()
        self.query_calls.append(saved)
        return pre_shifted_token_losses(logits, frame, sequence_major=True)

    def produce_features(self, hidden, mask):
        assert torch.is_grad_enabled() and not hidden.requires_grad
        self.feature_calls.append(mask.detach().clone())
        return self.features(hidden, mask)


def backend_arguments(model, adapter, **overrides):
    priors = {("native", row): .1 for row in range(1, 65)}
    priors.update({("unigram", token): .1 for token in range(VOCAB)})
    arguments = dict(adapter=adapter, output_layer=model.head, writer=model.writer,
        feature_producer=model.produce_features, policy=policy(), prior_probabilities=priors,
        prior_contract_sha256=CONTRACT, framing=SourceFraming((6,), (7,), 2, True),
        source_forward=model.source, query_forward=model.query,
        fusion_identity="cpu_fixture_native_plus_three_unigram", execution_topology="single_process")
    arguments.update(overrides)
    return arguments


@contextmanager
def bound_backend(layout, *, model=None, **overrides):
    if model is None:
        torch.manual_seed(73)
        model = TinyBinding()
    with adapter_context(model.ple, layout) as adapter:
        backend = NativeTrainingBackend(**backend_arguments(model, adapter, **overrides))
        yield model, adapter, backend


def write(backend, state, tokens):
    item = SourceInput(state.owner_name, state, WriteBlock(tuple(tokens)))
    with torch.no_grad():
        encoded = backend.source_batch((item,))
    return backend.write_batch((item,), encoded)[0], encoded[0]


def query_item(state, inputs=(0, 1, 2, 3), labels=(-100, -100, 2, 3)):
    return QueryInput(state.owner_name, state, QueryBlock(inputs, labels))


@pytest.mark.parametrize("include_history", [False, True])
def test_source_templates_history_features_and_exposures_are_separate(layout, include_history):
    framing = SourceFraming((6,), (7,), 2, include_history)
    with bound_backend(layout, policy=policy(100.), framing=framing) as (model, adapter, backend):
        empty = backend.create_state("owner")
        first, encoded = write(backend, empty, (0, 1))
        assert encoded.frame.input_ids.tolist() == [[6, 0, 1, 7]]
        assert encoded.frame.attention_mask.all()
        assert encoded.frame.address_mask.tolist() == [[False, True, True, False]]
        assert encoded.frame.write_mask.tolist() == [[False, True, True, False]]
        assert not encoded.observation.base.physical_rows[:, [0, 3]].any()
        assert encoded.observation.written_lanes()[0].input_ids.tolist() == [0, 1]
        assert not model.source_calls[0]["unigram"].any()
        assert not empty.memory.controllers and not len(empty.memory.native.rows)
        assert first.source_history == (0, 1)

        second, encoded = write(backend, first, (2,))
        assert encoded.frame.input_ids.tolist() == [[6, 0, 1, 2, 7]]
        assert encoded.frame.address_mask.tolist() == [[False, True, True, True, False]]
        assert encoded.frame.write_mask.tolist() == [[False, False, False, True, False]]
        expected_features = [[False, include_history, include_history, True, False]]
        assert model.feature_calls[-1].tolist() == expected_features
        assert encoded.observation.written_lanes()[0].input_ids.tolist() == [2]
        assert not model.source_calls[-1]["unigram"][:, [0, 4]].any()
        assert second.source_history == (1, 2)
        ledger = second.memory.controllers[(0, "shared")].ledger
        assert ledger.block_count == 2
        expected = {("native", head * 4 + token + 1): 1 for head in range(16) for token in (0, 1, 2)}
        expected.update({("unigram", token): 1 for token in (0, 1, 2)})
        assert dict(ledger.counts) == expected  # History is readable but never re-exposed.
        assert second.memory.unigram.rows.row_ids.tolist() == [0, 1, 2]
        assert second.memory.native.rows.counts.eq(1).all()
        assert second.memory.unigram.rows.counts.eq(1).all()
        third, _ = write(backend, second, (1, 1))
        ledger3 = third.memory.controllers[(0, "shared")].ledger
        assert ledger3.block_count == 3 and ledger3.counts[("unigram", 1)] == 2
        assert all(ledger3.counts[("native", head * 4 + 2)] == 2 for head in range(16))
        assert second.memory.controllers[(0, "shared")].ledger.block_count == 2
        assert not model.head._forward_pre_hooks and adapter._read.get() is None


@pytest.mark.parametrize("host", [False, True])
def test_source_reads_both_prewrite_banks_without_detaching_the_writer_history(layout, host):
    torch.manual_seed(84)
    model = TinyBinding(host=host)
    with bound_backend(layout, model=model, policy=policy(100.),
                       framing=SourceFraming((), (), 0, False)) as (_, adapter, backend):
        initial = backend.create_state("owner")
        state, first = write(backend, initial, (0, 1))
        before_native, before_unigram = state.memory.native.rows.delta.clone(), state.memory.unigram.rows.delta.clone()
        next_state, second = write(backend, state, (0, 1))
        ids = second.frame.input_ids
        base = second.observation.base.base_rows
        physical = second.observation.base.physical_rows
        owners = torch.zeros(physical.numel(), dtype=torch.long)
        native = state.memory.read_native(owners, physical.flatten(), base.reshape(-1, 160)).reshape(1, 2, 2560)
        unigram = state.memory.read_unigram(torch.zeros(ids.numel(), dtype=torch.long), ids.flatten()).reshape(1, 2, 2560)
        torch.testing.assert_close(second.observation.hidden, native.detach() + 3 * unigram.detach(), rtol=0, atol=0)
        assert not torch.equal(second.observation.hidden, native.detach())
        assert not torch.equal(second.observation.hidden, base.flatten(-2) + 3 * unigram.detach())
        assert not torch.equal(first.observation.hidden, second.observation.hidden)
        assert not second.observation.hidden.requires_grad
        torch.testing.assert_close(state.memory.native.rows.delta, before_native, rtol=0, atol=0)
        torch.testing.assert_close(state.memory.unigram.rows.delta, before_unigram, rtol=0, atol=0)
        assert state.memory.native.rows.delta.requires_grad and state.memory.unigram.rows.delta.requires_grad
        assert next_state.memory.native.rows.counts.eq(2).all()
        assert next_state.memory.unigram.rows.counts.eq(2).all()
        assert adapter._read.get() is None


def test_query_uses_one_shift_exact_loss_sum_and_read_only_state(layout):
    with bound_backend(layout, policy=policy(100.)) as (model, _, backend):
        state, _ = write(backend, backend.create_state("owner"), (0, 1, 2, 3))
        before = {key: value.detach().clone() for key, value in state.memory.reader_payload().items()}
        ledger = state.memory.controllers[(0, "shared")].ledger.state_dict()
        item = query_item(state)
        result = backend.query_batch((item,))[0]
        call = model.query_calls[-1]
        assert call["input_ids"].tolist() == [[0, 1, 2]]
        assert call["labels"].tolist() == [[-100, 2, 3]]
        assert not call["write_mask"].any() and not call["feature_mask"].any()
        assert call["address_mask"].all() and call["attention_mask"].all()
        expected = F.cross_entropy(call["logits"].transpose(0, 1).reshape(-1, VOCAB),
            torch.tensor([-100, 2, 3]), ignore_index=-100, reduction="sum")
        torch.testing.assert_close(result.loss_sum, expected)
        assert result.target_count == 2 and result.loss_sum.requires_grad
        assert state.memory.controllers[(0, "shared")].ledger.state_dict() == ledger
        for key, value in state.memory.reader_payload().items():
            torch.testing.assert_close(value, before[key], rtol=0, atol=0)
        result.loss_sum.backward()
        assert model.head.weight.grad is not None and model.head.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("sequence_major", [False, True])
def test_pre_shifted_loss_helper_does_not_shift_or_reduce_again(sequence_major):
    labels = torch.tensor([[-100, 1, 2], [0, 2, -100]])
    ids = torch.tensor([[0, 2, 1], [1, 0, 2]])
    mask = torch.ones_like(ids, dtype=torch.bool)
    frame = NativeForwardFrame(ids, mask, mask, labels, ~mask, ~mask, 0)
    logits = torch.tensor([[[4., 2., 0.], [3., 2., 1.], [1., 0., 4.]],
                           [[3., 2., 1.], [1., 2., 3.], [2., 1., 4.]]], requires_grad=True)
    result = pre_shifted_token_losses(logits.transpose(0, 1) if sequence_major else logits,
                                      frame, sequence_major=sequence_major)
    wanted = F.cross_entropy(logits.reshape(-1, 3), labels.flatten(), reduction="none").reshape_as(labels)
    torch.testing.assert_close(result, wanted)
    assert result.shape == labels.shape and result[labels == -100].eq(0).all()
    result.sum().backward()
    assert logits.grad[labels == -100].eq(0).all()


def training_plan():
    return UpdatePlan("qa", (
        Trajectory("alpha", (WriteBlock((0, 1, 2)), QueryBlock((0, 1, 2, 3), (-100, -100, 2, 3)),
            WriteBlock((1, 3)), QueryBlock((1, 0, 3), (-100, 0, 3))), "same-world"),
        Trajectory("beta", (WriteBlock((3, 1, 0)), QueryBlock((3, 1, 0), (-100, 1, 0)),
            WriteBlock((0, 2)), QueryBlock((0, 2, 1, 3), (-100, -100, 1, 3))), "same-world"),
    ))


def assert_nested_close(left, right):
    if isinstance(left, torch.Tensor):
        torch.testing.assert_close(left, right, rtol=2e-4, atol=2e-7)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_nested_close(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            assert_nested_close(a, b)
    else:
        assert left == right


@pytest.mark.parametrize("host", [False, True])
def test_complete_native_backend_optimizer_parity_and_both_target_score_gradients(layout, host):
    torch.manual_seed(289)
    models = {"direct": TinyBinding(host=host)}
    models.update({mode: copy.deepcopy(models["direct"]) for mode in ("adjoint", "streaming")})
    optimizers = {mode: torch.optim.Adam((p for p in model.parameters() if p.requires_grad),
        lr=.001, weight_decay=.01, foreach=False) for mode, model in models.items()}
    plan = training_plan()
    for update in range(2):
        executions = {}
        for mode, model in models.items():
            bridge = None if mode == "direct" else MultiTensorAdjointBridge()
            backward = (DirectBackward() if mode == "direct" else AdjointBackward(bridge)
                        if mode == "adjoint" else StreamingAdjointBackward(bridge, query_batch_size=1))
            with bound_backend(layout, model=model, bridge=bridge) as (_, adapter, backend):
                result = run_optimizer_update(plan, backend, optimizers[mode], backward=backward, clip_norm=.03)
                assert result.optimizer_step_applied and result.gradient_norm > .03
                assert result.execution.target_count == plan.target_count == 8
                assert (result.execution.write_blocks, result.execution.written_tokens,
                        result.execution.query_blocks) == (4, 10, 4)
                final = dict(result.execution.final_states)
                assert final["alpha"].owner_id != final["beta"].owner_id
                for name, state in final.items():
                    owner = state.owner_id
                    assert set(state.memory.native.rows.owner_ids.tolist()) == {owner}
                    assert set(state.memory.unigram.rows.owner_ids.tolist()) == {owner}
                    assert state.memory.controllers[(owner, "shared")].ledger.block_count == 2
                    assert not state.memory.unigram.rows.base_rows.any()
                    assert ((state.memory.native.masks > 0) & (state.memory.native.masks < 1)).any()
                assert not torch.equal(final["alpha"].memory.native.rows.delta,
                                       final["beta"].memory.native.rows.delta)
                assert model.head.weight.grad is not None and model.head.weight.grad.abs().sum() > 0
                assert model.features.pool_score.weight.grad is not None
                assert model.features.pool_score.weight.grad.abs().sum() > 0
                for branch in (model.writer.native, model.writer.unigram):
                    for head in (branch.target, branch.score):
                        assert head[-1].weight.grad is not None and torch.isfinite(head[-1].weight.grad).all()
                        assert head[-1].weight.grad.abs().sum() > 0
                assert all(parameter.grad is None for parameter in model.ple.parameters())
                assert adapter._read.get() is None and not model.head._forward_pre_hooks
                if bridge is not None:
                    assert result.backward_report["history_backward_calls"] == 1
                    assert result.backward_report["payloads_with_grad"] == 4 * result.execution.query_blocks
                    assert not bridge._tickets and bridge._flushed
                if mode == "streaming":
                    assert result.backward_report["query_backward_calls"] == 4
                    assert not result.execution.normalized_loss.requires_grad
                executions[mode] = result
            if mode != "direct":
                assert result.gradient_norm == pytest.approx(executions["direct"].gradient_norm, rel=2e-4)
                assert_nested_close(result.execution.loss_sum, executions["direct"].execution.loss_sum)
                assert_nested_close(model.state_dict(), models["direct"].state_dict())
                assert_nested_close(optimizers[mode].state_dict(), optimizers["direct"].state_dict())
                for (left_name, left), (right_name, right) in zip(models["direct"].named_parameters(), model.named_parameters()):
                    assert left_name == right_name
                    if left.grad is None:
                        assert right.grad is None
                    else:
                        assert_nested_close(left.grad, right.grad)
        assert all(int(state["step"]) == update + 1 for optimizer in optimizers.values() for state in optimizer.state.values())


def test_owner_and_backend_identity_reject_foreign_states_and_stale_encodings(layout):
    with bound_backend(layout) as (_, _, backend), bound_backend(layout) as (_, _, other):
        state = backend.create_state("same")
        other.create_state("same")
        with pytest.raises(ValueError, match="fresh, unique"):
            backend.create_state("same")
        with pytest.raises(ValueError, match="trajectory/backend"):
            other.query_batch((query_item(state),))
        alien = backend.create_state("other")
        with pytest.raises(ValueError, match="trajectory/backend"):
            backend.query_batch((QueryInput("same", alien, query_item(state).block),))
        item = SourceInput("same", state, WriteBlock((0, 1)))
        with torch.no_grad():
            encoded = backend.source_batch((item,))
        updated = backend.write_batch((item,), encoded)[0]
        next_item = SourceInput("same", updated, item.block)
        with pytest.raises(ValueError, match="stale"):
            backend.write_batch((next_item,), encoded)
        with pytest.raises(ValueError, match="stale"):
            backend.write_batch((replace(item, block=WriteBlock((1, 2))),), encoded)
        with pytest.raises(ValueError, match="lane count"):
            backend.write_batch((item,), ())


@pytest.mark.parametrize("kind", ["source", "query"])
def test_callback_failures_preserve_original_error_reset_hooks_and_allow_valid_call(layout, kind):
    with bound_backend(layout) as (model, adapter, backend):
        state, _ = write(backend, backend.create_state("owner"), (0, 1))
        error = RuntimeError("specific native callback failure")
        def fail(frame, unigram):
            model.ple(frame.input_ids)
            raise error
        if kind == "source":
            backend.source_forward = fail
            item = SourceInput("owner", state, WriteBlock((1, 2)))
            with torch.no_grad(), pytest.raises(RuntimeError) as raised:
                backend.source_batch((item,))
            backend.source_forward = model.source
            _, encoded = write(backend, state, (1, 2))
            assert encoded.observation.hidden.shape[-1] == 2560
        else:
            backend.query_forward = fail
            with pytest.raises(RuntimeError) as raised:
                backend.query_batch((query_item(state),))
            backend.query_forward = model.query
            assert backend.query_batch((query_item(state),))[0].target_count == 2
        assert raised.value is error
        assert not model.head._forward_pre_hooks
        assert adapter._read.get() is None and not backend.encoder._running


@pytest.mark.parametrize("failure", ["scalar", "nan", "wrong_length"])
def test_bad_query_loss_outputs_fail_closed_after_native_read_cleanup(layout, failure):
    with bound_backend(layout) as (model, adapter, backend):
        state, _ = write(backend, backend.create_state("owner"), (0, 1))
        def malformed(frame, unigram):
            losses = model.query(frame, unigram)
            if failure == "scalar":
                return losses.sum()
            if failure == "nan":
                return losses * float("nan")
            return losses[:, :-1]
        backend.query_forward = malformed
        with pytest.raises(ValueError, match="unreduced"):
            backend.query_batch((query_item(state),))
        assert adapter._read.get() is None and not model.head._forward_pre_hooks
        backend.query_forward = model.query
        assert backend.query_batch((query_item(state),))[0].target_count == 2


@pytest.mark.parametrize("failure", ["missing", "one_bank", "negative", "wrong_count"])
def test_caps_are_required_explicit_and_aligned_to_new_events(layout, failure):
    torch.manual_seed(29)
    model = TinyBinding(cap="complete_target")
    def caps(source):
        n = int(source.frame.write_mask.sum())
        native, unigram = torch.full((n * 16,), .2), torch.full((n,), .3)
        if failure == "one_bank":
            return {"native_caps": native}
        if failure == "negative":
            unigram[0] = -1
        if failure == "wrong_count":
            native = native[:-1]
        return {"native_caps": native, "unigram_caps": unigram}
    with bound_backend(layout, model=model, caps_provider=None if failure == "missing" else caps) as (_, _, backend):
        state = backend.create_state("owner")
        with pytest.raises(ValueError, match="caps"):
            write(backend, state, (0, 1))
        assert not state.memory.controllers and not len(state.memory.native.rows)


def test_caps_provider_receives_exact_source_and_bounds_first_complete_targets(layout):
    torch.manual_seed(29)
    model = TinyBinding(cap="complete_target")
    seen = []
    def caps(source):
        seen.append(source)
        n = int(source.frame.write_mask.sum())
        return {"native_caps": torch.full((n * 16,), .2), "unigram_caps": torch.full((n,), .3)}
    with bound_backend(layout, model=model, caps_provider=caps, policy=policy(100.)) as (_, _, backend):
        state, encoded = write(backend, backend.create_state("owner"), (0, 1))
        assert seen == [encoded]
        native = state.memory.native.rows
        complete = native.base_rows + native.delta / .01
        assert torch.linalg.vector_norm(complete, dim=-1).max() <= .20001
        assert torch.linalg.vector_norm(state.memory.unigram.rows.delta, dim=-1).max() <= .30001


@pytest.mark.parametrize("topology", ["tp2_pp2", "ep4", "", None])
def test_distributed_or_unspecified_topology_is_rejected(layout, topology):
    with bound_backend(layout) as (model, adapter, _):
        with pytest.raises(ValueError, match="distributed"):
            NativeTrainingBackend(**backend_arguments(model, adapter, execution_topology=topology))


@pytest.mark.parametrize("field,value", [
    ("fusion_identity", ""), ("source_forward", None), ("query_forward", None),
    ("feature_producer", None), ("caps_provider", 1), ("bridge", object()),
    ("prior_contract_sha256", "a" * 64), ("prior_probabilities", []), ("framing", None),
])
def test_backend_constructor_rejects_unbound_recipe_fields(layout, field, value):
    with bound_backend(layout) as (model, adapter, _):
        with pytest.raises((ValueError, TypeError)):
            NativeTrainingBackend(**backend_arguments(model, adapter, **{field: value}))


def test_source_write_query_grad_modes_and_empty_query_contract(layout):
    with bound_backend(layout) as (model, _, backend):
        state = backend.create_state("owner")
        source = SourceInput("owner", state, WriteBlock((0, 1)))
        with pytest.raises(RuntimeError, match="no_grad"):
            backend.source_batch((source,))
        with torch.no_grad():
            encoded = backend.source_batch((source,))
            with pytest.raises(RuntimeError, match="writer graph"):
                backend.write_batch((source,), encoded)
            with pytest.raises(RuntimeError, match="reader graph"):
                backend.query_batch((query_item(state),))
        before = len(model.query_calls)
        result = backend.query_batch((QueryInput("owner", state, QueryBlock((0,), (-100,))),))[0]
        assert result.loss_sum == 0 and result.target_count == 0 and len(model.query_calls) == before


def test_optimizer_failure_discards_adjoint_tickets_and_never_steps(layout):
    with bound_backend(layout, bridge=MultiTensorAdjointBridge()) as (model, adapter, backend):
        optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=.001)
        before = copy.deepcopy(model.state_dict())
        def fail(frame, unigram):
            model.query(frame, unigram)
            raise RuntimeError("query failed after ticket creation")
        backend.query_forward = fail
        with pytest.raises(RuntimeError, match="ticket creation"):
            run_optimizer_update(training_plan(), backend, optimizer,
                backward=StreamingAdjointBackward(backend.bridge))
        assert_nested_close(model.state_dict(), before)
        assert not optimizer.state and all(p.grad is None for p in model.parameters())
        assert not backend.bridge._tickets and not backend.bridge._source_snapshots
        assert adapter._read.get() is None and not model.head._forward_pre_hooks


def test_native_backend_session_checkpoint_resumes_fourth_qa_into_raw_exactly(layout, tmp_path):
    """Join native adapter, both banks, real stream, runner and resume boundary."""
    from dataclasses import asdict
    import random

    import numpy as np

    from looped_delta_ngram.train.qwen38.data import (
        FrozenTokenizedData, StreamRecipe, TokenizedQA, TokenizedRaw, TokenizedUpdateStream,
    )
    from looped_delta_ngram.train.qwen38.runner import TrainingSession

    def seed(value):
        random.seed(value)
        np.random.seed(value + 1)
        torch.manual_seed(value + 2)

    def exact(left, right):
        if isinstance(left, torch.Tensor):
            assert left.dtype == right.dtype and left.shape == right.shape and torch.equal(left, right)
        elif isinstance(left, dict):
            assert left.keys() == right.keys()
            for key in left:
                exact(left[key], right[key])
        elif isinstance(left, (tuple, list)):
            assert type(left) is type(right) and len(left) == len(right)
            for a, b in zip(left, right):
                exact(a, b)
        else:
            assert left == right

    data = FrozenTokenizedData(
        qa=tuple(TokenizedQA(id=f"qa-{index}", world_id="same-world",
            source_blocks=((0, 1, 2), (3, 1)), prompt_ids=(0, 1),
            target_ids=(index % 4,) * (index % 2 + 1)) for index in range(5)),
        raw=(TokenizedRaw(id="article", token_ids=(0, 1, 2, 3) * 130),))
    recipe = StreamRecipe(seed=27, order="shuffle_each_epoch", exhaustion="cycle", raw_prefix_tokens=128)
    framing = SourceFraming((6,), (7,), 2, True)
    created = []

    def session(model, adapter):
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=.001,
                                      foreach=False)
        def factory(bridge):
            backend = NativeTrainingBackend(**backend_arguments(model, adapter, bridge=bridge, framing=framing))
            created.append(backend)
            return backend
        manifest = {"model": "tiny_actual_optional_native_adapter_fixture", "full_model": False,
            "precision": "fp32_cpu", "fusion": "native_plus_three_unigram_fixture_only",
            "writer": model.writer.contract(), "source_framing": framing.contract(),
            "online": {"population": "shared", "budget": 2., "prior_identity": CONTRACT}}
        return TrainingSession(model, optimizer, TokenizedUpdateStream(data, recipe),
            backend_factory=factory, manifest=manifest, backward_mode="streaming",
            query_batch_size=1, clip_norm=.03, include_cuda_rng=False)

    seed(311)
    model = TinyBinding()
    with adapter_context(model.ple, layout) as adapter:
        original = session(model, adapter)
        first_four = [asdict(original.step()) for _ in range(4)]
        assert [row["kind"] for row in first_four] == ["qa"] * 4
        assert [row["completed_updates"] for row in first_four] == [1, 2, 3, 4]
        assert all(row["optimizer_step_applied"] for row in first_four)
        assert original.stream.peek().kind == "raw"
        saved = original.save(tmp_path / "native-update4.pt")
        payload = torch.load(saved, map_location="cpu", weights_only=True)
        assert payload["completed_updates"] == payload["data_cursor"]["completed_updates"] == 4
        assert payload["data_cursor"]["qa_cursor"]["records_consumed"] == 16
        assert payload["data_cursor"]["raw_cursor"]["records_consumed"] == 0
        assert payload["rng"]["torch_cuda"] is None
        expected = [asdict(original.step()) for _ in range(2)]
        assert [row["kind"] for row in expected] == ["raw", "qa"]
        assert (expected[0]["target_count"], expected[0]["write_blocks"],
                expected[0]["written_tokens"], expected[0]["query_blocks"]) == (8, 4, 512, 1)
        expected_module = copy.deepcopy(model.state_dict())
        expected_optimizer = copy.deepcopy(original.optimizer.state_dict())
        expected_cursor = original.stream.state_dict()
        expected_next_rng = (random.random(), float(np.random.random()), torch.rand(4))
        assert adapter._read.get() is None and not model.head._forward_pre_hooks
    assert len(created) == 6 and len({id(backend) for backend in created}) == 6
    owner_sets = [set(backend._owners) for backend in created]
    assert all(not left & right for index, left in enumerate(owner_sets) for right in owner_sets[index + 1:])
    assert all(backend.bridge._flushed and not backend.bridge._tickets for backend in created)

    # New construction and unrelated draws deliberately destroy current RNG/state.
    seed(912)
    resumed_model = TinyBinding()
    random.random()
    np.random.random()
    torch.rand(17)
    with adapter_context(resumed_model.ple, layout) as adapter:
        resumed = session(resumed_model, adapter)
        receipt = resumed.restore(saved)
        assert receipt["completed_updates"] == resumed.completed_updates == 4
        assert resumed.stream.peek().kind == "raw"
        observed = [asdict(resumed.step()) for _ in range(2)]
        assert observed == expected
        exact(resumed_model.state_dict(), expected_module)
        exact(resumed.optimizer.state_dict(), expected_optimizer)
        assert resumed.stream.state_dict() == expected_cursor
        assert random.random() == expected_next_rng[0]
        assert float(np.random.random()) == expected_next_rng[1]
        assert torch.equal(torch.rand(4), expected_next_rng[2])
        assert all(parameter.grad is None for parameter in resumed_model.parameters())
        assert all(not isinstance(value, torch.Tensor) for row in observed for value in row.values())

        factory = resumed.backend_factory
        def broken_factory(bridge):
            backend = factory(bridge)
            def fail(frame, unigram):
                resumed_model.query(frame, unigram)
                raise RuntimeError("native query failed before cursor commit")
            backend.query_forward = fail
            return backend
        resumed.backend_factory = broken_factory
        with pytest.raises(RuntimeError, match="before cursor commit"):
            resumed.step()
        assert resumed.completed_updates == 6 and resumed.boundary.failed and not resumed.boundary.busy
        with pytest.raises((RuntimeError, ValueError), match="boundary|fail"):
            resumed.save(tmp_path / "failed-native.pt")
        assert not (tmp_path / "failed-native.pt").exists()
        assert adapter._read.get() is None and not resumed_model.head._forward_pre_hooks
        resumed.backend_factory = factory
        resumed.restore(saved)
        assert not resumed.boundary.failed and resumed.completed_updates == 4
        assert asdict(resumed.step()) == expected[0]
