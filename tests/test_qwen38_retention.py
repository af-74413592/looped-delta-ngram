"""Within-update retention ordering, alignment and CPU writer continuation."""
import copy
from dataclasses import FrozenInstanceError, asdict, replace
import hashlib
import json
import random

import numpy as np
import pytest
import torch

from looped_delta_ngram.train.qwen38.adjoint import (
    DirectBackward, MultiTensorAdjointBridge, StreamingAdjointBackward,
)
from looped_delta_ngram.train.qwen38.frequency import ExposureLedger
from looped_delta_ngram.train.qwen38.retention import (
    RetentionCurriculum, RetentionObservation, RetentionQuery, RetentionStreamRecipe,
    RetentionTask, RetentionUpdateStream, build_retention_update,
)
from looped_delta_ngram.train.qwen38.runner import TrainingSession
from looped_delta_ngram.train.qwen38.schedule import (
    QueryBlock, QueryResult, WriteBlock, execute_update, run_optimizer_update,
)
from test_qwen38_writer_training import ComponentBackend, ComponentModel, assert_close_nested


@pytest.fixture(scope="module", autouse=True)
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def specification():
    return dict(owner_id="long-owner",
        tasks=(RetentionTask("a", ((10,) * 129, (11,))),
               RetentionTask("b", ((20,) * 130,)), RetentionTask("c", ((30,),))),
        queries=(RetentionQuery("a1", "a", (101,), (111, 112)),
                 RetentionQuery("a2", "a", (102,), (113,)),
                 RetentionQuery("b1", "b", (201, 202), (211, 212, 213)),
                 RetentionQuery("c1", "c", (301,), (311,))),
        observations=(RetentionObservation("at-a", "a", ("a1",)),
                      RetentionObservation("at-b", "b", ("b1", "a1", "a1")),
                      RetentionObservation("at-c", "c", ("a2", "b1", "c1"))))


def test_sources_queries_references_and_repeated_target_denominator_are_aligned():
    inputs = specification()
    result = build_retention_update(**inputs)
    trajectory, = result.plan.trajectories
    assert trajectory.id == "long-owner" and trajectory.world_id is None
    assert result.plan.kind == "qa"
    assert [len(op.token_ids) for op in trajectory.operations if isinstance(op, WriteBlock)] == [128, 1, 1, 128, 2, 1]
    assert [item.operation_index for item in result.write_alignment] == [0, 1, 2, 4, 5, 9]
    assert [(item.task_id, item.source_block_index, item.chunk_index, item.token_start, item.token_stop)
            for item in result.write_alignment[:3]] == [
                ("a", 0, 0, 0, 128), ("a", 0, 1, 128, 129), ("a", 1, 0, 0, 1)]
    assert [(item.task_id, item.operation_boundary, item.written_blocks)
            for item in result.task_boundaries] == [("a", 3, 3), ("b", 6, 5), ("c", 10, 6)]
    assert [item.query_id for item in result.query_alignment] == ["a1", "b1", "a1", "a1", "a2", "b1", "c1"]
    assert [item.operation_index for item in result.query_alignment] == [3, 6, 7, 8, 10, 11, 12]
    definitions = {item.id: item for item in inputs["queries"]}
    for item in result.query_alignment:
        definition = definitions[item.query_id]
        block = trajectory.operations[item.operation_index]
        assert isinstance(block, QueryBlock)
        # No earlier or later source, another query, or another task's target is appended.
        assert block.input_ids == definition.prompt_ids + definition.target_ids
        assert block.labels == (-100,) * len(definition.prompt_ids) + definition.target_ids
        assert item.target_count == len(definition.target_ids)
        assert item.reference_id == f"after-task:{definition.task_id}"
    repeated = result.query_alignment[2:4]
    assert [(item.observation_id, item.query_index) for item in repeated] == [("at-b", 1), ("at-b", 2)]
    assert all(item.task_id == "a" and item.after_task_id == "b" for item in repeated)
    assert all((item.reference_operation_boundary, item.reference_written_blocks,
                item.observed_written_blocks) == (3, 3, 5) for item in repeated)
    assert result.plan.target_count == sum(item.target_count for item in result.query_alignment) == 14


class CountStateBackend:
    def __init__(self):
        self.created, self.source_reads, self.query_reads = [], [], []

    def create_state(self, owner_id):
        self.created.append(owner_id)
        return 0

    def source_batch(self, inputs):
        self.source_reads.extend(item.state for item in inputs)
        return tuple(None for _ in inputs)

    def write_batch(self, inputs, encoded):
        return tuple(item.state + 1 for item in inputs)

    def query_batch(self, inputs):
        self.query_reads.extend((item.block.input_ids, item.state) for item in inputs)
        return tuple(QueryResult(float(item.state * item.block.target_count), item.block.target_count)
                     for item in inputs)


def test_old_task_queries_read_later_written_state_without_reset_or_query_writes():
    result = build_retention_update(**specification())
    backend = CountStateBackend()
    execution = execute_update(result.plan, backend)
    assert backend.created == ["long-owner"]
    assert backend.source_reads == [0, 1, 2, 3, 4, 5]
    assert [count for _, count in backend.query_reads] == [3, 5, 5, 5, 6, 6, 6]
    assert backend.query_reads[0][0] == backend.query_reads[2][0] == backend.query_reads[3][0]
    assert execution.final_states == (("long-owner", 6),)
    assert execution.target_count == 14
    expected_loss = sum(item.observed_written_blocks * item.target_count for item in result.query_alignment)
    assert execution.loss_sum == expected_loss
    assert execution.normalized_loss == expected_loss / 14


def test_multiple_observations_after_same_task_keep_declared_order():
    inputs = specification()
    inputs["observations"] = (
        RetentionObservation("late-one", "b", ("a2", "b1")),
        RetentionObservation("late-two", "b", ("b1", "a1")),
    )
    result = build_retention_update(**inputs)
    assert [item.query_id for item in result.query_alignment] == ["a2", "b1", "b1", "a1"]
    assert [item.observation_id for item in result.query_alignment] == ["late-one"] * 2 + ["late-two"] * 2
    assert all(item.observed_written_blocks == 5 for item in result.query_alignment)


@pytest.mark.parametrize("change,error", [
    (lambda data: data.update(tasks=()), "tasks"),
    (lambda data: data.update(queries=()), "queries"),
    (lambda data: data.update(observations=()), "observations"),
    (lambda data: data.update(tasks=(data["tasks"][0],) * 2), "unique"),
    (lambda data: data.update(queries=(data["queries"][0],) * 2), "unique"),
    (lambda data: data.update(observations=(data["observations"][0],) * 2), "unique"),
    (lambda data: data.update(queries=(replace(data["queries"][0], task_id="missing"),)), "unknown task"),
    (lambda data: data.update(observations=(RetentionObservation("x", "missing", ("a1",)),)), "unknown after-task"),
    (lambda data: data.update(observations=(RetentionObservation("x", "a", ("missing",)),)), "unknown query"),
    (lambda data: data.update(observations=(RetentionObservation("x", "a", ("b1",)),)), "future task"),
    (lambda data: data.update(observations=tuple(reversed(data["observations"]))), "order"),
    (lambda data: data.update(owner_id=" "), "owner_id"),
])
def test_invalid_id_references_future_queries_and_reordered_observations_rejected(change, error):
    inputs = specification()
    change(inputs)
    with pytest.raises(ValueError, match=error):
        build_retention_update(**inputs)


@pytest.mark.parametrize("factory", [
    lambda: RetentionTask("", ((1,),)),
    lambda: RetentionTask("a", ()),
    lambda: RetentionTask("a", ((),)),
    lambda: RetentionTask("a", ((True,),)),
    lambda: RetentionTask("a", None),
    lambda: RetentionQuery("q", "a", (), (1,)),
    lambda: RetentionQuery("q", "a", (1,), (-1,)),
    lambda: RetentionQuery("q", "a", (1,), "12"),
    lambda: RetentionObservation("o", "a", ()),
    lambda: RetentionObservation("o", "a", "query"),
    lambda: RetentionObservation("o", "a", (True,)),
])
def test_records_reject_empty_or_invalid_tokens_and_ids(factory):
    with pytest.raises(ValueError):
        factory()


def test_tokens_and_manifest_are_frozen_and_hashes_bind_content_ids_order_and_boundaries():
    source, prompt, target, scheduled = [[1, 2]], [3], [4], ["q"]
    task = RetentionTask("a", source)
    query = RetentionQuery("q", "a", prompt, target)
    observation = RetentionObservation("o", "a", scheduled)
    inputs = dict(owner_id="owner", tasks=[task], queries=[query], observations=[observation])
    before = random.getstate()
    result = build_retention_update(**inputs)
    source[0].append(5); prompt.append(5); target.append(5); scheduled.append("q")
    assert task.source_blocks == ((1, 2),) and query.prompt_ids == (3,) and query.target_ids == (4,)
    assert observation.query_ids == ("q",)
    assert build_retention_update(**inputs) == result
    assert random.getstate() == before
    canonical = json.dumps(result.manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    assert result.manifest_sha256 == hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    manifest = result.manifest
    manifest["tasks"][0]["source_blocks"][0][0] = 999
    assert result.manifest["tasks"][0]["source_blocks"] == [[1, 2]]
    with pytest.raises(FrozenInstanceError):
        result.query_alignment[0].target_count = 99
    changes = (
        dict(owner_id="other"),
        dict(tasks=[RetentionTask("a", ((1,), (2,)))]),
        dict(tasks=[RetentionTask("a", ((1, 9),))]),
        dict(queries=[replace(query, target_ids=(9,))]),
        dict(observations=[replace(observation, id="another")]),
        dict(observations=[replace(observation, query_ids=("q", "q"))]),
    )
    for change in changes:
        assert build_retention_update(**(inputs | change)).manifest_sha256 != result.manifest_sha256
    two = dict(owner_id="owner",
        tasks=[RetentionTask("a", ((1,),)), RetentionTask("b", ((2,),))],
        queries=[query, RetentionQuery("qb", "b", (5,), (6,))],
        observations=[RetentionObservation("o", "b", ("q", "qb"))])
    reference = build_retention_update(**two)
    assert build_retention_update(**(two | {"observations": [RetentionObservation("o", "b", ("qb", "q"))]})).manifest_sha256 != reference.manifest_sha256
    assert build_retention_update(**(two | {"queries": list(reversed(two["queries"]))})).manifest_sha256 != reference.manifest_sha256
    # Change task order while keeping the after-last-task schedule causal.
    assert build_retention_update(**(two | {"tasks": list(reversed(two["tasks"])),
        "observations": [RetentionObservation("o", "a", ("q", "qb"))]})).manifest_sha256 != reference.manifest_sha256


def test_more_than_kappa_blocks_share_one_uninterrupted_exposure_clock():
    result = build_retention_update(owner_id="long-owner",
        tasks=(RetentionTask("old", ((1,),) * 1025), RetentionTask("new", ((2,),) * 3)),
        queries=(RetentionQuery("old-q", "old", (3,), (4,)), RetentionQuery("new-q", "new", (5,), (6,))),
        observations=(RetentionObservation("old-reference", "old", ("old-q",)),
                      RetentionObservation("retention", "new", ("old-q", "new-q"))))
    ledger = ExposureLedger.empty("a" * 64, kappa=1024)
    clocks = []
    writes = iter(result.write_alignment)
    for operation in result.plan.trajectories[0].operations:
        if isinstance(operation, WriteBlock):
            aligned = next(writes)
            ledger = ledger.observe_block((("unigram", token) for token in operation.token_ids),
                                          block_index=aligned.block_index)
        else:
            clocks.append(ledger.block_count)
    assert clocks == [1025, 1028, 1028]
    assert ledger.block_count == 1028 and ledger.counts == {("unigram", 1): 1025, ("unigram", 2): 3}
    assert [item.observed_written_blocks for item in result.query_alignment] == clocks
    assert result.query_alignment[-2].reference_written_blocks == 1025
    assert result.plan.target_count == 3 and len(result.plan.trajectories) == 1


class ObservedComponentBackend(ComponentBackend):
    def __init__(self, model, *, bridge=None):
        super().__init__(model, bridge=bridge)
        self.query_clocks = []

    def query_batch(self, inputs):
        self.query_clocks.extend(item.state.controllers[(self.owners[item.owner_id], "joint")].ledger.block_count
                                 for item in inputs)
        return super().query_batch(inputs)


def test_delayed_old_task_gradients_and_direct_streaming_optimizer_parity():
    result = build_retention_update(owner_id="shared-owner",
        tasks=(RetentionTask("a", ((1, 2, 3, 4), (4, 3, 2, 1))),
               RetentionTask("b", ((1, 3, 2, 4),)),
               RetentionTask("c", ((4, 2, 3, 1), (1, 2, 3, 4)))),
        queries=(RetentionQuery("qa", "a", (1, 2), (2, 3)),
                 RetentionQuery("qb", "b", (3,), (1,)),
                 RetentionQuery("qc", "c", (4, 1), (3, 2, 1))),
        observations=(RetentionObservation("after-b", "b", ("qa", "qb")),
                      RetentionObservation("after-c", "c", ("qa", "qb", "qc", "qa"))))
    torch.manual_seed(289)
    models = {"direct": ComponentModel()}
    models["streaming"] = copy.deepcopy(models["direct"])
    executions, optimizers, gradients = {}, {}, {}
    rng = torch.get_rng_state()
    for mode, model in models.items():
        torch.set_rng_state(rng)
        bridge = None if mode == "direct" else MultiTensorAdjointBridge()
        backend = ObservedComponentBackend(model, bridge=bridge)
        optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad),
                                     lr=.001, weight_decay=.01, foreach=False)
        recipe = DirectBackward() if bridge is None else StreamingAdjointBackward(bridge, query_batch_size=1)
        applied = run_optimizer_update(result.plan, backend, optimizer, backward=recipe, clip_norm=.03)
        assert backend.owners == {"shared-owner": 0}
        assert backend.query_clocks == [3, 3, 5, 5, 5, 5]
        assert applied.execution.target_count == 11
        assert applied.execution.write_blocks == 5 and applied.execution.query_blocks == 6
        assert applied.optimizer_step_applied
        # No query occurs at the first task's reference: these gradients must
        # pass through later task writes, not an early query or saved leaf.
        first_owner, first_state = backend.history[0]
        assert first_owner == 0
        for bank in (first_state.native.rows, first_state.unigram.rows):
            assert bank.delta.grad is not None and bank.delta.grad.abs().sum() > 0
        for bank_name in ("native", "unigram"):
            writer = getattr(model.writer, bank_name)
            assert writer.target[-1].weight.grad.abs().sum() > 0
            assert writer.score[-1].weight.grad.abs().sum() > 0
        assert all(hidden.grad is None for hidden in backend.hidden_leaves)
        if bridge is not None:
            assert all(ticket.released for ticket in backend.tickets)
            assert applied.backward_report["history_backward_calls"] == 1
            assert applied.backward_report["query_backward_calls"] == 6
            assert not applied.execution.normalized_loss.requires_grad
        executions[mode], optimizers[mode] = applied, optimizer
        gradients[mode] = {name: None if parameter.grad is None else parameter.grad.detach().clone()
                           for name, parameter in model.named_parameters()}
        if mode == "direct":
            next_rng = torch.get_rng_state()
        else:
            assert torch.equal(torch.get_rng_state(), next_rng)
    assert_close_nested(executions["direct"].execution.loss_sum, executions["streaming"].execution.loss_sum)
    assert executions["direct"].gradient_norm == pytest.approx(executions["streaming"].gradient_norm, rel=6e-5)
    assert_close_nested(gradients["direct"], gradients["streaming"])
    assert_close_nested(models["direct"].state_dict(), models["streaming"].state_dict())
    assert_close_nested(optimizers["direct"].state_dict(), optimizers["streaming"].state_dict())


def curriculum(count=5):
    return RetentionCurriculum(tuple(build_retention_update(owner_id="reused-plan-owner",
        tasks=(RetentionTask("a", ((1, 2, 3, 4), (4, 3, 2, 1))),
               RetentionTask("b", ((1, 3, 2, 4), (2, 3, 4, 1)))),
        queries=(RetentionQuery("qa", "a", (1, 2), (index % 6 + 1,)),
                 RetentionQuery("qb", "b", (3, 4), (index % 6 + 1, 2))),
        observations=(RetentionObservation("reference-a", "a", ("qa",)),
                      RetentionObservation("after-b", "b", ("qa", "qb"))))
        for index in range(count)))


def stream_recipe(*, seed=17, order="shuffle_each_epoch", exhaustion="cycle"):
    return RetentionStreamRecipe(seed=seed, order=order, exhaustion=exhaustion)


def test_curriculum_fixed_order_stop_and_commit_at_complete_update_boundary():
    data, recipe = curriculum(3), stream_recipe(order="fixed", exhaustion="stop")
    stream = RetentionUpdateStream(data, recipe)
    with pytest.raises(RuntimeError, match="peek"):
        stream.commit()
    for index, update in enumerate(data.updates):
        before = stream.state_dict()
        assert stream.peek() is update.plan and stream.peek() is update.plan
        assert stream.state_dict() == before and stream.completed_updates == index
        assert stream.commit() == index + 1
        with pytest.raises(RuntimeError, match="peek"):
            stream.commit()
    for candidate in (stream, RetentionUpdateStream.from_state_dict(data, recipe, stream.state_dict())):
        with pytest.raises(StopIteration):
            candidate.peek()
        with pytest.raises(RuntimeError, match="peek"):
            candidate.commit()
        assert candidate.state_dict()["cursor"] == {"records_consumed": 3, "epoch": 1, "offset": 0}


@pytest.mark.parametrize("boundary", [0, 1, 4, 5, 6, 12])
def test_retention_stream_pending_peek_restore_and_epoch_transition_are_exact(boundary):
    data, recipe = curriculum(), stream_recipe()
    stream = RetentionUpdateStream(data, recipe)
    for _ in range(boundary):
        stream.peek(); stream.commit()
    proposed = stream.peek()
    restored = RetentionUpdateStream.from_state_dict(data, recipe, json.loads(json.dumps(stream.state_dict())))
    assert restored.completed_updates == boundary and restored.peek() == proposed
    for _ in range(12):
        assert restored.peek() == stream.peek()
        restored.commit(); stream.commit()
        assert restored.state_dict() == stream.state_dict()


def test_epoch_shuffle_is_a_permutation_without_global_rng_and_fixed_cycles_repeat():
    data = curriculum()
    before = random.getstate(), np.random.get_state(), torch.get_rng_state().clone()
    stream = RetentionUpdateStream(data, stream_recipe())
    indices = {id(item.plan): index for index, item in enumerate(data.updates)}
    epochs = []
    for _ in range(4):
        epoch = []
        for _ in range(len(data.updates)):
            epoch.append(indices[id(stream.peek())]); stream.commit()
        epochs.append(epoch)
        assert sorted(epoch) == list(range(5))
    assert len({tuple(epoch) for epoch in epochs}) > 1
    fixed = RetentionUpdateStream(data, stream_recipe(order="fixed"))
    for index in range(12):
        assert fixed.peek() is data.updates[index % 5].plan
        fixed.commit()
    assert random.getstate() == before[0]
    after_numpy = np.random.get_state()
    assert after_numpy[0] == before[1][0] and np.array_equal(after_numpy[1], before[1][1])
    assert after_numpy[2:] == before[1][2:]
    assert torch.equal(torch.get_rng_state(), before[2])


@pytest.mark.parametrize("field,value", [
    ("schema", "future"), ("extra", None), ("completed_updates", True),
    ("completed_updates", -1), ("completed_updates", 1),
    ("dataset_sha256", "0" * 64), ("recipe_sha256", "0" * 64),
    ("recipe", {}), ("cursor", {}),
    ("cursor", {"records_consumed": 0, "epoch": True, "offset": 0}),
    ("cursor", {"records_consumed": 0, "epoch": 0, "offset": 1}),
])
def test_retention_stream_rejects_malformed_or_inconsistent_checkpoint_cursor(field, value):
    data, recipe = curriculum(2), stream_recipe()
    state = RetentionUpdateStream(data, recipe).state_dict()
    state[field] = value
    with pytest.raises(ValueError):
        RetentionUpdateStream.from_state_dict(data, recipe, state)


def test_retention_restore_binds_actual_curriculum_order_recipe_and_finite_end():
    data, recipe = curriculum(3), stream_recipe()
    state = RetentionUpdateStream(data, recipe).state_dict()
    for changed_data, changed_recipe in (
        (RetentionCurriculum(tuple(reversed(data.updates))), recipe),
        (RetentionCurriculum(data.updates + (data.updates[0],)), recipe),
        (data, stream_recipe(seed=18)), (data, stream_recipe(order="fixed")),
        (data, stream_recipe(exhaustion="stop")),
    ):
        with pytest.raises(ValueError, match="identity"):
            RetentionUpdateStream.from_state_dict(changed_data, changed_recipe, state)
    state["recipe"]["seed"] = 18
    with pytest.raises(ValueError, match="content"):
        RetentionUpdateStream.from_state_dict(data, recipe, state)
    finite = stream_recipe(exhaustion="stop")
    state = RetentionUpdateStream(data, finite).state_dict()
    state.update(completed_updates=4, cursor={"records_consumed": 4, "epoch": 1, "offset": 1})
    with pytest.raises(ValueError, match="beyond"):
        RetentionUpdateStream.from_state_dict(data, finite, state)


def test_curriculum_freezes_input_sequence_and_rejects_forged_plan_alignment_or_manifest():
    source = list(curriculum(2).updates)
    data = RetentionCurriculum(source)
    source.reverse()
    assert data.updates == tuple(reversed(source))
    assert data.sha256 == RetentionCurriculum(data.updates).sha256
    with pytest.raises(FrozenInstanceError):
        data.updates = ()
    original = data.updates[0]
    for changed in (
        replace(original, plan=replace(original.plan, kind="raw")),
        replace(original, query_alignment=(replace(original.query_alignment[0], target_count=99),)),
        replace(original, manifest_sha256="0" * 64),
        replace(original, _manifest_json='{"schema":"future"}'),
    ):
        with pytest.raises(ValueError):
            RetentionCurriculum((changed,))
    with pytest.raises(ValueError):
        RetentionCurriculum(())
    stream = RetentionUpdateStream(data, stream_recipe())
    with pytest.raises(AttributeError):
        stream.completed_updates = 3
    with pytest.raises(AttributeError):
        stream.data = curriculum(3)
    state = stream.state_dict()
    state["recipe"]["seed"] = 99
    assert stream.recipe.seed == 17


@pytest.mark.parametrize("kwargs", [
    {"seed": True}, {"seed": -1}, {"order": "random"}, {"exhaustion": "skip"},
])
def test_retention_recipe_fields_are_explicit_and_strict(kwargs):
    with pytest.raises(ValueError):
        RetentionStreamRecipe(**({"seed": 0, "order": "fixed", "exhaustion": "stop"} | kwargs))
    with pytest.raises(TypeError):
        RetentionStreamRecipe(seed=0)


class RandomRetentionBackend(ObservedComponentBackend):
    def source_batch(self, inputs):
        encoded = super().source_batch(inputs)
        offset = .001 * (random.random() + float(np.random.random()))
        return tuple((ids, hidden + offset, observation) for ids, hidden, observation in encoded)


@pytest.mark.parametrize("mode", ["direct", "streaming"])
def test_training_session_long_update_checkpoint_resumes_next_independent_plan(tmp_path, mode):
    data = curriculum(2)
    recipe = stream_recipe(order="fixed", exhaustion="stop")

    def seed():
        random.seed(21)
        np.random.seed(22)
        torch.manual_seed(23)

    def session():
        model = ComponentModel()
        optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad),
                                     lr=.001, weight_decay=.01, foreach=False)
        backends = []

        def factory(bridge):
            backend = RandomRetentionBackend(model, bridge=bridge)
            backends.append(backend)
            return backend

        return TrainingSession(model, optimizer, RetentionUpdateStream(data, recipe),
            backend_factory=factory, manifest={"model": "component-fixture", "curriculum": "explicit-test"},
            backward_mode=mode, query_batch_size=1, clip_norm=.03, include_cuda_rng=False), backends

    seed()
    uninterrupted, backends = session()
    expected = [asdict(uninterrupted.step()) for _ in range(2)]
    expected_weights = copy.deepcopy(uninterrupted.module.state_dict())
    expected_optimizer = copy.deepcopy(uninterrupted.optimizer.state_dict())
    expected_rng = random.random(), float(np.random.random()), torch.rand(3)
    assert len(backends) == 2 and backends[0] is not backends[1]
    assert [backend.query_clocks for backend in backends] == [[2, 4, 4], [2, 4, 4]]
    assert all(backend.owners == {"reused-plan-owner": 0} for backend in backends)
    assert backends[0].history[0][1] is not backends[1].history[0][1]

    seed()
    interrupted, _ = session()
    observed = [asdict(interrupted.step())]
    path = interrupted.save(tmp_path / "retention-update-1.pt")
    assert interrupted.completed_updates == 1 and interrupted.stream.peek() is data.updates[1].plan
    random.random(); np.random.random(); torch.rand(7)
    resumed, restored_backends = session()
    resumed.restore(path)
    assert type(resumed.stream) is RetentionUpdateStream
    assert resumed.completed_updates == 1 and resumed.stream.peek() is data.updates[1].plan
    assert resumed.manifest["local_training_session"]["stream_recipe"]["schema"] == "qwen38_retention_stream_recipe_v1"
    observed.append(asdict(resumed.step()))
    assert restored_backends[0].query_clocks == [2, 4, 4]
    assert observed == expected
    assert_close_nested(resumed.module.state_dict(), expected_weights)
    assert_close_nested(resumed.optimizer.state_dict(), expected_optimizer)
    assert random.random() == expected_rng[0] and float(np.random.random()) == expected_rng[1]
    assert torch.equal(torch.rand(3), expected_rng[2])
    with pytest.raises(StopIteration):
        resumed.step()
    assert resumed.completed_updates == 2 and not resumed.boundary.failed
