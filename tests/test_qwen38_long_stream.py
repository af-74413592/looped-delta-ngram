"""CPU TBPTT boundaries, persistent slots/clocks, and atomic complete resume."""
import copy
from dataclasses import asdict, replace
import random

import numpy as np
import pytest
import torch
from torch import nn

from looped_delta_ngram.train.qwen38.backend import NativeTrainingBackend, NativeTrajectoryState, SourceFraming
from looped_delta_ngram.train.qwen38.checkpoint import _content_sha256
from looped_delta_ngram.train.qwen38.long_stream import (
    FrozenLongStreamPlan, LongStreamTrainingSession, detach_trajectory_state,
    restore_trajectory_state, split_trajectory, trajectory_state_dict,
)
from looped_delta_ngram.train.qwen38.online import BudgetPopulation, OnlinePolicy
from looped_delta_ngram.train.qwen38.retrieval import V75ReadoutGate
from looped_delta_ngram.train.qwen38.schedule import QueryBlock, QueryResult, Trajectory, UpdatePlan, WriteBlock
from looped_delta_ngram.train.qwen38.writer import BankWriteEvents, TwoBankWriteEvents
from test_qwen38_runner import equal_tree


@pytest.fixture(autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def seed():
    random.seed(411)
    np.random.seed(412)
    torch.manual_seed(413)


def policy():
    return OnlinePolicy("b" * 64, (BudgetPopulation("joint", ("native", "unigram"), .5),),
                        kappa=1024., readout="v75_slots")


class ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.target = nn.Parameter(torch.tensor([1.4, .4]))
        self.score = nn.Parameter(torch.tensor([.1, -.1]))
        self.gate = V75ReadoutGate(4, hidden_size=4)


class ToyBackend(NativeTrainingBackend):
    """Real boundary binding and memory equations, small deterministic reader."""
    def __init__(self, model, bridge, *, log=None):
        self.model, self.bridge, self.log = model, bridge, log
        self.policy, self.device = policy(), torch.device("cpu")
        self.framing = SourceFraming((6,), (7,), 3, True)
        self._owners, self._initial_states, self._initial_states_set = {}, {}, False
        self._next_owner, self._binding = 0, object()

    def source_batch(self, inputs):
        assert not torch.is_grad_enabled()
        return tuple(.01 * (random.random() + float(np.random.random()) + float(torch.rand(()))) for _ in inputs)

    def write_batch(self, inputs, encoded):
        result = []
        for item, noise in zip(inputs, encoded):
            state = self._state(item)
            owner = torch.tensor([state.owner_id])
            feature = torch.tensor([[1., noise, .2, .3]])
            codes = self.model.gate.encode(feature)
            rows = []
            for index, (name, width) in enumerate((("native", 160), ("unigram", 2560))):
                base = torch.full((1, width), 1. if index == 0 else 0.)
                rows.append(BankWriteEvents(name, owner, torch.tensor([1 if index == 0 else 0]),
                    (self.model.target[index] + noise).expand(1, width),
                    self.model.score[index].reshape(1), base))
            controller = state.memory.controllers.get((state.owner_id, "joint"))
            block = 0 if controller is None else controller.ledger.block_count
            memory = state.memory.apply_block(TwoBankWriteEvents(owner, *rows),
                block_indices={state.owner_id: block}, prior_probabilities={("native", 1): .1, ("unigram", 0): .1},
                prior_contract_sha256=self.policy.frequency_contract_sha256,
                event_codes={"native": codes, "unigram": codes}).state
            history = (state.source_history + item.block.token_ids)[-self.framing.history_tokens:]
            following = replace(state, memory=memory, source_history=history)
            if self.log is not None:
                self.log.append(following)
            result.append(following)
        return tuple(result)

    def query_batch(self, inputs):
        results = []
        for item in inputs:
            state = self._state(item)
            ticket = None if self.bridge is None else self.bridge.prepare_query(state.memory.reader_payload())
            view = state.memory.reader_view(None if ticket is None else ticket.reader_payload)
            value = 0
            for name, row in (("native", 1), ("unigram", 0)):
                contribution = view.contextual_read(name, torch.tensor([state.owner_id]), torch.tensor([row]),
                                                     torch.tensor([[.2, .4, .1, .3]]), self.model.gate)
                value = value + contribution[0, :2].sum()
            loss = (value - .8).square() * item.block.target_count
            results.append(QueryResult(loss, item.block.target_count))
        return tuple(results)


def frozen_plan(cycles=2, *, writes=2, second_query_only=False, long_one_owner=False):
    query = QueryBlock((0, 1), (-100, 1))
    windows = []
    for index in range(cycles * 5):
        kind = "raw" if index % 5 == 4 else "qa"
        owners = ("raw",) if kind == "raw" else ("a", "b", "c", "d")
        trajectories = []
        for lane, owner in enumerate(owners):
            count = 0 if second_query_only and index == 1 else writes
            if long_one_owner and (lane or kind == "raw"):
                count = 0
            operations = (WriteBlock((index, lane)),) * count + (query,)
            trajectories.append(Trajectory(owner, operations, owner + "-world"))
        windows.append(UpdatePlan(kind, tuple(trajectories)))
    return FrozenLongStreamPlan(tuple(windows), max(1, writes))


def session(mode="streaming", *, plan=None, model=None, log=None, manifest=None):
    model = ToyModel() if model is None else model
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    return LongStreamTrainingSession(model, optimizer, plan or frozen_plan(), policy=policy(), history_tokens=3,
        backend_factory=lambda bridge: ToyBackend(model, bridge, log=log),
        manifest=manifest or {"fixture": "real_memory_toy_reader", "data": "frozen_explicit_windows"},
        backward_mode=mode, query_batch_size=1, clip_norm=.5, include_cuda_rng=False)


@pytest.mark.parametrize("mode", ["direct", "adjoint", "streaming"])
def test_full_resume_matches_parameters_adam_rng_and_all_persistent_fields(tmp_path, mode):
    seed()
    reference = session(mode)
    summaries = [asdict(reference.step()) for _ in range(7)]
    expected_model = copy.deepcopy(reference.module.state_dict())
    expected_adam = copy.deepcopy(reference.optimizer.state_dict())
    expected_states = {key: trajectory_state_dict(value) for key, value in reference.states.items()}
    expected_rng = (random.random(), float(np.random.random()), torch.rand(3))
    seed()
    run = session(mode)
    observed = [asdict(run.step()) for _ in range(4)]
    path = run.save(tmp_path / "before_raw.pt")
    assert torch.load(path, weights_only=True)["boundary_state"]["completed_updates"] == 4
    restored = session(mode)
    restored.restore(path)
    observed += [asdict(restored.step()) for _ in range(3)]
    assert observed == summaries
    equal_tree(restored.module.state_dict(), expected_model)
    equal_tree(restored.optimizer.state_dict(), expected_adam)
    equal_tree({key: trajectory_state_dict(value) for key, value in restored.states.items()}, expected_states)
    assert random.random() == expected_rng[0] and float(np.random.random()) == expected_rng[1]
    assert torch.equal(torch.rand(3), expected_rng[2])
    assert all(parameter.grad is None for parameter in restored.module.parameters())


@pytest.mark.parametrize("mode", ["direct", "streaming"])
def test_query_only_next_window_cannot_train_prior_writes_but_reader_still_trains(mode):
    seed()
    run = session(mode, plan=frozen_plan(second_query_only=True))
    run.step()
    model = run.module
    target_before = model.target.detach().clone()
    target_slot_before = copy.deepcopy(run.optimizer.state[model.target])
    gate_steps = run.optimizer.state[model.gate.query_projection.weight]["step"].clone()
    assert target_slot_before["step"] == 1
    for state in run.states.values():
        assert all(not tensor.requires_grad and tensor.grad_fn is None for tensor in state.memory.reader_payload().values())
        assert not state.memory.native.scores.requires_grad
    run.step()
    assert torch.equal(model.target, target_before)
    equal_tree(run.optimizer.state[model.target], target_slot_before)
    assert run.optimizer.state[model.gate.query_projection.weight]["step"] == gate_steps + 1
    assert all(controller.ledger.block_count == 2 for state in run.states.values()
               for controller in state.memory.controllers.values())


def test_paused_owners_keep_exact_numerical_state_and_numeric_namespace():
    seed()
    run = session()
    for _ in range(4):
        run.step()
    before = {key: trajectory_state_dict(value) for key, value in run.states.items()}
    run.step()  # A new raw owner must reserve IDs of all four paused QA owners.
    assert run.states["raw"].owner_id == 4
    for key, state in before.items():
        equal_tree(trajectory_state_dict(run.states[key]), state)
    run.step()
    assert {name: state.owner_id for name, state in run.states.items()} == {"a": 0, "b": 1, "c": 2, "d": 3, "raw": 4}
    assert run.states["a"].memory.controllers[(0, "joint")].ledger.block_count == 10
    assert run.states["raw"].memory.controllers[(4, "joint")].ledger.block_count == 2


@pytest.mark.parametrize("writes", [1, 2])
def test_detach_clones_values_scores_masks_and_pending_public_slots_without_aliases(writes):
    seed()
    log = []
    run = session(log=log, plan=frozen_plan(writes=writes))
    run.step()
    live = log[-1]
    detached = detach_trajectory_state(live)
    equal_tree(trajectory_state_dict(live), trajectory_state_dict(detached))
    for name, value in live.memory.reader_payload().items():
        other = detached.memory.reader_payload()[name]
        assert other.grad_fn is None and not other.requires_grad and value.data_ptr() != other.data_ptr()
    assert detached.memory.native.scores.data_ptr() != live.memory.native.scores.data_ptr()
    restored = restore_trajectory_state(trajectory_state_dict(detached), policy=policy(), history_tokens=3)
    equal_tree(trajectory_state_dict(restored), trajectory_state_dict(detached))


def test_failure_cannot_commit_or_publish_and_restore_recovers(tmp_path):
    seed()
    run = session()
    run.step()
    checkpoint = run.save(tmp_path / "good.pt")
    before = {key: trajectory_state_dict(value) for key, value in run.states.items()}
    class Broken(ToyBackend):
        def query_batch(self, inputs):
            torch.rand(2)
            raise RuntimeError("injected query failure")
    run.backend_factory = lambda bridge: Broken(run.module, bridge)
    with pytest.raises(RuntimeError, match="injected"):
        run.step()
    assert run.completed_updates == 1 and run.boundary.failed
    equal_tree({key: trajectory_state_dict(value) for key, value in run.states.items()}, before)
    with pytest.raises(ValueError, match="boundary"):
        run.save(tmp_path / "bad.pt")
    run.restore(checkpoint)
    run.backend_factory = lambda bridge: ToyBackend(run.module, bridge)
    assert run.step().completed_updates == 2


@pytest.mark.parametrize("field", ["owner", "clock", "history", "count", "slot", "cursor", "policy", "duplicate", "digest"])
def test_corrupt_or_rebound_state_is_rejected_before_mutation(tmp_path, field):
    seed()
    run = session()
    run.step()
    path = run.save(tmp_path / "original.pt")
    bundle = torch.load(path, weights_only=True)
    state = bundle["boundary_state"]["states"][0]
    if field == "owner":
        state["owner_id"] = 99
    elif field == "clock":
        state["controllers"][0]["state"]["ledger"]["block_count"] = 3
    elif field == "history":
        state["source_history"] = [99]
    elif field == "count":
        state["unigram"]["rows"]["counts"].fill_(9)
    elif field == "slot":
        state["unigram_retrieval"]["occurrence_block_ids"][0, 1] = 3
    elif field == "cursor":
        bundle["boundary_state"]["completed_updates"] = 0
    elif field == "policy":
        state["policy"]["kappa"] = 8.
    elif field == "duplicate":
        bundle["boundary_state"]["states"].append(copy.deepcopy(state))
    else:
        state["native"]["scores"][0] += 1
    if field != "digest":
        bundle["payload_sha256"] = _content_sha256({key: value for key, value in bundle.items() if key != "payload_sha256"})
    bad = tmp_path / "corrupt.pt"
    torch.save(bundle, bad)
    destination = session()
    before_model = copy.deepcopy(destination.module.state_dict())
    before_rng = torch.get_rng_state().clone()
    with pytest.raises(ValueError):
        destination.restore(bad)
    equal_tree(destination.module.state_dict(), before_model)
    assert destination.completed_updates == 0 and not destination.states and not destination.optimizer.state
    assert torch.equal(torch.get_rng_state(), before_rng)


def test_explicit_window_builder_preserves_queries_blocks_and_owner():
    query = QueryBlock((1, 2), (-100, 2))
    original = Trajectory("owner", (WriteBlock((1,)), query, WriteBlock((2,)), query, query, WriteBlock((3,))), "world")
    windows = split_trajectory(original, max_write_blocks=1)
    assert len(windows) == 3 and all(window.id == "owner" and window.world_id == "world" for window in windows)
    assert tuple(operation for window in windows for operation in window.operations) == original.operations
    assert [len(window.operations) for window in windows] == [2, 3, 1]
    with pytest.raises(ValueError, match="cap"):
        FrozenLongStreamPlan(frozen_plan().windows, 1)
    with pytest.raises(ValueError, match="cycles"):
        FrozenLongStreamPlan(frozen_plan().windows[:-1], 2)
    changed = list(frozen_plan().windows)
    changed[1] = replace(changed[1], kind="raw")
    with pytest.raises(ValueError, match="four QA"):
        FrozenLongStreamPlan(tuple(changed), 2)


@pytest.mark.parametrize("operations", [(), (WriteBlock((1,)),), (QueryBlock((1, 2), (-100, -100)),)])
def test_training_windows_cannot_claim_update_mix_without_supervised_targets(operations):
    windows = list(frozen_plan().windows)
    windows[0] = replace(windows[0], trajectories=tuple(
        replace(trajectory, operations=operations) for trajectory in windows[0].trajectories))
    with pytest.raises(ValueError, match="actual supervised query targets"):
        FrozenLongStreamPlan(tuple(windows), 2)


def test_long_clock_crosses_1024_without_changing_kappa_or_resetting_history():
    # This exercises actual writes/slots/budget across four TBPTT windows. It
    # does not claim that a full model ran on 131k tokens or validate GPU memory.
    seed()
    run = session(plan=frozen_plan(cycles=1, writes=257, long_one_owner=True))
    for _ in range(4):
        run.step()
    state = run.states["a"]
    controller = state.memory.controllers[(0, "joint")]
    assert controller.ledger.block_count == 1028 and controller.ledger.kappa == 1024.
    assert dict(controller.ledger.counts) == {("native", 1): 1028, ("unigram", 0): 1028}
    assert controller.last_q is not None
    assert state.memory.unigram.rows.counts.tolist() == [1028]
    assert state.memory.unigram_retrieval.occurrence_block_ids.tolist() == [[1026, 1027]]
    frequency = controller.ledger.estimate((("unigram", 0),), torch.tensor([.1], dtype=torch.float64))
    assert frequency.posterior.item() == pytest.approx((1024 * .1 + 1028) / (1024 + 1028))
    assert all(value.grad_fn is None for value in state.memory.reader_payload().values())


def test_actual_native_adapter_rebinds_persistent_memory_across_complete_cycle():
    from test_qwen38_backend import TinyBinding, backend_arguments, policy as mixed_policy
    from test_qwen38_native_bridge import adapter_context
    native = pytest.importorskip("delta_ngram.qwen38_native")
    layout = native.Qwen38PLELayout(tuple(4 * head for head in range(16)), (4,) * 16)
    seed()
    model = TinyBinding()
    query = QueryBlock((0, 1, 2), (-100, -100, 2))
    plans = []
    for index in range(5):
        kind = "raw" if index == 4 else "qa"
        names = ("raw",) if kind == "raw" else ("a", "b", "c", "d")
        plans.append(UpdatePlan(kind, tuple(Trajectory(name, (WriteBlock((0, 1)), query)) for name in names)))
    with adapter_context(model.ple, layout) as adapter:
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=.001)
        run = LongStreamTrainingSession(model, optimizer, FrozenLongStreamPlan(tuple(plans), 1),
            policy=mixed_policy(100.), history_tokens=2,
            backend_factory=lambda bridge: NativeTrainingBackend(**backend_arguments(model, adapter,
                bridge=bridge, policy=mixed_policy(100.))),
            manifest={"fixture": "real_optional_adapter_cpu"}, backward_mode="streaming",
            query_batch_size=1, clip_norm=1., include_cuda_rng=False)
        for _ in range(5):
            run.step()
        assert any(call["unigram"].count_nonzero() for call in model.source_calls[4:])
        assert run.states["a"].memory.controllers[(0, "shared")].ledger.block_count == 4
        assert run.states["raw"].owner_id == 4
        with pytest.raises(StopIteration):
            run.step()
        assert not run.boundary.failed
