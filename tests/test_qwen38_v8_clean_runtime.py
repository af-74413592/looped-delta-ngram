"""V8 clean ordinary-session and sparse-state boundaries, using CPU fixtures."""
from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest
import torch

from looped_delta_ngram.train.qwen38.backend import NativeTrajectoryState
from looped_delta_ngram.train.qwen38.long_stream import (
    FrozenLongStreamPlan, LongStreamTrainingSession, restore_trajectory_state, trajectory_state_dict,
)
from looped_delta_ngram.train.qwen38.online import OnlineMemory
from looped_delta_ngram.train.qwen38.runner import TrainingSession
from looped_delta_ngram.train.qwen38.schedule import QueryBlock, Trajectory, UpdatePlan
from test_qwen38_null_logging import stream
from test_qwen38_v75_integration import FixtureMcore
from test_qwen38_v8_clean_integration import addons, native_factory
from test_qwen38_writer_online import minimal_events, policy, priors


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def write_scores(memory, step, rows, scores):
    events = minimal_events([0] * len(rows), native_rows=[r + 1 for r in rows],
                            token_rows=rows, scores=torch.tensor(scores))
    codes = None
    if memory.policy.readout == "v75_slots":
        codes = {name: torch.ones(len(rows), 64) for name in ("native", "unigram")}
    return memory.apply_block(events, block_indices={0: step}, prior_probabilities=priors(events, memory),
                              prior_contract_sha256=memory.policy.frequency_contract_sha256, event_codes=codes).state


@pytest.mark.parametrize("readout", ["v8_clean", "v75_slots", "mixed"])
def test_scores_follow_the_readout_policy_and_only_advance_on_writes(readout):
    memory = OnlineMemory.empty(replace(policy(), readout=readout))
    # Logical row 5 receives three block means: 3, 11, 0. The number of events varies.
    memory = write_scores(memory, 0, [5, 5, 7], [1., 5., -2.])
    untouched = {}
    for name, offset in (("native", 0.), ("unigram", .3)):
        bank = getattr(memory, name)
        torch.testing.assert_close(bank.scores, torch.tensor([3., -2.]) + offset)
        untouched[name] = bank.scores[1].clone()
    # Inserting a lower row changes the sorted position of the retained rows.
    for step, rows, scores in ((1, [1, 5], [8., 11.]), (2, [5, 5, 5], [2., -2., 0.])):
        memory = write_scores(memory, step, rows, scores)
        means = [3., 11., 0.][:step + 1]
        for name, offset in (("native", 0.), ("unigram", .3)):
            bank = getattr(memory, name)
            if readout == "v8_clean":
                alpha = .98 if name == "native" else 1.
                weights = [alpha ** k for k in reversed(range(len(means)))]
                expected = sum(s * w for s, w in zip(means, weights)) / sum(weights)
            else:
                expected = means[-1]
            torch.testing.assert_close(bank.scores, torch.tensor([8., expected, -2.]) + offset)
            assert torch.equal(bank.scores[2], untouched[name])
            assert bank.rows.counts.tolist() == [1, step + 1, 1]


def test_clean_score_restarts_at_the_first_block_mean_after_physical_pruning():
    memory = OnlineMemory.empty(replace(policy(.04, separate=True), readout="v8_clean"))
    memory = write_scores(memory, 0, [0], [2.])
    memory = write_scores(memory, 1, [0], [4.])
    assert memory.native.rows.counts.tolist() == memory.unigram.rows.counts.tolist() == [2]
    memory = write_scores(memory, 2, [1], [30.])
    assert memory.native.rows.row_ids.tolist() == [2]
    assert memory.unigram.rows.row_ids.tolist() == [1]
    memory = write_scores(memory, 3, [0], [100.])
    for bank, row, score in ((memory.native, 1, 100.), (memory.unigram, 0, 100.3)):
        assert bank.rows.row_ids.tolist() == [row]
        assert bank.rows.counts.tolist() == [1]
        assert torch.equal(bank.scores, torch.tensor([score]))


def test_v8_clean_per_block_updates_and_read_state_cross_version_rejection():
    clean = replace(policy(), readout="v8_clean")
    memory = OnlineMemory.empty(clean)
    for index, value in enumerate((3., 5., 10.)):
        events = minimal_events([0, 0], value=value)
        memory = memory.apply_block(events, block_indices={0: index}, prior_probabilities=priors(events),
            prior_contract_sha256=clean.frequency_contract_sha256).state
    assert memory.native.rows.counts.tolist() == memory.unigram.rows.counts.tolist() == [3]
    # The fixture's frozen native T0 is 0.5. Duplicate events within a block count once.
    expected_native = .02 * (.98**2 * 2.5 + .98 * 4.5 + 9.5)
    torch.testing.assert_close(memory.native.rows.delta, torch.full((1, 160), expected_native))
    torch.testing.assert_close(memory.unigram.rows.delta, torch.full((1, 2560), 6.))
    record = trajectory_state_dict(NativeTrajectoryState("qa", 0, memory, (), object()))
    assert set(record) == {"schema", "policy", "owner_name", "owner_id", "source_history",
                           "native", "unigram", "controllers"}
    restored = restore_trajectory_state(record, policy=clean, history_tokens=0)
    assert restored.memory.native.rows.delta.grad_fn is None
    assert (restored.memory.memory.alpha, restored.memory.memory.unigram_alpha) == (.98, 1.)
    latest_block_only = {**record, "schema": "qwen38_v8_clean_detached_long_stream_state_v1"}
    with pytest.raises(ValueError, match="schema"):
        restore_trajectory_state(latest_block_only, policy=clean, history_tokens=0)
    for readout in ("v75_slots", "mixed"):
        old_policy = replace(clean, readout=readout)
        with pytest.raises(ValueError, match="schema"):
            restore_trajectory_state(record, policy=old_policy, history_tokens=0)
        old_record = trajectory_state_dict(NativeTrajectoryState("qa", 0, OnlineMemory.empty(old_policy), (), object()))
        with pytest.raises(ValueError, match="schema"):
            restore_trajectory_state(old_record, policy=clean, history_tokens=0)
    with pytest.raises(ValueError, match="fields"):
        restore_trajectory_state({**record, "native_retrieval": None}, policy=clean, history_tokens=0)
    with pytest.raises(ValueError, match="gate"):
        restored.memory.reader_view().read_unigram(torch.tensor([0]), torch.tensor([0]), gamma=torch.ones(1))


def test_fresh_training_session_uses_exact_adjoint_and_binds_clean_method(monkeypatch, tmp_path):
    module = addons()
    with native_factory(FixtureMcore()) as (factory, online_policy):
        def unused(*args, **kwargs):
            pytest.fail("clean training called an occurrence-code encoder")
        monkeypatch.setattr(module.writer, "event_code_inputs", unused)
        def session(*, selected_policy=online_policy, manifest=None, **kwargs):
            return TrainingSession(module, torch.optim.SGD(module.parameters(), lr=.001), stream(),
                backend_factory=lambda bridge: factory(module, bridge=bridge), policy=selected_policy,
                manifest=manifest or {"fixture": "v8-clean"},
                backward_mode="adjoint", query_batch_size=1, clip_norm=.1, include_cuda_rng=False, **kwargs)
        with pytest.raises(ValueError, match="expert"):
            session(expert_contract={"validation": True})
        with pytest.raises(ValueError, match="online_policy"):
            session(selected_policy=None)
        changed = replace(online_policy, frequency_contract_sha256="e" * 64)
        with pytest.raises(ValueError, match="manifest"):
            session(selected_policy=changed, manifest={"online_policy": asdict(online_policy)})
        run = session()
        assert run.manifest["local_training_session"]["v8_clean_method"] == module.contract()
        assert not any("null" in key for key in run.initial_diagnostics["parameters"])
        result = run.step()
        assert result.optimizer_step_applied and result.completed_updates == 1
        log = result.memory_diagnostics
        assert set(log) == {"budget_scores", "native_write", "projection", "parameters"}
        assert all(set(observed) == {"main"} and observed["main"]["count"] > 0
                   for observed in log["projection"].values())
        checkpoint = run.save(tmp_path / "ordinary-clean.pt")
        caps = online_policy.state_caps
        population = online_policy.populations[0]
        for different in (changed, replace(online_policy, populations=(replace(population, budget=.2),)),
                          replace(online_policy, state_caps=replace(caps, native=replace(caps.native, limit=.2)))):
            mismatched = session(selected_policy=different)
            with pytest.raises(ValueError, match="manifest"):
                mismatched.restore(checkpoint)
            assert mismatched.completed_updates == 0 and not mismatched.optimizer.state
        correct = session(selected_policy=None, manifest={"fixture": "v8-clean", "online_policy": asdict(online_policy)})
        correct.restore(checkpoint)
        assert correct.completed_updates == 1
        wrong = session()
        wrong.backend_factory = lambda bridge: object()  # No matching policy.
        with pytest.raises(ValueError, match="readout"):
            wrong.step()
        assert wrong.completed_updates == 0 and not wrong.optimizer.state
        wrong = session()
        wrong.backend_factory = lambda bridge: SimpleNamespace(policy=changed)
        with pytest.raises(ValueError, match="budget, cap or prior"):
            wrong.step()


@pytest.mark.parametrize("persistent", [False, True], ids=["ordinary", "long_stream"])
def test_matching_contract_wrong_addon_instance_rejected_before_cursor_or_forward(persistent):
    owned, other = addons(), addons()
    assert owned.contract() == other.contract()
    model = FixtureMcore()
    with native_factory(model) as (factory, online_policy):
        qa = stream().peek()
        raw = UpdatePlan("raw", (Trajectory("raw", (QueryBlock((0, 1), (-100, 1)),)),))
        plan = FrozenLongStreamPlan((qa,) * 4 + (raw,), 1)
        def unexpected_forward(*args):
            pytest.fail("a misbound backend reached the frozen model")
        with model.register_forward_pre_hook(unexpected_forward):
            for mismatched in ("writer", "features", "fusion"):
                def wrong_factory(bridge):
                    if mismatched == "writer":
                        return factory(other, bridge=bridge)  # Same recipe, independently constructed add-ons.
                    backend = factory(owned, bridge=bridge)
                    if mismatched == "features":
                        backend.feature_producer = other.features
                    else:
                        backend.read_scope.fusion = other.fusion
                    return backend
                optimizer = torch.optim.AdamW(owned.parameters(), lr=.001)
                kwargs = dict(backend_factory=wrong_factory, policy=online_policy, manifest={"test": "identity"},
                    backward_mode="direct", query_batch_size=1, clip_norm=1., include_cuda_rng=False)
                if persistent:
                    run = LongStreamTrainingSession(owned, optimizer, plan, history_tokens=0, **kwargs)
                else:
                    run = TrainingSession(owned, optimizer, stream(), **kwargs)
                    initial_cursor = run.stream.state_dict()
                with pytest.raises(ValueError, match=f"backend {mismatched}"):
                    run.step()
                assert run.completed_updates == 0 and not optimizer.state
                assert all(p.grad is None for module in (other, owned) for p in module.parameters())
                if persistent:
                    assert not run.states
                else:
                    assert run.stream.state_dict() == initial_cursor
