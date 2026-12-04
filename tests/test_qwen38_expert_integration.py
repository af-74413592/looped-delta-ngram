"""Expert fallback through the native adapter, reader adjoints and TBPTT resume."""
import copy
from dataclasses import replace

import pytest
import torch

from looped_delta_ngram.train.qwen38.expert_code import FrozenRouterCodeProvider
from looped_delta_ngram.train.qwen38.long_stream import (
    FrozenLongStreamPlan, LongStreamTrainingSession, trajectory_state_dict,
)
from looped_delta_ngram.train.qwen38.online import BudgetPopulation
from looped_delta_ngram.train.qwen38.schedule import QueryBlock, Trajectory, UpdatePlan, WriteBlock
from looped_delta_ngram.train.qwen38.v75 import make_v75_backend
from test_qwen38_expert_independent import audit_model, calibrated_provider, config
from test_qwen38_v75_integration import (
    FixtureTokenizer, assert_tree_exact, bound_stack, fixture_caps, new_addons,
)


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


@pytest.mark.parametrize("mode", ["direct", "streaming"])
def test_expert_native_long_stream_adam_resume_keeps_fallback_and_next_update_exact(tmp_path, mode, monkeypatch):
    # Only 0/1 are written. All query slots at token 2 must borrow a donor.
    # Remaining windows make a complete frozen cycle but are not run here.
    windows = []
    for index in range(5):
        kind = "raw" if index == 4 else "qa"
        names = ("raw",) if kind == "raw" else tuple(f"qa{i}" for i in range(4))
        windows.append(UpdatePlan(kind, tuple(Trajectory(name, (
            WriteBlock((0, 1, 0)), QueryBlock((2, 2, 2), (-100, 2, 2))), name + "-world") for name in names)))
    plan = FrozenLongStreamPlan(tuple(windows), max_write_blocks_per_owner=1)
    model, handles, _, sites = audit_model()
    try:
        with bound_stack(model=model) as (_, addons, adapter, template, capture):
            frozen_model = copy.deepcopy(model.state_dict())
            policy = replace(template.policy, populations=(BudgetPopulation("shared", ("native", "unigram"), 100.),))
            cfg = replace(config(), min_overlap=0)
            observed = []
            from looped_delta_ngram.train.qwen38 import readout_binding as readout_module
            from looped_delta_ngram.train.qwen38.expert_code import select_expert_rows
            real_read = readout_module.expert_contextual_read
            def record_read(index, bank, view, owners, rows, hidden, gate, codes, **kwargs):
                selected, fallback = select_expert_rows(index, bank, view, owners, rows, codes,
                    layout=kwargs["layout"], eligible=kwargs.get("eligible"))
                observed.append((bank, bool(fallback.any()), rows.detach().clone(), selected.detach().clone()))
                return real_read(index, bank, view, owners, rows, hidden, gate, codes, **kwargs)
            monkeypatch.setattr(readout_module, "expert_contextual_read", record_read)

            def session(current, *, changed_threshold=False):
                actual_cfg = replace(cfg, min_overlap=1) if changed_threshold else cfg
                contract = calibrated_provider(actual_cfg, sites, torch.zeros(2, 8)).contract()
                def factory(bridge):
                    return make_v75_backend(current, model, adapter, attention_capture=capture,
                        tokenizer=FixtureTokenizer(), policy=policy, prior_probabilities=template.priors,
                        prior_contract_sha256=policy.frequency_contract_sha256, caps_provider=fixture_caps,
                        bridge=bridge, expert_provider=calibrated_provider(actual_cfg, sites, torch.zeros(2, 8)))
                return LongStreamTrainingSession(current, torch.optim.AdamW(current.parameters(), lr=.0001,
                    foreach=False), plan, policy=policy, history_tokens=0, backend_factory=factory,
                    manifest={"fixture": "native-expert-tbptt", "method": current.contract()},
                    backward_mode=mode, query_batch_size=1, clip_norm=.1, include_cuda_rng=False,
                    expert_contract=contract)

            initial = addons.writer.unigram.target[-1].weight.detach().clone()
            run = session(addons)
            first = run.step()
            assert first.optimizer_step_applied
            assert not torch.equal(initial, addons.writer.unigram.target[-1].weight)
            assert {bank for bank, hit, _, _ in observed if hit} == {"native", "unigram"}
            assert all(not state.expert_index.native.codes.requires_grad for state in run.states.values())
            path = run.save(tmp_path / (mode + ".pt"))
            expected = run.step()
            expected_module = copy.deepcopy(addons.state_dict())
            expected_optimizer = copy.deepcopy(run.optimizer.state_dict())
            expected_states = {name: trajectory_state_dict(state) for name, state in run.states.items()}

            restored_addons = new_addons()
            restored = session(restored_addons)
            restored.restore(path)
            assert restored.step() == expected
            assert_tree_exact(restored_addons.state_dict(), expected_module)
            assert_tree_exact(restored.optimizer.state_dict(), expected_optimizer)
            assert_tree_exact({name: trajectory_state_dict(state) for name, state in restored.states.items()}, expected_states)
            assert_tree_exact(model.state_dict(), frozen_model)
            assert all(parameter.grad is None for parameter in model.parameters())
            assert adapter._read.get() is None

            # Changed threshold is rejected at restore, before any optimizer step.
            mismatched = session(new_addons(), changed_threshold=True)
            before = copy.deepcopy(mismatched.module.state_dict())
            with pytest.raises(ValueError, match="manifest"):
                mismatched.restore(path)
            assert_tree_exact(mismatched.module.state_dict(), before)
    finally:
        for handle in handles:
            handle.remove()
