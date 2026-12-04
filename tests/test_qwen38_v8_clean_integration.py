"""Run the clean recipe through the native adapter with a frozen mcore-shaped CPU fixture."""
from contextlib import contextmanager
import copy

import pytest
import torch

from looped_delta_ngram.train.qwen38.adjoint import (
    AdjointBackward, DirectBackward, MultiTensorAdjointBridge, StreamingAdjointBackward,
)
from looped_delta_ngram.train.qwen38.long_stream import FrozenLongStreamPlan, LongStreamTrainingSession
from looped_delta_ngram.train.qwen38.online import BudgetPopulation, OnlinePolicy
from looped_delta_ngram.train.qwen38.schedule import QueryBlock, QueryInput, Trajectory, UpdatePlan, WriteBlock, run_optimizer_update
from looped_delta_ngram.train.qwen38.source_features import NativeAttentionSumCapture, V75SourceFeatures
from looped_delta_ngram.train.qwen38.state import StateCapConfig, StateCapPolicy
from looped_delta_ngram.train.qwen38.v8_clean import V8CleanQwen38Addons, make_v8_clean_backend
from test_qwen38_expert_independent import audit_model, calibrated_provider, config
from test_qwen38_native_bridge import adapter_context
from test_qwen38_v75_integration import (
    CALIBRATION_ID, CAPTURE_ID, FREQUENCY_ID, FixtureMcore, FixtureTokenizer, assert_tree_exact,
    capture_contract, fixture_caps, new_addons as legacy_addons, source, training_plan, write,
)


def addons():
    features = V75SourceFeatures(torch.zeros(16, 16), .2, .3, calibration_identity_sha256=CALIBRATION_ID,
                                 capture_identity_sha256=CAPTURE_ID)
    return V8CleanQwen38Addons(features, vocab_size=4, accumulation="float32")


@contextmanager
def native_factory(model):
    native = pytest.importorskip("delta_ngram.qwen38_native")
    layout = native.Qwen38PLELayout(tuple(4 * i for i in range(16)), (4,) * 16)
    policy = OnlinePolicy(FREQUENCY_ID, (BudgetPopulation("shared", ("native", "unigram"), .3),),
                          readout="v8_clean", state_caps=StateCapPolicy(native=StateCapConfig("native_relative", .1)))
    priors = {**{("native", i): .01 for i in range(1, 65)}, **{("unigram", i): .01 for i in range(4)}}
    capture = NativeAttentionSumCapture(model, capture_contract())
    try:
        with adapter_context(model.decoder.layers[1].ple, layout) as adapter:
            def factory(module, **options):
                return make_v8_clean_backend(
                    module, model, adapter, attention_capture=capture, tokenizer=FixtureTokenizer(), policy=policy,
                    prior_probabilities=priors, prior_contract_sha256=FREQUENCY_ID, caps_provider=fixture_caps, **options)
            yield factory, policy
    finally:
        capture.close()


@pytest.fixture(scope="module", autouse=True)
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_loaded_model_direct_and_streaming_updates_match():
    model = FixtureMcore()
    frozen = copy.deepcopy(model.state_dict())
    direct = addons()
    streaming = copy.deepcopy(direct)
    assert not any("readout" in key for key in direct.state_dict())
    method = direct.contract()
    assert method["writer"]["successor"]["mode"] == "input_embedding"
    fusion = method["fusion"]
    assert (fusion["projection"], fusion["gate"], fusion["initial_gates"]) == ("broadcast", "fixed", [1.] * 4)
    assert "formal_recipe" not in fusion
    with native_factory(model) as (factory, _):
        for module, bridge in ((direct, None), (streaming, MultiTensorAdjointBridge())):
            backend = factory(module, bridge=bridge)
            assert backend.expert_provider is None and backend.read_scope.readout_mode == "v8_clean"
            backward = DirectBackward() if bridge is None else StreamingAdjointBackward(bridge, query_batch_size=1)
            result = run_optimizer_update(training_plan(), backend, torch.optim.SGD(module.parameters(), lr=.01),
                                          backward=backward, clip_norm=1.)
            assert result.optimizer_step_applied and result.execution.target_count == 6
            state = dict(result.execution.final_states)["retained-owner"]
            assert state.expert_index is None and state.memory.native_retrieval is state.memory.unigram_retrieval is None
            assert set(state.memory.reader_payload()) == {"native_delta", "native_mask", "unigram_delta", "unigram_mask"}
            assert all(p.grad is None for p in model.parameters())
            assert module.writer.native.target[2].weight.grad.abs().sum() > 0
            assert module.writer.unigram.direct_coefficient.grad.abs() > 0
        for (name, p), (other, q) in zip(direct.named_parameters(), streaming.named_parameters(), strict=True):
            assert name == other
            torch.testing.assert_close(p, q, atol=3e-7, rtol=3e-5)
    assert_tree_exact(model.state_dict(), frozen)


def test_single_card_checkpoint_resumes_next_update_exactly(tmp_path):
    model = FixtureMcore()
    windows = []
    for kind in ("qa", "qa", "qa", "qa", "raw"):
        owners = ("raw",) if kind == "raw" else ("a", "b", "c", "d")
        lanes = tuple(Trajectory(owner, (WriteBlock((0, 1, 2)), QueryBlock((0, 1, 2), (-100, 1, 2))),
                                 owner + "-world") for owner in owners)
        windows.append(UpdatePlan(kind, lanes))
    plan = FrozenLongStreamPlan(tuple(windows), max_write_blocks_per_owner=1)
    with native_factory(model) as (factory, policy):
        def session(module):
            return LongStreamTrainingSession(
                module, torch.optim.AdamW(module.parameters(), lr=.001, foreach=False), plan,
                policy=policy, history_tokens=0, backend_factory=lambda bridge: factory(module, bridge=bridge),
                manifest={"fixture": "v8-clean"}, backward_mode="streaming", query_batch_size=1,
                clip_norm=1., include_cuda_rng=False)
        original = session(addons())
        original.step()
        path = tmp_path / "first.pt"
        original.save(path)
        expected = original.step()
        resumed = session(addons())
        resumed.restore(path)
        assert resumed.step() == expected
        assert_tree_exact(original.module.state_dict(), resumed.module.state_dict())
        assert_tree_exact(original.optimizer.state_dict(), resumed.optimizer.state_dict())


def test_validation_expert_uses_native_provider_and_cannot_enter_training():
    model, handles, _, sites = audit_model()
    try:
        module = addons()
        means = torch.zeros(2, 8)
        means[:, 0] = -1e4  # All token codes overlap, so an exact miss has a qualifying donor.
        provider = calibrated_provider(config(), sites, means)
        with native_factory(model) as (factory, _):
            with pytest.raises(ValueError, match="inference"):
                factory(module, expert_provider=provider)
            backend = factory(module.eval(), inference_only=True, expert_provider=provider)
            exact = factory(module, inference_only=True)
            with torch.no_grad():
                module.writer.unigram.direct_coefficient.fill_(.05)
                state, _ = write(backend, backend.create_state("reader"), (0, 0))
                control, _ = write(exact, exact.create_state("reader"), (0, 0))
                assert state.expert_index.unigram.row_ids.tolist() == [0]
                assert state.memory.unigram.rows.delta.norm() > 0

                # The next body contains an exact hit and a borrowable miss. Its
                # hidden states must match exact-only encoding at every position.
                body = (0, 1, 1)
                events = []
                with backend.read_scope.observe_expert_reads(events.append):
                    state, encoded = write(backend, state, body)
                _, reference = write(exact, control, body)
                assert all(event.outcome != "borrowed" for event in events)
                assert torch.equal(encoded.observation.hidden, reference.observation.hidden)

                # For each body address, both banks register its last source code.
                index = state.expert_index
                assert index.unigram.row_ids.tolist() == [0, 1]
                for pos in (1, 3):  # prefix, then 0, 1, 1
                    expected = encoded.expert_codes[0, pos]
                    token = int(encoded.frame.input_ids[0, pos])
                    assert torch.equal(index.unigram.codes[token].long(), expected)
                    native_rows = encoded.observation.base.physical_rows[0, pos]
                    at = torch.searchsorted(index.native.row_ids, native_rows)
                    assert torch.equal(index.native.row_ids[at], native_rows)
                    assert torch.equal(index.native.codes.long()[at], expected.expand(16, -1, -1))

                for kind in ("memory", "raw"):
                    events = []
                    block = QueryBlock((2, 0), (-100, 0), question_kind=kind)
                    with backend.read_scope.observe_expert_reads(events.append):
                        result, = backend.query_batch((QueryInput(state.owner_name, state, block),))
                    assert torch.isfinite(result.loss_sum)
                    assert {event.bank for event in events if event.phase == "query"
                            and event.outcome == "borrowed"} == {"native", "unigram"}
            with pytest.raises(ValueError, match="inference"):
                run_optimizer_update(training_plan(), backend, torch.optim.SGD(module.parameters(), lr=.01),
                                     backward=DirectBackward(), clip_norm=1.)
    finally:
        for handle in handles:
            handle.remove()


def test_factory_rejects_misplaced_or_cast_addons_before_forward():
    with native_factory(FixtureMcore()) as (factory, _):
        module = addons()
        module.fusion.to(device="meta")
        with pytest.raises(ValueError, match="native input embedding device"):
            factory(module)
        with pytest.raises(ValueError, match="FP32"):
            factory(addons().bfloat16())


@pytest.mark.parametrize("expert", [False, True], ids=["exact", "expert"])
def test_clean_split_reads_use_base_only_adapter_for_empty_and_populated_memory(monkeypatch, expert):
    from looped_delta_ngram.train.qwen38 import backend as backend_module, native_bridge
    adapter_module = pytest.importorskip("delta_ngram.qwen38_adapter")

    def legacy_read(*args, **kwargs):
        pytest.fail("V8 clean entered the legacy native pack or delta addition")

    monkeypatch.setattr(native_bridge, "build_native_read_batch", legacy_read)
    monkeypatch.setattr(backend_module, "build_native_read_batch", legacy_read, raising=False)
    monkeypatch.setattr(adapter_module, "add_native_ple_delta", legacy_read)
    model, handles, _, sites = audit_model()
    try:
        with native_factory(model) as (factory, _), torch.no_grad():
            module = addons().eval()
            module.writer.native.target[2].bias.fill_(.25)
            means = torch.zeros(2, 8)
            means[:, 0] = -1e4  # All fixture codes have an overlap above threshold.
            provider = calibrated_provider(config(), sites, means) if expert else None
            backend = factory(module, inference_only=True, expert_provider=provider)
            original = backend.adapter.run_native

            def base_only(call, **kwargs):
                assert kwargs["mode"] == "evidence" and kwargs.get("state") is None
                return original(call, **kwargs)

            monkeypatch.setattr(backend.adapter, "run_native", base_only)
            packets = []
            backend.read_scope.precision.delta_observer = lambda packet: packets.append(packet["dense_delta"])
            backend.create_state("other")
            empty = backend.create_state("owner")
            block = QueryBlock((0, 1, 2), (-100, 1, 2))
            backend.query_batch((QueryInput("owner", empty, block),))
            populated, _ = write(backend, empty, (0, 0))
            source(backend, populated, (0, 1))
            backend.query_batch((QueryInput("owner", populated, block),))

            # Independent expert-code forwards never emit a memory-read packet.
            empty_query, empty_source, active_source, active_query = packets
            assert empty_query.count_nonzero() == empty_source.count_nonzero() == 0
            native = populated.memory.native
            expected = (native.rows.delta * native.masks[:, None]).flatten()
            assert expected.shape == (2560,) and expected.count_nonzero() > 0
            assert torch.equal(active_source[0, 1], expected)  # first body token, after the prefix
            assert torch.equal(active_query[0, 0], expected)
            assert active_source[0, 2].count_nonzero() == 0
            assert bool(active_query[0, 1].count_nonzero()) == expert
    finally:
        for handle in handles:
            handle.remove()


def test_multislot_addons_are_rejected_before_shared_features_are_copied():
    old, clean = legacy_addons(), addons()
    with torch.no_grad():
        old.features.pool.rho_forward.add_(3.)
    before = clean.features.pool.rho_forward.detach().clone()
    with pytest.raises(ValueError, match="multi-slot"):
        clean.load_state_dict(old.state_dict(), strict=False)
    assert torch.equal(clean.features.pool.rho_forward, before)


def test_final_query_mask_backpropagates_to_both_blocks_scores(monkeypatch):
    block = WriteBlock((0, 1, 2))
    query = QueryBlock((0, 1, 2), (-100, 1, 2))
    plan = UpdatePlan("qa", (Trajectory("owner", (block, block, query)),))
    banks = ("native", "unigram")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(817)
        model, original = FixtureMcore(), addons()
    with torch.no_grad():
        # Equal scores and equal per-row exposure put every row strictly inside
        # the shared budget. Nonzero contents make the CE sensitive to reads.
        for name in banks:
            getattr(original.writer, name).score[-1].weight.zero_()
        original.writer.native.target[-1].bias.fill_(.25)
        original.writer.unigram.direct_coefficient.fill_(.5)

    def gradients(factory, bridge):
        module = copy.deepcopy(original)
        backend = factory(module, bridge=bridge)
        blocks = []

        def retain_scores(_module, _inputs, events):
            blocks.append(events)
            for name in banks:
                getattr(events, name).scores.retain_grad()

        query_batch = backend.query_batch

        def retain_masks(inputs):
            item, = inputs
            for name in banks:
                getattr(item.state.memory, name).masks.retain_grad()
            return query_batch(inputs)

        monkeypatch.setattr(backend, "query_batch", retain_masks)
        recipe = DirectBackward() if bridge is None else AdjointBackward(bridge)
        with module.writer.register_forward_hook(retain_scores):
            result = run_optimizer_update(plan, backend, torch.optim.SGD(module.parameters(), lr=0.),
                                          backward=recipe, clip_norm=10.)
        assert result.execution.target_count == 2 and len(blocks) == 2
        assert result.backward_report["history_backward_calls"] == int(bridge is not None)
        memory = dict(result.execution.final_states)["owner"].memory
        mask_grads = []
        for name in banks:
            bank = getattr(memory, name)
            assert (bank.rows.counts == 2).all()
            assert ((bank.masks > 0) & (bank.masks < 1)).all()
            assert bank.masks.grad is not None and bank.masks.grad.abs().max() > 0
            mask_grads.append(bank.masks.grad)

        # All priors/exposures are equal, T=1, and there are no clipped rows.
        # The differentiable shared multiplier therefore subtracts the mean
        # of the two banks' concatenated mask gradients from each row.
        mean_grad = torch.cat(mask_grads).mean()
        observed = {}
        for name, mask_grad in zip(banks, mask_grads, strict=True):
            bank = getattr(memory, name)
            row_grad = mask_grad - mean_grad
            scale = row_grad.abs().max()
            assert scale > 0
            latest_weight = 1. / 1.98 if name == "native" else .5
            for i, weight in enumerate((1. - latest_weight, latest_weight)):
                events = getattr(blocks[i], name)
                # One event per row in each block, emitted in writer order.
                positions = torch.searchsorted(bank.rows.row_ids, events.row_ids)
                assert torch.equal(bank.rows.row_ids, events.row_ids.sort().values)
                assert events.scores.grad is not None
                expected = weight * row_grad[positions]
                torch.testing.assert_close(events.scores.grad / scale, expected / scale, rtol=2e-5, atol=2e-6)
                observed[name, i] = events.scores.grad.detach().clone()
        return observed

    with native_factory(model) as (factory, _):
        direct = gradients(factory, None)
        adjoint = gradients(factory, MultiTensorAdjointBridge())
    for key, reference in direct.items():
        torch.testing.assert_close(adjoint[key], reference, rtol=2e-5, atol=0.)
