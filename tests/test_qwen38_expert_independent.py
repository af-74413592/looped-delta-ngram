"""Independent adversarial checks of frozen-code native address fallback."""
import copy
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from looped_delta_ngram.train.qwen38.expert_code import (
    ExpertBankIndex, ExpertCodeConfig, ExpertCodeIndex, FrozenRouterCodeProvider, RouterLogitSite, centered_topk_codes,
    expert_contextual_read, select_expert_rows,
)
from looped_delta_ngram.train.qwen38.online import BudgetPopulation, OnlineReadView
from looped_delta_ngram.train.qwen38.long_stream import restore_trajectory_state, trajectory_state_dict
from looped_delta_ngram.train.qwen38.retrieval import RetrievalState, V75ReadoutGate, V75NullReadout
from looped_delta_ngram.train.qwen38.state import ActiveRowBank, COMPLETE_ROW_EMA, StateCapConfig
from test_qwen38_model_binding import make_frame
from looped_delta_ngram.train.qwen38.v75 import make_v75_backend
from test_qwen38_v75_integration import FixtureMcore, FixtureTokenizer, bound_stack, fixture_caps, write


@pytest.fixture(scope="module", autouse=True)
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def config(**kwargs):
    return ExpertCodeConfig(2, 8, 2, 1, "a" * 64, "b" * 64, "c" * 64, **kwargs)


def calibrated_provider(cfg, sites, means):
    """Synthetic CPU evidence only; not a real Qwen3.8 calibration."""
    import hashlib
    from looped_delta_ngram.train.qwen38.expert_calibration import (
        ExpertThresholdEvidence, NativeDevExpertObservation, expert_address_identity,
    )
    address = expert_address_identity(model_identity_sha256=cfg.model_identity_sha256,
        layers=cfg.layers, units=cfg.units, top_k=cfg.top_k,
        means_sha256=hashlib.sha256(means.float().cpu().contiguous().numpy().tobytes()).hexdigest(),
        router_sites=sites, only_after_exact_hit=cfg.only_after_exact_hit)
    if cfg.min_overlap == 0:
        evidence = ExpertThresholdEvidence(address, cfg.layers * cfg.top_k,
            "native_code_fraction_unregistered", "CPU fixture execution", overlap_fraction=0.)
    else:
        evidence = ExpertThresholdEvidence(address, cfg.layers * cfg.top_k,
            "native_dev_zero_observed_unsupported", "CPU fixture execution", "d" * 64,
            "synthetic donor source-support labels", (NativeDevExpertObservation(
                "negative-0", cfg.min_overlap - 1, "unsupported"),))
    actual = replace(cfg, calibration_sha256=evidence.identity_sha256)
    return FrozenRouterCodeProvider(actual, sites, means, threshold_evidence=evidence)


def layout(width=4):
    return SimpleNamespace(head_offsets=tuple(width * i for i in range(16)), head_vocab_sizes=(width,) * 16)


def native_view(owners, rows, codes, *, delta=None, masks=None, cfg=None):
    cfg = cfg or config()
    owners, rows = torch.tensor(owners), torch.tensor(rows)
    n = len(rows)
    if delta is None:
        delta = torch.ones(n, 160)
    base = torch.full((n, 160), 100.)
    bank = ActiveRowBank(owners, rows, delta, torch.ones(n, dtype=torch.long), base)
    routing = RetrievalState.empty("native", 160).write_block(
        owners, rows, delta, torch.ones(n, 64),
        block_indices={int(owner): 0 for owner in owners}, mode=COMPLETE_ROW_EMA, alpha=.99)
    unigram = ActiveRowBank.empty(2560)
    view = OnlineReadView(bank, unigram, torch.ones(n) if masks is None else masks,
        torch.empty(0), routing, RetrievalState.empty("unigram", 2560))
    index = ExpertCodeIndex(cfg, ExpertBankIndex(owners, rows, torch.tensor(codes)),
                            ExpertBankIndex.empty(cfg, device="cpu"))
    return view, index


def test_exact_first_never_crosses_owner_head_or_padding():
    full, partial = [[0, 1], [0, 1]], [[0, 2], [0, 2]]
    view, index = native_view([0, 0, 0, 1], [1, 2, 5, 1], [partial, full, partial, full])
    rows = torch.tensor([1, 3, 6, 3, 0])
    selected, fallback = select_expert_rows(index, "native", view,
        torch.tensor([0, 0, 0, 2, 0]), rows,
        torch.tensor([full] * len(rows)), layout=layout())
    assert selected.tolist() == [1, 2, 5, 3, 0]
    assert fallback.tolist() == [False, True, True, False, False]


def test_selection_crosses_both_chunk_boundaries_and_ties_choose_lowest_row():
    full, partial = [[0, 1], [0, 1]], [[0, 2], [0, 2]]
    codes = [partial for _ in range(200)]
    codes[128] = full
    view, index = native_view([0] * 200, list(range(1, 201)), codes)
    queries = torch.arange(220, 240)
    selected, fallback = select_expert_rows(index, "native", view, torch.zeros_like(queries),
        queries, torch.tensor([full] * len(queries)), layout=layout(256))
    assert selected.tolist() == [129] * 20 and fallback.all()
    tied = replace(index, native=replace(index.native, codes=torch.tensor([full] * 200)))
    selected, _ = select_expert_rows(tied, "native", view, torch.zeros_like(queries),
        queries, torch.tensor([full] * len(queries)), layout=layout(256))
    assert selected.tolist() == [1] * 20


def test_latest_source_event_survives_prune_and_missing_rebirth_code_is_rejected():
    a, b, c = [[0, 1], [0, 1]], [[2, 3], [2, 3]], [[4, 5], [4, 5]]
    view, index = native_view([0, 0], [1, 2], [a, b])
    kept = view.native_rows.prune(torch.tensor([False, True]))
    aligned = index.native.align(kept, torch.tensor([0, 0, 0]), torch.tensor([2, 1, 2]),
        torch.tensor([a, a, c]), index.config)
    assert aligned.row_ids.tolist() == [2] and aligned.codes.tolist() == [c]
    with pytest.raises(ValueError, match="lacks its frozen"):
        aligned.align(view.native_rows, torch.tensor([0]), torch.tensor([2]), torch.tensor([a]), index.config)


@pytest.mark.parametrize("occurrence", [False, True])
@pytest.mark.parametrize("mask_value", [.25, .025])
@pytest.mark.parametrize("router", [V75ReadoutGate, V75NullReadout])
def test_receiver_cap_bounds_final_read_preserving_the_projection_gradient(occurrence, mask_value, router):
    code = [[0, 1], [0, 1]]
    delta = torch.zeros(1, 160)
    delta[0, :2] = torch.tensor([3., 4.])
    delta.requires_grad_()
    mask = torch.tensor([mask_value], requires_grad=True)
    view, index = native_view([0], [1], [code], delta=delta, masks=mask)
    if occurrence:
        retrieval = view.native_retrieval.write_block(torch.tensor([0]), torch.tensor([1]), delta,
            torch.ones(1, 64), block_indices={0: 1}, mode=COMPLETE_ROW_EMA, alpha=.99)
        view = replace(view, native_rows=replace(view.native_rows, counts=torch.tensor([2])),
                       native_retrieval=retrieval)
    gate = router(2, hidden_size=2)
    gate.force_mixed = not occurrence
    if isinstance(gate, V75ReadoutGate):
        gate.force_open = True
    if occurrence:
        with torch.no_grad():
            gate.bias_mixed.fill_(-100.)
            gate.bias_occurrence.fill_(100.)
    receiver = torch.zeros(1, 160)
    receiver[0, 0] = 1.
    receiver.requires_grad_()
    result = expert_contextual_read(index, "native", view, torch.tensor([0]), torch.tensor([2]),
        torch.ones(1, 2), gate, torch.tensor([code]), layout=layout(), receiver_base=receiver,
        native_state_cap=StateCapConfig("native_relative", .5))
    expected_value = torch.tensor([.3, .4]) if mask_value == .25 else torch.tensor([.075, .1])
    torch.testing.assert_close(result[0, :2], expected_value)
    assert result.double().norm() <= .5
    result[0, 0].backward()
    expected_gradient = torch.tensor([.064, -.048]) if mask_value == .25 else torch.tensor([.025, 0.])
    torch.testing.assert_close(delta.grad[0, :2], expected_gradient, atol=2e-8, rtol=2e-6)
    torch.testing.assert_close(mask.grad, torch.tensor([0. if mask_value == .25 else 3.]), atol=1e-7, rtol=2e-6)
    assert receiver.grad is None


def test_expert_donor_null_read_stays_zero_after_receiver_cap():
    code = [[0, 1], [0, 1]]
    view, index = native_view([0], [1], [code], masks=torch.tensor([.25]))
    owners, requested = torch.tensor([0]), torch.tensor([2])
    selected, fallback = select_expert_rows(index, "native", view, owners, requested,
        torch.tensor([code]), layout=layout())
    assert selected.tolist() == [1] and fallback.tolist() == [True]
    gate = V75NullReadout(2, hidden_size=2)
    with torch.no_grad():
        gate.b_null.fill_(100.)
    actual = expert_contextual_read(index, "native", view, owners, requested, torch.ones(1, 2), gate,
        torch.tensor([code]), layout=layout(), receiver_base=torch.ones(1, 160),
        native_state_cap=StateCapConfig("native_relative", .1))
    assert actual.count_nonzero() == 0
    assert actual.requires_grad
    assert view.native_masks.item() == .25


def test_disabled_endpoint_keeps_exact_contextual_output_bitwise():
    cfg = replace(config(), min_overlap=5)
    code = [[0, 1], [0, 1]]
    view, index = native_view([0], [1], [code], cfg=cfg)
    owners, rows, hidden = torch.tensor([0, 0]), torch.tensor([1, 2]), torch.ones(2, 2)
    gate = V75ReadoutGate(2, hidden_size=2)
    expected = view.contextual_read("native", owners, rows, hidden, gate)
    actual = expert_contextual_read(index, "native", view, owners, rows, hidden, gate,
        torch.tensor([code] * 2), layout=layout(), receiver_base=torch.ones(2, 160),
        native_state_cap=StateCapConfig("native_relative", .1))
    assert torch.equal(actual, expected)


def test_centered_code_ties_are_deterministic_and_serialized_indices_are_owned():
    cfg = config()
    logits = torch.zeros(1, 2, 8, requires_grad=True)
    means = torch.tensor([[1., 1., 0., 0., 0., 0., 0., 0.]] * 2)
    codes = centered_topk_codes(logits, means, cfg)
    assert codes.tolist() == [[[2, 3], [2, 3]]] and not codes.requires_grad
    _, index = native_view([0], [1], codes.tolist(), cfg=cfg)
    snapshot = index.state_dict()
    restored = ExpertCodeIndex.from_state_dict(snapshot)
    snapshot["native"]["codes"].fill_(7)
    assert restored.native.codes.tolist() == codes.tolist()
    with pytest.raises(ValueError, match="sorted distinct"):
        ExpertCodeIndex.from_state_dict(snapshot)


class AuditRouter(torch.nn.Module):
    """Native method-level logits, with a deliberately non-logit forward result."""
    def __init__(self):
        super().__init__()
        self.calls, self.corrupt = 0, False

    def gating(self, hidden):
        self.calls += 1
        logits = hidden[..., :8]
        return logits * float("nan") if self.corrupt else logits

    def forward(self, hidden):
        logits = self.gating(hidden)
        return logits.softmax(-1), logits > 0


def audit_model():
    model = FixtureMcore()
    handles, routers, sites = [], [], []
    for i in range(2):
        layer = model.decoder.layers[i]
        layer.audit_router = AuditRouter()
        routers.append(layer.audit_router)
        sites.append(RouterLogitSite(f"decoder.layers.{i}.audit_router", capture="gating"))
        def invoke(module, args, output):
            hidden = output[0]
            module.audit_router(hidden.reshape(*hidden.shape[:2], 4, 2560).mean(2))
        handles.append(layer.register_forward_hook(invoke))
    model.requires_grad_(False).eval()
    return model, handles, routers, sites


def test_native_method_capture_is_clean_causal_and_restores_hooks_after_failure(monkeypatch):
    model, handles, routers, sites = audit_model()
    try:
        with bound_stack(model=model) as (_, addons, adapter, backend, _):
            binding = backend.query_forward.__self__
            means = torch.zeros(2, 8)
            provider = FrozenRouterCodeProvider(config(), sites, means).bind(binding, adapter)
            before = {name: value.clone() for name, value in model.state_dict().items()}
            def forbidden(*args, **kwargs):
                raise AssertionError("the clean branch entered memory/source-observation machinery")
            monkeypatch.setattr(backend.read_scope, "run", forbidden)
            monkeypatch.setattr(backend.source_observer, "observe", forbidden)
            frame = make_frame(source=True)
            codes = provider(frame)
            changed_ids = frame.input_ids.clone()
            changed_ids[0, -1] = 0
            changed = provider(replace(frame, input_ids=changed_ids))
            assert torch.equal(codes[:, :-1], changed[:, :-1])
            assert [router.calls for router in routers] == [2, 2]
            assert model.output_layer.calls == 0
            assert all(not value.requires_grad and value.grad_fn is None for value in (codes, changed))
            assert all(parameter.grad is None for parameter in model.parameters())
            assert all(torch.equal(value, before[name]) for name, value in model.state_dict().items())
            assert not any("gating" in router.__dict__ for router in routers)
            assert not model.output_layer._forward_pre_hooks and adapter._read.get() is None
            assert backend.read_scope._bound.get() is None
            routers[1].corrupt = True
            with pytest.raises(ValueError, match="logits"):
                provider(frame)
            assert not any("gating" in router.__dict__ for router in routers)
            assert not model.output_layer._forward_pre_hooks and adapter._read.get() is None
            routers[1].corrupt = False
            assert torch.equal(provider(frame), codes)
            # Caller mutation cannot silently rewrite the provider's copied means.
            identity = provider.identity_sha256
            means.fill_(19.)
            assert provider.identity_sha256 == identity
            model.config.moe_input_jitter_eps = .01
            with pytest.raises(ValueError, match="jitter"):
                provider(frame)
    finally:
        for handle in handles:
            handle.remove()


def test_backend_indexes_only_written_body_and_rejects_incomplete_or_changed_identity():
    model, handles, _, sites = audit_model()
    try:
        with bound_stack(model=model) as (_, addons, adapter, old_backend, capture):
            provider = calibrated_provider(config(), sites, torch.zeros(2, 8))
            policy = replace(old_backend.policy,
                populations=(BudgetPopulation("shared", ("native", "unigram"), 100.),))
            backend = make_v75_backend(addons, model, adapter, attention_capture=capture,
                tokenizer=FixtureTokenizer(), policy=policy, prior_probabilities=old_backend.priors,
                prior_contract_sha256=policy.frequency_contract_sha256,
                caps_provider=fixture_caps, expert_provider=provider)
            state, encoded = write(backend, backend.create_state("world"), (0, 1, 0))
            index = state.expert_index
            assert encoded.frame.write_mask.tolist() == [[False, True, True, True]]
            assert index.unigram.row_ids.tolist() == [0, 1]
            assert index.native.row_ids.tolist() == [row for h in range(16) for row in (4*h+1, 4*h+2)]
            # The repeated body's final event wins; the prefix token 3 is absent.
            assert torch.equal(index.unigram.codes[0].to(torch.int64), encoded.expert_codes[0, -1])
            assert torch.equal(index.unigram.codes[1].to(torch.int64), encoded.expert_codes[0, 2])
            assert index.provider_identity_sha256 == provider.identity_sha256
            record = trajectory_state_dict(state)
            restored = restore_trajectory_state(record, policy=policy, history_tokens=0)
            backend._validate_expert_index(restored)
            incomplete = copy.deepcopy(record)
            del incomplete["expert_index"]
            with pytest.raises(ValueError, match="fields"):
                restore_trajectory_state(incomplete, policy=policy, history_tokens=0)
            incomplete = copy.deepcopy(record)
            del incomplete["expert_index"]["provider_identity_sha256"]
            with pytest.raises(ValueError, match="schema"):
                restore_trajectory_state(incomplete, policy=policy, history_tokens=0)
            changed = replace(restored, expert_index=replace(restored.expert_index,
                config=replace(restored.expert_index.config, min_overlap=2)))
            with pytest.raises(ValueError, match="identity"):
                backend._validate_expert_index(changed)
            provider.means[0, 0] = 1.
            with pytest.raises(ValueError, match="identity"):
                backend._validate_expert_index(restored)
    finally:
        for handle in handles:
            handle.remove()


@pytest.mark.parametrize("persistent", [False, True])
def test_empty_boundary_checkpoint_binds_expert_contract_before_any_training(tmp_path, persistent):
    from looped_delta_ngram.train.qwen38.runner import TrainingSession
    from looped_delta_ngram.train.qwen38.long_stream import LongStreamTrainingSession
    from test_qwen38_runner import session as ordinary_session, equal_tree
    from test_qwen38_long_stream import session as persistent_session
    provider = FrozenRouterCodeProvider(config(), [RouterLogitSite("r0"), RouterLogitSite("r1")],
                                        torch.zeros(2, 8))
    contract = provider.contract()
    def session_with_contract(value):
        base = persistent_session() if persistent else ordinary_session()
        common = dict(backend_factory=lambda bridge: SimpleNamespace(expert_contract=value),
            manifest={"fixture": "empty_expert_boundary"}, backward_mode="direct",
            query_batch_size=1, clip_norm=.2, include_cuda_rng=False, expert_contract=value)
        if persistent:
            return LongStreamTrainingSession(base.module, base.optimizer, base.plan,
                policy=base.policy, history_tokens=base.history_tokens, **common)
        return TrainingSession(base.module, base.optimizer, base.stream, **common)
    original = session_with_contract(contract)
    path = original.save(tmp_path / "empty.pt")
    changed = copy.deepcopy(contract)
    changed["min_overlap"] += 1
    other = session_with_contract(changed)
    before = copy.deepcopy(other.module.state_dict())
    with pytest.raises(ValueError, match="manifest|identity"):
        other.restore(path)
    equal_tree(other.module.state_dict(), before)
    assert other.completed_updates == 0
    original.backend_factory = lambda bridge: SimpleNamespace(expert_contract=changed)
    with pytest.raises(ValueError, match="expert"):
        original.step()
    assert original.completed_updates == 0


@pytest.mark.parametrize("problem", ["bias", "capacity", "replay", "aliases"])
def test_native_provider_rejects_stateful_noncausal_or_aliased_router_sites(problem):
    model, handles, routers, sites = audit_model()
    try:
        if problem == "bias":
            routers[0].enable_expert_bias = True
        elif problem == "capacity":
            model.config.moe_expert_capacity_factor = 1.
        elif problem == "replay":
            routers[0].router_replay = SimpleNamespace(router_replay_action="record")
        else:
            model.alias = routers[0]
            sites = [sites[0], RouterLogitSite("alias")]
        provider = FrozenRouterCodeProvider(config(), sites, torch.zeros(2, 8))
        marker = object()
        with pytest.raises(ValueError):
            provider.bind(SimpleNamespace(model=model, ple_module=marker),
                          SimpleNamespace(ple_layer=marker))
        assert [router.calls for router in routers] == [0, 0]
        assert not any("gating" in router.__dict__ for router in routers)
    finally:
        for handle in handles:
            handle.remove()
