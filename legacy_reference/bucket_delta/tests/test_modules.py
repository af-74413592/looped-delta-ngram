from dataclasses import replace
import json

import pytest
import torch

from bucket_delta.config import MemoryConfig
from bucket_delta.modules import DeltaReader, DeltaWriter
from bucket_delta.numerics import smooth_cap, unit_normalize


def tiny_config():
    return MemoryConfig(hidden_size=12, writer_width=5, head_dim=3, heads=2,
                        value_dim=5, key_dim=4, buckets=32, seed=17,
                        fixed_write_beta=(.5, .06), cap_max=32., cap_frequency_scale=.32)


def event_inputs(config, count=3, dtype=torch.float32):
    return (torch.randn(count, 4, config.hidden_size, dtype=dtype),
            torch.arange(count) % len(config.orders),
            torch.randn(count, config.hidden_size, dtype=dtype))


def test_initialization_is_isolated_reproducible_and_correct():
    config = tiny_config()
    torch.manual_seed(123)
    before = torch.get_rng_state().clone()
    writer, reader = DeltaWriter(config), DeltaReader(config)
    assert torch.equal(before, torch.get_rng_state())
    second_writer, second_reader = DeltaWriter(config), DeltaReader(config)
    for a, b in zip(writer.parameters(), second_writer.parameters()):
        assert torch.equal(a, b)
    for a, b in zip(reader.parameters(), second_reader.parameters()):
        assert torch.equal(a, b)
    assert all(p.dtype == torch.float32 for p in writer.parameters())
    assert not hasattr(writer, "value_out")
    assert torch.count_nonzero(writer.successor_projection.weight) == 0
    assert torch.count_nonzero(reader.up.bias) == 0
    assert config.checkpoint_value_scale and config.value_path == "v75_factored"
    assert writer.gate_mlp[-1].out_features == 1
    assert torch.count_nonzero(writer.gate_mlp[-1].weight) > 0
    assert config.fixed_write_beta == (.5, .06)
    assert not any("beta" in name for name, _ in writer.named_parameters())
    torch.testing.assert_close(writer.gate_mlp[-1].bias[-1], torch.tensor(config.score_bias))
    assert .0006 < reader.up.weight.std().item() < .0015


def test_successor_only_enters_shared_target_and_is_detached():
    torch.manual_seed(15)
    config = tiny_config()
    writer = DeltaWriter(config)
    with torch.no_grad():
        writer.successor_projection.weight.normal_(std=0.2)
    context, orders, successors = event_inputs(config)
    context.requires_grad_()
    successors.requires_grad_()
    caps = torch.full((len(context),), 3.)
    reader = DeltaReader(config)
    features, targets = writer.encode_values(context, orders, successors, up=reader.up, caps=caps)
    other_features, other_targets = writer.encode_values(context, orders, successors + 4, up=reader.up, caps=caps)
    assert torch.equal(features, other_features)
    assert not torch.allclose(targets, other_targets)
    assert targets.shape == (3, config.stored_value_dim)
    targets.square().sum().backward()
    assert successors.grad is None
    assert context.grad is not None and context.grad.abs().sum() > 0
    assert writer.successor_projection.weight.grad.abs().sum() > 0


def test_sequential_updates_preserve_orthogonal_direction_and_reweight_same_key():
    config = tiny_config()
    writer = DeltaWriter(config).double()
    feature = torch.zeros(config.feature_size, dtype=torch.float64)
    first_key = torch.zeros(config.heads, config.key_dim, dtype=torch.float64)
    first_key[:, 0] = 1
    second_key = torch.zeros_like(first_key)
    second_key[:, 1] = 1
    first_target = torch.arange(1, config.stored_value_dim + 1, dtype=torch.float64)
    second_target = -first_target
    state = torch.zeros(config.state_shape, dtype=torch.float64)
    state, beta, _ = writer.step(state, feature, first_key, first_target, 0)
    assert torch.equal(beta, beta.new_tensor([.5, .06]))
    old_read = torch.einsum("hrk,hk->hr", state, first_key)
    orthogonal, _, _ = writer.step(state, feature, second_key, second_target, 0)
    torch.testing.assert_close(torch.einsum("hrk,hk->hr", orthogonal, first_key), old_read)
    same, _, _ = writer.step(state, feature, first_key, second_target, 0)
    expected = ((1 - beta) * beta)[:, None] * first_target + beta[:, None] * second_target
    torch.testing.assert_close(torch.einsum("hrk,hk->hr", same[:, :-1], first_key), expected)
    # The allowed beta=1 endpoint exactly overwrites the addressed direction.
    overwriter = DeltaWriter(replace(config, fixed_write_beta=(1., 1.))).double()
    overwritten, _, _ = overwriter.step(state, feature, first_key, second_target, 0)
    torch.testing.assert_close(torch.einsum("hrk,hk->hr", overwritten[:, :-1], first_key), second_target.expand(config.heads, -1))


def test_state_adjoint_is_projector_recurrence_despite_gate_state_features():
    torch.manual_seed(31)
    config = tiny_config()
    writer = DeltaWriter(config).double()
    with torch.no_grad():
        writer.gate_mlp[-1].weight.normal_(std=0.2)
    state = torch.randn(config.state_shape, dtype=torch.float64, requires_grad=True)
    feature = torch.randn(config.feature_size, dtype=torch.float64)
    key = unit_normalize(torch.randn(config.heads, config.key_dim, dtype=torch.float64))
    target = torch.randn(config.stored_value_dim, dtype=torch.float64, requires_grad=True)
    updated, beta, score = writer.step(state, feature, key, target, 4)
    probe = torch.randn_like(updated)
    gradient = torch.autograd.grad((updated * probe).sum(), state, retain_graph=True)[0]
    expected = probe - beta.detach()[:, None, None] * torch.einsum("hrk,hk->hr", probe, key)[:, :, None] * key[:, None, :]
    torch.testing.assert_close(gradient, expected, atol=1e-12, rtol=1e-12)
    assert gradient.norm() <= probe.norm() + 1e-12
    score_state, score_target = torch.autograd.grad(score, (state, target), allow_unused=True)
    assert score_state is None or torch.count_nonzero(score_state) == 0
    assert score_target is not None and score_target.abs().sum() > 0


def test_batched_step_matches_scalar_outputs_and_gradients():
    torch.manual_seed(9)
    config = tiny_config()
    writer = DeltaWriter(config).double()
    with torch.no_grad():
        writer.gate_mlp[-1].weight.normal_(std=0.1)
    batch = 4
    state = torch.randn(batch, *config.state_shape, dtype=torch.float64, requires_grad=True)
    features = torch.randn(batch, config.feature_size, dtype=torch.float64, requires_grad=True)
    keys = unit_normalize(torch.randn(batch, config.heads, config.key_dim, dtype=torch.float64)).requires_grad_()
    targets = torch.randn(batch, config.stored_value_dim, dtype=torch.float64, requires_grad=True)
    counts = torch.tensor([0, 1, 4, 7])
    batched = writer.step(state, features, keys, targets, counts)
    individual = [writer.step(state[i], features[i], keys[i], targets[i], int(counts[i])) for i in range(batch)]
    reference = tuple(torch.stack([result[j] for result in individual]) for j in range(3))
    for actual, expected in zip(batched, reference):
        torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
    probes = tuple(torch.randn_like(result) for result in batched)
    variables = (state, features, keys, targets, *writer.gate_mlp.parameters())
    batch_grad = torch.autograd.grad(sum((a * p).sum() for a, p in zip(batched, probes)), variables)
    scalar_grad = torch.autograd.grad(sum((a * p).sum() for a, p in zip(reference, probes)), variables)
    for actual, expected in zip(batch_grad, scalar_grad):
        torch.testing.assert_close(actual, expected, atol=2e-12, rtol=2e-12)


def test_longer_state_adjoint_uses_reverse_time_product():
    torch.manual_seed(36)
    config = tiny_config()
    writer = DeltaWriter(config).double()
    with torch.no_grad():
        writer.gate_mlp[-1].weight.normal_(std=0.1)
    initial = torch.randn(config.state_shape, dtype=torch.float64, requires_grad=True)
    state = initial
    transitions = []
    for _ in range(6):
        key = unit_normalize(torch.randn(config.heads, config.key_dim, dtype=torch.float64))
        state, beta, _ = writer.step(state, torch.randn(config.feature_size, dtype=torch.float64),
                                     key, torch.randn(config.stored_value_dim, dtype=torch.float64), 3)
        transitions.append((key, beta.detach()))
    probe = torch.randn_like(state)
    actual = torch.autograd.grad((state * probe).sum(), initial)[0]
    expected = probe
    for key, beta in reversed(transitions):
        expected = expected - beta[:, None, None] * torch.einsum("hrk,hk->hr", expected, key)[:, :, None] * key[:, None, :]
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
    assert actual.norm() <= probe.norm() + 1e-12


def memory_forward(writer, reader, inputs, hidden):
    features, targets = writer.encode_values(*inputs, up=reader.up, caps=inputs[0].new_full((len(inputs[0]),), 3.))
    embeddings = torch.randn(max(len(targets), len(hidden)), writer.config.hidden_size,
                             generator=torch.Generator().manual_seed(309))
    keys = reader.keys(embeddings[:len(targets)])
    state = targets.new_zeros(writer.config.state_shape)
    occupancy = targets.new_zeros((writer.config.heads, writer.config.key_dim, writer.config.key_dim),
                                  dtype=torch.float32)
    mean = targets.new_zeros((writer.config.heads, writer.config.stored_value_dim))
    n = torch.zeros(writer.config.heads, dtype=torch.int64)
    for i in range(targets.shape[0]):
        occupancy, rates = writer.update_occupancy(occupancy, keys[i])
        mean, n = writer.update_mean(mean, n, targets[i], rates)
        state, _, _ = writer.step(state, features[i], keys[i], targets[i], 0, effective_beta=rates)
    directions, gates, _ = reader.query_components(hidden)
    return reader.read(state.unsqueeze(0).expand(hidden.shape[0], -1, -1, -1), directions,
                       targets.new_full((hidden.shape[0],), 3.0), targets.new_ones(hidden.shape[0]),
                       gates=gates, means=mean.expand(hidden.shape[0], -1, -1))[0]


def test_nonzero_free_up_starts_with_connected_writer_and_reader_gradients():
    torch.manual_seed(72)
    config = tiny_config()
    writer, reader = DeltaWriter(config), DeltaReader(config)
    inputs = event_inputs(config, 3)
    hidden = torch.randn(4, config.hidden_size)
    probe = torch.randn(4, config.hidden_size)
    parameters = list(writer.parameters()) + list(reader.parameters())
    residual = memory_forward(writer, reader, inputs, hidden)
    assert residual.abs().sum() > 0
    (residual * probe).sum().backward()
    # These assertions concern this nondegenerate fixture, not every parameter
    # on every example (e.g. the score output is unused by this read-only loss).
    for module in (reader.W1, reader.W2, writer.successor_projection,
                   reader.gate, reader.short_conv, reader.up):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in parameters)


def test_reader_uses_per_head_read_gates_cache_and_cap():
    torch.manual_seed(88)
    config = tiny_config()
    reader = DeltaReader(config)
    hidden = torch.randn(7, config.hidden_size)
    with torch.no_grad():
        reader.W2.weight.mul_(100)
        reader.gate.weight.normal_(std=.1)
    queries, _ = reader.queries(hidden)
    assert torch.all(queries.norm(dim=-1) <= 1.000001)
    first, cache = reader.queries(hidden[:3])
    second, _ = reader.queries(hidden[3:], cache)
    torch.testing.assert_close(torch.cat((first, second)), queries)
    states = torch.randn(7, *config.state_shape) * 10
    caps = torch.linspace(0., 2., 7)
    masks = torch.tensor([1., 1., 0.5, 0., 0.2, 1., 0.])
    directions, gates, _ = reader.query_components(hidden)
    means = torch.zeros(len(hidden), config.heads, config.stored_value_dim)
    residual, diagnostics = reader.read(states, directions, caps, masks, means=means, gates=gates)
    assert torch.all(residual.norm(dim=-1) <= caps * masks + 1e-6)
    assert torch.equal(residual[3], torch.zeros(config.hidden_size))
    assert diagnostics["state_frobenius"].shape == (7, config.heads)
    assert diagnostics["query_norms"].shape == (7, config.heads)
    assert all(not tensor.requires_grad for tensor in diagnostics.values())


def test_value_cap_matches_radial_formula_and_detached_ratios_per_event():
    cfg = tiny_config()
    writer = DeltaWriter(cfg).double()
    reader = DeltaReader(cfg).double()
    with torch.no_grad():
        reader.up.weight.normal_(std=2.)
        reader.up.bias.normal_(std=1.)
    inputs = event_inputs(cfg, 4, dtype=torch.float64)
    caps = torch.tensor([.05, .5, 3., 30.], dtype=torch.float64)
    features, targets, diagnostics = writer.encode_values(*inputs, up=reader.up, caps=caps, return_diagnostics=True)
    raw = reader.up(torch.nn.functional.silu(writer.value_in(features)
        + writer.successor_projection(inputs[2])))
    radii = raw.norm(dim=-1)
    expected = raw * (caps * (radii / caps).tanh() / radii)[:, None]
    projected = reader.project(targets)
    torch.testing.assert_close(projected, expected, atol=1e-13, rtol=1e-13)
    assert bool((projected.norm(dim=-1) <= caps * (1 + 1e-14)).all())
    torch.testing.assert_close(diagnostics["raw_ratio"], radii / caps)
    torch.testing.assert_close(diagnostics["capped_ratio"], (radii / caps).tanh())
    assert set(diagnostics) == {"raw_ratio", "capped_ratio"}
    assert all(value.grad_fn is None and not value.requires_grad for value in diagnostics.values())
    ordinary = writer.encode_values(*inputs, up=reader.up, caps=caps)
    assert len(ordinary) == 2
    torch.testing.assert_close(ordinary[0], features, atol=0, rtol=0)
    torch.testing.assert_close(ordinary[1], targets, atol=0, rtol=0)


def test_zero_value_cap_preserves_identity_gradient_at_zero_head():
    cfg = tiny_config()
    writer = DeltaWriter(cfg).double()
    inputs = event_inputs(cfg, dtype=torch.float64)
    reader = DeltaReader(cfg).double()
    with torch.no_grad():
        reader.up.weight.zero_()
        reader.up.bias.zero_()
    _, targets, diagnostics = writer.encode_values(*inputs, up=reader.up,
        caps=torch.tensor([.001, 1., 1e3], dtype=torch.float64), return_diagnostics=True)
    projected = reader.project(targets)
    assert projected.eq(0).all() and targets[:, -1].eq(1).all()
    projected.sum().backward()
    assert reader.up.weight.grad.abs().sum() > 0
    torch.testing.assert_close(reader.up.bias.grad, torch.full_like(reader.up.bias, len(targets)))
    assert all(value.eq(0).all() for value in diagnostics.values())


@pytest.mark.parametrize("caps", [None, [1., 1., 1.], torch.tensor(1.), torch.ones(3, 1),
    torch.tensor([1., 0., 1.]), torch.tensor([1., -1., 1.]), torch.tensor([1., float("nan"), 1.]),
    torch.tensor([1., float("inf"), 1.]), torch.ones(3, dtype=torch.bool)])
def test_value_cap_requires_positive_finite_event_vector(caps):
    cfg = tiny_config()
    with pytest.raises(ValueError, match="caps"):
        DeltaWriter(cfg).encode_values(*event_inputs(cfg), up=DeltaReader(cfg).up, caps=caps)


@pytest.mark.parametrize("beta", [0., -.1, .99, 1.01, float("nan"), float("inf"), True, ".99",
    (), (.5,), (.5, .06, .1), [.5, .06], (.5, 0.), (-.1, .06), (.5, 1.01),
    (float("nan"), .06), (.5, float("inf")), (True, .06), (.5, ".06")])
def test_invalid_fixed_beta_is_rejected(beta):
    with pytest.raises(ValueError, match="fixed_write_beta"):
        replace(tiny_config(), fixed_write_beta=beta)


def test_per_head_fixed_beta_round_trips_json_without_mutating_input():
    config = tiny_config()
    encoded = config.to_dict()
    assert encoded["fixed_write_beta"] == [.5, .06]
    decoded = json.loads(json.dumps(encoded))
    restored = MemoryConfig.from_dict(decoded)
    assert restored == config and restored.fixed_write_beta == (.5, .06)
    assert isinstance(restored.fixed_write_beta, tuple)
    decoded["fixed_write_beta"][0] = 1.
    assert restored.fixed_write_beta == (.5, .06)
    assert replace(config, fixed_write_beta=(1, .06)).fixed_write_beta == (1., .06)


@pytest.mark.parametrize("beta", [[.5], [.5, .06, .1], [.5, False], [.5, 0], [.5, None], .99])
def test_json_fixed_beta_must_have_two_valid_head_values(beta):
    values = tiny_config().to_dict()
    values["fixed_write_beta"] = beta
    with pytest.raises(ValueError, match="fixed_write_beta"):
        MemoryConfig.from_dict(values)


def test_fixed_beta_and_delta_update_do_not_depend_on_budget_score_head():
    cfg = tiny_config()
    writer = DeltaWriter(cfg).double()
    state = torch.randn(cfg.state_shape, dtype=torch.float64)
    feature = torch.randn(cfg.feature_size, dtype=torch.float64)
    key = unit_normalize(torch.randn(cfg.heads, cfg.key_dim, dtype=torch.float64))
    target = torch.randn(cfg.stored_value_dim, dtype=torch.float64, requires_grad=True)
    first = writer.step(state, feature, key, target, 2, return_logits=True)
    with torch.no_grad():
        writer.gate_mlp[-1].weight.fill_(200.)
        writer.gate_mlp[-1].bias.fill_(-100.)
    second = writer.step(state, feature, key, target, 2, return_logits=True)
    torch.testing.assert_close(second[0], first[0], atol=0, rtol=0)
    assert first[3] is second[3] is None
    assert torch.equal(first[1], first[1].new_tensor([.5, .06]))
    assert torch.equal(second[1], first[1]) and not first[1].requires_grad
    assert not torch.equal(first[2], second[2])
    second[0].square().sum().backward()
    assert target.grad.abs().sum() > 0
    assert all(p.grad is None for p in writer.gate_mlp.parameters())


def test_capped_values_still_require_final_read_cap_with_two_delta_heads():
    cfg = tiny_config()
    writer, reader = DeltaWriter(cfg).double(), DeltaReader(cfg).double()
    with torch.no_grad():
        reader.up.weight.zero_()
        reader.up.weight[0, 0] = 1
    cap = .7
    raw = torch.zeros(cfg.stored_value_dim, dtype=torch.float64)
    raw[0] = cap * torch.atanh(torch.tensor(.9, dtype=torch.float64))
    target = smooth_cap(raw, cap)
    keys = torch.eye(cfg.key_dim, dtype=torch.float64)[:2, None, :].expand(-1, cfg.heads, -1)
    state = torch.zeros(cfg.state_shape, dtype=torch.float64)
    mean = torch.zeros(cfg.heads, cfg.stored_value_dim, dtype=torch.float64)
    n = torch.zeros(cfg.heads, dtype=torch.int64)
    occupancy = torch.zeros(cfg.heads, cfg.key_dim, cfg.key_dim)
    # Orthogonal writes of opposite values can make a difference direction
    # exceed the cap even though the convex head mix cannot double it.
    for key, value in zip(keys, (-target, target)):
        occupancy, rates = writer.update_occupancy(occupancy, key)
        state, _, _ = writer.step(state, torch.zeros(cfg.feature_size, dtype=torch.float64),
                                  key, value, 0, effective_beta=rates)
        mean, n = writer.update_mean(mean, n, value, rates)
    direction = (keys[1] - keys[0]) / 2**.5
    residual, diagnostics = reader.read(state[None], direction[None],
        torch.tensor([cap], dtype=torch.float64), torch.ones(1, dtype=torch.float64),
        gates=torch.tensor([[.99, .5]], dtype=torch.float64), means=mean[None])
    expected_ratio = .99 * (2**.5 * target + mean.mean(dim=0)).norm().item() / cap
    assert diagnostics["precap_ratio"].item() == pytest.approx(expected_ratio, rel=2e-6)
    assert diagnostics["precap_ratio"].item() > 1
    assert residual.norm() <= cap
    assert residual.norm().item() / cap == pytest.approx(torch.tanh(torch.tensor(expected_ratio)).item(), rel=2e-6)
