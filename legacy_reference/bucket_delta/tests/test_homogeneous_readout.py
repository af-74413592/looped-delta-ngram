"""Actual read-path checks for the free, homogeneous output projection."""
from copy import deepcopy

import torch
from torch.utils.checkpoint import checkpoint

from bucket_delta.config import MemoryConfig
from bucket_delta.modules import DeltaReader
from bucket_delta.numerics import smooth_ball, smooth_cap


def reader_fixture():
    config = MemoryConfig(hidden_size=16, writer_width=5, head_dim=3,
        heads=2, value_dim=5, key_dim=4, cap_max=3., cap_frequency_scale=.03,
        fixed_write_beta=(.5, .06))
    reader = DeltaReader(config).double()
    generator = torch.Generator().manual_seed(430)
    with torch.no_grad():
        reader.up.bias.normal_(generator=generator, std=.04)
        reader.up.weight.mul_(2.5)
        reader.up.weight.add_(torch.randn(reader.up.weight.shape,
            generator=generator, dtype=torch.float64) * .12)
    return reader


def inputs(reader, count=5):
    cfg = reader.config
    generator = torch.Generator().manual_seed(431)
    states = (torch.randn(count, *cfg.state_shape, generator=generator,
                         dtype=torch.float64) * .2).requires_grad_()
    queries = (0.5 * smooth_ball(torch.randn(count, cfg.heads * cfg.key_dim,
        generator=generator, dtype=torch.float64))).reshape(count, cfg.heads, cfg.key_dim).detach().requires_grad_()
    caps = torch.linspace(.4, 2., count, dtype=torch.float64)
    masks = torch.linspace(0., 1., count, dtype=torch.float64)
    probe = torch.randn(count, cfg.hidden_size, generator=generator, dtype=torch.float64)
    return states, queries, caps, masks, probe


def neutral_read(reader, states, queries, caps, masks):
    """Choose volume and mix to give each normalized direction its original coefficient."""
    norms = queries.norm(dim=-1)
    direction = queries / norms.clamp_min(1e-12).unsqueeze(-1)
    volume = norms.sum(-1)
    mix = norms[:, 0] / volume.clamp_min(1e-12)
    gates = torch.stack((volume, mix), dim=-1)
    means = states.new_zeros(len(states), reader.config.heads, reader.config.stored_value_dim)
    return reader.read(states, direction, caps, masks, gates=gates, means=means)


def test_homogeneous_projection_and_masked_cap_with_free_weight_and_bias():
    reader = reader_fixture()
    states, queries, caps, masks, _ = inputs(reader)
    zero_row = states.new_zeros(reader.config.stored_value_dim)
    assert reader.up.bias.count_nonzero() and reader.project(zero_row).count_nonzero() == 0
    residual, diag = neutral_read(reader, states, queries, caps, masks)
    low_rank = torch.einsum("thrk,thk->tr", states[:, :, :-1, :], queries)
    projected = low_rank[:, :-1] @ reader.up.weight.T + low_rank[:, -1:] * reader.up.bias
    torch.testing.assert_close(residual, masks[:, None] * smooth_cap(projected, caps), atol=2e-12, rtol=2e-12)
    torch.testing.assert_close(diag["precap_ratio"], projected.norm(dim=-1) / caps)
    assert residual[0].eq(0).all()
    assert bool((residual.norm(dim=-1) <= caps * masks + 1e-12).all())
    assert all(not value.requires_grad for value in diag.values())


def test_raw_up_parameter_and_persistent_state_do_not_mutate_during_read_backward():
    reader = reader_fixture()
    raw_parameter = reader.up.weight
    names = tuple(dict(reader.named_parameters()))
    before = {name: value.detach().clone() for name, value in reader.state_dict().items()}
    versions = {name: value._version for name, value in reader.named_parameters()}
    buffers = {name: value.detach().clone() for name, value in reader.named_buffers()}
    states, queries, caps, masks, probe = inputs(reader)
    output = neutral_read(reader, states, queries, caps, masks)[0]
    (output * probe).sum().backward()
    assert reader.up.weight is raw_parameter
    assert dict(reader.named_parameters())["up.weight"] is raw_parameter
    assert tuple(dict(reader.named_parameters())) == names
    assert "up.weight" in before and not any("parametrizations" in name for name in names)
    assert before.keys() == reader.state_dict().keys()
    assert all(torch.equal(value, reader.state_dict()[name]) for name, value in before.items())
    assert versions == {name: value._version for name, value in reader.named_parameters()}
    assert buffers.keys() == dict(reader.named_buffers()).keys()
    assert all(torch.equal(value, dict(reader.named_buffers())[name]) for name, value in buffers.items())
    for gradient in (raw_parameter.grad, states.grad, queries.grad):
        assert gradient is not None and torch.isfinite(gradient).all() and gradient.abs().sum() > 0
    assert states.grad[0].eq(0).all() and queries.grad[0].eq(0).all()


def test_actual_read_checkpoint_replay_preserves_outputs_and_gradients():
    plain = reader_fixture()
    replayed = deepcopy(plain)
    states, queries, caps, masks, probe = inputs(plain)
    replay_states = states.detach().clone().requires_grad_()
    replay_queries = queries.detach().clone().requires_grad_()
    expected = neutral_read(plain, states, queries, caps, masks)[0]
    expected_gradients = torch.autograd.grad((expected * probe).sum(),
        (states, queries, plain.up.weight))
    calls = []

    def read(current_states, current_queries):
        calls.append(1)
        return neutral_read(replayed, current_states, current_queries, caps, masks)[0]

    actual = checkpoint(read, replay_states, replay_queries, use_reentrant=False,
                        preserve_rng_state=True)
    actual_gradients = torch.autograd.grad((actual * probe).sum(),
        (replay_states, replay_queries, replayed.up.weight))
    assert len(calls) == 2
    assert torch.equal(actual, expected)
    for actual_gradient, expected_gradient in zip(actual_gradients, expected_gradients):
        assert torch.isfinite(actual_gradient).all()
        assert torch.equal(actual_gradient, expected_gradient)
    assert actual_gradients[-1].abs().sum() > 0
