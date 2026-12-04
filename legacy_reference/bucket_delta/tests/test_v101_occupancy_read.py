"""Production checks of affine reads, detached occupancy and per-head event counting."""
import torch

from bucket_delta.config import MemoryConfig
from bucket_delta.modules import DeltaReader, DeltaWriter
from bucket_delta.numerics import smooth_cap


def config():
    return MemoryConfig(hidden_size=7, writer_width=3, heads=2, key_dim=3,
                        value_dim=3, cap_max=5., cap_frequency_scale=.2)


def history(writer, keys, values):
    cfg = writer.config
    state = values.new_zeros(cfg.state_shape)
    o = torch.zeros(cfg.heads, cfg.key_dim, cfg.key_dim)
    m = values.new_zeros(cfg.heads, cfg.stored_value_dim)
    n = torch.zeros(cfg.heads, dtype=torch.long)
    for key, value in zip(keys, values):
        o, rates = writer.update_occupancy(o, key)
        state, _, _ = writer.step(state, values.new_zeros(cfg.feature_size),
                                  key, value, 0, effective_beta=rates)
        m, n = writer.update_mean(m, n, value, rates)
    return state, o, m, n


def test_affine_read_and_ablation_against_dense_formula_including_gradients():
    cfg = config()
    reader = DeltaReader(cfg).double()
    gen = torch.Generator().manual_seed(17)
    rand = lambda *shape: torch.randn(*shape, dtype=torch.float64, generator=gen)
    state = rand(3, *cfg.state_shape).requires_grad_()
    m = rand(3, cfg.heads, cfg.stored_value_dim).requires_grad_()
    d = torch.nn.functional.normalize(rand(3, cfg.heads, cfg.key_dim), dim=-1).requires_grad_()
    gates = rand(3, cfg.heads).sigmoid().requires_grad_()
    caps, masks = rand(3).abs() + 1., torch.tensor([0., .5, 1.], dtype=torch.float64)
    actual, diag = reader.read(state, d, caps, masks, gates=gates, means=m)
    b = state[..., :-1, :] - m.unsqueeze(-1) * state[..., -1:, :]
    bd = (b @ d.unsqueeze(-1)).squeeze(-1)
    up = torch.cat((reader.up.weight, reader.up.bias[:, None]), dim=1)
    volume, mix = gates[:, :1], gates[:, 1:]
    def project(heads):
        y = volume * (mix * heads[:, 0] + (1 - mix) * heads[:, 1])
        assert torch.all(y.norm(dim=-1) <= volume[:, 0] * heads.norm(dim=-1).amax(-1) + 1e-12)
        return masks[:, None] * smooth_cap(y @ up.T, caps)
    expected = project(m + bd)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(diag["bd_ratio"], (bd @ up.T).norm(dim=-1) / caps[:, None])
    torch.testing.assert_close(diag["query_vectors"], d)
    torch.testing.assert_close(diag["query_norms"], torch.cat((volume * mix, volume * (1 - mix)), dim=-1))
    with reader.baseline_only():
        ablated, ad = reader.read(state, d, caps, masks, gates=gates, means=m)
        torch.testing.assert_close(ablated, project(m), atol=1e-12, rtol=1e-12)
        assert torch.equal(diag["read_gates"], ad["read_gates"])
    restored, _ = reader.read(state, d, caps, masks, gates=gates, means=m)
    assert torch.equal(restored, actual)
    probe = rand(*actual.shape)
    xs = (state, d, gates, m, reader.up.weight)
    for a, b in zip(torch.autograd.grad((actual * probe).sum(), xs),
                    torch.autograd.grad((expected * probe).sum(), xs)):
        torch.testing.assert_close(a, b, atol=1e-11, rtol=1e-11)
        assert a.abs().sum() > 0


def test_single_and_same_value_writes_cancel_direct_gradients_to_directions():
    cfg = config()
    reader, writer = DeltaReader(cfg).double(), DeltaWriter(cfg).double()
    gen = torch.Generator().manual_seed(91)
    rand = lambda *shape: torch.randn(*shape, dtype=torch.float64, generator=gen)
    value = rand(cfg.stored_value_dim)
    d, gates, _ = reader.query_components(rand(5, cfg.hidden_size))
    for writes in (1, 4):
        keys = reader.keys(rand(writes, cfg.hidden_size))
        state, o, m, n = history(writer, keys, value.expand(writes, -1))
        assert n.tolist() == [writes] * cfg.heads and o.grad_fn is None
        torch.testing.assert_close(m, value.expand_as(m))
        b = state[..., :-1, :] - m.unsqueeze(-1) * state[..., -1:, :]
        torch.testing.assert_close(b, torch.zeros_like(b), atol=1e-13, rtol=0)
        read, diag = reader.read(state.expand(5, -1, -1, -1), d, value.new_full((5,), 2),
                                 value.new_ones(5), gates=gates, means=m.expand(5, -1, -1))
        assert diag["bd_ratio"].max() < 1e-14
        grads = torch.autograd.grad(read.sum(), (reader.W1.weight, reader.W2.weight,
                                    reader.short_conv.weight, reader.gate.weight), retain_graph=True)
        assert all(g.abs().max() < 1e-12 for g in grads[:3])
        assert grads[-1].abs().sum() > 0


def test_orthogonal_lookup_perpendicular_fallback_and_per_head_zero_keys():
    cfg = config()
    writer = DeltaWriter(cfg).double()
    axes = torch.eye(3, dtype=torch.float64)
    values = torch.tensor([[.2, .1, -.3, .4], [1., 0., .5, .2]], dtype=torch.float64)
    keys = axes[:2, None].expand(-1, cfg.heads, -1)
    state, o, m, n = history(writer, keys, values)
    lookup = m[..., None] + state[..., :-1, :] - m[..., None] * state[..., -1:, :]
    torch.testing.assert_close(lookup[..., :2], values.T.expand(cfg.heads, -1, -1))
    torch.testing.assert_close(lookup[..., 2], m)
    skipped = keys.clone()
    skipped[0, 0] = 0
    skipped[1, 1] = 0
    sc, oc, mc, nc = history(writer, skipped, values)
    torch.testing.assert_close(mc, values.flip(0))
    assert nc.tolist() == [1, 1] and nc.dtype == torch.int64
    repeated = torch.cat((skipped, torch.zeros_like(skipped)))
    sz, oz, mz, nz = history(writer, repeated, torch.cat((values, values * 11)))
    assert all(torch.equal(a, b) for a, b in zip((sc, oc, mc, nc), (sz, oz, mz, nz)))


def test_coincident_keys_cancel_but_independent_tangents_separate():
    cfg = config()
    writer = DeltaWriter(cfg).double()
    keys = torch.zeros(2, cfg.heads, cfg.key_dim, dtype=torch.float64)
    keys[..., 0] = 1
    keys.requires_grad_()
    values = keys.new_tensor([[.1, .4, -.25, .2], [.5, -.1, .75, -.4]])
    state, _, m, n = history(writer, keys, values)
    b = state[..., :-1, :] - m.unsqueeze(-1) * state[..., -1:, :]
    torch.testing.assert_close(b, torch.zeros_like(b), atol=1.5e-7, rtol=0)
    # Probe a query perpendicular to the coincident axis and differentiate
    # along that tangent, independently for each of the two write keys.
    grads = torch.autograd.grad((m[:, 0] + b[:, 0, 1]).sum(), keys)[0]
    expected = (values[1, 0] - values[0, 0]) / (2 - keys.new_tensor(cfg.fixed_write_beta))
    torch.testing.assert_close(grads[0, :, 1], -expected, atol=2e-7, rtol=1e-6)
    torch.testing.assert_close(grads[1, :, 1], expected, atol=2e-7, rtol=1e-6)
