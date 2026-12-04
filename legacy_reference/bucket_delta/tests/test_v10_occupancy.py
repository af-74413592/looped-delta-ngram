"""Direct matrix and repeated-direction references for the V10 writer."""
import torch

from bucket_delta.config import MemoryConfig
from bucket_delta.modules import DeltaWriter


def small_writer():
    return DeltaWriter(MemoryConfig(hidden_size=8, writer_width=4, head_dim=2,
        heads=2, value_dim=4, key_dim=3, fixed_write_beta=(.5, .06), cap_max=3., cap_frequency_scale=.3))


def test_directional_occupancy_against_dense_projectors_in_source_order():
    writer = small_writer()
    generator = torch.Generator().manual_seed(311)
    batches, heads, width = 3, 2, 3
    occupancy = torch.zeros(batches, heads, width, width, requires_grad=True)
    reference = occupancy.detach().double()
    beta = torch.tensor(writer.config.fixed_write_beta, dtype=torch.float64)
    alpha = 1 - (1 - beta).sqrt()
    for _ in range(80):
        key = torch.nn.functional.normalize(torch.randn(batches, heads, width, generator=generator),
                                            dim=-1).requires_grad_()
        before = occupancy.clone()
        updated, rates = writer.update_occupancy(occupancy, key)
        assert torch.equal(occupancy, before)
        assert updated.dtype == torch.float32 and not updated.requires_grad
        assert rates.dtype == torch.float32 and not rates.requires_grad
        assert torch.equal(updated, updated.transpose(-1, -2))
        c = key.detach().double().unsqueeze(-1)
        projector = c @ c.transpose(-1, -2)
        transition = torch.eye(width, dtype=torch.float64) - alpha[:, None, None] * projector
        reference = transition @ reference @ transition + beta[:, None, None] * projector
        after = (c.transpose(-1, -2) @ reference @ c)[..., 0, 0]
        expected_rates = beta / torch.minimum(torch.ones_like(after), torch.maximum(after, beta))
        torch.testing.assert_close(updated.double(), reference, atol=6e-7, rtol=4e-6)
        torch.testing.assert_close(rates.double(), expected_rates, atol=8e-7, rtol=4e-6)
        eigenvalues = torch.linalg.eigvalsh(updated.double())
        assert bool((eigenvalues >= -5e-6).all() & (eigenvalues <= 1 + 5e-6).all())
        occupancy = updated


def test_first_repeat_orthogonal_and_zero_keys_per_head():
    writer = small_writer()
    base = torch.tensor(writer.config.fixed_write_beta)
    key = torch.zeros(2, 3)
    key[:, 0] = 1
    occupancy = torch.zeros(2, 3, 3)
    for occurrence in range(1, 33):
        occupancy, rates = writer.update_occupancy(occupancy, key)
        target = 1 - (1 - base.double()) ** occurrence
        torch.testing.assert_close(occupancy[:, 0, 0].double(), target, rtol=4e-6, atol=1e-7)
        torch.testing.assert_close(rates.double(), base.double() / target, rtol=4e-6, atol=1e-7)
    key.zero_()
    key[0, 1] = 1
    after, rates = writer.update_occupancy(occupancy, key)
    assert torch.equal(rates, torch.tensor([1., 0.]))
    assert torch.equal(after[1], occupancy[1])
    assert torch.equal(after[0], occupancy[0] + torch.diag(torch.tensor([0., .5, 0.])))


def test_effective_write_differentiates_key_but_never_occupancy_or_rate():
    writer = small_writer().double()
    generator = torch.Generator().manual_seed(45)
    old = torch.eye(3).expand(2, 3, 3).clone().requires_grad_()
    key = torch.nn.functional.normalize(torch.randn(2, 3, generator=generator,
                                                    dtype=torch.float64), dim=-1).requires_grad_()
    state = torch.randn(writer.config.state_shape, generator=generator, dtype=torch.float64, requires_grad=True)
    target = torch.randn(writer.config.stored_value_dim, generator=generator, dtype=torch.float64, requires_grad=True)
    _, rates = writer.update_occupancy(old, key)
    actual, _, _ = writer.step(state, state.new_zeros(writer.config.feature_size), key, target,
                               0, effective_beta=rates)
    constant = rates.detach().double()
    target_augmented = torch.cat((target, target.new_ones(1)))
    residual = target_augmented - (state @ key.unsqueeze(-1)).squeeze(-1)
    expected = state + constant[:, None, None] * residual[:, :, None] * key[:, None, :]
    probe = torch.randn_like(state)
    variables = (state, key, target, old)
    gradients = torch.autograd.grad((actual * probe).sum(), variables, allow_unused=True)
    reference = torch.autograd.grad((expected * probe).sum(), variables, allow_unused=True)
    assert gradients[-1] is reference[-1] is None
    for actual_grad, expected_grad in zip(gradients[:3], reference[:3]):
        assert torch.isfinite(actual_grad).all() and actual_grad.abs().sum() > 0
        torch.testing.assert_close(actual_grad, expected_grad, atol=1e-12, rtol=1e-12)
