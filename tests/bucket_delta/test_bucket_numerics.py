import pytest
import torch

from looped_delta_ngram.qwen8b.bucket_delta.numerics import smooth_ball, smooth_cap, unit_normalize


@pytest.mark.parametrize("mapping", [smooth_ball, lambda x: smooth_cap(x, 0.37)])
def test_radial_maps_have_identity_jacobian_at_zero(mapping):
    zero = torch.zeros(5, dtype=torch.float64, requires_grad=True)
    assert torch.equal(mapping(zero), zero)
    jacobian = torch.autograd.functional.jacobian(mapping, zero)
    torch.testing.assert_close(jacobian, torch.eye(5, dtype=torch.float64), rtol=0, atol=0)
    assert torch.autograd.gradcheck(mapping, (zero,))


@pytest.mark.parametrize("scale", [1e-9, 0.002, 0.01, 0.3, 4.0])
def test_smooth_ball_matches_radial_definition_and_derivative(scale):
    vector = torch.tensor([0.2, -0.4, 0.7], dtype=torch.float64, requires_grad=True) * scale
    expected = vector * vector.norm().tanh() / vector.norm()
    torch.testing.assert_close(smooth_ball(vector), expected, rtol=1e-12, atol=1e-14)
    assert torch.autograd.gradcheck(smooth_ball, (vector,))


def test_cap_broadcasting_and_zero_cap():
    vectors = torch.tensor([[1., 2., 3.], [20., -40., 30.], [5., 4., 3.]], requires_grad=True)
    caps = torch.tensor([0.3, 2.0, 0.0])
    result = smooth_cap(vectors, caps)
    assert torch.all(result.norm(dim=-1) <= caps + 1e-6)
    assert torch.equal(result[-1], torch.zeros(3))
    result.sum().backward()
    assert torch.isfinite(vectors.grad).all()
    assert torch.equal(vectors.grad[-1], torch.zeros(3))
    with pytest.raises(ValueError):
        smooth_cap(vectors, -1.0)
    with pytest.raises(ValueError):
        smooth_cap(vectors, torch.ones(2))


def test_unit_normalization_handles_zero_and_preserves_direction():
    vectors = torch.tensor([[0., 0.], [3., 4.]], requires_grad=True)
    normalized = unit_normalize(vectors)
    torch.testing.assert_close(normalized, torch.tensor([[0., 0.], [0.6, 0.8]]))
    normalized.sum().backward()
    assert torch.isfinite(vectors.grad).all()


def test_large_but_finite_radius_is_bounded():
    vectors = torch.tensor([[10000., -20000.], [0., 0.]], requires_grad=True)
    mapped = smooth_ball(vectors)
    assert torch.isfinite(mapped).all()
    assert torch.all(mapped.norm(dim=-1) <= 1.000001)
    mapped.sum().backward()
    assert torch.isfinite(vectors.grad).all()
