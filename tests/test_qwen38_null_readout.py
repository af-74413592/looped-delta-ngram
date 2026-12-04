"""CPU checks for the gamma-free four-candidate native Qwen3.8 router."""
import copy

import pytest
import torch

from looped_delta_ngram.train.qwen38.retrieval import (
    RetrievalState, V75NullReadout, V75ReadoutGate,
)
from looped_delta_ngram.train.qwen38.state import ZERO_BASE_BIAS_CORRECTED_EMA


@pytest.fixture(scope="module", autouse=True)
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def inputs(width, *, code_dim=4, hidden_size=8):
    generator = torch.Generator().manual_seed(107)
    values = torch.randn(5, 3, width, generator=generator)
    values[0].zero_()  # The caller supplies zero values for a missing address.
    codes = torch.randn(5, 3, code_dim, generator=generator)
    hidden = torch.randn(5, hidden_size, generator=generator)
    hits = torch.tensor([False, True, True, True, True])
    available = torch.tensor([[True, False, False], [True, True, True], [True, True, False],
                              [True, True, True], [True, False, False]])
    return values, codes, hidden, hits, available


def test_null_router_has_only_scalar_null_and_no_gamma_or_null_code_parameters():
    before = torch.get_rng_state().clone()
    router = V75NullReadout(12, 8, code_dim=4, seed=17)
    assert torch.equal(before, torch.get_rng_state())
    assert set(dict(router.named_parameters())) == {
        "code_projection.weight", "query_projection.weight", "bias_mixed", "bias_occurrence", "b_null"}
    assert not hasattr(router, "rho_a") and not hasattr(router, "tau")
    assert not hasattr(router, "openings")
    assert router.b_null.shape == () and router.b_null.item() == -1.
    assert router.contract()["candidates"] == ["mixed", "old", "new", "null"]
    assert router.contract()["gamma"] == "absent"
    assert router.contract()["null_value"] == 0.
    # The two banks can own independent instances even with identical seeds.
    other = V75NullReadout(12, 8, code_dim=4, seed=17)
    with torch.no_grad():
        router.b_null.add_(2.)
    assert other.b_null.item() == -1.
    assert router.b_null.data_ptr() != other.b_null.data_ptr()


@pytest.mark.parametrize("width", [16, 160, 2560])
def test_initial_null_minus_one_is_bitwise_three_way_force_open_forward(width):
    router = V75NullReadout(12, 8, code_dim=4, seed=41)
    reference = V75ReadoutGate(12, 8, code_dim=4, seed=41)
    reference.force_open = True
    args = inputs(width)
    expected, old_details = reference(*args, return_details=True)
    actual, details = router(*args, return_details=True)
    assert torch.equal(actual, expected)
    assert torch.equal(details["selected"], old_details["selected"])
    assert torch.equal(details["weights"][:, :3], old_details["weights"])
    assert torch.equal(details["logits"][:, :3], old_details["logits"])
    assert not details["null_selected"].any() and not details["weights"][:, 3].any()
    assert torch.equal(details["logits"][:, 3], torch.full((5,), -1.))


def test_null_minus_infinity_bypass_matches_trained_three_way_forward_with_finite_backward():
    router = V75NullReadout(12, 8, code_dim=4, seed=41)
    reference = V75ReadoutGate(12, 8, code_dim=4, seed=41)
    reference.force_open = True
    with torch.no_grad():
        for readout in (router, reference):
            readout.bias_mixed.fill_(-.15)
            readout.bias_occurrence.fill_(.25)
        router.b_null.fill_(-torch.inf)
    args = list(inputs(16))
    for index in range(3):
        args[index].requires_grad_()
    actual, details = router(*args, return_details=True)
    expected = reference(*args)
    assert torch.equal(actual, expected)
    assert not details["null_selected"].any()
    assert not details["probabilities"][:, 3].any()
    assert torch.isfinite(details["probabilities"]).all()
    weights = torch.linspace(.2, 1.5, actual.numel()).reshape_as(actual)
    gradients = torch.autograd.grad((actual * weights).sum(),
        [*args[:3], *router.parameters()], allow_unused=True)
    for gradient in gradients:
        if gradient is not None:
            assert torch.isfinite(gradient).all()
    assert gradients[-1] is not None  # query projection remains in the graph.
    b_null_gradient = torch.autograd.grad(router(*args).sum(), router.b_null)[0]
    assert b_null_gradient == 0 and torch.isfinite(b_null_gradient)


@pytest.mark.parametrize("b_null,selected", [(-1., 0), (3., 3)])
def test_null_scalar_learns_with_exact_zero_value_and_softmax_st_gradient(b_null, selected):
    router = V75NullReadout(2, 2, code_dim=2)
    with torch.no_grad():
        router.b_null.fill_(b_null)
    values = torch.tensor([[[1.], [2.], [4.]]], requires_grad=True)
    codes = torch.zeros(1, 3, 2)
    hidden = torch.zeros(1, 2)
    result, details = router(values, codes, hidden, torch.tensor([True]),
                             torch.ones(1, 3, dtype=torch.bool), return_details=True)
    assert details["selected"].item() == selected
    assert result.item() == (1. if selected == 0 else 0.)
    # A linear objective is meaningful even when hard routing selects zero;
    # a squared-zero loss would legitimately have no gradient on that batch.
    result.sum().backward()
    probabilities = details["probabilities"][0]
    expected = -probabilities[3] * (probabilities[:3] * values.detach()[0, :, 0]).sum()
    torch.testing.assert_close(router.b_null.grad, expected, atol=1e-7, rtol=1e-6)
    assert torch.isfinite(router.b_null.grad) and router.b_null.grad != 0
    if selected == 3:
        assert not values.grad.any()


def test_null_routing_keeps_code_features_query_hidden_and_projection_gradients():
    router = V75NullReadout(12, 8, code_dim=4, seed=41)
    values, _, hidden, hits, available = inputs(16)
    generator = torch.Generator().manual_seed(31)
    features = torch.randn(15, 12, generator=generator, requires_grad=True)
    codes = router.encode(features).reshape(5, 3, 4)
    hidden.requires_grad_()
    output = router(values, codes, hidden, hits, available)
    gradients = torch.autograd.grad(output.square().sum(),
        [features, hidden, router.code_projection.weight, router.query_projection.weight, router.b_null])
    for gradient in gradients:
        assert torch.isfinite(gradient).all() and bool(gradient.abs().sum() > 0)


def test_null_is_last_in_ties_and_unavailable_occurrences_cannot_win():
    router = V75NullReadout(2, 2, code_dim=2)
    codes, hidden = torch.zeros(1, 3, 2), torch.zeros(1, 2)
    with torch.no_grad():
        router.bias_mixed.zero_()
        router.bias_occurrence.zero_()
        router.b_null.zero_()
    _, selected, _ = router.route(codes, hidden, torch.ones(1, 3, dtype=torch.bool))
    assert selected.item() == 0
    with torch.no_grad():
        router.bias_mixed.fill_(-1.)
    _, selected, _ = router.route(codes, hidden, torch.ones(1, 3, dtype=torch.bool))
    assert selected.item() == 1
    weights, selected, logits = router.route(codes, hidden, torch.tensor([[True, False, False]]))
    assert selected.item() == 3 and weights.tolist() == [[0., 0., 0., 1.]]
    assert torch.isneginf(logits[0, 1:3]).all()


def test_three_existing_candidates_keep_the_current_mask_exactly_once():
    state = RetrievalState.empty("unigram", 2, code_dim=2)
    owner, row = torch.tensor([0]), torch.tensor([7])
    for block, value, code in ((0, [2., 4.], [1., 0.]), (1, [8., 12.], [-1., 0.])):
        state = state.write_block(owner, row, torch.tensor([value]), torch.tensor([code]),
            block_indices={0: block}, mode=ZERO_BASE_BIAS_CORRECTED_EMA, alpha=.99)
    mask = torch.tensor([.25], requires_grad=True)
    candidates = state.candidates(owner, row, torch.tensor([[10., 20.]]), mask=mask)
    router = V75NullReadout(2, 2, code_dim=2)
    with torch.no_grad():
        router.query_projection.weight.copy_(torch.eye(2))
        router.bias_mixed.fill_(-10.)
        router.b_null.fill_(-torch.inf)
    result, details = router(candidates.values, candidates.codes, torch.tensor([[1., 0.]]),
                             candidates.hits, candidates.available, return_details=True)
    assert details["selected"].item() == 1
    assert torch.equal(result, torch.tensor([[.5, 1.]]))
    gradient = torch.autograd.grad(result.sum(), mask)[0]
    assert torch.equal(gradient, torch.tensor([6.]))


def test_diagnostics_are_detached_without_persisting_query_tensors_and_state_roundtrips():
    router = V75NullReadout(12, 8, code_dim=4)
    args = list(inputs(16))
    for index in range(3):
        args[index].requires_grad_()
    attributes = set(vars(router))
    state = copy.deepcopy(router.state_dict())
    output, details = router(*args, record_stats=True, return_details=True)
    assert output.requires_grad and set(vars(router)) == attributes
    assert all(not value.requires_grad and value.grad_fn is None for value in details.values())
    for name, value in state.items():
        assert torch.equal(router.state_dict()[name], value)
    with torch.no_grad():
        router.b_null.fill_(.75)
    restored = V75NullReadout(12, 8, code_dim=4, seed=99)
    restored.load_state_dict(router.state_dict(), strict=True)
    assert torch.equal(restored(*args), router(*args))


def test_empty_query_batch_is_supported_without_null_state_accumulation():
    router = V75NullReadout(3, 2, code_dim=2)
    output, details = router(torch.empty(0, 3, 4), torch.empty(0, 3, 2), torch.empty(0, 2),
        torch.empty(0, dtype=torch.bool), torch.empty(0, 3, dtype=torch.bool), return_details=True)
    assert output.shape == (0, 4) and details["selected"].shape == (0,)
    assert details["probabilities"].shape == (0, 4)


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_nonfinite_null_values_other_than_the_explicit_bypass_fail(value):
    router = V75NullReadout(12, 8, code_dim=4)
    with torch.no_grad():
        router.b_null.fill_(value)
    with pytest.raises(ValueError, match="finite or -inf"):
        router(*inputs(16))
