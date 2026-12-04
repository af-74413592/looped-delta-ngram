"""CPU arithmetic and hook checks for second-layer unigram fusion."""
from contextvars import Context
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
from torch import nn

from looped_delta_ngram.train.qwen38.fusion import (
    ScopedUnigramFusion, UnigramFusionConfig, UnigramResidualFusion,
)


@pytest.fixture(autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def config(*, projection="broadcast", gate="sigmoid", accumulation="float32"):
    return UnigramFusionConfig(projection=projection, gate=gate, initial_gates=(.1, .2, .3, .4),
        projection_std=.002 if projection == "linear" else None, accumulation=accumulation)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("accumulation", ["native", "float32"])
def test_empty_read_is_exact_identity_and_broadcast_matches_explicit_streams(dtype, accumulation):
    torch.manual_seed(13)
    fusion = UnigramResidualFusion(config(gate="fixed", accumulation=accumulation))
    native = torch.randn(3, 2, 10240).to(dtype)
    valid = torch.tensor([[True, True, False], [True, False, True]])
    zero = torch.zeros(2, 3, 2560)
    assert torch.equal(fusion(native, zero, valid), native)
    unigram = torch.randn_like(zero)
    original = native.clone()
    actual = fusion(native, unigram, valid)
    branch = torch.where(valid[..., None], unigram, 0.)
    branch = (branch[:, :, None, :] * torch.tensor([.1, .2, .3, .4])[None, None, :, None])
    branch = branch.flatten(-2).transpose(0, 1)
    expected = (native + branch.to(dtype) if accumulation == "native"
                else (native.float() + branch).to(dtype))
    assert actual.dtype == dtype and torch.equal(actual, expected)
    assert torch.equal(native, original)
    assert torch.equal(actual[~valid.T], native[~valid.T])


def test_zero_trainable_read_keeps_writer_gradient_and_masked_nan_cannot_poison_it():
    fusion = UnigramResidualFusion(config())
    native = torch.randn(2, 1, 10240, requires_grad=True)
    unigram = torch.zeros(1, 2, 2560, requires_grad=True)
    valid = torch.tensor([[True, False]])
    with torch.no_grad():
        unigram[0, 1].fill_(float("nan"))
    output = fusion(native, unigram, valid)
    assert torch.equal(output, native)
    output.sum().backward()
    torch.testing.assert_close(unigram.grad[0, 0], torch.ones(2560))
    assert not unigram.grad[0, 1].count_nonzero()
    assert torch.equal(native.grad, torch.ones_like(native))
    assert fusion.gate_logits.grad is not None and not fusion.gate_logits.grad.count_nonzero()


def test_sigmoid_gates_learn_from_nonzero_reads_and_respect_native_gradient():
    fusion = UnigramResidualFusion(config())
    native = torch.zeros(2, 1, 10240, requires_grad=True)
    unigram = torch.ones(1, 2, 2560, requires_grad=True)
    result = fusion(native, unigram, torch.ones(1, 2, dtype=torch.bool))
    result.sum().backward()
    gates = torch.tensor([.1, .2, .3, .4])
    torch.testing.assert_close(fusion.gate_logits.grad, 2 * 2560 * gates * (1 - gates))
    torch.testing.assert_close(unigram.grad, torch.ones_like(unigram))
    assert torch.equal(native.grad, torch.ones_like(native))


def test_linear_projection_has_no_bias_zero_prior_and_full_gradient_path():
    torch.manual_seed(11)
    fusion = UnigramResidualFusion(config(projection="linear"))
    assert fusion.projection.bias is None
    assert fusion.projection.weight.shape == (10240, 2560)
    native = torch.randn(1, 1, 10240)
    mask = torch.ones(1, 1, dtype=torch.bool)
    assert torch.equal(fusion(native, torch.zeros(1, 1, 2560), mask), native)
    read = torch.randn(1, 1, 2560, requires_grad=True)
    output = fusion(native, read, mask)
    output.square().mean().backward()
    assert bool(fusion.projection.weight.grad.count_nonzero())
    assert bool(fusion.gate_logits.grad.count_nonzero())
    assert bool(read.grad.count_nonzero())
    description = fusion.contract()
    assert description["schema"] == "qwen38_unigram_ple_output_v1"
    assert (description["projection"], description["gate"]) == ("linear", "sigmoid")
    assert "formal_recipe" not in description
    assert not description["projection_bias"]
    assert not description["new_branch_convolution"]


def test_branch_precision_is_explicit_under_outer_autocast():
    fusion = UnigramResidualFusion(config())
    native = torch.randn(1, 1, 10240).bfloat16()
    read = torch.randn(1, 1, 2560)
    mask = torch.ones(1, 1, dtype=torch.bool)
    expected = fusion(native, read, mask)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = fusion(native, read, mask)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("gate", [1e-50, .9999999999])
def test_fp32_gate_rounding_cannot_create_infinite_untrainable_logits(gate):
    cfg = UnigramFusionConfig("broadcast", "sigmoid", (gate, .2, .3, .4), None, "float32")
    with pytest.raises(ValueError, match="FP32"):
        UnigramResidualFusion(cfg)


@pytest.mark.parametrize("scale", [1e-50, 1e100])
def test_projection_std_must_be_representable_in_its_actual_precision(scale):
    cfg = UnigramFusionConfig("linear", "sigmoid", (.1, .2, .3, .4), scale, "float32")
    with pytest.raises(ValueError, match="FP32"):
        UnigramResidualFusion(cfg)


class PLE(nn.Module):
    def forward(self, values):
        return values * 2


def fixture():
    ple = PLE()
    fusion = UnigramResidualFusion(config())
    scope = ScopedUnigramFusion(ple, fusion)
    x = torch.randn(2, 1, 10240, requires_grad=True)
    read = torch.ones(1, 2, 2560, requires_grad=True)
    mask = torch.ones(1, 2, dtype=torch.bool)
    return ple, fusion, scope, x, read, mask


def test_scoped_hook_preserves_previous_hooks_and_gradients_then_removes_only_itself():
    ple, fusion, scope, x, read, mask = fixture()
    captured = []
    handle = ple.register_forward_hook(lambda m, args, output: captured.append(output.detach().clone()))
    original_hooks = tuple(ple._forward_hooks)
    output = scope.run(lambda: ple(x), unigram=read, valid_mask=mask)
    assert torch.equal(captured[0], x.detach() * 2)
    torch.testing.assert_close(output, fusion(x * 2, read, mask))
    assert tuple(ple._forward_hooks) == original_hooks
    output.sum().backward()
    assert torch.equal(x.grad, torch.full_like(x, 2))
    assert bool(read.grad.count_nonzero()) and bool(fusion.gate_logits.grad.count_nonzero())
    assert torch.equal(ple(x), x * 2)
    handle.remove()


def test_hooks_do_not_leak_into_other_threads_or_independent_contexts():
    ple, _, scope, x, read, mask = fixture()
    with ThreadPoolExecutor(max_workers=1) as pool:
        def model():
            assert torch.equal(pool.submit(lambda: ple(x)).result(), x * 2)
            assert torch.equal(Context().run(lambda: ple(x)), x * 2)
            return ple(x)
        output = scope.run(model, unigram=read, valid_mask=mask)
    assert not torch.equal(output, x * 2)
    assert not ple._forward_hooks


@pytest.mark.parametrize("where", ["before", "after"])
def test_actual_exception_or_head_stop_propagates_unchanged_and_cleanup_is_reusable(where):
    ple, _, scope, x, read, mask = fixture()
    signal = RuntimeError("head stop or actual model error")
    def failed():
        if where == "after":
            ple(x)
        raise signal
    with pytest.raises(RuntimeError) as error:
        scope.run(failed, unigram=read, valid_mask=mask)
    assert error.value is signal
    assert not ple._forward_hooks and not scope._running
    output = scope.run(lambda: ple(x), unigram=read, valid_mask=mask)
    assert output.shape == x.shape


@pytest.mark.parametrize("count", [0, 2])
def test_missing_or_repeated_ple_calls_fail(count):
    ple, _, scope, x, read, mask = fixture()
    def model():
        result = x
        for _ in range(count):
            result = ple(result)
        return result
    with pytest.raises(RuntimeError, match="exactly once"):
        scope.run(model, unigram=read, valid_mask=mask)
    assert not ple._forward_hooks


def test_nested_scope_rejected_without_disabling_outer_call():
    ple, _, scope, x, read, mask = fixture()
    def model():
        with pytest.raises(RuntimeError, match="nested"):
            scope.run(lambda: ple(x), unigram=read, valid_mask=mask)
        return ple(x)
    scope.run(model, unigram=read, valid_mask=mask)
    assert not ple._forward_hooks


@pytest.mark.parametrize("overrides", [
    {"projection": "native_17th_head"}, {"gate": "unknown"}, {"initial_gates": (1, 2)},
    {"initial_gates": (0, .2, .3, .4)}, {"initial_gates": (True, .2, .3, .4)},
    {"projection_std": .1}, {"projection": "linear", "projection_std": 0},
    {"accumulation": "implicit"},
])
def test_no_implicit_or_invalid_recipe(overrides):
    values = dict(projection="broadcast", gate="sigmoid", initial_gates=(.1, .2, .3, .4),
                  projection_std=None, accumulation="float32")
    values.update(overrides)
    with pytest.raises(ValueError):
        UnigramFusionConfig(**values)


@pytest.mark.parametrize("failure", ["native_width", "read_width", "mask_dtype", "nan", "module_dtype"])
def test_wrong_layout_precision_and_invalid_addressed_read_fail(failure):
    fusion = UnigramResidualFusion(config())
    native = torch.zeros(2, 1, 10240)
    read = torch.zeros(1, 2, 2560)
    mask = torch.ones(1, 2, dtype=torch.bool)
    if failure == "native_width":
        native = native[..., :2560]
    elif failure == "read_width":
        read = read[..., :160]
    elif failure == "mask_dtype":
        mask = mask.long()
    elif failure == "nan":
        read[0, 0, 0] = float("nan")
    elif failure == "module_dtype":
        fusion = fusion.bfloat16()
    with pytest.raises(ValueError):
        fusion(native, read, mask)
