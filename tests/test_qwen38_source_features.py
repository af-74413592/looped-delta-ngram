"""Native-shaped CPU capture and exact original V7.5 feature/gradient parity."""
from copy import deepcopy
from enum import Enum
import hashlib
import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from looped_delta_ngram.memory.bidirectional_attention import BidirectionalExcessAttentionPool
from looped_delta_ngram.train.qwen38.source_features import (
    NativeAttentionContract, NativeAttentionSite, NativeAttentionSumCapture, V75SourceFeatures,
)


class MaskType(Enum):
    causal = 1
    arbitrary = 2
    no_mask = 3


class NativeCore(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(num_attention_heads=4, num_query_groups=2, kv_channels=3,
            softmax_scale=0.25, softmax_type="vanilla", context_parallel_size=1)
        self.softmax_scale = 0.25
        self.qkv_format = "sbhd"
        self.attn_mask_type = MaskType.causal
        self.last = None
        self.fail = False

    def forward(self, query, key, value, attention_mask, attn_mask_type,
                attention_bias=None, packed_seq_params=None):
        self.last = (query.detach().clone(), key.detach().clone(),
                     None if attention_mask is None else attention_mask.detach().clone(), attn_mask_type)
        if self.fail:
            raise RuntimeError("native kernel failed")
        return torch.zeros(query.shape[0], query.shape[1], 12, device=query.device, dtype=query.dtype)


class NativeSelfAttention(nn.Module):
    def __init__(self, offset):
        super().__init__()
        self.core_attention = NativeCore()
        self.offset = offset
        self.mask_override = self.kind_override = None
        self.bias = self.packed = None
        self.query_length_offset = 0
        self.calls = 0

    def forward(self, ids, *, attention_mask):
        # This fixture represents Q/K AFTER the native normalization and RoPE.
        # The capture can only see the actual tensors passed to core_attention.
        time, batch = ids.shape[1], ids.shape[0]
        native = torch.arange(time * batch * 12, dtype=torch.float32).reshape(time, batch, 4, 3)
        query = (native * 0.17 + self.offset).sin()
        key = (native[:, :, :2] * 0.31 + self.offset).cos()
        if self.query_length_offset:
            query = query[:-self.query_length_offset]
        mask = attention_mask if self.mask_override is None else self.mask_override
        kind = MaskType.causal if self.kind_override is None else self.kind_override
        self.calls += 1
        return self.core_attention(query, key, torch.zeros_like(key), mask,
            attn_mask_type=kind, attention_bias=self.bias, packed_seq_params=self.packed)


class GatedDeltaNet(nn.Module):
    def forward(self, ids, **kwargs):
        return ids


class NativeLayer(nn.Module):
    def __init__(self, attention):
        super().__init__()
        self.self_attention = attention


class NativeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder = nn.Module()
        self.decoder.layers = nn.ModuleList([
            NativeLayer(NativeSelfAttention(0.2)), NativeLayer(GatedDeltaNet()),
            NativeLayer(NativeSelfAttention(1.3))])
        self.skip_last = self.reverse = self.repeat_first = self.head_stop = False
        self.eval()

    def forward(self, input_ids, position_ids=None, attention_mask=None, **kwargs):
        indices = [0, 1, 2]
        if self.reverse:
            indices = [2, 1, 0]
        if self.skip_last:
            indices = indices[:-1]
        for index in indices:
            self.decoder.layers[index].self_attention(input_ids, attention_mask=attention_mask)
            if index == 0 and self.repeat_first:
                self.decoder.layers[index].self_attention(input_ids, attention_mask=attention_mask)
        if self.head_stop:
            raise RuntimeError("pre-head stop")
        return input_ids


def contract(*, sites=None, excluded=("decoder.layers.1.self_attention",)):
    return NativeAttentionContract(tuple(sites or [
        NativeAttentionSite(f"decoder.layers.{index}.self_attention", 4, 2, 3, 0.25)
        for index in (0, 2)]), tuple(excluded), "a" * 64)


def inputs(batch=2, length=5):
    ids = torch.arange(batch * length).reshape(batch, length)
    mask = torch.ones(length, length, dtype=torch.bool).triu(1).expand(batch, 1, length, length).clone()
    return dict(input_ids=ids, position_ids=torch.arange(length).expand(batch, length), attention_mask=mask)


def reference_sum(model):
    total = None
    for index in (0, 2):
        core = model.decoder.layers[index].self_attention.core_attention
        query, key, mask, kind = core.last
        q = query.permute(1, 2, 0, 3)
        k = key.permute(1, 2, 0, 3).repeat_interleave(2, dim=1)
        score = q @ k.transpose(-2, -1) * core.softmax_scale
        if mask is None:
            mask = torch.ones(query.shape[0], query.shape[0], dtype=torch.bool).triu(1)
        summed = score.masked_fill(mask, -torch.inf).softmax(-1, dtype=torch.float32).sum(1)
        total = summed if total is None else total + summed
    return total


def test_native_core_inputs_head_layer_sum_and_inactive_hooks():
    model = NativeModel()
    capture = NativeAttentionSumCapture(model, contract())
    model(**inputs())
    assert capture.sum is None
    with torch.no_grad():
        capture.begin()
        model(**inputs())
        result = capture.end()
    assert torch.equal(result, reference_sum(model))
    assert result.shape == (2, 5, 5) and result.dtype == torch.float32
    assert not result.requires_grad and torch.count_nonzero(result.triu(1)) == 0
    torch.testing.assert_close(result.sum(-1), torch.full((2, 5), 8.0))
    assert [model.decoder.layers[i].self_attention.calls for i in (0, 2)] == [2, 2]
    capture.close()
    assert not model._forward_pre_hooks
    for index in (0, 2):
        core = model.decoder.layers[index].self_attention.core_attention
        assert not core._forward_pre_hooks and not core._forward_hooks
    capture.close()


def test_qsa_actual_dynamic_arbitrary_mode_true_means_blocked():
    model = NativeModel()
    args = inputs()
    mask = args["attention_mask"].clone()
    mask[:, :, 3:, 0] = True
    for index in (0, 2):
        attention = model.decoder.layers[index].self_attention
        attention.mask_override, attention.kind_override = mask, MaskType.arbitrary
        # The forward argument must override this stale module attribute.
        attention.core_attention.attn_mask_type = MaskType.causal
    capture = NativeAttentionSumCapture(model, contract())
    with torch.no_grad():
        capture.begin()
        model(**args)
        result = capture.end()
    assert torch.equal(result, reference_sum(model))
    assert torch.count_nonzero(result[:, 3:, 0]) == 0
    torch.testing.assert_close(result.sum(-1), torch.full((2, 5), 8.0))
    capture.close()


def test_source_pre_head_stop_does_not_require_model_post_hook():
    model = NativeModel()
    model.head_stop = True
    capture = NativeAttentionSumCapture(model, contract())
    with torch.no_grad():
        capture.begin()
        with pytest.raises(RuntimeError, match="pre-head stop"):
            model(**inputs())
        assert torch.equal(capture.end(), reference_sum(model))
    capture.close()


@pytest.mark.parametrize("mode", ["missing", "reverse", "duplicate", "kernel_failure", "double_forward"])
def test_full_core_sequence_enforced_and_abort_allows_retry(mode):
    model = NativeModel()
    capture = NativeAttentionSumCapture(model, contract())
    if mode == "missing":
        model.skip_last = True
    elif mode == "reverse":
        model.reverse = True
    elif mode == "duplicate":
        model.repeat_first = True
    elif mode == "kernel_failure":
        model.decoder.layers[2].self_attention.core_attention.fail = True
    with torch.no_grad():
        capture.begin()
        if mode in ("missing", "double_forward"):
            model(**inputs())
            if mode == "double_forward":
                with pytest.raises(RuntimeError, match="one native model"):
                    model(**inputs())
        else:
            with pytest.raises(RuntimeError):
                model(**inputs())
        with pytest.raises(RuntimeError, match="complete native"):
            capture.end()
        assert capture.sum is None
        capture.abort()
        model.skip_last = model.reverse = model.repeat_first = False
        model.decoder.layers[2].self_attention.core_attention.fail = False
        capture.begin()
        model(**inputs())
        assert capture.end().shape == (2, 5, 5)
    capture.close()


@pytest.mark.parametrize("mutation,match", [
    ("indices", "integer QSA"), ("additive", "additive"), ("future", "future key"),
    ("empty", "empty probability"), ("shape", "geometry"), ("ignored_selection", "arbitrary"),
    ("no_mask", "causal or QSA"), ("bias", "attention bias"), ("packed", "packed sequences"),
    ("short_query", "complete finite"),
])
def test_reject_unsupported_or_ambiguous_native_core_semantics(mutation, match):
    model = NativeModel()
    attention = model.decoder.layers[0].self_attention
    mask = inputs()["attention_mask"].clone()
    attention.kind_override = MaskType.arbitrary
    if mutation == "indices":
        attention.mask_override = torch.zeros(2, 5, 3, dtype=torch.long)
    elif mutation == "additive":
        attention.mask_override = mask.float()
    elif mutation == "future":
        mask[:, :, 0, 4] = False
        attention.mask_override = mask
    elif mutation == "empty":
        mask[:, :, 2, :] = True
        attention.mask_override = mask
    elif mutation == "shape":
        attention.mask_override = mask[:, 0]
    elif mutation == "ignored_selection":
        mask[:, :, 3:, 0] = True
        attention.mask_override, attention.kind_override = mask, MaskType.causal
    elif mutation == "no_mask":
        attention.kind_override = MaskType.no_mask
    elif mutation == "bias":
        attention.bias = torch.zeros(1)
    elif mutation == "packed":
        attention.packed = object()
    else:
        attention.query_length_offset = 1
    capture = NativeAttentionSumCapture(model, contract())
    with torch.no_grad():
        capture.begin()
        with pytest.raises(ValueError, match=match):
            model(**inputs())
        with pytest.raises(RuntimeError, match="complete native"):
            capture.end()
    capture.close()


@pytest.mark.parametrize("option,value", [
    ("inference_context", object()), ("packed_seq_params", object()),
    ("past_key_values", object()), ("sequence_len_offset", 2),
    ("position_ids", torch.ones(2, 5, dtype=torch.long)),
    ("attention_mask", torch.ones(2, 5, dtype=torch.bool)),
])
def test_reject_non_full_source_frames(option, value):
    model = NativeModel()
    capture = NativeAttentionSumCapture(model, contract())
    args = inputs()
    args[option] = value
    with torch.no_grad():
        capture.begin()
        with pytest.raises(ValueError):
            model(**args)
        capture.abort()
    capture.close()


def test_contract_requires_every_layer_real_gdn_and_exact_geometry():
    model = NativeModel()
    with pytest.raises(ValueError, match="every native"):
        NativeAttentionSumCapture(model, contract(excluded=()))
    with pytest.raises(ValueError, match="model order"):
        NativeAttentionSumCapture(model, contract(sites=list(reversed(contract().sites))))
    with pytest.raises(ValueError, match="actual GDN"):
        NativeAttentionSumCapture(model, contract(sites=[contract().sites[0]],
            excluded=("decoder.layers.1.self_attention", "decoder.layers.2.self_attention")))
    bad = NativeAttentionSite("decoder.layers.0.self_attention", 8, 2, 3, 0.25)
    with pytest.raises(ValueError, match="geometry"):
        NativeAttentionSumCapture(model, contract(sites=[bad, contract().sites[1]]))
    bad = NativeAttentionSite("decoder.layers.0.self_attention", 4, 2, 3, 0.3)
    with pytest.raises(ValueError, match="softmax scale"):
        NativeAttentionSumCapture(model, contract(sites=[bad, contract().sites[1]]))
    assert not model._forward_pre_hooks


def test_lifecycle_frozen_model_and_module_identity_guards():
    model = NativeModel()
    capture = NativeAttentionSumCapture(model, contract())
    with pytest.raises(RuntimeError, match="no_grad"):
        capture.begin()
    with torch.no_grad():
        model.train()
        with pytest.raises(ValueError, match="eval mode"):
            capture.begin()
        model.eval()
        model.extra = nn.Parameter(torch.ones(1))
        with pytest.raises(ValueError, match="frozen"):
            capture.begin()
        model.extra.requires_grad_(False)
        capture.begin()
        with pytest.raises(RuntimeError, match="already active"):
            capture.begin()
        capture.abort()
        model.decoder.layers[2].self_attention.core_attention = NativeCore().eval()
        with pytest.raises(ValueError, match="identity"):
            capture.begin()
    capture.close()
    with torch.no_grad(), pytest.raises(RuntimeError, match="closed"):
        capture.begin()


@pytest.mark.parametrize("field,value", [
    ("context_parallel_size", 2), ("sequence_parallel", True),
    ("window_size", (128, 0)), ("softmax_type", "off-by-one"),
    ("apply_query_key_layer_scaling", True), ("qk_clip", True), ("recompute_method", "uniform"),
])
def test_capture_rejects_unrepresented_execution_options(field, value):
    model = NativeModel()
    setattr(model.decoder.layers[0].self_attention.core_attention.config, field, value)
    with pytest.raises(ValueError):
        NativeAttentionSumCapture(model, contract())


def make_features(batch=2, length=9, dtype=torch.float32):
    generator = torch.Generator().manual_seed(741)
    hidden = torch.randn(batch, length, 2560, generator=generator, dtype=dtype, requires_grad=True)
    attention = torch.rand(batch, length, length, generator=generator).tril().requires_grad_()
    baseline = (torch.rand(length + 3, length + 3, generator=generator) * 0.1).tril()
    mask = torch.zeros(batch, length, dtype=torch.bool)
    mask[0, 2:7] = True
    if batch > 1:
        mask[1, 1:9] = True
    return hidden, attention, baseline, mask


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_v75_feature_and_pool_gradient_bitexact_original_parity(dtype):
    hidden, attention, baseline, mask = make_features(dtype=dtype)
    module = V75SourceFeatures(baseline, 0.2, 0.35, calibration_identity_sha256="b" * 64)
    original = BidirectionalExcessAttentionPool(baseline, 0.2, 0.35)
    result = module(hidden, mask, summed_attention=attention)
    expected = []
    for lane, (start, end) in enumerate(((2, 7), (1, 9))):
        values = original.feature_quadruples(hidden[lane, start:end], attention[lane, :end, :end],
            prefix_length=start, right_window=4, dtype=torch.float32)
        expected.append(torch.nn.functional.pad(values, (0, 0, start, 9 - end)))
    expected = torch.stack(expected)
    assert module.feature_dim == 10240
    assert torch.equal(result.values, expected)
    assert torch.count_nonzero(result.values[~mask]) == 0
    assert torch.equal(result.context_mask, mask) and result.context_mask.data_ptr() != mask.data_ptr()
    weight = torch.linspace(-0.7, 0.9, result.values.numel()).reshape_as(result.values)
    (result.values * weight).sum().backward()
    (expected * weight).sum().backward()
    for name in ("rho_forward", "rho_backward"):
        actual, reference = getattr(module.pool, name).grad, getattr(original, name).grad
        assert torch.equal(actual, reference) and bool(actual.abs() > 0)
    assert hidden.grad is None and attention.grad is None


def test_prefix_baseline_positions_suffix_and_empty_lane_isolation():
    hidden, attention, baseline, mask = make_features()
    mask[1] = False
    with torch.no_grad():
        hidden[~mask] = torch.nan
    module = V75SourceFeatures(baseline, 0.2, 0.35, calibration_identity_sha256="b" * 64)
    result = module(hidden, mask, summed_attention=attention)
    assert bool(torch.isfinite(result.values).all())
    assert torch.count_nonzero(result.values[1]) == 0
    base_body = module.pool.feature_quadruples(hidden[0, 2:7], attention[0, :7, :7],
        prefix_length=2, dtype=torch.float32)
    assert torch.equal(result.values[0, 2:7], base_body)
    # Full-position calibration must differ from silently resetting body to 0.
    wrong = module.pool.feature_quadruples(hidden[0, 2:7], attention[0, 2:7, 2:7],
        prefix_length=0, dtype=torch.float32)
    assert not torch.equal(base_body[:, 5120:], wrong[:, 5120:])
    changed = attention.detach().clone()
    changed[:, 7:, :] *= 20
    assert torch.equal(module(hidden, mask, summed_attention=changed).values, result.values)


@pytest.mark.parametrize("invalid", ["disjoint", "hidden_nan", "attention_nan", "future", "negative", "short_baseline"])
def test_source_feature_contract_rejections(invalid):
    hidden, attention, baseline, mask = make_features()
    if invalid == "disjoint":
        mask[0, 3] = False
    elif invalid == "hidden_nan":
        with torch.no_grad():
            hidden[0, 3, 4] = torch.nan
    elif invalid in ("attention_nan", "future", "negative"):
        attention = attention.detach().clone()
        attention[0, 0 if invalid == "future" else 3, 4 if invalid == "future" else 0] = {
            "attention_nan": float("nan"), "future": 1.0, "negative": -1.0}[invalid]
    else:
        baseline = baseline[:3, :3]
    module = V75SourceFeatures(baseline, 0.2, 0.35, calibration_identity_sha256="b" * 64)
    with pytest.raises(ValueError):
        module(hidden, mask, summed_attention=attention)


def test_feature_checkpoint_identity_and_independent_pool_parameters():
    _, _, baseline, _ = make_features()
    module = V75SourceFeatures(baseline, 0.2, 0.35, calibration_identity_sha256="b" * 64)
    assert all(isinstance(value, torch.Tensor) for value in module.state_dict().values())
    restored = V75SourceFeatures(baseline, 1.0, 1.0, calibration_identity_sha256="b" * 64)
    restored.load_state_dict(deepcopy(module.state_dict()))
    assert torch.equal(restored.pool.rho_forward, module.pool.rho_forward)
    assert torch.equal(restored.pool.rho_backward, module.pool.rho_backward)
    assert restored.pool.rho_forward is not restored.pool.rho_backward
    wrong = V75SourceFeatures(baseline, 0.2, 0.35, calibration_identity_sha256="c" * 64)
    with pytest.raises(ValueError, match="calibration identity"):
        wrong.load_state_dict(module.state_dict())
    changed = baseline.clone()
    changed[3, 1] += 0.1
    wrong_baseline = V75SourceFeatures(changed, 0.2, 0.35, calibration_identity_sha256="b" * 64)
    with pytest.raises(ValueError, match="calibration identity"):
        wrong_baseline.load_state_dict(module.state_dict())
    forged = deepcopy(module.state_dict())
    forged["pool.baseline"][3, 1] += 0.1
    with pytest.raises(ValueError, match="baseline content"):
        restored.load_state_dict(forged)
    captured = V75SourceFeatures(baseline, 0.2, 0.35, calibration_identity_sha256="b" * 64,
        capture_identity_sha256="a" * 64)
    with pytest.raises(ValueError, match="capture"):
        captured.load_state_dict(module.state_dict())


def test_feature_contract_json_binds_calibration_baseline_and_capture_identity():
    _, _, baseline, _ = make_features()
    module = V75SourceFeatures(baseline, 0.2, 0.35, calibration_identity_sha256="b" * 64,
        capture_identity_sha256="a" * 64)
    value = json.loads(json.dumps(module.contract()))
    assert value["capture_identity_sha256"] == "a" * 64
    assert value["calibration_identity_sha256"] == "b" * 64
    assert value["baseline_sha256"] == hashlib.sha256(baseline.numpy().tobytes()).hexdigest()
    assert value["features"] == ["H", "R4", "p_forward", "p_backward"]
    assert value["right_window"] == 4 and value["feature_dim"] == 10240
    assert value["pool_parameters_tied"] is False


@pytest.mark.parametrize("invalid", ["future", "overflow", "integer"])
def test_baseline_must_be_causal_and_finite_after_fp32_storage(invalid):
    baseline = torch.zeros(5, 5, dtype=torch.float64)
    if invalid == "future":
        baseline[0, 4] = 1
    elif invalid == "overflow":
        baseline[4, 0] = 1e300
    else:
        baseline = baseline.long()
    with pytest.raises(ValueError):
        V75SourceFeatures(baseline, 0.2, 0.35, calibration_identity_sha256="b" * 64)
