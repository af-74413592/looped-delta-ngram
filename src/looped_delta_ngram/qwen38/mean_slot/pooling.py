"""Bidirectional bidirectional excess-attention features from one frozen attention capture.

Both directions use the same strictly lower triangular excess matrix.  The
forward feature reduces its columns; the backward feature reduces its rows.
Only the two independent softplus parameters receive pooling gradients.
"""
from __future__ import annotations

import hashlib
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class BidirectionalExcessAttentionPool(nn.Module):
    def __init__(self, baseline: Tensor, kappa_forward_init: float,
                 kappa_backward_init: float | None = None, *, learnable: bool = True):
        super().__init__()
        if baseline.ndim != 2 or baseline.shape[0] != baseline.shape[1] or not baseline.shape[0]:
            raise ValueError("baseline must be a nonempty full-position square matrix")
        if not torch.isfinite(baseline).all() or bool(torch.any(baseline < 0)):
            raise ValueError("baseline attention sums must be finite and nonnegative")
        if kappa_backward_init is None:
            kappa_backward_init = kappa_forward_init
        self.register_buffer("baseline", baseline.detach().float().clone())
        for direction, value in (("forward", kappa_forward_init), ("backward", kappa_backward_init)):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("kappa initial values must be finite and strictly positive")
            inverse = value + math.log(-math.expm1(-value))
            self.register_parameter("rho_" + direction, nn.Parameter(
                torch.tensor(inverse, dtype=torch.float32, device=baseline.device),
                requires_grad=learnable))
        self.last_stats: dict = {}

    @property
    def kappa_forward(self) -> Tensor:
        return F.softplus(self.rho_forward)

    @property
    def kappa_backward(self) -> Tensor:
        return F.softplus(self.rho_backward)

    def forward(self, hidden: Tensor, summed_attention: Tensor, *,
                prefix_length: int = 0) -> tuple[Tensor, Tensor]:
        if hidden.ndim != 2 or type(prefix_length) is not int or prefix_length < 0:
            raise ValueError("hidden must be [body_length,H] with a nonnegative integer prefix_length")
        attention = summed_attention.detach()
        if attention.ndim == 3 and attention.shape[0] == 1:
            attention = attention[0]
        length, full_length = len(hidden), prefix_length + len(hidden)
        if attention.ndim != 2 or tuple(attention.shape) != (full_length, full_length):
            raise ValueError("attention must cover exactly the full prefix-plus-body block")
        if full_length > len(self.baseline):
            raise ValueError("block positions exceed the calibrated baseline")
        if hidden.device != self.baseline.device or attention.device != hidden.device:
            raise ValueError("hidden, attention and pool must be on the same device")
        if not torch.isfinite(attention).all() or not torch.isfinite(hidden).all():
            raise ValueError("pool inputs must be finite")
        kappas = (self.kappa_forward, self.kappa_backward)
        if any(not torch.isfinite(k) or not bool(k > 0) for k in kappas):
            raise FloatingPointError("softplus(rho) is nonfinite or underflowed; no kappa floor is applied")
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            body = hidden.detach().float()
            excess = (attention.float()[prefix_length:, prefix_length:] -
                      self.baseline[prefix_length:full_length, prefix_length:full_length])
            weights = excess.relu().tril(diagonal=-1)
            forward_weight, backward_weight = weights.sum(dim=0), weights.sum(dim=1)
            n_future = torch.arange(length - 1, -1, -1, device=hidden.device, dtype=torch.float32)
            n_past = torch.arange(length, device=hidden.device, dtype=torch.float32)
            forward_denominator = n_future * kappas[0] + forward_weight
            backward_denominator = n_past * kappas[1] + backward_weight
            # The empty eligible set has a defined zero output, with no epsilon.
            forward_denominator = torch.where(n_future > 0, forward_denominator,
                                              torch.ones_like(forward_denominator))
            backward_denominator = torch.where(n_past > 0, backward_denominator,
                                               torch.ones_like(backward_denominator))
            forward = (weights.transpose(0, 1) @ body) / forward_denominator[:, None]
            backward = (weights @ body) / backward_denominator[:, None]
        with torch.no_grad():
            self.last_stats = {"positions": length}
            for name, kappa, mass, count, denominator, pooled in (
                ("forward", kappas[0], forward_weight, n_future, forward_denominator, forward),
                ("backward", kappas[1], backward_weight, n_past, backward_denominator, backward),
            ):
                attenuation = mass / denominator
                norms = pooled.detach().norm(dim=-1)
                self.last_stats[name] = {
                    "kappa": float(kappa.detach()), "positions": length,
                    "weight_sum": mass.tolist(), "eligible_count": count.int().tolist(),
                    "mean_weight_per_eligible": (mass / count.clamp_min(1)).tolist(),
                    "attenuation": attenuation.tolist(), "pool_norm": norms.tolist(),
                    "mean_attenuation": float(attenuation.mean()) if length else 0.0,
                    "mean_pool_norm": float(norms.mean()) if length else 0.0,
                    "max_pool_norm": float(norms.max()) if length else 0.0,
                }
        return forward, backward

    def feature_quadruples(self, hidden: Tensor, summed_attention: Tensor, *,
                          prefix_length: int = 0, right_window: int = 4,
                          dtype: torch.dtype | None = None) -> Tensor:
        if type(right_window) is not int or right_window < 0:
            raise ValueError("right_window must be a nonnegative integer")
        forward, backward = self(hidden, summed_attention, prefix_length=prefix_length)
        body = hidden.detach().to(dtype=dtype or hidden.dtype)
        right_sum, right_count = torch.zeros_like(body), body.new_zeros(len(body))
        for offset in range(1, min(right_window, len(body) - 1) + 1):
            right_sum[:-offset] = right_sum[:-offset] + body[offset:]
            right_count[:-offset] = right_count[:-offset] + 1
        right = right_sum / right_count.clamp_min(1)[:, None]
        return torch.cat((body, right, forward.to(body.dtype), backward.to(body.dtype)), dim=-1)


@torch.no_grad()
def calibrate_bidirectional_two_pass(sample, indices, *, prefix_length: int,
                                    body_tokens: int = 128, progress=None):
    """Return B, kappa_forward, kappa_backward, statistics without retaining S.

The eligible pairs are identical for the two directions: each body pair j>t
appears once in a column and once in a row.  The Attention all-pair mean therefore
gives equal initial values, not tied parameters during subsequent training.
"""
    if (len(indices) < 2 or len(set(indices)) != len(indices)
            or type(prefix_length) is not int or prefix_length < 0
            or type(body_tokens) is not int or body_tokens < 2):
        raise ValueError("invalid two-pass geometry or repeated sample indices")
    full_length = prefix_length + body_tokens
    accumulator = torch.zeros(full_length, full_length, dtype=torch.float64)
    streams = [hashlib.sha256(), hashlib.sha256()]

    def capture(index, pass_index):
        summed = sample(index).detach()
        if summed.ndim == 3 and summed.shape[0] == 1:
            summed = summed[0]
        if tuple(summed.shape) != (full_length, full_length):
            raise ValueError("captured attention does not include exactly prefix plus body")
        summed = summed.to(device="cpu", dtype=torch.float32).contiguous()
        if not bool(torch.isfinite(summed).all()) or bool(torch.any(summed < 0)):
            raise ValueError("captured attention sums must be finite and nonnegative")
        if torch.count_nonzero(summed.triu(diagonal=1)):
            raise ValueError("captured attention is not causal")
        streams[pass_index].update(summed.numpy().tobytes())
        return summed

    for offset, index in enumerate(indices, 1):
        accumulator.add_(capture(index, 0).double())
        if progress is not None:
            progress(1, offset, len(indices))
    baseline = (accumulator / len(indices)).float().contiguous()
    total_excess, positive_pairs = 0.0, 0
    pairs_per_segment = body_tokens * (body_tokens - 1) // 2
    for offset, index in enumerate(indices, 1):
        summed = capture(index, 1)
        weights = (summed[prefix_length:, prefix_length:] -
                   baseline[prefix_length:, prefix_length:]).relu().tril(diagonal=-1)
        total_excess += float(weights.double().sum())
        positive_pairs += int(torch.count_nonzero(weights))
        if progress is not None:
            progress(2, offset, len(indices))
    pair_count = len(indices) * pairs_per_segment
    kappa = total_excess / pair_count
    if not math.isfinite(kappa) or kappa <= 0:
        raise ValueError("calibrated mean positive excess is not strictly positive; no kappa floor is applied")
    statistics = {
        "passes": 2, "samples_per_pass": len(indices), "body_pairs_per_segment": pairs_per_segment,
        "pair_count": pair_count, "positive_pair_count": positive_pairs,
        "positive_pair_fraction": positive_pairs / pair_count,
        "positive_excess_sum_fp64": total_excess,
        "baseline_accumulation": "FP64 arithmetic mean of full S over all selected segments, then cast to FP32",
        "kappa_definition": "sum over all samples and body j>t of ReLU(S_jt - saved_FP32_B_jt) / (samples * body_tokens * (body_tokens-1)/2)",
        "zero_pairs_in_denominator": True, "prefix_and_self_pairs_excluded_from_kappa": True,
        "not_an_average_over_tokens_or_only_positive_pairs": True,
        "pass1_attention_stream_sha256": streams[0].hexdigest(),
        "pass2_attention_stream_sha256": streams[1].hexdigest(),
        "two_pass_attention_bitexact": streams[0].digest() == streams[1].digest(),
        "kappa_forward_init": kappa, "kappa_backward_init": kappa,
        "direction_pair_sets_identical": True, "learned_parameters_tied": False,
    }
    return baseline, kappa, kappa, statistics
