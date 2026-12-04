"""Independent multi-head delta writer and a single shared read path.

The fixed-beta state Jacobian is nonexpansive, not a bound on state norm or
on the actual forward map after recomputing source features. Likewise,
nonzero initialization makes gradient paths available; it cannot guarantee
that every parameter receives a nonzero gradient on every training example.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .attention import ShortConv, ShortConvState
from .config import MemoryConfig
from .numerics import _tanhc_squared, smooth_cap, unit_normalize


def _mlp(input_size: int, width: int, output_size: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(input_size, width, dtype=torch.float32), nn.SiLU(),
                         nn.Linear(width, output_size, dtype=torch.float32))


_baseline_readers = ContextVar("baseline_readers", default=frozenset())


def _value_scale(hidden, weight, bias, caps):
    """Keep only scalars per event across the local recomputation boundary."""
    raw = F.linear(hidden, weight, bias)
    scaled_sq = (raw / caps[:, None]).square().sum(dim=-1, keepdim=True)
    return _tanhc_squared(scaled_sq), scaled_sq.detach().sqrt().squeeze(-1)


def project_value(value, weight, bias):
    """Linear map on homogeneous coordinates, including mixed and scaled biases."""
    return F.linear(value[..., :-1], weight) + value[..., -1:] * bias


class DeltaWriter(nn.Module):
    """Encode events, then apply step() sequentially in source-token order."""

    def __init__(self, config: MemoryConfig):
        super().__init__()
        self.config = config
        base_beta = torch.tensor(config.fixed_write_beta, dtype=torch.float32)
        # beta/(1+sqrt(1-beta)) avoids cancellation for very slow heads.
        self.register_buffer("_base_beta", base_beta, persistent=False)
        self.register_buffer("_occupancy_alpha", base_beta / (1 + (1 - base_beta).sqrt()), persistent=False)
        # Module constructors also draw random values. Fork the RNG around all
        # construction, not just the final explicit initialization operations.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(config.seed)
            self.head_embedding = nn.Embedding(len(config.orders), config.head_dim, dtype=torch.float32)
            self.value_in = nn.Linear(config.feature_size, config.writer_width, dtype=torch.float32)
            self.successor_projection = nn.Linear(config.hidden_size, config.writer_width, bias=False, dtype=torch.float32)
            gate_size = config.feature_size + 2 * config.heads * config.stored_value_dim + 2
            # The remaining head scores the budget; write beta is a constant.
            self.gate_mlp = _mlp(gate_size, config.writer_width, 1)
            nn.init.normal_(self.head_embedding.weight, std=0.02)
            nn.init.zeros_(self.successor_projection.weight)
            with torch.no_grad():
                nn.init.normal_(self.gate_mlp[-1].weight, std=1e-3)
                self.gate_mlp[-1].bias.fill_(config.score_bias)

    def encode_values(self, context_quadruples: Tensor, order_indices: Tensor,
                      successor_embeddings: Tensor, *, caps: Tensor, up: nn.Linear,
                      return_diagnostics: bool = False):
        """Return features[N,F] and row-capped targets[N,R]; never encode keys.

        Context accepts [N,4,D] or its flattened [N,4D] representation. Frozen
        observations are detached by the source feature builder; context itself
        is not detached here, so learned source pooling remains trainable.
        Successor embeddings are detached and enter only the value pathway.
        caps[N] are the positive frequency-derived C_j of each resolved event.
        The same smooth radial cap as V7.5 preserves the zero-head Jacobian.
        """
        cfg = self.config
        if context_quadruples.ndim == 3 and context_quadruples.shape[1:] == (4, cfg.hidden_size):
            context_quadruples = context_quadruples.flatten(1)
        if context_quadruples.ndim != 2 or context_quadruples.shape[1] != 4 * cfg.hidden_size:
            raise ValueError("context_quadruples must have shape [N,4,D] or [N,4D]")
        count = context_quadruples.shape[0]
        if order_indices.shape != (count,) or order_indices.dtype not in (torch.int32, torch.int64):
            raise ValueError("order_indices must be integer zero-based order indices [N]")
        if successor_embeddings.shape != (count, cfg.hidden_size):
            raise ValueError("successor_embeddings must have shape [N,D]")
        if (not isinstance(caps, Tensor) or caps.shape != (count,) or caps.dtype == torch.bool
                or caps.is_complex() or bool((~torch.isfinite(caps) | (caps <= 0)).any())):
            raise ValueError("caps must be a finite positive Tensor[N]")
        parameter = self.head_embedding.weight
        caps = caps.to(device=parameter.device, dtype=parameter.dtype)
        if bool((~torch.isfinite(caps) | (caps <= 0)).any()):
            raise ValueError("caps must remain finite and positive in the writer dtype")
        context = context_quadruples.to(device=parameter.device, dtype=parameter.dtype)
        successors = successor_embeddings.detach().to(device=parameter.device, dtype=parameter.dtype)
        order_features = self.head_embedding(order_indices.to(device=parameter.device))
        features = torch.cat((context, order_features), dim=-1)
        h = F.silu(self.value_in(features) + self.successor_projection(successors))
        if cfg.checkpoint_value_scale and torch.is_grad_enabled():
            scale, ratio = checkpoint(_value_scale, h, up.weight, up.bias, caps,
                                      use_reentrant=False, preserve_rng_state=False)
        else:
            scale, ratio = _value_scale(h, up.weight, up.bias, caps)
        targets = torch.cat((h, torch.ones_like(scale)), dim=-1) * scale
        if return_diagnostics:
            with torch.no_grad():
                diagnostics = {"raw_ratio": ratio, "capped_ratio": ratio * scale.squeeze(-1)}
            return features, targets, diagnostics
        return features, targets

    @torch.no_grad()
    def update_occupancy(self, occupancy: Tensor, key: Tensor) -> tuple[Tensor, Tensor]:
        """Update one event per physical row, independently by head, in FP32.

        Expand A O A with A = I - alpha c c^T using symmetry of O.
        The rank-one products cost O(K²) per row/head. Inputs may be batched.
        """
        if (key.ndim not in (2, 3) or key.shape[-2:] != (self.config.heads, self.config.key_dim)
                or occupancy.shape != (*key.shape, key.shape[-1])
                or occupancy.dtype != torch.float32 or occupancy.device != key.device):
            raise ValueError("occupancy must be FP32 [rows?, heads, K, K] on the key device")
        c = key.float()
        beta, alpha = self._base_beta.float(), self._occupancy_alpha.float()
        oc = (occupancy * c.unsqueeze(-2)).sum(-1)
        before = (c * oc).sum(-1)
        cross = c.unsqueeze(-1) * oc.unsqueeze(-2)
        projector = c.unsqueeze(-1) * c.unsqueeze(-2)
        updated = (occupancy - alpha[:, None, None] * (cross + cross.transpose(-2, -1))
                   + (beta + alpha.square() * before)[..., None, None] * projector)
        norm_sq = c.square().sum(-1)
        after = (1 - alpha * norm_sq).square() * before + beta * norm_sq.square()
        rates = torch.where(norm_sq > 0, beta / after.clamp_min(beta).clamp_max(1.), 0.)
        return updated, rates

    def update_mean(self, mean: Tensor, event_counts: Tensor, target: Tensor,
                    effective_beta: Tensor) -> tuple[Tensor, Tensor]:
        """Use base beta for the bias-corrected EMA. A zero write rate skips that head."""
        valid = effective_beta > 0
        counts = event_counts + valid.to(torch.int64)
        # Avoid cancellation for slow heads and log(0) * 0 when beta = 1.
        beta = self._base_beta.double()
        denominator = -torch.expm1(counts.clamp_min(1) * torch.log1p(-beta))
        corrected = torch.where(counts == 1, 1., beta / denominator)
        rate = torch.where(valid, corrected, 0.).to(mean.dtype)
        return mean + rate.unsqueeze(-1) * (target.unsqueeze(-2) - mean), counts

    def step(self, state: Tensor, feature: Tensor, key: Tensor, target: Tensor,
             block_count: int | Tensor, *, effective_beta: Tensor | None = None,
             return_logits: bool = False):
        """One event per row; block_count stays constant throughout a block.

        Accepts a single row or a common leading batch dimension on all four
        tensors. Batched counts may be integer Tensor[B] or a broadcast int.
        Batching is across independent rows, never across dependent events of
        one row; the caller remains responsible for each row's event order.
        BucketMemory supplies the effective rates from update_occupancy. The
        standalone fixed-rate S operator remains available when omitted.
        """
        cfg = self.config
        batched = state.ndim == 4
        leading = (state.shape[0],) if batched else ()
        if state.shape != (*leading, *cfg.state_shape) or feature.shape != (*leading, cfg.feature_size):
            raise ValueError("state or feature has incompatible shape")
        if key.shape != (*leading, cfg.heads, cfg.key_dim) or target.shape != (*leading, cfg.stored_value_dim):
            raise ValueError("key or target has incompatible shape")
        reference = self.value_in.weight
        state, feature, key, target = (t.to(device=reference.device, dtype=reference.dtype)
                                       for t in (state, feature, key, target))
        if not batched:
            state, feature, key, target = (t.unsqueeze(0) for t in (state, feature, key, target))
        if type(block_count) is int and block_count >= 0:
            counts = state.new_full((state.shape[0],), block_count)
        elif (isinstance(block_count, Tensor) and block_count.dtype in (torch.int32, torch.int64)
              and block_count.shape == (state.shape[0],) and torch.all(block_count >= 0)):
            counts = block_count.to(device=reference.device, dtype=reference.dtype)
        else:
            raise ValueError("block_count must be a nonnegative int or integer Tensor[B]")
        prediction = torch.einsum("bhrk,bhk->bhr", state, key)
        old_prediction = prediction[..., :-1].detach()
        gate_residual = target.unsqueeze(1) - old_prediction
        gate_input = torch.cat((feature, old_prediction.flatten(1), gate_residual.flatten(1),
                                counts.log1p().unsqueeze(1),
                                torch.log1p(torch.linalg.vector_norm(state[..., :-1, :].detach(), dim=(1, 2, 3))).unsqueeze(1)), dim=1)
        gate_output = self.gate_mlp(gate_input)
        if effective_beta is None:
            beta = state.new_tensor(cfg.fixed_write_beta).expand(state.shape[0], -1)
        else:
            if effective_beta.shape != (*leading, cfg.heads):
                raise ValueError("effective_beta must have one scalar per row and head")
            beta = effective_beta.detach().to(state).reshape(-1, cfg.heads)
        augmented_target = torch.cat((target, torch.ones_like(target[..., :1])), dim=-1)
        residual = augmented_target.unsqueeze(1) - prediction
        updated = state + beta[:, :, None, None] * residual[:, :, :, None] * key[:, :, None, :]
        if not batched:
            result = (updated[0], beta[0], gate_output[0, 0])
            return (*result, None) if return_logits else result
        result = (updated, beta, gate_output[:, 0])
        return (*result, None) if return_logits else result


def _fixed_token_tiles(function, *inputs):
    """Use identical FP32 kernels for prefill and decode, including tail tokens.

    A single-row GEMV and a multi-row GEMM may accumulate in different orders.
    Each input to the independent token map uses the same contiguous layout and
    number of rows. Padding is discarded before it can enter temporal state.
    """
    # CPU BLAS can use a different microkernel for the last lanes even in a
    # fixed matrix shape. A one-row CPU tile also fixes that lane index.
    tile_size = 32 if inputs[0].is_cuda else 1
    count = len(inputs[0])
    outputs = []
    for start in range(0, max(1, count), tile_size):
        size = min(tile_size, count - start)
        chunks = []
        for value in inputs:
            chunk = value[start:start + size]
            if size < tile_size:
                chunk = torch.cat((chunk, chunk.new_zeros((tile_size - size, *chunk.shape[1:]))))
            chunks.append(chunk.contiguous())
        outputs.append(function(*chunks)[:size])
    return torch.cat(outputs) if len(outputs) > 1 else outputs[0]


class DeltaReader(nn.Module):
    """Shared causal directions with detached-input volume and fast-head mix gates."""

    def __init__(self, config: MemoryConfig):
        super().__init__()
        self.config = config
        self.register_buffer("mu", torch.zeros(config.hidden_size, dtype=torch.float32))
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(config.seed + 1)
            self.W1 = nn.Linear(config.hidden_size, config.writer_width, bias=False, dtype=torch.float32)
            self.short_conv = ShortConv(config.writer_width)
            self.W2 = nn.Linear(config.writer_width, config.heads * config.key_dim, bias=False, dtype=torch.float32)
            self.gate = nn.Linear(2 * config.writer_width, config.heads, dtype=torch.float32)
            nn.init.normal_(self.gate.weight, std=1e-3)
            nn.init.zeros_(self.gate.bias)
            self.up = nn.Linear(config.value_dim, config.hidden_size, bias=True, dtype=torch.float32)
            nn.init.normal_(self.up.weight, std=1e-3)
            nn.init.zeros_(self.up.bias)

    def project(self, value: Tensor) -> Tensor:
        return project_value(value, self.up.weight, self.up.bias)

    def direction_features(self, hidden: Tensor, state: ShortConvState | None = None, *,
                           center_inputs: bool = True):
        """Return u, v, raw z and next history. The V10 audit uses center_inputs=False."""
        if hidden.ndim != 2 or hidden.shape[1] != self.config.hidden_size:
            raise ValueError("hidden must have shape [T,D]")
        hidden = hidden.to(device=self.W1.weight.device, dtype=self.W1.weight.dtype)
        def project(h):
            x = unit_normalize(h, self.config.norm_epsilon)
            if center_inputs:
                x = unit_normalize(x - self.mu, self.config.norm_epsilon)
            return self.W1(x)
        u = _fixed_token_tiles(project, hidden)
        v, next_state = self.short_conv(u, state)
        z = _fixed_token_tiles(lambda history: self.W2(torch.tanh(history)), v)
        return u, v, z.reshape(len(hidden), self.config.heads, self.config.key_dim), next_state

    def _directions(self, z: Tensor):
        return _fixed_token_tiles(lambda raw: unit_normalize(raw, self.config.norm_epsilon), z)

    def read_gates(self, u: Tensor, v: Tensor):
        return _fixed_token_tiles(lambda a, b: self.gate(torch.cat((a, b), dim=-1)).sigmoid(), u.detach(), v.detach())

    def keys(self, hidden: Tensor) -> Tensor:
        """Detach frozen source observations while preserving shared map gradients."""
        _, _, z, _ = self.direction_features(hidden.detach())
        return self._directions(z)

    def query_components(self, hidden: Tensor, state: ShortConvState | None = None):
        u, v, z, next_state = self.direction_features(hidden, state)
        return self._directions(z), self.read_gates(u, v), next_state

    def queries(self, hidden: Tensor, state: ShortConvState | None = None):
        directions, gates, next_state = self.query_components(hidden, state)
        return self._head_weights(gates).unsqueeze(-1) * directions, next_state

    @staticmethod
    def _head_weights(gates: Tensor) -> Tensor:
        volume, mix = gates.unbind(-1)
        return volume.unsqueeze(-1) * torch.stack((mix, 1 - mix), dim=-1)

    @contextmanager
    def baseline_only(self):
        """Scope a query ablation to this reader; leave the baselines and gates intact."""
        token = _baseline_readers.set(_baseline_readers.get() | {self})
        try:
            yield
        finally:
            _baseline_readers.reset(token)

    def read(self, states: Tensor, directions: Tensor, caps: Tensor,
             masks: Tensor, *, means: Tensor, gates: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        cfg = self.config
        count = states.shape[0]
        if states.shape != (count, *cfg.state_shape) or directions.shape != (count, cfg.heads, cfg.key_dim):
            raise ValueError("states or queries has incompatible shape")
        if means.shape != (count, cfg.heads, cfg.stored_value_dim) or gates.shape != (count, cfg.heads):
            raise ValueError("means or gates has incompatible shape")
        if caps.shape != (count,) or masks.shape != (count,):
            raise ValueError("caps and masks must have shape [T]")
        reference = self.up.weight
        states, directions, caps, masks, means, gates = (
            t.to(device=reference.device, dtype=reference.dtype)
            for t in (states, directions, caps, masks, means, gates))
        if torch.any(~torch.isfinite(masks)) or torch.any((masks < 0) | (masks > 1)):
            raise ValueError("masks must lie in [0,1]")

        def difference(matrix, d, m):
            # Project S and its companion k together without materializing B.
            projected = torch.einsum("thrk,thk->thr", matrix, d)
            return projected[..., :-1] - projected[..., -1:] * m
        bd = _fixed_token_tiles(difference, states, directions, means)
        heads = means if self in _baseline_readers.get() else means + bd
        weights = self._head_weights(gates)
        low_rank = (weights.unsqueeze(-1) * heads).sum(dim=1)
        projected = _fixed_token_tiles(self.project, low_rank)
        residual = _fixed_token_tiles(lambda x, c, m: m.unsqueeze(-1) * smooth_cap(x, c), projected, caps, masks)
        with torch.no_grad():
            norm = torch.linalg.vector_norm(projected, dim=-1)
            active = masks > 0
            ratio = torch.where(caps > 0, norm / caps.clamp_min(torch.finfo(caps.dtype).tiny),
                                torch.where(norm > 0, torch.full_like(norm, torch.inf), torch.zeros_like(norm)))
            diagnostics = {
                "state_frobenius": torch.linalg.vector_norm(states[..., :-1, :], dim=(-2, -1)),
                "precap_ratio": ratio,
                "cap_trigger_fraction": ((norm > caps) & active).sum() / active.sum().clamp_min(1),
                "query_norms": directions.norm(dim=-1) * weights,
                "query_vectors": directions.detach(),
                "bd_ratio": _fixed_token_tiles(lambda x: self.project(x).norm(dim=-1), bd)
                            / caps.clamp_min(torch.finfo(caps.dtype).tiny).unsqueeze(-1),
                "read_gates": gates.detach(),
                "residual_norm": torch.linalg.vector_norm(residual, dim=-1),
            }
        return residual, diagnostics
