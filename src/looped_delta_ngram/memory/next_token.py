"""V7.5 next-token observations; frozen embedding tables stay in the backbone."""
from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F


FEATURE_MODE = "first_input_then_output"
NEXT_TOKEN_SEMANTICS = {
    "selection": "input E[next token] if exact-key pre-block count is zero; otherwise output U[next token]",
    "first_write": "existing exact-key write-block count; reset on collision replacement and physical deletion",
    "same_block": "all events use the same pre-block counts, including repeated keys",
    "alignment": "source token t uses observed token t+1 within the same encoded source block",
    "missing_next": "zero the entire added feature, including the first-write bit; no cross-block lookahead",
    "feature_shape": "hidden_size plus one first-write bit; E/U are alternatives, not concatenated",
    "target_path": "zero-initialized bias-free projection added before the existing target SiLU",
    "gradient": "E/U observations detached; projection and original writer remain trainable",
    "scale": "raw frozen E/U rows; no per-token normalization or extra learned scale",
    "other_features": "four existing source features, score input and routing code dimensions unchanged",
    "score_effect": "score can change indirectly through its existing target-minus-old input",
    "embedding_storage": "look up output rows at write time; no backbone table registered in the writer",
}


def output_successors(pilot, token_ids) -> Tensor:
    """Return U[ids[t+1]] at t, with a zero final row, without computing logits."""
    ids = list(token_ids)
    with torch.no_grad():
        head = pilot.base.get_output_embeddings()
        weight = head.weight
        result = torch.zeros((len(ids), weight.shape[1]), device=weight.device,
                             dtype=torch.float32)
        if len(ids) > 1:
            indices = torch.tensor(ids[1:], device=weight.device, dtype=torch.long)
            result[:-1] = F.embedding(indices, weight).float()
    return result.detach()


def event_successor_features(observed_embeddings: Tensor, next_output_embeddings: Tensor,
                             positions: Tensor, pre_counts: Tensor) -> Tensor:
    """Construct [selected successor embedding, first-write bit] per write event.

    observed_embeddings is unshifted E[ids[t]]. next_output_embeddings is already
    shifted by output_successors. Counts belong to collision-resolved exact keys.
    """
    if (observed_embeddings.ndim != 2
            or next_output_embeddings.shape != observed_embeddings.shape
            or next_output_embeddings.device != observed_embeddings.device):
        raise ValueError("V7.5 requires aligned input/output observations of shape [tokens, hidden]")
    if (positions.ndim != 1 or positions.dtype != torch.long
            or pre_counts.shape != positions.shape
            or positions.device != observed_embeddings.device
            or pre_counts.device != positions.device):
        raise ValueError("V7.5 requires one position and pre-block count per event on the writer device")
    length, width = observed_embeddings.shape
    if not positions.numel():
        return observed_embeddings.new_empty((0, width + 1))
    if length == 0:
        raise ValueError("V7.5 cannot address an empty source block")
    valid = positions + 1 < length
    first = pre_counts == 0
    next_positions = (positions + 1).clamp(max=length - 1)
    inputs = observed_embeddings.detach()[next_positions]
    outputs = next_output_embeddings.detach()[positions].to(inputs.dtype)
    selected = torch.where(first[:, None], inputs, outputs)
    selected = torch.where(valid[:, None], selected, torch.zeros_like(selected))
    bit = (first & valid).to(selected.dtype)[:, None]
    return torch.cat((selected, bit), dim=-1)


def zero_projection(hidden_size: int, writer_width: int, *, device, dtype) -> nn.Linear:
    """Preserve the caller's RNG and the old target function at attachment."""
    with torch.random.fork_rng(devices=[]):
        projection = nn.Linear(hidden_size + 1, writer_width, bias=False,
                               device="cpu", dtype=dtype)
        nn.init.zeros_(projection.weight)
    return projection.to(device=device)
