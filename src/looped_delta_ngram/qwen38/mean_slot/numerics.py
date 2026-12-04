import torch
from torch import Tensor
def smooth_target_cap(target: Tensor, caps: Tensor) -> Tensor:
    """C*tanh(||x||/C)*x/||x||, with identity derivative at the origin."""
    values = target.float()
    caps = caps.to(device=values.device, dtype=values.dtype).reshape(-1, 1)
    norms = values.norm(dim=-1, keepdim=True)
    scale = caps * torch.tanh(norms / caps) / norms.clamp_min(torch.finfo(values.dtype).tiny)
    return values * torch.where(norms > 0, scale, torch.ones_like(scale))
