"""Rectified Flow training primitives.

- forward interpolation: z_t = (1-t)*x + t*eps, t=1 is pure noise;
- training target: velocity prediction, v_target = eps - x;
- t sampling: logit-normal, t = sigmoid(n), n ~ N(0,1) (SD3 recipe);
- loss: masked MSE, only valid bars of the tgt segment contribute.
"""
from __future__ import annotations

from typing import Optional, Union

import torch

# numerical safety bound for t: avoid degenerate interpolation when t is exactly 0/1
_T_EPS: float = 1e-5


def sample_t_logit_normal(
    n: int,
    generator: Optional[torch.Generator] = None,
    device: Union[str, torch.device] = "cpu",
) -> torch.Tensor:
    """Logit-normal sampling of t in [1e-5, 1-1e-5].

    t = sigmoid(n), n ~ N(0,1): middle values of t get higher weight. The generator must be on the
    same device as `device` (the trainer uses a CPU generator for cross-device reproducibility and
    moves the result itself). Returns [n] float32.
    """
    noise = torch.randn(n, generator=generator, device=device, dtype=torch.float32)
    return torch.sigmoid(noise).clamp_(_T_EPS, 1.0 - _T_EPS)


def interpolate(x_tgt: torch.Tensor, eps: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Forward interpolation z_t = (1-t)*x + t*eps.

    x_tgt / eps: [B, Lh, F]; t: [B], broadcast to [B,1,1].
    """
    tb = t.to(x_tgt.dtype).view(-1, 1, 1)
    return (1.0 - tb) * x_tgt + tb * eps


def velocity_target(x_tgt: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
    """Velocity target v = eps - x."""
    return eps - x_tgt


def masked_mse(
    v_pred: torch.Tensor,
    v_target: torch.Tensor,
    loss_mask: torch.Tensor,
) -> torch.Tensor:
    """Masked MSE: only valid bars of the tgt segment contribute; computed in fp32.

    The element-wise squared error is first averaged over the F=5 channels -> [B, Lh], then averaged
    with loss_mask weights; the denominator is clamped (min=1) to avoid division by zero when all
    entries are False (the loss is then 0, not NaN).
    """
    se = (v_pred.float() - v_target.float()).pow(2).mean(dim=-1)   # [B, Lh]
    m = loss_mask.to(se.dtype)
    return (se * m).sum() / m.sum().clamp(min=1.0)
