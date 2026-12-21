"""DiT block with per-role AdaLN modulation."""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from kit_v1.model.attention import MultiheadAttention
from kit_v1.model.norms import RMSNorm
from kit_v1.model.swiglu import SwiGLU


def _modulate(h: torch.Tensor, n_ctx: int,
              shift_ctx: torch.Tensor, scale_ctx: torch.Tensor,
              shift_tgt: torch.Tensor, scale_tgt: torch.Tensor) -> torch.Tensor:
    return torch.cat([
        h[:, :n_ctx] * (1 + scale_ctx) + shift_ctx,
        h[:, n_ctx:] * (1 + scale_tgt) + shift_tgt,
    ], dim=1)


def _gated_residual(x: torch.Tensor, h: torch.Tensor, n_ctx: int,
                    gate_ctx: torch.Tensor, gate_tgt: torch.Tensor) -> torch.Tensor:
    return torch.cat([
        x[:, :n_ctx] + gate_ctx * h[:, :n_ctx],
        x[:, n_ctx:] + gate_tgt * h[:, n_ctx:],
    ], dim=1)


class DiTBlock(nn.Module):
    """One DiT block: attention + SwiGLU, modulated by shared AdaLN plus a per-layer bias."""

    def __init__(self, d: int, n_heads: int, ffn_hidden: int,
                 qk_norm: bool = True, rope_theta: float = 10000.0,
                 backend: str = "auto") -> None:
        super().__init__()
        self.norm1 = RMSNorm(d, affine=False)
        self.norm2 = RMSNorm(d, affine=False)
        self.attn = MultiheadAttention(d, n_heads, qk_norm=qk_norm,
                                       rope_theta=rope_theta, backend=backend)
        self.mlp = SwiGLU(d, ffn_hidden)
        self.bias_i = nn.Parameter(torch.zeros(6 * d))

    def forward(self, x: torch.Tensor, c_mod_ctx: torch.Tensor,
                c_mod_tgt: torch.Tensor, pad_mask: Optional[torch.Tensor],
                positions: torch.Tensor, n_ctx: int,
                attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """x [B,S,d]; c_mod_* [B,6d]. The first n_ctx tokens (registers + history) use
        c_mod_ctx, the rest use c_mod_tgt. attn_mask: optional dense mask shared across layers."""
        mod_ctx, mod_tgt = (torch.stack((c_mod_ctx, c_mod_tgt)) + self.bias_i).unsqueeze(2).unbind(0)
        shift1_c, scale1_c, gate1_c, shift2_c, scale2_c, gate2_c = mod_ctx.chunk(6, dim=-1)
        shift1_t, scale1_t, gate1_t, shift2_t, scale2_t, gate2_t = mod_tgt.chunk(6, dim=-1)

        h = _modulate(self.norm1(x), n_ctx, shift1_c, scale1_c, shift1_t, scale1_t)
        h = self.attn(h, pad_mask=pad_mask, positions=positions, attn_mask=attn_mask)
        x = _gated_residual(x, h, n_ctx, gate1_c, gate1_t)
        h = _modulate(self.norm2(x), n_ctx, shift2_c, scale2_c, shift2_t, scale2_t)
        return _gated_residual(x, self.mlp(h), n_ctx, gate2_c, gate2_t)
