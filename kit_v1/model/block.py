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
                c_mod_tgt: torch.Tensor, role: torch.Tensor,
                pad_mask: Optional[torch.Tensor],
                positions: torch.Tensor, n_ctx: Optional[int] = None,
                attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """x [B,S,d]; c_mod_* [B,6d]; role [B,S] long (0=ctx, 1=tgt).

        If n_ctx is given, the first n_ctx tokens use context modulation and
        the remaining tokens use target modulation.
        attn_mask is an optional precomputed dense mask for SDPA and math.
        """
        if n_ctx is None:
            # pick modulation per token by role: [B,S,6d]
            mod = torch.where(role.unsqueeze(-1) == 1,
                              c_mod_tgt.unsqueeze(1), c_mod_ctx.unsqueeze(1))
            mod = mod + self.bias_i
            shift1, scale1, gate1, shift2, scale2, gate2 = mod.chunk(6, dim=-1)

            h = self.norm1(x) * (1 + scale1) + shift1
            x = x + gate1 * self.attn(
                h, pad_mask=pad_mask, positions=positions, attn_mask=attn_mask)
            h = self.norm2(x) * (1 + scale2) + shift2
            x = x + gate2 * self.mlp(h)
            return x

        mod = torch.stack((c_mod_ctx, c_mod_tgt)) + self.bias_i  # [2,B,6d]
        mod_ctx, mod_tgt = mod.unsqueeze(2).unbind(0)           # [B,1,6d] each
        shift1_ctx, scale1_ctx, gate1_ctx, shift2_ctx, scale2_ctx, gate2_ctx = mod_ctx.chunk(6, dim=-1)
        shift1_tgt, scale1_tgt, gate1_tgt, shift2_tgt, scale2_tgt, gate2_tgt = mod_tgt.chunk(6, dim=-1)

        h = _modulate(self.norm1(x), n_ctx, shift1_ctx, scale1_ctx, shift1_tgt, scale1_tgt)
        h = self.attn(h, pad_mask=pad_mask, positions=positions, attn_mask=attn_mask)
        x = _gated_residual(x, h, n_ctx, gate1_ctx, gate1_tgt)
        h = _modulate(self.norm2(x), n_ctx, shift2_ctx, scale2_ctx, shift2_tgt, scale2_tgt)
        return _gated_residual(x, self.mlp(h), n_ctx, gate2_ctx, gate2_tgt)
