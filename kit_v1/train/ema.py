"""EMA (exponential moving average) of weights; EMA weights are used for inference (decay 0.9999).

Shadow weights are kept in fp32 (under bf16 training the EMA accumulation must use fp32 to avoid precision loss);
supports store/restore (temporarily swap in EMA weights for validation) and full state_dict serialization.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn


class EMA:
    """Exponential moving average of model parameters: shadow = decay*shadow + (1-decay)*param."""

    def __init__(self, model: nn.Module, decay: float = 0.9999) -> None:
        self.decay = float(decay)
        # shadow weights are stored by parameter name: fp32, detached, no grad tracking
        self.shadow: Dict[str, torch.Tensor] = {
            name: p.detach().to(torch.float32).clone()
            for name, p in model.named_parameters() if p.requires_grad
        }
        self._backup: Optional[Dict[str, torch.Tensor]] = None

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """Call after every optimizer step: shadow <- decay*shadow + (1-decay)*param."""
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            self.shadow[name].mul_(self.decay).add_(
                p.detach().to(torch.float32), alpha=1.0 - self.decay)

    @torch.no_grad()
    def copy_to(self, model: nn.Module) -> None:
        """Write shadow weights back into the model (cast back to each parameter's dtype)."""
        for name, p in model.named_parameters():
            if name in self.shadow:
                p.copy_(self.shadow[name].to(p.dtype))

    @torch.no_grad()
    def store(self, model: nn.Module) -> None:
        """Back up the current model parameters (call before validation; pairs with restore)."""
        self._backup = {
            name: p.detach().clone()
            for name, p in model.named_parameters() if name in self.shadow
        }

    @torch.no_grad()
    def restore(self, model: nn.Module) -> None:
        """Restore model parameters from the backup (call after validation)."""
        if self._backup is None:
            raise RuntimeError("EMA.restore requires a prior store")
        for name, p in model.named_parameters():
            if name in self._backup:
                p.copy_(self._backup[name])
        self._backup = None

    # -- serialization (the "ema" section of the checkpoint) ------------------

    def state_dict(self) -> Dict[str, object]:
        return {"decay": self.decay,
                "shadow": {k: v.clone() for k, v in self.shadow.items()}}

    def load_state_dict(self, state: Dict[str, object]) -> None:
        self.decay = float(state["decay"])  # type: ignore[arg-type]
        shadow: Dict[str, torch.Tensor] = state["shadow"]  # type: ignore[assignment]
        missing: List[str] = [k for k in self.shadow if k not in shadow]
        if missing:
            raise KeyError(f"EMA state_dict is missing parameters: {missing[:5]} ...")
        for k in self.shadow:
            self.shadow[k].copy_(shadow[k].to(torch.float32))
