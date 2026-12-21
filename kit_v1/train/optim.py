"""Optimizer construction.

AdamW, betas=(0.9, 0.95), eps=1e-15; weight decay 0.1 applies to matrix parameters only,
embeddings / bias / norm scale / modulation bias etc. are not decayed.
"""
from __future__ import annotations

from typing import Any, Dict, List, Set, Tuple

import torch
import torch.nn as nn


def split_decay_param_names(model: nn.Module) -> Tuple[Set[str], Set[str]]:
    """Split trainable parameter names into (decay, no_decay) groups.

    no_decay:
    - parameters with ndim < 2: bias, RMSNorm/QK-Norm weight (1-D),
      DiTBlock.bias_i / head_bias (1-D modulation biases);
    - embedding-like parameters (verified against the actual KlineDiT naming):
      * weights of all nn.Embedding modules: role_emb, calendar.dow,
        calendar.event, calendar.month, cond_emb.market/sector/scale/inst;
      * register tokens (nn.Parameter [n_reg, d], named "register", semantically an embedding).
    Everything else (Linear weight matrices etc.) -> decay.
    """
    # collect all parameter names under embedding modules (prefix match, robust to extensions beyond weight)
    embed_prefixes: List[str] = [
        name for name, mod in model.named_modules() if isinstance(mod, nn.Embedding)
    ]
    decay: Set[str] = set()
    no_decay: Set[str] = set()
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_embed = (
            any(name == pre + ".weight" or name.startswith(pre + ".")
                for pre in embed_prefixes)
            or name == "register" or name.endswith(".register")
        )
        if p.ndim < 2 or is_embed:
            no_decay.add(name)
        else:
            decay.add(name)
    return decay, no_decay


def validate_param_groups(model: nn.Module,
                          decay: Set[str], no_decay: Set[str]) -> None:
    """Check that the two groups are disjoint and cover exactly all trainable parameters, else raise ValueError."""
    inter = decay & no_decay
    if inter:
        raise ValueError(f"parameters appear in both groups: {sorted(inter)[:5]} ...")
    all_names = {n for n, p in model.named_parameters() if p.requires_grad}
    diff = all_names.symmetric_difference(decay | no_decay)
    if diff:
        raise ValueError(f"parameter groups do not cover all parameters: {sorted(diff)[:5]} ...")


def build_optimizer(model: nn.Module, train_cfg: Any) -> torch.optim.AdamW:
    """Build AdamW: weight_decay on matrix parameters, none on embedding / 1-D parameters.

    train_cfg must provide lr / beta1 / beta2 / eps / weight_decay fields
    (the kit_v1.config.TrainConfig contract).
    """
    decay_names, no_decay_names = split_decay_param_names(model)
    validate_param_groups(model, decay_names, no_decay_names)
    params = dict(model.named_parameters())
    groups: List[Dict[str, Any]] = [
        {"params": [params[n] for n in sorted(decay_names)],
         "weight_decay": float(train_cfg.weight_decay)},
        {"params": [params[n] for n in sorted(no_decay_names)],
         "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(
        groups,
        lr=float(train_cfg.lr),
        betas=(float(train_cfg.beta1), float(train_cfg.beta2)),
        eps=float(train_cfg.eps),
    )
