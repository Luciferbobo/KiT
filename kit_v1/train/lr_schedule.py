"""Learning-rate schedules.

Default is WSD (Warmup-Stable-Decay), three phases: linear warmup to 1 over the first warmup_steps; constant 1
in the middle; linear decay to min_ratio over the last total_steps*decay_frac steps. The constant phase
makes mid-run resume / continued pretraining easy.

Two-phase mode (replaces WSD when drop_step > 0): warmup is kept; then constant 1;
from drop_step on, constant drop_ratio until the end of training -- **no final decay**
(scripts/train.py --lr-drop-epochs converts epochs to steps).
"""
from __future__ import annotations

import torch


def wsd_lambda(step: int, warmup_steps: int, total_steps: int,
               decay_frac: float, min_ratio: float) -> float:
    """Per-step lr multiplier (relative to the peak lr).

    - step < warmup_steps:      (step+1) / warmup_steps linear warmup;
    - middle phase:             constant 1.0;
    - step >= decay_start:      linear from 1.0 down to min_ratio (the last step is exactly min_ratio).
    """
    decay_steps = max(1, int(round(total_steps * decay_frac)))
    decay_start = total_steps - decay_steps
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    if step >= decay_start:
        # decay progress in (0, 1]; the last step (step = total_steps - 1) is exactly 1
        progress = min(1.0, float(step - decay_start + 1) / float(decay_steps))
        return 1.0 + (min_ratio - 1.0) * progress
    return 1.0


def two_stage_lambda(step: int, warmup_steps: int, drop_step: int,
                     drop_ratio: float) -> float:
    """Two-phase lr multiplier: constant 1.0 after warmup, then constant
    drop_ratio from drop_step to the end (no final decay; warmup convention matches wsd_lambda)."""
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    return 1.0 if step < drop_step else float(drop_ratio)


def build_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    total_steps: int,
    decay_frac: float,
    min_lr: float,
    peak_lr: float,
    drop_step: int = 0,
    drop_ratio: float = 0.1,
) -> torch.optim.lr_scheduler.LambdaLR:
    """LambdaLR wrapper.

    - drop_step <= 0 (default): WSD, min_ratio = min_lr / peak_lr;
    - drop_step > 0: two-phase (replaces WSD; decay_frac/min_lr are ignored): from that step on
      lr = peak_lr x drop_ratio, constant until the end, no final decay; warmup is kept.
      Resume also works with the LambdaLR replay mechanism (recomputed up to last_step with the new lambda).
    """
    if drop_step > 0:
        return torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=lambda step: two_stage_lambda(
                step, warmup_steps, drop_step, drop_ratio),
        )
    min_ratio = float(min_lr) / float(peak_lr)
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: wsd_lambda(
            step, warmup_steps, total_steps, decay_frac, min_ratio),
    )
