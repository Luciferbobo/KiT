"""Training subpackage.

Modules:
- flow:        Rectified Flow training primitives (t sampling / interpolation / velocity target / masked MSE)
- ema:         exponential moving average of weights (EMA weights are used for inference)
- lr_schedule: WSD learning-rate schedule
- optim:       AdamW parameter-group construction
- distributed: distributed context / DDP-FSDP wrapping / mixed precision
- trainer:     main training loop (conditional dropout, logging, validation, checkpoint)

Decoupling convention: the package top level only does lightweight re-exports; trainer depends on config / model / data.
"""

from kit_v1.train.flow import (
    interpolate,
    masked_mse,
    sample_t_logit_normal,
    velocity_target,
)
from kit_v1.train.ema import EMA
from kit_v1.train.lr_schedule import build_lr_scheduler, wsd_lambda
from kit_v1.train.optim import build_optimizer, split_decay_param_names, validate_param_groups
from kit_v1.train.distributed import (
    DistContext,
    autocast_context,
    build_grad_scaler,
    effective_precision,
    wrap_model,
)
from kit_v1.train.trainer import Trainer, apply_cond_dropout

__all__ = [
    "sample_t_logit_normal",
    "interpolate",
    "velocity_target",
    "masked_mse",
    "EMA",
    "wsd_lambda",
    "build_lr_scheduler",
    "build_optimizer",
    "split_decay_param_names",
    "validate_param_groups",
    "DistContext",
    "wrap_model",
    "autocast_context",
    "build_grad_scaler",
    "effective_precision",
    "Trainer",
    "apply_cond_dropout",
]
