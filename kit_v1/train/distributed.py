"""Distributed training and mixed precision (bf16 + FSDP/ZeRO-2; can be disabled for local GPU/CPU runs).

- DistContext: torchrun env vars (RANK/WORLD_SIZE/LOCAL_RANK) -> single-process fallback;
- wrap_model: none / ddp / fsdp (transformer_auto_wrap_policy shards by DiTBlock;
  grad_op -> SHARD_GRAD_OP (~ZeRO-2), full -> FULL_SHARD);
- autocast_context / build_grad_scaler: precision switches; CPU always falls back to fp32.
"""
from __future__ import annotations

import contextlib
import datetime
import functools
import os
from dataclasses import dataclass, field
from typing import Any, ContextManager, Optional

import torch
import torch.distributed as dist
import torch.nn as nn

from kit_v1.model.block import DiTBlock

_PRECISION_DTYPES = {"fp32": torch.float32, "fp16": torch.float16,
                     "bf16": torch.bfloat16}


def effective_precision(precision: str, device: torch.device) -> str:
    """CPU always falls back to fp32 (tests run on CPU); a notice is printed."""
    if precision not in _PRECISION_DTYPES:
        raise ValueError(f"unknown precision: {precision!r} (choose fp32/fp16/bf16)")
    if device.type != "cuda" and precision != "fp32":
        print(f"[distributed] device {device.type} does not support {precision}, falling back to fp32")
        return "fp32"
    return precision


@dataclass
class DistContext:
    """Distributed context: read env vars when launched by torchrun, otherwise single-process mode."""

    rank: int = 0
    world_size: int = 1
    local_rank: int = 0
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))
    _initialized: bool = field(default=False, repr=False)

    @classmethod
    def from_env(cls) -> "DistContext":
        """Build from RANK/WORLD_SIZE/LOCAL_RANK (defaults -> single process)."""
        rank = int(os.environ.get("RANK", "0"))
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        if torch.cuda.is_available():
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device("cpu")
        return cls(rank=rank, world_size=world_size,
                   local_rank=local_rank, device=device)

    @property
    def is_master(self) -> bool:
        return self.rank == 0

    @property
    def is_distributed(self) -> bool:
        return self.world_size > 1

    def init(self) -> None:
        """Initialize the process group when world_size > 1: cuda -> nccl, cpu -> gloo."""
        if not self.is_distributed or dist.is_initialized():
            return
        backend = "nccl" if self.device.type == "cuda" else "gloo"
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
        # Upper bound for collective-communication timeout (NCCL default is only ~30 min): rank0 may
        # run long data preparation before the first barrier (online aggregation / stats fitting,
        # synthetic data generation) while the other ranks wait at the barrier; a timeout would
        # raise a spurious watchdog timeout and crash the whole group.
        # Adjust via env var DIT_PG_TIMEOUT_S (default 7200s = 2h).
        timeout = datetime.timedelta(
            seconds=int(os.environ.get("DIT_PG_TIMEOUT_S", "7200")))
        dist.init_process_group(backend=backend, rank=self.rank,
                                world_size=self.world_size, timeout=timeout)
        self._initialized = True

    def cleanup(self) -> None:
        if self._initialized and dist.is_initialized():
            dist.destroy_process_group()
            self._initialized = False


def wrap_model(model: nn.Module, train_cfg: Any,
               device: torch.device) -> nn.Module:
    """Wrap the model according to train_cfg.parallel (FSDP on multi-GPU clusters, none locally).

    - none: return as is;
    - ddp: DistributedDataParallel (binds device_ids on cuda);
    - fsdp: FSDP, transformer_auto_wrap_policy shards by DiTBlock;
      fsdp_sharding: grad_op -> SHARD_GRAD_OP (~ZeRO-2), full -> FULL_SHARD;
      MixedPrecision follows train_cfg.precision (CPU falls back to fp32 -> no mixed precision).
    """
    parallel = getattr(train_cfg, "parallel", "none")
    if parallel == "none":
        return model
    if parallel == "ddp":
        from torch.nn.parallel import DistributedDataParallel as DDP
        kwargs = {"device_ids": [device.index]} if device.type == "cuda" else {}
        return DDP(model, **kwargs)
    if parallel == "fsdp":
        from torch.distributed.fsdp import (FullyShardedDataParallel as FSDP,
                                            MixedPrecision, ShardingStrategy)
        from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy

        sharding_map = {
            "grad_op": ShardingStrategy.SHARD_GRAD_OP,   # ~ ZeRO-2
            "full": ShardingStrategy.FULL_SHARD,
        }
        sharding = getattr(train_cfg, "fsdp_sharding", "grad_op")
        if sharding not in sharding_map:
            raise ValueError(f"unknown fsdp_sharding: {sharding!r} (choose grad_op/full)")
        precision = effective_precision(train_cfg.precision, device)
        mp: Optional[MixedPrecision] = None
        if precision != "fp32":
            dtype = _PRECISION_DTYPES[precision]
            # low precision for params/communication, fp32 for reduce to keep numerics stable
            mp = MixedPrecision(param_dtype=dtype, reduce_dtype=torch.float32,
                                buffer_dtype=dtype)
        policy = functools.partial(transformer_auto_wrap_policy,
                                   transformer_layer_cls={DiTBlock})
        return FSDP(model, auto_wrap_policy=policy,
                    sharding_strategy=sharding_map[sharding],
                    mixed_precision=mp,
                    device_id=device if device.type == "cuda" else None,
                    use_orig_params=True)
    raise ValueError(f"unknown parallel: {parallel!r} (choose none/ddp/fsdp)")


def autocast_context(precision: str, device: torch.device) -> ContextManager[Any]:
    """Forward autocast context: fp32 (including the CPU fallback) -> nullcontext."""
    precision = effective_precision(precision, device)
    if precision == "fp32":
        return contextlib.nullcontext()
    return torch.autocast(device_type=device.type,
                          dtype=_PRECISION_DTYPES[precision])


def build_grad_scaler(precision: str,
                      device: Optional[torch.device] = None) -> torch.amp.GradScaler:
    """GradScaler: enabled for fp16 only (bf16 has enough dynamic range, fp32 needs none)."""
    if device is not None:
        precision = effective_precision(precision, device)
    return torch.amp.GradScaler("cuda", enabled=(precision == "fp16"))
