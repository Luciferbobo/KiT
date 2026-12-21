"""Multi-process prefetching DataLoader for the Trainer.

Trainer._fetch_micro_batch loads samples synchronously in the training
process. make_prefetch_loader moves that work to DataLoader workers so data
loading overlaps with the GPU forward/backward pass.

Determinism is unchanged: the batch sampler yields exactly the indices
Trainer._fetch_micro_batch would use (index = m*mb*ws + rank*mb + j,
monotonically increasing), and a sample is a pure function of
(seed, index), so moving it to another process does not change its content.
Each worker keeps its own LRU series cache, so memory grows roughly with
num_workers * data.cache_max_inst.
"""
from __future__ import annotations

from typing import Iterator, List

import torch
from torch.utils.data import DataLoader, Dataset


class _InfiniteMicroBatches:
    """Endless stream of micro-batch index lists, starting at start_micro."""

    def __init__(self, micro_batch: int, world_size: int, rank: int,
                 start_micro: int) -> None:
        self.micro_batch = micro_batch
        self.world_size = world_size
        self.rank = rank
        self.start_micro = start_micro

    def __iter__(self) -> Iterator[List[int]]:
        m = self.start_micro
        mb = self.micro_batch
        while True:
            base = m * mb * self.world_size + self.rank * mb
            yield [base + j for j in range(mb)]
            m += 1


def make_prefetch_loader(ds: Dataset, micro_batch: int, world_size: int,
                         rank: int, start_micro: int, num_workers: int,
                         prefetch_factor: int = 4) -> DataLoader:
    """DataLoader over ds whose n-th batch equals Trainer micro-step start_micro + n."""
    return DataLoader(
        ds,
        batch_sampler=_InfiniteMicroBatches(micro_batch, world_size, rank,
                                            start_micro),
        num_workers=int(num_workers),
        prefetch_factor=int(prefetch_factor),
        persistent_workers=True,
        pin_memory=torch.cuda.is_available(),
    )
