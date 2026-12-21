#!/usr/bin/env python
"""KiT pre-training entry point (single process or torchrun, single or multi node).

Examples:
    # CPU/GPU smoke test on a synthetic data tree (generated under out_dir)
    python scripts/train.py --preset tiny --set data.synthetic=true \
        train.total_steps=50 train.out_dir=runs/smoke

    # 300M config on 8 GPUs, budget given in epochs
    torchrun --nproc_per_node=8 scripts/train.py --config configs/dit_300m.yaml \
        --data-root data --stats data/stats.json \
        --epochs 10 --num-workers 8

Config precedence: defaults < --preset < --config < --set < --data-root/--stats.

Options on top of the config:
- --epochs N: set train.total_steps from the data tree (see kit_v1/train/epoch.py);
  an explicit --set train.total_steps=... wins and --epochs is ignored;
- --lr-drop-epochs E / --lr-drop-ratio R: two-stage lr, peak lr for the first
  E epochs, then lr*R constant (sets train.lr_drop_step / train.lr_drop_ratio);
- --num-workers W: W > 0 loads batches in W DataLoader worker processes;
- --keep-last-n K: K > 0 keeps only the newest K step_*.pt (latest.pt is kept).

Data handling:
- data.synthetic=true with an empty data_root generates a synthetic tree and
  its stats under out_dir/synth_data (rank 0 writes, the other ranks wait);
- data.raw_1m_root set: rank 0 aggregates the raw 1m tree into data_root
  before training (resumable; see maybe_aggregate_real_data).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import List, Tuple

# scripts/ is not a package: put the repo root on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kit_v1.config import Config, get_config  # noqa: E402


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="KiT pre-training")
    p.add_argument("--preset", type=str, default="tiny",
                   help="config preset: tiny (smoke test only); for real "
                        "models use --config configs/<name>.yaml")
    p.add_argument("--config", type=str, default=None,
                   help="YAML config, deep-merged over --preset (partial files allowed)")
    p.add_argument("--set", dest="overrides", nargs="*", action="extend", default=[],
                   metavar="K=V", help="config overrides, e.g. train.lr=1e-4 "
                                       "(may be repeated)")
    p.add_argument("--data-root", type=str, default=None,
                   help="data tree root (same as --set data.data_root=...)")
    p.add_argument("--stats", type=str, default=None,
                   help="stats.json path (same as --set data.stats_path=...)")
    p.add_argument("--epochs", type=float, default=0.0,
                   help="training budget in epochs (0 = use train.total_steps)")
    p.add_argument("--lr-drop-epochs", type=float, default=0.0,
                   help="two-stage lr: drop the lr after this many epochs "
                        "(needs --epochs; 0 = WSD schedule)")
    p.add_argument("--lr-drop-ratio", type=float, default=0.1,
                   help="lr multiplier after --lr-drop-epochs")
    p.add_argument("--num-workers", type=int, default=0,
                   help="DataLoader worker processes (0 = load in the training process)")
    p.add_argument("--keep-last-n", type=int, default=0,
                   help="keep only the newest N step_*.pt checkpoints (0 = keep all)")
    return p.parse_args(argv)


def build_config(args: argparse.Namespace) -> Config:
    cfg = get_config(args.preset)
    if args.config is not None:
        cfg = Config.load_yaml(args.config, base=cfg)
    cfg.apply_overrides(list(args.overrides))
    if args.data_root is not None:
        cfg.data.data_root = args.data_root
    if args.stats is not None:
        cfg.data.stats_path = args.stats
    return cfg


def maybe_prepare_synthetic(cfg: Config, is_master: bool) -> None:
    """data.synthetic and empty data_root -> generate out_dir/synth_data and fit its stats."""
    if not (cfg.data.synthetic and not cfg.data.data_root):
        return
    import torch.distributed as dist

    from kit_v1.data.normalize import fit_stats, save_stats
    from kit_v1.data.synthetic import generate_synthetic_tree

    synth_dir = Path(cfg.train.out_dir) / "synth_data"
    stats_path = synth_dir / "stats.json"
    if is_master and not stats_path.exists():
        generate_synthetic_tree(synth_dir, seed=cfg.train.seed)
        stats = fit_stats(synth_dir, train_end=cfg.data.train_end,
                          half_life_days=cfg.data.vol_ema_half_life_days)
        save_stats(stats, stats_path)
        print(f"[train] synthetic data written to {synth_dir}")
    if dist.is_initialized():
        dist.barrier()   # other ranks wait for rank 0
    cfg.data.data_root = str(synth_dir)
    cfg.data.stats_path = str(stats_path)


def maybe_aggregate_real_data(cfg: Config, ctx) -> None:
    """data.raw_1m_root set -> aggregate the raw 1m tree into data_root before training.

    - Only rank 0 aggregates and fits stats; other ranks wait on a barrier.
    - Aggregation is resumable: existing output files are skipped.
    - If <data_root>/stats.json is missing it is fitted on data up to
      data.train_end (no leakage from val/test).
    - Multi-process runs (world_size > 1) require the aggregated tree and
      stats.json to exist already: aggregating online can take hours and the
      waiting ranks would hit the collective timeout. Run
      scripts/aggregate.py --fit-stats offline first.
    """
    if not cfg.data.raw_1m_root:
        return
    if not cfg.data.data_root:
        raise ValueError(
            "data.raw_1m_root is set, so data.data_root must also be set "
            "(output root of the aggregated tree)")
    if ctx.world_size > 1:
        root = Path(cfg.data.data_root)
        if not root.is_dir() or not (root / "stats.json").exists():
            raise RuntimeError(
                "multi-process training (world_size>1) with data.raw_1m_root needs the "
                "aggregated tree and stats.json to exist already (otherwise the other "
                "ranks time out while rank 0 aggregates). Aggregate offline first: python "
                f"scripts/aggregate.py --src {cfg.data.raw_1m_root} --dst "
                f"{cfg.data.data_root} --fit-stats, then start training with "
                "data.data_root pointing at that tree.")
    import torch.distributed as dist

    if ctx.is_master:
        from kit_v1.data.aggregate import aggregate_tree
        timescales = [s.strip() for s in cfg.data.agg_timescales.split(",")
                      if s.strip()]
        t0 = time.time()
        summary = aggregate_tree(
            cfg.data.raw_1m_root, cfg.data.data_root, timescales,
            workers=cfg.data.agg_workers)
        print(f"[train] aggregation done ({time.time() - t0:.1f}s, timescales "
              f"{timescales}, {cfg.data.raw_1m_root} -> {cfg.data.data_root}): {summary}")
        stats_path = Path(cfg.data.data_root) / "stats.json"
        if not stats_path.exists():
            from kit_v1.data.normalize import fit_stats, save_stats
            print(f"[train] {stats_path} not found, fitting normalization stats on "
                  f"data up to train_end={cfg.data.train_end} (slow on a full universe)")
            t0 = time.time()
            stats = fit_stats(cfg.data.data_root, train_end=cfg.data.train_end,
                              half_life_days=cfg.data.vol_ema_half_life_days)
            save_stats(stats, stats_path)
            print(f"[train] stats fitted ({time.time() - t0:.1f}s): {stats_path}")
    if dist.is_initialized():
        dist.barrier()   # other ranks wait until the tree is ready
    if not cfg.data.stats_path:
        cfg.data.stats_path = str(Path(cfg.data.data_root) / "stats.json")


def check_embedding_capacity(data_root: str, mcfg) -> None:
    """Fail early if instruments.json does not fit the embedding tables.

    An out-of-range vocab_index / sector shows up on CUDA as an opaque
    device-side assert, so check it before building the model.
    """
    path = Path(data_root) / "instruments.json"
    if not path.exists():
        return
    meta = json.loads(path.read_text(encoding="utf-8"))
    if not meta:
        return
    max_inst = max(int(v["vocab_index"]) for v in meta.values())
    max_sector = max(int(v.get("sector", 0)) for v in meta.values())
    if max_inst >= int(mcfg.inst_vocab):
        raise ValueError(
            f"instrument embedding too small: max vocab_index in {path} is {max_inst} "
            f"but model.inst_vocab={mcfg.inst_vocab} (must be > max index; slot 0 is "
            f"[UNK]); use e.g. --set model.inst_vocab={1 << (max_inst + 1).bit_length()}")
    if max_sector >= int(mcfg.sector_slots):
        raise ValueError(
            f"sector embedding too small: max sector={max_sector} >= "
            f"model.sector_slots={mcfg.sector_slots}; raise model.sector_slots")


def apply_epoch_budget(cfg: Config, args: argparse.Namespace,
                       is_master: bool) -> int:
    """Turn --epochs / --lr-drop-epochs into step counts; return steps_per_epoch (0 if unused)."""
    steps_per_epoch = 0
    if args.epochs > 0:
        if any(s.startswith("train.total_steps=") for s in args.overrides):
            if is_master:
                print("[train] train.total_steps given via --set, ignoring --epochs")
        else:
            from kit_v1.train.epoch import estimate_epoch_steps
            t0 = time.time()
            steps_per_epoch, n_win, per_scale = estimate_epoch_steps(
                cfg.data.data_root, cfg.data, cfg.train.global_batch)
            total = max(1, math.ceil(steps_per_epoch * args.epochs))
            cfg.train.total_steps = total
            if cfg.train.warmup_steps >= total:   # fractional-epoch smoke runs
                cfg.train.warmup_steps = max(1, total // 20)
            if is_master:
                detail = ", ".join(f"{k}={v:,.0f}" for k, v in sorted(per_scale.items()))
                print(f"[train] 1 epoch ~ {n_win:,.0f} windows ({detail}) / "
                      f"global_batch={cfg.train.global_batch} ~ {steps_per_epoch:,} steps; "
                      f"epochs={args.epochs:g} -> total_steps={total} "
                      f"(estimated in {time.time() - t0:.0f}s)")
    if args.lr_drop_epochs > 0 and cfg.train.lr_drop_step <= 0:
        if steps_per_epoch > 0:
            drop = max(cfg.train.warmup_steps + 1,
                       int(round(args.lr_drop_epochs * steps_per_epoch)))
            cfg.train.lr_drop_step = drop
            cfg.train.lr_drop_ratio = float(args.lr_drop_ratio)
            if is_master:
                print(f"[train] two-stage lr: peak lr={cfg.train.lr:g} for "
                      f"{args.lr_drop_epochs:g} epochs (~{drop:,} steps), then "
                      f"{cfg.train.lr * cfg.train.lr_drop_ratio:g} constant")
        elif is_master:
            print("[train] --lr-drop-epochs needs --epochs; in step mode use "
                  "--set train.lr_drop_step=N (ignored, using the WSD schedule)")
    return steps_per_epoch


def make_trainer_class(num_workers: int, keep_last_n: int):
    """Trainer with optional prefetching DataLoader and checkpoint rotation."""
    from kit_v1.train.prefetch import make_prefetch_loader
    from kit_v1.train.trainer import Trainer

    class PretrainTrainer(Trainer):
        def __init__(self, cfg, ctx):
            super().__init__(cfg, ctx)
            self._dl_iter = None
            self._dl_next_micro = -1

        def _fetch_micro_batch(self, micro_step):
            """Same samples as the base class, loaded ahead in worker processes."""
            if num_workers <= 0:
                return super()._fetch_micro_batch(micro_step)
            if self._dl_iter is None or micro_step != self._dl_next_micro:
                # first call / after resume / non-sequential access: rebuild from micro_step
                self._dl_iter = None
                self._dl_iter = iter(make_prefetch_loader(
                    self.train_ds, self.cfg.train.micro_batch,
                    self.ctx.world_size, self.ctx.rank, micro_step,
                    num_workers=num_workers))
                self._log(f"prefetch DataLoader ready: workers={num_workers} "
                          f"(start micro_step={micro_step})")
            self._dl_next_micro = micro_step + 1
            return next(self._dl_iter)

        def save_checkpoint(self):
            path = super().save_checkpoint()
            if path is not None and keep_last_n > 0:
                self._prune_old_ckpts()
            return path

        def _prune_old_ckpts(self) -> None:
            """Keep the newest keep_last_n step_*.pt files; latest.pt is never removed."""
            ckpt_dir = Path(self.cfg.train.out_dir) / "ckpt"
            steps = sorted(ckpt_dir.glob("step_*.pt"),
                           key=lambda p: int(p.stem.split("_")[1]))
            while len(steps) > keep_last_n:
                old = steps.pop(0)
                try:
                    old.unlink()
                    self._log(f"removed old checkpoint {old.name}")
                except OSError:
                    pass

    return PretrainTrainer


def main(argv: List[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = build_config(args)

    from kit_v1.train.distributed import DistContext

    ctx = DistContext.from_env()
    ctx.init()
    try:
        if ctx.world_size == 1 and cfg.train.parallel != "none":
            # ddp/fsdp need a process group; a plain `python scripts/train.py` has none
            print(f"[train] single process: train.parallel={cfg.train.parallel} -> none")
            cfg.train.parallel = "none"
        maybe_prepare_synthetic(cfg, ctx.is_master)
        maybe_aggregate_real_data(cfg, ctx)
        check_embedding_capacity(cfg.data.data_root, cfg.model)
        steps_per_epoch = apply_epoch_budget(cfg, args, ctx.is_master)
        if ctx.is_master:
            accum = max(1, cfg.train.global_batch // (cfg.train.micro_batch * ctx.world_size))
            print(f"[train] device={ctx.device} world_size={ctx.world_size} "
                  f"parallel={cfg.train.parallel} precision={cfg.train.precision} "
                  f"accum={accum} total_steps={cfg.train.total_steps}")
        trainer = make_trainer_class(args.num_workers, args.keep_last_n)(cfg, ctx)
        # exhaustive mode (data.temperature_tau=1.0): the dataset knows the exact
        # epoch length, use it for the epoch progress display
        ex_len = int(getattr(trainer.train_ds, "exhaustive_epoch_len", 0) or 0)
        if ex_len > 0:
            steps_per_epoch = max(1, math.ceil(ex_len / cfg.train.global_batch))
        trainer.steps_per_epoch = steps_per_epoch
        if ctx.is_master:
            out_dir = Path(cfg.train.out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            cfg.save_yaml(str(out_dir / f"resolved_config_step{trainer.step}.yaml"))
        trainer.train()
        if ctx.is_master:
            print(f"[train] done: step={trainer.step}, checkpoints in "
                  f"{Path(cfg.train.out_dir) / 'ckpt'}")
    finally:
        ctx.cleanup()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
