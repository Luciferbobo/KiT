"""Main training loop.

Key points:
- gradient accumulation: accum = max(1, global_batch // (micro_batch * world_size));
- conditional dropout: per sample, independent torch.Generator, 10% set to [UNK] (inst+sector),
  5% all [NULL] (market/sector/inst/scale);
- each step: sample t (logit-normal) and noise eps, noise the tgt segment by interpolation and concatenate with the clean ctx segment into z,
  autocast forward, masked MSE (fp32), backward, then clip/step/schedule/EMA once accum micro-steps are gathered;
- validation: EMA weights + fixed small batches, printed per market x scale bucket plus market-level summaries;
- checkpoint: dict contract shared with the inference side (key names are fixed), supports exact resume.

Determinism contract: a training batch is fully determined by (dataset.seed, sample index) (dataset contract),
and t/eps/conditional dropout are all driven by the trainer's own CPU Generator -- after restoring the
generator state + optimizer/scheduler/EMA state, a resumed run is identical to an uninterrupted one.
"""
from __future__ import annotations

import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.utils.data import default_collate

from kit_v1.config import Config
from kit_v1.data.calendar import MARKET_IDS, TIMESCALE_IDS
from kit_v1.data.dataset import KlineWindowDataset
from kit_v1.data.normalize import fit_stats, load_stats, save_stats
from kit_v1.model.dit import KlineDiT
from kit_v1.train.distributed import (DistContext, autocast_context,
                                         build_grad_scaler,
                                         effective_precision, wrap_model)
from kit_v1.train.ema import EMA
from kit_v1.train.flow import (interpolate, masked_mse,
                                  sample_t_logit_normal, velocity_target)
from kit_v1.train.lr_schedule import build_lr_scheduler
from kit_v1.train.optim import build_optimizer

# keys of the batch passed straight through to the model cond (the rest, x/loss_mask, are used by the trainer;
# instrument_id/start_ts are meta and do not enter the model -- upstream contract)
_COND_KEYS: Tuple[str, ...] = ("clock", "sess", "dow", "event", "month", "yday",
                               "market", "sector", "inst", "scale", "pad_mask")

# id reverse-lookup tables (for the per-bucket validation printout)
_MARKET_NAMES = {v: k for k, v in MARKET_IDS.items()}
_SCALE_NAMES = {v: k for k, v in TIMESCALE_IDS.items()}
# market initials (for the market-level summary rows of validation; readable at a glance in multi-market joint training):
# a=ashare / h=hk / u=us / f=futures / c=crypto -- the initials of the five MARKET_IDS
# are all distinct, so taking the first letter identifies a market uniquely; no hand-written table needed.
_MARKET_ABBR = {i: name[:1] for i, name in _MARKET_NAMES.items()}


def apply_cond_dropout(
    cond: Dict[str, torch.Tensor],
    inst_dropout: float,
    allcond_dropout: float,
    generator: torch.Generator,
    hist_dropout: float = 0.0,
    x: Optional[torch.Tensor] = None,
    Lc: int = 0,
) -> Union[Dict[str, torch.Tensor],
           Tuple[Dict[str, torch.Tensor], torch.Tensor]]:
    """Conditional dropout (per sample): returns a new dict; id tensors are cloned then zeroed in place.

    - with probability inst_dropout set inst and sector to 0 together ([UNK], instrument/sector linked);
    - then with probability allcond_dropout set market/sector/inst/scale all to 0 ([NULL]);
    - then with probability hist_dropout (training support for history-CFG) zero the whole ctx
      segment of the sample using the unique "no history" representation: ctx pad_mask all False, and the seven
      per-bar inputs x/clock/sess/dow/event/month/yday all zero (identical to the padding
      of the front part under random truncation, equivalent to truncating to length 0). Independent of identity dropout,
      so their co-occurrence supports the dual-CFG composition. Distinction: random truncation padding = valid ctx
      length < Lc (prefix cleared); hist_dropout/nohist = valid ctx length = 0 (whole segment cleared).
    Random numbers are drawn from the (CPU) generator in a fixed order (u_inst -> u_all -> u_hist,
    independent of the probability values), decoupled from the global RNG, so resume is bit-exact.

    If x is None only cond is returned (history dropout is inactive);
    otherwise returns (cond, x), where x is a copy with the ctx cleared for the selected samples.
    """
    out = dict(cond)
    for k in ("market", "sector", "inst", "scale"):
        out[k] = cond[k].clone()
    B = out["inst"].shape[0]
    u_inst = torch.rand(B, generator=generator)
    u_all = torch.rand(B, generator=generator)
    u_hist = torch.rand(B, generator=generator)
    m_inst = (u_inst < inst_dropout).to(out["inst"].device)
    m_all = (u_all < allcond_dropout).to(out["inst"].device)
    out["inst"][m_inst] = 0
    out["sector"][m_inst] = 0
    for k in ("market", "sector", "inst", "scale"):
        out[k][m_all] = 0
    if x is None:
        return out
    # history dropout: for selected samples zero the ctx segment (first Lc positions) using the "no history" representation
    m_hist = (u_hist < hist_dropout).to(x.device)
    x = x.clone()
    x[m_hist, :Lc] = 0.0
    for k in ("clock", "sess", "dow", "event", "month", "yday"):
        out[k] = cond[k].clone()
        out[k][m_hist, :Lc] = 0
    out["pad_mask"] = cond["pad_mask"].clone()
    out["pad_mask"][m_hist, :Lc] = False
    return out, x


class Trainer:
    """DiT candlestick trainer: Trainer(cfg, dist_ctx).train()."""

    def __init__(self, cfg: Config, dist_ctx: DistContext) -> None:
        self.cfg = cfg
        self.ctx = dist_ctx
        self.device = dist_ctx.device
        tc = cfg.train

        # precision (CPU always falls back to fp32, distributed contract)
        self.precision = effective_precision(tc.precision, self.device)

        # gradient accumulation steps
        self.accum = max(1, tc.global_batch // (tc.micro_batch * dist_ctx.world_size))

        # global seed (deterministic model initialization)
        torch.manual_seed(tc.seed + dist_ctx.rank)
        np.random.seed(tc.seed + dist_ctx.rank)
        random.seed(tc.seed + dist_ctx.rank)

        # model: fp32 master weights, autocast handles low-precision compute
        model = KlineDiT(cfg.model).to(self.device)
        self._unwrapped: KlineDiT = model
        wrapped = wrap_model(model, tc, self.device)
        if tc.compile:
            try:
                wrapped = torch.compile(wrapped)
                self._log("torch.compile enabled")
            except Exception as e:  # noqa: BLE001 -- compilation failure: keep training
                self._log(f"torch.compile failed ({e}), falling back to eager")
        self.model: nn.Module = wrapped
        self._is_fsdp = isinstance(wrapped, FSDP)

        # optimizer / lr schedule (default WSD; lr_drop_step>0 means two-phase) / EMA /
        # GradScaler
        self.optimizer = build_optimizer(self._unwrapped if not self._is_fsdp
                                         else self.model, tc)
        self.scheduler = build_lr_scheduler(
            self.optimizer, tc.warmup_steps, tc.total_steps,
            tc.decay_frac, tc.min_lr, tc.lr,
            drop_step=tc.lr_drop_step, drop_ratio=tc.lr_drop_ratio)
        # under FSDP the shadow is kept per rank-sharded parameter (use_orig_params=True keeps original names)
        self._ema_target = self.model if self._is_fsdp else self._unwrapped
        self.ema = EMA(self._ema_target, decay=tc.ema_decay)
        self.scaler = build_grad_scaler(self.precision, self.device)

        # data: prefer stats from stats_path, otherwise fit on the fly and save (main process)
        self.stats = self._prepare_stats()
        # group_size = micro_batch: with per-scale windows a micro-batch must share one scale,
        # otherwise default collate fails because L differs. _fetch_micro_batch always takes indices
        # [base, base+mb) with base a multiple of mb, aligned exactly with the index//group_size grouping.
        self.train_ds = KlineWindowDataset.from_config(
            cfg.data, split="train", stats=self.stats,
            group_size=tc.micro_batch)
        self._val_batches: Optional[List[Dict[str, Any]]] = None  # lazily built fixed batches

        # trainer-owned CPU Generator: t / eps / conditional dropout (resume contract)
        self.generator = torch.Generator(device="cpu")
        self.generator.manual_seed(tc.seed * 1000003 + dist_ctx.rank)

        # tensorboard (write if importable, otherwise skip)
        self.tb = None
        if dist_ctx.is_master:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self.tb = SummaryWriter(log_dir=str(Path(tc.out_dir) / "tb"))
            except Exception:  # noqa: BLE001 -- missing tensorboard must not block training
                self._log("tensorboard unavailable, skipping writes")

        self.step = 0                              # optimizer steps completed
        self.loss_history: List[float] = []        # mean loss per step (for tests)
        # when >0 the training log uses an epoch view (epoch e/E + step within epoch); set by
        # scripts/train.py when --epochs is used. Display-only field,
        # takes no part in training logic/RNG; default 0 keeps the original step/total_steps format.
        self.steps_per_epoch: int = 0

        # resume (WSD is resume-friendly; a resumed run is identical to an uninterrupted one)
        if tc.resume:
            self._load_checkpoint(tc.resume)

    # ------------------------------------------------------------------
    # data
    # ------------------------------------------------------------------
    def _prepare_stats(self) -> Dict[str, float]:
        """Load or fit the normalization statistics (only data before train_end is used)."""
        dc = self.cfg.data
        if dc.stats_path and Path(dc.stats_path).exists():
            return load_stats(dc.stats_path)
        stats = fit_stats(dc.data_root, train_end=dc.train_end,
                          half_life_days=dc.vol_ema_half_life_days)
        if self.ctx.is_master:
            out = Path(self.cfg.train.out_dir) / "stats.json"
            save_stats(stats, out)
            self._log(f"stats fitted on the fly and saved to {out}")
        return stats

    def _fetch_micro_batch(self, micro_step: int) -> Dict[str, Any]:
        """Fetch samples directly by global micro-step index and collate.

        Dataset contract: sample content is fully determined by (seed, index), independent of access history,
        and __getitem__ accepts any non-negative index (RNG derivation is not limited by __len__),
        so deriving the index from micro_step naturally supports exact resume, and the index increases
        monotonically without wrapping -- every sample is a fresh independent draw (online random sampling semantics).
        This rank takes a globally interleaved shard: index = (micro_step*mb*ws + rank*mb + j).
        """
        mb = self.cfg.train.micro_batch
        base = micro_step * mb * self.ctx.world_size + self.ctx.rank * mb
        samples = [self.train_ds[base + j] for j in range(mb)]
        return default_collate(samples)

    def _to_device(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        return {k: (v.to(self.device) if isinstance(v, torch.Tensor) else v)
                for k, v in batch.items()}

    # ------------------------------------------------------------------
    # loss of a single micro-batch
    # ------------------------------------------------------------------
    def _compute_loss(
        self,
        batch: Dict[str, Any],
        generator: torch.Generator,
        cond_dropout: bool,
    ) -> torch.Tensor:
        """Sample t/eps -> noise the tgt segment and concatenate z -> forward -> masked MSE (fp32)."""
        x: torch.Tensor = batch["x"]                       # [B,L,5]
        loss_mask: torch.Tensor = batch["loss_mask"]       # [B,Lh]
        B = x.shape[0]
        # Lh/Lc are inferred from the batch shape (**do not** read cfg.data.Lh): with per-scale windows each batch has its own
        # (Lc, Lh), and the length of loss_mask is that batch's Lh (dataset contract)
        Lh = loss_mask.shape[1]
        Lc = x.shape[1] - Lh

        cond = {k: batch[k] for k in _COND_KEYS}
        if cond_dropout:
            cond, x = apply_cond_dropout(
                cond, self.cfg.train.inst_dropout,
                self.cfg.train.allcond_dropout, generator,
                hist_dropout=self.cfg.train.hist_dropout, x=x, Lc=Lc)

        # t / eps are sampled on the CPU generator then moved to the device (cross-device reproducibility)
        t = sample_t_logit_normal(B, generator=generator).to(self.device)
        eps = torch.randn(B, Lh, x.shape[-1], generator=generator,
                          dtype=torch.float32).to(self.device)

        x_ctx, x_tgt = x[:, :Lc], x[:, Lc:]
        z = torch.cat([x_ctx, interpolate(x_tgt, eps, t)], dim=1)   # [B,L,5]

        with autocast_context(self.precision, self.device):
            v_pred = self.model(z, t, cond, Lh)                     # [B,Lh,5]
        return masked_mse(v_pred, velocity_target(x_tgt, eps), loss_mask)

    # ------------------------------------------------------------------
    # main training loop
    # ------------------------------------------------------------------
    def _pbar_spec(self) -> Tuple[str, int, int]:
        """Current progress-bar segment: (desc, segment total steps, steps completed in segment).

        When steps_per_epoch > 0 there is one bar per epoch (a final partial epoch ends with the remaining
        steps, e.g. fractional-epoch smoke runs; resume continues from the position within the segment); otherwise one bar for the whole run.
        """
        tc = self.cfg.train
        spe = self.steps_per_epoch
        if spe > 0:
            n_ep = max(1, (tc.total_steps + spe - 1) // spe)
            ep = min(n_ep, self.step // spe + 1)
            seg_total = min(spe, tc.total_steps - (ep - 1) * spe)
            return f"epoch {ep}/{n_ep}", seg_total, self.step - (ep - 1) * spe
        return "train", tc.total_steps, self.step

    def _make_pbar(self):
        """Main-process tqdm progress bar (epoch view, with built-in ETA).

        Returns None if tqdm is missing, and train() falls back to plain-text step logs (optional dependency, not
        required). smoothing=0 estimates ETA from the whole-run average rate -- per-scale batches differ a lot in step time
        (1m L=1320 vs 1d L=270), and the instantaneous rate would make the ETA jump around; mininterval=10s
        limits the line-refresh frequency under non-TTY log collectors.
        """
        if not self.ctx.is_master:
            return None
        try:
            from tqdm import tqdm
        except Exception:  # noqa: BLE001 -- optional dependency, fall back to plain text if missing
            self._log("tqdm unavailable, falling back to plain-text step logs")
            return None
        desc, total, initial = self._pbar_spec()
        return tqdm(total=total, initial=initial, desc=desc, unit="step",
                    dynamic_ncols=True, mininterval=10.0, smoothing=0.0)

    def train(self) -> List[float]:
        """Train to total_steps; returns the per-step loss list (the already-trained part before a resume is not repeated).

        Progress display: main-process tqdm (one bar per epoch when steps_per_epoch>0, with built-in remaining
        time; postfix shows loss/lr/tok_s and the estimated end time `end` of this epoch); at an epoch
        boundary the bar is closed and a completion line printed. Without tqdm it falls back to the plain-text step log; tb writes
        are identical in both modes.
        """
        tc = self.cfg.train
        t0 = time.perf_counter()
        logged_at = self.step
        tokens_since_log = 0      # with per-scale windows L varies per batch, so throughput accumulates actual token counts
        pbar = self._make_pbar()

        while self.step < tc.total_steps:
            self.model.train()
            micro_base = self.step * self.accum
            loss_sum = 0.0
            for i in range(self.accum):
                batch = self._to_device(self._fetch_micro_batch(micro_base + i))
                loss = self._compute_loss(batch, self.generator, cond_dropout=True)
                self.scaler.scale(loss / self.accum).backward()
                loss_sum += float(loss.detach())
                x = batch["x"]
                tokens_since_log += x.shape[0] * x.shape[1] * self.ctx.world_size

            # gradient clipping (grad clip 1.0; for fp16 unscale first)
            self.scaler.unscale_(self.optimizer)
            if self._is_fsdp:
                self.model.clip_grad_norm_(tc.grad_clip)  # type: ignore[operator]
            else:
                torch.nn.utils.clip_grad_norm_(
                    self._unwrapped.parameters(), tc.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.scheduler.step()
            self.ema.update(self._ema_target)
            self.optimizer.zero_grad(set_to_none=True)

            self.step += 1
            step_loss = loss_sum / self.accum
            self.loss_history.append(step_loss)
            if pbar is not None:
                pbar.update(1)

            # logging (main process): the tqdm path writes postfix, without tqdm fall back to plain-text lines
            if self.ctx.is_master and tc.log_every > 0 and \
                    self.step % tc.log_every == 0:
                dt = time.perf_counter() - t0
                n_steps = max(1, self.step - logged_at)
                tput = tokens_since_log / max(dt, 1e-9)
                lr = self.scheduler.get_last_lr()[0]
                spe = self.steps_per_epoch
                if pbar is not None:
                    # estimated end time of this segment (epoch): extrapolated from the whole-run average rate
                    fd = pbar.format_dict
                    rate = fd.get("rate") or (
                        fd["n"] / fd["elapsed"] if fd["elapsed"] else None)
                    if rate and fd["total"]:
                        rem = max(0.0, (fd["total"] - fd["n"]) / rate)
                        end_at = time.strftime(
                            "%m-%d %H:%M", time.localtime(time.time() + rem))
                    else:
                        end_at = "?"
                    pbar.set_postfix(loss=f"{step_loss:.4f}", lr=f"{lr:.2e}",
                                     tok_s=f"{tput:,.0f}", end=end_at,
                                     refresh=False)
                else:
                    if spe > 0:
                        # epoch view: with one epoch as the target, show "how many steps done"
                        n_ep = max(1, (tc.total_steps + spe - 1) // spe)
                        ep = min(n_ep, (self.step - 1) // spe + 1)
                        head = (f"epoch {ep}/{n_ep}  "
                                f"step {self.step - (ep - 1) * spe}/{spe}")
                    else:
                        head = f"step {self.step}/{tc.total_steps}"
                    print(f"[train] {head}  "
                          f"loss {step_loss:.4f}  lr {lr:.3e}  "
                          f"{dt / n_steps:.2f}s/step  {tput:,.0f} tok/s")
                if self.tb is not None:
                    self.tb.add_scalar("train/loss", step_loss, self.step)
                    self.tb.add_scalar("train/lr", lr, self.step)
                    self.tb.add_scalar("train/tokens_per_s", tput, self.step)
                    if spe > 0:
                        self.tb.add_scalar("train/epoch", self.step / spe,
                                           self.step)
                t0 = time.perf_counter()
                logged_at = self.step
                tokens_since_log = 0

            # epoch boundary: close this bar, print the completion line, then open the next (next epoch)
            if pbar is not None and self.steps_per_epoch > 0 \
                    and self.step % self.steps_per_epoch == 0 \
                    and self.step < tc.total_steps:
                elapsed = float(pbar.format_dict["elapsed"])
                pbar.close()
                spe = self.steps_per_epoch
                n_ep = max(1, (tc.total_steps + spe - 1) // spe)
                self._log(f"epoch {self.step // spe}/{n_ep} done"
                          f" ({spe} steps, took {elapsed / 3600:.2f}h)")
                pbar = self._make_pbar()

            # validation (EMA weights + fixed small batches + market x scale buckets)
            if tc.val_every > 0 and self.step % tc.val_every == 0:
                self.validate()

            # checkpoint (saved at optimizer-step boundaries where grads are always zero -> exact restore)
            if tc.ckpt_every > 0 and (self.step % tc.ckpt_every == 0
                                      or self.step == tc.total_steps):
                self.save_checkpoint()

        if pbar is not None:
            pbar.close()
        if self.tb is not None:
            self.tb.flush()
        return self.loss_history

    # ------------------------------------------------------------------
    # validation
    # ------------------------------------------------------------------
    def _get_val_batches(self) -> List[Dict[str, Any]]:
        """Fixed small batches of the val split (built lazily and cached, comparable across validations).

        With per-scale windows each batch = one scale group, and scales are assigned by **deterministic round-robin**
        (group_round_robin): as long as train.val_batches >= number of scales every bucket is covered,
        independent of sampling luck -- which is exactly what the per-bucket val-loss dashboard needs.
        Some coarse scales may have no valid window at all within a short val split (feasibility constraint):
        failures are tolerated per batch and the failed scales are logged, rather than letting one infeasible bucket break the whole validation.
        The validation scale whitelist is set by cfg.data.val_timescales (empty falls back to timescales):
        for "train on all scales + monitor val loss of one scale only", setting it makes validation scan only that scale's directory,
        avoiding a full scan of all series that ends up empty when round-robin reaches a coarse-scale bucket.
        """
        if self._val_batches is None:
            mb = self.cfg.train.micro_batch
            n_batches = max(1, int(self.cfg.train.val_batches))
            ds = KlineWindowDataset.from_config(
                self.cfg.data, split="val", stats=self.stats, group_size=mb,
                group_round_robin=True,
                timescales=self.cfg.data.val_timescales_list())
            batches: List[Dict[str, Any]] = []
            failures: List[str] = []
            for b in range(n_batches):
                try:
                    batches.append(
                        default_collate([ds[b * mb + j] for j in range(mb)]))
                except (RuntimeError, ValueError) as e:  # this scale group has no valid window
                    failures.append(f"batch{b}: {e}")
            if failures:
                self._log(f"val set: {len(failures)}/{n_batches} scale groups have no valid window, "
                          f"skipped (first: {failures[0]})")
            if not batches:
                raise RuntimeError(
                    f"all {n_batches} scale groups in the val split have no valid window: {failures[:1]}")
            self._val_batches = batches
        return self._val_batches

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Per-bucket validation loss on EMA weights.

        Random numbers come from an independent Generator with a fixed seed -- it does not consume the training RNG, so
        turning validation on/off does not affect the training trajectory (a precondition for resume consistency).

        The return value is always the market x scale bucket table (keys "<market>×<scale>"; the downstream jsonl
        logs and tests rely on this convention); the log/tb additionally get a **market-level summary**
        (with joint multi-market training there are 12 per-scale buckets, and buckets alone make it hard to tell
        whether a market as a whole is converging). Summary = all scale buckets of the market merged **weighted by sample count**,
        equivalent to "the mean loss over all val samples of that market"; do not take the
        arithmetic mean of the bucket means directly -- bucket sample counts are set by the market mix draw and can differ by an order of magnitude.
        Caution: cross-market comparison is unreliable: markets differ in feasible scales and in the scales drawn,
        and the loss magnitude itself varies with scale, so market-level numbers are mainly for watching the **trend of
        one market over steps** (val batches are fixed and cached, so composition is constant across runs and the trend is clean); for
        cross-market comparison use the per-bucket numbers at the same scale.
        """
        try:
            batches = self._get_val_batches()
        except Exception as e:  # noqa: BLE001 -- skip validation when the val split has no data
            self._log(f"val set unavailable, skipping validation: {e}")
            return {}
        self.ema.store(self._ema_target)
        self.ema.copy_to(self._ema_target)
        self.model.eval()
        gen = torch.Generator(device="cpu")
        gen.manual_seed(self.cfg.train.seed + 777)   # fixed: comparable across validations

        # per-sample losses bucketed by (market, scale)
        sums: Dict[Tuple[int, int], float] = {}
        cnts: Dict[Tuple[int, int], int] = {}
        for batch in batches:
            batch = self._to_device(batch)
            x, loss_mask = batch["x"], batch["loss_mask"]
            B = x.shape[0]
            Lh = loss_mask.shape[1]          # per-scale windows: inferred per batch
            Lc = x.shape[1] - Lh
            cond = {k: batch[k] for k in _COND_KEYS}
            t = sample_t_logit_normal(B, generator=gen).to(self.device)
            eps = torch.randn(B, Lh, x.shape[-1], generator=gen,
                              dtype=torch.float32).to(self.device)
            z = torch.cat([x[:, :Lc], interpolate(x[:, Lc:], eps, t)], dim=1)
            with autocast_context(self.precision, self.device):
                v_pred = self.model(z, t, cond, Lh)
            v_tgt = velocity_target(x[:, Lc:], eps)
            # per-sample masked MSE (reuses the masked_mse formula, aggregated per sample)
            se = (v_pred.float() - v_tgt.float()).pow(2).mean(dim=-1)  # [B,Lh]
            m = loss_mask.float()
            per_sample = (se * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
            for b in range(B):
                key = (int(batch["market"][b]), int(batch["scale"][b]))
                sums[key] = sums.get(key, 0.0) + float(per_sample[b])
                cnts[key] = cnts.get(key, 0) + 1

        self.ema.restore(self._ema_target)
        self.model.train()

        result: Dict[str, float] = {}
        for key in sorted(sums):
            name = (f"{_MARKET_NAMES.get(key[0], key[0])}"
                    f"×{_SCALE_NAMES.get(key[1], key[1])}")
            result[name] = sums[key] / cnts[key]

        # market-level summary: merge across scales weighted by sample count (= mean loss over the market's val samples).
        # A val sample belongs to exactly one market, so the per-market (sum, cnt) can simply be added.
        # Markets with no sampled data do not appear in sums and are simply not printed (no need to pad with 0/NaN).
        mkt_sums: Dict[int, float] = {}
        mkt_cnts: Dict[int, int] = {}
        for key, c in cnts.items():
            mid = key[0]
            mkt_sums[mid] = mkt_sums.get(mid, 0.0) + sums[key]
            mkt_cnts[mid] = mkt_cnts.get(mid, 0) + c
        by_market = {mid: mkt_sums[mid] / mkt_cnts[mid] for mid in sorted(mkt_sums)}

        if self.ctx.is_master:
            mkt_desc = "  ".join(f"{_MARKET_ABBR.get(mid, mid)}:{v:.4f}"
                                 for mid, v in by_market.items())
            desc = "  ".join(f"[{k}]={v:.4f}" for k, v in result.items())
            print(f"[val] step {self.step}  {mkt_desc}  {desc}")
            if self.tb is not None:
                for k, v in result.items():
                    self.tb.add_scalar(f"val/loss_{k}", v, self.step)
                # in tb use the full market name (no width constraint, so the curve name is self-explanatory)
                for mid, v in by_market.items():
                    self.tb.add_scalar(
                        f"val/loss_market_{_MARKET_NAMES.get(mid, mid)}",
                        v, self.step)
        return result

    # ------------------------------------------------------------------
    # checkpoint (key names agreed with the inference side, must match)
    # ------------------------------------------------------------------
    def _model_state_dict(self) -> Dict[str, torch.Tensor]:
        """State dict of the unwrapped model; FSDP gathers it to the main process with FULL_STATE_DICT."""
        if self._is_fsdp:
            from torch.distributed.fsdp import (FullStateDictConfig,
                                                StateDictType)
            cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
            with FSDP.state_dict_type(self.model, StateDictType.FULL_STATE_DICT,
                                      cfg):
                return self.model.state_dict()
        return self._unwrapped.state_dict()

    def save_checkpoint(self) -> Optional[Path]:
        """Save out_dir/ckpt/step_N.pt and latest.pt (main process writes to disk)."""
        model_sd = self._model_state_dict()      # under FSDP all ranks must take part in the gather
        if not self.ctx.is_master:
            return None
        state: Dict[str, Any] = {
            "step": self.step,
            "config": self.cfg.to_dict(),
            "model": model_sd,
            "ema": self.ema.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": {"last_step": int(self.scheduler.last_epoch)},
            "rng": {
                "torch": torch.get_rng_state(),
                "numpy": np.random.get_state(),
                "python": random.getstate(),
            },
            "trainer_generator": self.generator.get_state(),
            # training-protocol fingerprint: used to warn when resuming with a different
            # world_size / batch configuration
            "world_size": self.ctx.world_size,
            "accum": self.accum,
            "global_batch": self.cfg.train.global_batch,
        }
        ckpt_dir = Path(self.cfg.train.out_dir) / "ckpt"
        os.makedirs(ckpt_dir, exist_ok=True)
        path = ckpt_dir / f"step_{self.step}.pt"
        torch.save(state, path)
        torch.save(state, ckpt_dir / "latest.pt")
        self._log(f"checkpoint saved: {path}")
        return path

    def _load_checkpoint(self, path: str) -> None:
        """Restore all state: a resumed run is identical to an uninterrupted one."""
        state = torch.load(path, map_location="cpu", weights_only=False)
        self._unwrapped.load_state_dict(state["model"])
        self.ema.load_state_dict(state["ema"])
        self.optimizer.load_state_dict(state["optimizer"])
        # the scheduler contract only stores {"last_step"}: replaying step() restores LambdaLR exactly
        last_step = int(state["scheduler"]["last_step"])
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")   # suppress the "step order" warning (the replay is intentional)
            for _ in range(last_step - int(self.scheduler.last_epoch)):
                self.scheduler.step()
        rng = state["rng"]
        torch.set_rng_state(rng["torch"])
        np.random.set_state(rng["numpy"])
        random.setstate(rng["python"])
        self.generator.set_state(state["trainer_generator"])
        self.step = int(state["step"])
        self._check_protocol_drift(state, path)
        self._log(f"restored from {path} (step={self.step})")

    def _check_protocol_drift(self, state: Dict[str, Any], path: str) -> None:
        """Resume protocol-drift warning: when world_size / accum / global_batch differ from the ckpt,
        print the checkpoint and current values item by item (keys missing from the ckpt are skipped)."""
        drifted = []
        for key, cur in (("world_size", self.ctx.world_size),
                         ("accum", self.accum),
                         ("global_batch", self.cfg.train.global_batch)):
            if key in state and int(state[key]) != int(cur):
                drifted.append((key, int(state[key]), int(cur)))
        if not drifted:
            return
        self._log(f"!!! resume protocol drift warning (ckpt={path}) !!!")
        for key, old, new in drifted:
            self._log(f"!!!   {key}: ckpt old value={old} -> current new value={new}")
        self._log("!!! effective batch and data sampling sequence have changed, "
                  "the resumed trajectory no longer aligns bit-for-bit with the original plan!")

    # ------------------------------------------------------------------
    def _log(self, msg: str) -> None:
        if self.ctx.is_master:
            print(f"[trainer] {msg}")
