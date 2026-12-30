#!/usr/bin/env python
"""Wall-clock time of flow_sample for several step counts and path counts, on real evaluation windows.

One process, one GPU, same precision (bf16), chunk size and stocks for every setting. Each setting runs --warmup times
untimed, then --repeats times timed with torch.cuda.synchronize() around the call; settings are interleaved so that
clock or temperature drift affects them equally. Only sampling is timed: loading data and building windows, which do not
depend on the step count, are reported once per scale as prepare_s.

Output: benchmark_steps.csv, benchmark_steps.json (environment).
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import statistics
import sys
import time
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
from infer_for_eval import MARKET, SCALES, load_frames, plan_anchors  # noqa: E402
from kit_v1.data.calendar import bars_per_day, load_trading_days  # noqa: E402
from kit_v1.data.normalize import load_stats  # noqa: E402
from kit_v1.infer import flow_sample, load_model_and_config, prepare_inference_window  # noqa: E402


def windows(args, cfg, scale, codes, instruments, stats, days):
    """The first evaluation anchor of a scale, built as in infer_for_eval.py."""
    Lc, Lh = cfg.data.window_for(scale)
    horizon = math.ceil(Lh / bars_per_day(MARKET, scale))
    anchor = plan_anchors(days, args.val_lo, args.val_hi, horizon, horizon)[0]
    keep = Lc + math.ceil(12.0 * cfg.data.vol_ema_half_life_days * bars_per_day(MARKET, scale)) + 8
    end = pd.Timestamp(anchor) + pd.Timedelta(hours=15)
    frames, wins = load_frames(args.data_root, codes, scale, pd.Timestamp(anchor), keep), []
    for code in codes:
        try:
            wins.append(prepare_inference_window(
                frames[code], MARKET, scale, Lc=Lc, Lh=Lh, stats=stats, soft_clip_c=cfg.data.soft_clip_c,
                half_life_days=cfg.data.vol_ema_half_life_days, end_ts=end,
                sector_id=int(instruments[code].get("sector", 0)), inst_id=int(instruments[code].get("vocab_index", 0)),
                trading_days=days))
        except ValueError:   # too little history, as in infer_for_eval.py
            continue
    return (torch.cat([w["x_ctx"] for w in wins]),
            {k: torch.cat([w["cond"][k] for w in wins]) for k in wins[0]["cond"]}, Lh)


def main() -> None:
    ap = argparse.ArgumentParser(description="Time flow_sample for several step and path counts")
    ap.add_argument("--data-root", type=Path, default=ROOT / "data")
    ap.add_argument("--ckpt", type=Path, default=ROOT / "ckpt" / "step_market_284M.pt")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "infer_for_eval" / "benchmark")
    ap.add_argument("--scales", default=",".join(SCALES))
    ap.add_argument("--steps", type=int, nargs="+", default=[32, 1])
    ap.add_argument("--paths", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--max-inst", type=int, default=0, help="take only the first N instruments, 0 = all")
    ap.add_argument("--val-lo", default="2026-01-01")
    ap.add_argument("--val-hi", default="2026-04-10")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)
    model, cfg = load_model_and_config(str(args.ckpt), "tiny", 0)
    model.to(device).eval()
    stats, days = load_stats(args.data_root / "stats.json"), load_trading_days(args.data_root / "trade_dates.csv")
    instruments = json.loads((args.data_root / "instruments.json").read_text(encoding="utf-8"))
    codes = sorted(instruments)[: args.max_inst or None]

    def run(x, cond, Lh, steps, paths):
        sync()
        started = time.perf_counter()
        flow_sample(model, x, cond, Lh=Lh, steps=steps, solver="euler", n_paths=paths,
                    generator=torch.Generator().manual_seed(0), device=device, chunk_size=args.chunk, precision="bf16")
        sync()
        return time.perf_counter() - started

    rows, settings = [], [(s, k) for s in args.steps for k in args.paths]
    for scale in args.scales.split(","):
        started = time.perf_counter()
        x, cond, Lh = windows(args, cfg, scale, codes, instruments, stats, days)
        prepare, times = time.perf_counter() - started, {setting: [] for setting in settings}
        for setting in settings:
            for _ in range(args.warmup):
                run(x, cond, Lh, *setting)
        for _ in range(args.repeats):
            for setting in settings:
                times[setting].append(run(x, cond, Lh, *setting))
        for (steps, paths), t in times.items():
            rows.append({"scale": scale, "stocks": len(x), "steps": steps, "paths": paths,
                         "median_s": statistics.median(t), "min_s": min(t), "max_s": max(t), "prepare_s": prepare})
        print(pd.DataFrame(rows[-len(settings):]).to_string(index=False), flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(args.out / "benchmark_steps.csv", index=False, float_format="%.6f")
    (args.out / "benchmark_steps.json").write_text(json.dumps({
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else device.type,
        "python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
        "precision": "bf16" if device.type == "cuda" else "fp32", "attention": cfg.model.attn_backend,
        "chunk": args.chunk, "warmup": args.warmup, "repeats": args.repeats, "ckpt": args.ckpt.name}, indent=1))
    first = table[table.steps == args.steps[0]].set_index(["scale", "paths"]).median_s
    for steps in args.steps[1:]:
        other = table[table.steps == steps].set_index(["scale", "paths"]).median_s
        print(f"\nmeasured speed-up of {steps} step(s) over {args.steps[0]}, same paths")
        print((first / other).unstack("paths").to_string(float_format=lambda v: f"{v:.1f}"))
        print(f"\n{steps} step(s) with {max(args.paths)} paths, time relative to {args.steps[0]} steps with 1 path")
        print((other.xs(max(args.paths), level="paths") / first.xs(min(args.paths), level="paths")).to_string(
            float_format=lambda v: f"{v:.2f}"))


if __name__ == "__main__":
    main()
