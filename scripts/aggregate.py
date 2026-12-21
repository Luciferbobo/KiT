#!/usr/bin/env python
"""CLI for multi-timescale aggregation of 1m A-share bars (entry point of kit_v1.data.aggregate).

Usage:
    python scripts/aggregate.py \
        --src /path/to/src_1m_tree \
        --dst /tmp/kline_agg \
        --timescales 1m,5m,15m,30m,1h,2h,1d \
        --workers 8 [--force] [--limit N]

--timescales accepts "1day" as an alias of "1d".
--limit N: only process the first N stocks in stocks.csv (for debugging).
--fit-stats: after aggregation, fit normalization statistics on the dst tree and
write <dst>/stats.json (--train-end sets the leakage-safe cutoff, default
2023-12-31; required in the offline preparation step before multi-GPU training).
Resumable: existing target files are skipped unless --force. The source
directory is read-only and is never written to.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # put the repo root on sys.path

from kit_v1.data.aggregate import AGG_MINUTES, aggregate_tree, load_stock_vocab


def main() -> int:
    ap = argparse.ArgumentParser(description="Multi-timescale aggregation of A-share 1m candlesticks")
    ap.add_argument("--src", required=True, help="root of the source 1m tree")
    ap.add_argument("--dst", required=True, help="root of the output data tree")
    ap.add_argument("--timescales", default="1m,5m,15m,30m,1h,2h,1d",
                    help="comma-separated target timescales ('1day' is an alias of '1d')")
    ap.add_argument("--workers", type=int, default=8, help="number of parallel processes (<= 8)")
    ap.add_argument("--force", action="store_true", help="recompute target files even if they already exist")
    ap.add_argument("--limit", type=int, default=None, help="only process the first N stocks (for debugging)")
    ap.add_argument("--market", default="ashare")
    ap.add_argument("--fit-stats", action="store_true",
                    help="after aggregation, fit MAD statistics on the dst tree and write <dst>/stats.json")
    ap.add_argument("--train-end", default="2023-12-31",
                    help="time cutoff for fitting stats (inclusive; avoids leakage; use with --fit-stats)")
    args = ap.parse_args()

    timescales = [t.strip() for t in args.timescales.split(",") if t.strip()]
    timescales = ["1d" if t == "1day" else t for t in timescales]  # normalize alias
    bad = [t for t in timescales if t not in AGG_MINUTES]
    if bad:
        ap.error(f"unknown timescale: {bad} (choose from {sorted(AGG_MINUTES)})")

    instruments = None
    if args.limit is not None:
        instruments = list(load_stock_vocab(args.src))[: args.limit]

    summary = aggregate_tree(
        src_root=args.src,
        dst_root=args.dst,
        timescales=timescales,
        instruments=instruments,
        workers=args.workers,
        force=args.force,
        market=args.market,
    )
    print("\n=== summary ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    if args.fit_stats:
        # Fit normalization statistics offline (prerequisite for multi-GPU
        # training: the train.py multi-GPU guard requires <dst>/stats.json)
        from kit_v1.data.normalize import fit_stats, save_stats
        stats_path = Path(args.dst) / "stats.json"
        print(f"\nFitting stats (train_end={args.train_end}) on {args.dst}..."
              " (fitting all instruments is slow, please wait)", flush=True)
        t0 = time.time()
        stats = fit_stats(args.dst, train_end=args.train_end)
        save_stats(stats, stats_path)
        print(f"stats fitted ({time.time() - t0:.1f}s, {len(stats)} bucket keys): "
              f"{stats_path}")

    try:  # disk usage summary (ignored if du is unavailable)
        du = subprocess.run(["du", "-sh", str(args.dst)], capture_output=True, text=True)
        if du.returncode == 0:
            print(f"disk usage: {du.stdout.strip()}")
    except OSError:
        pass
    return 1 if summary["failed"] > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
