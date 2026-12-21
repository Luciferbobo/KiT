#!/usr/bin/env python
"""Synthetic data preparation script (data layout: see kit_v1/data/synthetic.py).

Usage:
    python scripts/prepare_data.py --synthetic --out DIR --seed 0 \
        [--buckets ashare:1d,ashare:1h] [--n-inst 2]

After generating the synthetic tree, fit normalization statistics up to
train_end=2023-12-31 (avoids leakage), save them to <out>/stats.json and print a summary.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Tuple

# scripts/ is not a package: add the repo root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kit_v1.data.normalize import fit_stats, save_stats  # noqa: E402
from kit_v1.data.synthetic import generate_synthetic_tree  # noqa: E402

TRAIN_END = "2023-12-31"  # statistics cutoff (no leakage past train_end)


def parse_buckets(spec: str) -> List[Tuple[str, str]]:
    """Parse "market:timescale,market:timescale" -> [(market, timescale), ...]."""
    out: List[Tuple[str, str]] = []
    for item in spec.split(","):
        market, _, timescale = item.strip().partition(":")
        if not market or not timescale:
            raise argparse.ArgumentTypeError(
                f"invalid bucket: {item!r} (expected market:timescale)")
        out.append((market, timescale))
    return out


def main(argv: List[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Generate a synthetic data tree and fit normalization statistics")
    p.add_argument("--synthetic", action="store_true",
                   help="generate synthetic data (the only mode for now; required)")
    p.add_argument("--out", type=str, required=True, help="output directory")
    p.add_argument("--seed", type=int, default=0, help="random seed (same seed gives identical output)")
    p.add_argument("--buckets", type=parse_buckets,
                   default=[("ashare", "1d"), ("ashare", "1h")],
                   help="bucket list, e.g. ashare:1d,ashare:1h")
    p.add_argument("--n-inst", type=int, default=2, help="instruments per bucket")
    args = p.parse_args(argv)

    if not args.synthetic:
        p.error("only --synthetic mode is supported (bring your own data tree for real data)")

    out = Path(args.out)
    instruments = generate_synthetic_tree(
        out, seed=args.seed,
        n_instruments_per_bucket=args.n_inst,
        buckets=args.buckets,
    )
    print(f"[prepare_data] synthetic tree generated: {out} ({len(instruments)} instruments)")

    stats = fit_stats(out, train_end=TRAIN_END)
    stats_path = out / "stats.json"
    save_stats(stats, stats_path)
    print(f"[prepare_data] statistics (up to {TRAIN_END}) saved: {stats_path}")
    for key in sorted(stats):
        print(f"  {key:32s} scale = {stats[key]:.6g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
