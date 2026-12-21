#!/usr/bin/env python
"""Build the metadata of an existing KiT data tree.

Given ``<data-root>/<market>/<timescale>/<code>.parquet``, writes::

    <data-root>/instruments.json
    <data-root>/stats.json
    <data-root>/<market>/trade_dates.csv     (and <data-root>/trade_dates.csv if missing)

Steps
-----
1. ``instruments.json``: one entry per instrument with ``market``, ``sector`` and a
   1-based ``vocab_index`` (0 is reserved for [UNK]). Entries of other markets
   and existing indices are kept, so markets can be added one run at a time.
2. ``trade_dates.csv``: unique ``YYYYMMDD`` from the 1d bars of this market.
3. ``stats.json``: per ``<market>|<timescale>|<feature>`` robust MAD scales
   fitted on rows up to ``--train-end`` (use the same date as ``data.train_end``).

Example::

    python scripts/build_metadata.py --data-root data --market ashare
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kit_v1.data.calendar import MARKET_IDS  # noqa: E402
from kit_v1.data.normalize import fit_stats, save_stats  # noqa: E402


def build_instruments(out_market_dir: Path, out_path: Path,
                      sectors=None) -> dict:
    """Write ``instruments.json``, adding this market's codes to any existing entries."""
    market = out_market_dir.name
    codes = set()
    if out_market_dir.is_dir():
        for scale_dir in out_market_dir.iterdir():
            if scale_dir.is_dir():
                codes.update(p.stem for p in scale_dir.glob("*.parquet"))
    codes = sorted(codes)

    existing = {}
    if out_path.is_file():
        existing = json.loads(out_path.read_text(encoding="utf-8"))
    used = {int(v.get("vocab_index", 0)) for v in existing.values()} - {0}
    next_vocab = 1

    out = dict(existing)
    for code in codes:
        entry = dict(existing.get(code, {}))
        if not entry.get("vocab_index"):
            while next_vocab in used:
                next_vocab += 1
            entry["vocab_index"] = next_vocab
            used.add(next_vocab)
            next_vocab += 1
        entry["market"] = market
        if sectors is not None and code in sectors:
            entry["sector"] = int(sectors[code])
        entry.setdefault("sector", 0)
        out[code] = entry
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False),
                        encoding="utf-8")
    return out


def build_trade_dates(out_market_dir: Path, out_path: Path, market: str) -> int:
    """Write the trading calendar from the union of 1d bar dates."""
    days = set()
    daily = out_market_dir / "1d"
    if daily.is_dir():
        for p in daily.glob("*.parquet"):
            try:
                s = pd.read_parquet(p, columns=["datetime"])["datetime"]
            except Exception:
                continue
            days.update(pd.DatetimeIndex(s).normalize())
    if not days:
        return 0
    idx = pd.DatetimeIndex(sorted(days)).strftime("%Y%m%d")
    table = pd.DataFrame({"trade_date": idx})
    # per-market calendar (preferred by the dataset); the root table is the fallback
    # read by the eval scripts, written only if it does not exist yet
    table.to_csv(out_market_dir / "trade_dates.csv", index=False, encoding="utf-8-sig")
    if not out_path.is_file():
        table.to_csv(out_path, index=False, encoding="utf-8-sig")
    return len(idx)


def main(argv=None) -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="Build instruments.json / trade_dates.csv / stats.json for a data tree")
    ap.add_argument("--data-root", type=Path, default=ROOT / "data",
                    help="data root containing <market>/<timescale>/<code>.parquet")
    ap.add_argument("--market", default="ashare", help=f"market key ({sorted(MARKET_IDS)})")
    ap.add_argument("--sectors", type=Path, default=None,
                    help="optional JSON {code: sector} used when building instruments.json")
    ap.add_argument("--train-end", default="2025-12-31",
                    help="fit normalisation stats on rows up to this date (inclusive)")
    ap.add_argument("--vol-halflife-days", type=float, default=5.0,
                    help="volume-EMA half-life in trading days for stats fitting")
    ap.add_argument("--skip-stats", action="store_true", help="do not build stats.json")
    args = ap.parse_args(argv)

    if args.market not in MARKET_IDS:
        raise SystemExit(f"unknown market {args.market!r}; choose from {sorted(MARKET_IDS)}")
    out = args.data_root
    out_market_dir = out / args.market
    if not out_market_dir.is_dir():
        raise SystemExit(f"{out_market_dir} not found; expected <data-root>/<market>/<timescale>/<code>.parquet")

    # 1. instruments.json
    sectors = None
    if args.sectors is not None:
        sectors = json.loads(Path(args.sectors).read_text(encoding="utf-8"))
    instruments = build_instruments(out_market_dir, out / "instruments.json", sectors)
    print(f"instruments.json: {len(instruments)} instruments")

    # 2. trade_dates.csv
    n_days = build_trade_dates(out_market_dir, out / "trade_dates.csv", args.market)
    print(f"trade_dates.csv: {n_days} trading days")

    # 3. stats.json
    if not args.skip_stats:
        stats = fit_stats(out, args.train_end, half_life_days=args.vol_halflife_days)
        save_stats(stats, out / "stats.json")
        print(f"stats.json: {len(stats)} buckets fitted on data <= {args.train_end}")

    print(f"done. data root: {out}")


if __name__ == "__main__":
    main()
