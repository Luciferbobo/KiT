#!/usr/bin/env python
"""Build the metadata of an existing KiT data tree.

Given ``<out>/<market>/<timescale>/<code>.parquet``, writes::

    <out>/instruments.json
    <out>/stats.json
    <out>/trade_dates.csv

Steps
-----
1. ``instruments.json``: one entry per instrument with ``sector`` and a
   1-based ``vocab_index`` (0 is reserved for [UNK]).
2. ``trade_dates.csv``: unique ``YYYYMMDD`` from the 1d bars.
3. ``stats.json``: per ``<market>|<timescale>|<feature>`` robust MAD scales
   fitted on rows up to ``--train-end``.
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
    """Write ``instruments.json``."""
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

    daily_dir = out_market_dir / "1d"
    out = {}
    for code in codes:
        entry = dict(existing.get(code, {}))
        if not entry.get("vocab_index"):
            while next_vocab in used:
                next_vocab += 1
            entry["vocab_index"] = next_vocab
            used.add(next_vocab)
            next_vocab += 1
        entry.setdefault("name", code)
        entry.setdefault("market", code.split(".")[-1] if "." in code else out_market_dir.name)
        entry.setdefault("sector", int(sectors.get(code, 0)) if sectors else 0)
        p = daily_dir / f"{code}.parquet"
        if p.is_file() and "list_date" not in entry:
            try:
                ts = pd.read_parquet(p, columns=["datetime"])["datetime"]
                if len(ts):
                    entry["list_date"] = str(pd.Timestamp(ts.iloc[0]).date())
            except Exception:
                pass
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
    pd.DataFrame({"date": idx}).to_csv(out_path, index=False, encoding="utf-8-sig")
    return len(idx)


def main(argv=None) -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="Build the KiT data tree and metadata")
    ap.add_argument("--out", type=Path, default=ROOT / "data", help="output data root")
    ap.add_argument("--market", default="ashare", help=f"market key ({sorted(MARKET_IDS)})")
    ap.add_argument("--sectors", type=Path, default=None,
                    help="optional JSON {code: sector} used when building instruments.json")
    ap.add_argument("--train-end", default="2023-12-31",
                    help="fit normalisation stats on rows up to this date (inclusive)")
    ap.add_argument("--vol-halflife-days", type=float, default=5.0,
                    help="volume-EMA half-life in trading days for stats fitting")
    ap.add_argument("--skip-stats", action="store_true", help="do not build stats.json")
    args = ap.parse_args(argv)

    if args.market not in MARKET_IDS:
        raise SystemExit(f"unknown market {args.market!r}; choose from {sorted(MARKET_IDS)}")
    out = args.out
    out_market_dir = out / args.market
    out_market_dir.mkdir(parents=True, exist_ok=True)

    # 2. instruments.json
    sectors = None
    if args.sectors is not None:
        sectors = json.loads(Path(args.sectors).read_text(encoding="utf-8"))
    instruments = build_instruments(out_market_dir, out / "instruments.json", sectors)
    print(f"instruments.json: {len(instruments)} instruments")

    # 3. trade_dates.csv
    n_days = build_trade_dates(out_market_dir, out / "trade_dates.csv", args.market)
    print(f"trade_dates.csv: {n_days} trading days")

    # 4. stats.json
    if not args.skip_stats:
        stats = fit_stats(out, args.train_end, half_life_days=args.vol_halflife_days)
        save_stats(stats, out / "stats.json")
        print(f"stats.json: {len(stats)} buckets fitted on data <= {args.train_end}")

    print(f"done. data root: {out}")


if __name__ == "__main__":
    main()
