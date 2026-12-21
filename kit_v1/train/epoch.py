"""Epoch-based training budget: convert "N epochs" into train.total_steps.

Training windows are sampled online (there is no materialized sample table),
so one epoch is defined by convention as the number of distinct training
windows in the data tree:

    windows per series = max(0, n_train_bars - L + 1)      (L = Lc + Lh)

For timescales with stride > 1 the start grid is counted instead:
(n_starts - 1) // stride + 1. The number of training bars is estimated from
the parquet footer (row count, first/last timestamp) times the fraction of
trading days that fall on or before data.train_end, using the per-market
trading calendar (<root>/<market>/trade_dates.csv, falling back to the root
table, then to weekdays only).

When data.timescales is set, only those timescale directories are counted,
matching the Dataset filter. The result is a pure function of the files and
the config, so every rank computes the same total_steps independently.
"""
from __future__ import annotations

import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


def trading_days_between(days: Optional[np.ndarray], d0: np.datetime64,
                         d1: np.datetime64) -> int:
    """Trading days in the closed interval [d0, d1]; days=None -> weekdays only."""
    if d1 < d0:
        return 0
    if days is None:
        return int(np.busday_count(d0, d1 + np.timedelta64(1, "D")))
    lo = int(np.searchsorted(days, d0, side="left"))
    hi = int(np.searchsorted(days, d1, side="right"))
    return hi - lo


def estimate_epoch_steps(data_root, dcfg, global_batch: int
                         ) -> Tuple[int, float, Dict[str, float]]:
    """Return (steps_per_epoch, windows_per_epoch, windows_per_timescale).

    dcfg is a kit_v1.config.DataConfig (uses window_for / stride_for /
    train_end / timescales_list).
    """
    import pandas as pd
    import pyarrow.parquet as pq

    from kit_v1.data.calendar import load_market_trading_days

    data_root = Path(data_root)
    with open(data_root / "instruments.json", encoding="utf-8") as f:
        registered = set(json.load(f))

    td_cache: Dict[str, Optional[np.ndarray]] = {}

    def _td_of(market: str):
        if market not in td_cache:
            td_cache[market] = load_market_trading_days(data_root, market)
        return td_cache[market]

    cutoff = np.datetime64(pd.Timestamp(dcfg.train_end).date())

    allow = dcfg.timescales_list()    # None = no filter, scan every timescale
    tasks: List[tuple] = []           # (path, timescale, market), same scan as Dataset
    for market_dir in sorted(p for p in data_root.iterdir() if p.is_dir()):
        for ts_dir in sorted(p for p in market_dir.iterdir() if p.is_dir()):
            if allow is not None and ts_dir.name not in allow:
                continue
            for f in sorted(ts_dir.glob("*.parquet")):
                if f.stem in registered:
                    tasks.append((f, ts_dir.name, market_dir.name))
    if not tasks:
        raise RuntimeError(
            f"epoch estimate found no parquet files (data_root={data_root}"
            + (f", data.timescales={dcfg.timescales!r}" if allow is not None else "")
            + "); check that the timescale names and instruments.json match the data tree.")
    scales = {ts for _, ts, _ in tasks}
    L_of = {ts: sum(dcfg.window_for(ts)) for ts in scales}       # L = Lc + Lh
    stride_of = {ts: dcfg.stride_for(ts) for ts in scales}

    def _span(path: Path):
        """Parquet footer -> (rows, first bar time, last bar time) without reading data pages."""
        md = pq.ParquetFile(path).metadata
        n = md.num_rows
        if n <= 0:
            return 0, None, None

        def stat(rg: int, want_max: bool):
            g = md.row_group(rg)
            for j in range(g.num_columns):
                c = g.column(j)
                if c.path_in_schema == "datetime":
                    s = c.statistics
                    if s is not None and s.has_min_max:
                        return s.max if want_max else s.min
            return None

        tmin = stat(0, False)
        tmax = stat(md.num_row_groups - 1, True)
        if tmin is None or tmax is None:   # footer without statistics: read the column
            s = pd.read_parquet(path, columns=["datetime"])["datetime"]
            tmin, tmax = s.iloc[0], s.iloc[-1]
        return n, pd.Timestamp(tmin), pd.Timestamp(tmax)

    def _windows(item) -> tuple:
        path, ts, market = item
        n, tmin, tmax = _span(path)
        if n <= 0:
            return ts, 0.0
        trading_days = _td_of(market)
        d0 = np.datetime64(tmin.date())
        d1 = np.datetime64(tmax.date())
        total_d = trading_days_between(trading_days, d0, d1)
        train_d = trading_days_between(trading_days, d0, min(d1, cutoff))
        if total_d <= 0 or train_d <= 0:
            return ts, 0.0
        n_starts = n * (train_d / total_d) - L_of[ts] + 1   # usable start points
        if n_starts <= 0:
            return ts, 0.0
        st = stride_of[ts]
        return ts, ((n_starts - 1) / st + 1) if st > 1 else n_starts

    per_scale: Dict[str, float] = {}
    with ThreadPoolExecutor(max_workers=16) as pool:
        for ts, w in pool.map(_windows, tasks):
            per_scale[ts] = per_scale.get(ts, 0.0) + w
    total = float(sum(per_scale.values()))
    if total <= 0:
        raise RuntimeError(
            f"epoch estimate found 0 training windows (data_root={data_root}); "
            "check data.train_end and the data tree, or pass "
            "--set train.total_steps=N to give the step budget explicitly.")
    steps = max(1, math.ceil(total / max(1, int(global_batch))))
    return steps, total, per_scale
