"""Multi-timescale aggregation of A-share 1m candlesticks (1m/5m/15m/30m/1h/2h/1d).

Source data layout:
- <src_root>/<ts_code>.parquet: columns trade_time (datetime64[ns], naive),
  open/high/low/close (float32, unadjusted), vol (float64, shares),
  amount (float64), adj_factor (float32, constant within a day),
  pre_close_adj (may be NaN on the first day).
- Always 241 bars per trading day: morning 121 (the special 09:30 call-auction
  bar + 09:31..11:30), afternoon 120 (13:01..15:00); a suspended day has no rows.
- Row order of <src_root>/_meta/stocks.csv is the vocab order (1-based).

Aggregation rules:
- Group by "position within the day": after sorting each day, bar[0] (the
  call-auction bar) is merged into the first aggregation window of the day;
  morning segment = bar[0..120] (121 bars), afternoon segment = bar[121..240]
  (120 bars); AM and PM are grouped independently (except 1d: one window per
  day, 241 bars, spanning the lunch break).
- Label = date of the day + session close-minute grid (aligned exactly with
  the close-time convention of calendar.gen_calendar), datetime64[ns] naive.
- OHLCV: open = first bar's open, high = max, low = min, close = last bar's
  close, volume = sum(vol).
- Adjustment: adjust=True (default, back-adjusted) multiplies O/H/L/C row by
  row by the day's adj_factor before aggregating (constant within a day, so
  multiplying before or after is equivalent); volume is not adjusted.
  adjust=False keeps unadjusted prices (for validation against an API that
  returns unadjusted prices).
- Irregular days (!= 241 bars): grouped by actual position and aggregated, with
  a warning (counts summarized per file); days whose trade_time has
  duplicates or is out of order are skipped with a warning.

Call-auction (09:30 bar) handling per timescale (all timescales keep the
auction data by merging it into the first window of the day; no timescale
creates a separate auction bar or drops auction volume):
- Rationale: the source 09:30 bar = call auction + first-minute trades; the
  tushare convention (verified to match) merges the auction into the first
  bar; the closing auction is naturally inside the 15:00 source bar and thus
  the last window.
- 1m: the auction bar and the 09:31 bar are merged into the first bar (240
  bars/day, aligned with the calendar grid, no volume lost);
- 5m/15m/30m/1h/2h: the auction is merged into the first AM window (first
  window has step+1 bars);
- 1d: one window of 241 bars per day; open = the auction bar's open (the
  official daily open), close = the 15:00 bar's close, H/L = full-day extremes,
  volume = full-day sum (including the auction).

Note: this module keeps its own AGG_MINUTES constant and does not import the
TIMESCALE registry from calendar.py (that registry is still evolving).
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import time
import warnings
from multiprocessing import get_context
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Own constants (do not replace with imports from calendar.TIMESCALE_*); "1d" = one window per day
AGG_MINUTES: Dict[str, int] = {
    "1m": 1, "5m": 5, "15m": 15, "30m": 30, "1h": 60, "2h": 120, "1d": 1440,
}

# A-share sessions (local minutes): 9:30-11:30 / 13:00-15:00 (consistent with calendar.SESSION_TEMPLATES["ashare"])
_AM_OPEN, _AM_CLOSE = 570, 690
_PM_OPEN, _PM_CLOSE = 780, 900
BARS_PER_DAY_1M = 241  # 121 (AM, including the call-auction bar) + 120 (PM)
_AM_BARS = 121

OUTPUT_COLUMNS = ["datetime", "open", "high", "low", "close", "volume"]


def day_windows(timescale: str) -> List[Tuple[int, int, int]]:
    """Window split of one timescale within a standard 241-bar trading day.

    Returns [(start, end, label_minute)], where start/end are 0-based
    half-open intra-day position indices and label_minute is the intra-day
    minute of the close time.

    General rule (1m..2h): the first AM window additionally absorbs bar[0] (the
    call-auction bar), i.e. step+1 bars, the others step bars; each PM window
    has step bars. 1d is special: one window per day (241 bars, spanning the
    lunch break).
    """
    if timescale not in AGG_MINUTES:
        raise ValueError(f"unknown timescale: {timescale} (choose from {sorted(AGG_MINUTES)})")
    if timescale == "1d":
        return [(0, BARS_PER_DAY_1M, _PM_CLOSE)]
    step = AGG_MINUTES[timescale]
    wins: List[Tuple[int, int, int]] = []
    n_am = (_AM_CLOSE - _AM_OPEN) // step  # 120/step
    for k in range(n_am):  # AM: first window [0, step+1), the rest follow
        s = 0 if k == 0 else k * step + 1
        wins.append((s, (k + 1) * step + 1, _AM_OPEN + (k + 1) * step))
    n_pm = (_PM_CLOSE - _PM_OPEN) // step  # 120/step
    for k in range(n_pm):
        wins.append((_AM_BARS + k * step, _AM_BARS + (k + 1) * step,
                     _PM_OPEN + (k + 1) * step))
    return wins


def bars_per_day_agg(timescale: str) -> int:
    """Number of bars this timescale produces per standard trading day (1m=240, 5m=48, ..., 1d=1)."""
    return len(day_windows(timescale))


def _empty_output() -> pd.DataFrame:
    return pd.DataFrame({
        "datetime": pd.Series([], dtype="datetime64[ns]"),
        **{c: pd.Series([], dtype=np.float64) for c in OUTPUT_COLUMNS[1:]},
    })


def aggregate_1m_df(df: pd.DataFrame, timescale: str, adjust: bool = True) -> pd.DataFrame:
    """Aggregate the 1m DataFrame of a single stock to the given timescale.

    Args:
        df: source 1m data (columns trade_time/open/high/low/close/vol/adj_factor;
            unsorted input is allowed, it is sorted by trade_time internally).
        timescale: one of AGG_MINUTES.
        adjust: True = back-adjusted (O/H/L/C x the day's adj_factor); False =
            keep unadjusted (same convention as the Tushare stk_mins API, for
            validation).

    Returns:
        Columns exactly [datetime, open, high, low, close, volume]; prices and
        volume are float64; datetime = date of the day + close-minute grid
        (naive ns).
    """
    wins = day_windows(timescale)
    if len(df) == 0:
        return _empty_output()

    df = df.sort_values("trade_time", kind="mergesort").reset_index(drop=True)
    ts = df["trade_time"].to_numpy().astype("datetime64[ns]")
    o = df["open"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    lo = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    v = df["vol"].to_numpy(dtype=np.float64)
    if adjust:
        adj = df["adj_factor"].to_numpy(dtype=np.float64)
        o = o * adj
        h = h * adj
        lo = lo * adj
        c = c * adj

    days = ts.astype("datetime64[D]")
    uniq_days, day_starts, day_counts = np.unique(days, return_index=True, return_counts=True)
    n_days = len(uniq_days)

    if adjust:
        # Defensive: per the source layout adj_factor must be constant within a day
        # (multiply-then-aggregate equals aggregate-then-multiply only under this
        # assumption). Check uniqueness per day in vectorized form; if any day is
        # non-constant, warn once (with the count of offending days) and aggregate
        # as usual (each row is multiplied by its own adj, so the result is still deterministic).
        chg = np.zeros(len(ts), dtype=np.int64)
        chg[1:] = (adj[1:] != adj[:-1]) & (days[1:] == days[:-1])
        n_bad_adj = int((np.add.reduceat(chg, day_starts) > 0).sum())
        if n_bad_adj:
            warnings.warn(
                f"aggregate_1m_df[{timescale}]: adj_factor is not constant within the day on {n_bad_adj} days"
                " (violates the source layout; the adjustment may be biased), aggregating anyway",
                stacklevel=2)

    # Defensive check: strictly increasing within a day with no duplicates (after sorting, equivalent to no duplicate timestamps) -> offending days are skipped
    dup = np.zeros(len(ts), dtype=bool)
    dup[1:] = ts[1:] == ts[:-1]
    day_dup = np.add.reduceat(dup.astype(np.int64), day_starts) > 0

    full = (day_counts == BARS_PER_DAY_1M) & ~day_dup
    n_irregular = int((~full & ~day_dup).sum())
    n_skipped = int(day_dup.sum())
    if n_skipped:
        logger.warning("aggregate_1m_df[%s]: %d days have duplicate trade_time, skipping these days", timescale, n_skipped)
    if n_irregular:
        logger.warning("aggregate_1m_df[%s]: %d days have bar count != %d, aggregating by actual position", timescale, n_irregular, BARS_PER_DAY_1M)

    minutes_ns = np.array([w[2] for w in wins], dtype="timedelta64[m]").astype("timedelta64[ns]")
    out_dt: List[np.ndarray] = []
    out_ohlcv: List[np.ndarray] = []  # each item is [n, 5] = o/h/l/c/v

    # ---- Fast path: standard 241-bar days, vectorized as a (D, 241) matrix ----
    if full.any():
        starts_f = day_starts[full]
        idx = starts_f[:, None] + np.arange(BARS_PER_DAY_1M)[None, :]  # [D,241]
        om, hm, lm, cm, vm = o[idx], h[idx], lo[idx], c[idx], v[idx]
        nw = len(wins)
        d_f = len(starts_f)
        block = np.empty((d_f, nw, 5), dtype=np.float64)
        for j, (s, e, _) in enumerate(wins):
            block[:, j, 0] = om[:, s]
            block[:, j, 1] = hm[:, s:e].max(axis=1)
            block[:, j, 2] = lm[:, s:e].min(axis=1)
            block[:, j, 3] = cm[:, e - 1]
            block[:, j, 4] = vm[:, s:e].sum(axis=1)
        day_ns = uniq_days[full].astype("datetime64[ns]")
        dt = (day_ns[:, None] + minutes_ns[None, :]).reshape(-1)
        out_dt.append(dt)
        out_ohlcv.append(block.reshape(-1, 5))

    # ---- Slow path: irregular days grouped by actual position (windows clipped to the actual bar count) ----
    for k in np.nonzero(~full & ~day_dup)[0]:
        s0, n = int(day_starts[k]), int(day_counts[k])
        rows_dt: List[np.datetime64] = []
        rows: List[List[float]] = []
        day_ns = uniq_days[k].astype("datetime64[ns]")
        for (s, e, m) in wins:
            s_c, e_c = min(s, n), min(e, n)
            if s_c >= e_c:
                continue
            a, b = s0 + s_c, s0 + e_c
            rows_dt.append(day_ns + np.timedelta64(m, "m"))
            rows.append([o[a], h[a:b].max(), lo[a:b].min(), c[b - 1], v[a:b].sum()])
        if rows:
            out_dt.append(np.array(rows_dt, dtype="datetime64[ns]"))
            out_ohlcv.append(np.array(rows, dtype=np.float64))

    if not out_dt:
        return _empty_output()
    dt_all = np.concatenate(out_dt)
    val_all = np.concatenate(out_ohlcv, axis=0)
    order = np.argsort(dt_all, kind="mergesort")  # restore time order after concatenating the fast/slow paths
    dt_all, val_all = dt_all[order], val_all[order]
    return pd.DataFrame({
        "datetime": dt_all,
        "open": val_all[:, 0],
        "high": val_all[:, 1],
        "low": val_all[:, 2],
        "close": val_all[:, 3],
        "volume": val_all[:, 4],
    })


# ---------------------------------------------------------------------------
# Batch aggregation of the data tree
# ---------------------------------------------------------------------------
def load_stock_vocab(src_root: str) -> Dict[str, int]:
    """Read _meta/stocks.csv and return {ts_code: vocab_index} (1-based row order; the order must not change)."""
    csv_path = Path(src_root) / "_meta" / "stocks.csv"
    meta = pd.read_csv(csv_path, encoding="utf-8-sig")  # first column carries a BOM
    return {str(code): i + 1 for i, code in enumerate(meta["code"])}


def _dst_path(dst_root: str, market: str, timescale: str, ts_code: str) -> Path:
    return Path(dst_root) / market / timescale / f"{ts_code}.parquet"


def _process_instrument(args: Tuple[str, str, str, Tuple[str, ...], bool, str]) -> Dict[str, object]:
    """Worker: process all timescales of one stock (read the source file once and compute several timescales, amortizing IO)."""
    ts_code, src_root, dst_root, timescales, force, market = args
    res: Dict[str, object] = {"ts_code": ts_code, "written": 0, "skipped": 0, "failed": 0, "errors": []}
    todo = [t for t in timescales
            if force or not _dst_path(dst_root, market, t, ts_code).exists()]
    res["skipped"] = len(timescales) - len(todo)
    if not todo:
        return res
    try:
        df = pd.read_parquet(Path(src_root) / f"{ts_code}.parquet")
    except Exception as e:  # source file unreadable -> all pending timescales of this stock count as failed
        res["failed"] = len(todo)
        res["errors"].append(f"read: {e}")
        return res
    for t in todo:
        try:
            out = aggregate_1m_df(df, t, adjust=True)
            dst = _dst_path(dst_root, market, t, ts_code)
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_suffix(".parquet.tmp")
            out.to_parquet(tmp, index=False)
            os.replace(tmp, dst)  # atomic write, so a resumed run never sees partial files
            res["written"] = int(res["written"]) + 1
        except Exception as e:
            res["failed"] = int(res["failed"]) + 1
            res["errors"].append(f"{t}: {e}")
    return res


def aggregate_tree(
    src_root: str,
    dst_root: str,
    timescales: Sequence[str] = ("1m", "5m", "15m", "30m", "1h", "2h", "1d"),
    instruments: Sequence[str] | None = None,
    workers: int = 8,
    force: bool = False,
    market: str = "ashare",
) -> dict:
    """Aggregate the source tree into a training data tree (the train.py data-preparation hook calls this signature).

    Outputs <dst_root>/<market>/<timescale>/<ts_code>.parquet + instruments.json
    (vocab_index = 1-based row order of stocks.csv) + a copy of trade_dates.csv.
    Resumable: an existing target file is skipped unless force is set, at the
    granularity of (inst, timescale).

    With instruments=None, the intersection of stocks.csv and the parquet files
    that actually exist under src_root is used: missing files are not
    reported as failures one by one, but summarized in one warning line and
    counted in summary["missing"] (reduces noise for mini/subset sources);
    explicitly passed instruments are still strictly validated.

    Returns {"instruments": n, "written": k, "skipped": s, "failed": f,
          "missing": m, "tmp_cleaned": t, "timescales": [...], "dst_root": ...}
    """
    timescales = tuple(timescales)
    for t in timescales:
        if t not in AGG_MINUTES:
            raise ValueError(f"unknown timescale: {t}")
    vocab = load_stock_vocab(src_root)
    missing: List[str] = []
    if instruments is None:
        # all of stocks.csv intersected with the parquet files that exist in the source dir (missing ones summarized in one line, not failed one by one)
        present: List[str] = []
        for c in vocab:
            (present if (Path(src_root) / f"{c}.parquet").is_file()
             else missing).append(c)
        if missing:
            logger.warning(
                "aggregate_tree: %d stocks in stocks.csv have no source parquet under %s, skipping"
                " (examples: %s)", len(missing), src_root, missing[:5])
        instruments = present
    else:
        unknown = [i for i in instruments if i not in vocab]
        if unknown:
            raise ValueError(f"instruments not in stocks.csv: {unknown[:5]}...")
        instruments = list(instruments)

    dst = Path(dst_root)
    dst.mkdir(parents=True, exist_ok=True)
    # Clean up orphan .parquet.tmp files left by an interrupted run (a worker
    # killed before os.replace leaves a partial file that wastes disk and gets in
    # the way of debugging); failures only warn and do not block
    tmp_cleaned = 0
    for tmp in dst.rglob("*.parquet.tmp"):
        try:
            tmp.unlink()
            tmp_cleaned += 1
        except OSError as e:
            logger.warning("aggregate_tree: failed to remove orphan temp file %s: %s", tmp, e)
    if tmp_cleaned:
        logger.warning("aggregate_tree: removed %d orphan .parquet.tmp files", tmp_cleaned)
    # instruments.json: vocab_index is strictly the row order of the full stocks.csv (1-based), independent of the subset
    inst_meta = {c: {"market": market, "sector": 0, "vocab_index": vocab[c]} for c in instruments}
    with open(dst / "instruments.json", "w", encoding="utf-8") as f:
        json.dump(inst_meta, f, indent=2, ensure_ascii=False)
    td_src = Path(src_root) / "_meta" / "trade_dates.csv"
    if td_src.exists():
        shutil.copyfile(td_src, dst / "trade_dates.csv")

    tasks = [(c, str(src_root), str(dst_root), timescales, force, market) for c in instruments]
    written = skipped = failed = 0
    t0 = time.time()
    done = 0

    def _consume(res: Dict[str, object]) -> None:
        nonlocal written, skipped, failed, done
        written += int(res["written"])
        skipped += int(res["skipped"])
        failed += int(res["failed"])
        for e in res["errors"]:  # type: ignore[union-attr]
            logger.warning("aggregate_tree %s failed: %s", res["ts_code"], e)
        done += 1
        if done % 100 == 0 or done == len(tasks):
            rate = done / max(time.time() - t0, 1e-9)
            print(f"[aggregate_tree] {done}/{len(tasks)} stocks | {rate:.1f} stocks/s | "
                  f"written={written} skipped={skipped} failed={failed}", flush=True)

    if workers <= 1:
        for a in tasks:
            _consume(_process_instrument(a))
    else:
        ctx = get_context("spawn")  # spawn is safe (avoids fork copying parent-process state)
        with ctx.Pool(processes=workers) as pool:
            for res in pool.imap_unordered(_process_instrument, tasks, chunksize=1):
                _consume(res)

    return {
        "instruments": len(instruments),
        "written": written,
        "skipped": skipped,
        "failed": failed,
        "missing": len(missing),
        "tmp_cleaned": tmp_cleaned,
        "timescales": list(timescales),
        "dst_root": str(dst_root),
    }
