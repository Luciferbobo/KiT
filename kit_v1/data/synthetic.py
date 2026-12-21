"""Synthetic data tree generation (for end-to-end tests and tiny training runs).

Same layout and fields as real data:
    <out_dir>/<market>/<timescale>/<instrument_id>.parquet
    columns [datetime(tz-naive), open, high, low, close, volume] (float64, back-adjusted price semantics)
    <out_dir>/instruments.json: {instrument_id: {"market", "sector", "vocab_index"}}

Price process: GBM log price + AR(1) log volatility (volatility clustering) +
overnight gap (extra noise on the first bar of each day) + intraday U-shaped
volume + occasional long gaps (simulated suspensions: timestamps are deleted,
not filled). Timestamps follow the "bar close time" grid convention of
calendar.py (weekends skipped, holidays ignored). Output is fully deterministic
for a given seed (each instrument derives an independent RNG from
[seed, bucket index, instrument index]).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from kit_v1.data.calendar import _daily_grid_minutes, gen_calendar


def _build_grid(
    market: str,
    timescale: str,
    start: Union[str, pd.Timestamp],
    end: Union[str, pd.Timestamp],
) -> pd.DatetimeIndex:
    """Build the grid of all bar-close timestamps within the [start, end] date span (Saturdays and Sundays skipped)."""
    day = pd.Timestamp(start).normalize()
    last_day = pd.Timestamp(end).normalize()
    grid_minutes = _daily_grid_minutes(market, timescale)
    out: List[pd.Timestamp] = []
    while day <= last_day:
        if day.dayofweek < 5:  # ignore holidays (simplifying assumption, consistent with gen_future_timestamps)
            out.extend(day + pd.Timedelta(minutes=m) for m in grid_minutes)
        day += pd.Timedelta(days=1)
    return pd.DatetimeIndex(out)


def _simulate_ohlcv(
    rng: np.random.Generator,
    ts_index: pd.DatetimeIndex,
    market: str,
    timescale: str,
) -> pd.DataFrame:
    """Simulate a single instrument: GBM + AR(1) log-vol + overnight gap + intraday U-shaped volume.

    Guarantees H >= max(O,C) >= min(O,C) >= L > 0 and V >= 0.
    """
    n = len(ts_index)
    # --- AR(1) log volatility (volatility clustering): lv_t = mu + phi*(lv_{t-1}-mu) + eta*eps
    base_sigma = 0.015 if timescale == "1d" else 0.006  # baseline volatility per bar
    mu_lv = np.log(base_sigma)
    phi, eta = 0.98, 0.10
    lv = np.empty(n, dtype=np.float64)
    lv[0] = mu_lv
    eps = rng.standard_normal(n)
    for t in range(1, n):
        lv[t] = mu_lv + phi * (lv[t - 1] - mu_lv) + eta * eps[t]
    sigma = np.exp(lv)

    # --- overnight marker: first bar of a calendar day different from the previous bar (every bar at the 1d scale)
    dates = ts_index.normalize()
    is_day_first = np.ones(n, dtype=bool)
    is_day_first[1:] = dates[1:] != dates[:-1]

    # --- log returns of each component
    gap_sigma = np.where(is_day_first, 1.5 * sigma, 0.05 * sigma)  # extra overnight-gap noise
    r_gap = gap_sigma * rng.standard_normal(n)
    r_body = sigma * rng.standard_normal(n)
    r_up = np.abs(0.6 * sigma * rng.standard_normal(n))   # >= 0
    r_dn = np.abs(0.6 * sigma * rng.standard_normal(n))   # >= 0

    # --- chain the prices back (back-adjusted price semantics, always positive)
    price0 = float(rng.uniform(5.0, 200.0))
    o = np.empty(n)
    h = np.empty(n)
    l = np.empty(n)
    c = np.empty(n)
    c_prev = price0
    for t in range(n):
        o[t] = c_prev * np.exp(r_gap[t])
        c[t] = o[t] * np.exp(r_body[t])
        h[t] = max(o[t], c[t]) * np.exp(r_up[t])
        l[t] = min(o[t], c[t]) * np.exp(-r_dn[t])
        c_prev = c[t]

    # --- intraday U-shaped volume: heavier near open/close (driven by relative position in sess; at 1d the position is always 0.5 => factor 1)
    sess = gen_calendar(ts_index, market, timescale)["sess"].astype(np.float64)  # [N,2]
    pos = sess[:, 0]  # bars_since_open / bars_per_session, in [0,1)
    ushape = 1.0 + 1.0 * 4.0 * (pos - 0.5) ** 2
    base_volume = float(rng.uniform(1e5, 1e7))
    vol = base_volume * ushape * np.exp(0.6 * rng.standard_normal(n))
    vol = np.maximum(vol, 0.0)  # V >= 0 (log-normal is already positive; belt and braces)

    return pd.DataFrame(
        {
            "datetime": ts_index.to_numpy(),  # tz-naive datetime64[ns]
            "open": o,
            "high": h,
            "low": l,
            "close": c,
            "volume": vol,
        }
    )


def _suspension_mask(rng: np.random.Generator, n: int, prob: float) -> np.ndarray:
    """Occasional long gaps (simulated suspensions): each bar triggers with probability prob, deleting 5-40 consecutive bars.

    Timestamps are deleted directly (not filled), so the first bar after resumption
    sits far beyond the normally expected interval from the previous bar, and
    calendar.detect_events flags it as event 1. The first bar is never deleted.
    """
    keep = np.ones(n, dtype=bool)
    t = 1
    while t < n:
        if rng.random() < prob:
            dur = int(rng.integers(5, 41))  # 5-40 consecutive bars missing
            keep[t : t + dur] = False
            t += dur
        else:
            t += 1
    return keep


def generate_synthetic_tree(
    out_dir: Union[str, Path],
    seed: int,
    n_instruments_per_bucket: int = 2,
    buckets: Sequence[Tuple[str, str]] = (("ashare", "1d"), ("ashare", "1h")),
    n_bars: int = 2500,
    start: Union[str, pd.Timestamp] = "2021-01-04",
    end: Union[str, pd.Timestamp] = "2024-12-31",
    suspension_prob: float = 0.002,
) -> Dict[str, Dict[str, int]]:
    """Generate a synthetic data tree + instruments.json and return the instruments metadata dict.

    - Timestamps cover start (default 2021-01-04) through end (default
      2024-12-31), spanning train_end=2023-12-31 so that the train/val/test
      segments all contain data.
    - n_bars is a soft target: the date span takes priority. The grid is fully
      derived from [start, end]; if the span requires more bars than n_bars
      (e.g. about 4100 for ashare/1h), the span wins. For smaller tests that
      need fewer bars, shorten start/end directly.
    - sector is drawn at random from 1..63 (slot 0 is reserved for [UNK]);
      vocab_index is assigned sequentially from 1.
    - Fully deterministic for a given seed.
    """
    out = Path(out_dir)
    instruments: Dict[str, Dict[str, int]] = {}
    vocab_index = 1  # starts at 1 (slot 0 is reserved for [UNK])
    for b_idx, (market, timescale) in enumerate(buckets):
        ts_dir = out / market / timescale
        os.makedirs(ts_dir, exist_ok=True)
        # n_bars is a soft target: the date span takes priority; the grid is fully derived from [start, end] (see docstring)
        full_grid = _build_grid(market, timescale, start, end)
        for i_idx in range(n_instruments_per_bucket):
            # independent RNG per instrument: independent of generation order, fully deterministic for a given seed
            rng = np.random.default_rng([int(seed), b_idx, i_idx])
            keep = _suspension_mask(rng, len(full_grid), suspension_prob)
            df = _simulate_ohlcv(rng, full_grid, market, timescale)
            df = df.loc[keep].reset_index(drop=True)  # suspension segments are deleted, not filled
            inst_id = f"SYN_{market}_{timescale}_{i_idx:03d}"
            df.to_parquet(ts_dir / f"{inst_id}.parquet", index=False)
            instruments[inst_id] = {
                "market": market,
                "sector": int(rng.integers(1, 64)),  # 1..63
                "vocab_index": vocab_index,
            }
            vocab_index += 1
    with open(out / "instruments.json", "w", encoding="utf-8") as f:
        json.dump(instruments, f, indent=2, ensure_ascii=False)
    return instruments
