"""KlineWindowDataset: windowed-sampling Dataset.

Batch contract (per sample, L = Lc + Lh, **using the window of the sample's own timescale**):
    x         float32 [L, 5]   normalized + soft-clipped diffusion state (feature order FEATURE_NAMES)
    clock     float32 [L, 16]  wall-clock time Fourier features
    sess      float32 [L, 2]   relative position within the trading session
    dow       int64   [L]      day of week (0=Monday)
    event     int64   [L]      event labels (always 0 in the tgt segment)
    month     int64   [L]      month (0=January)
    yday      float32 [L, 8]   Fourier features of position within the year
    market/sector/inst/scale   int64 scalars (inst = vocab_index, scale = TIMESCALE_IDS)
    pad_mask  bool    [L]      True = valid bar; the leading padding from random truncation is False
    loss_mask bool    [Lh]     loss mask for the tgt segment (zero-volume filler bars are False)
    instrument_id str / start_ts int64 (epoch seconds) -- meta, stackable by the default collate

Per-timescale windows: each timescale can have its own (Lc, Lh, trunc_min) and start
stride. Because L varies with the timescale, the default collate requires **all samples in a
batch to share one timescale**; for that we introduce group_size (= micro_batch), which binds
group_size consecutive sample indices to one timescale group (group_id = index // group_size).
The timescale is drawn first by bucket weight (the timescale marginal of the temperature
sampling), then a series within it by conditional weight; the product equals the original weight, so the sampling marginal is unchanged.
"""

from __future__ import annotations

import json
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import (Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union)

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from kit_v1.data.calendar import (
    MARKET_IDS,
    TIMESCALE_IDS,
    bars_per_day,
    detect_events,
    gen_calendar,
    load_market_trading_days,
)
from kit_v1.data.features import FEATURE_NAMES, compute_features
from kit_v1.data.normalize import (
    DEFAULT_SOFT_CLIP_C,
    _end_of_day,
    normalize,
    stats_key,
)
from kit_v1.data.sampler import build_bucket_weights


@dataclass
class _SeriesCache:
    """Preprocessed cache of a single series (lazily loaded, bounded LRU; see cache_max_inst)."""

    x: np.ndarray          # [N,5] float32 normalized + soft-clipped
    clock: np.ndarray      # [N,16] float32
    sess: np.ndarray       # [N,2] float32
    dow: np.ndarray        # [N] int64
    month: np.ndarray      # [N] int64 (0=January)
    yday: np.ndarray       # [N,8] float32 (Fourier features of position within the year)
    event: np.ndarray      # [N] int64 (raw event labels of the whole series)
    ts_epoch: np.ndarray   # [N] int64 epoch seconds
    is_fill: np.ndarray    # [N] bool zero-volume filler bar (V==0 and H==L==O==C)
    lo: int                # index of the first bar inside this split's valid time range
    hi: int                # index one past the last bar inside this split's valid time range


@dataclass
class _SeriesIndex:
    """**Lightweight index** of a single series (built from the datetime column + parquet footer only; LRU cached).

    Basis of the slice-loading path (ema_warmup_halflives > 0): start validity,
    split boundaries, window timestamps and event detection all rely on it; no price columns needed.
    Memory = N x 8B (crypto 1m with 4.54M rows is only 36MB, vs 680MB for a full cache).

    ts_ns:  [N] int64 epoch ns
    rg_cum: [n_rg+1] int64 starting row number of each row group (read only the needed row groups)
    lo/hi:  row-index interval [lo, hi) inside this split's valid time range, same meaning as in _SeriesCache
    """

    ts_ns: np.ndarray
    rg_cum: np.ndarray
    lo: int
    hi: int


# Series key: (instrument_id, timescale). The same stock has one parquet under each
# timescale directory (e.g. an aggregated-output tree), and each is an independent series;
# the instrument identity (vocab_index) is shared across timescales, and the timescale
# enters the model as a separate condition (scale id).
_SeriesKey = Tuple[str, str]


def _mix64(x: int) -> int:
    """splitmix64 finalizer (deterministic integer hash; pure Python, independent of the numpy version)."""
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return x ^ (x >> 31)


def _feistel_perm(i: int, n: int, key: Tuple[int, ...]) -> int:
    """Deterministic pseudo-random permutation on [0, n) (balanced Feistel + cycle-walking).

    Core tool of traversal mode (temperature_tau=1.0): shuffles all windows every epoch
    **without materializing the permutation array** (O(1) memory, random access), preserving the
    "sample = pure function of (seed, index)" contract (the precondition for bit-exact resumption
    from a checkpoint). Uniformity is not cryptographic grade but is plenty for training shuffles.
    Cycle-walking from an in-domain point always terminates (a permutation cycle always contains an in-domain successor).
    """
    if n <= 1:
        return 0
    nbits = max(2, (n - 1).bit_length())
    nbits += nbits & 1                       # even bit count, half for left and half for right
    half = nbits // 2
    mask = (1 << half) - 1
    k0 = 0
    for k in key:
        k0 = _mix64(k0 ^ _mix64(int(k)))
    x = int(i)
    while True:
        left, right = x >> half, x & mask
        for r in range(4):
            left, right = right, left ^ (_mix64(k0 ^ (r << 56) ^ right) & mask)
        x = (left << half) | right
        if x < n:
            return x


@dataclass
class _Record:
    """Registry entry of a single series found by scanning the data tree (key = (instrument_id, timescale))."""

    instrument_id: str
    market: str
    timescale: str
    path: Path
    sector: int
    vocab_index: int


class KlineWindowDataset(Dataset):
    """Online random window sampling (each access draws a random instrument and start).

    Window validity:
    - The timestamps of the whole window [start, start+Lc+Lh) must lie entirely inside this split's date range.
      Windows are judged by timestamp, so a window straddling a split boundary is automatically excluded from
      both sides -- this convention implies an embargo (>= 1 maximum window span), so no extra gap is needed.
      Note: Lc/Lh are per timescale, so the number of contiguous bars needed differs by timescale; a
      coarse-timescale window spans a lot and may have no valid start at all within a short split (e.g. a
      half-year val). Such series are recorded in skipped_short (inspectable afterwards), and in
      timescale-group mode an error is raised directly instead of silently degrading, avoiding the
      evaluation bias of "a coarse-timescale bucket silently empty".
    - Windows whose tgt segment contains a long-gap event (event != 0) are rejected and resampled (a simplified
      whole-window exclusion: reject if any tgt bar has an abnormal gap to the previous bar); after 100 resamples
      for one instrument, skip it and move on to the next. When trade_dates.csv exists at the data-tree root, event detection uses the trading-day table
      (holidays are not misjudged as suspension gaps; with no table, only weekends are skipped).
    """

    _MAX_RESAMPLE_PER_INST = 100  # max start resamples for the same instrument

    def __init__(
        self,
        data_root: Union[str, Path],
        stats: Dict[str, float],
        Lc: int,
        Lh: int,
        split: str,
        train_end: Union[str, pd.Timestamp],
        val_start: Union[str, pd.Timestamp],
        val_end: Union[str, pd.Timestamp],
        test_start: Union[str, pd.Timestamp],
        trunc_prob: float = 0.3,
        trunc_min: int = 256,
        soft_clip_c: float = DEFAULT_SOFT_CLIP_C,
        half_life_days: float = 5.0,
        epoch_size: int = 1024,
        seed: int = 0,
        sampling_weights: Optional[Dict[Any, float]] = None,
        per_inst_cap: int = 0,
        tau: float = 0.5,
        cache_max_inst: int = 256,
        scale_windows: Optional[Mapping[str, Tuple[int, int, int]]] = None,
        stride: int = 0,
        scale_strides: Optional[Mapping[str, int]] = None,
        stride_jitter: float = 0.5,
        group_size: int = 0,
        group_round_robin: bool = False,
        timescales: Optional[Sequence[str]] = None,
        market_weights: Optional[Mapping[str, float]] = None,
        ema_warmup_halflives: float = 12.0,
    ) -> None:
        """Parameters (key contracts for the multi-timescale parts only):

        sampling_weights: external sampling weights; keys may be in two formats:
            - (instrument_id, timescale) tuple: exact to a single series (recommended; this is the
              format sampler.build_bucket_weights produces for series-key input);
            - bare instrument_id string: applies to all timescale series of that instrument.
        per_inst_cap: when weights are built automatically, the cap is per **series**
            (inst, timescale) (each timescale of the same stock is capped separately); the tau-temperature
            bucket = (market, timescale) semantics are unchanged, and "uniform over instruments" within a bucket
            generalizes naturally to "uniform over series".
        cache_max_inst: LRU capacity of the series cache, keyed by (inst, timescale).
        ema_warmup_halflives: when >0, use **slice loading** (features/normalization/
            calendar/events are computed only for the rows in
            [start - this value x volume-EMA half-life, start + L), not the whole series); when <=0, preprocess
            the whole series and slice it. See _window_arrays.

        Per-timescale windows / strides:
        Lc/Lh/trunc_min/stride: global defaults, used by timescales not
            overridden by scale_windows / scale_strides.
        scale_windows: {timescale: (Lc, Lh, trunc_min)}; trunc_min<=0 means use
            min(global trunc_min, that timescale's Lc). None/empty = the global Lc/Lh/trunc_min for every timescale.
        scale_strides: {timescale: stride}. stride <= 1 means an online random start (the preferred
            option; equivalent to the stride=1 sample pool); stride > 1 puts starts on the lo + k*stride grid
            with +/-round(stride*stride_jitter) jitter (the offline-materialization convention).
        group_size: when >0, enables "same timescale within a batch" grouping (should equal the downstream batch size):
            group_size consecutive indices share one timescale. **Must** be enabled when
            L differs across timescales, otherwise the default collate fails on mismatched shapes (__init__ blocks this directly).
        group_round_robin: timescale groups use deterministic round-robin (scale = timescale_table[group_id % n])
            instead of drawing by bucket weight. Not used for training (it would break the tau mix); enabling it
            for validation/evaluation guarantees **all buckets are covered** whenever the number of batches >= the
            number of timescales (required by the per-bucket dashboard).
        timescales: scan only these timescale directories (None = all); useful for single-timescale evaluation.
        """
        if split not in ("train", "val", "test"):
            raise ValueError(f"split must be train/val/test, got {split!r}")
        if not (0 < trunc_min <= Lc):
            raise ValueError("requires 0 < trunc_min <= Lc")
        self.data_root = Path(data_root)
        self.stats = dict(stats)
        self.Lc, self.Lh = int(Lc), int(Lh)
        self.split = split
        self.trunc_prob = float(trunc_prob)
        self.trunc_min = int(trunc_min)
        self.soft_clip_c = float(soft_clip_c)
        self.half_life_days = float(half_life_days)
        self.epoch_size = int(epoch_size)
        self.seed = int(seed)
        self.per_inst_cap = int(per_inst_cap)
        self.tau = float(tau)
        # -- per-timescale windows / strides --
        self.scale_windows: Dict[str, Tuple[int, int, int]] = {}
        for name, entry in (scale_windows or {}).items():
            s_lc, s_lh, s_tmin = (int(entry[0]), int(entry[1]), int(entry[2]))
            if s_lc <= 0 or s_lh <= 0:
                raise ValueError(
                    f"scale_windows[{name!r}]: Lc/Lh must be positive, got {(s_lc, s_lh)}")
            if s_tmin > s_lc:
                raise ValueError(
                    f"scale_windows[{name!r}]: trunc_min({s_tmin}) "
                    f"must not exceed Lc({s_lc})")
            self.scale_windows[str(name)] = (s_lc, s_lh, s_tmin)
        self.stride = int(stride)
        self.scale_strides: Dict[str, int] = {}
        for name, sv in (scale_strides or {}).items():
            if int(sv) < 0:
                raise ValueError(f"scale_strides[{name!r}] must not be negative, got {sv}")
            self.scale_strides[str(name)] = int(sv)
        if stride_jitter < 0:
            raise ValueError(f"stride_jitter must not be negative, got {stride_jitter}")
        self.stride_jitter = float(stride_jitter)
        self.group_size = int(group_size)
        self.group_round_robin = bool(group_round_robin)
        # Diagnostics for series skipped for insufficient length: {(inst, timescale): (required L, available bars in split)}
        self.skipped_short: Dict[_SeriesKey, Tuple[int, int]] = {}
        # Series cache capacity (LRU eviction, key=(inst, timescale); 0 = unlimited;
        # real data has a huge series count, so it must be bounded, or the cache only grows and OOMs)
        self.cache_max_inst = int(cache_max_inst)
        self._series_cache: "OrderedDict[_SeriesKey, _SeriesCache]" = OrderedDict()
        # Number of volume-EMA warmup half-lives (>0 = slice loading, <=0 = whole-series path) and the lightweight
        # index cache (stores only ts_ns + row group offsets, same capacity convention as _series_cache)
        self.ema_warmup_halflives = float(ema_warmup_halflives)
        self._index_cache: "OrderedDict[_SeriesKey, _SeriesIndex]" = OrderedDict()

        # Trading calendar (optional contract file): **per-market tables** -- prefer
        # <data_root>/<market>/trade_dates.csv, fall back to the tree root
        # <data_root>/trade_dates.csv, then to skipping weekends only (None).
        # In a merged multi-market tree the calendars differ by market (A-share statutory
        # holidays / US holidays / crypto all calendar days), so a single root table cannot be right for all: using the crypto
        # all-days table for A-shares would mislabel the first bar of Monday / after a holiday as event=1 (tgt
        # windows containing events get rejected and the A-share daily bucket is emptied), while using the A-share
        # table for crypto would miss inferring future timestamps. With per-market
        # tables each market takes its own table for event detection / future-time inference. Loaded as a pure function and cached per market,
        # deterministic across ranks/workers, so the resumption contract is unchanged.
        self._trading_days_cache: Dict[str, Any] = {}

        # Market-level sampling mix (multi-market joint training): None/empty = natural bar count^tau.
        self.market_weights: Optional[Dict[str, float]] = (
            dict(market_weights) if market_weights else None)

        # split time range (strictly by time; a date-only right endpoint includes the whole day)
        if split == "train":
            self._range = (pd.Timestamp.min, _end_of_day(train_end))
        elif split == "val":
            self._range = (pd.Timestamp(val_start), _end_of_day(val_end))
        else:
            self._range = (pd.Timestamp(test_start), pd.Timestamp.max)

        # Load metadata and scan the data tree: <data_root>/<market>/<timescale>/<inst>.parquet
        # Each leaf parquet is an independent series keyed by (inst, timescale): the same instrument
        # may appear under several timescale directories (aggregated-output tree layout); vocab_index is still looked up
        # from instruments.json by instrument_id, so the same identity embedding id is shared across timescales.
        with open(self.data_root / "instruments.json", "r", encoding="utf-8") as f:
            self._instruments_meta: Dict[str, Dict[str, Any]] = json.load(f)
        ts_filter = None if timescales is None else {str(t) for t in timescales}
        if ts_filter is not None:
            unknown = sorted(ts_filter - set(TIMESCALE_IDS))
            if unknown:
                raise ValueError(
                    f"timescales contains unknown timescale(s) {unknown}; choose from "
                    f"{sorted(TIMESCALE_IDS, key=lambda s: TIMESCALE_IDS[s])}")
        self.timescales: Optional[List[str]] = (
            None if ts_filter is None else sorted(ts_filter))
        self._records: Dict[_SeriesKey, _Record] = {}
        for market_dir in sorted(p for p in self.data_root.iterdir() if p.is_dir()):
            market = market_dir.name
            for ts_dir in sorted(p for p in market_dir.iterdir() if p.is_dir()):
                timescale = ts_dir.name
                if ts_filter is not None and timescale not in ts_filter:
                    continue  # timescale filter (single-timescale evaluation)
                for pq in sorted(ts_dir.glob("*.parquet")):
                    inst = pq.stem
                    meta = self._instruments_meta.get(inst)
                    if meta is None:
                        continue  # unregistered instruments do not participate in sampling
                    key: _SeriesKey = (inst, timescale)
                    if key in self._records:
                        raise ValueError(
                            f"series (instrument_id, timescale) appears more than once in the data tree: {key}"
                        )
                    self._records[key] = _Record(
                        instrument_id=inst,
                        market=market,
                        timescale=timescale,
                        path=pq,
                        sector=int(meta["sector"]),
                        vocab_index=int(meta["vocab_index"]),
                    )
        if not self._records:
            raise ValueError(
                f"no usable instruments under data tree {self.data_root}"
                + (f" (timescale filter timescales={self.timescales})"
                   if self.timescales is not None else ""))
        # Series key list (sorted for determinism); elements are (inst, timescale) series keys
        self._inst_list: List[_SeriesKey] = sorted(self._records.keys())

        # Sampling weights: externally supplied ones (output of sampler.build_bucket_weights) take priority;
        # otherwise build them here via temperature sampling from parquet row-count metadata
        # (tau and per_inst_cap take effect); automatic construction is per series (inst, timescale)
        if sampling_weights is None:
            sampling_weights = build_bucket_weights(
                instruments_meta={
                    k: {"market": r.market, "timescale": r.timescale}
                    for k, r in self._records.items()
                },
                bar_counts={k: self._parquet_num_rows(r.path) for k, r in self._records.items()},
                tau=self.tau,
                per_inst_cap=per_inst_cap,
                market_weights=self.market_weights,
            )
        # Weight lookup: the series key (inst, timescale) first, then the bare inst key
        # (which applies to all timescale series of that instrument)
        def _weight_of(key: _SeriesKey) -> float:
            w = sampling_weights.get(key)
            if w is None:
                w = sampling_weights.get(key[0], 0.0)
            return max(float(w), 0.0)

        probs = np.array([_weight_of(k) for k in self._inst_list], dtype=np.float64)
        if probs.sum() <= 0:
            probs = np.ones(len(self._inst_list), dtype=np.float64)
        self._probs = probs / probs.sum()

        # -- timescale group structure: timescale marginal weights + conditional weights within a timescale --
        # P(series) = P(timescale) * P(series|timescale); the product always equals the original weight, so the sampling marginal is unchanged;
        # it only lifts "which timescale to draw first" to batch granularity, to satisfy the same-timescale-within-batch constraint.
        self._scale_names: List[str] = sorted(
            {k[1] for k in self._inst_list},
            key=lambda s: TIMESCALE_IDS.get(s, 1 << 30))
        self._scale_members: Dict[str, np.ndarray] = {}
        self._scale_probs: Dict[str, np.ndarray] = {}
        scale_mass: List[float] = []
        for scale in self._scale_names:
            idx = np.array([i for i, k in enumerate(self._inst_list) if k[1] == scale],
                           dtype=np.int64)
            w = probs[idx]
            if w.sum() <= 0:
                w = np.ones(len(idx), dtype=np.float64)
            self._scale_members[scale] = idx
            self._scale_probs[scale] = w / w.sum()
            scale_mass.append(float(probs[idx].sum()))
        mass = np.array(scale_mass, dtype=np.float64)
        if mass.sum() <= 0:
            mass = np.ones(len(self._scale_names), dtype=np.float64)
        self._scale_bucket_probs = mass / mass.sum()

        # -- homogeneity guard: when L differs across timescales, timescale groups must be enabled, or collate will blow up --
        seq_lens = {scale: sum(self.window_for(scale)) for scale in self._scale_names}
        self._uniform_seq_len = len(set(seq_lens.values())) <= 1
        if not self._uniform_seq_len and self.group_size <= 0:
            detail = ", ".join(f"{s}:L={seq_lens[s]}" for s in self._scale_names)
            raise ValueError(
                "Sequence lengths differ across timescales under per-timescale windows (" + detail + "); "
                "pass group_size = downstream batch size to enable same-timescale-within-batch grouping, "
                "otherwise the default collate fails on mismatched shapes.")

        # -- Traversal mode: when temperature_tau == 1.0, no inter-bucket balancing is done;
        # instead "every epoch shuffles all windows and each is seen exactly once" (random-order traversal).
        # It takes effect only on the timescale-group training path (group_size>0 and not round-robin): the validation-side timescale
        # round-robin and the evaluation side (group_size=0) keep the original sampling semantics. See _build_window_index.
        self._exhaustive = (abs(self.tau - 1.0) < 1e-12 and self.group_size > 0
                            and not self.group_round_robin)
        self.exhaustive_epoch_len = 0    # exact per-epoch sample count in traversal mode (else 0)
        if self._exhaustive:
            self._build_window_index()

    # ------------------------------------------------------------------
    # Per-timescale window / stride lookups
    # ------------------------------------------------------------------
    def window_for(self, timescale: str) -> Tuple[int, int]:
        """(Lc, Lh) of this timescale: the per-timescale table value if present, else the global Lc/Lh."""
        entry = self.scale_windows.get(timescale)
        return (entry[0], entry[1]) if entry is not None else (self.Lc, self.Lh)

    def trunc_min_for(self, timescale: str) -> int:
        """Truncation floor of this timescale: the table value if given explicitly, else min(global trunc_min, Lc)."""
        entry = self.scale_windows.get(timescale)
        if entry is not None and entry[2] > 0:
            return entry[2]
        Lc = entry[0] if entry is not None else self.Lc
        return min(self.trunc_min, Lc)

    def stride_for(self, timescale: str) -> int:
        """Start stride of this timescale: the per-timescale table value if present, else the global stride."""
        val = self.scale_strides.get(timescale)
        return int(self.stride if val is None else val)

    def seq_len_for(self, timescale: str) -> int:
        """Full window length L = Lc + Lh of this timescale."""
        Lc, Lh = self.window_for(timescale)
        return Lc + Lh

    # ------------------------------------------------------------------
    # Thin config wrapper (decoupling: top-level data/ does not depend on config; lazy import)
    # ------------------------------------------------------------------
    @classmethod
    def from_config(
        cls,
        cfg: Any,
        split: str,
        stats: Dict[str, float],
        sampling_weights: Optional[Dict[str, float]] = None,
        group_size: int = 0,
        group_round_robin: bool = False,
        timescales: Optional[Sequence[str]] = None,
    ) -> "KlineWindowDataset":
        """Build from a global config object (thin wrapper).

        Lazily imports kit_v1.config inside the method: besides checking the module is available, it is used to parse
        the per-timescale window/stride tables (the dataset itself only takes already-parsed dicts and never touches the string format).
        cfg must provide attributes such as data_root/Lc/Lh/train_end/val_start/val_end/test_start;
        optional ones use the same defaults as __init__ when absent.
        group_size is passed through directly (required under per-timescale windows).
        timescales: **an explicit argument takes priority** (e.g. --timescale single-timescale evaluation in evaluate.py);
            only when None is the config's timescale whitelist cfg.timescales read back (empty string = no filter).
            Training/validation use the latter, so a single-timescale
            experiment only needs data.timescales in the YAML, with no change to the Trainer call sites.
        """
        from kit_v1.config import (parse_market_weights,  # lazy import (decoupling convention)
                                      parse_scale_strides,
                                      parse_scale_windows, parse_timescales)

        if timescales is None:
            timescales = parse_timescales(getattr(cfg, "timescales", ""))

        return cls(
            data_root=cfg.data_root,
            stats=stats,
            Lc=cfg.Lc,
            Lh=cfg.Lh,
            split=split,
            train_end=cfg.train_end,
            val_start=cfg.val_start,
            val_end=cfg.val_end,
            test_start=cfg.test_start,
            trunc_prob=getattr(cfg, "trunc_prob", 0.3),
            trunc_min=getattr(cfg, "trunc_min", 256),
            soft_clip_c=getattr(cfg, "soft_clip_c", DEFAULT_SOFT_CLIP_C),
            # per-timescale windows / strides (empty string -> empty dict = uniform global)
            scale_windows=parse_scale_windows(getattr(cfg, "scale_windows", "")),
            stride=getattr(cfg, "stride", 0),
            scale_strides=parse_scale_strides(getattr(cfg, "scale_strides", "")),
            stride_jitter=getattr(cfg, "stride_jitter", 0.5),
            group_size=group_size,
            group_round_robin=group_round_robin,
            timescales=timescales,
            half_life_days=getattr(cfg, "vol_ema_half_life_days", 5.0),
            # epoch_size/seed are not DataConfig fields (the config system raises
            # ValueError on unknown keys, so users cannot set them): getattr here is only an extension
            # hook for duck-typed cfg; training always takes the defaults (epoch_size=1024 serves only as the nominal
            # length of __len__ for finite-iteration scenarios such as DataLoader; the trainer reads by
            # monotonically increasing index without wrapping, __getitem__ accepts any non-negative index,
            # and seed=0 guarantees the same data order and the resumption contract)
            epoch_size=getattr(cfg, "epoch_size", 1024),
            seed=getattr(cfg, "seed", 0),
            sampling_weights=sampling_weights,
            per_inst_cap=getattr(cfg, "per_inst_cap", 0),
            tau=getattr(cfg, "temperature_tau", 0.5),
            cache_max_inst=getattr(cfg, "cache_max_inst", 256),
            # market-level sampling mix (multi-market joint training; empty string -> None = natural bar count)
            market_weights=parse_market_weights(getattr(cfg, "market_weights", "")),
            # volume-EMA warmup half-life count: >0 uses slice loading (default 12, same as the inference side),
            # <=0 preprocesses the whole series
            ema_warmup_halflives=getattr(cfg, "ema_warmup_halflives", 12.0),
        )

    # ------------------------------------------------------------------
    # Internal: lazy loading and caching
    # ------------------------------------------------------------------
    @staticmethod
    def _parquet_num_rows(path: Path) -> int:
        """Read only the parquet metadata for the row count (used to build default weights, avoids loading the whole table)."""
        import pyarrow.parquet as pq

        return int(pq.ParquetFile(path).metadata.num_rows)

    def _trading_days_of(self, market: str):
        """Trading-day table of this market (per-market tables, cached).

        Loading is delegated to calendar.load_market_trading_days (prefers
        <data_root>/<market>/trade_dates.csv, falls back to the tree-root table, then None =
        skip weekends only): training, epoch estimation and inference share one implementation, avoiding divergence.
        Cache key = market (None is cached too, hence the `in` existence test).
        """
        if market in self._trading_days_cache:
            return self._trading_days_cache[market]
        td = load_market_trading_days(self.data_root, market)
        self._trading_days_cache[market] = td
        return td

    def _preprocess(self, market: str, timescale: str,
                    ts_index: pd.DatetimeIndex,
                    o: np.ndarray, h: np.ndarray, l: np.ndarray,
                    c: np.ndarray, v: np.ndarray,
                    prev_ts: Optional[Any] = None):
        """OHLCV + ts -> (x, cal, event, is_fill); shared by the full and slice paths.

        This is factored out so the conventions cannot diverge: _load_series (whole series) and
        _window_arrays (window slice) differ only in the input row range; features / normalization /
        calendar / events all run the same code. prev_ts is passed only on the slice path (so the first bar of
        a slice is not mislabeled event=2, the listing bar).
        """
        hl_bars = self.half_life_days * bars_per_day(market, timescale)
        feats = compute_features(o, h, l, c, v, half_life_bars=hl_bars)
        cols = []
        for name in FEATURE_NAMES:
            scale = self.stats[stats_key(market, timescale, name)]
            cols.append(normalize(feats[name], scale, c=self.soft_clip_c))
        x = np.stack(cols, axis=1).astype(np.float32)          # [N,5]
        cal = gen_calendar(ts_index, market, timescale)
        event = detect_events(ts_index, market, timescale, prev_ts=prev_ts,
                             trading_days=self._trading_days_of(market))
        is_fill = (v == 0.0) & (h == l) & (l == o) & (o == c)
        return x, cal, event, is_fill

    def _load_series(self, key: _SeriesKey) -> _SeriesCache:
        """Lazily load a series parquet and cache it (feature + normalized matrix, calendar, event).

        The cache is an LRU keyed by (inst, timescale): a hit moves the entry to the tail; beyond
        cache_max_inst (when >0) the least recently accessed series is evicted, and an evicted series
        is rebuilt on its next access with bit-for-bit identical results (pure function).
        """
        cached = self._series_cache.get(key)
        if cached is not None:
            self._series_cache.move_to_end(key)
            return cached
        rec = self._records[key]
        df = pd.read_parquet(rec.path)
        ts_index = pd.DatetimeIndex(df["datetime"])
        o = df["open"].to_numpy(dtype=np.float64)
        h = df["high"].to_numpy(dtype=np.float64)
        l = df["low"].to_numpy(dtype=np.float64)
        c = df["close"].to_numpy(dtype=np.float64)
        v = df["volume"].to_numpy(dtype=np.float64)

        # Features (the EMA half-life is converted to a bar count per timescale) -> bucketed normalization + soft clipping
        x, cal, event, is_fill = self._preprocess(
            rec.market, rec.timescale, ts_index, o, h, l, c, v)
        ts_epoch = (ts_index.asi8 // 1_000_000_000).astype(np.int64)

        # valid split range (for whole-window checks): range_lo <= ts <= range_hi
        lo = int(np.searchsorted(ts_index.asi8, self._range[0].value, side="left"))
        hi = int(np.searchsorted(ts_index.asi8, self._range[1].value, side="right"))

        ser = _SeriesCache(
            x=x,
            clock=cal["clock"],
            sess=cal["sess"],
            dow=cal["dow"],
            month=cal["month"],
            yday=cal["yday"],
            event=event,
            ts_epoch=ts_epoch,
            is_fill=is_fill,
            lo=lo,
            hi=hi,
        )
        self._series_cache[key] = ser
        if self.cache_max_inst > 0:
            while len(self._series_cache) > self.cache_max_inst:
                self._series_cache.popitem(last=False)   # evict the least recently used
        return ser

    # ------------------------------------------------------------------
    # Slice loading (ema_warmup_halflives > 0): preprocess only the window + warmup segment
    # ------------------------------------------------------------------
    def _load_index(self, key: _SeriesKey) -> _SeriesIndex:
        """Build the lightweight index from the datetime column + footer only (LRU, capacity same as cache_max_inst).

        Touches no price columns and does no computation: crypto 1m drops from 7.5s/680MB to ~0.1s/36MB.
        lo/hi use the same convention as _SeriesCache (same searchsorted boundary semantics).
        """
        cached = self._index_cache.get(key)
        if cached is not None:
            self._index_cache.move_to_end(key)
            return cached
        import pyarrow.parquet as pq

        rec = self._records[key]
        pf = pq.ParquetFile(rec.path)
        md = pf.metadata
        rg_cum = np.cumsum(
            [0] + [md.row_group(i).num_rows for i in range(md.num_row_groups)]
        ).astype(np.int64)
        ts_ns = pd.DatetimeIndex(
            pf.read(columns=["datetime"]).column("datetime").to_pandas()).asi8
        idx = _SeriesIndex(
            ts_ns=ts_ns,
            rg_cum=rg_cum,
            lo=int(np.searchsorted(ts_ns, self._range[0].value, side="left")),
            hi=int(np.searchsorted(ts_ns, self._range[1].value, side="right")),
        )
        self._index_cache[key] = idx
        if self.cache_max_inst > 0:
            while len(self._index_cache) > self.cache_max_inst:
                self._index_cache.popitem(last=False)
        return idx

    def _read_ohlcv_rows(self, key: _SeriesKey, idx: _SeriesIndex,
                         lo_row: int, hi_row: int):
        """Read OHLCV for the row range [lo_row, hi_row) (decoding only the row groups that cover it).

        datetime is not decoded again (already in the index). Parquet random reads are at row-group granularity,
        so the number of rows actually decoded >= hi_row-lo_row (a single-row-group file degrades to a full decode),
        but later computation runs only on the sliced rows -- measured disk reads are only ~3% of the full cost; computation dominates.
        """
        import pyarrow.parquet as pq

        rec = self._records[key]
        g0 = int(np.searchsorted(idx.rg_cum, lo_row, side="right") - 1)
        g1 = int(np.searchsorted(idx.rg_cum, hi_row - 1, side="right") - 1)
        tb = pq.ParquetFile(rec.path).read_row_groups(
            list(range(g0, g1 + 1)),
            columns=["open", "high", "low", "close", "volume"])
        tb = tb.slice(lo_row - int(idx.rg_cum[g0]), hi_row - lo_row)
        return tuple(
            tb.column(name).to_numpy(zero_copy_only=False).astype(np.float64)
            for name in ("open", "high", "low", "close", "volume"))

    def _window_events(self, key: _SeriesKey, idx: _SeriesIndex, s: int,
                       L: int) -> np.ndarray:
        """Events of window [s, s+L) -- from timestamps only, no price columns read.

        detect_events is local (each bar is compared only with the previous timestamp), so given prev_ts the
        window result is bit-for-bit the slice of the whole-series result; when s==0, prev_ts=None and the first bar still gets
        event=2 (listing bar), consistent with the full convention. Used for tgt-segment rejection, avoiding the waste of
        reading prices just to decide whether to reject.
        """
        rec = self._records[key]
        ts_win = pd.DatetimeIndex(idx.ts_ns[s:s + L].view("datetime64[ns]"))
        prev_ts = (pd.Timestamp(int(idx.ts_ns[s - 1])) if s > 0 else None)
        return detect_events(ts_win, rec.market, rec.timescale, prev_ts=prev_ts,
                             trading_days=self._trading_days_of(rec.market))

    def _window_arrays(self, key: _SeriesKey, s: int, Lc: int, Lh: int,
                       event: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
        """x / calendar / event / is_fill / ts_epoch of window [s, s+L).

        ema_warmup_halflives > 0 (default 12, same as the inference-side --warmup-halflives):
          preprocess only [s-warm, s+L), warm = warmup x volume-EMA half-life (in bars)
          and at least 1 bar. The only difference is in the volume feature v: the EMA goes from "warmed up over the full history" to "warmed up over
          warmup half-lives", leaving residual weight 2^-warmup (2.4e-4 at 12); the four price channels
          (r_gap/r_body/r_up/r_dn) and clock/sess/dow/month/yday/event/is_fill are
          **bit-for-bit unchanged**: r_gap needs only the previous close, which warm>=1 guarantees is included; when s==0,
          lo_row=0 and the first-bar r_gap=0 matches the full convention.
        <=0: preprocess the whole series (_load_series) and slice it.

        If event was already computed by the caller (the rejection check in _sample_from_series), it is reused.
        """
        rec = self._records[key]
        L = Lc + Lh
        if self.ema_warmup_halflives <= 0:            # whole-series path
            ser = self._load_series(key)
            sl = slice(s, s + L)
            return {
                "x": ser.x[sl], "clock": ser.clock[sl], "sess": ser.sess[sl],
                "dow": ser.dow[sl], "month": ser.month[sl],
                "yday": ser.yday[sl],
                "event": (ser.event[sl] if event is None else event),
                "is_fill": ser.is_fill[sl],
                "ts_epoch": ser.ts_epoch[sl],
            }
        idx = self._load_index(key)
        hl_bars = self.half_life_days * bars_per_day(rec.market, rec.timescale)
        warm = max(1, int(round(self.ema_warmup_halflives * hl_bars)))
        lo_row, hi_row = max(0, s - warm), s + L
        o, h, l, c, v = self._read_ohlcv_rows(key, idx, lo_row, hi_row)
        ts_slice = pd.DatetimeIndex(
            idx.ts_ns[lo_row:hi_row].view("datetime64[ns]"))
        prev_ts = (pd.Timestamp(int(idx.ts_ns[lo_row - 1])) if lo_row > 0
                   else None)
        x, cal, ev, is_fill = self._preprocess(
            rec.market, rec.timescale, ts_slice, o, h, l, c, v, prev_ts=prev_ts)
        w = s - lo_row                               # start index of the window within the slice
        sl = slice(w, w + L)
        return {
            "x": x[sl], "clock": cal["clock"][sl], "sess": cal["sess"][sl],
            "dow": cal["dow"][sl], "month": cal["month"][sl],
            "yday": cal["yday"][sl],
            "event": (ev[sl] if event is None else event),
            "is_fill": is_fill[sl],
            "ts_epoch": (idx.ts_ns[s:s + L] // 1_000_000_000).astype(np.int64),
        }

    # ------------------------------------------------------------------
    # Traversal mode (temperature_tau=1.0): window enumeration and per-epoch shuffling
    # ------------------------------------------------------------------
    def _build_window_index(self) -> None:
        """Enumerate all valid windows inside the split (stride-grid starts; windows whose tgt contains events are pre-removed).

        Reads only each parquet's datetime column (thread-pool parallel; for the full real A-share tree
        it takes minutes per process once; DataLoader workers share the enumeration table via fork, no rebuild).
        Structure (timescales in TIMESCALE_IDS order, deterministic across all ranks):
            _ex_series[s] int32[W_s]  window -> index into _inst_list
            _ex_start[s]  int64[W_s]  window -> start within the series (absolute bar index)
            Block structure: each timescale has B_s = W_s // group_size full blocks; the remainder (< gs) rotates
            in and out via the per-epoch full-domain permutation, so the same windows are not always dropped.
        Sampling semantics (_getitem_exhaustive): epoch e = index // epoch_len; a block-level
        Feistel permutation picks (timescale, block within timescale), then a full-domain Feistel over [0, W_s)
        within the timescale picks the window -- the group_size samples of one block always share a timescale
        (the same-timescale-within-batch invariant), and the windows referenced within an epoch never repeat
        (each seen exactly once). The timescale marginal = share of window counts (no more balancing; tau has no effect);
        the stride grid is the same as in iid mode; stride_jitter has no effect in traversal mode (shuffling + random truncation
        already provide diversity, and jitter would break the grid identity needed for "exactly once").
        """
        from concurrent.futures import ThreadPoolExecutor

        gs = self.group_size

        def _enum(k_idx: int):
            key = self._inst_list[k_idx]
            rec = self._records[key]
            Lc, Lh = self.window_for(key[1])
            L = Lc + Lh
            ts_index = pd.DatetimeIndex(
                pd.read_parquet(rec.path, columns=["datetime"])["datetime"])
            lo = int(np.searchsorted(ts_index.asi8, self._range[0].value, side="left"))
            hi = int(np.searchsorted(ts_index.asi8, self._range[1].value, side="right"))
            n_starts = hi - lo - L + 1
            if n_starts < 1:
                return key, None, max(hi - lo, 0)
            stride = max(1, self.stride_for(key[1]))
            starts = lo + np.arange(0, n_starts, stride, dtype=np.int64)  # grid starts
            ev = detect_events(ts_index, rec.market, rec.timescale,
                               trading_days=self._trading_days_of(rec.market))
            bad = np.cumsum(ev != 0)
            # tgt [s+Lc, s+L) contains an event iff bad[s+L-1] > bad[s+Lc-1] (Lc>=1 always holds)
            keep = bad[starts + L - 1] == bad[starts + Lc - 1]
            starts = starts[keep]
            return key, (starts if len(starts) else None), max(hi - lo, 0)

        per_series: Dict[str, list] = {s: [] for s in self._scale_names}
        per_starts: Dict[str, list] = {s: [] for s in self._scale_names}
        with ThreadPoolExecutor(max_workers=16) as pool:
            for k_idx, (key, starts, avail) in enumerate(
                    pool.map(_enum, range(len(self._inst_list)))):
                if starts is None:
                    Lc, Lh = self.window_for(key[1])
                    self.skipped_short[key] = (Lc + Lh, avail)
                    continue
                per_series[key[1]].append(np.full(len(starts), k_idx, dtype=np.int32))
                per_starts[key[1]].append(starts)

        self._ex_scales: List[str] = []
        self._ex_series: Dict[str, np.ndarray] = {}
        self._ex_start: Dict[str, np.ndarray] = {}
        blocks: List[int] = []
        for s in self._scale_names:                    # TIMESCALE_IDS order, deterministic
            if not per_starts[s]:
                continue
            starts = np.concatenate(per_starts[s])
            n_blocks = len(starts) // gs
            if n_blocks < 1:
                continue                               # this timescale cannot fill one same-timescale block
            self._ex_scales.append(s)
            self._ex_series[s] = np.concatenate(per_series[s])
            self._ex_start[s] = starts
            blocks.append(n_blocks)
        if not blocks:
            raise ValueError(
                f"In traversal mode (temperature_tau=1.0), no timescale in split={self.split!r} can "
                f"fill one same-timescale block of group_size={gs}"
                + self._short_diagnosis())
        self._ex_block_cum = np.cumsum([0] + blocks)   # [n_scales+1]
        self.exhaustive_epoch_len = int(self._ex_block_cum[-1]) * gs
        self.epoch_size = self.exhaustive_epoch_len    # __len__ = exact epoch length

    def _getitem_exhaustive(self, index: int, rng: np.random.Generator) -> Dict[str, Any]:
        """Traversal-mode sampling: each epoch shuffles all windows and sees each exactly once (pure function;
        the window identity is decided by the Feistel permutation of (seed, epoch, block/slot) and consumes no rng;
        rng is used only for the random-truncation augmentation in _build_sample)."""
        gs = self.group_size
        e, r = divmod(int(index), self.exhaustive_epoch_len)
        b, j = divmod(r, gs)
        pb = _feistel_perm(b, int(self._ex_block_cum[-1]), (self.seed, 0xE71C, e))
        si = int(np.searchsorted(self._ex_block_cum, pb, side="right")) - 1
        scale = self._ex_scales[si]
        k = pb - int(self._ex_block_cum[si])
        slot = _feistel_perm(k * gs + j, len(self._ex_start[scale]),
                             (self.seed, 0xE71D, e, si))
        key = self._inst_list[int(self._ex_series[scale][slot])]
        return self._build_sample(key, int(self._ex_start[scale][slot]), rng)

    # ------------------------------------------------------------------
    # Dataset protocol
    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return self.epoch_size

    def _pick_start_offset(
        self, rng: np.random.Generator, n_starts: int, stride: int
    ) -> int:
        """Draw a start offset within [0, n_starts) (stride semantics).

        - stride <= 1: uniform random (online sampling, equivalent to the stride=1 sample pool);
        - stride > 1: first draw one cell uniformly on the grid {0, stride, 2*stride, ...}, then add
          +/-round(stride*stride_jitter) jitter and clamp to the valid range. The grid keeps the overlap of the
          prediction segments of adjacent samples controllable (stride=Lh/2 gives 50% overlap), and the jitter keeps starts from locking
          onto a fixed phase.
        """
        if stride <= 1:
            return int(rng.integers(0, n_starts))
        n_grid = (n_starts - 1) // stride + 1
        off = int(rng.integers(0, n_grid)) * stride
        jit = int(round(stride * self.stride_jitter))
        if jit > 0:
            off += int(rng.integers(-jit, jit + 1))
        return min(max(off, 0), n_starts - 1)

    def _sample_from_series(
        self, k: int, rng: np.random.Generator
    ) -> Optional[Dict[str, Any]]:
        """Try to draw one valid window from series k; return None on failure.

        Under slice loading, only the lightweight index is used to locate the start and decide rejection (_window_events looks only at timestamps),
        and the price columns are read only for a segment after the start is chosen; the RNG consumption order
        is the same as with whole-series loading (the same (seed,index) yields the same series/start/truncation).
        """
        key = self._inst_list[k]
        Lc, Lh = self.window_for(key[1])
        L = Lc + Lh
        if self.ema_warmup_halflives > 0:
            idx = self._load_index(key)
            lo, hi = idx.lo, idx.hi
        else:
            ser = self._load_series(key)
            lo, hi = ser.lo, ser.hi
        n_starts = hi - lo - L + 1  # number of starts whose whole window falls inside the split range
        if n_starts < 1:
            # Too short within this split: record diagnostics (required L vs available bars)
            self.skipped_short[key] = (L, max(hi - lo, 0))
            return None
        stride = self.stride_for(key[1])
        for _ in range(self._MAX_RESAMPLE_PER_INST):
            s = lo + self._pick_start_offset(rng, n_starts, stride)
            # tgt segment contains a long-gap/abnormal event (event != 0) -> reject and resample
            ev = (self._window_events(key, idx, s, L)
                  if self.ema_warmup_halflives > 0 else ser.event[s : s + L])
            if np.any(ev[Lc:] != 0):
                continue
            return self._build_sample(key, s, rng, event=ev)
        return None  # resample limit exhausted

    def __getitem__(self, index: int) -> Dict[str, Any]:
        # RNG derived from (seed, index): worker-safe (no global state), reproducible for the same seed and index
        rng = np.random.default_rng([self.seed, int(index)])
        if self._exhaustive:
            return self._getitem_exhaustive(int(index), rng)
        if self.group_size > 0:
            return self._getitem_grouped(index, rng)

        # Global uniform-window path:
        # first draw one series by sampling_weights; on failure, traverse the remaining series in random permutation
        first = int(rng.choice(len(self._inst_list), p=self._probs))
        order = [first] + [k for k in rng.permutation(len(self._inst_list)) if k != first]
        for k in order:
            sample = self._sample_from_series(k, rng)
            if sample is not None:
                return sample
        raise RuntimeError(
            f"split={self.split!r}: no series can yield a valid window "
            f"(L={self.Lc + self.Lh}; check the data volume or the split dates)"
            + self._short_diagnosis()
        )

    def _getitem_grouped(
        self, index: int, rng: np.random.Generator
    ) -> Dict[str, Any]:
        """Same-timescale-within-batch sampling: pick the timescale per group first, then a series and start within that timescale.

        The timescale is determined by an independent group RNG (seed, constant salt, group_id), decoupled from the per-sample RNG:
        all indices within one group get the **same timescale** (so L is uniform and the default collate can stack them),
        while each sample's own series/start/truncation is still fully determined by (seed, index) (resumption contract).
        With group_round_robin=True, group_id % n_scales round-robin is used instead (the validation/evaluation side guarantees all buckets are covered).
        When no series within the timescale can yield a window, **raise directly**: do not fall back to another timescale (that would break the
        same-timescale-within-batch invariant), and do not silently degrade (that would cause the evaluation bias of a coarse-timescale bucket silently empty).
        """
        group_id = int(index) // self.group_size
        if self.group_round_robin:
            scale = self._scale_names[group_id % len(self._scale_names)]
        else:
            # 0x5CA1E is only a namespace salt, making the timescale-draw stream uncorrelated with the per-sample stream
            g_rng = np.random.default_rng([self.seed, 0x5CA1E, group_id])
            si = int(g_rng.choice(len(self._scale_names), p=self._scale_bucket_probs))
            scale = self._scale_names[si]

        members = self._scale_members[scale]
        probs = self._scale_probs[scale]
        first = int(rng.choice(len(members), p=probs))
        order = [first] + [j for j in rng.permutation(len(members)) if j != first]
        for j in order:
            sample = self._sample_from_series(int(members[j]), rng)
            if sample is not None:
                return sample
        Lc, Lh = self.window_for(scale)
        raise RuntimeError(
            f"split={self.split!r}, timescale {scale!r}: none of the {len(members)} series can "
            f"yield a valid window (needs L=Lc+Lh={Lc}+{Lh}={Lc + Lh} contiguous bars). "
            "Under the same-timescale-within-batch constraint it cannot fall back to another timescale; shrink this timescale's "
            "data.scale_windows or lengthen the date range of this split."
            + self._short_diagnosis()
        )

    def _short_diagnosis(self, max_items: int = 5) -> str:
        """Build the diagnostic text for series "skipped for insufficient length" (appended to the end of an exception)."""
        if not self.skipped_short:
            return ""
        items = list(self.skipped_short.items())[:max_items]
        detail = "; ".join(
            f"{key[0]}@{key[1]} needs {need} bars / has only {avail}"
            for key, (need, avail) in items)
        more = "" if len(self.skipped_short) <= max_items else " etc."
        return f"\n  Series skipped for insufficient length ({len(self.skipped_short)} in total): {detail}{more}"

    def _build_sample(
        self, key: _SeriesKey, s: int, rng: np.random.Generator,
        event: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Assemble a single window sample (with random-truncation augmentation; tgt-segment event is forced to 0).

        Window data comes from _window_arrays: ema_warmup_halflives>0 uses slice loading,
        <=0 preprocesses the whole series. The RNG consumption (truncation draw) is the same in both modes.
        """
        rec = self._records[key]
        Lc, Lh = self.window_for(rec.timescale)      # per-timescale window
        trunc_min = self.trunc_min_for(rec.timescale)
        L = Lc + Lh
        win = self._window_arrays(key, s, Lc, Lh, event=event)

        x = win["x"].copy()                        # [L,5] float32
        clock = win["clock"].copy()                # [L,16] float32
        sess = win["sess"].copy()                  # [L,2] float32
        dow = win["dow"].copy()                    # [L] int64
        month = win["month"].copy()                # [L] int64
        yday = win["yday"].copy()                  # [L,8] float32
        event = win["event"].astype(np.int64, copy=True)
        event[Lc:] = 0  # force tgt-segment events to 0 (sampling already guarantees none are abnormal; belt and braces)
        pad_mask = np.ones(L, dtype=bool)

        # Random-truncation augmentation: with probability trunc_prob, cut the effective ctx length to U[trunc_min, Lc],
        # leading padding: x set to 0, pad_mask=False, calendar features set to 0, dow/month/event set to 0
        # (trunc_min is per timescale; when not configured explicitly it is min(global trunc_min, that timescale's Lc))
        pad_len = 0
        if rng.random() < self.trunc_prob:
            eff_ctx = int(rng.integers(trunc_min, Lc + 1))
            pad_len = Lc - eff_ctx
            if pad_len > 0:
                x[:pad_len] = 0.0
                clock[:pad_len] = 0.0
                sess[:pad_len] = 0.0
                dow[:pad_len] = 0
                month[:pad_len] = 0
                yday[:pad_len] = 0.0
                event[:pad_len] = 0
                pad_mask[:pad_len] = False

        # loss_mask: all True when the tgt is fully valid; zero-volume filler bars are set to False
        loss_mask = ~win["is_fill"][Lc:]

        return {
            "x": torch.from_numpy(x),                                # float32 [L,5]
            "clock": torch.from_numpy(clock),                        # float32 [L,16]
            "sess": torch.from_numpy(sess),                          # float32 [L,2]
            "dow": torch.from_numpy(dow),                            # int64 [L]
            "event": torch.from_numpy(event),                        # int64 [L]
            "month": torch.from_numpy(month),                        # int64 [L]
            "yday": torch.from_numpy(yday),                          # float32 [L,8]
            "market": torch.tensor(MARKET_IDS[rec.market], dtype=torch.int64),
            "sector": torch.tensor(rec.sector, dtype=torch.int64),
            "inst": torch.tensor(rec.vocab_index, dtype=torch.int64),
            "scale": torch.tensor(TIMESCALE_IDS[rec.timescale], dtype=torch.int64),
            "pad_mask": torch.from_numpy(pad_mask),                  # bool [L]
            "loss_mask": torch.from_numpy(loss_mask.copy()),         # bool [Lh]
            # meta (stackable by the default collate: str -> list[str], int -> int64 tensor)
            "instrument_id": rec.instrument_id,
            "start_ts": torch.tensor(
                int(win["ts_epoch"][pad_len]), dtype=torch.int64
            ),  # epoch seconds of the first valid (non-padding) bar
        }


def make_dataloader(
    dataset: KlineWindowDataset,
    batch_size: int,
    num_workers: int = 0,
    pin_memory: bool = False,
    drop_last: bool = False,
    persistent_workers: bool = False,
) -> DataLoader:
    """Convenience DataLoader: sample content is determined by (seed, index), so no shuffle is needed.

    The default collate stacks correctly (tensors are stacked, strs are gathered into a list).
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        persistent_workers=persistent_workers and num_workers > 0,
    )
