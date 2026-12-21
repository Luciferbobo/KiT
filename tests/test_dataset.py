"""Integration tests for dataset.py / sampler.py / synthetic.py."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
import torch

from kit_v1.data.dataset import KlineWindowDataset, make_dataloader
from kit_v1.data.features import FEATURE_NAMES
from kit_v1.data.normalize import fit_stats
from kit_v1.data.sampler import build_bucket_weights
from kit_v1.data.synthetic import generate_synthetic_tree

# small test windows (real baseline is Lc=1024/Lh=128; synthetic data is small, so scaled down proportionally)
LC, LH = 64, 16
L = LC + LH
SPLIT_DATES = dict(
    train_end="2023-12-31",
    val_start="2024-01-01",
    val_end="2024-06-30",
    test_start="2024-07-01",
)


@pytest.fixture(scope="module")
def data_root(tmp_path_factory):
    """Synthetic data tree for a given seed (ashare 1d + 1h, 2021-01-04 ~ 2024-12-31)."""
    root = tmp_path_factory.mktemp("synthetic_tree")
    generate_synthetic_tree(root, seed=123)
    return root


@pytest.fixture(scope="module")
def stats(data_root):
    return fit_stats(data_root, train_end=SPLIT_DATES["train_end"], half_life_days=5.0)


def _make_ds(data_root, stats, **kw):
    params = dict(
        data_root=data_root,
        stats=stats,
        Lc=LC,
        Lh=LH,
        split="train",
        trunc_prob=0.3,
        trunc_min=16,
        soft_clip_c=6.0,
        half_life_days=5.0,
        epoch_size=32,
        seed=7,
        **SPLIT_DATES,
    )
    params.update(kw)
    return KlineWindowDataset(**params)


def test_batch_field_contract(data_root, stats):
    """Every batch field matches the contract in shape/dtype."""
    ds = _make_ds(data_root, stats)
    s = ds[0]
    assert s["x"].shape == (L, 5) and s["x"].dtype == torch.float32
    assert s["clock"].shape == (L, 16) and s["clock"].dtype == torch.float32
    assert s["sess"].shape == (L, 2) and s["sess"].dtype == torch.float32
    assert s["dow"].shape == (L,) and s["dow"].dtype == torch.int64
    assert s["event"].shape == (L,) and s["event"].dtype == torch.int64
    assert s["month"].shape == (L,) and s["month"].dtype == torch.int64
    assert s["yday"].shape == (L, 8) and s["yday"].dtype == torch.float32
    for key in ("market", "sector", "inst", "scale"):
        assert s[key].shape == () and s[key].dtype == torch.int64
    assert s["pad_mask"].shape == (L,) and s["pad_mask"].dtype == torch.bool
    assert s["loss_mask"].shape == (LH,) and s["loss_mask"].dtype == torch.bool
    assert isinstance(s["instrument_id"], str)
    assert s["start_ts"].dtype == torch.int64
    # value contract
    assert s["market"].item() == 1                       # ashare
    assert s["scale"].item() in (5, 7)                   # 1h / 1d (protocol v2)
    assert 1 <= s["sector"].item() <= 63
    assert s["inst"].item() >= 1                         # vocab_index starts at 1
    assert torch.all(s["event"][LC:] == 0)               # event is always 0 in the tgt segment
    assert torch.all((s["month"] >= 0) & (s["month"] <= 11))  # 0 = January
    assert torch.all(s["yday"].abs() <= 1.0)              # Fourier value range
    assert torch.all(s["x"].abs() < 6.0)                 # soft-clip value range
    # synthetic data has no zero-volume filler bars => loss_mask is all True
    assert torch.all(s["loss_mask"])


def test_truncation_padding(data_root, stats):
    """Randomly truncated samples: leading pad_mask=False with x/calendar all 0 at those positions."""
    ds = _make_ds(data_root, stats, trunc_prob=1.0, epoch_size=64)
    found = False
    for i in range(20):
        s = ds[i]
        pad = (~s["pad_mask"]).sum().item()
        # padding can only appear in the leading part of ctx
        assert torch.all(s["pad_mask"][LC:])
        if pad == 0:
            continue  # eff_ctx happens to equal Lc, no padding
        found = True
        assert pad <= LC - 16  # eff_ctx >= trunc_min=16
        # leading run of False, then all True
        assert not s["pad_mask"][:pad].any() and s["pad_mask"][pad:].all()
        # all padding positions are zeroed
        assert torch.all(s["x"][:pad] == 0.0)
        assert torch.all(s["clock"][:pad] == 0.0)
        assert torch.all(s["sess"][:pad] == 0.0)
        assert torch.all(s["dow"][:pad] == 0)
        assert torch.all(s["month"][:pad] == 0)
        assert torch.all(s["yday"][:pad] == 0.0)
        assert torch.all(s["event"][:pad] == 0)
    assert found, "no truncation occurred in 20 samples at trunc_prob=1.0"


def test_determinism(data_root, stats):
    """Same seed and index give bit-identical results (worker-safe reproducibility)."""
    ds1 = _make_ds(data_root, stats)
    ds2 = _make_ds(data_root, stats)
    for i in (0, 5, 17):
        a, b = ds1[i], ds2[i]
        assert a["instrument_id"] == b["instrument_id"]
        for key in ("x", "clock", "sess", "dow", "event", "month", "yday",
                    "market", "sector",
                    "inst", "scale", "pad_mask", "loss_mask", "start_ts"):
            assert torch.equal(a[key], b[key]), f"index={i} field {key} mismatch"


def test_split_time_ranges(data_root, stats):
    """Windows lie entirely within the split date range (implies embargo)."""
    val_lo = int(pd.Timestamp(SPLIT_DATES["val_start"]).timestamp())
    val_hi = int(pd.Timestamp("2024-07-01").timestamp())
    ds = _make_ds(data_root, stats, split="val", trunc_prob=0.0)
    for i in range(8):
        t0 = ds[i]["start_ts"].item()
        assert val_lo <= t0 < val_hi
    test_lo = int(pd.Timestamp(SPLIT_DATES["test_start"]).timestamp())
    ds_t = _make_ds(data_root, stats, split="test", trunc_prob=0.0)
    for i in range(8):
        assert ds_t[i]["start_ts"].item() >= test_lo


def test_build_bucket_weights_manual():
    """Temperature sampling weights at tau=0.5 match the hand calculation."""
    meta = {
        "a": {"market": "ashare", "timescale": "1d"},
        "b": {"market": "ashare", "timescale": "1d"},
        "c": {"market": "ashare", "timescale": "1h"},
    }
    counts = {"a": 100, "b": 300, "c": 400}
    w = build_bucket_weights(meta, counts, tau=0.5)
    # bucket 1d total 400, bucket 1h total 400 => 400^0.5 : 400^0.5 = 1:1 => 0.5 each
    # within the 1d bucket a/b are uniform => 0.25 each; the 1h bucket has only c => 0.5
    assert math.isclose(w["a"], 0.25) and math.isclose(w["b"], 0.25)
    assert math.isclose(w["c"], 0.5)
    assert math.isclose(sum(w.values()), 1.0)
    # per_inst_cap=100: after capping the 1d bucket gives 100+100=200, the 1h bucket 100
    # => sqrt(200):sqrt(100) => p_1d = sqrt(2)/(sqrt(2)+1), split evenly within the bucket
    w2 = build_bucket_weights(meta, counts, tau=0.5, per_inst_cap=100)
    p_1d = math.sqrt(200) / (math.sqrt(200) + math.sqrt(100))
    assert math.isclose(w2["a"], p_1d / 2) and math.isclose(w2["b"], p_1d / 2)
    assert math.isclose(w2["c"], 1.0 - p_1d)
    # tau=0: buckets are weighted equally (independent of bar counts)
    w3 = build_bucket_weights(meta, counts, tau=0.0)
    assert math.isclose(w3["c"], 0.5)


def test_dataloader_collation(data_root, stats):
    """DataLoader(batch_size=4) stacks correctly with the default collate."""
    ds = _make_ds(data_root, stats, epoch_size=8)
    dl = make_dataloader(ds, batch_size=4, num_workers=0)
    batches = list(dl)
    assert len(batches) == 2
    b = batches[0]
    assert b["x"].shape == (4, L, 5) and b["x"].dtype == torch.float32
    assert b["clock"].shape == (4, L, 16)
    assert b["sess"].shape == (4, L, 2)
    assert b["dow"].shape == (4, L) and b["dow"].dtype == torch.int64
    assert b["event"].shape == (4, L)
    assert b["month"].shape == (4, L) and b["month"].dtype == torch.int64
    assert b["yday"].shape == (4, L, 8) and b["yday"].dtype == torch.float32
    assert b["pad_mask"].shape == (4, L) and b["pad_mask"].dtype == torch.bool
    assert b["loss_mask"].shape == (4, LH)
    for key in ("market", "sector", "inst", "scale", "start_ts"):
        assert b[key].shape == (4,) and b[key].dtype == torch.int64
    assert isinstance(b["instrument_id"], list) and len(b["instrument_id"]) == 4
    assert all(isinstance(s, str) for s in b["instrument_id"])


def test_sampling_weights_respected(data_root, stats):
    """External sampling_weights take effect: with weight concentrated on one instrument, the first-choice sampling yields only that instrument.

    Note: the instrument-level fallback triggers only when the first-choice instrument has no valid window; the train segment has enough data here,
    so all samples must come from the instrument with weight 1.
    """
    inst = "SYN_ashare_1h_000"
    ds = _make_ds(data_root, stats, sampling_weights={inst: 1.0}, epoch_size=16)
    for i in range(16):
        assert ds[i]["instrument_id"] == inst


def test_lru_cache_eviction_and_rebuild(data_root, stats):
    """cache_max_inst=2: cache length stays <=2, LRU eviction is correct, rebuild is bit-identical to cap=0."""
    ds = _make_ds(data_root, stats, cache_max_inst=2)
    ds0 = _make_ds(data_root, stats, cache_max_inst=0)   # unlimited capacity
    insts = ds._inst_list[:3]
    assert len(insts) == 3

    # access 3 instruments in order: capacity stays <=2, the earliest-accessed insts[0] is evicted
    ds._load_series(insts[0])
    ds._load_series(insts[1])
    assert len(ds._series_cache) == 2
    ds._load_series(insts[2])
    assert len(ds._series_cache) == 2
    assert insts[0] not in ds._series_cache
    assert insts[1] in ds._series_cache and insts[2] in ds._series_cache

    # a hit refreshes LRU order: after touching insts[1] again and loading insts[0], the evicted one should be insts[2]
    ds._load_series(insts[1])
    ser_a = ds._load_series(insts[0])            # rebuild the evicted instrument
    assert insts[2] not in ds._series_cache
    assert len(ds._series_cache) == 2

    # rebuilt result is bit-identical to cap=0 (resident cache)
    ser_b = ds0._load_series(insts[0])
    for name in ("x", "clock", "sess", "dow", "event", "month", "yday",
                 "ts_epoch", "is_fill"):
        np.testing.assert_array_equal(getattr(ser_a, name), getattr(ser_b, name))
    assert ser_a.lo == ser_b.lo and ser_a.hi == ser_b.hi

    # sample content is bit-identical to cap=0 (cache policy must not affect the sampling determinism contract)
    for i in range(8):
        a, b = ds[i], ds0[i]
        assert a["instrument_id"] == b["instrument_id"]
        for key in ("x", "clock", "sess", "dow", "event", "month", "yday",
                    "market", "sector",
                    "inst", "scale", "pad_mask", "loss_mask", "start_ts"):
            assert torch.equal(a[key], b[key]), f"index={i} field {key} mismatch"
        assert len(ds._series_cache) <= 2


def test_synthetic_tree_deterministic(tmp_path):
    """Synthetic data is fully deterministic for the same seed."""
    m1 = generate_synthetic_tree(
        tmp_path / "t1", seed=9, n_instruments_per_bucket=1,
        buckets=[("ashare", "1d")], start="2021-01-04", end="2021-06-30",
    )
    m2 = generate_synthetic_tree(
        tmp_path / "t2", seed=9, n_instruments_per_bucket=1,
        buckets=[("ashare", "1d")], start="2021-01-04", end="2021-06-30",
    )
    assert m1 == m2
    df1 = pd.read_parquet(tmp_path / "t1/ashare/1d/SYN_ashare_1d_000.parquet")
    df2 = pd.read_parquet(tmp_path / "t2/ashare/1d/SYN_ashare_1d_000.parquet")
    pd.testing.assert_frame_equal(df1, df2)
    # OHLCV validity: H >= max(O,C) >= min(O,C) >= L > 0, V >= 0
    assert np.all(df1["high"] >= np.maximum(df1["open"], df1["close"]))
    assert np.all(df1["low"] <= np.minimum(df1["open"], df1["close"]))
    assert np.all(df1["low"] > 0) and np.all(df1["volume"] >= 0)


def test_new_timescale_tree_scan_and_scale_ids(tmp_path):
    """New scale directories (15m / 2h): the data-tree scan is generic (no hard-coded whitelist),
    the Dataset can scan and build windows, and the batch scale ids are correct (protocol v2: 15m->3, 2h->6)."""
    root = tmp_path / "tree"
    generate_synthetic_tree(
        root, seed=11, n_instruments_per_bucket=1,
        buckets=[("ashare", "15m"), ("ashare", "2h")],
        start="2021-01-04", end="2021-12-31",
    )
    new_stats = fit_stats(root, train_end=SPLIT_DATES["train_end"],
                          half_life_days=5.0)
    # bucket stats keys cover the new scales ("ashare|15m|*" / "ashare|2h|*")
    assert any(k.startswith("ashare|15m|") for k in new_stats)
    assert any(k.startswith("ashare|2h|") for k in new_stats)
    lc, lh = 32, 8
    expect = {"SYN_ashare_15m_000": 3, "SYN_ashare_2h_000": 6}
    for inst, scale_id in expect.items():
        ds = KlineWindowDataset(
            data_root=root, stats=new_stats, Lc=lc, Lh=lh, split="train",
            trunc_prob=0.0, trunc_min=16, epoch_size=4, seed=3,
            sampling_weights={inst: 1.0}, **SPLIT_DATES,
        )
        # both new-scale instruments are scanned (series key = (inst, timescale))
        assert {k for k, _ in ds._inst_list} == set(expect)
        s = ds[0]
        assert s["instrument_id"] == inst
        assert s["scale"].item() == scale_id
        assert s["market"].item() == 1               # ashare
        assert s["x"].shape == (lc + lh, 5)
        assert torch.all(s["pad_mask"])
        assert torch.all(s["event"][lc:] == 0)       # event is always 0 in the tgt segment
        assert torch.all(s["x"].abs() < 6.0)         # normalization + soft-clip value range


def test_multiscale_tree_same_instrument_across_scales(tmp_path):
    """Multi-scale real data tree layout: the same stock has a parquet in each scale directory ->
    series primary key (inst, timescale), 2 stocks x 3 scales = 6 series; scale id in
    {1,2,7} (protocol v2); vocab_index is shared across scales; LRU is keyed by series."""
    import json

    root = tmp_path / "tree"
    scales = ("1m", "5m", "1d")
    generate_synthetic_tree(
        root, seed=21, n_instruments_per_bucket=2,
        buckets=[("ashare", t) for t in scales],
        start="2021-01-04", end="2021-06-30",
    )
    # rewrite into the "same stock, multiple scales" layout: rename to shared codes under each scale directory
    codes = ["STK_000", "STK_001"]
    for t in scales:
        d = root / "ashare" / t
        for i, code in enumerate(codes):
            (d / f"SYN_ashare_{t}_{i:03d}.parquet").rename(d / f"{code}.parquet")
    meta = {code: {"market": "ashare", "sector": 1, "vocab_index": i + 1}
            for i, code in enumerate(codes)}
    (root / "instruments.json").write_text(json.dumps(meta), encoding="utf-8")
    new_stats = fit_stats(root, train_end=SPLIT_DATES["train_end"],
                          half_life_days=5.0)
    ds = KlineWindowDataset(
        data_root=root, stats=new_stats, Lc=32, Lh=8, split="train",
        trunc_prob=0.0, trunc_min=16, epoch_size=16, seed=5,
        cache_max_inst=2, **SPLIT_DATES,
    )
    # 6 series: one per (instrument, timescale)
    assert sorted(ds._inst_list) == sorted((c, t) for c in codes for t in scales)
    scale_ids = {"1m": 1, "5m": 2, "1d": 7}
    for code in codes:
        for t in scales:
            ds_one = KlineWindowDataset(
                data_root=root, stats=new_stats, Lc=32, Lh=8, split="train",
                trunc_prob=0.0, trunc_min=16, epoch_size=2, seed=5,
                sampling_weights={(code, t): 1.0}, **SPLIT_DATES,
            )
            s = ds_one[0]
            assert s["instrument_id"] == code
            assert s["scale"].item() == scale_ids[t]
            assert s["inst"].item() == codes.index(code) + 1  # identity shared across scales
    # LRU cap=2: keys are (inst, timescale)
    k1, k2, k3 = (codes[0], "1m"), (codes[0], "5m"), (codes[0], "1d")
    ds._load_series(k1)
    ds._load_series(k2)
    assert len(ds._series_cache) == 2
    ds._load_series(k3)
    assert len(ds._series_cache) == 2 and k1 not in ds._series_cache


def test_from_config_reads_vol_ema_half_life_days(data_root, stats):
    """from_config propagates the config field vol_ema_half_life_days."""
    from kit_v1.config import DataConfig

    cfg = DataConfig(data_root=str(data_root), Lc=LC, Lh=LH, trunc_min=16,
                     vol_ema_half_life_days=3.0, **SPLIT_DATES)
    ds = KlineWindowDataset.from_config(cfg, split="train", stats=stats)
    assert ds.half_life_days == 3.0


def test_from_config_reads_temperature_tau_and_all_fields(data_root, stats):
    """from_config propagates temperature_tau and non-default values of all other DataConfig fields."""
    from kit_v1.config import DataConfig

    cfg = DataConfig(data_root=str(data_root), Lc=LC, Lh=LH,
                     temperature_tau=0.7, trunc_prob=0.11, trunc_min=17,
                     soft_clip_c=5.5, per_inst_cap=9, cache_max_inst=33,
                     **SPLIT_DATES)
    ds = KlineWindowDataset.from_config(cfg, split="train", stats=stats)
    assert ds.tau == 0.7
    assert ds.trunc_prob == 0.11
    assert ds.trunc_min == 17
    assert ds.soft_clip_c == 5.5
    assert ds.per_inst_cap == 9
    assert ds.cache_max_inst == 33


# ---------------------------------------------------------------------------
# traversal mode (temperature_tau=1.0): every window is seen exactly once per epoch
# ---------------------------------------------------------------------------

def _make_ex_ds(data_root, stats, gs=8, **kw):
    return _make_ds(data_root, stats, tau=1.0, group_size=gs, **kw)


def _epoch_identities(ds, epoch=0):
    """Collect the window identity (instrument_id, scale, start_ts) of all samples in one epoch."""
    n = ds.exhaustive_epoch_len
    out = []
    for i in range(epoch * n, (epoch + 1) * n):
        s = ds[i]
        out.append((s["instrument_id"], int(s["scale"]), int(s["start_ts"])))
    return out


def test_exhaustive_exact_once_per_epoch(data_root, stats):
    """tau=1.0: windows within one epoch do not repeat; the first two epochs have the same set in different order.

    Note: start_ts is the first valid bar (including truncation padding offset), so trunc_prob=0 is used
    to make start_ts equal the window start timestamp (a sufficient representation of window identity).
    """
    ds = _make_ex_ds(data_root, stats, trunc_prob=0.0, timescales=["1d"])
    assert ds._exhaustive and ds.exhaustive_epoch_len > 0
    assert ds.exhaustive_epoch_len % ds.group_size == 0
    e0 = _epoch_identities(ds, epoch=0)
    assert len(set(e0)) == len(e0)              # each seen exactly once (no duplicates)
    e1 = _epoch_identities(ds, epoch=1)
    assert len(set(e1)) == len(e1)
    # tail rotation: the two epoch sets overlap heavily (tail-block rotation differences < gs x number of scales allowed), but the order differs
    assert len(set(e0) & set(e1)) >= len(e0) - ds.group_size * len(ds._ex_scales)
    assert e0 != e1                             # shuffle seed changes every epoch


def test_exhaustive_block_scale_homogeneous_and_pure(data_root, stats):
    """Same scale within a batch: scale is consistent within any gs-aligned block; (seed,index) is a pure function:
    rebuilding the dataset gives bit-identical samples at the same index; both scales are covered."""
    ds = _make_ex_ds(data_root, stats)
    gs = ds.group_size
    seen_scales = set()
    for b in range(0, 12):                       # sample the first 12 blocks + a cross-epoch block
        scales = {int(ds[b * gs + j]["scale"]) for j in range(gs)}
        assert len(scales) == 1, f"block {b} mixes scales: {scales}"
        seen_scales |= scales
    n = ds.exhaustive_epoch_len
    scales2 = {int(ds[n + j]["scale"]) for j in range(gs)}   # first block of the second epoch
    assert len(scales2) == 1
    # the synthetic tree has two scales, 1d/1h; both must appear within one epoch (window share > 0)
    all_scales = {int(ds[b * gs]["scale"]) for b in range(int(ds._ex_block_cum[-1]))}
    assert len(all_scales) == len(ds._ex_scales) == 2
    # pure function: a new instance is bit-identical at the same index
    ds2 = _make_ex_ds(data_root, stats)
    for i in (0, 7, ds.exhaustive_epoch_len + 3):
        a, b_ = ds[i], ds2[i]
        assert a["instrument_id"] == b_["instrument_id"]
        assert torch.equal(a["x"], b_["x"]) and torch.equal(a["start_ts"], b_["start_ts"])


def test_exhaustive_tgt_event_free_and_fallbacks(data_root, stats):
    """Enumeration pre-filter: no sample has events in its tgt segment (the synthetic tree has suspension gaps);
    tau=1.0 with group_round_robin=True (validation side) / group_size=0 (evaluation side)
    does not trigger traversal mode; tau!=1 does not either."""
    ds = _make_ex_ds(data_root, stats)
    # tgt event pre-filter: directly check the raw event slice of every window in the enumeration table
    for scale in ds._ex_scales:
        Lc, Lh = ds.window_for(scale)
        for w in range(0, len(ds._ex_start[scale]),
                       max(1, len(ds._ex_start[scale]) // 50)):
            key = ds._inst_list[int(ds._ex_series[scale][w])]
            ser = ds._load_series(key)
            s = int(ds._ex_start[scale][w])
            assert not np.any(ser.event[s + Lc: s + Lc + Lh] != 0)
    assert not _make_ds(data_root, stats, tau=1.0, group_size=8,
                        group_round_robin=True)._exhaustive
    assert not _make_ds(data_root, stats, tau=1.0)._exhaustive        # group_size=0
    assert not _make_ds(data_root, stats, tau=0.9, group_size=8)._exhaustive


# ---------------------------------------------------------------------------
# slice loading (data.ema_warmup_halflives > 0): equivalence with whole-series preprocessing
# ---------------------------------------------------------------------------
def test_slice_loading_equivalence(data_root, stats):
    """Slice loading vs whole-series loading: **bit-identical** except for the volume feature v, whose deviation is bounded.

    The slice path computes features/normalization/calendar/events only from start-warm up to start+L (warm =
    ema_warmup_halflives x volume EMA half-life). Therefore:
      - clock/sess/dow/month/yday/event/pad_mask/loss_mask/start_ts and identity fields are
        bit-identical (calendar and events are local quantities; events align via prev_ts);
      - the four price channels r_gap/r_body/r_up/r_dn of x are bit-identical (r_gap needs only the previous close,
        which warm>=1 guarantees is included);
      - the volume channel v of x deviates only because of the different EMA warmup length; residual weight 2^-warmup.
    It also checks the RNG stream is unchanged: the same (seed,index) still draws the same series/start/truncation.
    """
    ds_new = _make_ds(data_root, stats, ema_warmup_halflives=12.0, epoch_size=64)
    ds_full = _make_ds(data_root, stats, ema_warmup_halflives=-1.0, epoch_size=64)
    i_price = [FEATURE_NAMES.index(n) for n in ("r_gap", "r_body", "r_up", "r_dn")]
    i_v = FEATURE_NAMES.index("v")
    max_vdiff = 0.0
    for i in range(24):
        a, b = ds_new[i], ds_full[i]
        assert a["instrument_id"] == b["instrument_id"], i
        for key in ("clock", "sess", "dow", "month", "yday", "event",
                    "pad_mask", "loss_mask", "market", "sector", "inst",
                    "scale", "start_ts"):
            assert torch.equal(a[key], b[key]), f"index={i} field {key} mismatch"
        xa, xb = a["x"].numpy(), b["x"].numpy()
        np.testing.assert_array_equal(xa[:, i_price], xb[:, i_price],
                                      err_msg=f"index={i} price channels should be bit-identical")
        max_vdiff = max(max_vdiff, float(np.abs(xa[:, i_v] - xb[:, i_v]).max()))
    # v channel: the deviation from warmup truncation should be far below the scale of v itself (value range O(1) after soft-clip)
    assert max_vdiff < 0.05, f"v channel deviation too large: {max_vdiff}"


def test_slice_loading_window_events_match_full_series(data_root, stats):
    """Slices of _window_events (timestamps only) are bit-identical to detect_events on the whole series."""
    ds = _make_ds(data_root, stats, ema_warmup_halflives=12.0)
    for key in ds._inst_list[:3]:
        Lc, Lh = ds.window_for(key[1])
        L = Lc + Lh
        idx = ds._load_index(key)
        ser = ds._load_series(key)
        np.testing.assert_array_equal(idx.ts_ns, ser.ts_epoch * 1_000_000_000)
        assert (idx.lo, idx.hi) == (ser.lo, ser.hi)
        for s in (0, idx.lo, max(idx.lo, idx.hi - L - 1)):
            if s + L > len(idx.ts_ns):
                continue
            np.testing.assert_array_equal(
                ds._window_events(key, idx, s, L), ser.event[s:s + L],
                err_msg=f"{key} s={s} window events differ from the full series")


def test_slice_loading_caches_index_not_full_series(data_root, stats):
    """The slice path fills only a lightweight index cache (bounded by cache_max_inst) and does not keep whole series resident."""
    ds = _make_ds(data_root, stats, ema_warmup_halflives=12.0, cache_max_inst=2)
    for i in range(12):
        ds[i]
    assert len(ds._series_cache) == 0           # slice loading does not cache whole series
    assert 0 < len(ds._index_cache) <= 2        # index cache is bounded by cap
    # the whole-series path uses the series cache
    ds_full = _make_ds(data_root, stats, ema_warmup_halflives=0.0, cache_max_inst=2)
    for i in range(12):
        ds_full[i]
    assert 0 < len(ds_full._series_cache) <= 2
    assert len(ds_full._index_cache) == 0
