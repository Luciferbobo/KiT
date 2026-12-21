"""Integration tests for the training subsystem (CPU + tiny preset + synthetic data)."""
from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from kit_v1.config import get_config
from kit_v1.data.normalize import fit_stats, save_stats
from kit_v1.data.synthetic import generate_synthetic_tree
from kit_v1.train.distributed import DistContext
from kit_v1.train.ema import EMA
from kit_v1.train.lr_schedule import wsd_lambda
from kit_v1.train.trainer import Trainer, apply_cond_dropout


# ---------------------------------------------------------------------------
# fixtures: synthetic data tree + stats (module scope, shared across tests)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def data_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("train_synth")
    generate_synthetic_tree(root, seed=123)
    return root


@pytest.fixture(scope="module")
def stats_path(data_root):
    stats = fit_stats(data_root, train_end="2023-12-31", half_life_days=5.0)
    path = data_root / "stats.json"
    save_stats(stats, path)
    return path


def _tiny_cfg(data_root: Path, stats_path: Path, out_dir: Path, **train_over):
    """tiny preset + synthetic data paths + test-friendly training overrides."""
    cfg = get_config("tiny")
    cfg.data.data_root = str(data_root)
    cfg.data.stats_path = str(stats_path)
    cfg.train.out_dir = str(out_dir)
    cfg.train.val_every = 0
    cfg.train.ckpt_every = 0
    cfg.train.log_every = 0
    for k, v in train_over.items():
        setattr(cfg.train, k, v)
    return cfg


def _cpu_ctx() -> DistContext:
    return DistContext(rank=0, world_size=1, local_rank=0,
                       device=torch.device("cpu"))


# ---------------------------------------------------------------------------
# WSD schedule
# ---------------------------------------------------------------------------

def test_wsd_schedule_shape():
    """warmup=10, total=100, decay_frac=0.2, min_ratio=0.05: shape and endpoints of the three phases."""
    warmup, total, frac, min_ratio = 10, 100, 0.2, 0.05
    curve = [wsd_lambda(s, warmup, total, frac, min_ratio) for s in range(total)]
    # warmup phase: rises linearly to 1 (1/10 at the first step, exactly 1 at the last)
    assert math.isclose(curve[0], 0.1, rel_tol=1e-9)
    assert math.isclose(curve[4], 0.5, rel_tol=1e-9)
    assert math.isclose(curve[9], 1.0, rel_tol=1e-9)
    for s in range(1, warmup):
        assert curve[s] > curve[s - 1]                      # strictly increasing
    # constant phase: steps 10..79 stay at 1 (decay_start = 100 - 20 = 80)
    assert all(c == 1.0 for c in curve[10:80])
    # decay phase: decreases linearly to min_ratio (exactly min_ratio at the last step)
    for s in range(81, 100):
        assert curve[s] < curve[s - 1]                      # strictly decreasing
    assert math.isclose(curve[99], min_ratio, rel_tol=1e-9)
    # check linearity at the decay midpoint: step 89 has completed 10/20 -> 1 + (0.05-1)*0.5
    assert math.isclose(curve[89], 1.0 + (min_ratio - 1.0) * 0.5, rel_tol=1e-9)


def test_two_stage_lr_schedule():
    """Two-stage lr (lr_drop_step>0 replaces WSD): warmup is kept; the first stage stays at 1;
    from drop_step on it stays at drop_ratio through the last step (no final decay); LambdaLR replay
    (resume semantics) matches step-by-step advancement."""
    from kit_v1.train.lr_schedule import build_lr_scheduler, two_stage_lambda

    warmup, drop, total, ratio = 4, 10, 20, 0.1
    curve = [two_stage_lambda(s, warmup, drop, ratio) for s in range(total)]
    assert math.isclose(curve[0], 0.25, rel_tol=1e-9)         # first warmup step 1/4
    assert math.isclose(curve[3], 1.0, rel_tol=1e-9)          # last warmup step is exactly 1
    assert all(c == 1.0 for c in curve[4:10])                 # first stage stays at peak
    assert all(math.isclose(c, ratio, rel_tol=1e-9) for c in curve[10:])
    assert math.isclose(curve[-1], ratio, rel_tol=1e-9)       # no decay at the last step

    # LambdaLR wrapper + replay (resume) consistency: peak 1e-4 -> later stage 1e-5
    peak = 1e-4
    opt = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=peak)
    sch = build_lr_scheduler(opt, warmup, total, 0.2, 1e-5, peak,
                             drop_step=drop, drop_ratio=ratio)
    lrs = []
    for _ in range(total):
        lrs.append(sch.get_last_lr()[0])
        opt.step()
        sch.step()
    assert math.isclose(lrs[5], peak, rel_tol=1e-9)
    assert math.isclose(lrs[12], peak * ratio, rel_tol=1e-9)
    assert math.isclose(lrs[-1], peak * ratio, rel_tol=1e-9)
    opt2 = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=peak)
    sch2 = build_lr_scheduler(opt2, warmup, total, 0.2, 1e-5, peak,
                              drop_step=drop, drop_ratio=ratio)
    for _ in range(12):
        opt2.step()
        sch2.step()
    assert math.isclose(sch2.get_last_lr()[0], lrs[12], rel_tol=1e-12)


# ---------------------------------------------------------------------------
# EMA
# ---------------------------------------------------------------------------

def test_ema_update_between_old_and_new():
    """After update the shadow weights lie strictly between the old shadow and the new params (convex combination)."""
    torch.manual_seed(0)
    model = nn.Linear(4, 4)
    ema = EMA(model, decay=0.9)
    old_shadow = {k: v.clone() for k, v in ema.shadow.items()}
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.0)   # ensure new params are everywhere larger than the old shadow
    ema.update(model)
    for name, p in model.named_parameters():
        s = ema.shadow[name]
        assert torch.all(s > old_shadow[name])
        assert torch.all(s < p)
        # exact formula: 0.9*old + 0.1*new
        assert torch.allclose(s, 0.9 * old_shadow[name] + 0.1 * p, atol=1e-6)
        assert s.dtype == torch.float32   # shadow is always fp32


def test_ema_store_copy_restore():
    """Model params are unchanged after a store/copy_to/restore round trip."""
    torch.manual_seed(1)
    model = nn.Linear(3, 3)
    ema = EMA(model, decay=0.5)
    with torch.no_grad():
        for p in model.parameters():
            p.mul_(2.0)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    ema.store(model)
    ema.copy_to(model)     # swap in shadow weights (!= current params)
    assert not torch.allclose(model.weight, before["weight"])
    ema.restore(model)
    for k, v in model.state_dict().items():
        assert torch.equal(v, before[k])


# ---------------------------------------------------------------------------
# tiny training for 30 steps: loss should decrease
# ---------------------------------------------------------------------------

def test_tiny_training_loss_decreases(data_root, stats_path, tmp_path):
    cfg = _tiny_cfg(data_root, stats_path, tmp_path / "run",
                    total_steps=30, lr=3e-3)
    trainer = Trainer(cfg, _cpu_ctx())
    losses = trainer.train()
    assert len(losses) == 30
    assert all(math.isfinite(v) for v in losses)
    first, second = losses[:15], losses[15:]
    assert sum(second) / len(second) < sum(first) / len(first)


# ---------------------------------------------------------------------------
# resume from checkpoint: identical to uninterrupted training
# ---------------------------------------------------------------------------

def test_resume_exact_equivalence(data_root, stats_path, tmp_path):
    # A: train 10 steps continuously
    cfg_a = _tiny_cfg(data_root, stats_path, tmp_path / "run_a",
                      total_steps=10, lr=1e-3)
    trainer_a = Trainer(cfg_a, _cpu_ctx())
    losses_a = trainer_a.train()

    # B1: train 5 steps and save
    cfg_b = _tiny_cfg(data_root, stats_path, tmp_path / "run_b",
                      total_steps=5, lr=1e-3, ckpt_every=5)
    trainer_b1 = Trainer(cfg_b, _cpu_ctx())
    losses_b1 = trainer_b1.train()
    ckpt = Path(cfg_b.train.out_dir) / "ckpt" / "step_5.pt"
    assert ckpt.exists()

    # checkpoint contract: key names agree with the inference side
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    for key in ("step", "config", "model", "ema", "optimizer",
                "scheduler", "rng", "trainer_generator"):
        assert key in state, f"checkpoint missing expected key: {key}"
    assert state["step"] == 5
    assert "last_step" in state["scheduler"]

    # B2: resume and train up to step 10
    cfg_b2 = _tiny_cfg(data_root, stats_path, tmp_path / "run_b2",
                       total_steps=10, lr=1e-3, resume=str(ckpt))
    trainer_b2 = Trainer(cfg_b2, _cpu_ctx())
    losses_b2 = trainer_b2.train()

    # per-step losses match (first 5 steps vs A first 5; resumed 5 steps vs A last 5)
    assert losses_b1 == pytest.approx(losses_a[:5], rel=0, abs=0)
    assert losses_b2 == pytest.approx(losses_a[5:], rel=0, abs=0)

    # final params are exactly equal (bit level)
    sd_a = trainer_a._unwrapped.state_dict()
    sd_b = trainer_b2._unwrapped.state_dict()
    assert sd_a.keys() == sd_b.keys()
    for k in sd_a:
        assert torch.equal(sd_a[k], sd_b[k]), f"param mismatch: {k}"
    # EMA shadow is also exactly equal
    for k in trainer_a.ema.shadow:
        assert torch.equal(trainer_a.ema.shadow[k], trainer_b2.ema.shadow[k])


# ---------------------------------------------------------------------------
# resume protocol drift warning: changing micro_batch must warn on resume and training must continue
# ---------------------------------------------------------------------------

def test_resume_protocol_drift_warning(data_root, stats_path, tmp_path, capsys):
    # train 3 steps and save ckpt (tiny: global_batch=8, micro_batch=8, world=1 => accum=1)
    cfg1 = _tiny_cfg(data_root, stats_path, tmp_path / "drift_a",
                     total_steps=3, ckpt_every=3)
    Trainer(cfg1, _cpu_ctx()).train()
    ckpt = Path(cfg1.train.out_dir) / "ckpt" / "step_3.pt"
    assert ckpt.exists()

    # ckpt carries the training-protocol fingerprint keys
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    assert state["world_size"] == 1 and state["accum"] == 1
    assert state["global_batch"] == 8

    # resume after changing micro_batch=4: accum 1 -> 2 must trigger a prominent warning
    capsys.readouterr()   # clear existing output
    cfg2 = _tiny_cfg(data_root, stats_path, tmp_path / "drift_b",
                     total_steps=5, micro_batch=4, resume=str(ckpt))
    trainer2 = Trainer(cfg2, _cpu_ctx())
    out = capsys.readouterr().out
    assert "resume protocol drift warning" in out
    assert "accum: ckpt old value=1 -> current new value=2" in out
    assert "no longer aligns bit-for-bit" in out

    # the warning does not block: training continues to step 5 and completes normally
    losses = trainer2.train()
    assert len(losses) == 2
    assert all(math.isfinite(v) for v in losses)


# ---------------------------------------------------------------------------
# conditional dropout
# ---------------------------------------------------------------------------

def test_cond_dropout_statistics():
    """Trigger rate is close to the set value; when all conditions trigger, all four ids are 0 together."""
    B = 20000
    cond = {
        "market": torch.ones(B, dtype=torch.long),
        "sector": torch.full((B,), 7, dtype=torch.long),
        "inst": torch.full((B,), 42, dtype=torch.long),
        "scale": torch.full((B,), 3, dtype=torch.long),
    }
    g = torch.Generator().manual_seed(2024)
    out = apply_cond_dropout(cond, inst_dropout=0.1, allcond_dropout=0.05,
                             generator=g)

    # the original dict is not modified in place
    assert torch.all(cond["inst"] == 42) and torch.all(cond["market"] == 1)

    all_null = out["market"] == 0                         # rows where all conditions triggered
    frac_all = float(all_null.float().mean())
    assert abs(frac_all - 0.05) < 0.01
    # when all conditions trigger, the four ids are 0 together
    for k in ("market", "sector", "inst", "scale"):
        assert torch.all(out[k][all_null] == 0)

    # total inst-zeroing rate = 1 - 0.9*0.95 = 0.145 (the two dropouts stack independently)
    frac_inst = float((out["inst"] == 0).float().mean())
    assert abs(frac_inst - 0.145) < 0.015
    # inst dropout triggering alone (non-all-condition rows): inst and sector are zeroed together,
    # while market/scale keep their original values
    only_inst = (out["inst"] == 0) & ~all_null
    frac_only = float(only_inst.float().mean())
    assert abs(frac_only - 0.1 * 0.95) < 0.015
    assert torch.all(out["sector"][only_inst] == 0)
    assert torch.all(out["market"][only_inst] == 1)
    assert torch.all(out["scale"][only_inst] == 3)
    # untriggered rows all keep their original values
    untouched = (out["inst"] != 0)
    assert torch.all(out["sector"][untouched] == 7)


# ---------------------------------------------------------------------------
# history dropout (training support for history-CFG)
# ---------------------------------------------------------------------------

def test_hist_dropout_rate_and_representation():
    """hist_dropout=0.5 triggers at a rate of about 0.5; a hit sample is cleared to the unique "no history"
    representation: ctx-segment pad_mask all False, all seven per-bar inputs zero, tgt segment unaffected;
    independent of identity dropout (co-occurrence supports composing the two CFGs)."""
    B, Lc, Lh = 20000, 6, 2
    L = Lc + Lh
    g0 = torch.Generator().manual_seed(11)
    cond = {
        "clock": torch.randn(B, L, 16, generator=g0),
        "sess": torch.rand(B, L, 2, generator=g0),
        "dow": torch.randint(1, 5, (B, L), generator=g0),
        "event": torch.randint(1, 3, (B, L), generator=g0),
        "month": torch.randint(1, 12, (B, L), generator=g0),
        "yday": torch.rand(B, L, 8, generator=g0) * 2 - 1,
        "market": torch.ones(B, dtype=torch.long),
        "sector": torch.full((B,), 7, dtype=torch.long),
        "inst": torch.full((B,), 42, dtype=torch.long),
        "scale": torch.full((B,), 3, dtype=torch.long),
        "pad_mask": torch.ones(B, L, dtype=torch.bool),
    }
    x = torch.randn(B, L, 5, generator=g0)
    x_orig = x.clone()
    g = torch.Generator().manual_seed(2025)
    out, x_out = apply_cond_dropout(cond, inst_dropout=0.5, allcond_dropout=0.0,
                                    generator=g, hist_dropout=0.5, x=x, Lc=Lc)

    # the original tensors are not modified in place (clone semantics)
    assert torch.all(cond["pad_mask"]) and torch.equal(x, x_orig)

    hit = ~out["pad_mask"][:, 0]                    # ctx first position False = hit row
    frac = float(hit.float().mean())
    assert abs(frac - 0.5) < 0.02                   # trigger rate ~ 0.5

    # hit samples: ctx-segment pad_mask all False, all seven per-bar inputs zero
    assert torch.all(~out["pad_mask"][hit][:, :Lc])
    assert torch.all(x_out[hit][:, :Lc] == 0.0)
    for k in ("clock", "sess", "dow", "event", "month", "yday"):
        assert torch.all(out[k][hit][:, :Lc] == 0), k
        # non-hit samples keep their original values
        assert torch.equal(out[k][~hit], cond[k][~hit]), k
    # tgt segment is unaffected (including hit samples); loss_mask does not pass through this function, so it is naturally unchanged
    assert torch.equal(x_out[:, Lc:], x[:, Lc:])
    assert torch.all(out["pad_mask"][:, Lc:])
    for k in ("clock", "dow", "month"):
        assert torch.equal(out[k][:, Lc:], cond[k][:, Lc:]), k
    assert torch.equal(x_out[~hit], x[~hit])

    # independent of identity dropout: joint hit rate ~ 0.5*0.5 (no-history x no-identity co-occurrence)
    joint = hit & (out["inst"] == 0)
    assert abs(float(joint.float().mean()) - 0.25) < 0.02


# ---------------------------------------------------------------------------
# pre-training aggregation hook (data.raw_1m_root, scripts/train.py maybe_aggregate_real_data)
# ---------------------------------------------------------------------------

def test_aggregation_hook_with_stub(tmp_path, monkeypatch):
    """Aggregation hook contract (aggregate_tree is replaced by a stub, no real aggregation module needed):
    non-empty raw_1m_root -> stub is called (args passed with the agreed signature), stats auto-fitted,
    training runs 2 steps normally once the data_root tree is ready; empty raw_1m_root -> stub is not called."""
    import sys
    import types

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    try:
        from train import maybe_aggregate_real_data
    finally:
        sys.path.pop(0)

    calls = []

    def stub_aggregate_tree(src_root, dst_root, timescales, instruments=None,
                            workers=8, force=False, market="ashare"):
        calls.append(dict(src_root=src_root, dst_root=dst_root,
                          timescales=list(timescales), workers=workers))
        # simulate aggregation output: a contract data tree (layout/fields match real aggregation output)
        generate_synthetic_tree(Path(dst_root), seed=123)
        return {"instruments": 4, "written": 8, "skipped": 0}

    mod = types.ModuleType("kit_v1.data.aggregate")
    mod.aggregate_tree = stub_aggregate_tree
    monkeypatch.setitem(sys.modules, "kit_v1.data.aggregate", mod)

    # (a) non-empty raw_1m_root: stub is called with args passed per the contract
    agg_root = tmp_path / "tmp_agg"
    cfg = _tiny_cfg(agg_root, agg_root / "stats.json", tmp_path / "run",
                    total_steps=2)
    cfg.data.raw_1m_root = str(tmp_path / "raw_1m")   # stub does not read the source, only checks the passed args
    cfg.data.agg_timescales = "1m,5m,15m,30m,1h,2h,1d"
    cfg.data.agg_workers = 2
    ctx = _cpu_ctx()
    maybe_aggregate_real_data(cfg, ctx)
    assert len(calls) == 1
    assert calls[0]["src_root"] == str(tmp_path / "raw_1m")
    assert calls[0]["dst_root"] == str(agg_root)       # dst = temporary data_root tree
    assert calls[0]["timescales"] == ["1m", "5m", "15m", "30m", "1h", "2h", "1d"]
    assert calls[0]["workers"] == 2
    # hook auto-fits stats (<data_root>/stats.json missing -> fit + save)
    assert (agg_root / "stats.json").exists()
    # once the data_root tree is ready: the existing Trainer path trains 2 steps normally
    losses = Trainer(cfg, ctx).train()
    assert len(losses) == 2 and all(math.isfinite(v) for v in losses)

    # second call (resumable semantics live inside the aggregation module): stats already exist -> no refit,
    # but aggregate_tree is still called (the module skips existing outputs internally)
    mtime = (agg_root / "stats.json").stat().st_mtime_ns
    maybe_aggregate_real_data(cfg, ctx)
    assert len(calls) == 2
    assert (agg_root / "stats.json").stat().st_mtime_ns == mtime

    # (b) empty raw_1m_root: stub is not called, hook returns directly
    calls.clear()
    cfg2 = _tiny_cfg(agg_root, agg_root / "stats.json", tmp_path / "run2",
                     total_steps=2)
    assert cfg2.data.raw_1m_root == ""
    maybe_aggregate_real_data(cfg2, _cpu_ctx())
    assert calls == []

    # (c) non-empty raw_1m_root but empty data_root: clear error
    cfg3 = get_config("tiny")
    cfg3.data.raw_1m_root = "/some/src"
    with pytest.raises(ValueError, match="data.data_root"):
        maybe_aggregate_real_data(cfg3, _cpu_ctx())


def test_aggregation_hook_multicard_guard(tmp_path, monkeypatch):
    """Multi-GPU guard: with world_size>1 + non-empty raw_1m_root, an unready aggregated tree
    (data_root missing or stats.json absent) must raise RuntimeError pointing to the offline flow;
    passes when tree and stats are both present; world_size=1 aggregates and fits stats itself."""
    import sys
    import types

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    try:
        from train import maybe_aggregate_real_data
    finally:
        sys.path.pop(0)

    calls = []

    def stub_aggregate_tree(src_root, dst_root, timescales, instruments=None,
                            workers=8, force=False, market="ashare"):
        calls.append(dst_root)
        generate_synthetic_tree(Path(dst_root), seed=123)
        return {"instruments": 4, "written": 0, "skipped": 8}

    mod = types.ModuleType("kit_v1.data.aggregate")
    mod.aggregate_tree = stub_aggregate_tree
    monkeypatch.setitem(sys.modules, "kit_v1.data.aggregate", mod)

    def _cfg(data_root: Path) -> object:
        cfg = _tiny_cfg(data_root, "", tmp_path / "run", total_steps=2)
        cfg.data.stats_path = ""
        cfg.data.raw_1m_root = str(tmp_path / "raw_1m")
        return cfg

    ctx2 = DistContext(rank=0, world_size=2, local_rank=0,
                       device=torch.device("cpu"))
    assert ctx2.is_master

    # (a) world_size=2 + data_root missing -> RuntimeError (points to offline aggregation)
    with pytest.raises(RuntimeError, match="offline"):
        maybe_aggregate_real_data(_cfg(tmp_path / "absent_root"), ctx2)
    assert calls == []                       # guard intercepts before aggregation

    # (b) tree exists but stats.json missing -> also rejected
    half_ready = tmp_path / "half_ready"
    generate_synthetic_tree(half_ready, seed=123)
    assert not (half_ready / "stats.json").exists()
    with pytest.raises(RuntimeError, match="aggregate.py"):
        maybe_aggregate_real_data(_cfg(half_ready), ctx2)
    assert calls == []

    # (c) tree and stats both present -> allowed (aggregation fully skipped, passes in seconds)
    from kit_v1.data.normalize import fit_stats, save_stats
    ready = tmp_path / "ready"
    generate_synthetic_tree(ready, seed=123)
    save_stats(fit_stats(ready, train_end="2023-12-31"), ready / "stats.json")
    cfg_ok = _cfg(ready)
    maybe_aggregate_real_data(cfg_ok, ctx2)
    assert calls == [str(ready)]
    assert cfg_ok.data.stats_path == str(ready / "stats.json")

    # (d) world_size=1: an empty data_root raises no error, aggregation + stats fitting run
    calls.clear()
    fresh = tmp_path / "fresh"
    cfg1 = _cfg(fresh)
    maybe_aggregate_real_data(cfg1, _cpu_ctx())
    assert calls == [str(fresh)]
    assert (fresh / "stats.json").exists()   # hook auto-fits stats
