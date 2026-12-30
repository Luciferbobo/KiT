#!/usr/bin/env python
"""Paired Return RankIC of two Euler step counts, from infer_for_eval.py results.

Run infer_for_eval.py with the same --seed and --paths 16 for each step count, one output directory per seed:
  <results>/seed<seed>/raw/<scale>/<scale>_<YYYYMMDD>_k16_s<steps>.npz
The initial noise depends only on the seed, so both step counts start from the same noise for every stock and path.
K = 1, 2, 4, 8 use the disjoint groups of K paths inside the 16 (their RankIC is averaged), so they need no extra runs.

Return follows cal_metrics.py: the sum of per-bar log returns over Lh, averaged over paths; Spearman across stocks at
each anchor; anchors averaged within a scale; "ALL" weights the scales equally.

Output: compare_steps.csv (per scale and K), compare_steps_by_anchor.csv and compare_steps_paths.csv.
  diff      steps_b minus steps_a, averaged over seeds and anchors
  t         diff / its standard error across anchors (seeds averaged first); anchors are few, so read it as a rough guide
  lo, hi    95% interval, resampling calendar weeks jointly for all scales
  wins      share of anchors where steps_b is higher
  sd_a/b    standard deviation of the scale's RankIC across seeds
  same_rank Spearman correlation between the two predictions

compare_steps_paths.csv pools the paths of all seeds and shows how the correlation grows with the number of paths:
  pearson, rankic  measured with K paths, averaged over disjoint groups
  formula          rho_1 * sqrt(K / (1 + (K-1) r)), where rho_1 is the mean correlation of one path with the outcome and
                   r the mean correlation between two paths across stocks; K = inf gives rho_1 / sqrt(r)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cal_metrics import SCALES, find_files, spearman  # noqa: E402

PATHS = (1, 2, 4, 8, 16)


def grouped(bar_ret: np.ndarray, k: int) -> np.ndarray:
    """[N,16,Lh] per-bar log returns -> [N,16/k] predicted Return of each disjoint group of k paths."""
    total = bar_ret.astype(np.float64).sum(-1)
    return total.reshape(len(total), -1, k).mean(-1)


def collect(results: Path, a: int, b: int) -> pd.DataFrame:
    rows = []
    for folder in sorted(results.glob("seed*")):
        files = {s: {(f[0], f[1]): f[4] for f in find_files(folder / "raw", max(PATHS), s)} for s in (a, b)}
        if files[a].keys() != files[b].keys():
            raise SystemExit(f"{folder.name}: the two step counts cover different anchors")
        for (scale, date), path in files[a].items():
            with np.load(path) as x, np.load(files[b][scale, date]) as y:
                if not (np.array_equal(x["inst"], y["inst"]) and np.array_equal(x["act_bar_ret"], y["act_bar_ret"])):
                    raise SystemExit(f"{path.name}: stocks or labels differ between step counts")
                actual = x["act_bar_ret"].astype(np.float64).sum(-1)
                bars = {a: x["pred_bar_ret"], b: y["pred_bar_ret"]}
            for k in PATHS:
                pred = {s: grouped(bars[s], k) for s in (a, b)}
                ic = {s: np.mean([spearman(p, actual) for p in pred[s].T]) for s in (a, b)}
                same = np.mean([spearman(p, q) for p, q in zip(pred[a].T, pred[b].T)])
                rows.append((folder.name, scale, pd.Timestamp(date), len(actual), k, ic[a], ic[b], same))
    return pd.DataFrame(rows, columns=["seed", "scale", "anchor", "n", "k", "a", "b", "same_rank"])


def path_curve(results: Path, steps: int) -> pd.DataFrame:
    """Correlation with the outcome against the number of paths, all seeds pooled, averaged over anchors."""
    paths, outcome = {}, {}
    for folder in sorted(results.glob("seed*")):
        for scale, date, *_, path in find_files(folder / "raw", max(PATHS), steps):
            with np.load(path) as x:
                paths.setdefault((scale, date), []).append(x["pred_bar_ret"].astype(np.float64).sum(-1))
                outcome[scale, date] = x["act_bar_ret"].astype(np.float64).sum(-1)
    rows = []
    for (scale, date), parts in paths.items():
        total, actual = np.concatenate(parts, axis=1), outcome[scale, date]
        n = total.shape[1]
        r = (np.corrcoef(total.T).sum() - n) / (n * (n - 1))
        rho = np.mean([np.corrcoef(p, actual)[0, 1] for p in total.T])
        for k in dict.fromkeys((*PATHS, n)):
            groups = total.reshape(len(total), -1, k).mean(-1).T
            rows.append((scale, date, steps, k, np.mean([np.corrcoef(g, actual)[0, 1] for g in groups]),
                         rho * (k / (1 + (k - 1) * r)) ** 0.5, np.mean([spearman(g, actual) for g in groups]), r))
        rows.append((scale, date, steps, np.inf, np.nan, rho / r ** 0.5, np.nan, r))
    table = pd.DataFrame(rows, columns=["scale", "anchor", "steps", "k", "pearson", "formula", "rankic", "r"])
    return table.groupby(["scale", "steps", "k"], as_index=False)[["pearson", "formula", "rankic", "r"]].mean()


def interval(table: pd.DataFrame, draws: int = 10000) -> dict[str, tuple[float, float]]:
    """Week-block bootstrap of the mean difference per scale and for the equal-weight average of scales."""
    week = table.anchor.dt.to_period("W")
    weeks, scales = sorted(week.unique()), [s for s in SCALES if s in set(table.scale)]
    total, count = np.zeros((len(scales), len(weeks))), np.zeros((len(scales), len(weeks)))
    for scale, w, value in zip(table.scale, week, table.b - table.a):
        total[scales.index(scale), weeks.index(w)] += value
        count[scales.index(scale), weeks.index(w)] += 1
    pick = np.random.default_rng(0).integers(0, len(weeks), (draws, len(weeks)))
    n = count[:, pick].sum(-1)
    means = np.divide(total[:, pick].sum(-1), n, out=np.full(n.shape, np.nan), where=n > 0)
    out = {s: tuple(np.nanpercentile(m, [2.5, 97.5])) for s, m in zip(scales, means)}
    out["ALL"] = tuple(np.nanpercentile(means.mean(0), [2.5, 97.5]))   # draws that miss a scale are left out
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Paired Return RankIC of two Euler step counts")
    ap.add_argument("--results", type=Path, required=True, help="directory with seed*/raw")
    ap.add_argument("--steps", type=int, nargs=2, default=(32, 1), metavar=("A", "B"))
    ap.add_argument("--overlapping", action="store_true",
                    help="anchors are closer than the horizon (--anchor-stride 1): leave t and the interval empty")
    args = ap.parse_args()
    a, b = args.steps

    table = collect(args.results, a, b)
    seeds = table.seed.nunique()
    out = []
    for k, part in table.groupby("k"):
        anchor = part.groupby(["scale", "anchor"], as_index=False)[["n", "a", "b", "same_rank"]].mean()
        by_seed = part.groupby(["seed", "scale"])[["a", "b"]].mean()
        ranges = interval(anchor)
        for scale in [s for s in SCALES if s in set(anchor.scale)]:
            q = anchor[anchor.scale == scale]
            d = q.b - q.a
            sd = by_seed.xs(scale, level="scale").std(ddof=1)
            out.append({"scale": scale, "k": k, "anchors": len(q), "a": q.a.mean(), "b": q.b.mean(), "diff": d.mean(),
                        "t": d.mean() / (d.std(ddof=1) / len(d) ** 0.5), "lo": ranges[scale][0], "hi": ranges[scale][1],
                        "wins": (d > 0).mean(), "sd_a": sd.a, "sd_b": sd.b, "same_rank": q.same_rank.mean()})
        rows = pd.DataFrame([r for r in out if r["k"] == k])
        sd = by_seed.groupby("seed").mean().std(ddof=1)
        out.append({"scale": "ALL", "k": k, "anchors": rows.anchors.sum(), "a": rows.a.mean(), "b": rows.b.mean(),
                    "diff": rows["diff"].mean(), "t": np.nan, "lo": ranges["ALL"][0], "hi": ranges["ALL"][1],
                    "wins": rows.wins.mean(), "sd_a": sd.a, "sd_b": sd.b, "same_rank": rows.same_rank.mean()})
    if args.overlapping:
        out = [r | {"t": np.nan, "lo": np.nan, "hi": np.nan} for r in out]
    result = pd.DataFrame(out).rename(columns={"a": f"steps{a}", "b": f"steps{b}"})
    result.to_csv(args.results / "compare_steps.csv", index=False, float_format="%.6f")
    table.rename(columns={"a": f"steps{a}", "b": f"steps{b}"}).to_csv(
        args.results / "compare_steps_by_anchor.csv", index=False, float_format="%.6f")
    print(f"Return RankIC, {seeds} seed(s); diff = {b} step(s) minus {a} steps")
    print(result.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    curve = pd.concat([path_curve(args.results, s) for s in (a, b)])
    curve.to_csv(args.results / "compare_steps_paths.csv", index=False, float_format="%.6f")
    print("\nCorrelation with the outcome against the number of paths, all seeds pooled")
    print(curve.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
