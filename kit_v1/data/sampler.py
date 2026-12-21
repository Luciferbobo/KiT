"""Inter-bucket temperature sampling weights.

- bucket = (market, timescale); bucket probability is proportional to
  (total bar count in the bucket)^tau, then normalized (tau=0.5, which keeps
  buckets with huge bar counts from drowning out small ones).
- Members within a bucket share the bucket probability uniformly.
- When per_inst_cap > 0, each member's bar count is capped first and the
  capped value enters the bucket total (prevents oversampling of
  high-volatility popular stocks). The cap applies at the **granularity of
  the key**: when keys are series keys (instrument_id, timescale), each
  series is capped separately.

A key is a generic hashable identifier: a single-timescale tree can use the
bare instrument_id string; a multi-timescale data tree (the same instrument
appearing under several timescale directories) should use
(instrument_id, timescale) series keys. The logic of this function does not
change -- bucketing always comes from the market/timescale in meta.

Implemented as a pure function so unit tests can check it by hand.
"""

from __future__ import annotations

from typing import Dict, Hashable, List, Mapping, Optional, Tuple


def build_bucket_weights(
    instruments_meta: Mapping[Hashable, Mapping[str, object]],
    bar_counts: Mapping[Hashable, int],
    tau: float = 0.5,
    per_inst_cap: int = 0,
    market_weights: Optional[Mapping[str, float]] = None,
) -> Dict[Hashable, float]:
    """Compute per-key sampling probabilities {key: prob}, summing to 1.

    Args:
        instruments_meta: {key: {"market": str, "timescale": str, ...}}.
            key is any hashable identifier: a bare instrument_id string
            (single-timescale tree) or an (instrument_id, timescale) series
            key (multi-timescale tree). Note that instruments.json itself
            has no timescale (the timescale is determined by the data-tree
            directory), so the caller (e.g. the dataset after scanning the
            data tree) must add "timescale".
        bar_counts: {key: bar count}; only keys present in both mappings
            participate.
        tau: temperature coefficient (baseline 0.5).
        per_inst_cap: when >0, the per-key (series) bar count is capped
            before the statistics are computed.
        market_weights: optional market-level mix {market: weight}
            (multi-market joint training). None/empty = **no market-level
            balancing**: probability is allocated naturally over all
            (market, timescale) buckets by bar count^tau. When given: the total probability of each
            market is first set by weight (normalized over markets that are
            present and have weight>0); within a market it is split across
            (market, timescale) buckets by (bar count)^tau, and uniformly
            across the series in a bucket. Use it to rebalance markets whose
            bar counts differ a lot.
    """
    # Bucketing: (market, timescale) -> [(key, capped_count)]
    buckets: Dict[Tuple[str, str], List[Tuple[Hashable, int]]] = {}
    for inst, meta in instruments_meta.items():
        if inst not in bar_counts:
            continue
        cnt = int(bar_counts[inst])
        if per_inst_cap > 0:
            cnt = min(cnt, per_inst_cap)  # per-instrument cap
        key = (str(meta["market"]), str(meta["timescale"]))
        buckets.setdefault(key, []).append((inst, cnt))
    if not buckets:
        raise ValueError("instruments_meta and bar_counts do not intersect; cannot build sampling weights")

    # Bucket probability is proportional to (total bar count in bucket)^tau
    bucket_raw = {k: float(sum(c for _, c in v)) ** tau for k, v in buckets.items()}

    if not market_weights:
        # no market weights: normalize over all buckets
        z = sum(bucket_raw.values())
        if z <= 0:
            raise ValueError("all buckets have zero bars; cannot build sampling weights")
        bucket_prob = {k: raw / z for k, raw in bucket_raw.items()}
    else:
        # Market-level mix: P(market) = normalized weight; P(bucket|market) is proportional to bar count^tau
        per_market_sum: Dict[str, float] = {}
        for (mk, _ts), raw in bucket_raw.items():
            per_market_sum[mk] = per_market_sum.get(mk, 0.0) + raw
        # Normalize only over markets that appear in the data tree and have weight>0 (avoids pulling in missing markets)
        active = {mk: float(market_weights.get(mk, 0.0)) for mk in per_market_sum
                  if float(market_weights.get(mk, 0.0)) > 0.0 and per_market_sum[mk] > 0.0}
        wsum = sum(active.values())
        if wsum <= 0:
            raise ValueError(
                f"market_weights={dict(market_weights)} has no valid intersection with the markets "
                f"{sorted(per_market_sum)} in the data tree (all weights are 0 or the markets are missing)")
        bucket_prob = {}
        for k, raw in bucket_raw.items():
            mk = k[0]
            if mk not in active:
                bucket_prob[k] = 0.0    # markets without a weight are not sampled
            else:
                bucket_prob[k] = (active[mk] / wsum) * (raw / per_market_sum[mk])

    out: Dict[Hashable, float] = {}
    for key, members in buckets.items():
        bp = bucket_prob[key]
        for inst, _ in members:
            out[inst] = bp / len(members)  # uniform across instruments within the bucket
    return out
