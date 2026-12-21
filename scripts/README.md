# scripts/

| Script | Purpose |
|---|---|
| `train.py` | pre-training entry point (single process or `torchrun`), see the Train section of the top-level README |
| `build_metadata.py` | write `instruments.json`, `trade_dates.csv` and `stats.json` for an existing `<market>/<timescale>/<code>.parquet` tree |
| `aggregate.py` | build the 1m/5m/15m/30m/1h/2h/1d data tree from raw A-share 1m bars; `--fit-stats` also writes `stats.json` |
| `prepare_data.py` | write a small synthetic data tree and its `stats.json` (`--synthetic`) for smoke tests |
