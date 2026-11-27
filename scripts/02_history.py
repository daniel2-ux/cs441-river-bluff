"""Step 2: player-history totals for every river bettor, then one merged table.

Reads   data/interim/stats/*.npy and data/interim/events/*.parquet
Writes  data/processed/river_bets.parquet   (all river bets + prior_* columns)

The ~130M (player, hand) rows are first bucketed by player id into shard files
so each shard fits comfortably in memory and can be processed independently.

    python scripts/02_history.py [--workers 8]
"""
import argparse
import glob
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from riverbluff.extract import STAT_DTYPE
from riverbluff.history import prior_stats

ROOT = os.path.join(os.path.dirname(__file__), "..")
INTERIM = os.path.join(ROOT, "data/interim")
N_SHARDS = 32


def shard_stats() -> int:
    shard_dir = os.path.join(INTERIM, "stats_shards")
    os.makedirs(shard_dir, exist_ok=True)
    handles = [open(os.path.join(shard_dir, f"{k:02d}.bin"), "wb") for k in range(N_SHARDS)]
    total = 0
    for path in sorted(glob.glob(os.path.join(INTERIM, "stats/*.npy"))):
        a = np.load(path)
        total += len(a)
        shard = a["pid"] % N_SHARDS
        for k in range(N_SHARDS):
            part = a[shard == k]
            if len(part):
                part.tofile(handles[k])
    for h in handles:
        h.close()
    return total


def process_shard(k: int) -> pd.DataFrame:
    a = np.fromfile(os.path.join(INTERIM, "stats_shards", f"{k:02d}.bin"), dtype=STAT_DTYPE)
    return prior_stats(a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    t0 = time.time()
    total = shard_stats()
    print(f"[{time.time() - t0:5.0f}s] bucketed {total:,} (player, hand) rows into {N_SHARDS} shards", flush=True)
    with Pool(args.workers) as pool:
        hist = pd.concat(pool.map(process_shard, range(N_SHARDS)), ignore_index=True)
    print(f"[{time.time() - t0:5.0f}s] prior stats for {len(hist):,} river bettors", flush=True)

    events = pd.concat(
        (pd.read_parquet(p) for p in sorted(glob.glob(os.path.join(INTERIM, "events/*.parquet")))),
        ignore_index=True)
    # History is per (hand, player); a player who bets the river twice in a hand shares it.
    merged = events.merge(hist, on=["uid", "seat"], how="left", validate="many_to_one")
    assert len(merged) == len(events)
    out = os.path.join(ROOT, "data/processed/river_bets.parquet")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    merged.to_parquet(out, index=False)
    lab = merged["hs"].notna()
    print(f"[{time.time() - t0:5.0f}s] wrote {out}")
    print(merged.groupby("source").agg(river_bets=("uid", "size"), labeled=("hs", "count")))
    print("labeled rows missing history:", int(merged.loc[lab, "prior_hands"].isna().sum()))


if __name__ == "__main__":
    main()
