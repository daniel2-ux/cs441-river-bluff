"""Step 1: extract every river bet/raise from the PHH dataset.

Reads HandHQ (21.6M online hands, cards known only at showdown) and Pluribus
(10k hands, all cards known), and writes

    data/interim/events/<source>-NNNN.parquet   one row per river bet/raise
    data/interim/stats/<source>-NNNN.npy        one row per (player, hand)

    python scripts/01_extract.py [--limit-files N] [--workers 10]
"""
import argparse
import glob
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from riverbluff.extract import STAT_DTYPE, process_file

ROOT = os.path.join(os.path.dirname(__file__), "..")
RAW = os.path.join(ROOT, "data/raw/phh-dataset/data")
OUT = os.path.join(ROOT, "data/interim")


def run_task(task):
    name, source, items = task
    rows, stats, hands, failed = [], [], 0, 0
    for path, file_id, scope, t in items:
        r, s, n, bad = process_file(path, file_id, source, scope=scope, t=t)
        rows.extend(r)
        stats.extend(s)
        hands += n
        failed += bad
    if rows:
        pd.DataFrame(rows).to_parquet(os.path.join(OUT, "events", f"{name}.parquet"), index=False)
    np.save(os.path.join(OUT, "stats", f"{name}.npy"), np.array(stats, dtype=STAT_DTYPE))
    labeled = sum(1 for r in rows if r["hs"] == r["hs"])
    return name, hands, failed, len(rows), labeled


def build_tasks(limit_files: int | None, chunk: int):
    tasks = []
    # HandHQ: file ids start at 0; time comes from each hand's own timestamp.
    hq = sorted(glob.glob(os.path.join(RAW, "handhq/*/*/*.phhs")))
    if limit_files:
        hq = hq[:: max(1, len(hq) // limit_files)][:limit_files]
    items = [(p, i, None, None) for i, p in enumerate(hq)]
    for k in range(0, len(items), chunk):
        tasks.append((f"handhq-{k // chunk:04d}", "handhq", items[k : k + chunk]))
    # Pluribus: one hand per file, no timestamps. Player ids are scoped to the
    # session folder and hands are ordered by their number within the session.
    pl = sorted(glob.glob(os.path.join(RAW, "pluribus/*/*.phh")))
    items = [(p, 1_000_000 + i, "pluribus/" + os.path.basename(os.path.dirname(p)),
              int(os.path.splitext(os.path.basename(p))[0])) for i, p in enumerate(pl)]
    for k in range(0, len(items), 1000):
        tasks.append((f"pluribus-{k // 1000:04d}", "pluribus", items[k : k + 1000]))
    return tasks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit-files", type=int, default=None, help="sample of HandHQ files (for a quick test)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--chunk", type=int, default=40, help="HandHQ files per task")
    args = ap.parse_args()
    os.makedirs(os.path.join(OUT, "events"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "stats"), exist_ok=True)

    tasks = build_tasks(args.limit_files, args.chunk)
    t0 = time.time()
    tot = {"handhq": [0, 0, 0, 0], "pluribus": [0, 0, 0, 0]}
    with Pool(args.workers) as pool:
        for done, (name, hands, failed, events, labeled) in enumerate(pool.imap_unordered(run_task, tasks), 1):
            acc = tot[name.split("-")[0]]
            for j, v in enumerate((hands, failed, events, labeled)):
                acc[j] += v
            if done % 25 == 0 or done == len(tasks):
                print(f"[{time.time() - t0:6.0f}s] {done}/{len(tasks)} tasks", flush=True)
    for src, (hands, failed, events, labeled) in tot.items():
        print(f"{src}: hands={hands:,} unparseable={failed:,} river_bets={events:,} "
              f"with_revealed_cards={labeled:,}")


if __name__ == "__main__":
    main()
