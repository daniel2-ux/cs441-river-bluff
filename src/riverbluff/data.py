"""Loading the river-bet table and the fixed train / validation / dev-test split."""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RIVER_BETS = os.path.join(ROOT, "data/processed/river_bets.parquet")

# HandHQ covers 1-26 July 2009.  Splitting by date keeps every evaluation hand
# later in time than every training hand, which is also what the player-history
# features assume.
TRAIN_LAST_DAY = 17   # train: 1-17 July
VAL_LAST_DAY = 20     # validation: 18-20 July; dev-test: 21-26 July


def load_labeled() -> pd.DataFrame:
    """River bets whose bettor's cards are known (so HS and the label exist)."""
    d = pd.read_parquet(RIVER_BETS)
    return d[d["hs"].notna()].reset_index(drop=True)


def split_masks(d: pd.DataFrame) -> dict[str, pd.Series]:
    """Boolean masks.  HandHQ rows are limited to bets that went to showdown with
    the bettor as last aggressor: there the bettor must show, so the label does
    not depend on whether they chose to reveal or won the pot."""
    hq = (d["source"] == "handhq") & d["final_aggressor"] & d["showdown"]
    return {
        "train": hq & (d["day"] <= TRAIN_LAST_DAY),
        "val": hq & d["day"].between(TRAIN_LAST_DAY + 1, VAL_LAST_DAY),
        "devtest": hq & (d["day"] > VAL_LAST_DAY),
        "pluribus": d["source"] == "pluribus",
    }


def pluribus_sessions(d: pd.DataFrame) -> pd.Series:
    """Session folder of each Pluribus row (cross-validation groups)."""
    files = sorted(glob.glob(os.path.join(ROOT, "data/raw/phh-dataset/data/pluribus/*/*.phh")))
    folder = {1_000_000 + i: os.path.basename(os.path.dirname(f)) for i, f in enumerate(files)}
    rows = d[d["source"] == "pluribus"]
    return (rows["uid"] // 100_000).map(folder)
