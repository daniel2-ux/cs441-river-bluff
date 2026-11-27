"""Player-history features: what was known about the bettor before this hand.

Input is the per-(player, hand) rows written by extraction.  For every hand in
which a player bet the river, we total that player's *earlier* hands only
(strictly before in time), so nothing from the current or later hands leaks in.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# prior_<name> = sum of <name> over the player's earlier hands
_SUMS = ["vpip", "pfr", "saw_flop", "saw_river", "showdown", "river_acted",
         "river_aggr", "aggr", "calls", "checks", "folds"]


def prior_stats(a: np.ndarray) -> pd.DataFrame:
    """a: structured array of STAT_DTYPE rows (any order, any number of players).

    Returns one row per river bettor (is_event rows) with prior_* totals.
    """
    if len(a) == 0:
        return pd.DataFrame()
    a = a[np.lexsort((a["ord"], a["t"], a["pid"]))]
    n = len(a)
    idx = np.arange(n)
    first = np.r_[True, a["pid"][1:] != a["pid"][:-1]]
    start = np.maximum.accumulate(np.where(first, idx, 0))  # row index where this player's block begins

    def prior(x: np.ndarray) -> np.ndarray:
        before = np.cumsum(x, dtype=np.float64) - x  # total over all earlier rows
        return before - before[start]                # ...restricted to this player

    keep = a["is_event"] == 1
    out = {"uid": a["uid"][keep], "seat": a["seat"][keep].astype(np.int64),
           "prior_hands": (idx - start)[keep].astype(np.float64)}
    for name in _SUMS:
        out[f"prior_{name}"] = prior(a[name].astype(np.float64))[keep]
    shown = (a["is_event"] == 1) & ~np.isnan(a["hs"])
    hs = np.where(shown, a["hs"], 0.0).astype(np.float64)
    out["prior_shown"] = prior(shown.astype(np.float64))[keep]
    out["prior_shown_hs_sum"] = prior(hs)[keep]
    for thr in (0.5, 0.6, 0.7):
        out[f"prior_shown_bluff{int(thr * 100)}"] = prior((shown & (a["hs"] < thr)).astype(np.float64))[keep]
    return pd.DataFrame(out)
