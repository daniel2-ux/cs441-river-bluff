"""Model features for a river bet, built only from what was public at bet time.

``build_features(events)`` takes the river-bet table produced by extraction
(training data or a hand-collected test set — same schema) and returns a numeric
DataFrame.  Nothing here reads the bettor's hole cards, HS, or what happened
after the bet; ``tests/test_features.py`` enforces that.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

_RANKS = "23456789TJQKA"
_SUITS = "cdhs"

# Columns the feature builder is allowed to read.  Anything else in the events
# table (hole, hs, response, showdown, final_aggressor, ...) is post-hoc.
PUBLIC_COLUMNS = [
    "seat", "n_players", "board",
    "pot_river_start_bb", "pot_before_bb", "bet_to_bb", "added_bb", "owed_bb", "prev_bet_bb",
    "eff_stack_bb", "stack_behind_bb", "all_in",
    "n_alive", "n_behind", "n_allin_opps", "n_saw_flop", "n_saw_turn", "n_saw_river",
    "line_pre", "line_flop", "line_turn", "line_river",
    "pre_raises", "flop_bets", "turn_bets", "river_prior_bets",
    "pre_last_aggr_me", "flop_last_aggr_me", "turn_last_aggr_me", "has_initiative",
    "flop_bet_frac", "turn_bet_frac", "pot_flop_bb", "pot_turn_bb",
]
HISTORY_COLUMNS = [
    "prior_hands", "prior_vpip", "prior_pfr", "prior_saw_flop", "prior_saw_river",
    "prior_showdown", "prior_river_acted", "prior_river_aggr", "prior_aggr", "prior_calls",
    "prior_checks", "prior_folds", "prior_shown", "prior_shown_hs_sum",
    "prior_shown_bluff50", "prior_shown_bluff60", "prior_shown_bluff70",
]

# Typical values in online play, used to shrink a player's rates toward the
# population when only a few prior hands are known (rate = (k + m*p0)/(n + m)).
_PRIOR_RATE = {"vpip": 0.27, "pfr": 0.16, "aggr_freq": 0.33, "wtsd": 0.28, "river_aggr": 0.33}
_PRIOR_WEIGHT = {"vpip": 20, "pfr": 20, "aggr_freq": 15, "wtsd": 10, "river_aggr": 8}


def _board_arrays(boards: pd.Series):
    """Board strings -> (ranks[N,5] in 2..14, suits[N,5] in 0..3)."""
    raw = np.array(boards.fillna("").astype(str).str.pad(10, side="right", fillchar="?").str[:10]
                   .tolist(), dtype="S10")
    chars = raw.view("S1").reshape(-1, 10)
    codes = chars.view(np.uint8).reshape(-1, 10)
    rank_lut = np.zeros(256, dtype=np.int8)
    for i, r in enumerate(_RANKS):
        rank_lut[ord(r)] = i + 2
    suit_lut = np.full(256, -1, dtype=np.int8)
    for i, s in enumerate(_SUITS):
        suit_lut[ord(s)] = i
    return rank_lut[codes[:, 0::2]], suit_lut[codes[:, 1::2]]


def _max_suit(suits: np.ndarray) -> np.ndarray:
    return np.stack([(suits == s).sum(axis=1) for s in range(4)], axis=1).max(axis=1)


def _straight_windows(ranks: np.ndarray):
    """For each board: (most board ranks inside any 5-rank straight window,
    number of windows holding >= 3 board ranks).  A window with 3 ranks means two
    hole cards can make a straight; 4 means one card can."""
    n = len(ranks)
    present = np.zeros((n, 15), dtype=bool)  # index 1 = ace playing low
    rows = np.repeat(np.arange(n), ranks.shape[1])
    present[rows, ranks.ravel()] = True
    present[:, 1] = present[:, 14]
    counts = np.stack([present[:, lo : lo + 5].sum(axis=1) for lo in range(1, 11)], axis=1)
    return counts.max(axis=1), (counts >= 3).sum(axis=1)


def board_features(boards: pd.Series) -> pd.DataFrame:
    ranks, suits = _board_arrays(boards)
    flop_r, turn_r, river_r = ranks[:, :3], ranks[:, 3], ranks[:, 4]
    f = {}
    f["board_high"] = ranks.max(axis=1)
    f["board_second"] = np.sort(ranks, axis=1)[:, -2]
    f["flop_high"] = flop_r.max(axis=1)
    f["river_rank"] = river_r
    f["river_overcard"] = (river_r > ranks[:, :4].max(axis=1)).astype(np.int8)
    f["river_undercard"] = (river_r < ranks[:, :4].min(axis=1)).astype(np.int8)

    rank_counts = np.stack([(ranks == r).sum(axis=1) for r in range(2, 15)], axis=1)
    f["board_max_same_rank"] = rank_counts.max(axis=1)        # 2 = paired, 3 = trips
    f["board_n_pairs"] = (rank_counts >= 2).sum(axis=1)
    f["board_distinct_ranks"] = (rank_counts > 0).sum(axis=1)
    f["river_pairs_board"] = (ranks[:, :4] == river_r[:, None]).any(axis=1).astype(np.int8)
    f["turn_pairs_board"] = (flop_r == turn_r[:, None]).any(axis=1).astype(np.int8)
    f["flop_paired"] = (np.stack([(flop_r == r).sum(axis=1) for r in range(2, 15)], axis=1).max(axis=1) >= 2).astype(np.int8)

    flop_s, turn_s, river_s = _max_suit(suits[:, :3]), _max_suit(suits[:, :4]), _max_suit(suits)
    f["flop_max_suit"] = flop_s                                # 1 rainbow, 2 two-tone, 3 monotone
    f["turn_max_suit"] = turn_s
    f["river_max_suit"] = river_s                              # >= 3: a flush is possible
    f["river_completes_flush"] = ((river_s >= 3) & (turn_s == 2)).astype(np.int8)
    f["river_fourth_suit"] = ((river_s >= 4) & (turn_s == 3)).astype(np.int8)
    f["flush_draw_missed"] = ((turn_s == 2) & (river_s == 2)).astype(np.int8)

    turn_win, turn_n3 = _straight_windows(ranks[:, :4])
    river_win, river_n3 = _straight_windows(ranks)
    flop_win, _ = _straight_windows(flop_r)
    f["flop_connected"] = flop_win
    f["turn_straight_window"] = turn_win
    f["river_straight_window"] = river_win                     # 3: straight possible, 4: one-card straight
    f["river_straight_ways"] = river_n3
    f["river_new_straight_ways"] = river_n3 - turn_n3          # > 0: the river completed straight draws
    f["river_blank"] = ((f["river_completes_flush"] == 0) & (f["river_fourth_suit"] == 0)
                        & (f["river_new_straight_ways"] <= 0) & (f["river_pairs_board"] == 0)
                        & (f["river_overcard"] == 0)).astype(np.int8)
    return pd.DataFrame(f, index=boards.index)


def _line_flags(line: pd.Series, prefix: str) -> dict:
    line = line.fillna("")
    return {
        f"{prefix}_check": line.str.contains("x").astype(np.int8),
        f"{prefix}_call": line.str.contains("c").astype(np.int8),
        f"{prefix}_bet": line.str.contains("b").astype(np.int8),
        f"{prefix}_raise": line.str.contains("r").astype(np.int8),
    }


def _finite(x) -> pd.Series:
    """Unknown stacks are stored as inf (iPoker logs have no stack sizes)."""
    return pd.to_numeric(x, errors="coerce").replace([np.inf, -np.inf], np.nan)


def build_features(ev: pd.DataFrame, history: bool = True) -> pd.DataFrame:
    """Numeric feature matrix, one row per river bet, index aligned with `ev`."""
    ev = ev[[c for c in PUBLIC_COLUMNS + HISTORY_COLUMNS if c in ev.columns]]
    f: dict = {}

    # --- bet sizing -------------------------------------------------------
    pot_before = ev["pot_before_bb"].astype(float)
    raise_by = ev["bet_to_bb"] - ev["prev_bet_bb"]            # for an opening bet: the bet itself
    f["bet_to_pot"] = raise_by / (pot_before + ev["owed_bb"]).clip(lower=1e-9)
    # equity the previous bettor (or any caller of an opening bet) needs to call
    f["caller_pot_odds"] = raise_by / (pot_before + ev["added_bb"] + raise_by).clip(lower=1e-9)
    f["pot_before_bb_log"] = np.log1p(pot_before)
    f["bet_bb_log"] = np.log1p(ev["added_bb"].astype(float))
    f["is_raise"] = (ev["river_prior_bets"] >= 1).astype(np.int8)
    f["river_prior_bets"] = ev["river_prior_bets"]
    f["river_check_raise"] = ev["line_river"].fillna("").str.contains("x").astype(np.int8)

    # --- stacks (NaN where the site did not log stack sizes) ---------------
    eff = _finite(ev["eff_stack_bb"])
    behind = _finite(ev["stack_behind_bb"])
    f["eff_stack_bb_log"] = np.log1p(eff)
    f["spr"] = eff / ev["pot_river_start_bb"].clip(lower=1e-9)
    f["bet_frac_stack"] = (ev["added_bb"] / behind.clip(lower=1e-9)).clip(upper=1.0)
    f["all_in"] = ev["all_in"].astype(float).where(behind.notna())

    # --- position and players ----------------------------------------------
    n = ev["n_players"]
    seat = ev["seat"]
    f["in_position"] = (ev["n_behind"] == 0).astype(np.int8)
    f["n_behind"] = ev["n_behind"]
    f["n_alive"] = ev["n_alive"]
    f["n_players"] = n
    f["n_saw_flop"] = ev["n_saw_flop"]
    f["n_allin_opps"] = ev["n_allin_opps"]
    f["seats_from_button"] = n - 1 - seat                     # 0 = button
    f["is_small_blind"] = np.where(n == 2, seat == 1, seat == 0).astype(np.int8)
    f["is_big_blind"] = np.where(n == 2, seat == 0, seat == 1).astype(np.int8)

    # --- the betting line, street by street ---------------------------------
    f.update(_line_flags(ev["line_pre"], "pre"))
    f.update(_line_flags(ev["line_flop"], "flop"))
    f.update(_line_flags(ev["line_turn"], "turn"))
    del f["pre_bet"]  # preflop there is always a blind to raise; never a "bet"
    for c in ("pre_raises", "flop_bets", "turn_bets"):
        f[c] = ev[c]
    for c in ("pre_last_aggr_me", "flop_last_aggr_me", "turn_last_aggr_me", "has_initiative"):
        f[c] = ev[c].astype(np.int8)
    f["flop_bet_frac"] = ev["flop_bet_frac"]
    f["turn_bet_frac"] = ev["turn_bet_frac"]
    f["barrels"] = ((f["flop_bet"] | f["flop_raise"]) + (f["turn_bet"] | f["turn_raise"])).astype(np.int8)
    f["flop_pot_growth"] = ev["pot_turn_bb"] / ev["pot_flop_bb"].clip(lower=1e-9)
    f["turn_pot_growth"] = ev["pot_river_start_bb"] / ev["pot_turn_bb"].clip(lower=1e-9)
    f["pot_flop_bb_log"] = np.log1p(ev["pot_flop_bb"].astype(float))

    X = pd.DataFrame(f, index=ev.index)
    X = pd.concat([X, board_features(ev["board"])], axis=1)

    if history:
        X = pd.concat([X, history_features(ev)], axis=1)
    return X.astype(np.float32)


def history_features(ev: pd.DataFrame) -> pd.DataFrame:
    """Bettor tendencies from earlier hands only.  All NaN when no history exists."""
    cols = {c: (ev[c].astype(float) if c in ev.columns else pd.Series(np.nan, index=ev.index))
            for c in HISTORY_COLUMNS}
    hands = cols["prior_hands"]

    def shrunk(k, n, key):
        m, p0 = _PRIOR_WEIGHT[key], _PRIOR_RATE[key]
        return (k + m * p0) / (n + m)

    post_actions = cols["prior_aggr"] + cols["prior_calls"] + cols["prior_folds"]
    shown = cols["prior_shown"]
    h = {
        "hist_hands_log": np.log1p(hands),
        "hist_vpip": shrunk(cols["prior_vpip"], hands, "vpip"),
        "hist_pfr": shrunk(cols["prior_pfr"], hands, "pfr"),
        "hist_aggr_freq": shrunk(cols["prior_aggr"], post_actions, "aggr_freq"),
        "hist_wtsd": shrunk(cols["prior_showdown"], cols["prior_saw_flop"], "wtsd"),
        "hist_river_aggr": shrunk(cols["prior_river_aggr"], cols["prior_river_acted"], "river_aggr"),
        "hist_shown_log": np.log1p(shown),
        # mean HS of this player's earlier river bets that were shown down (0.5 prior, weight 3)
        "hist_shown_mean_hs": (cols["prior_shown_hs_sum"] + 3 * 0.5) / (shown + 3),
    }
    return pd.DataFrame(h, index=ev.index)


BASE_FEATURES_NOTE = "all columns not starting with 'hist_'"


def split_feature_names(X: pd.DataFrame):
    hist = [c for c in X.columns if c.startswith("hist_")]
    base = [c for c in X.columns if not c.startswith("hist_")]
    return base, hist


def labels(ev: pd.DataFrame, threshold: float = 0.5, strict: bool = False) -> pd.Series:
    """1 = bluff (HS below the threshold), 0 = value bet. NaN HS stays NaN."""
    hs = ev["hs_strict" if strict else "hs"]
    return (hs < threshold).astype(float).where(hs.notna())


def feature_groups(columns) -> dict[str, list[str]]:
    """Feature names by theme, for ablations and for explaining the model."""
    board = set(board_features(pd.Series(["2c3d4h5s6c"])).columns)
    sizing = {"bet_to_pot", "caller_pot_odds", "pot_before_bb_log", "bet_bb_log", "is_raise",
              "river_prior_bets", "river_check_raise"}
    stacks = {"eff_stack_bb_log", "spr", "bet_frac_stack", "all_in"}
    position = {"in_position", "n_behind", "n_alive", "n_players", "n_saw_flop", "n_allin_opps",
                "seats_from_button", "is_small_blind", "is_big_blind"}
    groups: dict[str, list[str]] = {"sizing": [], "stacks": [], "position": [], "line": [],
                                    "board": [], "history": []}
    for c in columns:
        if c.startswith("hist_"):
            groups["history"].append(c)
        elif c in board:
            groups["board"].append(c)
        elif c in sizing:
            groups["sizing"].append(c)
        elif c in stacks:
            groups["stacks"].append(c)
        elif c in position:
            groups["position"].append(c)
        else:
            groups["line"].append(c)
    return groups
