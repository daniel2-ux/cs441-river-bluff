"""Unit tests for the pieces everything else depends on."""
import math

import numpy as np
import pandas as pd
import pytest

from riverbluff.extract import STAT_DTYPE, hand_rows
from riverbluff.features import HISTORY_COLUMNS, PUBLIC_COLUMNS, board_features, build_features, labels
from riverbluff.handstrength import hand_strength
from riverbluff.history import prior_stats
from riverbluff.phh import parse_hand, split_hands
from riverbluff.replay import replay

PLURIBUS_HAND = """variant = 'NT'
antes = [0, 0, 0, 0, 0, 0]
blinds_or_straddles = [50, 100, 0, 0, 0, 0]
min_bet = 100
starting_stacks = [10000, 10000, 10000, 10000, 10000, 10000]
actions = ['d dh p1 TcQc', 'd dh p2 8s4c', 'd dh p3 9c3d', 'd dh p4 Ah4h', 'd dh p5 Th5s', 'd dh p6 6c7s', 'p3 f', 'p4 cbr 210', 'p5 f', 'p6 f', 'p1 cc', 'p2 f', 'd db 7d5h9d', 'p1 cc', 'p4 cc', 'd db 7c', 'p1 cc', 'p4 cc', 'd db Qh', 'p1 cbr 230', 'p4 f']
hand = 0
players = ['MrBlue', 'MrBlonde', 'MrWhite', 'MrPink', 'MrBrown', 'Pluribus']
"""

HEADS_UP = """[7]
variant = 'NT'
antes = [0, 0]
blinds_or_straddles = [0.25, 0.50]
min_bet = 0.50
starting_stacks = [50, 60]
actions = ['d dh p1 ????', 'd dh p2 ????', 'p2 cbr 1.50', 'p1 cc', 'd db 9s8dTs', 'p1 cc', 'p2 cbr 4', 'p1 cc', 'd db 2c', 'p1 cc', 'p2 cc', 'd db Qs', 'p1 cbr 16.50', 'p2 cbr 45.15', 'p1 f']
venue = 'PokerStars'
time = 01:02:03
day = 4
month = 7
year = 2009
hand = 123
players = ['a', 'b']
"""


def test_hand_strength_known_values():
    # Royal flush on board: every holding ties.
    assert hand_strength("2c3d", "AsKsQsJsTs") == (0.5, 0.0)
    # The nuts beats everything (no other royal possible).
    hs, strict = hand_strength("AsKs", "QsJsTs2d3c")
    assert hs == 1.0 and strict == 1.0
    # 7-high on AKQ94 rainbow, counted by hand: it beats the 84 unpaired holdings made
    # of two cards below a seven (not a four), and ties the 45 other seven-x holdings.
    assert hand_strength("7c2d", "AsKhQd9s4c")[0] == pytest.approx((84 + 45 / 2) / 990)
    # Top set on the same board loses only to the 16 jack-ten straights.
    assert hand_strength("AcAd", "AsKhQd9s4c")[0] == pytest.approx(1 - 16 / 990)


def test_hand_strength_rejects_duplicates():
    with pytest.raises(ValueError):
        hand_strength("AsKs", "AsQsJsTs2d")


def test_replay_pluribus_river_bet():
    rp = replay(parse_hand(PLURIBUS_HAND))
    assert rp.board == "7d5h9d7cQh"
    (ev,) = rp.events
    assert ev["seat"] == 0 and ev["hole"] == "TcQc"
    # pot: 210 + 210 + big blind 100 = 520 chips = 5.2 bb; bet 230 = 2.3 bb
    assert ev["pot_before_bb"] == pytest.approx(5.2)
    assert ev["bet_to_bb"] == pytest.approx(2.3)
    assert ev["response"] == "folded" and ev["showdown"] is False
    assert ev["line_pre"] == "c" and ev["line_flop"] == "x" and ev["line_turn"] == "x"
    assert ev["n_behind"] == 1 and ev["has_initiative"] is False  # p4 raised preflop
    assert ev["stack_behind_bb"] == pytest.approx(97.9)


def test_replay_heads_up_blinds_are_reversed():
    (block,) = split_hands(HEADS_UP)
    rp = replay(parse_hand(block))
    first, second = rp.events
    # p1 is the big blind (0.50), p2 the small blind/button (0.25).
    # Pot going to the river: 2 * 1.50 + 2 * 4 = 11 = 22 bb.
    assert first["pot_river_start_bb"] == pytest.approx(22)
    assert first["seat"] == 0 and first["n_behind"] == 1 and first["river_prior_bets"] == 0
    assert second["seat"] == 1 and second["n_behind"] == 0 and second["river_prior_bets"] == 1
    assert second["owed_bb"] == pytest.approx(33) and second["pot_before_bb"] == pytest.approx(55)
    assert first["response"] == "raised" and second["response"] == "folded"
    assert first["final_aggressor"] is False and second["final_aggressor"] is True
    # p2 started with 60, paid 1.50 + 4 -> 54.5 behind, raises to 45.15: not all-in
    assert second["all_in"] is False


def test_hand_rows_label_only_when_cards_known():
    rows, stats = hand_rows(parse_hand(PLURIBUS_HAND), uid=1, source="pluribus")
    assert len(rows) == 1 and len(stats) == 6
    assert rows[0]["hs"] == pytest.approx(hand_strength("TcQc", "7d5h9d7cQh")[0])
    (block,) = split_hands(HEADS_UP)
    rows, _ = hand_rows(parse_hand(block), uid=2, source="handhq")
    assert all(math.isnan(r["hs"]) for r in rows)  # nobody showed


def test_board_features():
    b = board_features(pd.Series(["7d5h9d7cQh", "2s3s9dKhTs", "4c5d9hKs6s", "AsKsQsJsTs"]))
    assert b.loc[0, "river_overcard"] == 1 and b.loc[0, "board_max_same_rank"] == 2
    assert b.loc[0, "flush_draw_missed"] == 1 and b.loc[0, "river_completes_flush"] == 0
    assert b.loc[1, "river_completes_flush"] == 1 and b.loc[1, "river_max_suit"] == 3
    assert b.loc[2, "river_new_straight_ways"] > 0 and b.loc[2, "river_straight_window"] == 3
    assert b.loc[3, "river_straight_window"] == 5 and b.loc[3, "river_max_suit"] == 5


def test_features_do_not_depend_on_hidden_information():
    rows, _ = hand_rows(parse_hand(PLURIBUS_HAND), uid=1, source="pluribus")
    ev = pd.DataFrame(rows)
    X1 = build_features(ev)
    tampered = ev.copy()
    for col in ev.columns:
        if col not in PUBLIC_COLUMNS + HISTORY_COLUMNS:
            tampered[col] = None  # wipe hole cards, HS, response, ids, ...
    X2 = build_features(tampered)
    pd.testing.assert_frame_equal(X1, X2)
    assert not {"hole", "hs", "hs_strict", "response", "showdown", "final_aggressor"} & set(PUBLIC_COLUMNS)
    assert labels(ev, 0.5).iloc[0] in (0.0, 1.0)


def test_prior_stats_use_only_earlier_hands():
    rows = [  # (pid, t, ord, uid, seat, vpip, pfr, saw_flop, saw_river, showdown, river_acted, river_aggr, aggr, calls, checks, folds, is_event, hs)
        (1, 10, 0, 100, 0, 1, 1, 1, 1, 1, 1, 1, 2, 0, 0, 0, 1, 0.2),
        (1, 20, 0, 101, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, np.nan),
        (1, 30, 0, 102, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1, 0.9),
        (2, 5, 0, 100, 1, 1, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 1, np.nan),
    ]
    a = np.array(rows[::-1], dtype=STAT_DTYPE)  # shuffled order on purpose
    out = prior_stats(a).set_index("uid")
    first = out.loc[100]
    assert set(first["prior_hands"]) == {0.0}          # both players: nothing before
    later = out.loc[102]
    assert later["prior_hands"] == 2 and later["prior_vpip"] == 1 and later["prior_aggr"] == 2
    assert later["prior_shown"] == 1 and later["prior_shown_bluff50"] == 1
    assert later["prior_shown_hs_sum"] == pytest.approx(0.2)
