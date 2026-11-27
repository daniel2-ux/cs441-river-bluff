"""Tests for the two test-set input formats: PokerNow logs and typed stream hands."""
import math

import pytest

from riverbluff.extract import hand_rows
from riverbluff.handtext import parse_text
from riverbluff.phh import validate_with_pokerkit
from riverbluff.pokernow import parse_log

# A three-hand log in PokerNow's export layout (newest entry first), written for this test.
LOG = [
    # hand 1: 3 players, river bet called, both hands shown
    '-- starting hand #1 (id: aaa)  (No Limit Texas Hold\'em) (dealer: "Ann @ A1") --',
    'Player stacks: #1 "Ann @ A1" (1000) | #4 "Bo @ B2" (1000) | #7 "Cy @ C3" (1000)',
    'Your hand is A♠, K♦',
    '"Bo @ B2" posts a small blind of 5',
    '"Cy @ C3" posts a big blind of 10',
    '"Ann @ A1" raises to 30',
    '"Bo @ B2" folds',
    '"Cy @ C3" calls 30',
    'Flop:  [K♣, 8♥, 2♦]',
    '"Cy @ C3" checks',
    '"Ann @ A1" bets 40',
    '"Cy @ C3" calls 40',
    'Turn: K♣, 8♥, 2♦ [5♣]',
    '"Cy @ C3" checks',
    '"Ann @ A1" checks',
    'River: K♣, 8♥, 2♦, 5♣ [9♠]',
    '"Cy @ C3" checks',
    '"Ann @ A1" bets 100',
    '"Cy @ C3" calls 100',
    '"Ann @ A1" shows a A♠, K♦.',
    '"Cy @ C3" shows a 10♥, 8♠.',
    '"Ann @ A1" collected 345 from pot with Pair, K\'s (combination: K♦, K♣, A♠, 9♠, 8♥)',
    '-- ending hand #1 --',
    # hand 2: heads-up, river bet folded to, bettor shows afterwards
    '-- starting hand #2 (id: bbb)  (No Limit Texas Hold\'em) (dealer: "Bo @ B2") --',
    'Player stacks: #4 "Bo @ B2" (995) | #7 "Cy @ C3" (830)',
    '"Bo @ B2" posts a small blind of 5',
    '"Cy @ C3" posts a big blind of 10',
    '"Bo @ B2" calls 10',
    '"Cy @ C3" checks',
    'Flop:  [Q♠, 7♦, 3♣]',
    '"Cy @ C3" checks',
    '"Bo @ B2" checks',
    'Turn: Q♠, 7♦, 3♣ [3♥]',
    '"Cy @ C3" checks',
    '"Bo @ B2" checks',
    'River: Q♠, 7♦, 3♣, 3♥ [J♦]',
    '"Cy @ C3" bets 15',
    '"Bo @ B2" folds',
    'Uncalled bet of 15 returned to "Cy @ C3"',
    '"Cy @ C3" shows a 6♣, 4♣.',
    '"Cy @ C3" collected 20 from pot',
    '-- ending hand #2 --',
    # hand 3: Ann is back; her cards are known only through "Your hand is"
    '-- starting hand #3 (id: ccc)  (No Limit Texas Hold\'em) (dealer: "Cy @ C3") --',
    'Player stacks: #1 "Ann @ A1" (1175) | #4 "Bo @ B2" (985) | #7 "Cy @ C3" (840)',
    'Your hand is 7♠, 7♥',
    '"Ann @ A1" posts a small blind of 5',
    '"Bo @ B2" posts a big blind of 10',
    '"Cy @ C3" folds',
    '"Ann @ A1" calls 10',
    '"Bo @ B2" checks',
    'Flop:  [A♦, 9♦, 4♠]',
    '"Ann @ A1" checks',
    '"Bo @ B2" checks',
    'Turn: A♦, 9♦, 4♠ [2♣]',
    '"Ann @ A1" checks',
    '"Bo @ B2" checks',
    'River: A♦, 9♦, 4♠, 2♣ [K♠]',
    '"Ann @ A1" bets 20',
    '"Bo @ B2" folds',
    'Uncalled bet of 20 returned to "Ann @ A1"',
    '"Ann @ A1" collected 20 from pot',
    '-- ending hand #3 --',
    # hand 4 only exists so the owner's shown cards match "Your hand is" a second time
    '-- starting hand #4 (id: ddd)  (No Limit Texas Hold\'em) (dealer: "Ann @ A1") --',
    'Player stacks: #1 "Ann @ A1" (1185) | #4 "Bo @ B2" (975)',
    'Your hand is Q♣, Q♦',
    '"Ann @ A1" posts a small blind of 5',
    '"Bo @ B2" posts a big blind of 10',
    '"Ann @ A1" raises to 30',
    '"Bo @ B2" folds',
    'Uncalled bet of 20 returned to "Ann @ A1"',
    '"Ann @ A1" shows a Q♣, Q♦.',
    '"Ann @ A1" collected 20 from pot',
    '-- ending hand #4 --',
]


@pytest.fixture
def log_path(tmp_path):
    import csv
    path = tmp_path / "session.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["entry", "at", "order"])
        for k, entry in reversed(list(enumerate(LOG))):  # newest first, like the real export
            wr.writerow([entry, "2026-11-28T00:00:00.000Z", 1000 + k])
    return str(path)


def test_pokernow_log(log_path):
    hands, notes = parse_log(log_path)
    assert [h["number"] for h in hands] == [1, 2, 3, 4]
    assert all(validate_with_pokerkit(h) is None for h in hands)

    h1 = hands[0]
    assert h1["players"] == ["Bo", "Cy", "Ann"]            # small blind first, dealer last
    assert h1["blinds_or_straddles"] == [5, 10, 0] and h1["min_bet"] == 10
    (bet,), _ = hand_rows(h1, 1, "friends")
    assert bet["player"] == "Ann" and bet["hole"] == "AsKd" and bet["board"] == "Kc8h2d5c9s"
    assert bet["pot_before_bb"] == pytest.approx(14.5) and bet["bet_to_bb"] == 10
    assert bet["response"] == "called" and bet["n_behind"] == 0 and bet["line_flop"] == "b"

    h2 = hands[1]                                          # heads-up: BB first, button last
    assert h2["players"] == ["Cy", "Bo"] and h2["blinds_or_straddles"] == [5, 10]
    (bet,), _ = hand_rows(h2, 2, "friends")
    assert bet["player"] == "Cy" and bet["response"] == "folded" and bet["hole"] == "6c4c"
    assert bet["hs"] < 0.5 and bet["pot_before_bb"] == pytest.approx(2.0)

    # Ann never showed in hand 3, but she owns the log, so her cards are known.
    assert any("log owner identified" in n for n in notes)
    (bet,), _ = hand_rows(hands[2], 3, "friends")
    assert bet["player"] == "Ann" and bet["hole"] == "7s7h" and not math.isnan(bet["hs"])


def test_pokernow_rejects_wrong_seat_order(log_path):
    hands, _ = parse_log(log_path)
    h = dict(hands[0])
    h["actions"] = [a.replace("p3 ", "pX ").replace("p2 ", "p3 ").replace("pX ", "p2 ") for a in h["actions"]]
    assert "expects" in validate_with_pokerkit(h)


STREAM = """
hand: t1
blinds: 100/200
players: SB 45000, BB 82000, UTG 120000, CO 67000, BTN 230000
cards: BTN AsKd
preflop: CO r 600, BTN c, BB c
flop Ks8h2d: BB x, CO b 1200, BTN c, BB f
turn 5c: CO x, BTN b 3000, CO c
river 9s: CO x, BTN b 9k, CO f

hand: t2          # heads-up, big-blind ante, unknown stacks
blinds: 500/1000/1000
players: BTN=Alice ?, BB=Bob ?
cards: Alice 7h6h
preflop: Alice r 2500, Bob c
flop Jc8s5d: Bob x, Alice b 2000, Bob c
turn 2d: Bob x, Alice x
river Kd: Bob b 6000, Alice r 24000, Bob f
"""


def test_stream_notation():
    hands, problems = parse_text(STREAM)
    assert problems == [] and [h["id"] for h in hands] == ["t1", "t2"]
    assert all(validate_with_pokerkit(h) is None for h in hands)
    t1 = hands[0]
    assert t1["actions"][5:10] == ["p3 f", "p4 cbr 600", "p5 cc", "p1 f", "p2 cc"]   # skipped players fold
    (bet,), _ = hand_rows(t1, 1, "stream")
    assert bet["player"] == "BTN" and bet["bet_to_bb"] == 45 and bet["pot_before_bb"] == pytest.approx(51.5)
    assert bet["hs"] == pytest.approx(0.886, abs=0.01) and bet["response"] == "folded"
    first, second = hand_rows(hands[1], 2, "stream")[0]
    assert first["player"] == "Bob" and math.isnan(first["hs"])        # Bob's cards were not entered
    assert second["player"] == "Alice" and second["hs"] < 0.5 and second["river_prior_bets"] == 1
    assert second["pot_before_bb"] == pytest.approx(16) and math.isinf(second["eff_stack_bb"])


@pytest.mark.parametrize("bad, message", [
    ("hand: x\nblinds: 100/200\nplayers: SB 1000, BB 1000, BTN 1000\ncards: BTN AsKd\npreflop: BTN r 600, BB c\n"
     "flop AsKh2d: BB x, BTN x\n", "same card appears twice"),
    ("hand: x\nblinds: 100/200\nplayers: SB 1000, BB 1000, BTN 1000\npreflop: BTN c, SB c\nflop Ts9h2d: SB x\n",
     "BB still has to act"),
    ("hand: x\nblinds: 100/200\nplayers: SB 1000, BB 1000, BTN 1000\npreflop: BTN r 250, BB c\n", "not legal"),
    ("hand: x\nblinds: 100/200\nplayers: SB 1000, BB 1000, BTN 1000\npreflop: HJ r 600\n", "unknown player"),
])
def test_stream_notation_reports_mistakes(bad, message):
    hands, problems = parse_text(bad)
    assert hands == [] and message in problems[0]
