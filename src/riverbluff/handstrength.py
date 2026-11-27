"""River hand strength (HS), the quantity the bluff label is defined on.

HS = share of the 990 two-card holdings an opponent could have (45 unseen
cards, choose 2) that the bettor's hand beats on the final five-card board.
Ties count as half a win, following the usual definition of hand strength
(Billings et al.).  ``hs_strict`` (wins only) is returned too, so the label can
be recomputed under the stricter reading without re-running extraction.
"""
from __future__ import annotations

from itertools import combinations

from phevaluator import evaluate_cards

RANKS = "23456789TJQKA"
SUITS = "cdhs"
# phevaluator's integer card id: rank * 4 + suit, suits ordered c, d, h, s.
CARD_ID = {r + s: ri * 4 + si for ri, r in enumerate(RANKS) for si, s in enumerate(SUITS)}
_ALL_PAIRS = list(combinations(range(52), 2))


def cards(s: str) -> list[str]:
    """'AsKd' -> ['As', 'Kd']"""
    return [s[i : i + 2] for i in range(0, len(s), 2)]


def card_ids(s: str) -> list[int]:
    return [CARD_ID[s[i : i + 2]] for i in range(0, len(s), 2)]


def hand_strength(hole: str, board: str) -> tuple[float, float]:
    """Return (hs, hs_strict) for two hole cards on a five-card board.

    hole: e.g. 'AsKd'; board: ten characters, e.g. '7d5h9d7cQh'.
    """
    h = card_ids(hole)
    b = card_ids(board)
    if len(h) != 2 or len(b) != 5:
        raise ValueError(f"need 2 hole cards and 5 board cards, got {hole!r} {board!r}")
    used = set(h) | set(b)
    if len(used) != 7:
        raise ValueError(f"duplicate card in {hole!r} {board!r}")
    b0, b1, b2, b3, b4 = b
    mine = evaluate_cards(b0, b1, b2, b3, b4, h[0], h[1])  # lower rank = stronger
    win = tie = total = 0
    for x, y in _ALL_PAIRS:
        if x in used or y in used:
            continue
        total += 1
        other = evaluate_cards(b0, b1, b2, b3, b4, x, y)
        if mine < other:
            win += 1
        elif mine == other:
            tie += 1
    return (win + 0.5 * tie) / total, win / total
