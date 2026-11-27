"""Turn parsed hands into river-bet rows and per-player history rows."""
from __future__ import annotations

import hashlib
import math

import numpy as np

from .handstrength import hand_strength
from .phh import parse_hand, split_hands
from .replay import replay

# One row per (player, hand): the raw counts player-history features are built from.
STAT_DTYPE = np.dtype([
    ("pid", "i8"),     # hashed player identity
    ("t", "i8"),       # time key: sortable within one player's hands
    ("ord", "i8"),     # tie-breaker within the same second (site hand number)
    ("uid", "i8"),     # hand id, joins back to river-bet rows
    ("seat", "i1"),
    ("vpip", "u1"), ("pfr", "u1"), ("saw_flop", "u1"), ("saw_river", "u1"),
    ("showdown", "u1"), ("river_acted", "u1"), ("river_aggr", "u1"),
    ("aggr", "u1"), ("calls", "u1"), ("checks", "u1"), ("folds", "u1"),
    ("is_event", "u1"),  # this player bet/raised the river in this hand
    ("hs", "f4"),        # HS of that river bet when the cards were revealed, else NaN
])


def player_id(scope: str, name: str) -> int:
    """Stable 63-bit id for a player name within a site (or session)."""
    d = hashlib.blake2b(f"{scope}:{name}".encode(), digest_size=8).digest()
    return int.from_bytes(d, "little") & 0x7FFFFFFFFFFFFFFF


def _time_key(h: dict) -> int:
    hh, mm, ss = 0, 0, 0
    t = h.get("time")
    if t:
        try:
            hh, mm, ss = (int(x) for x in str(t).split(":")[:3])
        except ValueError:
            pass
    return ((h.get("month", 0) * 31 + h.get("day", 0)) * 24 + hh) * 3600 + mm * 60 + ss


def _hand_ord(h: dict) -> int:
    digits = "".join(c for c in str(h.get("hand", "0")) if c.isdigit())
    return int(digits[-18:]) if digits else 0


def hand_rows(h: dict, uid: int, source: str, scope: str | None = None,
              t: int | None = None, order: int | None = None):
    """Replay one hand. Returns (river-bet rows, player-history rows).

    scope: namespace for player ids (site name, or a session name for home games).
    t / order: override the time key when the hand has no timestamp.
    """
    rp = replay(h)
    n = rp.n_players
    names = h.get("players") or [f"p{i + 1}" for i in range(n)]
    scope = scope if scope is not None else (h.get("venue") or source)
    pids = [player_id(scope, nm) for nm in names]
    t = _time_key(h) if t is None else t
    order = _hand_ord(h) if order is None else order

    first_hs: dict[int, float] = {}
    rows = []
    board_done = len(rp.board) == 10
    for k, ev in enumerate(rp.events):
        seat = ev["seat"]
        hs = hs_strict = math.nan
        if ev["hole"] and board_done:
            try:
                hs, hs_strict = hand_strength(ev["hole"], rp.board)
            except (ValueError, KeyError):
                pass  # corrupted cards in the log; leave unlabeled
        first_hs.setdefault(seat, hs)
        row = {
            "uid": uid, "bet_idx": k, "source": source, "venue": h.get("venue") or source,
            "day": h.get("day", 0), "t": t, "pid": pids[seat],
            "player": names[seat], "hs": hs, "hs_strict": hs_strict,
        }
        row.update(ev)
        rows.append(row)

    stats = [
        (pids[i], t, order, uid, i, *rp.player_stats[i][:5], rp.player_stats[i][9],
         rp.player_stats[i][10], *(min(c, 255) for c in rp.player_stats[i][5:9]),
         i in first_hs, first_hs.get(i, math.nan))
        for i in range(n)
    ]
    return rows, stats


def process_file(path: str, file_id: int, source: str, scope: str | None = None,
                 t: int | None = None):
    """River-bet rows, player-history rows, hand count and failed-hand count for one file."""
    with open(path, encoding="utf-8") as f:
        blocks = split_hands(f.read())
    rows, stats, failed = [], [], 0
    for k, block in enumerate(blocks):
        try:
            h = parse_hand(block)
            r, s = hand_rows(h, file_id * 100_000 + k, source, scope=scope, t=t)
        except Exception:
            failed += 1  # malformed hand: count it and move on, don't lose the file
            continue
        rows.extend(r)
        stats.extend(s)
    return rows, stats, len(blocks), failed
