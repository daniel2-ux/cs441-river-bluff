"""Replay a no-limit hold'em hand and describe every river bet or raise.

``replay`` walks the PHH action list once, tracking pot, stacks and each
player's actions per street.  For every bet/raise on the river it records what
was public at that moment (the raw material for model features) plus, kept
separately, what was only learned afterwards (hole cards, how the bet was
answered).  It also returns one compact row of per-player statistics per hand,
which is what the player-history features are accumulated from.

PHH conventions relied on (checked against pokerkit):
  * players are listed in action order; with 3+ players p1 is the small blind
    and the last player is the button; postflop action runs in index order
  * with exactly 2 players the ``antes`` and ``blinds_or_straddles`` lists are
    reversed relative to the players (p1 posts the second entry)
  * ``pN cbr X`` raises the player's total bet on the current street TO X
  * ``pN cc`` is a check when nothing is owed, a call otherwise
"""
from __future__ import annotations

from dataclasses import dataclass, field

EPS = 1e-9
PRE, FLOP, TURN, RIVER = 0, 1, 2, 3


@dataclass
class Replay:
    n_players: int
    bb: float
    board: str
    hole: list  # per player: 'AsKd' or None when never revealed
    events: list = field(default_factory=list)  # one dict per river bet/raise
    # per player: (vpip, pfr, saw_flop, saw_river, showdown, postflop_aggr,
    #              postflop_calls, postflop_checks, postflop_folds,
    #              river_acted, river_aggr)
    player_stats: list = field(default_factory=list)


def replay(h: dict) -> Replay:
    stacks = list(h["starting_stacks"])
    n = len(stacks)
    antes = [abs(x) for x in (h.get("antes") or [0.0] * n)]
    blinds = [abs(x) for x in (h.get("blinds_or_straddles") or [0.0] * n)]
    if n == 2:
        antes.reverse()
        blinds.reverse()
    bb = h.get("min_bet") or max(blinds) or 1.0

    pot = 0.0
    bets = [0.0] * n
    for i in range(n):
        a = min(antes[i], stacks[i])
        stacks[i] -= a
        pot += a
        b = min(blinds[i], stacks[i])
        stacks[i] -= b
        bets[i] = b
    max_bet = max(bets)

    folded = [False] * n
    hole: list = [None] * n
    board = ""
    street = PRE
    codes = [[""] * n for _ in range(4)]  # action letters per street per player
    n_aggr = [0, 0, 0, 0]  # bets + raises per street
    last_aggr = [-1, -1, -1, -1]  # index of the last bettor/raiser per street
    first_bet_frac = [0.0, 0.0, 0.0, 0.0]  # first bet / pot at street start
    pot_start = [0.0, 0.0, 0.0, 0.0]  # pot when the street began
    alive_at = [n, 0, 0, 0]  # players still in when the street began
    saw = [[True] * n, [False] * n, [False] * n, [False] * n]
    events: list = []

    for raw in h["actions"]:
        parts = raw.split(" ")
        actor = parts[0]
        if actor == "d":
            if parts[1] == "dh":
                c = parts[3]
                if "?" not in c:
                    hole[int(parts[2][1:]) - 1] = c
            elif parts[1] == "db":
                pot += sum(bets)
                bets = [0.0] * n
                max_bet = 0.0
                board += parts[2]
                street = {6: FLOP, 8: TURN, 10: RIVER}.get(len(board), street)
                pot_start[street] = pot
                alive = 0
                srow = saw[street]
                for j in range(n):
                    if not folded[j]:
                        alive += 1
                        srow[j] = True
                alive_at[street] = alive
            continue

        i = int(actor[1:]) - 1
        kind = parts[1]
        if kind == "cc":
            owed = max_bet - bets[i]
            if owed > EPS:
                pay = owed if owed < stacks[i] else stacks[i]
                stacks[i] -= pay
                bets[i] += pay
                codes[street][i] += "c"
            else:
                codes[street][i] += "x"
        elif kind == "f":
            folded[i] = True
            codes[street][i] += "f"
        elif kind == "cbr":
            amount = float(parts[2])
            if street == RIVER:
                events.append(
                    _river_event(i, n, amount, pot, bets, max_bet, stacks, folded, bb,
                                 codes, n_aggr, last_aggr, first_bet_frac, pot_start, alive_at)
                )
            if n_aggr[street] == 0 and street != PRE and pot > EPS:
                first_bet_frac[street] = amount / pot
            codes[street][i] += "b" if max_bet <= EPS else "r"
            stacks[i] -= amount - bets[i]
            bets[i] = amount
            max_bet = amount
            n_aggr[street] += 1
            last_aggr[street] = i
        elif kind == "sm":
            if len(parts) > 2 and "?" not in parts[2] and len(parts[2]) == 4:
                hole[i] = parts[2]

    n_alive_end = n - sum(folded)
    showdown = len(board) == 10 and n_alive_end >= 2

    # What happened after each river bet (not public at bet time; never a feature).
    river_codes = codes[RIVER]
    n_ev = len(events)
    for k, ev in enumerate(events):
        i = ev["seat"]
        ev["hole"] = hole[i]
        ev["board"] = board
        ev["final_aggressor"] = k == n_ev - 1
        ev["showdown"] = showdown
        if k < n_ev - 1:
            ev["response"] = "raised"
        else:
            called = any("c" in river_codes[j][-1:] for j in range(n) if j != i and not folded[j])
            ev["response"] = "called" if called else "folded"

    stats = []
    for i in range(n):
        pre = codes[PRE][i]
        post = codes[FLOP][i] + codes[TURN][i] + codes[RIVER][i]
        rv = codes[RIVER][i]
        stats.append((
            "c" in pre or "r" in pre,          # vpip
            "r" in pre,                        # pfr
            saw[FLOP][i],
            saw[RIVER][i],
            showdown and not folded[i],
            post.count("b") + post.count("r"),
            post.count("c"),
            post.count("x"),
            post.count("f"),
            bool(rv),
            "b" in rv or "r" in rv,
        ))
    return Replay(n_players=n, bb=bb, board=board, hole=hole, events=events, player_stats=stats)


def _river_event(i, n, amount, pot, bets, max_bet, stacks, folded, bb,
                 codes, n_aggr, last_aggr, first_bet_frac, pot_start, alive_at) -> dict:
    """Snapshot of the public situation just before player i bets/raises to `amount`."""
    street_money = sum(bets)
    pot_before = pot + street_money
    owed = max_bet - bets[i]
    added = amount - bets[i]

    n_alive = 0
    n_behind = 0  # opponents still in, with chips, who act after the bettor
    n_allin = 0
    opp_stack = 0.0  # biggest river-start stack among live opponents
    for j in range(n):
        if folded[j]:
            continue
        n_alive += 1
        if j == i:
            continue
        s = stacks[j] + bets[j]
        if s > opp_stack:
            opp_stack = s
        if stacks[j] <= EPS:
            n_allin += 1
        elif j > i:
            n_behind += 1
    my_stack = stacks[i] + bets[i]
    eff_stack = my_stack if my_stack < opp_stack else opp_stack

    # Last street before the river on which anyone bet: who holds the initiative.
    init = -1
    for s in (TURN, FLOP, PRE):
        if last_aggr[s] >= 0:
            init = last_aggr[s]
            break

    return {
        "seat": i,
        "n_players": n,
        "bb": bb,
        # sizes, in big blinds
        "pot_river_start_bb": pot / bb,
        "pot_before_bb": pot_before / bb,
        "bet_to_bb": amount / bb,
        "added_bb": added / bb,
        "owed_bb": owed / bb,
        "prev_bet_bb": max_bet / bb,
        "eff_stack_bb": eff_stack / bb,
        "stack_behind_bb": stacks[i] / bb,
        "all_in": added >= stacks[i] - EPS,
        # people
        "n_alive": n_alive,
        "n_behind": n_behind,
        "n_allin_opps": n_allin,
        "n_saw_flop": alive_at[FLOP],
        "n_saw_turn": alive_at[TURN],
        "n_saw_river": alive_at[RIVER],
        # the bettor's own line, street by street ('x' check, 'c' call, 'b' bet, 'r' raise)
        "line_pre": codes[PRE][i],
        "line_flop": codes[FLOP][i],
        "line_turn": codes[TURN][i],
        "line_river": codes[RIVER][i],
        # table-wide aggression
        "pre_raises": n_aggr[PRE],
        "flop_bets": n_aggr[FLOP],
        "turn_bets": n_aggr[TURN],
        "river_prior_bets": n_aggr[RIVER],
        "pre_last_aggr_me": last_aggr[PRE] == i,
        "flop_last_aggr_me": last_aggr[FLOP] == i,
        "turn_last_aggr_me": last_aggr[TURN] == i,
        "has_initiative": init == i,
        "flop_bet_frac": first_bet_frac[FLOP],
        "turn_bet_frac": first_bet_frac[TURN],
        "pot_flop_bb": pot_start[FLOP] / bb,
        "pot_turn_bb": pot_start[TURN] / bb,
    }
