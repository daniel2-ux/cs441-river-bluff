"""Fast reader for Poker Hand History (PHH) files.

The PHH dataset stores one hand per ``.phh`` file (Pluribus) or many hands per
``.phhs`` file separated by ``[n]`` section headers (HandHQ).  A general TOML
parser works but is several times slower than needed for 21.6M hands, so this
module parses only the fields the project uses, straight from the text.
"""
from __future__ import annotations

import re
import tomllib

_SECTION = re.compile(r"^\[[^\]\n]*\][ \t]*$", re.M)
_STR = re.compile(r"'([^']*)'|\"([^\"]*)\"")

_NUM_LISTS = {"antes", "blinds_or_straddles", "starting_stacks"}
_STR_LISTS = {"actions", "players"}
_INTS = {"day", "month", "year", "seat_count"}
_STRS = {"time", "venue", "hand", "table", "variant"}


def split_hands(text: str) -> list[str]:
    """Split the text of a .phh / .phhs file into one block of text per hand."""
    return [b for b in _SECTION.split(text) if "actions" in b]


def _num_list(v: str) -> list[float]:
    inner = v.strip()[1:-1].strip()
    if not inner:
        return []
    return [float(x) for x in inner.split(",")]


def parse_hand(block: str) -> dict:
    """Parse one hand block into a dict with the fields the pipeline needs."""
    h: dict = {}
    for line in block.split("\n"):
        k, sep, v = line.partition(" = ")
        if not sep:
            continue
        k = k.strip()
        if k in _NUM_LISTS:
            h[k] = _num_list(v)
        elif k in _STR_LISTS:
            h[k] = [a or b for a, b in _STR.findall(v)]
        elif k == "min_bet":
            h[k] = float(v)
        elif k in _INTS:
            h[k] = int(v)
        elif k in _STRS:
            h[k] = v.strip().strip("'\"")
    if "actions" not in h or "starting_stacks" not in h:
        # Unusual layout (e.g. multi-line arrays): fall back to a real TOML parser.
        h = tomllib.loads(block)
        if "time" in h:
            h["time"] = str(h["time"])
        if "hand" in h:
            h["hand"] = str(h["hand"])
    return h


def read_hands(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        text = f.read()
    return [parse_hand(b) for b in split_hands(text)]


def _fmt(x: float) -> str:
    if x == float("inf"):
        return "inf"
    return str(int(x)) if float(x).is_integer() else f"{x:.2f}"


def dump_hand(h: dict) -> str:
    """Write a hand dict back out as PHH text (one field per line)."""
    lines = ["variant = 'NT'", "ante_trimming_status = true"]
    for key in ("antes", "blinds_or_straddles"):
        lines.append(f"{key} = [{', '.join(_fmt(x) for x in h[key])}]")
    lines.append(f"min_bet = {_fmt(h['min_bet'])}")
    lines.append(f"starting_stacks = [{', '.join(_fmt(x) for x in h['starting_stacks'])}]")
    lines.append("actions = [" + ", ".join(f"'{a}'" for a in h["actions"]) + "]")
    if "players" in h:
        lines.append("players = [" + ", ".join('"' + p.replace('"', "'") + '"' for p in h["players"]) + "]")
    return "\n".join(lines) + "\n"


def validate_with_pokerkit(h: dict) -> str | None:
    """Replay the hand in pokerkit, the reference PHH engine, with no repairs.

    pokerkit's own iterator quietly folds or checks other players to make an
    out-of-turn action fit; here only the dealer's bookkeeping (posting, bet
    collection, burning) is automatic, so a wrong seat order or an illegal bet
    size is reported.  Returns None when every action is legal, otherwise a
    short description of the first problem.
    """
    import warnings

    from pokerkit import HandHistory
    from pokerkit.notation import parse_action

    if any(x == float("inf") for x in h["starting_stacks"]):
        h = {**h, "starting_stacks": [1e9 if x == float("inf") else x for x in h["starting_stacks"]]}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            hh = HandHistory.loads(dump_hand(h))
            state = hh.create_state()
        except Exception as e:
            return f"cannot set up the hand: {e}"
        for action in hh.actions:
            while True:
                try:
                    parse_action(state, action, hh.parse_value)
                    break
                except ValueError as e:
                    if state.can_post_ante():
                        state.post_ante()
                    elif state.can_collect_bets():
                        state.collect_bets()
                    elif state.can_post_blind_or_straddle():
                        state.post_blind_or_straddle()
                    elif state.can_burn_card():
                        state.burn_card("??")
                    elif action.startswith("d db") and state.can_show_or_muck_hole_cards():
                        state.show_or_muck_hole_cards(True)  # all-in: hands are tabled before the run-out
                    else:
                        actor = state.actor_index
                        hint = f" (pokerkit expects p{actor + 1} to act)" if actor is not None else ""
                        return f"illegal action {action!r}: {e}{hint}"
    return None
