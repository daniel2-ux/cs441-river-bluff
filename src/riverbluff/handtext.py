"""A compact text notation for typing in hands watched on a stream.

    hand: hcl-1120-07
    source: https://youtu.be/...?t=5025        (optional, free text)
    blinds: 100/200                            (add /200 for a big-blind ante)
    players: SB 45000, BB 82000, UTG 120000, CO 67000, BTN 230000
    cards: BTN AsKd, BB 7h6h
    preflop: CO r 600, BTN c, BB c
    flop Ks8h2d: BB x, CO b 1200, BTN c, BB f
    turn 5c: CO x, BTN b 3000, CO c
    river 9s: CO x, BTN b 9000, CO f

Rules
  * players: clockwise starting from the small blind (heads-up: button/SB first,
    then BB).  Any labels work (seat names or player names); "?" = unknown stack.
  * actions: f fold, x check, c call, b <amount> bet, r <amount> raise TO amount.
  * preflop only: players you skip are folded for you.  Postflop every action
    must be written.
  * amounts accept k / m suffixes (1.2k, 3m) and commas.
  * optional `pots: 3200 / 15200 / 55200`: the pot shown on screen when the flop,
    turn and river were dealt ("?" to skip one); checked against the actions.

See test_data/README.md for the full guide.
"""
from __future__ import annotations

import re
import warnings

from .phh import dump_hand

_KEYS = ("hand", "source", "blinds", "ante", "straddle", "players", "cards", "preflop", "flop", "turn", "river",
         "pots")
_CARD = re.compile(r"(10|[2-9TJQKA])\s*([cdhs♠♥♦♣])", re.I)
_SUIT = {"♠": "s", "♥": "h", "♦": "d", "♣": "c"}
_VERBS = {"f": "f", "fold": "f", "folds": "f", "x": "x", "check": "x", "checks": "x", "k": "x",
          "c": "c", "call": "c", "calls": "c", "b": "b", "bet": "b", "bets": "b",
          "r": "r", "raise": "r", "raises": "r", "allin": "r", "all-in": "r", "jam": "r", "shove": "r"}


class HandTextError(ValueError):
    pass


def _amount(tok: str) -> float:
    t = tok.lower().replace(",", "").replace("$", "")
    if t in ("?", "inf"):
        return float("inf")
    mult = 1.0
    if t.endswith("k"):
        mult, t = 1e3, t[:-1]
    elif t.endswith("m"):
        mult, t = 1e6, t[:-1]
    try:
        return float(t) * mult
    except ValueError:
        raise HandTextError(f"cannot read the amount {tok!r}") from None


def _cards(text: str) -> str:
    out = ""
    for r, s in _CARD.findall(text):
        out += ("T" if r == "10" else r.upper()) + _SUIT.get(s, s.lower())
    return out


def parse_text(text: str) -> tuple[list[dict], list[str]]:
    """Parse a file of hands.  Returns (hands, problems); a hand with a problem
    is left out and described in `problems`."""
    blocks: list[dict] = []
    cur: dict | None = None
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#", 1)[0].strip() if not raw.lstrip().lower().startswith("source") else raw.strip()
        if not line:
            continue
        m = re.match(r"^([A-Za-z]+)\b\s*(.*)$", line)
        key = m.group(1).lower() if m else ""
        if key not in _KEYS:
            if cur is not None and cur.get("_last") in ("players", "cards", "preflop", "flop", "turn", "river"):
                cur[cur["_last"]] += " " + line  # continuation of a long line
                continue
            blocks.append({"_error": f"line {lineno}: unrecognised line {line[:40]!r}"})
            continue
        rest = m.group(2)
        if key == "hand":
            cur = {"hand": rest.lstrip(":").strip(), "_line": lineno}
            blocks.append(cur)
            continue
        if cur is None:
            blocks.append({"_error": f"line {lineno}: '{key}' before any 'hand:' line"})
            continue
        if key in ("flop", "turn", "river"):
            head, _, tail = rest.partition(":")
            cur[key + "_cards"] = _cards(head)
            cur[key] = tail.strip()
        else:
            cur[key] = rest.lstrip(":").strip()
        cur["_last"] = key

    hands, problems = [], []
    for b in blocks:
        if "_error" in b:
            problems.append(b["_error"])
            continue
        try:
            hands.append(_build(b))
        except HandTextError as e:
            problems.append(f"hand {b.get('hand') or '?'} (line {b['_line']}): {e}")
    return hands, problems


def _split(s: str) -> list[str]:
    return [p.strip() for p in s.split(",") if p.strip()]


def _build(b: dict) -> dict:
    for need in ("blinds", "players", "preflop"):
        if need not in b:
            raise HandTextError(f"missing '{need}:' line")
    bl = [_amount(x) for x in b["blinds"].replace(" ", "").split("/")]
    if len(bl) < 2:
        raise HandTextError("blinds must look like 100/200 (or 100/200/200 with a big-blind ante)")
    sb, bb = bl[0], bl[1]
    bb_ante = bl[2] if len(bl) > 2 else 0.0

    labels, names, stacks = [], [], []
    for item in _split(b["players"]):
        toks = item.split()
        if len(toks) < 2:
            raise HandTextError(f"player entry {item!r} needs a label and a stack, e.g. 'CO 67000'")
        label, _, name = toks[0].partition("=")
        labels.append(label.upper())
        names.append(name or label)
        stacks.append(_amount(toks[-1]))
    n = len(labels)
    if n < 2:
        raise HandTextError("need at least two players")
    if len(set(labels)) != n:
        raise HandTextError("player labels must be unique")

    antes = [0.0] * n
    blinds = [0.0] * n
    blinds[0], blinds[1] = sb, bb
    antes[1] += bb_ante
    if b.get("ante"):
        antes = [a + _amount(b["ante"].split()[0]) for a in antes]
    lookup = {**{lab: i for i, lab in enumerate(labels)}, **{nm.upper(): i for i, nm in enumerate(names)}}

    def who(tok: str) -> int:
        if tok.upper() not in lookup:
            raise HandTextError(f"unknown player {tok!r} (players: {', '.join(labels)})")
        return lookup[tok.upper()]

    for item in _split(b.get("straddle", "")):
        toks = item.split()
        blinds[who(toks[0])] = _amount(toks[1])

    if n == 2:
        # Typed as button/SB then BB; PHH wants the BB first, and lists the
        # heads-up blinds in reverse player order - which leaves [sb, bb] as is.
        order = [1, 0]
        labels, names, stacks = ([x[i] for i in order] for x in (labels, names, stacks))
        lookup = {**{lab: i for i, lab in enumerate(labels)}, **{nm.upper(): i for i, nm in enumerate(names)}}

    hole = ["????"] * n
    for item in _split(b.get("cards", "")):
        toks = item.split(None, 1)
        c = _cards(toks[1]) if len(toks) > 1 else ""
        if len(c) != 4:
            raise HandTextError(f"cards entry {item!r} should look like 'BTN AsKd'")
        hole[who(toks[0])] = c

    def tokens(street: str) -> list[tuple]:
        out = []
        for item in _split(b.get(street, "")):
            toks = item.split()
            if len(toks) < 2 or toks[1].lower() not in _VERBS:
                raise HandTextError(f"{street}: cannot read action {item!r} (use f, x, c, b <amt>, r <amt>)")
            verb = _VERBS[toks[1].lower()]
            if verb in ("b", "r"):
                if len(toks) < 3:
                    raise HandTextError(f"{street}: {item!r} needs an amount")
                out.append((who(toks[0]), "cbr", _amount(toks[2])))
            else:
                out.append((who(toks[0]), "f" if verb == "f" else "cc", None))
        return out

    h = {"antes": antes, "blinds_or_straddles": blinds, "min_bet": bb, "starting_stacks": stacks,
         "players": names, "id": b["hand"], "source_note": b.get("source", ""), "labels": labels,
         "hole": {i: c for i, c in enumerate(hole) if c != "????"}}
    deals = [f"d dh p{i + 1} {c}" for i, c in enumerate(hole)]
    actions = deals + _preflop_with_folds({**h, "actions": deals}, tokens("preflop"), labels)
    for street, ncards in (("flop", 3), ("turn", 1), ("river", 1)):
        c = b.get(street + "_cards")
        if c is None:
            break
        if len(c) != 2 * ncards:
            raise HandTextError(f"{street}: expected {ncards} card(s), got {c!r}")
        actions.append(f"d db {c}")
        actions += [_fmt_action(t) for t in tokens(street)]
    h["actions"] = actions
    if b.get("pots"):
        h["shown_pots"] = [None if x.strip() in ("?", "") else _amount(x) for x in b["pots"].split("/")]
    seen = "".join(a.split()[-1] for a in actions if a.startswith("d d") and "?" not in a)
    cards = [seen[i : i + 2] for i in range(0, len(seen), 2)]
    if len(set(cards)) != len(cards):
        raise HandTextError("the same card appears twice (check hole cards and board)")
    return h


def _fmt_action(t: tuple) -> str:
    i, kind, amt = t
    if kind == "cbr":
        return f"p{i + 1} cbr {int(amt) if float(amt).is_integer() else round(amt, 2)}"
    return f"p{i + 1} {kind}"


def _preflop_with_folds(h: dict, typed: list[tuple], labels: list[str]) -> list[str]:
    """Preflop actions with a fold inserted for every player who was skipped."""
    from pokerkit import HandHistory
    from pokerkit.notation import parse_action

    safe = {**h, "starting_stacks": [1e9 if s == float("inf") else s for s in h["starting_stacks"]]}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            hh = HandHistory.loads(dump_hand(safe))
            state = hh.create_state()
            for a in hh.actions:
                parse_action(state, a, hh.parse_value)
        except Exception as e:
            raise HandTextError(f"cannot set up the hand: {e}") from None
        out: list[str] = []

        def fold_until(target: int | None) -> None:
            while state.actor_index is not None and state.actor_index != target:
                j = state.actor_index
                if not state.checking_or_calling_amount:
                    before = f" before {labels[target]}" if target is not None else ""
                    raise HandTextError(f"preflop: {labels[j]} still has to act{before} and can check - "
                                        f"write '{labels[j]} x'")
                state.fold()
                out.append(f"p{j + 1} f")

        for t in typed:
            fold_until(t[0])
            action = _fmt_action(t)
            try:
                parse_action(state, action, hh.parse_value)
            except ValueError as e:
                what = f"raise to {t[2]:g}" if t[1] == "cbr" else ("fold" if t[1] == "f" else "check/call")
                raise HandTextError(f"preflop: {labels[t[0]]} {what} is not legal here ({e})") from None
            out.append(action)
        fold_until(None)
    return out


def check_pots(h: dict) -> str | None:
    """Compare the optional `pots: flop / turn / river` line (the pot the broadcast
    showed when each street was dealt) with the pot the typed actions produce.
    Catches a missed call or a misread amount.  Returns a message or None."""
    shown = h.get("shown_pots")
    if not shown:
        return None
    from .replay import replay
    events = replay(h).events
    if not events:
        return None
    e, bb = events[0], h["min_bet"]
    for street, key, want in zip(("flop", "turn", "river"), ("pot_flop_bb", "pot_turn_bb", "pot_river_start_bb"),
                                 shown):
        got = e[key] * bb
        if want is not None and abs(got - want) > max(bb, 0.01 * want):
            return f"pot at the {street} is {got:,.0f} from the typed actions but the stream showed {want:,.0f}"
    return None
