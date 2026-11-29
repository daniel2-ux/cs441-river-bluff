"""Convert a PokerNow game log (the CSV from "Download full log") into hands.

Each no-limit hold'em hand becomes a PHH-style dict that the same replay and
feature code used for training can read.  Hole cards come from the log's
"shows a ..." lines, plus the log owner's own cards ("Your hand is ...") when
the owner can be identified.
"""
from __future__ import annotations

import csv
import re

_SUIT = {"♠": "s", "♥": "h", "♦": "d", "♣": "c"}
_CARD = re.compile(r"(10|[2-9TJQKA])([♠♥♦♣])")
_PLAYER = r'"(?P<name>.*) @ (?P<pid>[^"@\s]+)"'
_START = re.compile(r"^-- starting hand #(?P<no>\d+)(?: \(id: (?P<id>\w+)\))?\s+"
                    r"(?:\((?P<game>[^)]*)\)|(?P<game2>[^()]*?))\s+"       # newer logs: no parentheses
                    r"\((?:dealer: " + _PLAYER + r"|dead button)\) --")
_STACK = re.compile(r'#(\d+) "(.*?) @ ([^"@\s]+)" \(([\d.]+)\)')
_ACT = re.compile(r"^" + _PLAYER + r" (?P<verb>posts an ante of|posts a small blind of|posts a big blind of|"
                  r"posts a missing small blind of|posts a missed big blind of|posts a straddle of|"
                  r"calls|bets|raises to|checks|folds|shows a)\s*(?P<rest>.*)$")
_BOARD = re.compile(r"^(Flop|Turn|River)(?P<second> \(second run\))?:\s*(?P<rest>.*)$")


def _cards(text: str) -> str:
    return "".join(("T" if r == "10" else r) + _SUIT[s] for r, s in _CARD.findall(text))


def read_log(path: str) -> list[str]:
    """Log entries, oldest first."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if rows and "entry" not in rows[0]:
        # some saved logs lost their header row: entry, at, order
        with open(path, encoding="utf-8-sig", newline="") as f:
            raw = [r for r in csv.reader(f) if r]
        if raw and len(raw[0]) == 3 and raw[0][2].isdigit() and any(r[0].startswith("-- starting hand") for r in raw[:400]):
            rows = [{"entry": r[0], "at": r[1], "order": r[2]} for r in raw if len(r) == 3]
        else:
            raise ValueError(f"{path} is not a PokerNow log (no 'entry' column)")
    if rows and "order" in rows[0]:
        rows.sort(key=lambda r: int(r["order"]))
    else:
        rows.reverse()  # PokerNow writes newest first
    return [_unmangle(r["entry"]) for r in rows]


def _unmangle(entry: str) -> str:
    """A log re-saved by a spreadsheet can have its suit symbols double-encoded ("â™£" for "♣")."""
    if "â™" not in entry:
        return entry
    try:
        return entry.encode("cp1252").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return entry


def parse_log(path: str) -> tuple[list[dict], list[str]]:
    """Returns (hands, notes).  Each hand: PHH fields plus
    'number', 'hole' ({player index: cards}), 'owner_cards', 'pids'."""
    entries = read_log(path)
    hands: list[dict] = []
    notes: list[str] = []
    cur: list[str] | None = None
    for e in entries:
        if e.startswith("-- starting hand"):
            cur = [e]
        elif cur is not None:
            cur.append(e)
            if e.startswith("-- ending hand"):
                try:
                    h = _parse_hand(cur)
                except Exception as ex:
                    notes.append(f"hand skipped ({cur[0][:40]}...): {ex}")
                    h = None
                if h is not None:
                    hands.append(h)
                cur = None
    _fill_owner_cards(hands, notes)
    return hands, notes


def _parse_hand(lines: list[str]) -> dict | None:
    m = _START.match(lines[0])
    if not m:
        raise ValueError("unrecognised hand header")
    if "No Limit Texas Hold'em" not in (m.group("game") or m.group("game2") or ""):
        return None  # other game types (PLO, ...) are not part of this project
    dealer = m.group("pid")
    seats = []
    for line in lines:
        if line.startswith("Player stacks:"):
            seats = [(int(s), name, pid, float(stack)) for s, name, pid, stack in _STACK.findall(line)]
            break
    if len(seats) < 2:
        raise ValueError("no player stacks line")
    seats.sort()

    antes: dict[str, float] = {}
    live: dict[str, float] = {}
    off_position: set[str] = set()   # live blinds posted out of turn (missed big blind)
    small_blind = big_blind = None
    actions: list[tuple] = []
    shows: dict[str, str] = {}
    owner_cards = None
    bb_amount = 0.0
    for line in lines[1:]:
        if line.startswith("Your hand is"):
            owner_cards = _cards(line)
            continue
        b = _BOARD.match(line)
        if b:
            if not b.group("second"):
                inside = b.group("rest")
                new = inside[inside.index("[") :] if "[" in inside else inside
                actions.append(("board", _cards(new)))
            continue
        a = _ACT.match(line)
        if not a:
            continue
        pid, verb, rest = a.group("pid"), a.group("verb"), a.group("rest")
        num = re.match(r"([\d.]+)", rest)
        amount = float(num.group(1).rstrip(".")) if num else 0.0
        if verb == "posts an ante of":
            antes[pid] = antes.get(pid, 0.0) + amount
        elif verb == "posts a missing small blind of":
            antes[pid] = antes.get(pid, 0.0) + amount          # dead money
        elif verb == "posts a small blind of":
            live[pid] = amount
            small_blind = pid
        elif verb == "posts a big blind of":
            live[pid] = max(live.get(pid, 0.0), amount)
            big_blind = pid
            bb_amount = max(bb_amount, amount)
        elif verb == "posts a missed big blind of":
            live[pid] = max(live.get(pid, 0.0), amount)
            off_position.add(pid)
            bb_amount = max(bb_amount, amount)
        elif verb == "posts a straddle of":
            live[pid] = amount
        elif verb == "calls" or verb == "checks":
            actions.append((pid, "cc"))
        elif verb == "bets" or verb == "raises to":
            actions.append((pid, "cbr", amount))
        elif verb == "folds":
            actions.append((pid, "f"))
        elif verb == "shows a":
            c = _cards(rest)
            if len(c) == 4:
                shows[pid] = c

    # PHH order: first seat to the dealer's left ... dealer last.
    pids = [p for _, _, p, _ in seats]
    if dealer in pids:
        k = (pids.index(dealer) + 1) % len(pids)
    elif small_blind in pids:
        k = pids.index(small_blind)
    elif big_blind in pids:
        k = pids.index(big_blind)
    else:
        raise ValueError("cannot work out seating order")
    seats = seats[k:] + seats[:k]
    pids = [p for _, _, p, _ in seats]
    if big_blind in pids and big_blind not in off_position and len(pids) > 2:
        # With a dead small blind the big blind sits first; otherwise second.
        expect = 1 if small_blind in pids else 0
        if pids.index(big_blind) != expect:
            shift = pids.index(big_blind) - expect
            seats = seats[shift:] + seats[:shift]
            pids = [p for _, _, p, _ in seats]
    index = {p: i for i, p in enumerate(pids)}
    n = len(pids)

    ante_list = [antes.get(p, 0.0) for p in pids]
    blind_list = [(-live[p] if p in off_position and p != big_blind else live.get(p, 0.0)) for p in pids]
    if n == 2:  # PHH lists heads-up antes/blinds in reverse player order
        ante_list.reverse()
        blind_list.reverse()

    out = [f"d dh p{i + 1} {shows.get(p, '????')}" for i, p in enumerate(pids)]
    for a in actions:
        if a[0] == "board":
            out.append(f"d db {a[1]}")
        elif a[0] not in index:
            raise ValueError(f"action by a player who is not in the hand: {a[0]}")
        elif a[1] == "cbr":
            amt = a[2]
            out.append(f"p{index[a[0]] + 1} cbr {int(amt) if float(amt).is_integer() else round(amt, 2)}")
        else:
            out.append(f"p{index[a[0]] + 1} {a[1]}")
    return {
        "number": int(m.group("no")),
        "hand_id": m.group("id"),
        "shown": sorted(index[p] for p in shows if p in index),
        "antes": ante_list,
        "blinds_or_straddles": blind_list,
        "min_bet": bb_amount or max(abs(x) for x in blind_list),
        "starting_stacks": [s for _, _, _, s in seats],
        "actions": out,
        "players": [nm for _, nm, _, _ in seats],
        "pids": pids,
        "hole": {index[p]: c for p, c in shows.items() if p in index},
        "owner_cards": owner_cards,
    }


def _fill_owner_cards(hands: list[dict], notes: list[str]) -> None:
    """The log owner's cards appear as "Your hand is ..." in every hand.  The
    owner is the one player whose shown cards always equal those cards."""
    agree: dict[str, int] = {}
    disagree: set[str] = set()
    for h in hands:
        if not h["owner_cards"]:
            continue
        mine = set(_pairs(h["owner_cards"]))
        for i, c in h["hole"].items():
            pid = h["pids"][i]
            if set(_pairs(c)) == mine:
                agree[pid] = agree.get(pid, 0) + 1
            else:
                disagree.add(pid)
    owners = [p for p, k in agree.items() if k >= 2 and p not in disagree]
    if len(owners) != 1:
        if any(h["owner_cards"] for h in hands):
            notes.append("log owner not identified; only cards from 'shows' lines are used")
        return
    owner = owners[0]
    filled = 0
    for h in hands:
        if h["owner_cards"] and owner in h["pids"]:
            i = h["pids"].index(owner)
            h["owner_index"] = i
            if i not in h["hole"]:
                h["hole"][i] = h["owner_cards"]
                h["actions"][i] = f"d dh p{i + 1} {h['owner_cards']}"
                filled += 1
    notes.append(f"log owner identified ({owner}); their cards filled in for {filled} more hands")


def _pairs(c: str) -> list[str]:
    return [c[i : i + 2] for i in range(0, len(c), 2)]
