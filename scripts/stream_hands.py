"""Split an indexed stream into hands and prepare evidence for the river-bet hands.

Step 2 of collecting stream hands.  Reads the index written by stream_index.py
and, for every hand in which somebody bets or raises on the river, writes

    <out>/hands/h###.log     what the graphics said, in order, with timestamps
    <out>/hands/h###_a.jpg   the frame showing the most players (hole cards)
    <out>/hands/h###_b.jpg   the frame of the river bet
    <out>/hands/h###_c.jpg   the last frame of the hand
    <out>/hands.tsv          one line per hand of the whole session

The .log is machine-read text and can be wrong; the hand is typed from the log
and checked against the frames (and, by a person, against the video).

    python scripts/stream_hands.py data/interim/streams/VIDEO_ID --url https://youtu.be/VIDEO_ID
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from PIL import Image, ImageDraw

ACTION = re.compile(r"^(CHECK|FOLD|CALL|BET|RAISE|LIMP|ALL[ -]?IN|STRADDLE|\d-?BET|RE-?RAISE|POST|MUCK|SHOW|WIN)", re.I)
AGGR = re.compile(r"^(BET|RAISE|ALL[ -]?IN|\d-?BET|RE-?RAISE)", re.I)
# position labels; a trailing "/S" (read as IS, 1S, S) marks a straddle: UG/S, +1/S
POS_RE = re.compile(r"^(UTG|UG|\+[123]|LJ|HJ|CO|BTN|D|SB|BB|MP)([/I1L|]?S)?$")


def is_pos(t: str) -> bool:
    return bool(POS_RE.match(t))
STACK = re.compile(r"^\$?\d[\d,]*(\.\d+)?[KM]$|^\$?\d{1,3}(,\d{3})+$|^\d{3,}$")
NAME = re.compile(r"^[A-Z][A-Z0-9 .'\-]{1,18}$")
JUNK = {"WPT", "GLOBAL", "WPT GLOBAL", "KPC", "KPC LIVE", "LIVE", "OUTS", "K", "KJ", "BKJ"}
LOOKALIKE = str.maketrans("АВЕКМНОРСТХаеорсх", "ABEKMHOPCTXaeopcx")
STREET = {0: "preflop", 3: "flop", 4: "turn", 5: "river"}


def norm(t: str) -> str:
    return " ".join(t.translate(LOOKALIKE).upper().split())


def hms(t: float) -> str:
    t = int(t)
    return f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}"


def pot_value(s: str | None) -> float | None:
    if not s:
        return None
    s = s.replace(",", "").upper()
    mult = 1e3 if s.endswith("K") else 1e6 if s.endswith("M") else 1
    try:
        return float(s.rstrip("KM")) * mult
    except ValueError:
        return None


def rows(boxes: list, known: set | None = None) -> list[dict]:
    """Player boxes in a frame: name, position, stack and action text, matched by layout."""
    items = [(norm(t), x, y, w, h) for t, x, y, w, h in boxes if y < 0.88]
    out = []
    for t, x, y, w, h in items:
        tail = t.rsplit(" ", 1)
        glued = len(tail) == 2 and is_pos(tail[1])     # "ELTON TSANG UTG" read as one box
        if glued:
            t = tail[0]
        if not NAME.match(t) or t in JUNK or is_pos(t) or ACTION.match(t) or STACK.match(t) or "OUTS" in t:
            continue
        cy, x1 = y + h / 2, x + w
        pos, stack, act = (tail[1] if glued else None), None, None
        best_s = best_a = 9.0
        for t2, x2, y2, w2, h2 in items:
            cy2, x12 = y2 + h2 / 2, x2 + w2
            near_x = x2 < x1 + 0.13 and x12 > x - 0.13
            if is_pos(t2) and -0.02 < cy - cy2 < 0.06 and near_x:
                pos = pos or t2          # same line as the name (2026 layout) or the line above (older)
            elif STACK.match(t2) and 0.008 < cy - cy2 < 0.06 and near_x and cy - cy2 < best_s:
                stack, best_s = t2, cy - cy2
            elif ACTION.match(t2) and 0.008 < cy2 - cy < 0.06 and cy2 - cy < best_a and near_x:
                act, best_a = t2, cy2 - cy
        # an all-in player's stack turns into a warning sign; keep the box if the name is already known.
        # (Anything looser also picks up the hand-history panel, which lists old actions without stacks.)
        if pos or stack or (known and t in known and act and act.upper().startswith("ALL")):
            out.append({"name": t, "pos": pos, "stack": stack, "act": act, "y": round(y, 3), "x": round(x, 3)})
    return out


def split_hands(recs: list[dict]) -> list[list[dict]]:
    """Cut the session into hands.  Within a hand the pot never shrinks and board
    cards never disappear, so a new hand starts after the graphics were away for
    a while, or when the board or the pot resets and stays reset for two frames
    (a single misread frame must not cut a hand in two)."""
    bar = [r for r in recs if r["bar"]]
    hands, cur = [], []
    last_pot, last_board, last_t = None, 0, None

    def resets(r: dict) -> bool:
        pot = pot_value(r["pot"])
        return r["board"] < min(last_board, 3) or (
            pot is not None and last_pot is not None and pot < last_pot * 0.6 and r["board"] <= last_board)

    for i, r in enumerate(bar):
        gap = last_t is not None and r["t"] - last_t >= 8
        new = bool(cur) and (gap or (resets(r) and (i + 1 == len(bar) or resets(bar[i + 1]))))
        if new:
            hands.append(cur)
            cur, last_pot, last_board = [], None, 0
        elif cur and resets(r):
            continue                      # one-frame glitch: drop the frame
        cur.append(r)
        pot = pot_value(r["pot"])
        if pot is not None:
            last_pot = pot if last_pot is None else max(last_pot, pot)
        last_board = max(last_board, r["board"])
        last_t = r["t"]
    if cur:
        hands.append(cur)
    return [h for h in hands if len(h) >= 5]


def describe(hand: list[dict]) -> dict:
    """Event log of a hand and whether somebody was aggressive on the river."""
    lines, seen, roster = [], set(), {}
    stale, last_pairs = set(), set()
    river_aggr, river_pot0, river_pot1 = [], None, None
    prev_street, prev_pot = None, None
    best_rows, frame_a, frame_b = -1, None, None
    shown = 0                                  # board cards dealt so far (never decreases)
    for i, r in enumerate(hand):
        nxt = hand[i + 1]["board"] if i + 1 < len(hand) else r["board"]
        if r["board"] > shown and nxt >= r["board"]:
            shown = r["board"]                 # the end-of-hand graphics grey cards out; ignore drops
        street = STREET.get(shown, f"board{shown}")
        rr = rows(r["boxes"], set(roster))
        r["_rows"] = rr
        pot = pot_value(r["pot"])
        if street != prev_street:
            lines.append(f"--- {street}  (pot {r['pot']})  {hms(r['t'])}")
            seen = set()
            stale = set(last_pairs)      # labels of the previous street linger for a frame or two
            prev_street = street
        if pot != prev_pot and pot is not None:
            lines.append(f"{hms(r['t'])}  pot -> {r['pot']}")
            prev_pot = pot
        if len(rr) > best_rows:
            best_rows, frame_a = len(rr), r
        if shown == 5 and pot is not None:
            river_pot0 = pot if river_pot0 is None else river_pot0
            river_pot1 = pot
        pairs = {(p["name"], p["act"]) for p in rr if p["act"]}
        stale &= pairs
        last_pairs = pairs
        for p in rr:
            who = roster.setdefault(p["name"], {"pos": None, "first_stack": None, "t": r["t"], "n": 0})
            who["n"] += 1
            who["pos"] = who["pos"] or p["pos"]
            who["first_stack"] = who["first_stack"] or p["stack"]
            key = (p["name"], p["act"])
            if p["act"] and key not in seen and key not in stale:
                seen.add(key)
                lines.append(f"{hms(r['t'])}  {p['name']} [{p['pos'] or '?'}] stack {p['stack'] or '?'}: {p['act']}")
                if shown == 5 and AGGR.match(p["act"]):
                    river_aggr.append((p["name"], p["act"]))
                    frame_b = frame_b or r
    # a river bet shows as an action label; a pot that grows on the river is a second sign
    grew = river_pot0 is not None and river_pot1 is not None and river_pot1 > river_pot0
    return {"lines": lines, "roster": roster, "river_aggr": river_aggr, "river_pot_grew": grew,
            "frame_a": frame_a, "frame_b": frame_b, "max_board": shown}


def evidence(frame_path: Path, out: Path, label: str) -> None:
    """Left third at full size (player list) + right box and board strip beside it."""
    img = Image.open(frame_path).convert("RGB")
    w, h = img.size
    left = img.crop((0, 0, int(0.34 * w), int(0.90 * h)))
    right = img.crop((int(0.70 * w), 0, w, int(0.90 * h)))
    board = img.crop((int(0.38 * w), int(0.80 * h), int(0.62 * w), int(0.97 * h)))
    tile = Image.new("RGB", (left.width + right.width, left.height + board.height + 40), "black")
    tile.paste(left, (0, 40))
    tile.paste(right, (left.width, 40))
    tile.paste(board, ((tile.width - board.width) // 2, 40 + left.height))
    ImageDraw.Draw(tile).text((10, 10), label, fill="yellow")
    tile.save(out, quality=88)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=Path, help="index directory written by stream_index.py")
    ap.add_argument("--url", default="", help="video URL, used for timestamp links in the logs")
    ap.add_argument("--all", action="store_true", help="write evidence for every hand, not only river bets")
    a = ap.parse_args()

    recs = [json.loads(l) for l in open(a.dir / "index.jsonl")]
    hands = split_hands(recs)
    out = a.dir / "hands"
    out.mkdir(exist_ok=True)
    for old in out.glob("h*"):
        old.unlink()
    n_river = 0
    with open(a.dir / "hands.tsv", "w") as tsv:
        tsv.write("hand\tstart\tend\tmax_board\triver_bet\tplayers_seen\triver_actions\n")
        for i, hand in enumerate(hands, 1):
            d = describe(hand)
            t0, t1 = hand[0]["t"], hand[-1]["t"]
            is_river = bool(d["river_aggr"]) or d["river_pot_grew"]
            tsv.write(f"h{i:03d}\t{hms(t0)}\t{hms(t1)}\t{d['max_board']}\t{int(is_river)}\t{sum(v['n'] >= 3 for v in d['roster'].values())}\t"
                      f"{'; '.join(n + ' ' + x for n, x in d['river_aggr'])}\n")
            if not (is_river or a.all):
                continue
            n_river += is_river
            link = f"{a.url}{'&' if '?' in a.url else '?'}t={int(t0)}" if a.url else ""
            head = [f"hand h{i:03d}   video time {hms(t0)} - {hms(t1)}   {link}",
                    "players seen (position, first stack shown, first seen at):"]
            head += [f"  {n} [{v['pos'] or '?'}] {v['first_stack'] or '?'}  {hms(v['t'])}"
                     for n, v in sorted(d["roster"].items(), key=lambda kv: kv[1]["t"]) if v["n"] >= 3]
            (out / f"h{i:03d}.log").write_text("\n".join(head + [""] + d["lines"]) + "\n")
            last = next((r for r in reversed(hand) if r.get("_rows")), hand[-1])
            for tag, fr in (("a", d["frame_a"]), ("b", d["frame_b"]), ("c", last)):
                if fr is not None:
                    evidence(a.dir / "frames" / fr["frame"], out / f"h{i:03d}_{tag}.jpg",
                             f"h{i:03d} {tag}  {hms(fr['t'])}  pot {fr['pot']}  board cards {fr['board']}")
    print(f"{len(hands)} hands, {n_river} with a river bet or raise -> {out}")


if __name__ == "__main__":
    main()
