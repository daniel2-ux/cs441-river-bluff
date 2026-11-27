"""Cross-check typed hole cards against the hand-rank captions of the broadcast.

On the river the graphics caption each remaining player's hand ("PAIR OF 8S",
"9 HIGH FLUSH", "ACE HIGH").  The caption is computed by the broadcast from the
real cards, so it is an independent check on the cards that were typed in: the
typed hole cards + board must make the same kind of hand.

    python scripts/stream_audit.py test_data/streams/kpc_s7g4.txt [more files]

Prints one line per player with typed cards: agree / DISAGREE / no caption found.
A wrong suit or kicker that does not change the kind of hand is not caught;
that is what the person checking the video is for.
"""
from __future__ import annotations

import collections
import difflib
import json
import re
import sys
from pathlib import Path

from phevaluator import evaluate_cards

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from riverbluff.handtext import parse_text  # noqa: E402
from stream_hands import norm, split_hands  # noqa: E402

CAPTION = re.compile(r"(STRAIGHT FLUSH|ROYAL FLUSH|FOUR OF A KIND|QUADS|FULL HOUSE|FLUSH|STRAIGHT|THREE OF A KIND|"
                     r"TWO PAIR|PAIR OF|\bHIGH\b)")
KIND = {"ROYAL FLUSH": "straight flush", "STRAIGHT FLUSH": "straight flush", "FOUR OF A KIND": "four of a kind",
        "QUADS": "four of a kind", "FULL HOUSE": "full house", "FLUSH": "flush", "STRAIGHT": "straight",
        "THREE OF A KIND": "three of a kind", "TWO PAIR": "two pair", "PAIR OF": "pair", "HIGH": "high card"}
RANKWORD = {"A": "A", "ACE": "A", "ACES": "A", "K": "K", "KING": "K", "KINGS": "K", "Q": "Q", "QUEEN": "Q",
            "QUEENS": "Q", "J": "J", "JACK": "J", "JACKS": "J", "10": "T", "10S": "T", "T": "T"}


def kind_of(cards: list[str]) -> str:
    r = evaluate_cards(*cards)
    for top, name in ((10, "straight flush"), (166, "four of a kind"), (322, "full house"), (1599, "flush"),
                      (1609, "straight"), (2467, "three of a kind"), (3325, "two pair"), (6185, "pair")):
        if r <= top:
            return name
    return "high card"


def caption_kind(text: str) -> str | None:
    if not CAPTION.search(text):
        return None
    for key, kind in KIND.items():       # most specific first: "QUEEN HIGH STRAIGHT" is a straight
        if key in text:
            return kind
    return None


def pair_rank(text: str) -> str | None:
    m = re.search(r"PAIR OF (\w+?)S?$", text)
    if not m:
        return None
    w = m.group(1)
    return RANKWORD.get(w, w if w in "23456789" else None)


def typed_pair_rank(cards: list[str]) -> str | None:
    c = collections.Counter(x[0] for x in cards)
    pairs = [r for r, n in c.items() if n == 2]
    return max(pairs, key="23456789TJQKA".index) if pairs else None


def captions_for_hand(frames: list[dict], names: list[str]) -> dict[str, collections.Counter]:
    """player name -> Counter of captions seen next to that player's box on river frames."""
    out: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for r in frames:
        if r["board"] != 5:
            continue
        boxes = [(norm(t), x, y, w, h) for t, x, y, w, h in r["boxes"] if y < 0.9]
        for t, x, y, w, h in boxes:
            if not caption_kind(t) or "OUTS" in t:
                continue
            best, best_d = None, 9.0
            for t2, x2, y2, w2, h2 in boxes:
                dy = y - y2
                if not (0.04 < dy < 0.11) or abs((x + w / 2) - (x2 + w2 / 2)) > 0.14:
                    continue
                match = difflib.get_close_matches(t2, names, n=1, cutoff=0.75)
                if match and dy < best_d:
                    best, best_d = match[0], dy
            if best:
                out[best][t] += 1
    return out


def main() -> int:
    disagree = agree = missing = 0
    for path in map(Path, sys.argv[1:]):
        text = path.read_text(encoding="utf-8")
        vid = re.search(r"watch\?v=([\w-]{11})", text)
        index = ROOT / "data" / "interim" / "streams" / (vid.group(1) if vid else "?") / "index.jsonl"
        if not index.exists():
            print(f"{path.name}: no index for this video on this computer, skipped")
            continue
        hands = split_hands([json.loads(l) for l in open(index)])
        typed, _ = parse_text(text)
        for h in typed:
            # find the hand by its video time (hand numbers can shift if the split is redone)
            tm = re.search(r"(\d+):(\d\d):(\d\d)", h.get("source_note", ""))
            board = "".join(a.split()[-1] for a in h["actions"] if a.startswith("d db"))
            if not tm or len(board) != 10:
                continue
            t0 = int(tm.group(1)) * 3600 + int(tm.group(2)) * 60 + int(tm.group(3))
            frames = min(hands, key=lambda hd: abs(hd[0]["t"] - t0))
            if abs(frames[0]["t"] - t0) > 30:
                continue
            board_cards = [board[i:i + 2] for i in range(0, 10, 2)]
            names = [n.replace("_", " ").upper() for n in h["players"]]
            caps = captions_for_hand(frames, names)
            for seat, hole in h["hole"].items():
                name = names[seat]
                cards = [hole[:2], hole[2:]] + board_cards
                want = kind_of(cards)
                seen = caps.get(name)
                if not seen:
                    missing += 1
                    print(f"  no caption  {h['id']} {name} {hole}: typed cards make {want}")
                    continue
                cap = seen.most_common(1)[0][0]
                ok = caption_kind(cap) == want
                if ok and want == "pair" and pair_rank(cap) and typed_pair_rank(cards):
                    ok = pair_rank(cap) == typed_pair_rank(cards)
                agree += ok
                disagree += not ok
                print(f"  {'agree     ' if ok else 'DISAGREE  '}  {h['id']} {name} {hole}: typed cards make {want}; "
                      f"broadcast says {cap!r}")
    print(f"{agree} agree, {disagree} disagree, {missing} without a caption")
    return 1 if disagree else 0


if __name__ == "__main__":
    sys.exit(main())
