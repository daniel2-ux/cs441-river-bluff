"""Step 5: turn the hand-collected test data into the model's input table.

Reads
  test_data/pokernow/*.csv   PokerNow logs from the team's own games ("Download full log")
  test_data/pokernow/extra_cards.csv   optional: hole cards that are not in a log
  test_data/streams/*.txt    hands typed in from streamed cash games (see test_data/README.md)
Writes
  test_data/test_set.parquet     one row per river bet/raise, same columns as training
  test_data/converted/           every hand as a .phh file, for inspection
and prints what was found and what still needs fixing.

Every hand is replayed in pokerkit first; hands with an illegal action sequence
are reported and left out rather than guessed at.

    python scripts/05_build_test_set.py
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd

from riverbluff.extract import STAT_DTYPE, hand_rows
from riverbluff.handtext import _cards, check_pots, parse_text
from riverbluff.history import prior_stats
from riverbluff.phh import dump_hand, validate_with_pokerkit
from riverbluff.pokernow import parse_log

ROOT = os.path.join(os.path.dirname(__file__), "..")


def _readable(msg: str, labels) -> str:
    return re.sub(r"\bp(\d+)\b", lambda m: labels[int(m.group(1)) - 1] if int(m.group(1)) <= len(labels) else m.group(0), msg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(ROOT, "test_data"), help="folder holding pokernow/ and streams/")
    ap.add_argument("--out", default=None, help="output parquet (default: <dir>/test_set.parquet)")
    args = ap.parse_args()
    out_path = args.out or os.path.join(args.dir, "test_set.parquet")
    conv = os.path.join(os.path.dirname(out_path), "converted")
    os.makedirs(conv, exist_ok=True)

    rows, stats, problems = [], [], []
    uid = 0
    summary = []

    # Hole cards that are not in a PokerNow log (a player told the group, or showed on
    # camera): test_data/pokernow/extra_cards.csv with columns session,hand,player,cards
    extra: dict = {}
    extra_path = os.path.join(args.dir, "pokernow", "extra_cards.csv")
    if os.path.exists(extra_path):
        for r in pd.read_csv(extra_path, dtype=str).fillna("").itertuples(index=False):
            cards = _cards(r.cards)
            if len(cards) != 4:
                problems.append(f"extra_cards.csv: cannot read cards {r.cards!r} for {r.session}#{r.hand}")
                continue
            extra[(r.session.strip(), int(r.hand), r.player.strip().lower())] = cards
    used_extra = set()

    # ---- friends' games: PokerNow logs, in file-name order (name them by date) ----
    logs = sorted(p for p in glob.glob(os.path.join(args.dir, "pokernow", "*.csv"))
                  if os.path.basename(p) != "extra_cards.csv")
    for s_idx, path in enumerate(logs):
        session = os.path.splitext(os.path.basename(path))[0]
        hands, notes = parse_log(path)
        problems += [f"{session}: {n}" for n in notes if "skipped" in n]
        used = 0
        for h in hands:
            ref = f"{session}#{h['number']}"
            for i, name in enumerate(h["players"]):
                key = (session, h["number"], name.strip().lower())
                if key in extra:
                    used_extra.add(key)
                    if i in h["hole"] and h["hole"][i] != extra[key]:
                        problems.append(f"{ref}: extra_cards.csv says {name} had {extra[key]}, the log says {h['hole'][i]}; log kept")
                        continue
                    h["hole"][i] = extra[key]
                    h["actions"][i] = f"d dh p{i + 1} {extra[key]}"
            err = validate_with_pokerkit(h)
            if err:
                problems.append(f"{ref}: {_readable(err, h['players'])}")
                continue
            uid += 1
            used += 1
            # Player ids are PokerNow's own ids, shared across sessions, so a
            # player's history carries over from earlier sessions.
            h = {**h, "players": h["pids"], "names": h["players"]}
            r, s = hand_rows(h, uid, "friends", scope="pokernow", t=s_idx * 1_000_000 + h["number"])
            for row in r:
                row.update(test_source="friends", session=session, hand_ref=ref,
                           player=h["names"][row["seat"]])
            rows += r
            stats += s
            with open(os.path.join(conv, f"friends_{session}_{h['number']:04d}.phh"), "w") as f:
                f.write(dump_hand({**h, "players": h["names"]}))
        summary.append((f"friends/{session}", len(hands), used, [n for n in notes if "owner" in n]))

    for key in sorted(set(extra) - used_extra):
        problems.append(f"extra_cards.csv: no player {key[2]!r} in hand {key[0]}#{key[1]}")
    hist = prior_stats(np.array(stats, dtype=STAT_DTYPE)) if stats else pd.DataFrame()

    # ---- streamed hands: typed notation, no player history ----
    seen_ids = set()
    stream_rows = []
    for path in sorted(glob.glob(os.path.join(args.dir, "streams", "*.txt"))):
        name = os.path.splitext(os.path.basename(path))[0]
        with open(path, encoding="utf-8") as f:
            hands, probs = parse_text(f.read())
        problems += [f"{name}: {p}" for p in probs]
        used = 0
        for h in hands:
            ref = f"{name}:{h['id']}"
            if h["id"] in seen_ids:
                problems.append(f"{ref}: duplicate hand id, second copy ignored")
                continue
            seen_ids.add(h["id"])
            err = validate_with_pokerkit(h)
            if err:
                problems.append(f"{ref}: {_readable(err, h['labels'])}")
                continue
            err = check_pots(h)
            if err:
                problems.append(f"{ref}: {err}")
                continue
            uid += 1
            used += 1
            r, _ = hand_rows(h, uid, "stream", scope=ref, t=0)
            for row in r:
                row.update(test_source="stream", session=name, hand_ref=ref)
            stream_rows += r
            safe = re.sub(r"[^\w.-]", "_", h["id"])
            with open(os.path.join(conv, f"stream_{name}_{safe}.phh"), "w") as f:
                f.write(dump_hand(h))
        summary.append((f"streams/{name}", len(hands) + len(probs), used, []))

    friends = pd.DataFrame(rows)
    if len(friends) and len(hist):
        friends = friends.merge(hist, on=["uid", "seat"], how="left")
    table = pd.concat([friends, pd.DataFrame(stream_rows)], ignore_index=True)

    print("Files")
    for name, found, used, notes in summary:
        print(f"  {name}: {found} hands, {used} usable" + (f"  [{'; '.join(notes)}]" if notes else ""))
    if not summary:
        print("  none found - put PokerNow logs in test_data/pokernow/ and stream hands in test_data/streams/")
    if problems:
        print(f"\nProblems to fix ({len(problems)}):")
        for p in problems:
            print("  -", p)
    if not len(table):
        print("\nNo river bets yet; nothing written.")
        return

    table.to_parquet(out_path, index=False)
    labeled = table["hs"].notna()
    print(f"\nRiver bets: {len(table)}   with the bettor's cards known (usable for testing): {int(labeled.sum())}")
    for src, g in table.groupby("test_source"):
        lab = g[g["hs"].notna()]
        line = f"  {src:8s} river bets={len(g):4d}  usable={len(lab):4d}"
        if len(lab):
            line += f"  bluff rate (HS<0.5)={np.mean(lab['hs'] < 0.5):.2f}  folded-to={np.mean(lab['response'] == 'folded'):.2f}"
        print(line)
    missing = table[~labeled]
    if len(missing):
        print(f"\nRiver bets without the bettor's hole cards ({len(missing)}) - add the cards if you have them:")
        for ref, player in missing[["hand_ref", "player"]].drop_duplicates().itertuples(index=False):
            print(f"  - {ref}  bettor: {player}")
    n = int(labeled.sum())
    print(f"\nTarget in the proposal: 150-200 usable river bets. Current: {n}.")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
