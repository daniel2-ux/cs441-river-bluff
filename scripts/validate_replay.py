"""Cross-check the fast replay against pokerkit, the reference PHH engine.

For a random sample of hands, every river bet/raise found by riverbluff.replay
must match pokerkit's own state just before that action: total pot, the
bettor's stack, and the amount the bettor still owed.

    python scripts/validate_replay.py data/raw/phh-dataset 60
"""
import glob
import os
import random
import sys

from pokerkit import HandHistory

from riverbluff.phh import parse_hand, split_hands
from riverbluff.replay import replay


def pokerkit_river_bets(block: str):
    hh = HandHistory.loads(block)
    out = []
    prev = None
    for state, action in hh.state_actions:
        if action is not None and " cbr " in action and state.street_index == 3 and prev is not None:
            i = int(action.split()[0][1:]) - 1
            out.append((i, float(prev[0]), float(prev[1][i]), float(max(prev[2]) - prev[2][i])))
        prev = (state.total_pot_amount, list(state.stacks), list(state.bets))
    return out


def main(root: str, n_files: int) -> None:
    random.seed(0)
    files = glob.glob(os.path.join(root, "data/handhq/*/*/*.phhs"))
    sample = random.sample(files, n_files) + random.sample(
        glob.glob(os.path.join(root, "data/pluribus/*/*.phh")), n_files * 20)
    hands = events = bad = errors = heads_up = 0
    for path in sample:
        with open(path, encoding="utf-8") as f:
            blocks = split_hands(f.read())
        if path.endswith(".phhs"):
            blocks = random.sample(blocks, min(60, len(blocks)))
        for block in blocks:
            hands += 1
            mine = replay(parse_hand(block))
            try:
                ref = pokerkit_river_bets(block)
            except Exception as e:  # pokerkit could not replay the hand
                errors += 1
                continue
            heads_up += mine.n_players == 2
            got = [(e["seat"], e["pot_before_bb"] * e["bb"], e["stack_behind_bb"] * e["bb"],
                    e["owed_bb"] * e["bb"]) for e in mine.events]
            events += len(ref)
            ok = len(got) == len(ref) and all(
                g[0] == r[0] and all(a == b or abs(a - b) < 1e-6 for a, b in zip(g[1:], r[1:]))
                for g, r in zip(got, ref))
            if not ok:
                bad += 1
                if bad <= 5:
                    print("MISMATCH", path, "\n  mine", got, "\n  ref ", ref)
    print(f"hands={hands} (heads-up={heads_up}) river_bets={events} "
          f"mismatched_hands={bad} pokerkit_errors={errors}")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 60)
