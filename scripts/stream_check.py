"""Check typed stream hands: legal in pokerkit, pots match the broadcast, river bets found.

    python scripts/stream_check.py test_data/streams/kpc_s7g4.txt
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from riverbluff.handstrength import hand_strength
from riverbluff.handtext import check_pots, parse_text
from riverbluff.phh import validate_with_pokerkit
from riverbluff.replay import replay


def main() -> int:
    bad = 0
    for path in sys.argv[1:]:
        hands, problems = parse_text(Path(path).read_text(encoding="utf-8"))
        for p in problems:
            bad += 1
            print("PROBLEM", p)
        for h in hands:
            err = validate_with_pokerkit(h) or check_pots(h)
            if err:
                bad += 1
                for i, lab in enumerate(h["labels"], 1):
                    err = err.replace(f"p{i} ", f"{lab} ")
                print(f"PROBLEM hand {h['id']}: {err}")
                continue
            rep = replay(h)
            if not rep.events:
                print(f"ok      hand {h['id']}: no river bet or raise")
            for e in rep.events:
                who = h["labels"][e["seat"]]
                if e["hole"] and "?" not in e["hole"]:
                    hs = hand_strength(e["hole"], e["board"])[0]
                    tag = f"cards {e['hole']} HS {hs:.2f}"
                else:
                    tag = "CARDS MISSING"
                print(f"ok      hand {h['id']}: {who} bets {e['added_bb'] * e['bb']:,.0f} into "
                      f"{e['pot_before_bb'] * e['bb']:,.0f} on {e['board']}  {tag}")
    print(f"{bad} problem(s)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
