"""The application: bluff probability for river bets, compared with pot odds.

Type a hand in the stream notation (see test_data/README.md) and get, for every
river bet or raise in it, the estimated chance that it is a bluff and the pot
odds the caller is getting.  The bettor's hole cards are not needed; if they are
given, the actual hand strength is shown next to the estimate.

    python scripts/predict.py test_data/examples/stream_format_example.txt
    python scripts/predict.py my_hand.txt --model lightgbm
"""
import argparse
import os

import joblib
import pandas as pd

from riverbluff.data import ROOT
from riverbluff.extract import hand_rows
from riverbluff.features import build_features
from riverbluff.handtext import parse_text
from riverbluff.models import predict
from riverbluff.phh import validate_with_pokerkit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file", help="hands in the text notation")
    ap.add_argument("--model", default="lightgbm_pooled", help="model name under models/ (default: lightgbm_pooled)")
    args = ap.parse_args()
    path = os.path.join(ROOT, "models", f"{args.model}_thr50.joblib")
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found - run scripts/03_train.py first")
    saved = joblib.load(path)
    with open(args.file, encoding="utf-8") as f:
        hands, problems = parse_text(f.read())
    for p in problems:
        print("could not read:", p)
    for k, h in enumerate(hands):
        err = validate_with_pokerkit(h)
        if err:
            print(f"\n{h['id']}: {err}")
            continue
        rows, _ = hand_rows(h, k, "input")
        if not rows:
            print(f"\n{h['id']}: no river bet in this hand")
            continue
        ev = pd.DataFrame(rows)
        X = build_features(ev)
        p_bluff = predict(saved["model"], X[saved["features"]])
        for r, feat, p in zip(rows, X.itertuples(index=False), p_bluff):
            call = r["bet_to_bb"] - r["prev_bet_bb"]
            need = feat.caller_pot_odds
            kind = "raises to" if r["river_prior_bets"] else "bets"
            print(f"\n{h['id']}: {r['player']} {kind} {r['bet_to_bb']:g} bb into a pot of {r['pot_before_bb']:g} bb "
                  f"({feat.bet_to_pot:.0%} of the pot)")
            print(f"  estimated chance this is a bluff : {p:.0%}")
            print(f"  pot odds: calling {call:g} bb must win more than {need:.0%} of the time")
            verdict = ("above the pot odds - a hand that beats only bluffs can call" if p > need
                       else "below the pot odds - a hand that beats only bluffs should fold")
            print(f"  -> {verdict}")
            if r["hs"] == r["hs"]:
                what = "a bluff" if r["hs"] < 0.5 else "a value bet"
                print(f"  (actual hand {r['hole']}: strength {r['hs']:.2f}, i.e. {what} under the HS < 0.5 definition)")


if __name__ == "__main__":
    main()
