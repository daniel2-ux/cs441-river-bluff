# River Bluff Predictor for No-Limit Texas Hold'em

CS 441 final project (Ding, Shen, Wu). Given only what is public at the table when an opponent bets or raises
on the river, estimate the probability that the bet is a bluff. A bet is labeled a bluff when the bettor's
river hand strength (HS, the share of possible opponent holdings it beats) is below 0.5; 0.6 and 0.7 are
also evaluated.

## Status

| Step | State |
|---|---|
| Training data: 21.6M online hands (HandHQ) + 10k Pluribus hands downloaded, parsed, labeled | done |
| Features, baselines, logistic regression, random forest, XGBoost, LightGBM | done |
| Proposal experiments on held-out public data (model comparison, player history, adding Pluribus, bluff threshold, feature groups) | done, see `reports/RESULTS.md` |
| Final models saved for the test set | done, in `models/` |
| Tools to collect and check the test set (PokerNow logs, typed stream hands) | done, see `test_data/README.md` |
| Test set, streams: 188 river bets read from nine full KPC LIVE cash-game streams | done; every bet checked against its broadcast frame by the team (`test_data/streams/review_results.tsv`) |
| Test set, PokerNow: public logs of another group's weekly home game (187 nights, 19.5k hands) instead of our own games | done, see `test_data/README.md` |
| Final scoring on the test set | done, `reports/TEST_RESULTS.md` (one command to rerun) |
| Final report / presentation | to do (people), from `reports/` |

## Development results in brief

Held-out HandHQ hands (21–26 July 2009, 69,551 river bets, 20.6% bluffs), public features only:

| Model | ROC-AUC |
|---|---|
| Base rate | 0.500 |
| Bet size, learned (baseline) | 0.549 |
| Logistic regression | 0.646 |
| Random forest | 0.675 |
| LightGBM | 0.692 |
| LightGBM + player history | 0.740 |

The proposal's target was ROC-AUC ≥ 0.65 and a clear gain over the bet-size baseline; on this data LightGBM
meets both. On the Pluribus hands, a different player pool, the same model drops to 0.546, and pooling
Pluribus into training brings it back to 0.605 in cross-validation. Whether the models carry over to our
own test set is the open question. Full tables, confidence intervals, calibration and figures are in
[`reports/RESULTS.md`](reports/RESULTS.md).

## Reproduce

```bash
python3.12 -m venv .venv && .venv/bin/pip install -e . pytest    # macOS also needs: brew install libomp
git clone --depth 1 https://github.com/uoftcprg/phh-dataset.git data/raw/phh-dataset   # ~17 GB on disk

.venv/bin/python scripts/01_extract.py    # every river bet in 21.6M hands (~4 min on 10 cores)
.venv/bin/python scripts/02_history.py    # player-history totals, merged table (~30 s)
.venv/bin/python scripts/03_train.py      # experiments + final models (~20 min)
.venv/bin/python scripts/04_report.py     # reports/RESULTS.md and figures

.venv/bin/python scripts/05_build_test_set.py   # after adding files under test_data/
.venv/bin/python scripts/06_evaluate_test.py    # reports/TEST_RESULTS.md

.venv/bin/python scripts/predict.py test_data/examples/stream_format_example.txt   # the application
.venv/bin/python -m pytest                                                         # 15 tests
.venv/bin/python scripts/validate_replay.py data/raw/phh-dataset 150               # replay vs. pokerkit
```

## Layout

```
src/riverbluff/
  phh.py           fast PHH reader, PHH writer, strict pokerkit validation
  replay.py        replays a hand; records what was public at each river bet
  handstrength.py  HS on the final board
  extract.py       hands -> river-bet rows and per-player history rows
  history.py       player statistics from earlier hands only
  features.py      the feature matrix (public information only)
  models.py        baselines and model factories
  metrics.py       ROC-AUC, PR-AUC, calibration, bootstrap intervals
  pokernow.py      PokerNow log -> hands
  handtext.py      typed stream-hand notation -> hands (+ check against on-screen pots)
  reporting.py     figures and tables
scripts/           numbered pipeline steps, predict.py, validate_replay.py,
                   stream_*.py (index a stream video, prepare hands, check, audit, review page)
tests/             unit tests
test_data/         the hand-collected test set and its guide
reports/           results (generated)
models/            saved final models (generated, not in git)
data/              raw and derived training data (generated, not in git)
```

## What is not in this repository

- **Raw and derived training data** (`data/`): downloaded and rebuilt by steps 01-02.
- **Trained models** (`models/*.joblib`): rebuilt by step 03.
- **Stream videos and frames**: the typed hands in `test_data/streams/*.txt` carry the YouTube link and
  time of every hand; `scripts/stream_index.py` and `scripts/stream_hands.py` rebuild the frames from a
  downloaded video. The frames the team checked the hands against are not published because they are
  stills of someone else's broadcast.
- **PokerNow logs**: they belong to their authors; `test_data/README.md` says where to clone them from.
- **`test_data/test_set.parquet`**: written by step 05 once the PokerNow logs are in place.

## How it works

**Label.** HS = (holdings beaten + half of holdings tied) / 990, over all two-card holdings from the 45
unseen cards on the final board. Bluff = HS < threshold. `hs_strict` (ties not counted) is stored as well.

**Examples.** Every bet or raise on the river. In HandHQ the bettor's cards are known only at showdown, so
training uses river bets that were called with the bettor as the last aggressor (the bettor must show):
1,070,875 bets. Pluribus records all hole cards: 1,852 river bets, including those everyone folded to.

**Features** (68 public + 8 player-history), all available at the moment of the bet:
bet size relative to the pot and the pot odds it offers; whether it is a raise or check-raise; effective
stack and stack-to-pot ratio; position and number of players; the bettor's own line on each earlier street
and who was the aggressor; bet sizes on flop and turn; board texture (pairs, flush and straight
possibilities, what the river card changed). History features summarise the bettor's earlier hands only.
The bettor's cards, HS, and what happened after the bet are never read by the feature code; a test wipes
those columns and checks the features do not change.

**Splits.** HandHQ by date: 1–17 July train, 18–20 validation, 21–26 dev-test. Pluribus is used for a
transfer check and, by session-wise cross-validation, for pooled training.

**Models.** Base rate; bet size only (learned per size bin, and the parameter-free rule s/(1+2s));
logistic regression; random forest; XGBoost; LightGBM (HandHQ only, and HandHQ + Pluribus).

**Checks.** The hand replay was compared with pokerkit on 12,000 random hands (1,656 river bets): pot,
stack and amount owed matched on every one. The PokerNow parser was run on 426 hands from public logs;
all replay legally in pokerkit.

## Choices the proposal left open

These were decided while building and are easy to change if the team prefers otherwise:

1. Ties count as half a win in HS (the usual definition).
2. HandHQ training rows are limited to called bets by the last aggressor. Rows where the bettor's cards
   became known another way (voluntary shows, bets that were raised and later shown) are left out because
   which of those get revealed depends on the hand itself.
3. A raise's size is measured as the raise amount over the pot after calling.
4. The "bet-size heuristic" baseline is learned from training data (bluff rate per bet-size bin). The
   game-theory rule is reported next to it.
5. The pooled model gives all Pluribus rows together 3% of the HandHQ weight, the setting with the best
   average of Pluribus cross-validated AUC and HandHQ validation AUC among those tried.
6. On the test set, HandHQ-only and pooled LightGBM are both reported. History models are reported for the
   friends' games only, where history exists.

## What still needs people

1. Write the final report in your own words from `reports/RESULTS.md` and `reports/TEST_RESULTS.md`. It
   should say that the stream hands were read from the broadcast graphics with an AI assistant and checked
   by the team, and that the PokerNow logs are another group's public logs, not our own games.
2. Decide whether the choices above stand.

Data: [uoftcprg/phh-dataset](https://github.com/uoftcprg/phh-dataset) (HandHQ and Pluribus hands in PHH
format). Libraries: pokerkit, phevaluator, scikit-learn, LightGBM, XGBoost.
