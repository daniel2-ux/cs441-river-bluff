# Collecting the test set

The course requires test data that we collect ourselves. One test example is **one river bet or raise in a
no-limit hold'em cash game where the bettor's two hole cards are known**. The proposal's target is 150–200
examples from two sources. Everything in this folder except `examples/` is ours to fill in.

```
test_data/
  pokernow/          PokerNow logs from our own games          (source 1)
    extra_cards.csv  optional: hole cards that are not in a log
  streams/           hands typed in from streamed cash games    (source 2)
  examples/          format examples only, never scored
  converted/         written by the build script: every hand as a .phh file
  test_set.parquet   written by the build script: the model's input table
```

After adding or editing files:

```bash
python scripts/05_build_test_set.py   # checks every hand, lists what to fix, counts usable river bets
python scripts/06_evaluate_test.py    # final scoring; run when the set is complete
```

The build script can be run as often as needed. The evaluation script should be run on the finished set, and
the models should not be changed afterwards because of what it shows; otherwise the test set stops being a
test.

## Source 1: our own games on PokerNow

**Before the session**

1. Create a no-limit hold'em cash game on pokernow.club. Stacks of about 100 big blinds match the training
   data best. If the table offers "run it twice", decline it (only the first board is used anyway).
2. Agree on one rule with everyone at the table: **whoever bets or raises on the river shows their cards when
   the hand ends, whether or not they were called.** A shown hand appears in the log as
   `"Name @ id" shows a A♠, K♦.`, which is what the parser reads.
3. Everyone should agree to their hands being recorded for the project. Screen names can be anything.

**After the session**

1. One of us who played downloads the full log (the CSV from the game's log window) and saves it as
   `test_data/pokernow/YYYY-MM-DD_table.csv`. Logs are read in file-name order, so date-first names keep
   player history in the right order across sessions.
2. Run `python scripts/05_build_test_set.py`. It lists every river bet whose bettor's cards are missing.
3. For a missing hand where the player still knows their cards, add a row to
   `test_data/pokernow/extra_cards.csv`:

   ```csv
   session,hand,player,cards
   2026-11-30_table,57,Yixuan,Ah Kd
   ```

   `session` is the log's file name without `.csv`, `hand` is the hand number in the log, `player` is the
   screen name.

The log owner's own cards are recovered automatically: the log contains a `Your hand is ...` line for every
hand, and the script works out which player that is.

**How much play is needed.** In two public PokerNow logs used to test the parser (251 and 171 hands), there
were 0.42 and 0.36 river bets per hand. At that rate 200 river bets is roughly 500 hands, if the reveal rule
is followed.

### Public logs of another group's home game (used instead of our own games)

We did not play our own sessions. The PokerNow source is the public repository
[arashrai/poker-with-the-boys](https://github.com/arashrai/poker-with-the-boys): one full PokerNow log per
night of the same group's weekly home game, May 2021 to 2026 (187 nights, 19,545 no-limit hold'em hands,
10/20 chips, mostly 5-6 handed). `test_data/pokernow_public/sources.json` names the repository and the commit.
The logs are not copied into this project:

```bash
git clone https://github.com/arashrai/poker-with-the-boys data/raw/pokernow_public/arashrai_poker-with-the-boys
```

The repository has no licence file, so the logs are read for this analysis only and not redistributed; the
test table stores PokerNow's player ids, not screen names.

Every hand of every night is used, nothing is picked. The bettor's cards are known in two ways, and the two
are reported separately (`cards_from` in the test table):

- **owner**: the bettor is the person who saved that night's log. PokerNow writes that person's cards into
  every hand ("Your hand is ..."), so all of their river bets are known, including the ones everybody folded
  to. 2,645 river bets. This part is not selected on how the hand ended, but it is the bets of the few
  players who saved the logs.
- **shown**: the other players' river bets whose cards were shown at the end, 6,251 of 11,557. Nearly all of
  these were called (1% were folded to), so bluffs that worked are missing. This is the same selection as in
  the training data, where cards are also known only at showdown.

Player-history features are computed from the earlier hands of the same logs. 108 hands (0.6%) whose action
sequence pokerkit does not accept are left out.

Other public PokerNow logs found and not used: `SmashTE/Pokernow-Log-Analytics` (5,400 hands, but the
repository also contains a poker bot and the logs do not say which seats it played), and the sample logs
of `foster-chen/PNParser` and `valakuzhyk/pokernow_club_stats` (under 500 hands together).

## Source 2: streamed cash games that show hole cards

Use no-limit hold'em **cash** games with hole-card graphics. Skip tournaments, other variants, bomb pots and
double-board hands.

**Avoid picking hands.** Highlight clips over-represent big bluffs and hero calls. Instead choose an episode
and a starting timestamp, then record **every** hand that has a river bet from that point on, in order, until
you stop. Write the episode and timestamp in each hand's `source:` line.

Type the hands into a text file in `test_data/streams/`, any name ending in `.txt`, any number of hands per
file:

```
hand: hcl-1120-07
source: Hustler Casino Live 2026-11-20, 1:23:45
blinds: 100/200
players: SB 45000, BB 82000, UTG 120000, CO 67000, BTN 230000
cards: BTN AsKd, CO QhQc
preflop: CO r 600, BTN c, BB c
flop Ks8h2d: BB x, CO b 1200, BTN c, BB f
turn 5c: CO x, BTN b 3000, CO c
river 9s: CO x, BTN b 9000, CO f
```

| Line | What to write |
|---|---|
| `hand:` | Any unique id. Starts a new hand. |
| `source:` | Free text: show, date, timestamp or link. |
| `blinds:` | `small/big`. Add a third number for a big-blind ante: `100/200/200`. |
| `ante:` | Optional. An ante paid by every player: `ante: 25`. |
| `straddle:` | Optional. `straddle: UTG 400` (several: `UTG 400, BTN 800`). |
| `players:` | Everyone dealt in, **clockwise starting with the small blind**, each with their stack at the start of the hand. Heads-up: button first, then big blind. Labels can be seat names or player names (`CO 67000` or `CO=Nik 67000`). Use `?` for a stack that is not shown. |
| `cards:` | Hole cards of anyone whose cards are shown, at least the river bettor's: `BTN AsKd`. |
| `preflop:` | Actions in order, separated by commas. Players you skip are folded automatically. |
| `flop` / `turn` / `river` | The new card(s), a colon, then every action in order. |

Actions: `f` fold, `x` check, `c` call, `b 1200` bet, `r 3000` raise **to** 3000 (the player's total on that
street, as the stream graphic shows it). Amounts accept `k` and `m` (`9k`, `1.2m`) and commas. Cards are rank
then suit: `As`, `Td` or `10d`, `7h`, `2c`. Text after `#` is ignored. A long line may continue on the next
line after a comma.

Preflop is the only street where skipped players are folded for you; after the flop, write every action. If
a player could have checked and was skipped, the script asks for the missing action instead of guessing.

`examples/stream_format_example.txt` has two made-up hands in this format. To see what the model says about a
hand before adding it to the set (the bettor's cards are not needed for this):

```bash
python scripts/predict.py test_data/examples/stream_format_example.txt
```

### Reading whole streams from the broadcast graphics (KPC LIVE)

Typing every hand by hand is slow, so for streams with clean graphics the hands are prepared by script and
then checked by a person. This is how the `kpc_*.txt` files were made:

```bash
yt-dlp -f "bv*[height<=1080][ext=mp4]" -o "data/raw/streams/kpc/%(id)s.%(ext)s" <video url>
python scripts/stream_index.py data/raw/streams/kpc/<id>.mp4     # a frame every 2 s + text recognition (macOS)
python scripts/stream_hands.py data/interim/streams/<id> --url <video url>   # hands, logs, evidence frames
```

For each hand with a bet or raise on the river this writes a log of what the graphics said (players, stacks,
actions, pot) and frames showing the hole cards and board. The hand is then typed from the log and frames
following [`streams/TRANSCRIBING.md`](streams/TRANSCRIBING.md) (this step was done with an AI assistant) and
must pass `scripts/stream_check.py`: legal in pokerkit, no card used twice, and the pot at the flop, turn and
river equal to the pot the broadcast showed (the `pots:` line).

Selection rule: **every** river-bet hand of a full official stream, in order; nothing is picked. A hand is
left out only when it cannot be reconstructed, and each such hand is listed at the end of its file.

**A person still has to check every hand** against the video (each `source:` line has a timestamp link):
the river bettor, their two cards, the board and the bet size. `python scripts/stream_review.py` builds
`test_data/streams/review.html`, one row per hand with the evidence frame next to the typed hand.

## How many examples are enough

More than the 150–200 in the proposal, if time allows. With a quarter of the bets being bluffs, the 95%
confidence interval on ROC-AUC is about:

| Usable river bets | 100 | 150 | 200 | 300 | 400 | 800 |
|---|---|---|---|---|---|---|
| ROC-AUC interval (±) | 0.13 | 0.11 | 0.09 | 0.08 | 0.07 | 0.05 |

(Hanley–McNeil approximation for a true ROC-AUC of 0.65.) At 200 examples a model with a true ROC-AUC of
0.65 would be reported as roughly 0.56–0.74, so the proposal's "at least 0.65 and significantly better than
the bet-size baseline" cannot be shown convincingly at that size even if it is true. PokerNow sessions are
the cheap way to get more: every extra hour of play adds river bets with no typing.

## What the build script checks

- Every hand is replayed in pokerkit. A wrong seat order, an action out of turn, a raise below the minimum
  or a bet larger than a stack is reported with the hand's name, and the hand is left out until fixed.
- The same card appearing twice in a hand is reported.
- River bets without the bettor's cards are listed so the cards can be added.
- It prints how many usable river bets there are per source and how far the set is from the 150–200 target.

## Known differences from the training data

These are worth mentioning in the final report, whatever the results are:

- Training labels from online logs exist only for river bets that were called. Our test set also contains
  bets that everyone folded to.
- Our games and streamed games are a different player pool from 2009 online cash games. On the Pluribus
  hands (2019 professionals and an AI), models trained on the online logs lost most of their edge; see
  `reports/RESULTS.md`.
- The KPC LIVE games are 8-handed high-stakes games with a "squid" side game (players who have not won a
  pot yet owe a penalty), frequent straddles and many limped multi-way pots. That changes who bets the river
  and why, compared with ordinary online cash games.
- Player-history features exist only for the PokerNow games, where they are computed from earlier hands in
  the logs. Streamed hands are scored without them.
- The public PokerNow game is a low-stakes game among friends: three quarters of the hands reach the river,
  most pots are limped, and river bluffs are rare (8% of the log owners' river bets at HS < 0.5, against 23%
  in the streamed games).

#### Checking on a phone

`scripts/stream_review_mobile.py` builds the same list as a single-column page (`kpc-review.html`, `rows.json` and the
frames) that can be published as a web page. Each river bet has its own frame; a second or third bet of the same hand
gets the frame in which that raise is on screen. Bets whose cards were confirmed by a broadcast hand-rank caption are
marked, the others ("无字幕") rely on the person checking.
