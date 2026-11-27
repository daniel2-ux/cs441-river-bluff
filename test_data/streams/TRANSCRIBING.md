# Typing stream hands from the prepared evidence (KPC LIVE)

`scripts/stream_index.py` and `scripts/stream_hands.py` turn a full stream into, for every hand with a bet or
raise on the river, a text log of what the broadcast graphics said and up to three frames:

```
data/interim/streams/<VIDEO_ID>/hands.tsv        every hand of the session, one line each
data/interim/streams/<VIDEO_ID>/hands/h###.log   event log of one river-bet hand
data/interim/streams/<VIDEO_ID>/hands/h###_a.jpg frame with the most players visible
data/interim/streams/<VIDEO_ID>/hands/h###_b.jpg frame at the river bet (hole cards + board)
data/interim/streams/<VIDEO_ID>/hands/h###_c.jpg last frame of the hand (often shows +/- results)
data/interim/streams/<VIDEO_ID>/frames/f_######.jpg  every sampled frame (frame N is at 2*(N-1) seconds)
```

The job: write each of those hands in the notation of `test_data/README.md` into
`test_data/streams/kpc_<session>.txt`, then run

```bash
.venv/bin/python scripts/stream_check.py test_data/streams/kpc_<session>.txt
```

until it prints `0 problem(s)`, and then

```bash
.venv/bin/python scripts/stream_audit.py test_data/streams/kpc_<session>.txt
```

which compares the typed hole cards with the hand-rank captions the broadcast shows on the river
("PAIR OF 8S", "9 HIGH FLUSH"). Every `DISAGREE` line means a card was misread (or the caption was matched
to the wrong player): open the frames and settle it. `kpc_s7g4.txt` is a finished example; read it first.

## Rules

1. **Take every river-bet hand, in order. Never choose.** A hand is left out only when it cannot be
   reconstructed (see "Skip" below), and then it is listed in a comment at the end of the file with the reason.
2. **Never guess a card.** The river bettor's two hole cards and the five board cards must be read from a
   frame. If a card is unclear in `_b.jpg`, open another frame of that hand; if still unclear, skip the hand.
3. Amounts and the action order come from the log, the cards from the frames. The log is machine-read:
   names can be garbled (`TAN UAN` = `TAN XUAN`), a line can repeat, an action can be missing.
4. Everything must add up to the pot the broadcast showed. Put those pots in the `pots:` line
   (pot when the flop / turn / river was dealt = the number on each `--- flop/turn/river (pot N)` line).

## Reading the log

- `pot -> N` lines are exact; action labels are rounded (`CALL 3.8K`). Use pot differences for exact amounts.
- `RAISE 8K`, `3-BET 22K`, `LIMP RAISE 40K`, `ALL IN 78.6K` give the player's **total on that street**
  (what `r` wants). `CALL 9.6K` gives the chips **added**. `LIMP 400` / `LIMP 800` is a call of the big
  blind / straddle. Check with the pot: a raise to 8K by a player with nothing in adds 8,000.
- A label of the previous street can linger for a frame after a new card (the log filters most of these).
  An `ALL IN` label carried from the turn is **not** a river bet: if the pot does not grow on the river and
  no new bet appears, the hand has no river bet. Leave it out and note it.
- A call by a player who has less than the bet is still `c` (add a `#` comment). An "ALL IN" label on a
  player who is calling is a call, not a raise; the pot decides.
- Another false positive: the index can count five board cards when only four are showing (a phantom
  river). Signs: the log flips between `--- turn` and `--- river`, there is no `_b.jpg`, and `river_actions`
  in `hands.tsv` is empty. Check the board in a frame; no fifth card means no river bet.
- Type what the graphics show even when it is odd (a fold with no bet to face, the button not moving between
  two hands), as long as pokerkit accepts it and the pots match; add a `#` comment.
- The broadcast sometimes shows a hand-history panel listing earlier actions (`3-BET 38K`); those lines are
  not new actions.
- Folds are often not shown. Work them out from the pot: after the last raise, every player still in must
  call or fold, and the pot tells you how many called.
- `--- board1` / `board2` sections are transition frames while cards are dealt; ignore.

## Seats, positions, stacks

- The table size changes as players join and leave (6 to 9 seen). The labels tell: 8-handed is
  `UTG, +1, LJ, HJ, CO, BTN, SB, BB`; 9-handed adds `+2` after `+1`; 7-handed drops `+1`; 6-handed is
  `UTG, HJ, CO, BTN, SB, BB`. Write `+1` as `UTG1`, `+2` as `UTG2`.
- `players:` lists **everyone dealt in, clockwise starting with the small blind**: SB, BB, UTG, UTG1, LJ, HJ,
  CO, BTN. Write `POSITION=NAME stack`, names with `_` for spaces.
- Players who folded before the camera showed them do not appear in the log. Their names follow from the
  seating order, which is stable within one video (players can swap seats between parts of the same game): positions move one seat per hand. Work the seating order
  out once from a hand that shows many players (or two hands), then reuse it. If the table size is unclear
  for a hand, look at `hands.tsv` neighbours or more frames; if it stays unclear, skip the hand.
- **Starting stack** = the first stack shown for that player in the hand **plus whatever they had already put
  in at that moment** (a blind or straddle already posted, a limp already made). The stack number sometimes
  updates a frame before the action label appears, so check against the previous hand or the end-of-hand
  +/- result when it matters. `1.2M` is rounded; use it as is. A player never shown gets `?`.
- A label like `UG/S` (read as `UGIS`, `UGS`) marks the **straddle**: the UTG player posted 2 big blinds.
  The hand then starts with a pot of SB + BB + straddle (1,400 at 200/400) and needs
  `straddle: UTG 800`; preflop action starts with UTG1 and the straddler acts last.
  Without a straddle the starting pot is SB + BB (600 at 200/400). A second straddle (`+1/S`) is written
  `straddle: UTG 800, UTG1 1600`.
- Blinds differ between sessions (100/200, 200/400, 1K/1K ...); the amounts above scale with them.
- Blinds are in the bottom bar of every frame (`BLINDS 200 / 400`).

## Postflop order

SB, BB, UTG, UTG1, LJ, HJ, CO, BTN, skipping players who folded. Every postflop action must be written,
including checks the log missed (if the pot did not change and the street ended, everyone checked).
Actions after the river bet that the graphics did not show are written as folds with a `#` comment.

## Skip a hand (and say so in a comment) when

- the bettor's cards or the board cannot be read with certainty;
- the hand starts mid-way (first pot is far above the blinds and the preflop action is not in the log);
- it is not a normal single-board hold'em hand (bomb pot where everyone antes and no preflop betting,
  double board, run-it-twice with money going in before, another game);
- the pots cannot be made to match after honest effort. Do not bend actions to pass the check.

## Hand ids and source

`hand: kpc-<session>-h###` using the number from the log; `source:` = show, session, video time and the
timestamp link printed in the log's first line.

## Table size when the log does not settle it

`HJ / CO / BTN` read the same at 7, 8 or 9 players. Look at the hands before and after in `hands.tsv` and
their logs, or search the per-frame text in `index.jsonl` (one JSON line per frame: `t` seconds, `pot`,
`board`, `boxes` = every text on screen) for the names and position labels shown around that time.

## Older graphics (Seasons 4 and 5)

Same information, different look: position and stack sit to the right of the cards, the name below them,
amounts are written in full (`RAISE 80,000`), the table is often 9-handed (`+2`), and the straddle label
reads `UG|S` / `UGIS`. There are no hand-rank captions, so `stream_audit.py` reports "no caption" for these
sessions; read each card twice.

## Known gaps in the logs

- A player whose screen name is a single letter (one session has a player "C") is not picked up by the log
  at all; read that player's actions from the frames and `index.jsonl`.
- On the older graphics a river bet made just before the hand ends can be missing from the log; the pot
  jump and the winner's `+` result in the frames after the hand show it.
