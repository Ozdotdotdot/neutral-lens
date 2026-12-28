# Grounded Coaching v1 (M4)

*Built 2026-12-27. `smash_vl.coach` turns the rows of one processed set into coaching facts. Every fact cites the game, the video time and a clip. It opens no video and uses no language model.*

## Headlines

- **It ran on all 32 processed sets (95 games) without an error.** That is 399 accepted stock losses, 377 of them with a death percentage, and 608 unanswered damage runs, 138 of them followed by a stock loss.
- **Confirmed rows are not always right, so they are checked against each other first.** The damage reader can lose a leading digit and still say `ok`. In `bobc8_001` one number reads 201, 17, 217. Taken literally, that is a 200% hit.
- **17 stock losses are disputed and left out.** In 13 the old damage number comes back, so no stock was lost. 4 are a `5 -> 3` count in 3-stock games.
- **The winner is known in 76 of 95 games.** Four of the others are replays or fragments. Most of the rest lack the last stock because the broadcast cut away.
- **Only 11 of 32 sets allow a won-against-lost comparison.** The others have one winner throughout, or too few known winners.
- **Not checked against video.** The videos were deleted after extraction, so the review below compares rows with rows. No run or death percentage was labelled by hand.
- **The ledge part is tested on synthetic rows only.** No processed set has a `ledge_departures.jsonl` yet.

## Use

```python
from smash_vl.coach import answer_question, format_coaching_json, format_coaching_markdown, summarize_vod

summary = summarize_vod("out/vods/bobc8_001")
print(format_coaching_markdown(summary))
print(answer_question(summary, "When did left lose stocks in game 4?"))
```

One set takes about 1.5 s and 50 MB.

`answer_question` follows fixed rules. It accepts a topic name or plain English:

| Topic | Example |
|---|---|
| `stock_losses` | "When did right lose stocks in game 2?" |
| `early_kos` | "Which stocks did left lose early?" |
| `biggest_runs` | "Biggest combos left took in games 1 and 3" |
| `won_vs_lost` | "What changed between the games won and lost?" |
| `ledge_departures` | "What happened the last three times I left the ledge?" |
| `stock_lead` | "Were there any comebacks?" |
| `coverage` | "What data is missing?" |

- It understands sides, game numbers and "the last three". It tells "left" the side from "I left the ledge".
- It says how it read the question, for example `Read as stocks lost by left.`
- "I" is not guessed: the answer covers both sides and says so.
- "Why" and "what should I press" get the facts plus a note that the rows hold no causes or inputs.
- Anything else returns `answered=False` and no statements.

`format_coaching_json` gives the same facts with their citations, all tables, and `grounding_rules` for a language model that summarizes them. No such model has been tried yet.

## Rules

| Item | Rule |
|---|---|
| Death percentage | Last confirmed number of that stock at or before the loss, at most 3 s old. Otherwise `None` with the reason. |
| Categories | `zero_or_sd` up to 10%, `early_ko` under 80%, `standard` 80 to 130%, `late_survival` over 130% |
| Damage run | At least 30% to one side, under 5% in return, at most 4 s between hits. Clip: 2 s before to 2 s after. |
| Run followed by a stock loss | The loss comes within 4 s of the last hit, with no answer in between |
| Lost digit | A number that falls by more than 15, or to its own last digits, without a stock loss is not used until it is back |
| Too large or too late | A step over 50%, or damage found after more than 2 s without a number, is in no run |
| Disputed loss | The old number comes back, the count is impossible, or the same count is reported twice |
| Winner | One side's counts read 3, 2, 1, 0, and the game ends there |
| Counted game | A game whose clock starts more than 10 s below a fresh one is shown but not counted |
| Won against lost | Shifts are given only if every percentage in both groups is known |

All limits are in `CoachConfig`. They were chosen by looking at these same sets, so the counts above are not an unseen test.

A statement without a citation cannot be created: `Statement` raises. Outputs name a set by its `vod_id` only. Free text in the rows, such as error messages and `why`, is never copied.

## Sample: `bobc8_001`

A best of five. This is the real output, shortened: stock losses of game 4 only, and 6 of the 38 runs.

It was made before citations carried the match clock. Where the timer was read within 2.5 s, in the same game, a moment is now given as the clock on the screen, and the clip stays in video time: `G1 6:24 [video 0:42.2, 0:48.2]`. The tables show `6:24` too. Elsewhere the video time below remains. In the JSON, every citation has both `t` and `game_clock`.

````markdown
# Coaching brief: `bobc8_001`

5 games: left won 3, right won 1, 1 without a known winner. Citations read `G<game> <video time> [clip start, clip end]`. Left and right are screen sides.

## Games

| Game | Video | Length | Winner | Stocks lost (L / R) | Time ahead in stocks (L / R) | Comeback |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | [0:36.5, 4:01.5] | 3:25.0 | left | 1 / 3 | 73% / 0% | no |
| 2 | [4:38.6, 8:21.2] | 3:42.6 | unknown | 2 / 2 | 31% / 0% | – |
| 3 | [9:07.9, 12:10.8] | 3:02.9 | left | 2 / 3 | 26% / 0% | no |
| 4 | [13:00.3, 17:36.1] | 4:35.8 | right | 3 / 2 | 32% / 0% | yes, from 1 down |
| 5 | [18:15.1, 22:05.5] | 3:50.4 | left | 2 / 3 | 0% / 12% | yes, from 1 down |

## Key moments

- Largest run against left: left went from 3% to 82% (+79%) in 15.7 s while right took 0% (G1 3:28.9 [3:26.9, 3:46.5])
- Largest run against right: right went from 0% to 90% (+90%) in 9.9 s while left took 0% (G1 0:41.3 [0:39.3, 0:53.1])
- Lowest known death percentage of left: left lost a stock (3 -> 2) at 107% (standard, 80-130%) (G5 19:20.7 [19:16.7, 19:22.7])
- Lowest known death percentage of right: right lost a stock (1 -> 0) at 89% (standard, 80-130%) (G1 4:00.9 [3:56.9, 4:02.9])
- right won game 4 after being 1 stock(s) behind (G4 14:49.9 [14:45.9, 14:51.9]; G4 13:00.3 [13:00.3, 17:36.1])
- left won game 5 after being 1 stock(s) behind (G5 19:20.7 [19:16.7, 19:22.7]; G5 18:15.1 [18:15.1, 22:05.5])

## Stock losses

| Side | Lost | Known % | Mean | Median | 0-10% (maybe SD) | Early <80% | 80-130% | Late >130% | Unknown |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| left | 10 | 10 of 10 | 149.1% | 142% | 0 | 0 | 3 | 7 | 0 |
| right | 13 | 13 of 13 | 133.5% | 133% | 0 | 0 | 4 | 9 | 0 |

| Game | Side | Stocks | Death % | Category | Time | Clip |
| --- | --- | --- | --- | --- | --- | --- |
| 4 | right | 3 -> 2 | 133% | late_survival | 14:49.9 | [14:45.9, 14:51.9] |
| 4 | left | 3 -> 2 | 223% | late_survival | 15:46.9 | [15:42.9, 15:48.9] |
| 4 | right | 2 -> 1 | 119% | standard | 16:23.8 | [16:19.8, 16:25.8] |
| 4 | left | 2 -> 1 | 136% | late_survival | 16:55.9 | [16:51.9, 16:57.9] |
| 4 | left | 1 -> 0 | 144% | late_survival | 17:35.5 | [17:31.5, 17:37.5] |

## Unanswered damage

At least 30% on one side while the other took under 5%, with at most 4 s between hits.

The 10 largest of 38:

| Game | By | Against | Damage | From -> to | Taken | Stock loss followed | Start | Clip |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | left | right | +90% | 0% -> 90% | 0% | no | 0:41.3 | [0:39.3, 0:53.1] |
| 3 | left | right | +88% | 24% -> 112% | 0% | no | 9:31.5 | [9:29.5, 9:40.3] |
| 1 | right | left | +79% | 3% -> 82% | 0% | no | 3:28.9 | [3:26.9, 3:46.5] |
| 4 | right | left | +73% | 0% -> 73% | 0% | no | 17:01.3 | [16:59.3, 17:17.6] |
| 2 | left | right | +72% | 0% -> 72% | 0% | no | 4:59.0 | [4:57.0, 5:05.9] |
| 3 | left | right | +71% | 60% -> 131% | 0% | yes, 12:10.3 | 12:00.9 | [11:58.9, 12:11.7] |

- left 23 runs, 5 followed by a stock loss; right 15 runs, 4 followed by a stock loss (G1 0:36.5 [0:36.5, 4:01.5]; G2 4:38.6 [4:38.6, 8:21.2]; G3 9:07.9 [9:07.9, 12:10.8]; G4 13:00.3 [13:00.3, 17:36.1]; G5 18:15.1 [18:15.1, 22:05.5])

## Games won against games lost

- in the games left won (G1, G3, G5) left lost stocks at 141.4% on average (5 of 5 known), and in the games right won (G4) left lost stocks at 167.7% on average (3 of 3 known); a difference of -26.3 points (G1 3:12.6 [3:08.6, 3:14.6]; G3 10:26.7 [10:22.7, 10:28.7]; G3 11:42.4 [11:38.4, 11:44.4]; G5 19:20.7 [19:16.7, 19:22.7]; G5 21:04.4 [21:00.4, 21:06.4]; G4 15:46.9 [15:42.9, 15:48.9]; G4 16:55.9 [16:51.9, 16:57.9]; G4 17:35.5 [17:31.5, 17:37.5])
- early stock losses (under 80%) of left: 0 in the games left won (G1, G3, G5); 0 in the games right won (G4) (G1 0:36.5 [0:36.5, 4:01.5]; G3 9:07.9 [9:07.9, 12:10.8]; G5 18:15.1 [18:15.1, 22:05.5]; G4 13:00.3 [13:00.3, 17:36.1])
- largest unanswered run against left: +79% in the games left won (G1, G3, G5); +73% in the games right won (G4) (G1 3:28.9 [3:26.9, 3:46.5]; G4 17:01.3 [16:59.3, 17:17.6])
- in the games left won (G1, G3, G5) right lost stocks at 136.1% on average (9 of 9 known), and in the games right won (G4) right lost stocks at 126% on average (2 of 2 known); a difference of +10.1 points (G1 1:32.1 [1:28.1, 1:34.1]; G1 2:32.1 [2:28.1, 2:34.1]; G1 4:00.9 [3:56.9, 4:02.9]; G3 9:53.8 [9:49.8, 9:55.8]; G3 11:27.6 [11:23.6, 11:29.6]; G3 12:10.3 [12:06.3, 12:12.3]; G5 19:31.1 [19:27.1, 19:33.1]; G5 21:20.7 [21:16.7, 21:22.7]; G5 22:04.9 [22:00.9, 22:06.9]; G4 14:49.9 [14:45.9, 14:51.9]; G4 16:23.8 [16:19.8, 16:25.8])
- early stock losses (under 80%) of right: 0 in the games left won (G1, G3, G5); 0 in the games right won (G4) (G1 0:36.5 [0:36.5, 4:01.5]; G3 9:07.9 [9:07.9, 12:10.8]; G5 18:15.1 [18:15.1, 22:05.5]; G4 13:00.3 [13:00.3, 17:36.1])
- largest unanswered run against right: +90% in the games left won (G1, G3, G5); +37% in the games right won (G4) (G1 0:41.3 [0:39.3, 0:53.1]; G4 13:12.9 [13:10.9, 13:19.9])
- average game length: 3:26.1 in the games left won (G1, G3, G5); 4:35.8 in the games right won (G4) (G1 0:36.5 [0:36.5, 4:01.5]; G3 9:07.9 [9:07.9, 12:10.8]; G5 18:15.1 [18:15.1, 22:05.5]; G4 13:00.3 [13:00.3, 17:36.1])
- *Game 2 is not compared: no side was seen losing all 3 stocks.*
- *This describes 4 games. It shows what differed, not why a game was won.*

## Data quality

| Game | Timer | Damage (L / R) | Stocks (L / R) |
| --- | --- | --- | --- |
| 1 | 100% | 92% / 94% | 97% / 91% |
| 2 | 100% | 89% / 95% | 98% / 93% |
| 3 | 100% | 92% / 93% | 98% / 90% |
| 4 | 100% | 89% / 96% | 96% / 85% |
| 5 | 100% | 92% / 93% | 99% / 85% |

- game 1: no problem noted (G1 0:36.5 [0:36.5, 4:01.5])
- game 2: winner unknown: no side was seen losing all 3 stocks; 0.5 s of left's damage readings not used: the number fell without a stock loss, as when a digit is lost (G2 4:38.6 [4:38.6, 8:21.2])
- game 3: no problem noted (G3 9:07.9 [9:07.9, 12:10.8])
- game 4: 0.8 s of left's damage readings not used: the number fell without a stock loss, as when a digit is lost (G4 13:00.3 [13:00.3, 17:36.1])
- game 5: no problem noted (G5 18:15.1 [18:15.1, 22:05.5])
- *There are no ledge rows for this set.*
- *Left and right are screen sides. If the players swapped sides between games, set totals mix them.*
- *Death percentages are the last confirmed number. The final hit can still be hidden by hit shake, so the true value may be higher.*
- *A run counts damage to one side. The rows cannot tell self-inflicted damage from a hit, and "the stock loss followed" is an order in time, not a cause.*

Made by `coach-grounded-v1` from 142772 observations. Readers: damage_pct `damage-glyph-causal-v1`, stock_losses `stock-loss-multisignal-v3`, stocks `stocks-self-template-v3`.
````

What a player could take from it, without going past the rows:

- No recorded stock was lost under 80%. The last one of game 2 is missing.
- The three largest runs against right (90%, 88% and 72%) all start at 24% or lower, so they are worth watching as openings.
- Left reached 223% on one stock in game 4, the game left lost. Left's average was higher in that game than in the ones left won, but it is one game.

## Two more sets

| Set | Games | Won by left / right | Deaths left (mean) | Deaths right (mean) | Largest run | Won against lost |
|---|---:|---|---|---|---|---|
| `lmbm26_001` | 3 | 3 / 0 | 2 (129.5%) | 9 (123.6%) | +108% on right, G1 2:15.8 [2:13.8, 2:35.5] | not possible: left won every game |
| `cashbox50_001` | 3 | 2 / 1 | 5 (123.2%) | 6 (110.2%) | +120% on left, ended in a stock loss, G1 0:21.6 [0:19.6, 0:36.3] | left's largest run against: +120% in the lost game, +37% in the won ones |

`cashbox50_001` shows why the comparison is useful: left died at about the same percentage either way (125% in wins, 122% in the loss), but the game left lost has a +120% run against it, and the won games have none above +37%.

## What real data showed

**Lost digits.** In 24 of 95 games the number falls without a stock loss. In the cases looked at, the leading digit is missing.

- Usually it is a single picture in the middle of a hit shake: 122, 27, 127. The run continues across it.
- In the two `sos115` sets it is the rule. `sos115_002` has no confirmed number above 99% at all. 113% becomes 13% and mostly stays so until the stock is gone, 11 minutes in total over 5 games. 20 of the 22 unknown death percentages come from here.
- The gap is not random. Only deaths under 100% stay readable, so an average over the rest is too low. The brief says so and gives no shifts.
- A lost digit is noticed only when the number falls. If a stock's first reading already lacks one, nothing gives it away.

**Hit shake.** The number is unreadable for about 0.4 s after a hit (99% of hits: under 1.3 s). A KO often follows within that time.

- The last number was read a median 0.07 s before the loss, and never more than 0.8 s.
- In 4 losses a higher number was confirmed just after the loss, by 2 to 13 points. It is shown apart as `later_pct`.
- If the final hit was never confirmed, nothing marks it. Read death percentages as "at least about this".

**Missing last stocks.** 13 of the 15 counted games without a winner end by `gap`. In `bobc8_001` game 2 the record stops at 122% against 116% with one stock each. The winner stays unknown, and the game is out of the comparison.

**False losses.** All 13 with a returning number are in the v1 sets, built with an older stock-loss reader. With them removed, the counts of `egs_02` and `overlay_02` read 3, 2, 1, 0 again and the winner can be named.

**Fragments.** Four "games" start in mid-clock: two known replays in v1, plus `pataka24_001` game 5 and `pataka24_002` game 4, with 7 stock losses in 40 s between them. A broadcast that joins its first game late cannot be told from this by the clock, so a first game is always counted.

**Self-destructs.** One loss is at 10% or less (`worst24_001`, left at 1%, G1 0:17.7 [0:13.7, 0:19.7]). The rows cannot tell a self-destruct from an early KO.

## Limits

1. Left and right are screen sides. If the players swap sides between games, set totals and the comparison mix them.
2. "Unanswered" means no confirmed damage to the attacker. A run is not a true combo, and the victim may have acted in between.
3. Self-inflicted damage counts as damage by the other side.
4. A comparison of three to five games describes them. It is no evidence of adaptation.

## Worth doing next

1. Label the runs and death percentages of one unseen set by hand before its video is deleted.
2. Fix the lost digit in the damage reader: a fall without a blank should not be confirmed as `ok`.
3. Run the ledge reader on a processed set, so that the ledge part meets real rows.
