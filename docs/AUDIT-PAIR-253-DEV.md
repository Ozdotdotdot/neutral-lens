# Pair 253 Audit: Real DEV-Only Paired Ingest

*Measured 2026-12-28 on `debian`, CPU only, inputs read-only. Aggregates only: no media, telemetry rows, or names are in Git.*

Pair 253 is one match: Inkling (seat 0, right HUD) against Jigglypuff (seat 1, left HUD). It is **development data for good**. No number here is a held-out result.

## Results

- **The webcam and the telemetry line up.** `video time = console time - 3.528 s`, fitted on the first half of the video. Every tick in the second half lands within 0.104 s, and the drift over the match is about 17 ms.
- **`eval-253.json`'s `-3.537 s` holds up.** It differs by 9 ms, about half a game frame. Its implied 10 ms precision does not: the second half alone fits anything from -3.524 to -3.484 s.
- **Ledge options: 16 of 16 holds are usable**, meaning a certain label, a recorded action, and a picture.
- **Shield exits: 29 of 49 are usable.** 7 have no label, and 13 more have no recorded action.
- **The ingest had five gaps on real data.** All are fixed and have synthetic tests.
- **This is a debugging set.** One match with 16 ledge and 49 shield events cannot support training claims.

## 1. The telemetry decode is exact

The `.mgc` was decoded by a private script outside Git. Nothing under `smash_vl` reads that format.

| Check | Result |
|---|---|
| Frames, gaps in numbering, leftover bytes | 11,693, none, 0 |
| `time_left` equals `truth-253.csv` | 11,693 / 11,693 |
| `console_s` equals the end of each battle update | within 1 µs |
| Position checksum against the replay, shift 215 | 11,693 / 11,693; 10,898 / 10,898 where the sum changed |
| Best other shift (214) | 795 / 11,693 |
| `labels-253.npz` equals replay record `f + 214`, seat by seat | 0 differences on both seats |
| Ledge holds | 16: 3 climb, 2 jump, 2 roll, 7 drop, 1 attack, 1 hit |

The checksum needed the replay named in `REPORT.md`, which is not among the eight Pair 253 files. It was read from the private replay folder and its SHA-256 matches.

## 2. Video alignment, measured from the video

**Pictures.** The file holds **2,131 pictures**, not 5,326; that figure is the duration times the nominal 25 fps. No duplicates are stored: no two pictures in a row are identical, and none falls under the repo's near-duplicate limit. The camera delivers 10.0 pictures per second, with timestamps on a 40 ms grid (steps of 80 or 120 ms, and one of 160 ms). 1,926 pictures fall inside the match.

**Three measurements of the offset:**

| Method | Offset |
|---|---:|
| 190 of 194 timer ticks, middle of the two pictures around each | -3.526 s |
| 29 pictures, centiseconds read by eye before any fit was seen | median -3.528 s |
| 1,639 pictures, centiseconds read by templates made from those 29 | median -3.528 s |

The timer reader was calibrated on video 0-96 s only. On the rest it read 956 of 965 pictures: 955 exactly, and one was off by 1 s at a change of the digit.

**Stability in 30 s blocks** (centisecond readings):

| Video s | 0-30 | 30-60 | 60-90 | 90-120 | 120-150 | 150-180 | 180-193 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pictures | 298 | 165 | 160 | 300 | 300 | 300 | 116 |
| Median offset, s | -3.528 | -3.528 | -3.528 | -3.528 | -3.513 | -3.514 | -3.506 |

- Held-out centisecond readings differ from -3.528 s by 0.015 s (median) and 0.034 s (95th percentile).
- From 46.5 to 74 s the centisecond digits look like a slip of 80 ms. It is not one. There the camera exposes just as the tenths digit changes, so two digits blend. These 274 pictures are left out of the centisecond numbers. The tick brackets there still allow about -3.53 s.
- No single offset fits all 190 ticks. At -3.528 s, 178 fit and 12 miss by at most 4 ms, which is within the 40 ms timestamp grid.

**Seats and KOs.** The fighter portraits confirm seat 1 on the left and seat 0 on the right. A search of the stock icons, without using telemetry, found all four non-final KOs on the correct side:

| KO | Side | Telemetry, video s | Icon gone, video s | Difference |
|---|---|---:|---:|---:|
| 1 | left | 67.32 | 67.44 | +0.12 |
| 2 | right | 98.65 | 98.72 | +0.07 |
| 3 | left | 133.66 | 133.60 | -0.06 (hit effects cover the icon) |
| 4 | right | 150.74 | 150.80 | +0.06 |
| Final | left | 192.54 | 192.60 | +0.06 (by eye, not blind) |

The final KO has no icon change to search for, because the match ends. Its damage readout was checked by eye around the predicted time. A first detector, based on blank damage digits, was dropped: it missed the left-side KOs and gave false alarms.

## 3. Usable coverage

| Telemetry frames | Count | Share |
|---|---:|---:|
| All; causal `(state[f-1], action[f])` pairs | 11,693; 11,692 per seat | |
| Picture within 0.1 s | 11,545 | 98.7% |
| ... and a timer reading | 11,469 | 98.1% |
| ... and seat 0 stored / seat 1 stored | 8,810 / 9,348 | 75.3% / 79.9% |
| ... and both seats stored | 7,210 | 61.7% |

Counted by **distinct pictures**, which is the real sample size for a video model: 1,926 in the match, 1,914 with a timer reading, and 1,206 of those with both seats stored. About six telemetry frames share one picture.

### Priority 1: ledge options

| Option | Inkling | Jigglypuff | Label, action, and picture |
|---|---:|---:|---:|
| `drop_double_jump` | 4 | 0 | 4 |
| `drop_aerial_or_regrab` | 2 | 1 | 3 |
| `normal_getup` | 3 | 0 | 3 |
| `roll` | 2 | 0 | 2 |
| `jump` | 1 | 1 | 2 |
| `getup_attack` | 1 | 0 | 1 |
| `hit_on_ledge` | 1 | 0 | 1 |
| **Total** | **14** | **2** | **16** |

- **Jigglypuff never uses `0x0C`.** All 23 of her midair-jump runs are `0x0D`; Inkling's 23 are all `0x0C`. The old rule would have called her drop and jump a plain drop.
- It changed no label here. Her only drop goes into an aerial after 12 frames, so `drop_aerial_or_regrab` is right.
- The `hit_on_ledge` hold lasts **one frame**, before the fighter visibly hangs. A video reader cannot be expected to see it.

### Priority 2: shield exits

There are 50 runs of shield states. One is a parry, which belongs to the shield drop before it, so 49 exits remain.

| Exit | Inkling | Jigglypuff | Label, action, and picture |
|---|---:|---:|---:|
| `jump_oos` | 0 | 20 | 20 |
| `shield_drop` | 14 | 1 | **3** |
| `roll_back` | 3 | 0 | 3 |
| `roll_forward` | 1 | 1 | 2 |
| `spotdodge` | 0 | 1 | 1 |
| `attack_oos` | 1 | 0 | 0 |
| `unknown` | 4 | 3 | 0 |
| **Total** | **23** | **26** | **29** |

- **Unknown, 7 of 49 (14%):** grabbed 3, Inkling's ink refill `0x1F1` 3, crouch `0x11` 1. We know what each one is, but none is an exit in our list. `0x1F1` belongs to one fighter, so it must not go into the common table.
- **Missing actions are not random.** 12 of 15 shield drops have none, because letting go of everything is exactly what the replay leaves out. Training on recorded actions alone would nearly remove `shield_drop`.
- **The exit almost names the fighter.** Every `jump_oos` is Jigglypuff and 14 of 15 shield drops are Inkling. A model could score well here by recognizing the character.
- No example of `grab_oos`, `shield_break`, or `hit_in_shield`.

## 4. Uncertainty

| Source | Size | Effect |
|---|---|---|
| Camera cadence | one picture per 80-120 ms | an event is placed to about ±50-60 ms; a state shorter than 0.1 s can be missed |
| Timestamp grid | 40 ms | about ±20 ms per picture |
| Offset | -3.51 to -3.53 s by block | about one game frame |
| Exposure | sometimes blends two or more game frames | a picture is not one exact state |
| Unstored seats | 2,731 frames (seat 0), 2,271 (seat 1); longest 83 | see below |
| `corners.txt` against edge-fitted corners | median 16 px, up to 29 px on 1280×720; 26 px at the timer | shifts positions and HUD boxes; the timer layout already allows for it |

**Unstored is probably neutral, but not proven.** `REPORT.md` shows it exactly only on another pair. Pair 253 fits: no stored seat is ever all zero. The ingest still masks these actions and sets `action_stored: false`. Whoever trains on them must choose to treat them as neutral.

**Commands.** Jump out of shield has the jump bit in the exit frame in 20 of 20 cases, and it is new in that frame in 18. This supports the causal pairing. `REPORT.md` proved four buttons and the stick direction; the other bits stay untested. The up smash out of shield was pressed 8 frames early and buffered, so its exit frame has no recorded input: the action in frame `f` is not always the press that caused the move.

## 5. What broke on real data

| Problem | Status |
|---|---|
| `load_telemetry` refuses `labels-253.npz`: it holds commands per seat and no `status` | **Fixed:** `labels_path` and `join_seat_labels` join it to the state |
| Unstored seats are written as zeros and would pass as real neutral inputs | **Fixed:** masked, counted in `actions_not_stored` |
| Midair jumps with status `0x0D` were not known | **Fixed** here and in `eval_m3`, which must agree |
| The console stood still 16 times, three times for more than 0.1 s (longest 0.617 s), with no frame missing. The code took that for lost telemetry | **Fixed:** only a missing frame number is a hole. All three fall in the first 1.4 s, so no label changed |
| The camera starts 3.528 s into the match. Labels for that stretch looked usable, and one shield exit falls in it | **Fixed:** with `pictures`, each record names the last picture before the action, or `None` |
| `frame / 60` runs up to 1.20 s away from the console clock | Use the console clock. The timing audit does reject `frame / 60` |
| `load_m3_truth` looks 0.4 s ahead for the jump after a drop; the ingest looks 0.7 s | **Open.** No effect here: the longest wait is 20 frames |
| `eval_m3`'s 2 s outcome window still treats a console freeze as lost footage | **Open.** No ledge hold is near a long freeze |

`validate_paired_splits` refused Pair 253 in `val` and `test`, also under a new id with only the labels file giving it away.

## 6. Private output

`/srv/smash-visual-language/paired_dev_253/` holds the export (`export/`, 23,451 records), the state tables, the timer readings, and the audit scripts (`audit_code/`). It stays out of Git.

## 7. Side-by-side sensitivity: state-only vs. stored action vs. `unstored_as_neutral`

Missing inputs (`action_stored = False`) stay **masked by default** (`action_provenance = "missing"`). `unstored_as_neutral=True` is an opt-in sensitivity mode only (`action_provenance = "inferred_neutral"`, preserving raw `action_stored = False`). Observable state events (`ledge_option`, `shield_exit`) remain eligible for state-only labels independently of action storage:

| Event group | Total | State-only usable (`picture` + valid state) | With `stored` action (default) | Additional with `inferred_neutral` (sensitivity) |
|---|---:|---:|---:|---:|
| **Frames (both seats)** | 23,386 | — (`23,076` with picture) | 18,290 | +4,786 |
| **Ledge options** | 16 | **16** | **16** | +0 |
| **Shield exits (all)** | 49 | **42** (`7` unknown) | **29** | +13 |
| └─ `shield_drop` | 15 | **15** | 3 | +12 |
| └─ `attack_oos` | 1 | **1** | 0 | +1 *(buffered 8 frames earlier)* |
| └─ `jump_oos` / `roll_*` / `spotdodge` | 26 | **26** | 26 | +0 |

## Next

1. **Keep unstored inputs masked by default**; use `unstored_as_neutral=True` strictly for sensitivity analysis until replay omission semantics (including held inputs and buffered transitions) are validated against independent known controllers.
2. Record more matches with other fighters (starting with the Dec 29 USB HDMI capture card), so that shield exits no longer confound fighter identity.
3. Watch the shield exits against the video before training on them. This audit checked the ink refill by eye, not every exit.
