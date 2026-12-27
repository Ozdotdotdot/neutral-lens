# M3 Design: Fighter Tracking, Ledges, and Ledge Departures

*Written 2026-12-27. All real-footage numbers come from one development clip (`dev_evo.mp4`, game time 8–154 s, 30 fps, one stage, one matchup). The thresholds were tuned on that same clip, so these are **development numbers, not held-out accuracy**. Nothing here has been compared with `.mgc` telemetry yet.*

## Verdict

- **Markers are precise when visible, and often not visible.** In a hand check of 80 random answered positions, 79 sat on the right fighter. A position exists for only 44 % (P1) and 36 % (P2) of pictures.
- **The main limit is the game, not the detector.** The game hides both name tags when the camera is close. That includes several real ledge hangs, so a marker-only tracker cannot see them.
- **The stage is known in 33.5 % of pictures.** About 1 in 8 checked frames had a clearly misplaced ledge.
- **Ledge events work end to end, with low yield:** 4 events in 146 s, all 4 real hangs by eye, 3 of them with a named option and 1 `unknown`. Recall has not been measured, and hangs are known to be missed.
- **Next step:** a body tracker for close zoom. More tuning of the marker cannot recover tags that are not drawn.

## 1. Architecture

```text
frames ─ canonical 1280×720 picture ─┬─ StageLedgeTracker ─ StageGeometry ─┐
                                     └─ detect_tags / detect_bubbles ──────┴─ FighterTracker
                                                                              │
     stage_ledges + fighter_pos rows ─────────────────────────────────────────┤
     damage_pct rows + StockLossEvents (existing readers) ────────────────────┴─ merge_ledge_streams
                                                          LedgeDepartureDetector ─ LedgeDepartureEvent
                                                                              eval/review_clips.py ─ review.html
```

| File | Role |
|---|---|
| `src/smash_vl/readers/tracking.py` | Stage and fighter rows, from pictures only |
| `src/smash_vl/readers/ledge.py` | Hang, departure, option, and outcome, from rows only |
| `src/smash_vl/eval/review_clips.py` | Strips, clips, and the human review page |

- Neither reader imports `smash_vl.eval`, `truth`, `card`, or `fight`; a test checks this. No artwork is bundled: the cues are colours, a triangle, rings, letter layout, and straight edges.
- **Causal.** Each row uses only pictures up to its own time. An event is released at `decided_t`, and `t_grab <= t_depart <= decided_t` always holds.
- **Unknown stays unknown.** An unseen fighter has `value=None`; the motion prediction is kept apart in `meta["predicted"]`. Repeated pictures repeat their rows and add no evidence.
- **Cost:** about 145 MB peak per process. Stage tracking alone takes 20–25 ms per picture; the full tracker took 45–80 ms with five processes running side by side.

`x, y` is the **tip of the triangle**, just above the head. It is not the body, the hands, or the feet, and its height above the feet depends on the fighter and pose.

## 2. Heuristics

### 2.1 Name tags

1. HSV masks (OpenCV hue 0–179): red `172–179` and `0–3` with S ≥ 170, V ≥ 100; blue `102–113` with S ≥ 130, V ≥ 125. HUD boxes are excluded.
2. Blobs 7–26 px wide and 4–16 px high, compared with an ideal downward triangle (overlap ≥ 0.60, or ≥ 0.45 with clear letters above). Real ones are about 14×8 px at every zoom.
3. **Letter layout:** white strokes 21–31 px above the tip, clean rows above and below, at least two groups of columns. The text is not read. This is what separates tags from fire, water, and hit effects.
4. A new track needs 3 pictures in a row with letters and a triangle 9–20 px wide. A bare triangle may only continue a track, close to the prediction, for at most 0.15 s after the last picture with letters.

### 2.2 Off-screen bubbles

Thin player-coloured rings, radius 34–58 px, within 112 px of the border. At least 60 % of the circle must be covered, and rings filled with their own colour are rejected. Such rows say `offscreen: true` and have no stage-relative position.

### 2.3 Tracking

- Constant-velocity Kalman filter per player. When the stage is known, its shift and scale move the state along with the camera.
- Both players are assigned jointly (exact optimum of the 2×2 problem). Colour names the player, so a crossing cannot swap identities.
- After 0.5 s unseen the track ends. KO, respawn, and long zooms start a new `meta["segment"]`.

### 2.4 Stage and ledges

1. Half-resolution vertical gradient. In each row, the segment with the largest `sum(edge − 0.6)` is the candidate deck. It bridges fighters and stops where the edge stops. HUD pixels count neither way.
2. **Main deck, not platform:** among long edges, take the lowest group, then the widest edge in it. The deck is drawn in perspective, and its front edge is the widest.
3. **First lock needs both ledges in view**, 400–1210 px apart, with edge density ≥ 0.85 in 3 checks.
4. Between pictures, optical flow on the deck and a RANSAC similarity give camera shift and scale. The measured edge then corrects it.
5. **A ledge outside the picture is extrapolated** for at most 12 s. `visible` and `extrapolated_s` say so, and confidence falls.
6. Cuts, cut-ins, and menus: a large picture change resets everything; a deck edge unseen for 0.1 s gives `unknown`, and for 0.5 s ends the lock.

### 2.5 Ledge departures

Distances are in stage widths: `out` is beyond the corner, `y` is below the deck.

- **Hang:** the marker rests at least 0.1 s with `out` −0.04…0.06 and `y` −0.085…0.12. A departure undone within 0.1 s counts as a wobble of the estimate, not as a regrab.
- **Option**, from the path in the next 0.7 s, in this order:

| Option | Rule |
|---|---|
| `hit_on_ledge` | own damage rises within 0.15 s of the departure, or shortly after together with a launch |
| `drop_aerial_or_regrab` | first goes ≥ 0.05 down or ≥ 0.09 outward, or is back on the ledge |
| `jump` | rises ≥ 0.19, or rises ≥ 0.11 and comes down again by ≥ 0.05 |
| `roll` | ends ≥ 0.14 inward |
| `getup_attack` | short move inward, and the opponent takes damage within 0.45 s |
| `normal_getup` | short move inward, nothing else |
| `unknown` | path has a hole > 0.2 s, too few sightings, low confidence, or fits nothing |

- **Outcome** within 2 s: `ko` if the departing fighter loses a stock, else `interrupted_clip` if the footage stops or damage cannot be read, else whichever of `hit_taken` / `hit_dealt` came first, else `escaped_no_hit`. All hits are kept in `meta["hits"]`.
- These are descriptions of movement. **No button press or intent is inferred.** A `getup_attack` that misses looks like a `normal_getup` here.
- The hang zone and the arc rule come from a few real hangs in the DEV clip. **All other option thresholds are first guesses, tested on synthetic paths only.**

## 3. Feasibility on the DEV clip

### What works

| Measurement | Result |
|---|---|
| Fighter position answered | P1 43.7 %, P2 35.8 % of pictures |
| Hand check of answered positions | 79 / 80 on the right fighter (1 on scenery under a KO beam) |
| Stage answered | 33.5 %: both ledges visible in 27.5 % of these, one in 54.1 %, none in 18.5 % |
| Hand check of answered ledges | about 42 / 48 frames within ~15 px; 6 clearly off, mostly by 30–80 px |

The hand checks were done by eye by the author of the code, on random samples.

Events found, all by P1. "Seen" is what the pictures show:

| Hang → departure (s) | Option / outcome | Seen |
|---|---|---|
| 45.95 → 46.22 | `jump` / `hit_dealt` | Real hang, jump, hit, KO of the opponent at 47.9 |
| 80.52 → 81.02 | `hit_on_ledge` / `hit_taken` | Real hang after a tether, hit while hanging |
| 94.22 → 94.48 | `drop_aerial_or_regrab` / `hit_taken` | Real hang, then an aerial from beside the ledge that trades hits |
| 143.58 → 144.02 | `unknown` / `escaped_no_hit` | Real hang; the path afterwards was not seen well enough |

Two late changes were made after looking at these very events: the inner hang limit went from −0.02 to −0.04 (recovering the first one), and the wobble rule joined the second one, which had been split in two. That four of four are real is therefore expected, and says little about new footage.

### What breaks

- **Close zoom hides both tags.** Tag visibility by stage width, from an earlier version of the stage tracker:

| Stage width | P1 | P2 |
|---|---:|---:|
| 400–700 px | 74 % | 51 % |
| 1100–1400 px | 47 % | 38 % |
| 1400–2600 px | 0 % | 6 % |

  Hangs near 98.3, 98.9, and 108.0 s are lost this way. Of 35 random unanswered samples, about 26 had no readable tag at all and about 9 had one that was missed.
- **Tags switched off:** no positions at all, only off-screen bubbles.
- **Tags covered or unusual:** a tag behind an effect, the other tag, or the HUD is missed. Very short names and the default `P1`/`P2` text have not been tested. Neither have other player colours: only red against blue is supported.
- **Look-alikes:** KO beams, blue water, and the music-title banner before `GO!` produced false tags in earlier versions. One KO-beam error remains in the hand check.
- **Long stage gaps**, such as 30.7–45.1, 49.8–59.8, and 122.7–132.3 s. After a loss the tracker waits until both ledges are in view again.
- **Wrong deck edge:** the back or an inner edge is followed when the front is below the frame or behind the HUD. An error of 40 px on a 1000 px stage is 0.04 stage widths, as large as the hang zone's inner margin.
- **Moving platforms:** a platform above the deck is ignored when the deck is visible. A platform level with or below the deck, a moving or tilted main stage, stages without a straight deck, and walk-offs are unsupported or untested.
- **Webcam footage is untested and probably needs work.** The game screen there is roughly 600 raw pixels wide, so the triangle is about 6–7 px across. At about 10 pictures per second, 3-picture confirmation takes 0.3 s and a short hang may show only two pictures.

## 4. Human review

```bash
python -m smash_vl.eval.review_clips --video V.mp4 --events events.jsonl --out data/review/v1
```

`data/` is gitignored, and the output must stay there because it holds footage. Each event gets a strip (grab, departure, +0.3, +0.8, +1.8 s), a clip from 1.5 s before to 2.5 s after the departure, and three separate answers: `clip_valid`, `observed_option`, `outcome_2s`. Predictions stay folded away until opened. "Save annotations.jsonl" exports the answers.

The page only shows detected events, so it measures precision. **Recall needs a separate pass** in which a person lists every hang from the full video first.

## 5. `.mgc` validation plan

The untouched pair is `fast-221303/raw-full-camera.mkv` with `card-000249.mgc` (25.5 s, 4 KOs). It can be used **once**. Cards `000250` and `000253` are already development data.

1. **Prepare on development pairs only.** Get the tracker working on webcam footage of cards 250 and 253, with edge-fitted screen corners. If tags cannot be read there, stop: do not spend card 249.
2. **Export truth outside this repo.** `MarthGPT` writes plain CSV: `console_s, seat, fighter, pos_x, pos_y, status, damage, stocks`, plus stage ledge coordinates. First confirm that the replay data really holds position and ledge status; this has not been checked. Loading code belongs in `eval/` only.
3. **Map status codes to options before looking at predictions.** Cover hang, getup, roll, jump, attack, drop, and damage while hanging. List codes that fit none as `unmapped`.
4. **Map seats by fighter identity.** Never assume seat 0 is the left HUD: card 253 is reversed.
5. **Align clocks** with the existing timer fit (`fit_offset`). Check it against KO times.
6. **Freeze.** Commit code and thresholds, record the SHA and file hashes, then run card 249 once.
7. **Score:**
   - *Position:* fit one similarity per picture from the two true ledges, never from the fighters. The marker sits above the head, so remove one constant height per fighter, estimated on development cards. Report median and 90th percentile error in stage widths, identity swaps, and coverage over all in-play pictures. Baseline: repeat the last position.
   - *Ledges:* corner error in stage widths, split into visible and extrapolated.
   - *Hangs:* match 1-to-1 by side and ledge, grab within 0.25 s and departure within 0.25 s. List every missed and extra hang with its reason.
   - *Options:* confusion matrix with `unknown` as its own column. Report agreement on answered events next to coverage. Baseline: always the most common option.
   - *Outcomes:* same treatment, with truth from damage and stocks 2 s after the true departure.
8. **Report counts, not only percentages.** A 25 s match holds a handful of hangs at most, too few for a per-option accuracy. Collect more paired matches for that, and keep whole sets in one split.

Provisional gate for using these events in coaching text: hang precision ≥ 0.95, answered-option agreement ≥ 0.90, and at least 30 true hangs. Coverage is reported and has no gate, because `unknown` is an acceptable answer.

## 6. Side effect on the tournament benchmark

`eval/tournament_bench.py` hashes every file under `readers/`. The two new files change that hash, so `score` with the existing `frozen.json` now stops with "models or reader code changed since they were frozen". The frozen HUD readers themselves are untouched. To repeat that benchmark, use commit `c8d3ebc`, or limit the hash to the files it really uses. Recalibrating to silence the check would weaken the freeze.

## 7. Next steps

1. Body tracking for close zoom, started from the last tag and held to the same `unknown` rules.
2. Re-lock the stage from one ledge plus the last known scale, to shorten the long gaps.
3. A second development clip on another stage, before any threshold is trusted.
4. A person lists all hangs in the DEV clip, so that recall is known.
