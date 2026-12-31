# M3 Design: Fighter Tracking, Ledges, and Ledge Departures

*Written 2026-12-27, updated the same day for v2 (body tracking and one-ledge re-lock). All real-footage numbers are **DEV numbers, not held-out accuracy**: thresholds were tuned on the clips they are measured on. The main clip is `dev_evo.mp4` (game time 8–154 s, 30 fps, one stage, one matchup). `dev_ceo.mp4` and a third DEV clip (`dev_kag.mp4`) were also used for tuning. Nothing here has been compared with `.mgc` telemetry yet.*

## Verdict

- **v2 finds more real ledge hangs:** 7 instead of 4 in 146 s of `dev_evo`, with 1 false event among its 8. The hang at 108.0 s is now caught. **Those at 98.3 s and 98.9 s are still missed.**
- **Most of that comes from the stage, not the body.** The stage is known in 52.4 % of pictures (was 33.6 %), and the longest gap fell from 14.4 s to 6.6 s.
- **Body tracking adds little coverage:** 3.2 % (P1) and 3.7 % (P2) of pictures. Looser settings gave up to 15 %, but one answer in five was wrong, so they were rejected.
- **Body answers are good, not perfect.** In a hand check of 50, 43 were right, 2 were on the right fighter but displaced, and 5 were on smoke or flames. None were on the opponent. Tags stay far more reliable.
- **`dev_ceo` does not work yet.** Its stage is known in only 9 % of pictures, blue crystals pass for P2 tags, and no ledge event is found.
- **Next step:** the human review below, then a stage finder that copes with the CEO stage.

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

- Neither reader imports `smash_vl.eval`, `truth`, `card`, or `fight`; a test checks this. No artwork is bundled: the cues are colours, a triangle, rings, letter layout, straight edges, and what the clip itself shows below a tag.
- **Causal.** Each row uses only pictures up to its own time. An event is released at `decided_t`, and `t_grab <= t_depart <= decided_t` always holds.
- **Unknown stays unknown.** An unseen fighter has `value=None`; the motion prediction is kept apart in `meta["predicted"]`. Repeated pictures repeat their rows and add no evidence.
- **Cost:** 155–196 MB peak per process and about 50 ms per picture with two processes side by side (v1: about 35 ms alone). That is slower than real time at 30 pictures per second.

`x, y` is the **tip of the triangle**, just above the head. It is not the body, the hands, or the feet, and its height above the feet depends on the fighter and pose.

## 2. Heuristics

### 2.1 Name tags

1. HSV masks (OpenCV hue 0–179): red `172–179` and `0–3` with S ≥ 170, V ≥ 100; blue `102–113` with S ≥ 130, V ≥ 125. HUD boxes are excluded.
2. Blobs 7–26 px wide and 4–16 px high, compared with an ideal downward triangle (overlap ≥ 0.60, or ≥ 0.45 with clear letters above). Real ones are about 14×8 px at every zoom.
3. **Letter layout:** white strokes 21–31 px above the tip, clean rows above and below, at least two groups of columns. The text is not read. This is what separates tags from fire, water, and hit effects.
4. A new track needs 3 pictures in a row with letters and a triangle 9–20 px wide. A bare triangle may only continue a track, close to the prediction, for at most 0.15 s after the last picture with letters.

**Tags without a name (v3).** A player without a name gets a `P1` or `P2` in the player's colour instead of white letters. Such a tag needs both the triangle and the coloured letters, so it is strict, and it counts as a full label. Once a colour has shown one in 5 of 8 pictures, white letters above a blob of that colour are scenery and count no more. On two DEV replays nine in ten "certain" blue tags had been scenery: crystals, platform trim, and waterfalls.

**Whose side (v3).** Red is `left` and blue is `right`, unless the HUD says otherwise. The thin line under each percentage has the player's colour. When both lines are clear and say that blue has the left panel, in 8 pictures without a contradiction, the sides are exchanged and both tracks start anew. Nothing else in the panels is used: the digits turn red with damage, and the portrait has the character's colours. `FighterTracker(read_hud_sides=False)` goes by colour alone, as the capture preflight needs.

### 2.2 Off-screen bubbles

Thin player-coloured rings, radius 34–58 px, within 112 px of the border. At least 60 % of the circle must be covered, and rings filled with their own colour are rejected. Such rows say `offscreen: true` and have no stage-relative position.

### 2.3 Tracking

- Constant-velocity Kalman filter per player. When the stage is known, its shift and scale move the state along with the camera.
- Both players are assigned jointly (exact optimum of the 2×2 problem). Colour names the player, so a crossing cannot swap identities.
- After 0.5 s unseen the track ends. KO and respawn start a new `meta["segment"]`. A readable tag within 0.15 stage widths of a body that was just reported is taken **in the same picture** and keeps the segment; elsewhere it needs 3 pictures.

### 2.4 Following the body when the tag is hidden

No picture of any character is stored. Everything below is learned from the clip itself, up to the current picture.

1. **Scale first.** The view is resized so that the stage is 320 px wide. A body box is then 40×46 px at every zoom.
2. **Learn while the tag is readable:** a Lab colour histogram (12³ bins) of the body against the one around it and that of the whole scene, a soft silhouette, and the latest patch. Nothing is learned about the body without a tag, so a wrong track cannot teach itself.
3. **Follow when the tag goes:** search near the predicted place, with camera motion removed. The score adds colour, motion against the scenery, and a little patch similarity, and falls with distance. A close patch match says little: failed tracks settle on scenery, which matches itself perfectly.
4. **Both fighters at once.** The 2×2 assignment forbids one place for both. If two tracks still meet, only the surer one answers, and the other is dropped after 0.15 s.
5. **Lost bodies** are looked for in the whole picture. A find must stand out, move, and stay for 3 pictures.
6. **Four conditions to answer:** the stage is known, confidence ≥ 0.85, patch match ≥ 0.2 (no sudden jump), and 3 steady pictures after a find. Otherwise the row is `unknown` and says why. Without the stage, camera motion is a guess, all scenery seems to move, and the motion cue means nothing.
7. **At most 3.0 s after the last tag,** then `unknown`. Because confidence falls with time, answers end sooner in practice: the longest in `dev_evo` came 1.13 s after the tag, the median 0.1–0.2 s.

Such rows have `status="weak"` and `meta["source"]="body_track"`, with `unseen_tag_s`, `likeness`, `match`, `refound`, and `steady`. White counts as fighter colour only next to a ledge, where a hanging fighter flashes white.

### 2.5 Stage and ledges

1. Half-resolution vertical gradient. In each row, the segment with the largest `sum(edge − 0.6)` is the candidate deck. It bridges fighters and stops where the edge stops. HUD pixels count neither way.
2. **Main deck, not platform:** among long edges, take the lowest group, then the widest edge in it. The deck is drawn in perspective, and its front edge is the widest.
3. **First lock needs both ledges in view**, 400–1210 px apart, with edge density ≥ 0.85 in 3 checks.
4. Between pictures, optical flow on the deck and a RANSAC similarity give camera shift and scale. The measured edge then corrects it.
5. **A ledge outside the picture is extrapolated** for at most 12 s. `visible` and `extrapolated_s` say so, and confidence falls.
6. A deck edge unseen for 0.1 s gives `unknown`, and for 0.5 s ends the lock. A large picture change ends it at once.
7. **Locking again needs only one ledge.** A lost stage is remembered and carried along by the motion of the scenery, with growing doubt. The width comes from what the corner looked like at known sizes, else from the remembered stage; a doubtful width lowers the confidence and expires sooner. Without an earlier full view, one ledge still says nothing.
8. A correction backed by one corner may move the deck by at most 0.06 stage widths. A hanging fighter covers the upper corner but not the lower lip of the deck.

### 2.6 Ledge departures

Distances are in stage widths: `out` is beyond the corner, `y` is below the deck.

- **Hang** (`ledge-departure-v3`): the marker rests at least 0.1 s with `out` −0.035…0.06 and `y` −0.06…0.12, and without a hole of more than 0.2 s before that rest is shown. The tag of a hanging fighter is about level with the deck. That of one who stands at the corner is a head higher, and v2 took many of those for hangs. A departure undone within 0.1 s counts as a wobble of the estimate, not as a regrab.
- **A pass is no hang** (v3): real hangs last about 0.3 s or more. A rest shorter than 0.17 s, with the fighter seen both just before and just after it, gives no event. If either end was not seen, the hang may have been longer, and it counts.
- **To grab again, one must first let go** (v3): a "departure" that never leaves the hang zone, and goes less than 0.1 down, is undone if the fighter still hangs there within 1.0 s. The grab itself pulls a fighter in by about 0.05.
- **One hang, one event** (`ledge-departure-v2`): a marker lost while hanging and found at the same ledge within 1.0 s, without being seen elsewhere, is still the same hang. And since a hang is one fixed pose, a "hang" that rests ≥ 0.08 lower than one that starts within 1.0 s was only the way up to it, and is dropped. A regrab with an `unknown` option is kept: `unknown` means that the departure was badly seen, not that there was no hang.
- **Option**, from the path in the next 0.7 s, in this order:

| Option | Rule |
|---|---|
| `hit_on_ledge` | own damage rises by ≥ 4 % within 0.15 s of the departure, or by any amount about then together with a launch. A chip of 1–2 % alone does not count |
| `drop_aerial_or_regrab` | first goes ≥ 0.05 down or ≥ 0.09 outward, or is back on the ledge |
| `jump` | rises ≥ 0.19, or rises ≥ 0.11 and comes down again by ≥ 0.05. Not if it first stood on the deck (still for ≥ 0.15 s) and rose ≥ 0.35 s after the departure: that is a jump after a getup or roll |
| `roll` | ends ≥ 0.14 inward |
| `getup_attack` | short move inward, and the opponent takes damage within 0.45 s |
| `normal_getup` | short move inward, nothing else |
| `unknown` | path has a hole > 0.2 s, too few sightings, low confidence, or fits nothing |

- **Outcome** within 2 s: `ko` if the departing fighter loses a stock, else `interrupted_clip` if the footage stops or damage cannot be read, else whichever of `hit_taken` / `hit_dealt` came first, else `escaped_no_hit`. A leading chip of ≤ 2 % is passed over if the first larger hit's side lands one of ≥ 5 % (`meta["chip_ignored"]`); the damage totals keep it. All hits are kept in `meta["hits"]`.
- These are descriptions of movement. **No button press or intent is inferred.** A `getup_attack` that misses looks like a `normal_getup` here.
- The hang zone and the shortest hang were set on 8 DEV matches of one stage with telemetry, and checked on `dev_evo`. From the same rows at 30 pictures per second, v3 gives the same seven events as v2. At 60 it keeps three of five; the two it drops were never reviewed. The arc rule comes from one jump in the DEV clip. **All other option thresholds are first guesses, tested on synthetic paths only.**

## 3. Results on the DEV clips

### Before and after

v1 is commit `49f61df` (tags only). Both columns are one continuous run over the whole clip.

| `dev_evo.mp4`, 8–154 s | v1: tags | v2: tags + body |
|---|---:|---:|
| P1 position answered | 43.8 % | **47.5 %** (3.2 % from the body) |
| P2 position answered | 35.8 % | **40.3 %** (3.7 % from the body) |
| Stage answered | 33.6 % | **52.4 %** |
| Longest stage gap | 14.4 s | **6.6 s** |
| Stage gaps longer than 5 s | 7 | **1** |
| Median of stage gaps longer than 1 s | 4.9 s | **1.8 s** |
| Ledge events, real / all | 4 / 4 | **7 / 8** |

| `dev_ceo.mp4`, 5–139.5 s | v1 | v2 |
|---|---:|---:|
| P1 / P2 position answered | 26.3 % / 39.1 % | 26.2 % / 39.6 % |
| Stage answered | 8.1 % | 9.0 % |
| Longest stage gap | 11.4 s | 14.1 s |
| Ledge events | 0 | 0 |

### How often it is right

All by eye, by the author of the code, on random samples.

| Checked | Right |
|---|---|
| Body positions, `dev_evo`, final code | 43 / 50; 2 displaced by about 0.1 stage widths; 5 on smoke or flames, all P2 |
| Tag positions, `dev_evo` (one step before the final code) | 49 / 50 |
| Tag positions, `dev_ceo` | about 35 / 44 of the rows v1 also gave; the errors are blue crystals |
| Body positions, `dev_ceo` | 11 / 20 of the few there are |
| Ledges in view, `dev_evo` | 44 / 45 pictures. Ledges out of view cannot be judged by eye |

**Withheld tags.** Readable tags were hidden from the tracker for 2.5 s at a time and its body answers compared with them. In three DEV clips it answered 47 of 2,234 such pictures; 44 were within 0.1 stage widths, and none were on the opponent. This is kinder than real use: it only tests places where a tag is readable, and rarely a body that was lost and found again. **Trust the hand check, not this number.** For the same reason a stated confidence of 0.85–0.95 is somewhat too high.

### Events

"Seen" is what the pictures show.

| Hang → departure (s) | Player | Option / outcome | v1 | Seen |
|---|---|---|---|---|
| 45.95 → 46.22 | P1 | `jump` / `hit_dealt` | yes | Real hang, jump, hit |
| 80.82 → 81.05 | P1 | `hit_on_ledge` / `hit_taken` | yes | Real hang, hit while hanging |
| 88.28 → 88.52 | P2 | `jump` / `escaped_no_hit` | new | Real hang, jump |
| 94.22 → 94.48 | P1 | `unknown` / `hit_taken` | yes | Real hang. v1 named the option `drop_aerial_or_regrab`; v2 has a hole in the path |
| 108.02 → 108.12 | P1 | `unknown` / `hit_dealt` | new | Real hang, found by the body. The departure is too early: P1 still hangs at 108.4 |
| 138.72 → 139.08 | P1 | `unknown` / `hit_dealt` | new | Real hang |
| 142.75 → 143.08 | P1 | `drop_aerial_or_regrab` / `escaped_no_hit` | new | **False.** P2 hangs there, while P1 passes just below |
| 143.62 → 144.05 | P1 | `unknown` / `escaped_no_hit` | yes | Real hang |

The table shows `ledge-departure-v1`.

**Human review and `ledge-departure-v2`.** A player reviewed all eight events. The v2 rules were written from that review, so this is **DEV verification, not accuracy**. Scored with `eval_m3`; below, v1 and v2 mean the ledge rules:

| Same tracker (v2), ledge rules: | `ledge-departure-v1` | `ledge-departure-v2` |
|---|---:|---:|
| Events | 8 | 7 |
| Precision, matched within 1 s | 7 / 8 | 7 / 7 |
| Precision, matched within 0.5 s | 7 / 8 | 6 / 7, see below |
| Outcome right (1 s) | 5 / 7 | 7 / 7 |
| Option right (1 s) | 0 / 7 | 1 / 7 |
| Option answered (1 s) | 4 / 7 | 2 / 7 |

- **The two events near 143 s are one hang, and the later one is real.** The pictures show Ivysaur spinning below the ledge at 142.75 s while Joker hangs there, then Ivysaur's own hang at 143.60–144.05 s, a jump, and only at 144.3 s the Pokémon Change. The review sheet has it the other way round: 143.08 s is marked valid and 144.05 s the duplicate. v2 keeps the real one. At 0.5 s that counts as one missed and one false event.
- **80.82 s** no longer reads `hit_on_ledge`, but the marker is hidden for the 0.6 s that follow, so the option is `unknown` and not yet `normal_getup`.
- **45.95 s** is a drop and double jump to the player. The marker never shows below its hanging place, so it still reads `jump`.
- **The other half of the pictures** (every second picture, starting one later) was not used to write the rules. There v2 gets 3 of 6 options (v1: 1) and 6 of 6 outcomes (v1: 4) right within 1 s. Its `drop_double_jump` at 46.2 s is luck: the position leaps 0.35 stage widths in two pictures. The same kind of leap makes the jump at 94.5 s a false `drop_double_jump`. **Implausible leaps are not filtered yet.**

The two hangs still missed:

- **98.3 s (P2):** no stage from 97.2 to 99.0 s, so there is no ledge to hang from. The body is followed, but not surely enough to report.
- **98.9 s (P1):** the body is found again only at about 98.85 s and never reaches the needed confidence. The stage returns at about 99.0 s.

Lowering the bar would catch them, at the price of the wrong tracks described above.

### What breaks

- **Close zoom hides both tags.** Tag visibility by stage width, from an earlier version of the stage tracker:

| Stage width | P1 | P2 |
|---|---:|---:|
| 400–700 px | 74 % | 51 % |
| 1100–1400 px | 47 % | 38 % |
| 1400–2600 px | 0 % | 6 % |

  Body tracking wins back only part of this. Of 35 random unanswered samples, about 26 had no readable tag at all and about 9 had one that was missed.
- **Tags switched off:** no positions at all, only off-screen bubbles.
- **Tags covered or unusual:** a tag behind an effect, the other tag, or the HUD is missed. Very short names and the default `P1`/`P2` text have not been tested. Neither have other player colours: only red against blue is supported.
- **Look-alikes:** KO beams, blue water, and the music-title banner before `GO!` produced false tags in earlier versions. One KO-beam error remains in the hand check.
- **Dark fighters in smoke and flames.** All five body errors in the last hand check were Joker (P2) lost in an effect.
- **Two fighters at one ledge.** A fighter passing just below a hanging opponent can be taken for the one who hangs (142.75 s).
- **Stage gaps** remain when no ledge is in view, such as 52.0–58.6 s. The first lock still needs both ledges.
- **The CEO stage:** textured stone hides the deck edge, and blue crystals look like P2 tags.
- **Wrong deck edge:** the back or an inner edge is followed when the front is below the frame or behind the HUD. An error of 40 px on a 1000 px stage is 0.04 stage widths, as large as the hang zone's inner margin.
- **Moving platforms:** a platform above the deck is ignored when the deck is visible. A platform level with or below the deck, a moving or tilted main stage, stages without a straight deck, and walk-offs are unsupported or untested.
- **Webcam footage is untested and probably needs work.** The game screen there is roughly 600 raw pixels wide, so the triangle is about 6–7 px across. At about 10 pictures per second, 3-picture confirmation takes 0.3 s and a short hang may show only two pictures.

## 4. Human review

```bash
python -m smash_vl.eval.review_clips --video V.mp4 --events events.jsonl --out data/review/v1
```

The first sheet from real footage holds the eight events above, the false one included:

`data/review_dev_evo/review.html`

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

1. A person answers the review sheet and separately lists every hang in the clip, so that recall is known.
2. Find the stage on textured decks, and reject tags that stay fixed to the scenery (`dev_ceo`).
3. Decide by body contact, not by nearness, who hangs when both fighters are at one ledge.
4. Measure once on a clip that no threshold has seen.
