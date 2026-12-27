# HUD Layouts

*Measured 2026-12-26 on five public broadcasts. The frames were inspected in a temporary directory and deleted. No footage, crops or game artwork are stored in this repo.*

A layout says where each HUD element sits on the canonical `1280×720` game plane. Layouts live in `src/smash_vl/layouts/`:

| Short name | File | Use it for |
|---|---|---|
| `clean-1v1` | `ssbu_1v1_clean_v1.json` | Clean 16:9 1v1 capture, or gameplay cropped exactly to its 16:9 frame |
| `webcam-timer` | `ssbu_timer_webcam_v1.json` | The MarthGPT webcam pilot, with that pilot's screen corners only |
| `ssbu_timer` | `ssbu_timer.json` | Same coordinates as `webcam-timer`, without version fields. It is still the default in `readers/timer.py` |

```python
from smash_vl.layouts import load_layout, load_timer_layout

hud = load_layout("clean-1v1")             # every section
timer = load_timer_layout("clean-1v1")     # flat dict for TimerReader; also takes a path
```

## Sources

All five are 720p streams from different events. The game fills the whole frame, with stream graphics drawn on top.

| Key | Broadcast | Section used | Game language |
|---|---|---|---|
| EVO | [EVO 2019 Grand Finals](https://www.youtube.com/watch?v=G4N8ZA7hP2c) (Evo Events) | 7:00–14:00 | English |
| CEO | [CEO 2024 Grand Finals](https://www.youtube.com/watch?v=1b-EWeMfEpo) (VGBootCamp) | 7:00–14:00 | English |
| KAG | [Kagaribi 13 Grand Final](https://www.youtube.com/watch?v=XMWvAKax_yA) (East Geek Smash) | 7:00–14:00 | Japanese |
| GEN | [Genesis 9 Grand Finals](https://www.youtube.com/watch?v=p9b0a5F9VLg) (Beyond the Summit) | 7:00–14:00 | English |
| ULT | [UltCore 4th, Winners Top 32](https://www.youtube.com/watch?v=_0lm-gmNifc) (Snavs) | 3:20–9:20 | Japanese |

## Method

1. Decode each section at 2 frames per second (4,080 frames) and keep the 3,467 where both timer colon dots are visible.
2. Threshold the fill colour, take connected components of plausible size, and record their edges in every frame.
3. Report the median over frames. Frames where a digit shakes after a hit are in the sample; the median ignores them.
4. Draw the final boxes over real frames and check them by eye.

Ranges below are `first..end` with the end exclusive. "Ink" is the coloured fill. The dark outline adds about 3 px on every side.

## Timer

Ink of the widest digits (2nd to 98th percentile of the edges), about 650–770 frames per broadcast:

| Broadcast | Minutes x | Colon x | Tens x | Ones x | Digits y | Colon y |
|---|---|---|---|---|---|---|
| EVO | 1109..1131 | 1137..1143 | 1150..1172 | 1176..1198 | 34..65 | 44..62 |
| CEO | 1109..1131 | 1137..1143 | 1150..1172 | 1176..1198 | 34..65 | 44..62 |
| KAG | 1109..1131 | 1137..1143 | 1150..1172 | 1176..1198 | 33..64 | 43..61 |
| GEN | 1109..1131 | 1137..1143 | 1150..1172 | 1176..1198 | 34..65 | 44..62 |
| ULT | 1109..1131 | 1137..1143 | 1150..1172 | 1175..1198 | 34..65 | 44..62 |

The `clean-1v1` cells in screen pixels are minutes `1107..1133`, colon `1134..1146`, tens `1148..1174`, ones `1174..1200`, with digits at `y 31..68`. In the JSON they are relative to the `roi` and multiplied by `scale`. They do not overlap; the webcam cells for tens and ones overlap by 1 screen pixel, which is kept as it was. The small hundredths after the ones digit (from about x 1201) are left out.

### Check with the real reader

`TimerReader` templates were built from one broadcast and used to read the others. True times came from one frame read by eye per broadcast plus the constant countdown. Frames within 0.06 s of a digit change were skipped. These are raw best matches with no confidence limits applied.

| Templates from | Read on | `clean-1v1` correct | `webcam-timer` correct |
|---|---|---|---|
| EVO | CEO, KAG, GEN, ULT | 522 / 529 | 309 / 529 |
| CEO | EVO, KAG, GEN, ULT | 582 / 584 | 306 / 584 |

This checks the coordinates. It is not a benchmark of the reader: these five clips are now development data.

## Why the webcam timer sits higher

The game draws the timer in one place. The two layouts differ because of how the webcam picture was flattened. Comparing centres:

| Cell | Webcam cell centre | Clean ink centre, EVO and CEO | Clean minus webcam |
|---|---|---|---|
| Minutes | (1108.5, 23) | (1120, 49.5) | +11.5, +26.5 |
| Colon | (1130, 25.5) | (1140, 53) | +10, +27.5 |
| Tens | (1152.5, 23) | (1161, 49.5) | +8.5, +26.5 |
| Ones | (1179.5, 23) | (1187, 49.5) | +7.5, +26.5 |

- **Size of the gap.** It is 26.5–27.5 px down and 7.5–11.5 px right, measured centre to centre. The earlier estimate of about 29 px used digits at `y 37..67`; none of the five broadcasts reproduces that. They show ink at `y 34..65`, or `31..68` with the outline.
- **What rules out a different HUD.** All five clean broadcasts agree within 1 px, across 2019–2024 and two game languages.
- **Likely cause (inferred, not tested).** The webcam layout depends on four hand-marked screen corners. The corner set in `tests/test_timer.py` puts the top-right corner at `y = -3`, just outside the camera picture, so it had to be estimated. An error there moves everything near the top right, which is where the timer is. The sideways gap also shrinks from 11.5 to 7.5 px across the timer, which suggests a small stretch as well as a shift. Confirming this needs the private webcam footage, which was not available here.

**In practice:** do not use `webcam-timer` on clean video, or `clean-1v1` with the pilot's corners. If the webcam corners are marked again, measure the timer again too. With accurate corners, `clean-1v1` should fit webcam footage.

## Damage

Median ink edges:

| Broadcast | Side | Hundreds x | Tens x | Ones x | Digits y | Decimal digit x | `%` x | `%` y |
|---|---|---|---|---|---|---|---|---|
| EVO | Left | 344..363 | 369..399 | 402..432 | 616..657 | 436..448 | 451..463 | 646..658 |
| CEO | Left | 343..363 | 368..399 | 401..432 | 616..658 | 436..447 | 451..463 | 646..658 |
| KAG | Left | 343..363 | 369..399 | 402..432 | 615..657 | 436..447 | 451..463 | 645..657 |
| GEN | Left | 343..363 | 369..398 | 402..432 | 616..657 | 436..447 | 450..463 | 646..658 |
| ULT | Left | too few | 368..399 | 402..432 | 616..657 | 436..448 | 451..463 | 646..658 |
| EVO | Right | 837..856 | 862..892 | 895..925 | 616..657 | 929..941 | 944..956 | 646..658 |
| CEO | Right | 836..856 | 862..892 | 895..926 | 616..657 | 929..941 | 944..956 | 646..658 |
| KAG | Right | 837..857 | 862..892 | 895..926 | 615..657 | 929..941 | 944..956 | 645..657 |
| GEN | Right | 836..856 | 862..892 | 895..925 | 616..658 | 929..940 | 944..956 | 646..658 |
| ULT | Right | 837..857 | 862..892 | 895..925 | 616..657 | 929..941 | 944..956 | 646..658 |

- `damage.left` and `damage.right` hold the whole number only. They end at x 434 and 927, before the decimal digit begins.
- **The decimal point is still inside the box.** The digits are slanted, so the point (left x 428..432, y 652..656) sits under the edge of the ones digit. No rectangle can drop it without cutting the digit. Blank out `damage.decimal_point` before reading the number.
- `damage.percent_anchor` is the `%` sign with its outline.
- The older shared box, `(326, 601)–(480, 664)`, includes the decimal and the `%`. Use these boxes instead.
- Digits jump well outside the box for a moment after a hit. Treat those frames as unreadable, or search a larger area.

## Stocks

| Broadcast | Slot 1 to 2, left / right | Slot 1 to 3, left / right |
|---|---|---|
| EVO | 17.375 / 17.375 | 34.625 / 34.75 |
| CEO | 17.25 / 17.375 | 34.625 / 34.625 |
| KAG | 17.25 / 17.25 | 34.625 / 34.75 |
| GEN | 17.375 / 17.375 | 34.625 / 34.75 |
| ULT | 17.25 / 17.375 | 34.625 / 34.625 |

- **The pitch is 17.333 px, not 17.** That matches 26 px at 1080p. Round after multiplying: `x = round(left_x + n * pitch)`. Using 17 would be 1.3 px off by the fifth icon.
- Icon artwork differs by fighter. The widest first icons span x 318..332 on the left and 812..826 on the right, at y 692..708. The `16×17` slots add about 1 px, so they start at `(317, 691)` and `(811, 691)`.
- Icons fill from the left, and the rightmost one goes when a stock is lost. In some frames the first icon looked faded, so do not judge presence by brightness alone.
- **Slots 4 and 5 are extrapolated.** All five broadcasts were 3-stock matches.

## Stock-loss splash

The dash between the two numbers is the same in all five broadcasts: x 602..678, y 294..328 (KAG ends at 327), measured in 90 frames. The numbers, once settled, fill x 309..422 on the left and 859..972 on the right, at y 234..388. `splash.roi` covers both numbers and the dash with their outlines.

The numbers slide in from the sides and the dash grows, so wait for the full-size dash before reading. At 2 frames per second, each splash showed a full-size dash in 3 frames, or roughly 1.5 s.

## Game banner

Black backing of the banner once settled:

| Broadcast | Text | x | y |
|---|---|---|---|
| EVO | `GAME!` | 242..1032 | 196..372 |
| CEO | `GAME!` | 241..1033 | 196..372 |
| KAG | `GAME SET` | 274..1004 | 118..458 |
| ULT | `GAME SET` | 263..1014 | 113..463 |

- `game_banner.roi` covers `GAME!` with its white edge. GEN also shows `GAME!`, but cuts away while it is still fading in, so it was not measured.
- **Japanese-language games show a taller two-line `GAME SET`**, so `game_banner.roi_game_set` is separate. Only one or two settled frames per broadcast were available for it.
- The banner grows by several pixels while it is on screen, and flies in much larger than this.
- The countdown and `GO!` use the same part of the screen.

## Limits

- 1v1 only. Other player counts move the damage panels.
- Every source was 720p. The boxes scale to 1080p, but that was not checked on 1080p video.
- Stream graphics may cover part of the HUD. If the game is shrunk inside an overlay, pass its exact box with `--crop` first.
- The timer was measured in the `M:SS.cc` form at 7:00 and below. Other timer settings were not seen.

## Versioning rules

1. A published `*_vN.json` never changes its coordinates. Fix a mistake by adding `v(N+1)`, because saved models store the layout they were built with.
2. The file name, the `version` field and the registry name are identical.
3. `source_kind` is `clean` or `webcam`. A webcam layout belongs to one set of screen corners.
4. Short names such as `clean-1v1` may move to a newer version. Experiments should record the `version` they used.
5. A new version needs measurements from at least two independent broadcasts, added to this page.
6. Never commit frames, crops or templates.
