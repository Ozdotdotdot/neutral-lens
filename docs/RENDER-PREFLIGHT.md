# Recompiled-Render Human Preflight

*Measured on `debian`, 2026-12-28, CPU only. Aggregates only: no media, telemetry rows, labels, or player names are in Git.*

Five human arena matches were rendered from the game's own replays by a recompiled 13.0.5 build. The renderer checked every frame of its run against the console recording. This page says how those renders did in the [capture preflight](CAPTURE-CARD-PREFLIGHT.md).

> **This is not HDMI validation.** No console, USB card, or HDMI chain made these pictures. Both players carry `P1` red and `P2` blue, also where the console showed other seats and names. A GO here says that telemetry, timing, and camera projection are right for human play. It says nothing about dropped frames, colour range, overscan, or name tags.

## Results

All limits are the ones that were fixed before these videos arrived. None was changed.

| Match | Stage | Verdict | Different pictures/s | Damage read, left / right | Clock read | Blind frame = `timing.csv` | Labels |
|---|---|---|---:|---:|---:|---:|---:|
| `card-000425` | `0x15b` | **GO** | 60.00 | 93% / 90% | 99% | 6,906 / 6,906 | 1,202 |
| `card-000253` (DEV for good) | `0x15b` | **NO-GO**, height | 60.00 | 93% / 94% | 100% | 11,690 / 11,690 | 0 |
| `card-000429-430-431` | `0x8e` | **NO-GO**, no map | 60.00 | 94% / 92% | 99% | 7,532 / 7,532 | 0 |
| `card-000432` | `0x39` | **NO-GO**, no map | 60.00 | 95% / 89% | 100% | 5,494 / 5,494 | 0 |
| `card-000433` | `0x36` | **NO-GO**, no map | 60.00 | 96% / 92% | 99% | 12,391 / 12,391 | 0 |

The last three refusals are as intended: cadence, HUD, and timing pass, but without a stage map there is no camera, so there is no label.

### Timing

- **The offset is found without `timing.csv`.** Clock ticks, damage changes, and, with a map, the movement of the tags give it. Only then is it compared with the table, picture by picture. The table can refuse a render but cannot move the offset.
- **No clock tick in any of the five videos speaks for another frame.** The offset is two frames in each.
- **Six frames per match have no partner.** The first three pictures come before the fight, and the last three fight frames are on no picture. Neither gets a label.
- **The network stalls do no harm with `--clock frame`.** `card-000429-430-431` stood still for 24.9 s on the console, and all 125 ticks match. With the console clock (`--clock file`) only 14 of 125 match and the preflight refuses it.
- The renderer could check its own clock in 92–99% of the pictures of a match. The blind offset is exact in the rest as well.

### Projection

Pixels at 1280×720, median / p95, every tenth picture:

| | `card-000425` | `card-000253` (DEV) |
|---|---:|---:|
| Camera found | 628 of 691 pictures | 992 of 1,170 pictures |
| Tags to measure against | 499 | 630 |
| **Sideways, all** | **2.5 / 10.6** | **3.5 / 10.8** |
| Height, residual, all | 8.6 / 31.5 | **11.7 / 45.4**, limit 45 |
| **Sideways, ledge** (tags) | **4.1 / 11.3** (111) | 4.1 / 11.4 (223) |
| Height, ledge | 10.4 / 29.6 | 11.1 / 46.4 |
| Sideways, hanging (tags) | 3.4 / 6.3 (7) | 2.4 / 10.0 (29) |
| Height, hanging | 11.3 / 27.4 | 13.8 / 24.5 |
| Height with the tag height of the first half, on the second half | 8.9 / 33.3 | 12.9 / 39.9 |
| Tag height, world units | Mario 15.8, Kirby 12.2 | Inkling 16.3, Jigglypuff 12.3 |

**Fighters that the classical tracker lost** (rows are one fighter in one sampled picture):

| | `card-000425` | `card-000253` (DEV) |
|---|---:|---:|
| Projected | 1,202 | 1,893 |
| Tracker gave no position | 789 (66%) | 1,321 (70%) |
| Of these, a tag was still visible | 239 | 351 |
| Their sideways error | 2.9 / 11.3 | not measured, no labels |
| No tag either: nothing measures them | 550 | 970 |

### Compared with the webcam video of `card-000253`

| | Webcam | Render |
|---|---:|---:|
| Different pictures/s | 10 | 60.00 |
| Tags found | 7–11 in 2,131 pictures | 630 in 1,170 pictures |
| Camera found | 42–52% of the pictures | 85% |
| Sideways error | could not be measured | 3.5 / 10.8 px |
| Verdict | NO-GO: cadence, tags | NO-GO: height only |

The render removes every fault of the webcam video, and what is left is a property of the fighter. **It misses one limit by 0.4 px:** the height residual is 45.4 px at p95, and 45 is allowed. All 36 tags that are more than 45 px off belong to Inkling, most of them as a squid, with the roller, or running low, where the tag hangs lower than over an upright fighter. Sideways these same tags are at most 12 px off, so camera and timing are right. The limit was set on Marth and Mario. It stays, and `card-000253` gives no label. A height for each kind of pose would be the honest repair; it must be made on other DEV matches.

### By eye

Pictures were drawn at random for each kind: any, hanging, at the ledge, no tag, close camera.

- **`card-000425`, 20 pictures:** the point belongs to the right fighter in all of them, also in all four hangs and at the ledge. In three pictures of an attack or a grab the body stands 50 to 95 px beside it.
- **`card-000253`, 24 pictures** (four of them low Inkling poses): the point is on the right fighter in all of them. These pictures were drawn for the check only.

**`feet` is the fighter's origin, not its body.** An attack or a grab can carry the body away from it. The tag check cannot show this, because the tag hangs over the origin too, and in grabs the camera is close and the tags are mostly hidden: none of the 83 sampled rows of a held fighter has one. Every label now has the fighter's `status`, so that such rows can be left out.

## What was wrong in the preflight

The unchanged version was run first on four of the five (not on `card-000433`) and gave a GO to none. Behind that were two real faults of the preflight, and both would also have hit an HDMI capture:

1. **The fighters were exchanged.** The tag code took red for the left HUD panel. In three of the five matches P2 blue has the left one, so each fighter was measured against the other: 148 px sideways on `card-000425` and 246 px on `card-000253`. The gates refused both. The order is now read from the coloured line in each panel, from pictures alone, and must agree with the damage numbers.
2. **The clock gave half a frame too little.** The middle between the last old and the first new picture is 1.5 frames here, not 2, and then two telemetry rows are equally near. With a map, the tag movement corrects this. Without one (`card-000432`, `card-000429-430-431`), the timing gate passed while only a third of the pictures got the right frame. The clock now puts each tick on the first picture that shows it.

New in the report: `video_source`, `tag_style`, `split`, `tag_sides`, `seat_colours`, and `timing_csv_check`. The first three are in every label too.

## Limits

- **These matches are no longer unseen for this code.** Both faults were found and fixed on them. The pixel limits did not change.
- The stage map comes from bot matches on the same stage. No part of it was fitted to these five.
- One sampled picture in ten is measured. Hanging fighters are few, above all in `card-000425`.
- The tags are not perfect truth. In `card-000425`, 4 of 499 are more than 20 px away. Seen in the pictures, the projected point is on the fighter each time: one tag is scenery, and three trail behind a fast movement.
- `card-000425` has 703 labels with `evidence: "projected"`. No tag proves them.

## Open until the HDMI capture

- Everything in the [capture runbook](CAPTURE-CARD-PREFLIGHT.md): USB cadence, colour range, overscan, encoder load.
- Player names on the tags, and the yellow and green of seats 3 and 4 (`card-000429-430-431`, `card-000432`, `card-000433`).
- Whether the console's picture equals the render. Nobody has compared them yet.
- Maps for `0x8e`, `0x39`, and `0x36`.

## Run it

```bash
uv run python -m smash_vl.eval.capture_preflight $R/card-000425/video.mp4 \
  --states $T/card-000425/state.npz --clock frame \
  --damage-model $M/damage_clean_v1.npz --timer-model $M/timer_clean_v1.npz \
  --stage-map $S/map/battlefield_map.npz --ledges 79.99,0 --every 10 --tracker \
  --video-source recompiled_render --tag-style generic_p1_p2 --split unassigned \
  --timing-csv $R/card-000425/timing.csv \
  --render-id card-000425_render --report $O/card-000425.json --labels $O/card-000425.jsonl
```

`--tracker` runs the classical tracker on every picture, only to count what it misses. It takes about 0.1 s per picture. `card-000425` took 26 minutes in all, with three runs side by side, and stayed below 0.5 GB.
