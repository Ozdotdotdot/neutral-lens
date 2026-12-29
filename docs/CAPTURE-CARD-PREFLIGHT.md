# Capture-Card Preflight

*For the capture on Tuesday 2026-12-29. Measured on `debian`, 2026-12-28, CPU only. Aggregates only: no media, telemetry rows, or player names are in Git.*

`src/smash_vl/eval/capture_preflight.py` decides whether a recording may carry telemetry labels. It says **GO** or **NO-GO**, and writes no label without a GO.

## State of things

- **The method works on clean 1080p60 pictures.** On three private bot matches, 8 of 10 stretches passed. In the two held-out matches, projected fighters are 3.0 px (median) from their name tags sideways, and 8–10 px at the 95th percentile, on a 1280×720 picture.
- **It has not seen a capture card yet.** No card is attached to `debian`. Nothing on this page or the next is a result about HDMI.
- **It has now seen five human matches as recompiled renders.** They are clean pictures of the right matches, but not from a console: see [Recompiled-Render Human Preflight](RENDER-PREFLIGHT.md). Those results are kept apart on purpose.
- **Only one stage is ready.** Projection needs a map of the stage. The map covers stage `0x15b`: `card-000253` and `card-000425`. The other matches can pass cadence, HUD, and timing, but **not** projection, until their stage is mapped.
- **Start with `card-000425`:** its stage is mapped, and it is not the DEV match.

## 1. Before recording

**Console and TV chain**

1. Dock the Switch. Set *TV Resolution* to **1080p**, not Automatic.
2. Set *RGB Range* to **Limited**, so that it matches the command below.
3. Set *Adjust Screen Size* to **100%**. Anything less shrinks the picture, and the HUD gate rejects it.
4. Connect the card straight to the dock, on a USB 3 port. No scaler, no picture-in-picture, no overlay.

**On `debian`**

```bash
sudo apt install v4l-utils                      # missing today
v4l2-ctl --list-devices
export DEV=/dev/video0                          # the card
v4l2-ctl -d $DEV --list-formats-ext             # needs 1920x1080 at 60 fps
v4l2-ctl -d $DEV --all | grep -iE 'colorspace|quantization|ycbcr'
```

Use a raw format (`YUYV` or `NV12`) at 1080p60 if the card offers one. A card on USB 2 offers only `MJPG` at this size.

## 2. Record

Record the replay **from the start of the match to the end, in one take**. No pause, slow motion, camera change, or button overlay: each one breaks either the timing or the camera.

```bash
umask 077
export OUT=/srv/smash-visual-language/paired_stage_20261228/capture/card-000425_hdmi.mkv
mkdir -p "$(dirname "$OUT")"

ffmpeg -f v4l2 -thread_queue_size 1024 -input_format yuyv422 \
  -video_size 1920x1080 -framerate 60 -i "$DEV" -map 0:v \
  -vf "setparams=range=tv:colorspace=bt709:color_primaries=bt709:color_trc=bt709,format=yuv420p" \
  -fps_mode passthrough -c:v libx264 -preset ultrafast -crf 10 "$OUT"
```

| Setting | Reason |
|---|---|
| `-fps_mode passthrough` | Keeps the card's own timestamps. `cfr` or `-r 60` fills dropped frames with copies and hides the fault. |
| `-thread_queue_size 1024` | Buffers short stalls between USB and encoder. |
| `ultrafast`, `crf 10` | Ran at 3.7× real time here, at about 144 Mbit/s (1.1 GB per minute). `veryfast` had almost no reserve (1.2×), and FFV1 was too slow (0.86×). This machine has no NVENC. |
| `setparams` | Only **labels** the colours; it converts nothing. It is right when the card delivers limited-range BT.709. Without the label, players assume other colours: the red P1 panel moved from RGB (236, 45, 43) to (220, 24, 45) in a test. |

**Only if the card has nothing but MJPEG:** that is usually full range with BT.601, so it must be converted, not relabelled.

```bash
  -input_format mjpeg ... \
  -vf "scale=in_range=pc:in_color_matrix=bt601:out_range=tv:out_color_matrix=bt709,setparams=range=tv:colorspace=bt709:color_primaries=bt709:color_trc=bt709,format=yuv420p"
```

If `v4l2-ctl --all` reports something else, believe it and adjust `in_range` and `in_color_matrix`.

**First record 60 seconds and look:**

- `ffmpeg` prints no `buffer`, `corrupt`, or `drop` warnings, and its `speed` stays at 1x.
- `ffprobe -v error -select_streams v -show_entries stream=width,height,color_range,color_space "$OUT"` shows `1920`, `1080`, `tv`, `bt709`.
- Black is black, white is white, and the P1 panel is plain red. The gate notices a washed-out picture. It does **not** notice crushed blacks or a wrong hue, so this look is needed.

## 3. Go or no-go

```bash
export OPENBLAS_NUM_THREADS=1
S=/srv/smash-visual-language/paired_stage_20261228
M=data/tournament_v2/models            # in the checkout that holds the private `data/` folder
T=...                                  # private folder with the decoded replay telemetry
umask 077

uv run python -m smash_vl.eval.capture_preflight "$OUT" \
  --states $T/card-000425/state.npz \
  --clock frame \
  --damage-model $M/damage_clean_v1.npz --timer-model $M/timer_clean_v1.npz \
  --stage-map $S/map/battlefield_map.npz --ledges 79.99,0 --every 10 \
  --render-id card-000425_hdmi --video-source hdmi_capture --tag-style auto \
  --report $S/capture/card-000425_hdmi.json --labels $S/capture/card-000425_hdmi.jsonl
echo $?      # 0 = GO, 1 = NO-GO
```

- **`--clock frame` is required for a replay.** The telemetry's own clock stood still whenever the live connection stalled, and the replay does not repeat that. Over a whole match this adds up to 24.9 s in `card-000429-430-431` and up to 1.2 s in the others. Leave the option out only for a video of the live match, such as the webcam.
- **`--video-source` is required for labels.** It goes into the report and into every label, so a render can never pass for a capture. Only a GO with `hdmi_capture` sets `validates_hdmi_capture`.
- **`card-000253` needs `--split dev_locked`.** The command stops without it.
- **Give it time.** 18 s of video took 168 s with `--every 4`. A 3-minute match was not timed; plan for up to an hour. It uses one process and streams the video (the cadence and HUD passes peaked at 0.23 GB), so matches can run side by side.
- **Run the first 60 seconds first.** That finds a wrong setting before a whole session is recorded with it. A short test can fail for too few hits or tags alone; the reasons say so.

### Gates

All four must pass. A check that did not run counts as failed.

| Gate | Passes when |
|---|---|
| `cadence_ok` | at least 57 **different** pictures per second; no gap or freeze over 0.1 s; timestamps always rise; 16:9; under 2% black frames; not washed out |
| `hud_ok` | the game fills the frame (`full`, not cropped or stretched); damage is read in at least 70% of the frames on both sides, and so is the clock if it runs |
| `timing_ok` | damage changes or the clock match, and both halves agree within 0.15 s. With a camera, the movement of the tags must also single out one frame: at least twice as good as any other offset, and both halves within 1.5 frames |
| `projection_ok` | sideways error: median ≤ 6 px, p95 ≤ 20 px. Height error after removing the tag's height: median ≤ 15 px, p95 ≤ 45 px. At least 100 tags, and a camera for at least half of the fighters in play |

`ledge_accepted` is separate: at least 20 tags near or beyond the ledge, within the same limits. Without it, labels at the ledge are held back and the rest is kept.

### If it says NO-GO

| Reason | Do this |
|---|---|
| too few different pictures, gaps, freezes | Other USB 3 port, raw format, nothing else running. Record again. |
| cropped, scaled, or stretched | Screen size 100%, TV resolution 1080p. Do not correct it afterwards. |
| luma spans only … | Range mismatch between the Switch and the `ffmpeg` command. |
| damage halves disagree | Wrong `--clock`, wrong telemetry file, or a pause in the recording. |
| motion does not single out one offset | Fighters hardly moved, or too few tags. Use a longer piece. |
| `dx` errors of 100 px and more | The fighters are probably exchanged. Look at `tag_sides`: `assumed` means that the colours of the HUD panels were not clear. |
| no camera | No map of this stage, or the wrong one. |
| `dx_p95_px` too high | Look at the tags first: scenery taken for a name (see below). |

Never move a limit to get a GO.

## 4. What the staging run found

The inputs were three private 1080p60 bot matches, tagged `is_human=False` and split by match. The files are not whole matches but splices of several excerpts, so **each stretch has its own offset** and the frame number in the video is not the frame number in the telemetry.

| Match | Split | Video frames | Different pictures/s | Damage read, left / right | Stretches accepted | Labels |
|---|---|---:|---:|---:|---:|---:|
| game-015 | dev | 4,531 | 59.99 | 84% / 88% | 3 / 4 | 2,823 |
| game-001 | val | 1,717 | 59.96 | 86% / 80% | 3 / 3 | 1,063 |
| game-012 | test | 2,098 | 59.97 | 87% / 89% | 2 / 3 | 900 |

**Timing.** Damage alone finds the place but not the frame: the HUD changes 4.5 to 8.5 frames after the picture in every stretch with at least 4 hits. The movement of the tags then fixes the frame, and both halves agree within one frame in all ten stretches. Among 137 deliberately wrong offsets, none passed.

**Projection, accepted stretches.** Pixels at 1280×720, median / p95:

| Match | Tags | Sideways | Height, residual | Sideways at the ledge | Height at the ledge |
|---|---:|---:|---:|---:|---:|
| game-015 (dev) | 1,690 | 2.2 / 7.1 | 6.9 / 35.1 | 3.5 / 7.3 | 9.0 / 35.7 |
| game-001 (val) | 486 | 3.0 / 8.3 | 9.5 / 34.6 | 5.1 / 8.4 | 4.5 / 23.5 |
| game-012 (test) | 642 | 3.0 / 9.7 | 8.2 / 32.7 | 3.7 / 10.9 | 6.7 / 27.5 |

The tag hangs a fixed height above the fighter's origin: 18.2 world units for Marth, 16.3 for Mario. That was measured on the dev match only and then taken off everywhere. What remains is mostly pose.

**What telemetry adds.** One row is one fighter in one sampled picture (every second frame):

| Match | Projected | Reader gave no position | No tag visible at all | At the ledge: projected / no position |
|---|---:|---:|---:|---:|
| game-015 | 3,078 | 1,930 (63%) | 1,099 | 485 / 313 |
| game-001 | 1,212 | 809 (67%) | 570 | 245 / 187 |
| game-012 | 1,102 | 685 (62%) | 331 | 440 / 299 |

Where the reader failed but a tag was still visible, the error is no worse: 3.3 / 8.3 px (val) and 3.2 / 11.2 px (test). In frames with **no** tag nothing measures the error. Those labels say `evidence: "projected"`.

**By eye.** Ten randomly drawn val and test pictures of hangs, ledge play, and missing tags: the foot point lands on the right fighter in all of them, including one fully covered by a flash. No tilt or perspective error was visible.

### Limits of these numbers

- **The timing check changed after val and test were seen.** Its first version scored offsets by the median and refused all of game-001, because standing fighters hid the running ones. It now uses a capped mean. The pixel limits were fixed beforehand and did not change, but the timing gate is no longer blind on these matches.
- **Few real hangs.** Accepted stretches hold only 31 rows of a fighter hanging on the ledge, 19 of them with a tag. The other ledge rows are near or beyond the edge.
- **In a hang, use `feet`, not `tag`.** The tag height assumes an upright fighter, so in a hang or a tumble the `tag` point can float far above the head.
- **The two refusals are right.** One stretch has 92 tags instead of 100. The other has a height error of 71.8 px at p95.
- **One stage, two fighters, bots.** Nothing here shows how it works on other stages.

### Why two ledges are not enough

Two points give position, zoom, and roll, but this stage is seen in perspective and turns by about ±5° as the camera pans. The existing ledge tracker also answered only 19% of the frames on it. `stage_camera.py` therefore locates a full camera from about 2,350 fixed points of the stage. It found one in 75–90% of the pictures.

### Pair 253: webcam, DEV only

The webcam cannot replace the capture:

- **The gates refuse it.** The readers find 7 to 11 tags in 2,131 pictures, where 100 are needed. It delivers 10 pictures per second.
- **Cameras:** found in 42% of the sampled pictures with `corners.txt`, and in 52% with corners fitted to the screen edges.
- **The two corner sets disagree** by 5.1 px (median) and 19.8 px (p95) on where a fighter stands. The fitted camera absorbs part of the corner error, but not at the edge of the picture.
- **By eye,** in 8 random pictures every point lies on or beside the right fighter, off by up to about 40 px.

HDMI has none of these error sources: no corners, no lens, no blur, no exposure over several frames, and 60 pictures per second.

## 5. Player names on the tags

Bots carry `P1` and `P2`. **People carry their names**, and the strict tag detector does not know them. `--tags auto` then uses the classical tag reader.

This is **untested on clean video**. In the bot matches, a third or more of what that reader called certain (32–41%) was scenery. If the same happens with names, `projection_ok` fails; it does not let bad labels through. The report shows the choice as `tag_source`. Names are visible in the pictures, so keep every picture private.

**The colours are a second open point.** `P2` can have the left HUD panel. The preflight now reads the order from the red and blue line in each panel. A console also gives yellow and green to seats 3 and 4, which `port_tags` and `hud_colours` do not know. This concerns `card-000429-430-431`, `card-000432`, and `card-000433`, but not `card-000425` or `card-000253`.

## 6. Still missing

"Clean video" here means video of the console. The recompiled renders do not count.

| Match | Stage | Frames | Telemetry | Clean video | Stage map |
|---|---|---:|---|---|---|
| `card-000253` (DEV for good) | `0x15b` | 11,693 | yes | **no**, webcam only | yes |
| `card-000425` | `0x15b` | 6,909 | yes | **no** | yes |
| `card-000429-430-431` | `0x8e` | 7,535 | yes | **no** | **no** |
| `card-000432` | `0x39` | 5,497 | yes | **no** | **no** |
| `card-000433` | `0x36` | 12,394 | yes | **no** | **no** |
| `card-000258` (bot check, never human) | `0x61` | 2,179 | yes | **no** | **no** |

For the capture itself:

1. A capture card on a USB 3 port of `debian`, and `v4l-utils`.
2. The replays, playable on the console. A replay only plays in the game version it was saved in, so check each one **before** updating the game.
3. A map for each further stage. It is built from the first good capture there; that match then becomes **dev**, because the map was fitted to it.
4. The three cards `429`, `430`, and `431` are one fight. They stay in one split.

Private results, maps, and pictures are in `/srv/smash-visual-language/paired_stage_20261228/` (mode 700).
