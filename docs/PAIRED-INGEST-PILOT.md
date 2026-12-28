# Paired-Data Ingest Pilot (Pair 253, DEV Only)

`src/smash_vl/eval/paired_ingest.py` turns one fight's Switch telemetry into masked labels for every video of that fight: the oblique webcam, a clean HDMI capture, and PC playback.

> **Status:** run on the real Pair 253 on 2026-12-28, DEV only. Counts, alignment, and open problems are in [AUDIT-PAIR-253-DEV](AUDIT-PAIR-253-DEV.md).

## Rules

1. **Pair 253 is DEV ONLY, for good.** It tuned the timer pilot, the stock templates, and the ledge rules. `validate_paired_splits` raises if it is in `val` or `test`. It looks at both ids and both file names, so a new id does not free it.
2. **One fight, one `match_id`, one split.** Every render gets its own `render_id` and shares the `match_id`. `card-253` and `card-000253` count as one fight. Two ids that share a file are refused.
3. **Seats are stated, never assumed.** In Pair 253 the left HUD is **seat 1** (Jigglypuff) and the right is **seat 0** (Inkling), so `seat_to_side={0: "right", 1: "left"}`. Card 250 is the other way round.
4. **Readers never see any of this.** Nothing under `src/smash_vl/readers/` may import `smash_vl.eval`. Tests check the source and the loaded modules.
5. **Ids are exported, paths are not.** Use opaque ids such as `card-000253_hdmi`, never a player's name. Write the export under `data/`: `timing_audit.json` is not covered by any other ignore rule.

| Render | `source_kind` | Offset |
|---|---|---|
| `card-000253_webcam` | `webcam` | `-3.528 s` ([audit](AUDIT-PAIR-253-DEV.md); the first benchmark had `-3.537 s`) |
| `card-000253_hdmi` | `hdmi` | measure per capture |
| `card-000253_pc` | `pc_replay` | measure per playback |

`video time = telemetry time + time_offset_s`. Telemetry time is the NPZ's `t` array, or `frame / 60` without one, or the CSV's `video_s`. `video_s` is already on the webcam's clock, so its offset is `0` for the webcam. For another render it is the distance between the two videos.

The Pair 253 pilot writes the console clock into `video_s`, so that the offset stays visible in the manifest.

Prefer telemetry with a clock. Card 249 has 1,933 frames in 32.55 s, but `frame / 60` gives 32.22 s. That error of 0.33 s fails the timing check on its own.

## Causal pairs: `action[f] <-> state[f-1]`

`state` is the last frame **before** the action and is the only model input in a record. Everything under `labels` is a target, including the position in frame `f`.

- If frame `f-1` is missing, there is no pair and the action is masked. An older state would be stale, and `state[f]` already shows the result.
- `state` leaves out two source columns that could leak the future: `vx, vy` (the source does not say whether they are forward differences) and `ledge_event` (it names the departure).
- `action` is the **mapped command** and left stick per seat. It is not raw controller input, and it must not be described as what the player pressed.

### Commands in a file of their own

`labels-253.npz` holds commands but no state. Give it as `labels_path`, next to an `m3_truth.csv` with the state. Both must hold the same frames.

A seat that the replay did not store is written there as command 0, stick 0. That is probably a neutral pad, but nobody recorded it. Its action is masked and the record says `action_stored: false`. A stored zero command stays a real one.

### Pictures

Pass the video's picture times as `pictures`, and each record gets `picture`: the last one taken by the end of `state[f-1]`. It is `None` where the camera was not running or skipped more than 0.2 s. `label_mask` does not cover this, because telemetry knows the label either way. A video model must check both.

## Missing-label masks

Every record has a `label_mask` with all five keys. `False` means "not known here". Leave it out of the loss and the score; never count it as a negative.

| Key | `True` when |
|---|---|
| `fighter_pos` | `x, y` are there and the fighter is in play. World units, not pixels. |
| `stage_ledges` | both corners were grabbed at least once in the match. World units. |
| `ledge_option` | this is a departure frame and the option is certain |
| `shield_exit` | this is a shield-exit frame and the exit is certain |
| `action` | a command is recorded and `state[f-1]` exists |

A masked value is `None`, or `unknown` for an event's option. Telemetry cannot tell what a camera failed to show. Pass `Hidden(label, start_s, end_s, side)` for cuts, glare, and covered fighters; it applies to that one render.

## Events

### Priority 1: ledge options

Holds are unbroken `0x75`–`0x77`, and options use the names in `smash_vl.readers.ledge.OPTIONS`. The status table is the one in `eval_m3.py`, and a test keeps both in agreement. The one addition is `drop_double_jump`: `FALL` and then a midair jump (`0x0C`, or `0x0D` for Jigglypuff) within 0.7 s, which is the video reader's own window. The first thing done after the drop decides.

`eval_m3.load_m3_truth` has the same rule but looks only 0.4 s ahead. A jump between 0.4 and 0.7 s after the drop would be scored wrong; Pair 253 has none.

Trumps and tethers stay `unknown` with their raw name. So does a drop when the telemetry stops before 0.7 s.

### Priority 2: shield exits

A shield is an unbroken run of `GUARD_ON` `0x1B`, `GUARD` `0x1C`, `GUARD_DAMAGE` `0x1E`. The first state after it names the exit:

| Exit | Status |
|---|---|
| `shield_drop` | `GUARD_OFF` `0x1D` (letting go, not falling through a platform) |
| `spotdodge`, `roll_forward`, `roll_back` | `0x1F`, `0x20`, `0x21` |
| `jump_oos` | `0x0A`, `0x0B` |
| `attack_oos` | `0x27`–`0x36`, specials `0x1DC`–`0x1DF` |
| `grab_oos` | `0x37`–`0x3B` |
| `shield_break` | `0x5C`–`0x61` |
| `hit_in_shield` | `0x47`–`0x4E` |
| `unknown` | everything else, with its raw name: `grabbed`, `platform_pass`, `crouch`, `fall`, fighter-specific codes |

- `meta.follow_up` is the next named move within 0.35 s, for example `catch` after a shield drop. It never changes the exit. A jump cancelled into an up smash is therefore `jump_oos` with `follow_up: attack`.
- `meta.blocked` says the shield was hit. `meta.parried` says the drop became a parry; the parry itself is not a second exit.
- A console can stand still between two frames in a row. That is no hole: only missing frame numbers count.
- A hole of more than 0.1 s could hide a whole state, so a shield that ends in one gives no event. `open_shields` in the manifest counts them.

## Use

```python
from smash_vl.eval.paired_ingest import PairedMatchSpec, audit_render, export_paired_pilot, load_telemetry

spec = PairedMatchSpec(
    match_id="card-000253", render_id="card-000253_webcam", source_kind="webcam",
    video_path=video, telemetry_path=labels, seat_to_side={0: "right", 1: "left"},
    time_offset_s=-3.528, split="dev", labels_path=commands,  # labels_path only if they are separate
)
names = {}  # our name -> the file's name, where they differ
telemetry = load_telemetry(spec.telemetry_path, spec.seat_to_side, columns=names)
audit = audit_render(spec, telemetry, timer_anchors, position_checksum_matches=matches)
export_paired_pilot([spec], {spec.render_id: audit}, "data/paired_pilot", columns=names,
                    pictures={spec.render_id: picture_times})
```

`timer_anchors` are `(video second, telemetry frame)` pairs. The export writes `manifest.jsonl`, `records.jsonl` (frames and events), and `timing_audit.json`. A render whose audit failed is listed with the reasons and gives **no** records.

## USB capture + `.mgc` calibration checklist

For the USB HDMI capture card due Tuesday 2026-12-29. Repeat it for every new capture setup, and again after changing the resolution, frame rate, or USB port.

- [ ] **Set `TMPDIR` first** if anything runs on `workstation` (next section).
- [ ] **Record one short throwaway fight** with the `.mgc` collector running. Get several KOs, ledge holds on both sides, and a few shields. Keep the capture's own timestamps; do not re-encode to a constant frame rate, which hides drops.
- [ ] **Check for dropped frames.** List the timestamps with `ffprobe -v error -select_streams v:0 -show_entries frame=best_effort_timestamp_time -of csv=p=0 FILE`. They must rise. Count gaps over 1.5 frame times and repeated pictures, and write down both numbers and the longest gap. A lone drop is harmless when timestamps are kept. If drops come in runs, fix USB bandwidth or the disk first.
- [ ] **Check seat to side.** Match each HUD side to its seat by **fighter identity**, then confirm with one KO: the side that loses the stock must be the seat that died. A mirror match needs the KO check.
- [ ] **Fit the offset** on timer ticks from the first part of the match only.
- [ ] **Run `audit_render`** on timer ticks spread over the **rest** of the match, never on the ticks used for the fit. Pass the position checksums too. It must be `ok` at the default 0.15 s and 100% of checksums. HDMI should do much better than that limit, which is about one webcam picture, so look into anything over 0.05 s.
- [ ] **Read the first and last error** when it fails. Equal errors mean a wrong offset; growing ones mean a wrong rate or steady drops; a jump in the middle means lost video. Fix the cause; do not raise `max_drift_s`.
- [ ] **Look at three moments by eye**, early, middle, and late: a KO, a ledge departure, and a shield exit must fall on their labelled frames.
- [ ] **Choose the split before looking at any result.** A new fight gets a new `match_id`, and its webcam, HDMI, and PC renders go into one split together. **Any new HDMI or PC render of Pair 253 stays `dev`.** A fight used to tune this setup is `dev` too.

## `workstation`: never use `/tmp`

`/tmp` on `workstation` is a `tmpfs`: files there take up **RAM**, which is short. Every calibration, training, or build command there **must** start with:

```sh
mkdir -p ~/marthgpt-ext/scratch && export TMPDIR=~/marthgpt-ext/scratch
```

Then give each run a directory of its own, and write large outputs only there:

```sh
RUN=$(mktemp -d "$TMPDIR/paired-ingest.XXXXXX")
```

- Set `TMPDIR` in the same shell, script, or service that runs the job. A new SSH session or a background unit does not inherit it.
- Never pass a path under `/tmp` for frames, videos, NPZ files, checkpoints, or build output.
- Remove your own `$RUN` when done, never the whole `scratch` directory: other jobs use it.

## Confirmed on Pair 253

Details are in the [audit](AUDIT-PAIR-253-DEV.md).

- [x] **NPZ names and shapes.** One set of arrays per seat and no state: use `labels_path`.
- [x] **Counts.** 16 ledge holds. The 7 drops are 4 `drop_double_jump` and 3 `drop_aerial_or_regrab`.
- [x] **Jigglypuff's extra jumps.** They are `0x0D`, never `0x0C`. Both codes count now.
- [x] **Command timing.** The jump bit is there in the exit frame of all 20 jumps out of shield.
- [ ] **Shield exits.** Watch about 20 against the video, above all the `unknown` ones, before training on them.

## Roadmap and evaluation

1. **Ledge options** on Pair 253: confirm the labels, then use them for development.
2. **Shield exits**, once the ledge labels hold up. There is no video reader for them yet.
3. **More fights**, each with its own `match_id`. One pair cannot support a train/validation split: 16 holds by two fighters on one stage are a debugging set.

Paired scores are **DEV numbers**. A clean HDMI score on a fight whose webcam video was used for development is not held-out either. A model that learned from paired Switch data is judged only on **unseen tournament video**, frozen beforehand:

- `python -m smash_vl.m3.eval_m3 departures` scores ledge departures against human annotations. Without a full human list it reports precision only, and recall stays `None`.
- `python -m smash_vl.eval.audit_sampler` samples event and non-event clips. It counts false and missed events per game, which paired data cannot show for tournament footage.
