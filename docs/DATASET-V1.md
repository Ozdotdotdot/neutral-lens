# Tournament Dataset v1

*Built 2026-12-27 from 18 public Smash Ultimate 1v1 sets with the frozen `timer_clean_v1` and `damage_clean_v1` models. Nothing was tuned on these sets. Videos were deleted after extraction. The dataset, the list of URLs and the models stay in the gitignored `data/` folder; Git holds no media, no player names and no links to the sets.*

## Headlines

- **17 of 18 sets were processed (94%), giving 47 real games**, 2.24 h of gameplay and 211 stock losses. One set was refused because its HUD was not found. None failed.
- **The builder reports 49 games, but 2 are instant replays**, not games. `scripts/dataset_stats.py` counts them apart.
- **Only 31 of the 47 games (66%) have a complete stock count**, meaning one side lost exactly three and the other fewer. Use those 31 if you need whole games.
- **The most common fault is a missing last stock (10 games).** The broadcast cuts to a player camera as the game ends.
- **At least 13 of the 211 stock losses are false (6%)**, all in 5 games from 3 sets.
- **Automatic cropping worked on all 4 shrunk overlays** (scale 0.88 to 0.96).
- The timer and damage readers held up: median coverage is 99.6% and 91 to 93%. Coverage is not accuracy. No timer or damage value was checked against labels here; see [BENCHMARK-TOURNAMENT-V1.md](BENCHMARK-TOURNAMENT-V1.md) for that.

## What is in it

| Group | `vod_id` | Events |
|---|---|---|
| `vgbc` | `vgbc_01` to `07` | Supernova 2026, Super Smash Con 2023, Glitch 8, Glitch Konami Code, Pound 2022; pools to losers semis |
| `jp_major` | `egs_01` to `03`, `jp_01` | Kagaribi 16, Sumapa 257, Umebura SP 7, Maesuma TOP 12 |
| `na_major` | `galint_01`, `bts_01`, `bts_02` | Platfight 2024, Genesis 8, Low Tide City 2023 |
| `overlay_local` | `overlay_01` to `04` | two episodes of a campus online weekly, a school varsity match, a campus monthly |

The sets were chosen from titles and lengths (8 to 15 minutes) before any was processed, and none was swapped afterwards. No video is shared with the DEV or held-out clips of the v1 benchmark. Two limits on what the overlay result shows:

- The overlay sets were picked by looking at YouTube thumbnails, because most local streams turned out to be full frame. So 4 of 4 is not a rate for local streams in general.
- The weekly and the varsity broadcast come from the same channels as videos in [LOCALIZATION.md](LOCALIZATION.md). Only `overlay_04` is a source the localizer had never met.

## Statistics

| Total | Value |
|---|---|
| VODs attempted | 18 |
| Succeeded | 17 (94%) |
| Failed | 0 |
| Skipped, HUD not found | 1 (`jp_01`) |
| Segments reported as games | 49 |
| of these instant replays | 2, with 2 stock losses |
| Gameplay | 2.24 h of 2.96 h of processed video |
| Stock losses in games | 211 |
| Three-stock check passed, without replays | 31 of 47 |
| Short stretches discarded | 10 in 3 VODs, 86 s, 7 stock losses |
| Stock losses outside every game | 1 |

| Group | VODs | OK | Skipped | Games | Replays | Hours | Stock losses | Three-stock check |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `vgbc` | 7 | 7 | 0 | 22 | 2 | 0.95 | 83 | 13/20 |
| `jp_major` | 4 | 3 | 1 | 8 | 0 | 0.39 | 42 | 4/8 |
| `na_major` | 3 | 3 | 0 | 9 | 0 | 0.38 | 34 | 7/9 |
| `overlay_local` | 4 | 4 | 0 | 10 | 0 | 0.52 | 52 | 7/10 |

| Localization | VODs | Scale |
|---|---:|---|
| `full` | 13 | 1.000 |
| `crop` | 4 | 0.881, 0.881, 0.960, 0.918 |
| `unknown` | 1 | - |

Quantiles over all 49 segments:

| | min | p10 | p25 | median | p75 | max |
|---|---:|---:|---:|---:|---:|---:|
| Length | 0:25 | 1:44 | 2:11 | 2:37 | 3:23 | 4:23 |
| Timer coverage | 81.7% | 99.2% | 99.4% | 99.6% | 99.9% | 100.0% |
| Damage coverage, left | 81.4% | 88.7% | 90.5% | 92.5% | 94.2% | 98.5% |
| Damage coverage, right | 82.5% | 86.1% | 88.8% | 90.6% | 92.9% | 99.7% |
| Stocks coverage, left | 26.2% | 81.4% | 91.8% | 95.5% | 97.3% | 99.0% |
| Stocks coverage, right | 36.6% | 85.4% | 91.1% | 95.0% | 97.1% | 98.8% |

- Segments per set: 2 (6 sets), 3 (8), 4 (2), 5 (1).
- Stock losses per segment: 0 (1), 2 (3), 3 (6), 4 (20), 5 (14), 6 (1), 7 (1), 8 (3).
- Ended by: `game_end` (32), `gap` (16), `clock_reset` (1).

**Cost.** 81 minutes for all 18 sets, single-threaded. That is well above the 20 to 35 minutes planned. The first four sets took 0.57 to 0.84 s per second of video while the machine was overloaded with other work; the last seven took 0.35 to 0.38 s. The builder's own memory was 175 MB when measured. The result is 14 MB on disk.

## What a check against the video showed

Three sets were set aside for this before their results were known: `vgbc_02`, `overlay_01` and `overlay_04`. All 37 stock losses reported inside their games were looked at in the video, and **all 37 are real, on the right side**. A 38th, at a scene change in `overlay_04`, is false, but the segmenter had already left it outside every game. Two last stocks in `vgbc_02` were missed. A few times are up to about a second early, because a hit flash hides the number just before the KO.

These three sets contain none of the false-loss cases below, so they are not a precision estimate for the whole dataset.

Every one of the 16 games that fails the three-stock check is explained. The cause was seen on video for all of them except `egs_02` 2 and `overlay_03` 2, which show the same pattern in the rows.

| Problem | Games | Effect |
|---|---|---|
| **Cut to a player camera at the last hit** | 10: `vgbc_01` 1, `vgbc_02` 1 and 3, `vgbc_05` 1, 2 and 3, `vgbc_07` 3, `egs_01` 2 and 3, `bts_02` 1 | The last stock loss is missing and the game ends by `gap`. `GAME!` is on screen for under a second, or not at all. |
| **False "last stock lost"** | 5: `egs_02` 1 and 2, `overlay_02` 2, `overlay_03` 1 and 2 | See below. |
| **Broadcast joined late** | 1: `bts_01` 1 | The picture starts at clock 5:45, after the first stock was gone. |

**False losses.** The stock reader sometimes reads one remaining icon as none. If the damage number also vanishes for a moment, the two signals together count as a KO. In `egs_02` it vanishes behind Hero's command menu, which opens over the left number. In `overlay_02` and `overlay_03` it is ordinary hit shake. The `strength` of these events is `ok`, so it does not help to filter them.

They are easy to recognise afterwards, because the number comes back unchanged or higher instead of at 0. In the stored rows, 157 of the 211 losses are followed by a low number, 39 by no number (mostly game endings) and 15 by the old number or a higher one. Not all of those 15 are false: at least one, `overlay_01` at 1:20.7, is a real KO reported a moment early.

**Instant replays.** `vgbc_06` game 2 and `vgbc_07` game 4 are slow-motion replays with the full HUD. Shorter ones land in `discarded`: nine of the ten discarded stretches are replays too. The tenth, 2.4 s just before `vgbc_07` game 3, was not looked at. No handwarmers were found in these sets, so discarding them is still untested on real video.

**The refused set.** `jp_01` looks full frame, but its picture is stretched by 1% horizontally and not vertically: both `%` signs and the timer sit at 1.01 times their normal x and at their normal y. The localizer only accepts exact 16:9, so it refused rather than guess.

With that stretch given by hand, the same video reads normally: 3 games, timer coverage 97 to 99%. All three games end by `gap` and lack the last stock. That run is in `out_manual_geometry/` and is **not** part of the numbers above. The manifest entry needs corners in the order top left, top right, bottom left, bottom right:

```json
{"vod_id": "jp_01", "path_or_url": "...", "corners": [[0, 0], [1292.8, 0], [0, 720], [1292.8, 720]]}
```

### Worth fixing next

These are in `src/smash_vl/`, which this work did not change.

1. Reject a loss when the damage number comes back at or above its old value.
2. Do not start a game when the clock starts mid-way above where the last game stopped.
3. Accept one or two banner pictures as `GAME!` when the HUD disappears right after. At 10 fps the detector needs 0.3 s.
4. Let the localizer try a small horizontal stretch.

## Sample report

From `out/vods/overlay_04/report.md`, a best-of-five from a shrunk overlay with 8-minute games:

```text
# Set `overlay_04`

4 games, 18 stock losses, 11:51 of gameplay. "Side" is the player who lost the stock.

| Game | Video time | Length | Match clock | Stocks lost (left / right) | Ended by |
|---|---|---|---|---|---|
| 1 | 0:08 to 2:10 | 2:02 | 8:00 to 5:58 | 1 / 3 | game_end |
| 2 | 3:05 to 5:57 | 2:51 | 8:00 to 5:12 | 3 / 1 | game_end |
| 3 | 7:05 to 10:20 | 3:14 | 8:00 to 4:49 | 2 / 3 | game_end |
| 4 | 11:13 to 14:55 | 3:42 | 7:59 to 4:17 | 2 / 3 | game_end |

## Game 1

Answered rows: timer 100%, damage 91% / 92%, stocks 67% / 93%.

| # | Side | Stocks | KO time | Clip | Strength | Evidence |
|---|---|---|---|---|---|---|
| 1 | right | 3 -> 2 | 0:49.5 | [0:45.5, 0:51.5] | ok | damage_blank, stock_splash |
| 2 | left | 3 -> 2 | 1:38.1 | [1:34.1, 1:40.1] | ok | damage_blank, stock_splash |
| 3 | right | 2 -> 1 | 1:55.4 | [1:51.4, 1:57.4] | ok | damage_blank, icon_drop |
| 4 | right | 1 -> 0 | 2:10.3 | [2:06.3, 2:12.3] | ok | damage_blank, game_end |
```

## Files

```text
data/tournament_dataset_v1/
  input_manifest.json          vod_id -> URL. Private: the only place that links them
  curation_notes.json          vod_id -> event
  stats.md, stats.json         output of scripts/dataset_stats.py
  out_manual_geometry/         jp_01 again with corners given by hand, not in the statistics
  out/
    manifest.json              totals, one line per VOD, errors, last run
    vods/<vod_id>/
      vod_meta.json            status, error, models and their SHA-256, localization, video facts, discarded stretches
      observations.jsonl.gz    one row per reading: every field, every sampled frame (10 per second)
      stock_losses.jsonl       one row per stock loss, also those outside games
      games.jsonl              one row per game
      report.md                the same, readable
```

A skipped or failed VOD has only `vod_meta.json`. All times are seconds in the source video.

| `observations.jsonl.gz` | |
|---|---|
| `frame`, `t` | source frame number and time |
| `field`, `screen_side` | `timer`, `stock_splash`, `game_end` (`global`); `damage_pct`, `stocks` (`left`, `right`) |
| `value` | the reading, or `null`. The timer is in seconds left |
| `status`, `why` | `ok`, `weak`, `blank`, `unknown`, `contradicts` and the reason |
| `confidence`, `seen_since`, `decided_t`, `picture_id`, `meta` | score, first sight of this value, decision time, picture number, reader details |
| `model_version`, `source_id`, `geometry_id` | provenance; `source_id` is the `vod_id` |

| `stock_losses.jsonl` | |
|---|---|
| `t`, `seen_since`, `decided_t` | time of the loss, last sight of the old state, decision time |
| `screen_side` | the player who **lost** the stock |
| `stocks_before`, `stocks_after` | may be `null` |
| `evidence`, `confidence`, `meta` | signals that agreed (`damage_blank`, `icon_drop`, `stock_splash`, `game_end`, `respawn_zero`), score, `strength`, `damage_before` |

| `games.jsonl` | |
|---|---|
| `game_index`, `start_t`, `end_t`, `duration_s` | counts from 1 |
| `timer_start_s`, `timer_end_s` | first and last clock reading |
| `ko_count`, `ko_events_left`, `ko_events_right` | the stock losses of each side, in full |
| `timer_coverage`, `damage_coverage_*`, `stocks_coverage_*` | share of rows with an answer |
| `end_reason` | `game_end`, `gap`, `clock_reset` or `eof` |

## Checking a dataset

```bash
uv run python scripts/dataset_stats.py data/tournament_dataset_v1/out
uv run python scripts/dataset_stats.py data/tournament_dataset_v1/out --markdown stats.md --json stats.json
```

It lists every game to look at, with the reason. Groups come from the `vod_id` prefix; name a new one with `--group ubc=overlay_local`. It exits with 1 if the files contradict each other. For this dataset they do not.

## Adding more sets

Run everything from the main checkout, where `data/` is.

**1. Add a playlist or channel to the manifest.** This numbers new sets after the existing ones and skips URLs that are already there, so it is safe to repeat. It keeps videos of 7 to 20 minutes and drops doubles, squad strikes and other games by title. Read the result before building: titles can mislead.

```bash
PLAYLIST="https://www.youtube.com/@VGBootCamp/videos"   # or a playlist URL
MANIFEST=data/tournament_dataset_v1/input_manifest.json

uvx yt-dlp --flat-playlist --playlist-end 60 --print "%(id)s|%(duration)s|%(title)s" "$PLAYLIST" |
python3 -c '
import json, re, sys
path, prefix = sys.argv[1:]
rows = json.load(open(path))
known = {r["path_or_url"] for r in rows}
n = max([int(r["vod_id"].rsplit("_", 1)[1]) for r in rows if re.fullmatch(prefix + r"_\d+", r["vod_id"])], default=0)
added = 0
for line in sys.stdin:
    vid, seconds, title = line.rstrip("\n").split("|", 2)
    url = "https://www.youtube.com/watch?v=" + vid
    if url in known or not seconds.replace(".", "").isdigit() or not 420 <= float(seconds) <= 1200:
        continue
    if not re.search(r"ultimate|ssbu", title, re.I) or re.search(r"doubles|squad|crew|melee|brawl|64", title, re.I) or " & " in title.split("(")[0]:
        continue
    n += 1; added += 1
    rows.append({"vod_id": f"{prefix}_{n:02d}", "path_or_url": url, "split": "dataset_v1"})
json.dump(rows, open(path, "w"), indent=1)
print(added, "sets added,", len(rows), "in the manifest")
' "$MANIFEST" vgbc
```

Or add single entries by hand. Never put a player name in `vod_id`:

```json
{"vod_id": "vgbc_08", "path_or_url": "https://www.youtube.com/watch?v=...", "split": "dataset_v1"}
```

**2. Build.** Use the same command every time:

```bash
OPENBLAS_NUM_THREADS=1 uv run smash-vl build-dataset \
  data/tournament_dataset_v1/input_manifest.json data/tournament_dataset_v1/out/ \
  --timer-model data/tournament_v1/models/timer_clean_v1.npz \
  --damage-model data/tournament_v1/models/damage_clean_v1.npz \
  --target-fps 10.0 --delete-video-after --min-free-gb 20
```

- Finished VODs are skipped. A second run over the 17 finished sets took 0.2 s and left all their files byte-identical.
- After Ctrl-C, run it again. Only the VOD that was in progress starts over.
- **Failed and skipped VODs are tried again on every run**, so `jp_01` is downloaded again each time. Remove it from the manifest or give it `corners` to stop that.
- Do not add `--overwrite`: it redoes everything.
- Allow about half the video length, plus one to two minutes per download.
- With two downloads running at once, YouTube answered 2 of 18 with `403 Forbidden`; both worked on a second try. The builder itself downloads one at a time. Such a VOD is recorded as `failed`, so just run the command again.
