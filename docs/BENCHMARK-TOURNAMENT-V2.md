# Tournament Broadcast Benchmark v2 (final-stock fix, three unseen games)

*Measured 2026-12-27 on one CPU thread per clip, no GPU. The readers were frozen in commit `cc4a3f0` before any v2 video was downloaded or opened. The three held-out clips were labelled by hand first, then scored once at 15 fps and once at 10 fps. Nothing was changed afterwards. No media, labels, models, or player names are in Git.*

## Headlines

- **DEV: all 22 KOs are now found at 15 and at 10 fps, with 0 extra.** Before the fix it was 21 of 22 at 15 fps, and 20 of 22 with 1 extra at 10 fps.
- **Held-out at 15 fps: 12 of 12 KOs, 0 extra**, all within 0.05 s of the hand label. With twelve KOs the 95% interval for recall is 74% to 100%.
- **Held-out at 10 fps: 11 of 12 within 0.5 s, 2 extra.** One extra is a false KO given to the survivor. The other is a real KO dated 0.67 s too early, so it counts as both missed and extra. At 1 s tolerance the result is 12 of 12 with 1 extra.
- **The held-out clips do not show that v2 beats v1.** Run afterwards for comparison, the old v1 code gets the same KO counts on all three clips at both rates, including the same two mistakes. None of these broadcasts cut away before the `GAME!` banner could be read, so the final-stock fix was never needed. Its evidence is DEV and the unit tests only.
- **The shrunk overlay was localized correctly** and scored as well as the full-frame clips.
- **Timer, damage, and stock icons: no wrong answer at the scored pictures.** A separate check found **two single-picture wrong damage reads** at 15 fps (one of them also at 10 fps), both on the winner's side just after the final KO.

**Use 15 fps when KO times or extra KOs matter.** `build-dataset` samples at 10 fps by default, where the two mistakes above happened.

## What was fixed on DEV

v1 had two known weaknesses. The two v1 held-out clips became DEV clips, so DEV is now five clips with 22 KOs.

1. **Broadcast cuts right after the final KO.**
   - Two different banner pictures scoring at least 0.75 now confirm the end of the game. Before, three were always needed. In a scan of the DEV clips at full frame rate, nothing outside a real banner scored above 0.48.
   - New evidence `hud_cut_after_last_stock`. It applies when a side on its last stock goes blank alone, and the whole HUD then disappears 0.3 to 1.2 s later and stays away.
2. **A faint last icon read as zero.** An unclear last icon is now `unknown`. An icon that keeps flickering must be gone for longer before it counts as lost.

### DEV before and after

| Sampling | v1 found | v1 extra | v2 found | v2 extra | Wrong side, v1 / v2 |
|---|---:|---:|---:|---:|---:|
| 15 fps | 21 / 22 | 0 | **22 / 22** | 0 | 0 / 0 |
| 10 fps (`build-dataset` sampling) | 20 / 22 | 1 | **22 / 22** | 0 | 0 / 0 |
| 10 fps, sampling shifted by 0.05 s | 20 / 22 | 0 | **22 / 22** | 0 | 0 / 0 |
| 15 fps, sampling shifted by 0.03 s | not run | not run | **22 / 22** | 0 | not run / 0 |

- v1 missed the `held_ume` final KO in every v1 run. It also missed the `held_bobc` final at 10 fps and the `dev_kag` final at 10 fps shifted. Its extra KO was `held_ume` left at 188.7 s.
- The v1 result for the shifted 10 fps run comes from replaying v1's fusion step on the timer and damage rows of the v2 run.

| Stock icons, `held_ume` left | v1 answered | v1 wrong | v2 answered | v2 wrong |
|---|---:|---:|---:|---:|
| 15 fps | 74.1% | 118 of 2075 | 74.3% | **0 of 2083** |
| 10 fps | 75.7% | 85 of 1411 | 76.4% | **0 of 1424** |

The other nine DEV sides had no wrong icon answer before or after. **DEV is not an unseen test:** the fix was designed while looking at these clips.

About 1,900 artificial cutaways per rate were also inserted into the DEV rows. The new cut evidence invented no KO. An older weakness remains, unchanged from v1: a cutaway of about 2 s while a side is at 2% or less can still produce a false KO, because the number returning low looks like a respawn.

## Held-out clips

| Clip | Class | Source | Length | Picture |
|---|---|---|---:|---|
| `held2_a` | VGBootCamp major, full frame | Supernova 2026 grand finals, YouTube `pncEm1PfAJU`, 0–122 s | 122 s | 720p60; cuts to a player camera 1.6 s after the final KO |
| `held2_b` | Other organiser and region (UK), full frame | Team Regen, New Era 3, YouTube `Sr3xql7NiJI`, 42–240 s | 198 s | 720p60; white name plates; shrinks to a break scene 3.6 s after the final KO |
| `held2_c` | Shrunk inside an overlay | Lan Mob, Smash Quarantine, YouTube `8J62ZDCj2HE`, 0–182 s | 182 s | 720p60; side panels and a drawn border; game at 92% scale |

- None of the seven earlier broadcasts was used. The game is the first complete one in each video. The candidate order for `held2_a` and `held2_b` was written down before the freeze, and the first candidate was used both times.
- `held2_c` was not on the original list. Five of the six listed overlay candidates turned out to be full frame, so more were searched for after the freeze. Two others were rejected by eye because graphics cover the HUD: `Gd_pBOcya34` (a scoreboard over the timer's minute digit) and `SSFh7DBOXuo` (a camera border through a stock icon). So this clip tests an overlay with a **clear HUD**. Overlays that cover part of the HUD are not tested.
- `held2_b` was downloaded three times, because the first two sections stopped before the game ended. No reader had been run on it.

## How it was scored

- **15 fps** uses the benchmark sampler. **10 fps** uses the `build-dataset` sampler. Both are causal and hold one frame at a time.
- **Timer:** 84 hand labels, one every 5 s, define an evenly running clock. Every sampled picture between the first and last label is scored.
- **Damage:** 159 hand labels, one every 5 s per side, each valid for 0.25 s. The honest sample size is the number of labels, not pictures. Only one label is a blank.
- **KOs:** the label is the first frame where the damage number is gone, read from single frames 17 ms apart.
- **Left out before scoring:** 15 damage labels whose number was changing within the 0.25 s (5, 4, and 6 per clip). This removes hard moments and flatters damage coverage.
- **Extra KOs** are counted over the whole clip, including the pictures before and after the game.

## Held-out results

### Localization (`held2_c`)

`localize_video` with default options returned `crop`, box **40.96, 0.1, 1181.7, 664.7**, with 34 of 40 frames agreeing. The two full-frame clips were given the full frame and were not localized.

| Edge | Localized | Visible opening, measured by hand first | Difference |
|---|---:|---:|---:|
| Left | 41.0 | 55.8 | 14.8 px |
| Right | 1222.7 | 1217.0 | 5.7 px |
| Top | 0.1 | 4.8 | 4.7 px |
| Bottom | 664.8 | 658.6 | 6.2 px |

The localized box is larger on every side because the overlay covers the outer edge of the game, so the opening is not the true game edge. A check made after scoring supports this. With the localized box applied, the `0` on each damage display and the timer's minute digit, which the localizer never uses, sit within **0.2 px** of where they are in full-frame `held2_b`.

### Timer

| Clip | Rate | Pictures | Coverage | Exact on answered | Off at a change | Wrong |
|---|---|---:|---:|---:|---:|---:|
| `held2_a` | 15 | 1425 | 100.0% | 100.0% | 0 | 0 |
| `held2_b` | 15 | 2475 | 99.5% | 99.7% | 8 | 0 |
| `held2_c` | 15 | 2175 | 100.0% | 99.0% | 22 | 0 |
| `held2_a` | 10 | 950 | 100.0% | 100.0% | 0 | 0 |
| `held2_b` | 10 | 1650 | 99.5% | 99.5% | 8 | 0 |
| `held2_c` | 10 | 1450 | 100.0% | 98.5% | 22 | 0 |

"Off at a change" is one second off right at a change of the whole second, where labels good to about 10 ms cannot decide. Every unanswered picture is in one full-screen zoom on `held2_b` at 174.2–175.0 s.

### Damage

| Clip | Range | 15 fps pictures | Coverage | Wrong | 10 fps pictures | Coverage | Wrong |
|---|---|---:|---:|---:|---:|---:|---:|
| `held2_a` | all | 140 | 99.3% | 0 | 70 | 98.6% | 0 |
| | <100% | 108 | 100.0% | 0 | 54 | 100.0% | 0 |
| | >=100% | 32 | 96.9% | 0 | 16 | 93.8% | 0 |
| `held2_b` | all | 264 | 98.1% | 0 | 132 | 97.0% | 0 |
| | <100% | 248 | 99.6% | 0 | 124 | 99.2% | 0 |
| | >=100% | 16 | 75.0% | 0 | 8 | 62.5% | 0 |
| `held2_c` | all | 228 | 99.1% | 0 | 114 | 99.1% | 0 |
| | <100% | 220 | 99.1% | 0 | 110 | 99.1% | 0 |
| | >=100% | 8 | 100.0% | 0 | 4 | 100.0% | 0 |
| **All** | | **632** | **98.7%** | **0** | **316** | **98.1%** | **0** |

Every answer at a label is exact. The one blank label was read as blank, with no false number.

**The labels miss two wrong reads.** Within a game, damage should only go down after a KO. Checking that over each whole game found:

| Clip | Side | Rate | Time | Read | True | Lasted |
|---|---|---|---:|---:|---:|---|
| `held2_b` | left (winner) | 15 and 10 fps | 176.0 | 0 | 10 | one picture |
| `held2_c` | left (winner) | 15 fps | 164.0 | 6 | 56 | one picture |

Both come 0.3 s after the final KO, while the yellow burst over the winner's number still covers its first digit. This check cannot find wrong numbers that are too high or stay level.

### Stock icons

| Clip | Side | 15 fps answered | Wrong | 10 fps answered | Wrong |
|---|---|---:|---:|---:|---:|
| `held2_a` | left / right | 98.0% / 93.7% | 0 / 0 | 98.5% / 94.7% | 0 / 0 |
| `held2_b` | left / right | 95.6% / 98.0% | 0 / 0 | 97.7% / 97.9% | 0 / 0 |
| `held2_c` | left / right | 98.9% / 98.3% | 0 / 0 | 98.8% / 98.7% | 0 / 0 |

Counted from each side's first answer to the end of the game. The true count comes from the KO labels, and either count is accepted within 0.15 s of a KO. A new count is reported 0.2 to 0.4 s after an ordinary KO and 0.5 to 0.9 s after the last one; before that the reader says `contradicted` or `unknown`. No icon here was as faint as the one on `held_ume`.

### KOs

| Clip | Rate | Tolerance | Found | Extra | Missed | Precision | Recall | F1 | Median error |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `held2_a` | 15 | 0.5, 1, 5 s | 3 | 0 | 0 | 1.00 | 1.00 | 1.00 | 0.030 s |
| `held2_b` | 15 | 0.5, 1, 5 s | 4 | 0 | 0 | 1.00 | 1.00 | 1.00 | 0.015 s |
| `held2_c` | 15 | 0.5, 1, 5 s | 5 | 0 | 0 | 1.00 | 1.00 | 1.00 | 0.030 s |
| **All** | **15** | **0.5, 1, 5 s** | **12** | **0** | **0** | **1.00** | **1.00** | **1.00** | |
| `held2_a` | 10 | 0.5, 1, 5 s | 3 | 0 | 0 | 1.00 | 1.00 | 1.00 | 0.050 s |
| `held2_b` | 10 | 0.5 s | 3 | 1 | 1 | 0.75 | 0.75 | 0.75 | 0.050 s |
| `held2_b` | 10 | 1, 5 s | 4 | 0 | 0 | 1.00 | 1.00 | 1.00 | 0.065 s |
| `held2_c` | 10 | 0.5, 1, 5 s | 5 | 1 | 0 | 0.83 | 1.00 | 0.91 | 0.070 s |
| **All** | **10** | **0.5 s** | **11** | **2** | **1** | **0.85** | **0.92** | **0.88** | |
| **All** | **10** | **1, 5 s** | **12** | **1** | **0** | **0.92** | **1.00** | **0.96** | |

The scorer's "wrong side" count is 0 everywhere. It only counts a KO reported on the wrong side **instead of** the right one. The extra KO on `held2_c` was given to the wrong player in addition to the correct one.

Every KO, with detection times in seconds:

| Clip | Side | Stocks | Label | 15 fps detected (decided) | Evidence | 10 fps detected (decided) | Evidence |
|---|---|---|---:|---|---|---|---|
| `held2_a` | right | 3→2 | 52.95 | 52.93 (53.20) | blank, icon | 53.0 (53.2) | blank, icon |
| `held2_a` | right | 2→1 | 98.03 | 98.00 (98.20) | blank, icon | 98.0 (98.3) | blank, icon |
| `held2_a` | right | 1→0 | 108.03 | 108.00 (108.53) | blank, icon | 107.9 (108.5) | blank, icon |
| `held2_b` | right | 3→2 | 72.42 | 72.47 (72.67) | blank, icon | 72.5 (72.7) | blank, icon |
| `held2_b` | right | 2→1 | 96.55 | 96.53 (96.73) | blank, icon | 96.6 (96.8) | blank, icon |
| **`held2_b`** | **left** | **3→2** | **165.47** | 165.47 (165.67) | blank, icon | **164.8 (165.7), 0.67 s early** | blank, icon |
| `held2_b` | right | 1→0 | 175.68 | 175.67 (176.20) | blank, icon | 175.7 (176.2) | blank, icon |
| `held2_c` | right | 3→2 | 61.30 | 61.33 (61.73) | blank, splash | 61.3 (61.6) | blank, icon |
| **`held2_c`** | **left** | **none** | **no KO** | none | | **61.4 (61.6), extra** | blank, splash |
| `held2_c` | left | 3→2 | 72.23 | 72.20 (72.47) | blank, icon | 72.3 (72.5) | blank, splash |
| `held2_c` | left | 2→1 | 117.52 | 117.53 (117.73) | blank, icon | 117.5 (117.7) | blank, icon |
| `held2_c` | right | 2→1 | 131.17 | 131.13 (131.40) | blank, icon | 131.1 (131.4) | blank, icon |
| `held2_c` | right | 1→0 | 163.73 | 163.73 (164.33) | blank, banner | 163.8 (164.4) | blank, banner |

Apart from the marked one, the earliest detection is 0.13 s before its label (`held2_a` final KO at 10 fps). The last hit was still shaking the number there.

### v1 code on the same clips (run after scoring, for comparison only)

| Rate | v1 found / extra / missed at 0.5 s | v2 found / extra / missed at 0.5 s |
|---|---|---|
| 15 fps | 12 / 0 / 0 | 12 / 0 / 0 |
| 10 fps | 11 / 2 / 1 | 11 / 2 / 1 |

Both versions make the same two mistakes at 10 fps, so the v2 changes did not cause them. The one visible difference in timing is the `held2_b` final KO, which v1 dates about 0.2 s early and v2 dates to within 0.02 s.

## Failure analysis

1. **False KO on the survivor (`held2_c`, 10 fps, 61.4 s).** When a KO happens, the game throws a yellow burst over the **survivor's** damage number.
   - For three pictures (61.4–61.6 s) the survivor's number could not be read, which looked like a second blank.
   - The `3 - 2` splash does not say which side lost the stock, so it confirmed both blanks.
   - At 15 fps the same candidate opened, but it was rejected because the number was read again before the splash could confirm it.
   - Candidate fixes: let one splash confirm only one side, prefer the side whose icon dropped, or treat a yellow burst as `unknown` instead of blank.
2. **KO dated too early (`held2_b`, 10 fps, 165.47 s).** Hits took the number from 112% to 117% to 136% within 0.7 s of the KO, so it kept shaking and glowing. At 15 fps the reader caught 117 and 136 between hits. At 10 fps it caught neither, so the KO was dated to the start of the shaking. The icon dropped at the right time (165.5 s). Candidate fix: when the icon drop comes much later than the first blank hint, date the KO by the icon.
3. **Wrong number under the burst.** The same yellow burst hides the first digit of the winner's number, so 56 is read as 6 and 10 as 0 for one picture. Candidate fix: require two equal pictures before accepting a lower number.
4. **Full-screen zoom** on `held2_b` hides the HUD for about 0.8 s. The timer correctly gives no answer.

These clips have now been looked at and count as DEV from here on. Any fix needs new unseen clips.

## Limits

- Three games, twelve KOs, three final KOs. All are 1v1 with three stocks, 720p60. One overlay layout.
- No held-out broadcast cut away early, so the final-stock fix has no held-out evidence for or against it.
- 10 fps results depend on which pictures are sampled. Each rate was run once, so the two mistakes at 10 fps are a sign of fragility, not a measured rate.
- One labeller, with no second check.
- Peak memory was 166 MB per process, and at most 0.86 GB for all six runs at once (sum of their peaks).

## Reproduce

The frozen readers can be checked against these hashes, computed by `tournament_bench._hashes`:

| Frozen item | sha256 |
|---|---|
| reader code | `00687225c266b81e5e33237e50e6d9f0fe49cd2f047ce0a37b5bdbf9bf87f7e3` |
| `timer_clean_v1.npz` (unchanged from v1) | `97e1f829a378b7872f07f9391b76346c40df21c1742371f7baf7dfda060f38c9` |
| `damage_clean_v1.npz` (unchanged from v1) | `e1bdbf993bf12db6534fd2a0f828d2dbd8670d903e5ca97a2252e8b89b1b1e7c` |

`tournament_bench score` covers the full-frame clips at 15 fps. It has no option for 10 fps or for a localized box, so those runs used a small private script that calls the same `score_clip` with the `build-dataset` sampler and the geometry from `localize_video`.
