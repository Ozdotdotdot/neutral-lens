# Switch Webcam Ground-Truth Study v1 (`.mgc` Telemetry vs. Camera Video)

*Measured 2026-12-27 on `workstation` (read-only, single niced CPU core, zero GPU) against paired Switch `.mgc` telemetry for development clips `card-000250` (dark stage, 74 s) and `card-000253` (bright stage, 213 s). Zero private media or telemetry stored in Git.*

## Headlines

- **KO timing passes the `±0.5 s` gate on 9 / 9 KOs:** worst `t_blank` lag is **`+0.12 s`** and worst `t_icon` lag is **`+0.17 s`** (relative to the fitted video-to-console timer offset). By contrast, respawn `0%` arrives at `+1.12 s` to `+1.46 s`—confirming that KO timestamps must anchor to `t_blank` / `t_icon`, never respawn.
- **Root cause of the ~27 px webcam timer offset solved:** the screen's true top-right corner lies above the camera frame (`raw y ≈ -15.7`), while `corners.txt` placed it at `y = -3`, creating a perspective skew strongest at the top-right timer (`dy = +23..+25 px`) and near-zero at the bottom HUD (`dy = 0..+3 px`). Fitting lines to the four screen edges (`rms 0.07–0.23 px`, agreeing within ~1 raw px across both clips) brings timer `y` (`30–65` vs clean `34–65`) and bottom damage boxes into alignment with `ssbu_1v1_clean_v1`.
- **HUD side ↔ `.mgc` seat flips across matches:** Card `250` has `left = seat 0`, while Card `253` has `left = seat 1`. Always map seats by fighter identity.
- **`.mgc` final-KO gotcha:** `.mgc` ends with the loser at `1` stock and status `0xb5` (dead) without logging the `1 → 0` decrement; truth exporters must add the final KO from `0xb5`.
- **One untouched unseen Switch pair exists for future held-out evaluation:** `fast-221303/raw-full-camera.mkv` + `card-000249.mgc` (25.5 s, bright stage, Little Mac vs. Ganondorf, 4 KOs). Not tuned on.

## 1. Screen Corner & HUD Geometry (`1280×720`)

| Corner | `corners.txt` (raw px) | Edge-fitted (raw px) |
|---|---:|---:|
| Top-left | `(225, 315)` | `(222.4, 316.8)` |
| **Top-right** | **`(792, -3)`** | **`(787.5, -15.7)`** |
| Bottom-left | `(127, 692)` | `(124.7, 692.7)` |
| Bottom-right | `(851, 495)` | `(852.3, 494.0)` |

| HUD Element | `corners.txt` Plane | Edge-Fitted Plane |
|---|---|---|
| Timer `M:SS` digit fill | `x 1099–1190, y 5–41` | `x 1109–1198, y 30–65` |
| Damage left (2 int digits) | `x 342–412, y 610–660` | `x 357–427, y 611–661` |
| Damage right (2 int digits) | `x 839–915, y 608–660` | `x 852–928, y 611–663` |
| Hundreds start | `L ≈ 320, R ≈ 816` | `L ≈ 335, R ≈ 829` |
| `%` anchor left `[x,y,w,h]` | `[424, 640, 18, 19]` | `[440, 641, 17, 19]` |
| `%` anchor right `[x,y,w,h]` | `[926, 639, 20, 20]` | `[938, 641, 18, 19]` |
| Stock icon 1 left (`16×17`) | `[294, 691]`, pitch `17.1` | `[307, 691]`, pitch `17.1` |
| Stock icon 1 right (`16×17`) | `[791, 691]`, pitch `17.75` | `[804, 691]`, pitch `17.9` |

*Note:* Even with edge-fitted corners, stock icons remain ~7–10 px left of `ssbu_1v1_clean_v1` (`317`/`811`) and `%` ~3–8 px left—so webcam layouts remain explicitly versioned apart from clean 16:9 broadcast layouts.

## 2. Verified HUD Side ↔ `.mgc` Seat Mapping

| Card | HUD Left | HUD Right |
|---|---|---|
| `250` | `seat 0` (Little Mac, kind `52`) | `seat 1` (Mii Brawler, kind `72`) |
| `253` | **`seat 1`** (Jigglypuff, kind `12`) | **`seat 0`** (Inkling, kind `65`) |

## 3. Exact KO Timing vs. `.mgc` Ground Truth

Video time = console time + fitted offset (`-4.317 s` for card `250`, `-3.537 s` for card `253`). Webcam cadence is `0.08–0.12 s` per distinct picture (up to `0.16 s`).

| Card, KO | Side | `t_mgc` (console / video s) | `t_blank - t_mgc` | `t_icon - t_mgc` | `t_respawn` (first / settled) | Banner |
|---|---|---|---:|---:|---:|---|
| 250 #1 (`4→3`) | R | `28.039 / 23.722` | `+0.08 s` | `+0.08 s` | `+1.20 / +1.40 s` | `4 - 3` |
| 250 #2 (`3→2`) | R | `39.670 / 35.353` | `+0.09 s` | `+0.17 s` | `+1.17 / +1.45 s` | `4 - 2` |
| 250 #3 (`2→1`) | R | `51.520 / 47.203` | `+0.12 s` | `+0.12 s` | `+1.12 / +1.44 s` | `4 - 1` |
| 250 final † | R | `59.171 / 54.854` | `+0.11 s` | `+0.11 s` | none | `GAME!` |
| 253 #1 (`3→2`) | L | `70.866 / 67.329` | `+0.11 s` | `+0.11 s` | `+1.19 / +1.39 s` | `2 - 3` |
| 253 #2 (`3→2`) | R | `102.199 / 98.662` | `+0.06 s` | `+0.06 s` | `+1.14 / +1.34 s` | `2 - 2` |
| 253 #3 (`2→1`) | L | `137.199 / 133.662` | `+0.06 s` | `+0.06 s` | `+1.14 / +1.46 s` | `1 - 2` |
| 253 #4 (`2→1`) | R | `154.282 / 150.745` | `+0.06 s` | `+0.06 s` | `+1.18 / +1.38 s` | `1 - 1` |
| 253 final † | L | `196.067 / 192.530` | `+0.07 s` | `+0.07 s` | none | `GAME!` |

† Final KO inferred from `.mgc` end state (`stocks == 1`, status `0xb5` dead).

**Banner & false-blank timings:**
- Central `N - M` splash visible on **7 / 7 non-final KOs** (`+0.14–0.31 s` on bright 253; `+0.3–0.7 s` on dark 250; clears around `+1.67–1.85 s`).
- `GAME!` visible on **2 / 2 final KOs** (`+0.39 s` on 253, `+0.55 s` on 250, clears around `+1.55–1.60 s`).
- Hit flashes/scatter create false blanks of `0.2–0.3 s` → requiring sustained blanks `>= 0.5 s` or confirmation by icon/splash cleanly separates real KOs from hit flashes.

## 4. Webcam Legibility (Feasibility Check on Dev Clips)

- **Damage digits (last 2 integer digits, steady = `> 0.5 s` post-hit):**
  - Trained on 253 → tested on 250 (steady): **97.4% (L, 526/540)**, **99.5% (R, 365/367)**.
  - Held-out damage values on 253 (steady): **85% (L)**, **74% (R)** (mostly `0/6/8/9` confusions).
  - Within `0.5 s` of a hit: **26–47%** (expected shake window; tracker holds `unknown`).
  - Dark stage 250 blows out >50% of the digit box on 5% (L) / 11% (R) of frames.
- **Stock icons (self-templated NCC with per-channel color mean removal):**
  - Bright stage `253`: **0.995 AUC (L)** / **0.998 AUC (R)**; 5-frame median count exact **98.9% (L)** / **99.1% (R)**.
  - Dark stage `250` (R): **0.73 AUC**, **72%** count exact (over bright glowing floor, icons invert contrast; false icons remain rare at `0.4%`, so low score must emit `unknown`, never `lost`).
  - **Key implementation lesson:** per-channel color mean removal in NCC is critical so orange-on-orange scenery does not spuriously match.

## 5. Reserved Untouched Unseen Switch Pair

- `replay-ay-20261226/fast-221303/raw-full-camera.mkv` (25.52 s, 256 pictures, bright stage) + `spectator-night-20261226/card-000249.mgc` (32.55 s, 1,933 frames, Little Mac left vs. Ganondorf right, 4 KOs). Reserved untouched for a future frozen unseen Switch test.
