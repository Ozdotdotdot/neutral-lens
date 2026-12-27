# Prior-Art Audit: SSBU Video-to-Observations

*Audited 2026-12-26 against pinned upstream commits (source review; authors' self-reported metrics noted where cited). No game artwork, templates, or upstream code were copied into this repo.*

## Executive Summary

- **Best primary reference:** [RunItBack](https://github.com/ankitjk/RunItBack) (MIT, active, only repo with a published benchmark).
- **Best overlay/HUD localization idea:** [smashscan](https://github.com/jpnaterer/smashscan) (MIT, Melee) — multi-scale `%` template voting across random frames to estimate `(scale, x, y)`.
- **Best stock-splash trigger idea:** [SmartCV-SSBU](https://github.com/skpeter/SmartCV-SSBU) (MIT) — detecting the central `3 - 2` stock-loss splash to trigger stock-count verification.
- **Ideas only (no license):** [ssbu-coach](https://github.com/cabrt/ssbu-coach) and [SSBUFrameAnalyzer](https://github.com/aoirint/SSBUFrameAnalyzer) have no license file; do not copy code.
- **Key gaps no public repo solves:**
  1. Oblique webcam footage (perspective warp + auto-exposure blowouts + duplicated container frames).
  2. Automatic localization of SSBU gameplay shrunk inside arbitrary tournament stream overlays.
  3. Strictly causal, calibrated stock-loss detection meeting a `±0.5 s` gate (RunItBack evaluates at `±5 s` on its own dev sets with non-causal lookahead).

## License Matrix

| Repo @ Pinned Commit | License | Reuse Policy |
|---|---|---|
| [RunItBack](https://github.com/ankitjk/RunItBack/tree/4d0ffbcacc6dc0f6cb823db5833f8212b9bb50e4) | MIT | Permissible (keep notice; exclude any Nintendo artwork) |
| [ssbucv](https://github.com/crs38c28/ssbucv/tree/c68c47734f2deceb64ed2c955203768adc5d267a) | MIT | Permissible |
| [smashscan](https://github.com/jpnaterer/smashscan/tree/354b4be6b40117d84ad292806341b84f4c905df8) | MIT | Permissible (Melee-targeted) |
| [SmartCV-SSBU](https://github.com/skpeter/SmartCV-SSBU/tree/607f466bb28efc80d9a0647b68da049954892eac) | MIT | Permissible |
| [burst-detector](https://github.com/Tonpeisan/burst-detector) | BSD-3-Clause | Permissible (no-overlay footage only) |
| [ssbu-coach](https://github.com/cabrt/ssbu-coach/tree/3225f9e597790046c5ba641efbdfbd5567cd9ad5) | **None** | **Ideas only — do not copy** |
| [SSBUFrameAnalyzer](https://github.com/aoirint/SSBUFrameAnalyzer/tree/85c7888a2c16f594c6aa5087f74e8ad76b530ca1) | **None** | **Ideas only — do not copy** |
| [Smasheo](https://github.com/JamKelley22/Smasheo), [ssbu-replay-analyzer](https://github.com/emmafaye/ssbu-replay-analyzer) | GPL-3.0 | Avoid copying into a permissive repo |

> **Important:** An MIT license on a repo does **not** grant rights to Nintendo game assets (digit crops, fighter portraits, stock icons). Never commit extracted game assets.

## Key Engineering Findings

### 1. Canonical 1v1 HUD Coordinates at `1280×720`
RunItBack, ssbucv, SmartCV-SSBU, and SSBUFrameAnalyzer agree closely on canonical 1v1 damage and stock-icon locations:

| Field | Left `(x0, y0, x1, y1)` | Right `(x0, y0, x1, y1)` |
|---|---|---|
| Damage % | `(326, 601, 480, 664)` | `(819, 601, 973, 664)` |
| Stock icons (`16 px`, `17 px` pitch) | from `(318, 691)` | from `(813, 691)` |

> **Open verification item (Timer Layout Discrepancy):** The ported `src/smash_vl/layouts/ssbu_timer.json` was derived from Switch webcam corners (`y = 0..55`, digits `y ≈ 2.5..43.5`), whereas spot-checked clean 720p broadcast frames place the timer digits at `y ≈ 37..67` (~29 px lower and ~7–10 px further right). Before running `read-timer` on clean 16:9 tournament VODs, verify timer coordinates across 2+ independent broadcasts and version layouts per source (`ssbu_timer_webcam_v1` vs `ssbu_timer_clean_v1`).

### 2. What Works vs. What Fails in Existing Repos
- **Damage %:**
  - Tight crops + whole-number parsing matter enormously (RunItBack jumped from `72.7%` → `95.8%`, 323/337, on PaddleOCR after tightening crops and dropping decimals; requires `enable_mkldnn=False` on Linux x86).
  - Red channel preserves white/orange/red high-damage digits (`ssbucv`).
  - **Failure modes to design around:** shaking digits on hit, decimals glued onto integers (`41.4` → `414`, `138.5` → `13.8`), unreadable frames silently becoming `0` (`SSBUFrameAnalyzer`), invented/estimated kill percents (`ssbu-coach`), and lookahead smoothing (`RunItBack`).
- **Stock counts & stock losses:**
  - Counting stock icons by brightness fails badly (`1/14` in RunItBack). Better: template-match each player's own stock icon captured at game start (zero external assets required).
  - Inferring KOs solely from `damage > 50% -> drop to <= 2%` misses early KOs / SDs and fires late (at respawn, too late for our `±0.5 s` gate).
  - **Better multi-signal causal design:** combine (1) damage going blank (primary KO timestamp anchor), (2) self-templated stock icon disappearing, (3) central stock-loss splash (`SmartCV-SSBU`), (4) respawn reset to `0%`, and (5) blank damage at `GAME!` for final stock. Require 2 independent signals for `ok`, or 1 sustained signal marked `weak`, recording `decided_t` explicitly when confirmation lags the event timestamp `t`.

### 3. Evaluation Traps Learned from Prior Art
- **Split by whole set and broadcast**, never random frames (RunItBack's scene model dropped from `76.4%` random-frame accuracy to `~48%` on held-out games).
- **Match stock losses by `(screen_side, t)`** and report wrong-side KOs explicitly across `0.5 s`, `1.0 s`, and `5.0 s`.
- **Track distinct pictures (`picture_id`), not container frames**, so duplicated ~10 fps webcam frames inside a 25 fps container cannot self-confirm a tracker.
- **Count failed videos against the total** rather than silently dropping them.
