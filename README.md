<img src="assets/icon.svg" width="64" height="64" alt="">

# Smash Visual Language (`smash-visual-language`)

A standalone, video-only observation and coaching pipeline for **Super Smash Bros. Ultimate** (MIT licensed).

Given ordinary gameplay video—either **clean direct-capture / tournament VODs** (full-frame or embedded inside arbitrary stream overlays) or **perspective-normalized Switch webcam footage**—the system extracts structured, causal, timestamped observations (match timer, damage percentages, stocks, stock-loss events, and segmented game boundaries) without touching game internals at inference time.

## Verified Real-Footage Performance (v1)

Evaluated strictly zero-leakage on **2 genuinely unseen tournament broadcasts** (*Umebura SP 13* and *Battle of BC 6*, frozen models calibrated only on separate DEV broadcasts, hand-labeled before scoring — see [docs/BENCHMARK-TOURNAMENT-V1.md](docs/BENCHMARK-TOURNAMENT-V1.md)):

| Unseen Broadcast | Timer (cov / exact / wrong) | Damage % (cov / exact / wrong) | Blank False Reads | KOs (`±0.5 s` found / FP / FN) | Median KO Error |
|---|---|---|---|---|---|
| **Umebura SP 13** (`held_ume`) | `99.6%` / `100.0%` / `0` | `97.3%` / `100.0%` / `0` | `0 / 16` | `4 / 0 / 1` (F1 `0.89`) | `0.026 s` |
| **Battle of BC 6** (`held_bobc`) | `100.0%` / `98.3%` / `0` | `98.4%` / `100.0%` / `0` | `0 / 19` | `5 / 0 / 0` (F1 `1.00`) | `0.019 s` |

- **Automatic overlay HUD localization** (`smash-vl localize`): `0` wrong boxes across 23 real tournament clips from 15 broadcasts; lands within **`0.4 px`** on visible-edge shrunk overlays (scales `0.49–0.98`) and returns `unknown` on doubles, 4-player, menus, and split-screen ([docs/LOCALIZATION.md](docs/LOCALIZATION.md)).
- **Switch webcam ground-truth validation** (vs. exact Switch `.mgc` telemetry on `workstation`): `t_blank` (`+0.06–0.12 s`) and `t_icon` (`+0.06–0.17 s`) pass the `±0.5 s` gate on **9 / 9 KOs** ([docs/BENCHMARK-WEBCAM-V1.md](docs/BENCHMARK-WEBCAM-V1.md)).

## Design Principles

1. **Strict inference/telemetry separation.** Readers under `src/smash_vl/readers/` take **video only** and never import Switch telemetry or ground-truth modules. Private Switch `.mgc` telemetry lives in `MarthGPT` and is exported as plain CSVs for independent scoring only.
2. **Dual-source by default.** Every reader operates on a canonical 16:9 game plane (`1280×720`) via `smash_vl.geometry`:
   - `full` (default): clean 16:9 direct capture (auto-scales 720p/1080p)
   - `--crop x,y,w,h` (or automatic `smash-vl localize`): gameplay sub-rectangle inside a tournament stream overlay
   - `--corners corners.txt`: 4-point perspective warp for oblique Switch webcam footage
3. **Explicit uncertainty and causality.** Every observation emits `(frame, picture_id, t, seen_since, decided_t, screen_side, field, value, confidence, status, why, model_version)` with first-class `blank` vs. `unknown` states and duplicate-frame immunity.
4. **No game assets or private footage in Git.** All 251 automated tests run on synthetic OpenCV-drawn frames; videos, `.npz` models, and extracted datasets live in gitignored `data/`.

## Quickstart

```bash
# Install dependencies (uses uv)
uv sync --extra dev

# Run full synthetic test suite (251 tests)
OPENBLAS_NUM_THREADS=1 uv run pytest -q

# Automatically localize a tournament VOD (full-frame vs shrunk overlay)
uv run smash-vl localize data/tournament.mp4

# Build a resumable, segmented multi-game tournament dataset from a manifest
OPENBLAS_NUM_THREADS=1 uv run smash-vl build-dataset \
  data/manifest.json data/dataset_out \
  --timer-model data/tournament_v1/models/timer_clean_v1.npz \
  --damage-model data/tournament_v1/models/damage_clean_v1.npz \
  --target-fps 10

# Single-video stock-loss report (Markdown or JSON with clip timestamps)
uv run smash-vl detect-kos data/match.mp4 \
  --damage-model data/tournament_v1/models/damage_clean_v1.npz \
  --layout clean-1v1 --out data/kos.jsonl --report data/kos.md
```

## Documentation & Layout

- [docs/RESEARCH-PLAN.md](docs/RESEARCH-PLAN.md) — Roadmap (M0–M4), evaluation rules, and ownership boundary with `MarthGPT`.
- [docs/PRIOR-ART.md](docs/PRIOR-ART.md) — License and architecture audit (`RunItBack`, `ssbucv`, `smashscan`, `SmartCV-SSBU`, `ssbu-coach`, `SSBUFrameAnalyzer`).
- [docs/HUD-LAYOUTS.md](docs/HUD-LAYOUTS.md) — Verified 1280×720 1v1 coordinates across 5 broadcasts (`ssbu_1v1_clean_v1`).
- [docs/LOCALIZATION.md](docs/LOCALIZATION.md) — Automatic tournament-overlay HUD localizer algorithm and 23-clip evaluation.
- [docs/BENCHMARK-TOURNAMENT-V1.md](docs/BENCHMARK-TOURNAMENT-V1.md) — Frozen held-out benchmark on unseen tournament broadcasts.
- [docs/BENCHMARK-WEBCAM-V1.md](docs/BENCHMARK-WEBCAM-V1.md) — Switch webcam geometry, legibility, and KO lag vs. exact `.mgc` telemetry.
- `src/smash_vl/readers/` — Causal video-only `localize`, `timer`, `damage`, `stocks`, and `stock_loss` readers.
- `src/smash_vl/dataset/` — Multi-game BO3/BO5 segmenter (`segment.py`) and resumable streaming dataset builder (`builder.py`).
- `src/smash_vl/eval/` — Source-agnostic truth loaders, timer/damage/KO metrics, and tournament benchmark runner.
