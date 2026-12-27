<img src="assets/icon.svg" width="64" height="64" alt="">

# Smash Visual Language (`smash-visual-language`)

A standalone, video-only observation and coaching pipeline for **Super Smash Bros. Ultimate**.

Given ordinary gameplay video—either **clean direct-capture / tournament VODs** (with arbitrary stream overlays) or **perspective-normalized Switch webcam footage**—the system extracts structured, causal, timestamped observations (match timer, damage percentages, stocks, stock-loss events, and eventually movement/ledge interactions) without touching game internals at inference time.

## Design Principles

1. **Strict inference/telemetry separation.** Readers under `src/smash_vl/readers/` take **video only** and never import Switch telemetry or ground-truth modules. Private Switch `.mgc` telemetry lives in `MarthGPT` and is exported as plain CSVs for independent scoring only.
2. **Dual-source by default.** Every reader operates on a normalized canonical 16:9 game plane (`1280×720`) produced by `smash_vl.geometry`:
   - `full` (default): clean 16:9 direct capture
   - `--crop x,y,w,h`: gameplay sub-rectangle inside a tournament stream overlay
   - `--corners corners.txt`: 4-point perspective warp for oblique Switch webcam footage
3. **Explicit uncertainty and causality.** Every observation emits `(t, seen_since, screen_side, field, value, confidence, status, why, model_version)` with explicit `unknown` (`None`) on unreadable frames—never silently interpolating across cut-ins, flashes, or overexposure.
4. **No game assets or private footage in Git.** All tests use synthetic OpenCV-drawn frames; calibration models, videos, and telemetry CSVs stay in gitignored local directories.

## Quickstart

```bash
# Install dependencies (uses uv)
uv sync --extra dev

# Run synthetic test suite
uv run pytest -q

# Calibrate timer reader on a calibration slice (Switch webcam or clean VOD)
uv run smash-vl calibrate-timer data/timer.npz \
  --corners data/corners.txt \
  --slice data/match.mkv data/truth.csv 0 6:57 90

# Read timer observations from a clean 16:9 VOD (no --corners needed)
uv run smash-vl read-timer data/tournament.mp4 data/timer.npz data/obs.jsonl

# Read from a tournament stream with an overlay game box
uv run smash-vl read-timer data/stream.mp4 data/timer.npz data/obs.jsonl --crop 160,40,1600,900

# Evaluate predictions against independent truth CSV on a held-out window
uv run smash-vl eval-timer data/obs.jsonl data/truth.csv \
  --shows 0 6:57 --fit 0 90 --test 95 214
```

## Project Layout

- `docs/RESEARCH-PLAN.md` — Research plan, milestones, evaluation rules, and ownership boundary with `MarthGPT`.
- `src/smash_vl/schema.py` — Unified observation table and event schemas (`Observation`, `StockLossEvent`).
- `src/smash_vl/geometry.py` — Dual-source screen normalization (`full`, `crop`, `corners`) and video frame iteration.
- `src/smash_vl/readers/timer.py` — Causal match-timer reader (ported from `MarthGPT` `tools/vod/` pilot `a43bc4f`).
- `src/smash_vl/eval/` — Source-agnostic truth CSV loader and evaluation/event-matching metrics.
- `tests/` — Synthetic OpenCV unit and end-to-end tests.
