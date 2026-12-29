<img src="assets/icon.svg" width="64" height="64" alt="">

# NeutralLens (`neutral-lens`)

**Watch the match. See who won neutral and why.**

A standalone, MIT-licensed, video-only observation, fighter-tracking, and grounded coaching pipeline for **Super Smash Bros. Ultimate**.

Given ordinary gameplay video—either **clean direct-capture / tournament VODs** (full-frame, shrunk inside arbitrary stream overlays, or stretched up to ±2.5%) or **perspective-normalized Switch webcam footage**—`NeutralLens` extracts structured, causal, timestamped observations (match clock, damage percentages, stock counts, stock-loss events, BO3/BO5 game boundaries, fighter/stage tracks, ledge departures, and citation-backed coaching briefs) without touching game internals at inference time.

## Verified Real-Footage Performance

- **Frozen unseen tournament benchmark v2** ([docs/BENCHMARK-TOURNAMENT-V2.md](docs/BENCHMARK-TOURNAMENT-V2.md) — 3 unseen broadcasts including a shrunk stream overlay, frozen models calibrated on separate DEV broadcasts, hand-labeled before scoring):
  - **Stock losses (`±0.5 s` at 15 fps):** **12 / 12 found, 0 false positives, 0 wrong sides** (`F1 = 1.00`).
  - **Damage %:** **98.7% coverage, 0 wrong** on labeled frames.
  - **Match timer:** **99.5%+ coverage, 0 wrong** across all 3 broadcasts.
  - **Stock icons:** **0 wrong** icon answers.
  - **Automatic overlay localization (`neutral-lens localize`):** `0` wrong boxes across 23 real clips from 15 broadcasts; lands within **`0.2–0.4 px`** on shrunk overlays and **`<= 1 px`** on ±2.5% stretched HUDs; returns `unknown` on doubles, 4-player, menus, and split-screen ([docs/LOCALIZATION.md](docs/LOCALIZATION.md)).
- **Switch webcam ground-truth validation** (vs. exact Switch `.mgc` telemetry — [docs/BENCHMARK-WEBCAM-V1.md](docs/BENCHMARK-WEBCAM-V1.md), [docs/BENCHMARK-WEBCAM-V2-AND-M3-TRUTH.md](docs/BENCHMARK-WEBCAM-V2-AND-M3-TRUTH.md), [docs/AUDIT-PAIR-253-DEV.md](docs/AUDIT-PAIR-253-DEV.md)):
  - **13 / 13 KOs** pass the `±0.5 s` gate across dev and unseen clips (`+0.06` to `+0.13 s` lag).
  - Unseen webcam timer (`card-000249`): **97.2% coverage, 0 wrong**.
- **Grounded coaching & dataset scale** ([docs/DATASET-V1.md](docs/DATASET-V1.md), [docs/M4-COACHING-V1.md](docs/M4-COACHING-V1.md)):
  - Resumable streaming ingestion (~150 MB peak RAM) segments BO3/BO5 sets, filters instant replays, and cites every KO, unanswered damage run (`>=30%`), and comeback by on-screen match clock (`G1 6:24 [video 2:47.4, 3:00.2]`).
- **M3 fighter tracking & ledge departures (active research)** ([docs/M3-TRACKING-DESIGN.md](docs/M3-TRACKING-DESIGN.md), [docs/M3-LEARNED-PIPELINE.md](docs/M3-LEARNED-PIPELINE.md)):
  - 100% MIT/BSD-compatible decoupled `MobileNetV3-Small` CenterNet → ONNX → `cv2.dnn` hybrid tracker (~23 ms/frame on CPU, zero AGPL dependencies).

## Design Principles

1. **Strict inference/telemetry separation.** Readers under `src/smash_vl/readers/` take **video only** and never import evaluation, Switch telemetry, or PyTorch modules (enforced by automated AST tests).
2. **Dual-source by default.** Every reader operates on a canonical 16:9 game plane (`1280×720`) via `smash_vl.geometry`:
   - `full` (default): clean 16:9 direct capture (auto-scales 720p/1080p)
   - `--crop x,y,w,h` (or automatic `neutral-lens localize`): gameplay sub-rectangle inside a tournament overlay
   - `--corners corners.txt`: 4-point perspective warp for oblique Switch webcam footage
3. **Explicit uncertainty and causality.** Every observation emits `(frame, picture_id, t, seen_since, decided_t, screen_side, field, value, confidence, status, why, model_version)` with first-class `blank` vs. `unknown` states and duplicate-frame immunity.
4. **No game assets or private footage in Git.** All 660+ automated tests run on synthetic OpenCV-drawn frames; videos, trained weights, and private datasets live in gitignored `data/`.

## Quickstart

```bash
# Install dependencies (uses uv)
uv sync --extra dev

# Run synthetic test suite
OPENBLAS_NUM_THREADS=1 uv run pytest -q

# Automatically localize a tournament VOD (full-frame vs shrunk/stretched overlay)
uv run neutral-lens localize data/tournament.mp4

# Build a resumable, segmented multi-game tournament dataset from a manifest
OPENBLAS_NUM_THREADS=1 uv run neutral-lens build-dataset \
  data/manifest.json data/dataset_out \
  --timer-model data/models/timer_clean_v1.npz \
  --damage-model data/models/damage_clean_v1.npz \
  --target-fps 15

# Generate a citation-backed coaching brief (or ask a specific question)
uv run neutral-lens coach data/dataset_out/vods/set_001
uv run neutral-lens coach data/dataset_out/vods/set_001 --ask "What were the biggest runs?"

# Export and serve a live auto-saving human review sheet for ledge or KO clips
uv run python -m smash_vl.eval.review_clips \
  --video data/match.mp4 --events data/events.jsonl --observations data/rows.jsonl \
  --out data/review/match --serve --port 8787
```

*(The legacy `smash-vl` CLI alias remains available alongside `neutral-lens`; Python package imports remain under `smash_vl`.)*

## Documentation & Layout

- [docs/RESEARCH-PLAN.md](docs/RESEARCH-PLAN.md) — Roadmap (M0–M4) and evaluation rules.
- [docs/PRIOR-ART.md](docs/PRIOR-ART.md) — License and architecture audit of existing Smash CV projects.
- [docs/HUD-LAYOUTS.md](docs/HUD-LAYOUTS.md) — Verified 1280×720 1v1 coordinates across 5 broadcasts (`ssbu_1v1_clean_v1`).
- [docs/LOCALIZATION.md](docs/LOCALIZATION.md) — Automatic tournament-overlay HUD localizer and 23-clip evaluation.
- [docs/BENCHMARK-TOURNAMENT-V1.md](docs/BENCHMARK-TOURNAMENT-V1.md) & [docs/BENCHMARK-TOURNAMENT-V2.md](docs/BENCHMARK-TOURNAMENT-V2.md) — Frozen held-out tournament benchmarks.
- [docs/BENCHMARK-WEBCAM-V1.md](docs/BENCHMARK-WEBCAM-V1.md), [docs/BENCHMARK-WEBCAM-V2-AND-M3-TRUTH.md](docs/BENCHMARK-WEBCAM-V2-AND-M3-TRUTH.md) & [docs/AUDIT-PAIR-253-DEV.md](docs/AUDIT-PAIR-253-DEV.md) — Switch webcam geometry, KO lag, and paired telemetry audits.
- [docs/DATASET-V1.md](docs/DATASET-V1.md) & [docs/M4-COACHING-V1.md](docs/M4-COACHING-V1.md) — Tournament dataset pipeline and grounded coaching analytics.
- [docs/M3-TRACKING-DESIGN.md](docs/M3-TRACKING-DESIGN.md), [docs/M3-LEARNED-PIPELINE.md](docs/M3-LEARNED-PIPELINE.md) & [docs/PAIRED-INGEST-PILOT.md](docs/PAIRED-INGEST-PILOT.md) — Fighter/stage tracking, MIT/BSD learned detector, and paired-data ingest pilot.
- [docs/CAPTURE-CARD-PREFLIGHT.md](docs/CAPTURE-CARD-PREFLIGHT.md) — Capture-card settings, go/no-go gates, and the telemetry-to-pixel staging audit.
- [docs/RENDER-PREFLIGHT.md](docs/RENDER-PREFLIGHT.md) — The same gates on five human matches as recompiled renders. Kept apart from HDMI validation.
- `src/smash_vl/readers/` — Causal video-only `localize`, `timer`, `damage`, `stocks`, `stock_loss`, `tracking`, `ledge`, and `learned_tracking` readers.
- `src/smash_vl/dataset/` — Multi-game BO3/BO5 segmenter (`segment.py`) and resumable streaming dataset builder (`builder.py`).
- `src/smash_vl/coach/` — Citation-backed coaching analytics (`analytics.py`) and Markdown/JSON report formatters (`report.py`).
- `src/smash_vl/m3/` — Decoupled pseudo-label exporter (`pseudo_label.py`), PyTorch/ONNX CenterNet trainer (`train_detector.py`), and M3 eval harness (`eval_m3.py`).
- `src/smash_vl/eval/` — Truth loaders, timer/damage/KO metrics, live HTTP review sheets (`review_clips.py`), event/non-event audit sampler (`audit_sampler.py`), and paired telemetry ingest (`paired_ingest.py`).
