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
- **M3 fighter/stage tracking & ledge departures** ([docs/M3-TRACKING-DESIGN.md](docs/M3-TRACKING-DESIGN.md), [docs/M3-LEARNED-PIPELINE.md](docs/M3-LEARNED-PIPELINE.md)):
  - 100% MIT/BSD-compatible decoupled `MobileNetV3-Small` CenterNet → ONNX → `cv2.dnn` hybrid tracker with joint two-fighter `NameFilter`, single-ledge + deck-flow stage persistence, HUD-panel colour polarity auto-calibration, and `P1`/`P2` port-tag reading.
  - On **12 unseen human games across all 5 Big competitive stages** (`Small Battlefield`, `Final Destination`, `Omega`, `Battlefield`, `Pokémon Stadium 2`; `118` truth ledge holds, strictly video-only at inference with one 4 MB ONNX model): **`96.4%` stage lock**, **`82.4%` fighter coverage** (`80.6%` joint, **`0.79%` ID swaps**), and **`102 / 118` (`86.4%`) ledge-departure recall / `91.1%` precision (`F1 = 0.887`, `0.83` FP/game, `1` wrong side, `63.8%` exact option accuracy on answered events)**.
  - **Zero-shot real Nintendo Switch HDMI hardware validation** (`12` real USB-HDMI capture matches, `21.9 min` scored against live `.mgc` telemetry, real player name tags, zero retraining): **`28 / 28` KOs (`100%`, `0` FP)**, **`99.99%` damage precision** (`3` wrong of `36,497`), **`0` wrong timer reads**, and on trained stages **`97.7%` verified stage lock**, **`79.1%` fighter coverage**, **`1.20%` ID swaps**, and **`0.879` ledge F1 (`0.50` FP/game, `0` wrong side, `75.9%` option exact)** (`0.688` F1 zero-shot on unseen stage art).
  - **Universal 60-stage detector (`u60`, production default)**: trained on `7,246` rendered images across **60 distinct stage skins** (`6,112` gold 3D `StageMap` images + `1,134` `Z=0` auto-labeled images across 51 additional symmetric stages) with full `--color-aug` domain randomization (360° hue rotation, saturation/value/grayscale, JPEG/HDMI simulation, off-target cutout). Holds `0.9069` point AP / `0.9226` `pck_30` on the 9-stage held-out COCO test (`+10.0` pts over 5-stage, zero forgetting vs 9-stage), and on a freshly **SHA-256-locked 33-match zero-shot real-HDMI test set** (`159` true ledge holds, zero HDMI training frames) beats `m5` significantly across every aggregate metric: **stage lock `88.5% → 92.6%`**, **accurate corners (`c40`) `66.5% → 79.2%`**, **visible fighter coverage `81.3% → 83.2%`** (`+1.94%`, 95% CI `[+1.10%, +2.70%]`), **ID swaps `0.82% → 0.78%`**, and **ledge F1 `0.655 → 0.724` @ 0.5 s** (`+0.069`, 95% CI `[+0.005, +0.148]`) / **`0.676 → 0.745` @ 1.0 s** — driven by a **`+13.8` F1 jump (`0.500 → 0.638`, 95% CI `[+0.023, +0.286]`)**, **`+24.8` pt `c40` jump (`40.8% → 65.6%`)**, and **`3.25×` fewer FPs (`13 → 4`)** on the 16 unmapped random Omega/Battlefield stage skins ([docs/M3-LEARNED-PIPELINE.md](docs/M3-LEARNED-PIPELINE.md#10-universal-60-stage-detector-u60-with-z0-auto-labeling--color-aug)).
- **Pillar 1 — Citation-backed AI coaching (`src/smash_vl/coach/`)** ([docs/M4-COACHING-V1.md](docs/M4-COACHING-V1.md)):
  - Summarizes stock losses, **neutral openings & punish-game conversion**, unanswered damage runs (`>=30%`), comebacks, ledge habits, **stage-control zone shares, corner/offstage pressure stretches, and spatial stock-loss situations**, citing every claim on the on-screen match clock (`G1 6:24 [video 2:47.4, 3:00.2]`) with explicit low-coverage honesty gates.
  - Emits Markdown, JSON, and standalone zero-JS HTML reports with **3 responsive inline SVG charts** (neutral/punish comparison, stage-control zone shares, and per-game stock/run timelines) plus optional display-only `--left-name` / `--right-name` labels (keeping dataset files anonymized).
  - **4-frame broadcast auto-calibration (`neutral-lens profile-broadcast`)**: localizes gameplay inside arbitrary stream layouts, auto-detects temporally static non-HUD overlays (event logos, scorebugs, player webcams) while protecting HUD/character meters, and exports an auditable JSON `BroadcastProfile` plus a `2×2` coordinate-gridded preview sheet so moving exclusion zones (e.g., scrolling chat panels) can be inspected and verified before running fast deterministic readers (`--broadcast-profile`).
- **Pillar 2 — Video-to-inputs inverse dynamics & closed-loop verifier (`src/smash_vl/m3/`)** ([docs/VIDEO-TO-INPUTS-DESIGN.md](docs/VIDEO-TO-INPUTS-DESIGN.md)):
  - **9-stage `res_conv` temporal inverse-dynamics network** (`1.23M` params, `offline_vod` `+133 ms` lookahead, photometric crop jitter, stick×button coupling, strict unstored-input masking, masked `0 → 1` button press-onset scoring, turnkey `neutral-lens propose-inputs` CLI) paired end-to-end with the **60-stage `u60` tracker** across **18 unseen 9-stage games (`85,988` pure video-only rows, `85.6%` coverage)**: **`83.5%`** covered / **`71.5%`** overall state accuracy (`0.666` macro-F1, `0.830` `ledge_hang` / `0.595` `hitstun` oracle F1, vs `42.6%` prior), **`49.1%`** / **`41.9%`** 9-way stick (`0.351` MAE vs `27.2%` prior), **`35.2%`** / **`30.0%`** top-1 and **`63.8%`** covered / **`54.4%`** overall top-5 whole input (**strictly beating the strong joint prior `52.7%` even with silent frames counted as wrong**), plus **`0.430`** `jump` (`3.7×` prior), **`0.252`** `attack`, **`0.224`** `special`, and **`0.572`** `shield` (`4.0×` prior) PR-AUC (all `24/24` bootstrap 95% CIs strictly positive over the prior 5-stage `conv4` model).
  - Engine-agnostic **closed-loop verifier & retry reconstructor** (`closed_loop_verifier.py` + `cv2`-free `mgpt_backend.py`, `SimulatorBackend` 3-method protocol): cuts trajectory error `25–32×` and lifts jump recovery `3% → 92%` in synthetic platform-fighter benchmarks; on real match footage driving the real `mgpt-core` Rust engine (`17,000` steps/sec on CPU, 25-point analog stick grid + integer-floor HUD tolerance + causal common-mode stage-jump guard + proximity-gated two-fighter edits), cuts pooled two-fighter trajectory error from **`21.30 → 8.76`** world units (`63.4 → 11.1` on extended 160-frame real-hit exchanges, discovering an unproposed real attack hit `+2` frames from ground truth `16` frames before the HUD changed).

## Design Principles

1. **Strict inference/telemetry separation.** Readers under `src/smash_vl/readers/` take **video only** and never import evaluation, Switch telemetry, or PyTorch modules (enforced by automated AST tests).
2. **Dual-source by default.** Every reader operates on a canonical 16:9 game plane (`1280×720`) via `smash_vl.geometry`:
   - `full` (default): clean 16:9 direct capture (auto-scales 720p/1080p)
   - `--crop x,y,w,h` (or automatic `neutral-lens localize`): gameplay sub-rectangle inside a tournament overlay
   - `--corners corners.txt`: 4-point perspective warp for oblique Switch webcam footage
3. **Explicit uncertainty and causality.** Every observation emits `(frame, picture_id, t, seen_since, decided_t, screen_side, field, value, confidence, status, why, model_version)` with first-class `blank` vs. `unknown` states and duplicate-frame immunity.
4. **No game assets or private footage in Git.** All 1,170+ automated tests run on synthetic OpenCV-drawn frames and synthetic physics fixtures; videos, trained weights, stage maps, and private datasets live outside Git.

## Quickstart

```bash
# Install dependencies (uses uv)
uv sync --extra dev

# Run synthetic test suite
OPENBLAS_NUM_THREADS=1 uv run pytest -q

# Calibrate a reusable broadcast profile (auto-detects crop + static logos/webcams + 4-up preview sheet)
OPENBLAS_NUM_THREADS=1 uv run neutral-lens profile-broadcast data/tournament.mp4 \
  --out data/profile.json --preview data/preview_4up.png

# End-to-end single-video Pillar 1 analysis (HUD + KOs + optional M3 tracking & broadcast profile -> Markdown, HTML & JSON)
OPENBLAS_NUM_THREADS=1 uv run neutral-lens analyze data/match.mp4 \
  --m3-model data/models/m3_joint.onnx \
  --timer-model data/models/timer_clean_v1.npz \
  --damage-model data/models/damage_clean_v1.npz \
  --broadcast-profile data/profile.json \
  --left-name "Player A" --right-name "Player B" \
  --out-dir data/match_out

# Automatically localize a tournament VOD (full-frame vs shrunk/stretched overlay)
uv run neutral-lens localize data/tournament.mp4

# Build a resumable, segmented multi-game tournament dataset from a manifest (optional --m3-model)
OPENBLAS_NUM_THREADS=1 uv run neutral-lens build-dataset \
  data/manifest.json data/dataset_out \
  --timer-model data/models/timer_clean_v1.npz \
  --damage-model data/models/damage_clean_v1.npz \
  --m3-model data/models/m3_joint.onnx \
  --target-fps 15

# Generate a citation-backed coaching brief (Markdown, JSON, or standalone HTML) or ask a question
uv run neutral-lens coach data/dataset_out/vods/set_001 --fmt html --out coaching.html
uv run neutral-lens coach data/dataset_out/vods/set_001 --ask "What were the biggest runs?"

# Pillar 2: video-only inverse-dynamics state & controller input proposals -> JSONL
OPENBLAS_NUM_THREADS=1 uv run neutral-lens propose-inputs data/match.mp4 \
  --m3-model data/models/m3_joint.onnx \
  --proposal-model data/models/inverse_dynamics.onnx \
  --broadcast-profile data/profile.json \
  --out data/proposals.jsonl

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
- [docs/VIDEO-TO-INPUTS-DESIGN.md](docs/VIDEO-TO-INPUTS-DESIGN.md) — Pillar 2 inverse-dynamics proposal architecture, masking semantics, and closed-loop verification design.
- `src/smash_vl/readers/` — Causal video-only `localize`, `broadcast_profile`, `timer`, `damage`, `stocks`, `stock_loss`, `tracking`, `ledge`, and `learned_tracking` readers.
- `src/smash_vl/dataset/` — Multi-game BO3/BO5 segmenter (`segment.py`) and resumable streaming dataset builder (`builder.py`).
- `src/smash_vl/coach/` — Citation-backed coaching analytics (`analytics.py`), neutral openings & punish game (`neutral.py`), stage-control & spatial KO attribution (`stage_control.py`), and Markdown/HTML+SVG/JSON formatters (`report.py`).
- `src/smash_vl/m3/` — Decoupled pseudo-label exporter (`pseudo_label.py`), PyTorch/ONNX CenterNet trainer (`train_detector.py`), inverse-dynamics proposals (`inverse_dynamics.py`), closed-loop verifier (`closed_loop_verifier.py`), real-engine adapter (`mgpt_backend.py`), and M3 eval harness (`eval_m3.py`).
- `src/smash_vl/eval/` — Truth loaders, timer/damage/KO metrics, live HTTP review sheets (`review_clips.py`), event/non-event audit sampler (`audit_sampler.py`), paired telemetry ingest (`paired_ingest.py`), 3D `StageMap` camera/builder (`stage_camera.py`, `stage_map_builder.py`), and capture preflight (`capture_preflight.py`).
