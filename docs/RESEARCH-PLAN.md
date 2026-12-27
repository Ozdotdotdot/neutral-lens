# Research Plan: Coaching from Ordinary Ultimate Footage

> **Provenance:** Seeded from `Ozdotdotdot/marthgpt` (`docs/VOD-RESEARCH.md` @ `376366e` and `tools/vod/` timer pilot @ `a43bc4f`, Dec 26 2026).
>
> **Ownership boundary with MarthGPT:**
> - **`smash-visual-language` (this repo):** All video-only HUD/state/event readers, dual-source normalization (clean tournament VODs + perspective-warped Switch webcam footage), unified observation schema, prior-art benchmarks, and video-only evaluation harness.
> - **`MarthGPT` (workstation):** Private Switch collector, `.mgc` ground-truth adapter (`truth.py` / `card.py`), and Marth RL training / benchmarks. No Switch private data or game assets live in this repo.

## Goal

The first useful answer is a **timestamped list of stock losses** with a link back to each moment.

Eventually, ask *"What happened the last three times I left the ledge?"* Each answer should:
1. Show the clip,
2. Identify the observed option, and
3. Describe the outcome—with the player able to correct each of those three independently.

## Dual-Source Strategy (Clean Tournament VODs + Switch Webcam)

We develop both video sources in tandem on a shared canonical `1280×720` game coordinate plane:
- **Clean direct-capture / tournament VODs** (`full` or `--crop x,y,w,h` / auto-localized HUD): sharp pixels, 30–60 fps, real competitive sets, arbitrary stream overlays. Requires hand-labeled evaluation windows (every KO + 1 sample every 5s labeled *before* viewing predictions).
- **Switch webcam footage** (`--corners corners.txt`): ~10 real fps, oblique perspective, auto-exposure blowouts on dark stages—lower confidence than direct capture, *but uniquely paired with exact Switch `.mgc` ground-truth telemetry* exported as CSVs. This gives us an automatic answer key for verifying alignment, lag, and zero-leakage generalization.

## Evaluation Rules (Non-Negotiable)

1. **Strict video-only inference:** Readers never read `.mgc` files, telemetry CSVs, or future frames (causal streaming semantics).
2. **Explicit unknown & versioning:** Every row records `(frame, t, seen_since, screen_side, field, value, confidence, status, why, model_version)`. Never silently fill holes when the HUD is occluded, flashed, or overexposed.
3. **No circular or leaked evaluation:**
   - Freeze the reader before scoring an unseen match. Any clip used to tune thresholds, crops, or templates becomes **development data** (note: Switch cards `250` and `253` are already dev data from the timer pilot).
   - Keep whole sets (and re-encodes) together in one split.
   - Report exact agreement on answered samples *alongside* coverage over all eligible samples, plus a naive "repeat last reading" baseline.
   - Match stock-loss events 1-to-1 within `0.5 s` and list every missed or extra KO.
   - Check HUD side against fighter identity—never assume P1/left HUD equals `.mgc` seat 0 (card `253` proved seat order can differ from HUD P1/P2).
4. **Fix HUD localization before adding a language model.** Language generation only summarizes verified structured rows with timestamps once the underlying rows are reliable. Never infer button presses, player intent, or optimal play solely from an animation.

## Milestones

| Milestone | Deliverable | Status & Verification |
|---|---|---|
| **M0** | Standalone repo scaffold + ported causal timer reader supporting `full`, `--crop`, and `--corners` | **Done.** Verified across 251 synthetic tests; zero telemetry imports in `readers/`. |
| **M1** | Verified 1280×720 1v1 layout (`clean-1v1`), auto HUD localization (full + shrunk overlays), and causal Damage % reader | **Done (v1 verified).** `0.4 px` overlay error across 23 clips (`docs/LOCALIZATION.md`); **100.0% exact damage** (`97.3–98.4%` coverage, `0/35` blank false reads, beating repeat-last baseline) on 2 unseen held-out broadcasts (`docs/BENCHMARK-TOURNAMENT-V1.md`). |
| **M2** | Self-templated stock counter, multi-signal Stock-Loss event list (`±0.5 s`), and resumable BO3/BO5 Tournament Dataset Builder | **Done (v1 verified).** **9/10 KOs** (`1.00` precision, `0` wrong-side, `0.019–0.026 s` median error) on unseen broadcasts; **9/9 KOs** pass `±0.5 s` vs. Switch `.mgc` truth (`docs/BENCHMARK-WEBCAM-V1.md`); streaming dataset builder runs in ~144 MB RAM. Remaining edge case: final-stock early broadcast cutaways (2-frame `GAME!`). |
| **M3** | Fighter tracking through crossings/zoom/respawns + ledge-departure events + 2 s outcome window + unseen Switch `card-000249` eval | **Next.** Needs stage/fighter localization and labeled ledge-option test sets. |
| **M4** | Grounded VLM / LLM coaching layer over verified structured event rows | **Planned.** Only summarize verified structured rows once M3 event rows are reliable. |
