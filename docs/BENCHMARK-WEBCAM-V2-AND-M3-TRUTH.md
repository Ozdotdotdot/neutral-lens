# Unseen Switch Webcam Test (`card-000249`) & M3 `.mgc` Telemetry Audit

*Measured 2026-12-27 on `workstation` (read-only, single niced CPU core, zero GPU; `marthgpt` repo unchanged at `19637a8`). All thresholds, layouts, and models were frozen & SHA-256 hashed on dev clips `250` + `253` before scoring `249` once.*

## Headlines

- **Timer generalizes to unseen webcam footage:** **97.2% coverage (175/180), 0 wrong** with `corners.txt` + frozen `timer.npz` (`97.8%`, `0` wrong with edge-fitted corners; `96.8%`, `0` wrong using wall-clock offset alone).
- **KO timing passes `±0.5 s` on 4 / 4 unseen KOs (13 / 13 cumulative across Switch webcam clips):** worst `t_blank` lag is **`+0.13 s`**, worst `t_icon` lag is **`+0.13 s`**.
- **Stock-count absolute threshold fails under sky/foliage brightness shift:** right-side icon ranking AUC is **`0.9995`** (`0%` false icons), yet the frozen fixed threshold (`0.53–0.54`) got the count right on only **67.3% (right)** and **13.9% (left)** because templates learned over dark foliage dropped to median `0.36` over bright sky (`r = -0.67`). Fix requires foreground-masked icon templates, per-clip adaptive thresholds, and treating low scores as `unknown`.
- **M3 ground truth is already rich inside `.mgc`:** 99 existing `.mgc` files contain **980 real human ledge holds** with exact fighter `(x, y)`, facing, `situation`, `CLIFF_*` option statuses, and exact grabbed `(ledge_x, ledge_y)`. However, only **17** of those holds currently have paired camera video (16 in dev clip `253`, 1 in `250`, 0 in `249`), so one new fixed-exposure paired recording is needed for unseen Switch M3 & stock-threshold validation.

---

## Part 1: Frozen Unseen Evaluation on `card-000249` (`fast-221303`)

*Note: `card-000249` (25.52 s, Little Mac left / seat 0 vs. Ganondorf right / seat 1, 4 KOs) is now spent as an unseen test clip. Time offset `-7.60 s` was fitted on the first 6.9 s (wall-clock prediction alone was `-7.55 s`).*

### Timer

| Configuration | Coverage | Exact | Off only at change | Wrong |
|---|---:|---:|---:|---:|
| `corners.txt` + frozen `timer.npz` (after `6.9 s`) | `175/180` (`97.2%`) | `169` | `6` | **`0`** |
| Edge-fitted corners + 250/253 recalibrated (after `6.9 s`) | `176/180` (`97.8%`) | `170` | `6` | **`0`** |
| `corners.txt`, whole clip, wall-clock offset only | `243/251` (`96.8%`) | `238` | `5` | **`0`** |

### Stock Icons (Per-Channel Mean-Removed Color NCC, Template from First `6.9 s`)

| Corners & Side | Present/Absent AUC | Missed Icons | False Icons | Count Exact (1 pic) | Count Exact (med-5) |
|---|---:|---:|---:|---:|---:|
| `corners.txt`, right (Ganondorf) | **`0.9995`** | `21%` | `0%` | `105/156` (`67.3%`) | `69.2%` |
| `corners.txt`, left (Little Mac) | n/a (no loss) | `79%` | n/a | `25/180` (`13.9%`) | `12.8%` |
| Edge-fitted, right | `0.9992` | `25%` | `0%` | `60.3%` | `61.5%` |
| Edge-fitted, left | n/a (no loss) | `79%` | n/a | `13.3%` | `12.2%` |

### KO Timing vs. `.mgc` Ground Truth

| KO (Right / Seat 1) | `t_mgc` (console / video s) | `t_blank - t_mgc` | `t_icon - t_mgc` | `t_respawn` (first / settled) | Banner Readable By |
|---|---|---:|---:|---:|---|
| `4→3` | `15.837 / 8.237` | `+0.12 s` | `+0.04 s` | `+1.16 / +1.44 s` | `4 - 3`, `~+0.12 s` |
| `3→2` | `23.620 / 16.020` | `+0.06 s` | `+0.06 s` | `+1.18 / +1.38 s` | `4 - 2`, `+0.18 s` |
| `2→1` | `27.987 / 20.387` | `+0.09 s` | `+0.09 s` | `+1.21 / +1.49 s` | `4 - 1`, `+0.17 s` |
| Final (`0xb5`) | `32.555 / 24.955` | `+0.13 s` | `+0.13 s` | none | `GAME!`, `+0.45 s` |

*(Before the `3→2` KO, hit scatter caused a brief false blank at `-0.14 s`, reinforcing the need for icon/splash confirmation.)*

---

## Part 2: `.mgc` Spatial & Ledge Telemetry Audit for M3

### Available Ground-Truth Fields

| Quantity | `.mgc` Source | Notes |
|---|---|---|
| Position & facing | `x`, `y`, `lr` (`+1` right, `-1` left) | Direct, every frame, world units |
| Velocity | Finite difference `(dx, dy)` | Not stored directly (`+0x5f0` matches `dx` on 92–100% frames; no clean `dy` word) |
| Ground / Ledge / Air | `situation` (`0` / `1` / `2`) | Direct |
| Fighter state & hits | `status`, `motion`, `hitlag`, `hitstun`, `ledge_grab_count` | Direct |
| Grabbed ledge `(x, y)` | Raw block `0x105/0x205 +0x570` | Valid on all `32,324` hanging frames; retains stale value after release—read only during hold |
| Camera target & eye | Packet camera fields | Present every frame; FOV not yet decoded (world-to-screen projection unverified) |
| Stage geometry | Inferred from grabbed `(ledge_x, ledge_y)` | Matches `stage.json` (`±79.986` Small BF [82 cards], `±80.0` Kalos [4], `±93.776` PS2 [2], `-81.776/+83.224` T&C [1]) |

### Ledge Status Codes & Real Human Hold Counts

- **Hold run:** unbroken `0x75` (`CLIFF_CATCH_MOVE`), `0x76` (`CLIFF_CATCH`), `0x77` (`CLIFF_WAIT`). Do **not** require `CLIFF_WAIT` (~1/3 of holds depart before reaching it).
- **Departure options:** `0x78` `CLIFF_ATTACK`, `0x79` `CLIFF_CLIMB` (normal getup), `0x7A` `CLIFF_ESCAPE` (roll), `0x7B–0x7D` `CLIFF_JUMP1–3`, `0x0E/0x0F` `FALL`/`FALL_AERIAL` (drop), `0x116` `CLIFF_ROBBED` (trumped), `0xF8–0xFD` `AIR_LASSO` (tether, counted separately).
- **Two departure timestamps:** record both option start (`leave:<option>`) and end of ledge state (`option_done:<option>`), since `situation == 1` persists during climb/roll/attack/jump animations.

| Dataset Slice | Holds | Climb | Jump | Roll | Drop | Attack | Hit | Trumped | EOF |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Card `249` (paired video) | `0` | — | — | — | — | — | — | — | — |
| Card `250` (paired video) | `1` | `1` | — | — | — | — | — | — | — |
| Card `253` (paired video) | `16` | `3` | `2` | `2` | `7` | `1` | `1` | — | — |
| All 99 `.mgc` cards | **`980`** | `316` | `243` | `210` | `91` | `74` | `30` | `11` | `5` |

### Privacy-Safe `m3_truth.csv` Export Contract (Stays in `MarthGPT` Private Adapter)
Export strictly these columns:
`frame, video_s, seat, fighter_kind, in_play, x, y, vx, vy, facing, situation, status, hitlag, ledge_x, ledge_y, ledge_event`
(omitting raw memory blocks, console clock, build number, arena entry, pad fields, and wall-clock timestamps).
