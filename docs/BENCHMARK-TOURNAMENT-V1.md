# Tournament Broadcast Benchmark v1 (clean 1v1 HUD, two unseen games)

*Measured 2026-12-27 on one CPU thread, no GPU. Readers, limits, and models were frozen in commit `1588a6f` before either held-out video was downloaded. The held-out clips were labelled by hand first, then scored once. Nothing was changed afterwards. No media, labels, models, or player names are in Git.*

## Headlines

- **Stock losses: 9 of 10 found, 0 extra, 0 on the wrong side**, all within 0.06 s of the hand label. With only ten KOs this is a small test: the 95% interval for recall is 55% to 99.7%.
- **The missed KO was a game-ending one.** The broadcast cut to a player camera about 0.15 s after `GAME SET` had finished drawing. The banner detector needs three pictures and got two.
- **Damage: no wrong number** in 635 scored pictures around 180 hand labels, with 97.3% and 98.4% answered. The rest are `unknown` during hit shake.
- **Timer: no wrong second** beyond change boundaries; 99.6% and 100% answered.
- **The stock icon reader is the weakest part.** On one side of one held-out clip it answered in only 73.9% of pictures and said `0` instead of `1` in 118 of them. The fusion step rejected the false loss, so no false KO came out.

## Clips

| Clip | Role | Source | Length | Picture |
|---|---|---|---:|---|
| `dev_evo`, `dev_ceo`, `dev_kag` | DEV | three majors | about 2.5 min each | 720p |
| `held_bobc` | HELD-OUT | Battle of BC 6 grand final, YouTube `xEIESuvQA4g`, 188–492 s | 304 s | 720p, 29.97 fps, dark arena, English |
| `held_ume` | HELD-OUT | Umebura SP 13 grand final, YouTube `wV1OjUYKcyw`, 174–372 s | 198 s | 720p, 60 fps, bright stage, Japanese (`GAME SET`) |

The rule for picking a game was the first complete one in each video. Both held-out clips are full-frame game capture with player cameras in the lower corners. Each is 85 MB, above the 30–70 MB planned.

## How it was scored

- All readers see the same frames, sampled at 15 per second and decoded one at a time. Everything is causal.
- **Timer:** hand labels every 5 s define a clock that runs evenly. Every sampled picture between the first and last label is scored. A read that is one second off right at a change is counted as "off at a change", not as wrong.
- **Damage:** hand labels every 5 s, each valid for 0.25 s, so 3 to 4 pictures per label. These pictures are not independent. The honest sample size is the number of labels: 68 on `held_ume` (4 blank) and 112 on `held_bobc` (5 blank).
- **KOs:** the label is the moment the damage number disappears, found from single frames (17 or 33 ms apart).
- **Labels left out before scoring:** 7 of the 5-second damage labels on `held_ume` and 5 on `held_bobc`, because that side's number was changing or sliding in within the 0.25 s. This removes hard moments, so damage coverage is somewhat flattering. In those windows the reader gave either the correct old number or no number. The labels at 160 s and 190 s on `held_ume` were also left out, because a full-screen zoom hides the HUD there.

DEV numbers are leave-one-clip-out: each clip is scored with models fitted on the other two. The limits were chosen while looking at all three, so DEV is not an unseen test. The final frozen models are fitted on all three DEV clips.

## Results

### Timer

| Clip | Pictures | Coverage | Exact on answered | Off at a change | Wrong |
|---|---:|---:|---:|---:|---:|
| `dev_evo` | 2101 | 100.0% | 99.5% | 10 | 0 |
| `dev_ceo` | 1875 | 99.9% | 100.0% | 0 | 0 |
| `dev_kag` | 2100 | 100.0% | 100.0% | 0 | 0 |
| **`held_ume`** | 2671 | 99.6% | 100.0% | 0 | 0 |
| **`held_bobc`** | 4185 | 100.0% | 98.3% | 70 | 0 |

- All 70 boundary cases on `held_bobc` are the previous second, at most 8 ms after the labelled change. The labels are only good to about 10 ms, so they cannot say which is right.
- All 12 unanswered pictures on `held_ume` fall in the zoom at 160.1–160.8 s that hides the HUD. A second zoom near 190 s comes after the last timer label and is not scored.

### Damage

| Clip | Range | Pictures | Coverage | Exact on answered | Wrong | Reader exact, all | Repeat-last exact, all |
|---|---|---:|---:|---:|---:|---:|---:|
| `dev_evo` | all | 1076 | 93.6% | 99.8% | 2 | 93.4% | 96.2% |
| | <100% | 864 | 93.4% | 99.9% | 1 | 93.3% | 96.4% |
| | >=100% | 212 | 94.3% | 99.5% | 1 | 93.9% | 95.3% |
| `dev_ceo` | all | 816 | 96.0% | 100.0% | 0 | 96.0% | 99.4% |
| | <100% | 676 | 96.0% | 100.0% | 0 | 96.0% | 99.6% |
| | >=100% | 140 | 95.7% | 100.0% | 0 | 95.7% | 98.6% |
| `dev_kag` | all | 920 | 95.0% | 99.5% | 4 | 94.6% | 99.5% |
| | <100% | 550 | 94.0% | 99.2% | 4 | 93.3% | 99.3% |
| | >=100% | 370 | 96.5% | 100.0% | 0 | 96.5% | 99.7% |
| **`held_ume`** | all | 256 | 97.3% | 100.0% | 0 | 97.3% | 95.7% |
| | <100% | 212 | 97.2% | 100.0% | 0 | 97.2% | 95.8% |
| | >=100% | 44 | 97.7% | 100.0% | 0 | 97.7% | 95.5% |
| **`held_bobc`** | all | 379 | 98.4% | 100.0% | 0 | 98.4% | 97.1% |
| | <100% | 287 | 98.6% | 100.0% | 0 | 98.6% | 97.2% |
| | >=100% | 92 | 97.8% | 100.0% | 0 | 97.8% | 96.7% |

"Repeat-last" shows the last number read and never says `unknown`. It beats the reader on DEV because it fills the gaps during hit shake. It is also wrong on every blank picture, which is what KO detection depends on.

| Clip | Blank pictures | False numbers | Said blank | Hint of blank over a number | Confirmed blank over a number |
|---|---:|---:|---:|---:|---:|
| `dev_evo` | 16 | 0 | 15 | 40 | 1 |
| `dev_ceo` | 22 | 0 | 22 | 21 | 0 |
| `dev_kag` | 14 | 0 | 14 | 35 | 0 |
| **`held_ume`** | 16 | 0 | 16 | 2 | 0 |
| **`held_bobc`** | 19 | 0 | 19 | 1 | 0 |

One check needs no labels: over both whole held-out games, the damage read on a side never went down except after a labelled KO. This does not rule out a wrong number that is too high or stays level.

### Stock losses

The results are the same at 0.5, 1.0, and 5.0 s tolerance.

| Clip | Found | Extra | Missed | Precision | Recall | F1 | Median error | Wrong side |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dev_evo` | 4 | 0 | 0 | 1.00 | 1.00 | 1.00 | 0.057 s | 0 |
| `dev_ceo` | 4 | 0 | 0 | 1.00 | 1.00 | 1.00 | 0.064 s | 0 |
| `dev_kag` | 4 | 0 | 0 | 1.00 | 1.00 | 1.00 | 0.057 s | 0 |
| **`held_ume`** | 4 | 0 | **1** | 1.00 | 0.80 | 0.89 | 0.026 s | 0 |
| **`held_bobc`** | 5 | 0 | 0 | 1.00 | 1.00 | 1.00 | 0.019 s | 0 |

Every held-out KO:

| Clip | Side | Stocks | Label | Detected | Decided | Evidence |
|---|---|---|---:|---:|---:|---|
| `held_ume` | left | 3→2 | 25.69 | 25.733 | 25.933 | blank, splash |
| `held_ume` | right | 3→2 | 79.31 | 79.333 | 79.533 | blank, icon |
| `held_ume` | left | 2→1 | 95.78 | 95.800 | 96.000 | blank, icon |
| `held_ume` | right | 2→1 | 141.77 | 141.800 | 142.000 | blank, icon |
| **`held_ume`** | **right** | **1→0** | **191.41** | **missed** | | blank only |
| `held_bobc` | right | 3→2 | 101.22 | 101.201 | 101.401 | blank, icon |
| `held_bobc` | left | 3→2 | 145.86 | 145.879 | 146.079 | blank, icon |
| `held_bobc` | right | 2→1 | 201.92 | 201.935 | 202.135 | blank, icon |
| `held_bobc` | left | 2→1 | 229.08 | 229.096 | 229.296 | blank, icon |
| `held_bobc` | left | 1→0 | 294.11 | 294.161 | 294.895 | blank, banner |

Extra KOs: none, including the camera shots before and after each game.

### Stock icons (not a planned metric, computed from the saved rows)

| Clip | Side | Answered | Wrong |
|---|---|---:|---:|
| DEV, six sides | | 91.5–98.3% | 0 |
| **`held_ume`** | **left** | **73.9%** | **118 of 2075 answers** |
| **`held_ume`** | right | 90.3% | 0 |
| **`held_bobc`** | left / right | 93.9% / 93.6% | 0 |

## Remaining failure modes

1. **Broadcast cuts right after the final KO.** On `held_ume`, damage went blank at 191.41 s, the banner scored 0.90 and 0.92 at 192.00 and 192.07 s, and the picture cut before 192.13 s. One more picture was needed. After the cut both sides look blank, so the lone damage blank was rejected as well. The final KO on `held_bobc` was confirmed by the third and last banner picture before its own cut, so it was just as close to being missed. **Final KOs are fragile on broadcasts that cut early.** Candidate fixes: recognise the banner while it is still white and forming, or treat a cut to a non-game picture after a one-sided blank on the last stock as evidence.
2. **Faint icons over busy scenery.** The last left icon on `held_ume` is small, teal, and faint, and it was read as gone in 118 pictures between 166.9 s and 186.4 s although it was on screen. The loss was rejected because damage kept being read. A real KO during that stretch would have had only the blank and the banner or splash to rely on.
3. **Hit shake.** For a few tenths of a second after a hit, damage is `unknown`. This is deliberate, but the exact moment a new number lands is not reported.
4. **Full-screen zooms** hide the HUD for up to about 0.8 s. All readers correctly give no answer.

Fixing any of these needs new unseen clips: `held_ume` and `held_bobc` have now been looked at and count as DEV from here on.

## What was fixed on DEV before the freeze

- **Damage:** digits are matched on their own fill and dark outline at the real 33 px pitch, instead of on the whole cell with the scenery behind it.
- **Damage blanks:** a hit glow no longer counts as a blank; a blank must last 0.35 s to be confirmed.
- **Stock icons:** matching removes the mean of each colour channel and ignores icon pixels that vary with the background.
- **KO splash and banner:** both are recognised by letter colour and dark rim, not by bright edges, which platforms and KO beams also have. `GO!` no longer looks like `GAME!`.
- **KO time:** a hit glow just before the KO no longer dates it early (0.47 s early on one DEV KO).

## Limits

- Two games, ten KOs, and one HUD layout (1v1, three stocks, full-frame 720p). Nothing here covers scaled or bordered layouts, doubles, or webcam video.
- One person's labels, with no second labeller.
- Peak memory was 123 MB. Scoring took 125 s for 198 s of video and 174 s for 304 s on one thread, so about 1.6 to 1.75 times faster than real time.

## Reproduce

```bash
python -m smash_vl.eval.tournament_bench calibrate --dev DEV --models MODELS
python -m smash_vl.eval.tournament_bench leave-one-out --dev DEV --out OUT
python -m smash_vl.eval.tournament_bench score --clips HELDOUT --models MODELS --out OUT --once
```

`calibrate` writes `frozen.json`. `score` refuses to run if the reader code or a model has changed since.

| Frozen item | sha256 |
|---|---|
| reader code | `80d07e997a84471a638573b203f7b968517abe81e05884642c7987282bfe5fad` |
| `timer_clean_v1.npz` | `97e1f829a378b7872f07f9391b76346c40df21c1742371f7baf7dfda060f38c9` |
| `damage_clean_v1.npz` | `e1bdbf993bf12db6534fd2a0f828d2dbd8670d903e5ca97a2252e8b89b1b1e7c` |
