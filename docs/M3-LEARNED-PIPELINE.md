# M3 v3: a Learned Fighter and Ledge Detector

*Written 2026-12-27. **No model has been trained yet.** This describes the exporter and the evaluation harness that exist now, what they showed on the three DEV clips, and the plan for training. Yields and speeds are measured. Training settings and gates are proposals.*

## Verdict

- **The strict auto-labels are clean but far too few.** The three DEV clips (about 7 minutes) give 24, 0 and 2 pictures. The clip with none is `dev_ceo`, the stage we most need.
- **The stage is the bottleneck, not the fighters.** Both tags are clearly read in 947, 392 and 1,014 pictures of the same clips, but the stage is mostly unknown there.
- **So auto-labels alone will not fix the hard stages.** M3 v2 cannot label what it cannot see. About 300 to 500 pictures labelled by hand, chosen from stages where v2 fails, are needed for ledges.
- **Hiding the tags teaches where a fighter is, not which one.** Player identity has to come from the last readable tag and from tracking.
- **Speed on `debian` is just enough:** YOLO11n-pose at 640×384 takes 26 to 32 ms with 4 threads and 81 to 91 ms with one.

## 1. What exists now

| File | Role |
|---|---|
| `src/smash_vl/m3/pseudo_label.py` | Exports pictures and labels where M3 v2 is sure, with tag-free close-zoom copies |
| `src/smash_vl/m3/eval_m3.py` | Scores any tracker's rows and ledge events against truth |
| `tests/test_m3_pipeline.py` | Synthetic tests of both |

Nothing here changes M3 v2, and no ML package was added to the project.

### Which pictures are exported

All of these must hold, also in the pictures just before and after:

- both name tags are read (`label` ≥ 0.6, confidence ≥ 0.75). Followed bodies and off-screen bubbles never count;
- the stage is locked with at least one ledge in view. A ledge that is not in view must lie **outside** the picture, and both must have been seen within 2 s. It then gets no label, and nothing visible is left unlabelled;
- each fighter is at least 60 % inside the picture and clear of the HUD;
- no "tag" has been fixed to the stage for 1.5 s. This is meant for scenery such as the blue crystals of `dev_ceo`. It has not been shown to catch them all.

`--both-ledges` demands both ledges in view. That halves the yield: 11, 0 and 1.

| Pictures, by first reason against them | `dev_evo` | `dev_ceo` | `dev_kag` |
|---|---:|---:|---:|
| Seen (30 per second) | 4,381 | 4,031 | 4,567 |
| Stage unknown | 2,288 | 3,502 | 4,368 |
| Stage not sure, or no ledge in view | 989 | 466 | 122 |
| Fighter without a clear tag, or cut off | 805 | 59 | 55 |
| Passed | 299 | 4 | 22 |
| **Kept, at least 0.5 s apart** | **24** | **0** | **2** |

I looked at 13 exported pictures (12 from `dev_evo`, one from `dev_kag`) and their zoomed copies. The labels were on the right fighters and ledges. In one, the fighter was hidden behind the HUD; the HUD rule was added for it. This is a small check on tuned clips, not a measured label accuracy.

**What to expect from the full dataset:** v1 and v2 now hold 95 segments and 4.6 h of gameplay. At the DEV rate that is on the order of 1,000 pictures, nearly all from stages with a plain deck edge. The rate differs too much between three clips for a better estimate.

### Labels

| Class | Box | Point |
|---|---|---|
| `p1_fighter`, `p2_fighter` | 0.125 × 0.144 stage widths, hanging from the point | tip of the tag triangle, just above the head |
| `left_ledge`, `right_ledge` | 0.10 stage widths square, centred on the point | end of the deck's front edge |

The points are the ones M3 v2 reports, so both can be scored against the same truth. The fighter box has a fixed size: it is not a tight outline of the character.

### The close-zoom trick

Each picture also gives a copy with both tags hidden, enlarged 1.2 to 1.8 times. Details that matter:

- **Decoys.** A painted patch could itself come to mean "fighter below". One to four more patches go where no tag is, and all are filled in one of four ways at random.
- **Checked.** The tag detector runs on the result. A copy with a readable tag left is dropped.
- **No half fighters.** Crops that leave 10 to 60 % of a fighter visible are avoided.
- **The HUD keeps its place and size**, as in the game. Its rectangles leave visible seams.
- **Not blurry in training.** At a 640 px input, a 1280 px picture enlarged up to 1.8 times is still scaled down.

**What it cannot do:** invent close-up detail, motion blur, or stages that were never exported. A hand-labelled set of *real* close zooms must confirm that it works.

## 2. Hardware and libraries

`debian`, checked read-only:

| | |
|---|---|
| CPU | Ryzen 5 2600X, 6 cores / 12 threads, AVX2, no AVX-512 |
| Memory | 15 GB, about 9 GB available when checked |
| GPU | GeForce GTX 650 Ti, no NVIDIA driver tools installed: **not usable for training** |
| This project | Python 3.13, NumPy, OpenCV 5.1. No torch, ONNX Runtime or Ultralytics |
| `~/photo-pipeline/.venv` | torch 2.15 (CPU), Ultralytics 8.4.231, ONNX Runtime 1.32, OpenVINO 2026.5. It belongs to another project: do not install into it |

`workstation` has the GPU. **It was not inspected.** Run this there first:

```bash
nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv
df -h ~ ; free -h ; uv --version
```

**Measured inference on `debian`** (YOLO11n-pose, 4 classes, 1 point, 2.65 M parameters; median of 30 runs, network only):

| Input | Threads | OpenCV DNN | ONNX Runtime | OpenVINO |
|---|---:|---:|---:|---:|
| 640×384 | 1 | 91 ms | 86 ms | 81 ms |
| 640×384 | 4 | 32 ms | 31 ms | **26 ms** |
| 960×544 | 1 | 195 ms | 173 ms | 176 ms |
| 960×544 | 4 | 65 ms | 63 ms | 54 ms |

The weights were untrained, which does not affect speed. Decoding the video and M3 v2 itself (about 50 ms per picture) come on top. **30 pictures per second therefore needs 4 threads and leaves no room.** Run the network on every second or third picture and let the tracker fill in between. OpenCV can run the ONNX file, so no new runtime dependency is needed.

## 3. Architecture

```text
picture ─┬─ detector, every 2nd or 3rd picture ─ fighters without a name, ledge corners
         ├─ tag reader of M3 v2 ─ P1 / P2 where a tag is readable
         └─ optical flow of M3 v2 ─ camera motion
                    └─ two-fighter tracker ─ fighter_pos, stage_ledges ─ LedgeDepartureDetector (unchanged)
```

**Detector:** YOLO11n-pose, one point per object, 640×384. YOLOv8n-pose is an equal choice.

**Train with `--merge-fighters` first**, which writes one class `fighter`. With its tag hidden, P1 looks like P2: in a mirror match nothing in the picture tells them apart, and in other matches the network could only learn which character was P1 in our few sets. Identity then comes from tags (49 of 50 right in the hand check of v2), carried through gaps by position, motion and colour. The default four classes are kept as the comparison. Prefer them only if they swap less in crossings without tags.

**Licence.** Ultralytics is AGPL-3.0, and its authors apply that to trained weights too. This repository is MIT. Private experiments are unaffected, but decide before publishing weights or shipping code that imports it. The COCO files let the same data train an Apache-2.0 model such as YOLOX-Nano or RTMPose instead.

## 4. Training recipe

### Step 1: data

| Source | Use | Never |
|---|---|---|
| Tournament sets, dataset v1 and v2 | training, `val` by whole set | the test |
| Hand-labelled pictures from stages where v2 fails | training, `val` | the test |
| Hand-labelled gold set, other sets | the test, once per frozen model | training or tuning |
| Reviewed ledge events (`review_clips`) | scoring events | position labels: they contain none |
| Switch recordings with `m3_truth.csv` | final check of positions and ledge events | training |

1. **Download the sets again.** The dataset builder deleted the videos. 32 sets need about 6 GB.
2. Point a manifest at the files. Set `split` to `train` or `val`, or leave it to be assigned. A `split` with `test`, `held` or `gold` in it stops the export.

```bash
OPENBLAS_NUM_THREADS=1 uv run python -m smash_vl.m3.pseudo_label \
  --manifest data/m3_sources.json --dataset data/tournament_dataset_v1/out \
  --out data/m3_train --merge-fighters
```

`--dataset` limits the export to games and reuses the crop that was found. The export takes about twice the length of the video (measured with four running side by side). It can be interrupted and repeated, but use one process per output folder. A set never changes its split. The same set under two `vod_id`s would leak, and the exporter cannot see that.

3. **Label 300 to 500 pictures by hand** from stages where v2 finds no deck. Use CVAT or Label Studio with the same classes. Fixed box sizes matter less here than exact points.
4. **Decide on a fighters-only set.** Pictures with both tags read but no stage are about 11 times as frequent (288 against 26 at least 0.5 s apart), on every DEV clip. They cannot be used now: the box size comes from the stage, and an unlabelled ledge would be learned as background. Training them needs a separate fighter network, or a loss that ignores the ledge classes.

### Step 2: train, on `workstation`

In an environment of its own, outside this repository:

```bash
uv venv ~/m3-train && source ~/m3-train/bin/activate && uv pip install ultralytics onnx
yolo pose train model=yolo11n-pose.pt data=data/m3_train/dataset.yaml imgsz=640 \
  epochs=150 patience=30 batch=32 fliplr=0 hsv_h=0.005 degrees=0 scale=0.3 close_mosaic=20 seed=0
yolo pose val model=best.pt data=data/m3_train/dataset.yaml split=val     # wide camera, tags on
yolo pose val model=best.pt data=data/m3_train/dataset.yaml split=test    # the same, zoomed, tags off
yolo export model=best.pt format=onnx imgsz=384,640
```

- **`fliplr=0` is required.** YOLO mirrors the picture but does not turn a left ledge into a right one.
- **`hsv_h` stays small**, because red and blue mean something with four classes.
- **`kpt_oks_sigmas: [0.07]`** is written into `dataset.yaml`. Without it this Ultralytics version uses 1.0 for a single point. An error of 15 px then costs 0.2 % of the maximum, and the point is hardly learned. The version you install must know this key.
- `split=test` is only the close-zoom copy of `val`. Its labels are v2's own, so it can compare two models but says nothing about the truth.

**Runs worth comparing**, each scored on the hand-labelled `val` pictures: without close-zoom copies; with copies but `decoys=(0, 0)`; one fighter class against two; with and without the hand-labelled hard stages.

### Step 3: improve

Run the model over new sets. Take pictures where it disagrees with v2 or loses a fighter, correct them by hand, and train again. Do not train on its own unchecked answers.

## 5. Evaluation

```bash
python -m smash_vl.m3.eval_m3 fighters   --truth gold.jsonl --pred rows.jsonl
python -m smash_vl.m3.eval_m3 stage      --truth gold.jsonl --pred rows.jsonl
python -m smash_vl.m3.eval_m3 departures --truth annotations.jsonl --pred events.jsonl
python -m smash_vl.m3.eval_m3 departures --truth m3_truth.csv --seats 0=left,1=right --pred events.jsonl
```

Any tracker works that writes the project's `fighter_pos` and `stage_ledges` rows.

| Metric | Read it like this |
|---|---|
| `coverage` | A frame without a row counts as unanswered |
| `pck_15_all`, `pck_15_answered` | Share within 15 px of all frames, and of answered ones. Compare trackers by `_all` |
| `crossing`, `after_crossing` | Swaps while `abs(x1 - x2) < 80` px, and in the 0.5 s after. A swap often shows only afterwards. Frames where the fighters are within 15 px of each other cannot be judged |
| `close_zoom` | Frames with a **true** stage width of at least 1,100 px. Missing without stage truth |
| `longest_gap_s` | Needs labels on every frame of a stretch |
| `wrong_side` | Right moment, wrong fighter or ledge |
| `accuracy_all`, `accuracy_answered` | With `unknown` counted as wrong, and without it. `always_most_common` is the baseline |

### What each truth can prove

- **Review sheets** show only what a detector found. They give precision; recall stays empty. To get recall, a person watches the whole video, adds missed departures as rows with `clip_valid: true`, and passes `--complete`. Times in these sheets are the detector's own, so no timing error is reported for them.
- **`m3_truth.csv`** has every departure, but no damage column. Outcomes with contact stay unlabelled unless `--damage-status` lists the status codes of a fighter being hit. Those codes are not in our notes: check them in `MarthGPT`. Trumped and tethered departures count as `unknown`.
- **Telemetry positions** are in world units. `world_to_screen` maps them through ledge corners labelled **by hand**. It refuses corners from the stage tracker, which would test the tracker against itself.
- **Exported labels are v2's answers.** Scoring v2 with them would give a perfect result.

### Making the gold set

Pick pictures at random times, not where a tracker succeeds. Save the canonical picture under a name that holds its time:

```python
import random, cv2
from smash_vl.eval.review_clips import grab_frames

vod, video = "gold_01", cv2.VideoCapture("data/gold/gold_01.mp4")
seconds = video.get(cv2.CAP_PROP_FRAME_COUNT) / video.get(cv2.CAP_PROP_FPS)
rng = random.Random(0)
for t in sorted(rng.uniform(0, seconds - 1) for _ in range(100)):
    frame = grab_frames(video, [t])[0]
    if frame is None:
        continue
    at = round(video.get(cv2.CAP_PROP_POS_MSEC))
    cv2.imwrite(f"data/gold/{vod}__t{at:09d}.jpg", cv2.resize(frame, (1280, 720)))
```

This is for full-frame video; warp shrunk overlays with their `ScreenGeometry` first. Label with the four classes in YOLO-pose format, then `read_gold_labels(folder)` gives the truth rows, and `write_jsonl` saves them. Every file must have been checked by a person. For crossings and gaps, also label a few stretches of 5 to 10 s frame by frame.

## 6. Gates before v3 replaces v2

Provisional. Fix them before the gold set is scored, and score a frozen model once.

**Gold set:** at least 8 sets that appear in no training data, 6 stages including the one of `dev_ceo`, 600 random pictures, 150 of them real close zooms, and 20 crossings labelled frame by frame.

| Measure | v2 on DEV clips | Gate for v3 on gold |
|---|---|---|
| Fighter coverage, each side | 26 to 48 % (`dev_evo`, `dev_ceo`) | ≥ 80 % |
| `pck_30_answered` | not measured | ≥ 95 %, and not below v2 on the same pictures |
| `pck_30_all` in close zoom | not measured | ≥ 60 %, and at least twice v2 |
| Swap rate in and after crossings | not measured | ≤ 1 % |
| Stage coverage | 52 % (`dev_evo`), 9 % (`dev_ceo`) | ≥ 85 %, and ≥ 60 % on the worst stage |
| Ledge corner error, in view | not measured in pixels | median ≤ 8 px, p95 ≤ 25 px |
| Ledge events, precision | 7 of 8 (`dev_evo`) | ≥ 0.95 |
| Ledge events, recall within 0.5 s | not measured | ≥ 0.80, with at least 30 true hangs |
| Option agreement, answered | not measured | ≥ 0.90 |
| Speed on `debian`, 4 threads | about 20 pictures/s | ≥ 30 pictures/s for the whole M3 step |

- Score **v2 on the same gold set first**. Its numbers above come from clips it was tuned on.
- Report every number per stage and per set. The worst stage decides.
- A gate that is missed on coverage alone is no reason to lower the confidence bar.
- **Switch:** card 253 (16 holds) and card 250 (1) are development data, and card 249 has none. A final check needs one new paired recording.

## 7. Next steps

1. A person answers `data/review_dev_evo/review.html`. All 8 events in it are still unreviewed.
2. Build the gold set and score M3 v2 on it. Without that, no improvement can be shown.
3. Check the GPU on `workstation`.
4. Download the sets again, export, and hand-label the hard stages.
5. Decide on the fighters-only set, then train the first model.
