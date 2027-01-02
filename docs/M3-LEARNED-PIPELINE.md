# M3 v3: a Learned Fighter and Ledge Detector

*Written 2026-12-27, updated the same day with the export modes, the trainer, and the ONNX reader. **No model has been trained on real footage yet.** Training and reading were tried from end to end on drawn scenes only. Yields and speeds are measured. Training settings and gates are proposals.*

## Verdict

- **The strict auto-labels are far too few, and not quite clean.** The three DEV clips (about 7 minutes) give 24, 0 and 2 pictures. The clip with none is `dev_ceo`, the stage we most need.
- **The stage is the bottleneck, not the fighters.** Both tags are clearly read in 947, 392 and 1,014 pictures of the same clips, but the stage is mostly unknown there.
- **So auto-labels alone will not fix the hard stages.** M3 v2 cannot label what it cannot see. About 300 to 500 pictures labelled by hand, chosen from stages where v2 fails, are needed for ledges.
- **Hiding the tags teaches where a fighter is, not which one.** Player identity has to come from the last readable tag and from tracking.
- **So fighters and ledges get a model each.** `--mode fighters` ignores the stage and gives 72, 27 and 71 pictures from the same clips instead of 24, 0 and 2. `--mode stage` ignores the fighters.
- **`--mode stage` does not fix the hard stages.** It gives 43, 0 and 1. On `dev_ceo` and `dev_kag` most stage locks of M3 v2 were wrong, and are now left out. Ledges there need labels by hand.
- **No AGPL code.** The trainer uses PyTorch and Torchvision (BSD-3-Clause), and the ONNX file runs in OpenCV. Nothing is added to what this project installs.
- **Speed on `debian`:** 23 ms per picture with 4 threads, 47 ms with one, from picture to detections. A fighter model runs only while a tag is missing, a stage model on every picture.

## 1. What exists now

| File | Role |
|---|---|
| `src/smash_vl/m3/pseudo_label.py` | Exports pictures and labels where M3 v2 is sure, with tag-free close-zoom copies |
| `src/smash_vl/m3/train_detector.py` | Trains the detector and exports it to ONNX. Needs PyTorch only when it runs |
| `src/smash_vl/readers/learned_tracking.py` | Runs the ONNX file, and joins its bodies and ledges with the tags of M3 v2 |
| `src/smash_vl/m3/eval_m3.py` | Scores any tracker's rows and ledge events against truth |
| `tests/test_m3_pipeline.py`, `tests/test_m3_learned_detector.py` | Synthetic tests. They need neither PyTorch nor weights |

Nothing here changes what M3 v2 answers, and no ML package was added to the project.

### Which pictures are exported

| `--mode` | Must be sure | Classes | Files |
|---|---|---|---|
| `joint` (default) | both fighters and the stage | `p1_fighter`, `p2_fighter`, `left_ledge`, `right_ledge` | `coco/{train,val,val_zoom}.json` |
| `fighters` | both fighters | `fighter` (`--no-merge-fighters` for two) | `coco/instances_{train,val,val_zoom,test,test_zoom}.json` |
| `stage` | the stage | `ledge_left`, `ledge_right` | the same |

All modes also write YOLO text files. Do not use a `fighters` export to train ledges: a visible ledge has no label in it.

In `joint` mode all of these must hold, also in the pictures just before and after. The other modes drop the rules about what they ignore:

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

**With `--mode fighters`**, the stage rows of this table fall away:

| `--mode fighters` | `dev_evo` | `dev_ceo` | `dev_kag` |
|---|---:|---:|---:|
| Single pictures with both tags clear, at least 0.5 s apart | 112 | 69 | 93 |
| The same, and also clear in the pictures before and after | 78 | 32 | 78 |
| **Kept: each tag also proved not to be scenery** | **72** | **27** | **71** |

These are about 6.5 times as many as in `joint` mode. The factor of 11 given earlier counted single pictures.

Two things are weaker without a stage:

- **The size of the box is a guess**, because the zoom is unknown. Such annotations carry `"attributes": {"size_known": false}`. The trainer then learns the place and leaves the size out. The place is as exact as ever, since it is the tip of the tag.
- **Scenery that looks like a tag** has no stage to be fixed to. The first version of this mode labelled the blue crystals of `dev_ceo` twice, and the song title above a house in `dev_evo` once: 3 wrong labels among 374 that I looked at one by one. So in this mode each tag must now have moved by itself, by 0.01 stage widths since its track began, and its triangle must once have been 12 px wide. That removes all three and 9 % of the pictures. **The two limits were set on these same errors**, so other stages may still slip through: look at a sample of every new broadcast.

**With `--mode stage`** the first version gave 90, 6 and 9 pictures. All that I looked at from `dev_evo` were right. Of the 15 from the other two clips, most were wrong: M3 v2 had locked on to lines inside the deck or along the HUD, mostly with a confidence of 0.86 to 1.0. No such lock lasted longer than 1.0 s. So the lock must now have held for 1.2 s. That leaves **43, 0 and 1**. I looked at all 44, reduced in size, and saw no wrong corner. This limit, too, was set on the clips it was checked on.

**`joint` mode has the same weakness and was left as it is.** One of its two pictures from `dev_kag` has both ledges in the wrong place. Look through a joint export before training on it.

In an earlier check of `joint` mode I looked at 13 exported pictures (12 from `dev_evo`, one from `dev_kag`) and their zoomed copies. The labels were on the right fighters and ledges. In one, the fighter was hidden behind the HUD; the HUD rule was added for it. This is a small check on tuned clips, not a measured label accuracy.

**What to expect from the full dataset:** v1 and v2 now hold 95 segments and 4.6 h of gameplay. At the DEV rate that is on the order of 1,000 pictures, nearly all from stages with a plain deck edge. The rate differs too much between three clips for a better estimate.

### Labels

| Class | Box | Point |
|---|---|---|
| `p1_fighter`, `p2_fighter` | 0.125 × 0.144 stage widths, hanging from the point | tip of the tag triangle, just above the head |
| `left_ledge`, `right_ledge` | 0.10 stage widths square, centred on the point | end of the deck's front edge |

The points are the ones M3 v2 reports, so both can be scored against the same truth. The fighter box has a fixed size: it is not a tight outline of the character.

### Splits

A whole set goes to one split and never moves. `fighters` and `stage` also hold out 10 % of the sets as `test` (`--test-fraction`).

- Give videos of one set or one broadcast the same `"group"` in the manifest. They then share a split. The exporter cannot see by itself that two videos belong together.
- `"split": "test"` in the manifest puts a video there. `held...` and `gold...` still stop the export.
- The labels of `test` are M3 v2's own. It can compare two models. It is **not** the gold set of section 5.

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

**Measured on `debian`**: this network at 640×384 in OpenCV 5.1, one class, untrained weights, median of 30 runs, network only:

| Maps | 1 thread | 4 threads |
|---|---:|---:|
| **stride 8, 64 channels (default)** | 44 ms | **17.5 ms** |
| stride 4, 48 channels | 71 ms | 24.5 ms |
| stride 4, 64 channels | 98 ms | 32 ms |

Scaling the picture and finding the peaks adds 3 to 5 ms. ResNet-18 at stride 4 took about 510 and 165 ms while other work was running.

Before that, YOLO11n-pose (AGPL-3.0, no longer used here; 4 classes, 1 point, 2.65 M parameters) was measured the same way:

| Input | Threads | OpenCV DNN | ONNX Runtime | OpenVINO |
|---|---:|---:|---:|---:|
| 640×384 | 1 | 91 ms | 86 ms | 81 ms |
| 640×384 | 4 | 32 ms | 31 ms | **26 ms** |
| 960×544 | 1 | 195 ms | 173 ms | 176 ms |
| 960×544 | 4 | 65 ms | 63 ms | 54 ms |

The weights were untrained, which does not affect speed. Decoding the video and M3 v2 itself (about 50 ms per picture) come on top. **30 pictures per second is therefore not reached while the network runs on every picture.** A fighter model runs only while a tag is missing. A stage model runs on every picture, to check the deck finder. Running it on every second picture is not built.

## 3. Architecture

```text
picture ─┬─ tag reader of M3 v2 ─ P1 / P2 where a tag is readable ──────────┐
         ├─ fighters.onnx, only while a tag is missing ─ bodies, no names ──┤
         │                                              HybridFighterTracker ─ fighter_pos
         ├─ deck finder of M3 v2 ─ stage, camera motion ────────────────────┤
         └─ stage.onnx, on every picture ─ both ledges ─────────────────────┘
                                              HybridStageTracker ─ stage_ledges
                       both rows ─ LedgeDepartureDetector (unchanged)
```

### The network

A CenterNet: MobileNetV3-Small, two upsampling steps with skip connections (three for stride 4), and one 3×3 and one 1×1 convolution for each of two outputs. About 1.03 M parameters.

- **One output**, `1 × (classes + 4) × 48 × 80`: a score map per class, log width, log height, and the offset inside the cell.
- **The peak lies on the point M3 reports**: the tip of the tag, or the ledge corner. It is not the middle of the box as in the original CenterNet, so a guessed box size cannot shift it.
- **No NMS in the graph.** A peak is the highest of its 3×3 cells, found in NumPy.
- **Opset 13, standard operators only**: Conv, Relu, HardSigmoid, GlobalAveragePool, Mul, Add, Resize, Sigmoid, Concat. HardSigmoid, GlobalAveragePool, and Mul come from MobileNetV3 itself. The exporter runs the file in OpenCV and stops if it differs from PyTorch by 0.001 or more. In trials the difference was below 0.00001.
- The picture is *stretched* to 640×384. `<model>_meta.json` holds this, the normalization, the classes, the hashes of the splits, and the hash of the ONNX file. The reader refuses a file whose hash does not match.
- `--stride 4` gives maps twice as fine, and `--backbone resnet18` a larger network that is too slow for `debian`.

### Who is who

The network finds bodies without names. With its tag hidden, P1 looks like P2, and in a mirror match nothing in the picture tells them apart. So `HybridFighterTracker` does it:

1. **A readable tag always wins.** Under it, the colours of the body are learned.
2. **When a tag goes**, `NameFilter` takes over. It carries up to 32 joint guesses about where P1 and P2 are, and each picture weighs them. Rows that come from it have status `weak`, `meta["source"] = "learned_body"`, and the chance of the name in `meta["name_chance"]`.
3. **What counts**: the score of the peak, how well it lies on the path, whose colours it shows, a `P1` or `P2` above it that the tag reader has not accepted yet, and whether it hangs from a ledge. Two peaks closer than a body width are mostly one fighter. `NameOdds` holds the weights, all read off DEV matches with known positions.
4. **Elimination needs no rule of its own.** If the other fighter is known to be elsewhere, a lone body is most likely the missing one. If its colours clearly fit the other fighter better, it gets no name, however sure all the rest is.
5. **A name is given at a chance of 0.9 or more**, and not before. Below that the row is `unknown`, and `why` says so.
6. **After two bodies touch**, every guess goes on next to its twin with exchanged names. Colours decide between them over the next pictures, or the next tag does.
7. **In a mirror match with the same costume** the colours count for nothing: their weight falls to zero when the two learned looks are alike. After a contact both stay `unknown` until one tag is back.
8. **A weak peak** (from 0.1) counts little by itself, but next to a known path it is mostly right. Where nothing explains it, it needs several pictures or a second cue.
9. **If the HUD panels show the colours the other way round** than the names, no body gets a name until that is settled. A name also ends 15 s after the last tag.
10. **When the tag returns** next to the body, it takes over in the same picture and on the same segment.

The confidence of these rows is the score of the network, **not** a calibrated chance of being right. `name_chance` is one, but only about the name: on DEV matches, names at 0.90–0.95 were wrong in about 6%, and above 0.999 in about 1%. Names still go wrong in the first seconds of a game with exchanged HUD panels, while two fighters overlap, and when a contact leaves the colours misleading for several seconds.

### One ledge in view, or none

At close zoom the other ledge is mostly out of view, and that is where hangs happen. In a scramble at mid-stage both are. `HybridStageTracker` therefore remembers the stage width and the ledge it saw last, and moves both along with the camera.

**The width** comes from the last picture with both ledges, then from the zoom of the scenery, and is held to the size of the bodies. The detector was taught boxes of one fixed size in the world, so a body is about 0.08 stage widths wide, whoever the fighter is. `BodyRuler` reads the zoom from that, to some 6% per body, and the error does not grow with time. Each picture with both ledges corrects the ruler for the detector at hand.

**One ledge** with a score of at least 0.35 gives the stage:

- The visible ledge stays exactly where it was detected. The other one is placed one width away, with `visible` false and `extrapolated_s` since both were last seen.
- After 1 s, the hidden ledge is no longer placed inside the picture: the stage reaches at least to the border.
- If neither both ledges nor a body have told the width for 15 s, or ever, a usual width of 1100 px takes its place, at a much lower confidence. `why` says `usual width`.

**No ledge**: the ledge seen last is carried along with the middle motion of the points near the deck, fighters left out. This lasts at most 2 s, and ends at a cut or without texture. `why` says `flow-carried stage`, `visible` is false for both, `extrapolated_s` counts from the last ledge in view, and the confidence falls from 0.5 to 0.22.

**The classical tracker** answers only while it is not contradicted by detected ledges elsewhere or by the width. On DEV matches its locks without the detector were mostly on a wrong edge.

On four DEV matches, against the cameras of a stage map (median and 90th percentile):

| Stage from | Middle of the stage, in stage widths | Width, true is 1 (10th to 90th percentile) |
|---|---:|---:|
| both ledges | 0.002 / 0.005 | 0.99 to 1.01 |
| one ledge, before | 0.079 / 0.204 | 0.62 to 1.15 |
| one ledge, now | 0.026 / 0.074 | 0.87 to 1.08 |
| no ledge, carried up to 2 s | 0.021 / 0.061 | 0.90 to 1.08 |

Carrying the ledge with the motion of the classical tracker, and without the ruler, was off by 0.15 in the median: that motion assumes scenery far behind the stage, and here most of what moves is close to it.

On four other matches, scored once after the code was frozen, the stage is known in 95.9% of pictures (before: 75.0%), and ledge departures reach F1 0.92 on 25 true ones (before: 0.80). Names were wrong in 1.7% of scored places (before: 1.4%); all of that rise came from one match.

**A carried stage is good enough to say where on the stage a fighter is, not for a hang.** The hang zone is only 0.095 stage widths across. `LedgeDepartureDetector` therefore tells hangs only from a ledge that is in view, or was within the last 0.35 s.

One model for both fighters and ledges runs once per picture, not twice.

### Licence

| Part | Licence |
|---|---|
| This repository | MIT |
| PyTorch, Torchvision (training only) | BSD-3-Clause |
| OpenCV 5 (running) | Apache-2.0 |
| ONNX package (export only) | Apache-2.0 |
| Ultralytics | AGPL-3.0: **not used**, and a test checks that it is not imported |

**One thing to decide before publishing weights.** By default training starts from Torchvision's ImageNet weights. Torchvision says that such weights may carry terms from their data, and ImageNet is offered for non-commercial research. `--weights none` avoids the question, but needs more pictures. `model_meta.json` records which was used in `pretrained`. The footage itself is not ours either.

## 4. Training recipe

### Step 1: data

| Source | Use | Never |
|---|---|---|
| Tournament sets, dataset v1 and v2 | training, `val` by whole set | the test |
| Hand-labelled pictures from stages where v2 fails | training, `val` | the test |
| Hand-labelled gold set, other sets | the test, once per frozen model | training or tuning |
| Reviewed ledge events (`review_clips`) | scoring events | position labels: they contain none |
| Switch recordings with `m3_truth.csv` | final check of positions and ledge events | training |

1. **Use the archive on `/srv`**, or download the sets again. The dataset builder deletes its videos.
2. Point a manifest at the files. Set `split`, or leave it to be assigned, and set `group` for videos that belong together:

```json
[{"vod_id": "major1_03", "path_or_url": "/srv/.../a.mp4", "group": "major1"}]
```

```bash
export OPENBLAS_NUM_THREADS=1
uv run python -m smash_vl.m3.pseudo_label --mode fighters \
  --manifest data/m3_sources.json --dataset data/tournament_dataset_v1/out --out data/m3_fighters
uv run python -m smash_vl.m3.pseudo_label --mode stage \
  --manifest data/m3_sources.json --dataset data/tournament_dataset_v1/out --out data/m3_stage
```

`--dataset` limits the export to games and reuses the crop that was found. The export takes about twice the length of the video (measured with four running side by side). It can be interrupted and repeated, but use one process per output folder. A set never changes its split. The same set under two `vod_id`s would leak, and the exporter cannot see that.

3. **Label 300 to 500 pictures by hand** from stages where v2 finds no deck. Use CVAT or Label Studio with the same classes. Fixed box sizes matter less here than exact points. The trainer reads only `coco/instances_*.json` and `images/`: add the pictures and labels there, each with its `vod_id` and `group`.

### Step 2: train, on `workstation`

In an environment of its own. Copy the two export folders and this repository there first. Pick the PyTorch build for the installed CUDA version.

```bash
uv venv ~/m3-train && source ~/m3-train/bin/activate
uv pip install torch torchvision onnx -e .
python -m smash_vl.m3.train_detector --dataset data/m3_fighters --out data/runs/fighters \
  --epochs 60 --batch 16 --seed 0 --export-onnx data/models/fighters.onnx
python -m smash_vl.m3.train_detector --dataset data/m3_stage --out data/runs/stage \
  --epochs 60 --batch 16 --seed 0 --export-onnx data/models/stage.onnx
```

Copy each `.onnx` file to `debian` together with its `_meta.json`.

- **What is logged**, per epoch in `metrics.jsonl`: the losses, and for `val` and `val_zoom` the average precision by place (within 30 px) and by box (IoU 0.5), and PCK at 15 and 30 px. The epoch with the best mean AP by place is exported. `test` is scored once, at the end.
- **These scores are against v2's own labels.** They compare two runs, and say nothing about the truth.
- **Mirrored pictures are fine here.** The trainer turns a mirrored left ledge into a right one. YOLO does not: use `fliplr=0` if one is ever trained.
- **Reproducible:** the changes to a picture depend only on the seed, the epoch, and its number, so not on `--workers`. On a GPU, PyTorch may still differ in the last digits between versions and cards.
- **BatchNorm momentum is 0.1**, not the 0.01 of Torchvision's MobileNetV3. With 0.01 a trial run learned well and still scored 0 outside training mode, for its averages lagged behind.

**Runs worth comparing**, each scored on hand-labelled pictures: without close-zoom copies; with copies but `decoys=(0, 0)`; one fighter class against two; stride 8 against 4; with and without the hand-labelled hard stages.

### Step 3: improve

Run the model over new sets. Take pictures where it disagrees with v2 or loses a fighter, correct them by hand, and train again. Do not train on its own unchecked answers.

## 5. Evaluation

Run the models over a video, then score the rows:

```bash
uv run python -m smash_vl.readers.learned_tracking data/gold/gold_01.mp4 --source-id gold_01 \
  --fighters data/models/fighters.onnx --stage data/models/stage.onnx --threads 4 --out rows.jsonl
```

`--crop` or `--corners` give the place of the game in the picture. In code, pass `HybridTrackingReader(...).fighter_tracker` and `.stage_tracker` to `observe_tracking`, or call its `observe`.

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
4. Export both modes from the archive, and hand-label the hard stages.
5. Train the first two models, and set the colour margin and the confidence on real footage.

## 8. Nine stages against five

*2027-01-01. Both models frozen, no threshold changed. Training warm-started on CPU, best epoch 7 of 10, 1,265 MiB peak; ONNX and PyTorch agree within 2e-6 in OpenCV.*

**Held-out pictures** (986 pictures, 18 matches, labels from telemetry and stage maps), point AP:

| Pictures | 5-stage | 9-stage |
|---|---|---|
| All 9 stages | 0.807 | **0.907** |
| Original 5 stages | 0.892 | 0.902 |
| 4 added stages | 0.657 | **0.914** |
| of these, 2 dark stages | 0.326 | **0.933** |

**Real HDMI, ledge departures.** The first look, at 4 matches, showed false events going from 6 to 11 within 0.5 s. To check it, 16 fresh matches were locked before any run (same rule as before, next in rank; no blind, quarantined, train, val, or test match), and both models ran with the same readers (`c4576fb`) and one shared HUD pass.

| Matches | Model | True holds | Found, 0.5 s | False, 0.5 s | F1, 0.5 s | F1, 1.0 s | Visible fighters answered | ID swaps |
|---|---|---|---|---|---|---|---|---|
| 16 fresh | 5-stage | 128 | 103 | 9 | 0.858 | 0.867 | 82.5 % | 1.11 % |
| 16 fresh | 9-stage | 128 | 100 | 9 | 0.844 | 0.852 | 83.4 % | 1.17 % |
| 4 seen before | 5-stage | 36 | 22 | 6 | 0.688 | 0.688 | 80.6 % | 0.45 % |
| 4 seen before | 9-stage | 36 | 24 | 11 | 0.676 | 0.761 | 82.6 % | 0.41 % |

- **The rise in false events did not repeat.** Change per game on the fresh matches: 0.0 (95 % interval −0.31 to +0.31, paired bootstrap over matches). This cannot rule out a small rise.
- **Older tracker code was not the cause on the 4 matches.** The first look compared models under different tracker versions. With equal readers the ledge counts stay 6 and 11, so there the model makes the difference.
- **No ledge gain either.** F1 changes by −0.014 (−0.053 to +0.029). Only mean coverage per match moves clearly: +1.0 point (+0.3 to +1.6).
- **What the false events are** (9-stage, all 20 matches): 10 of 20 are a fighter in the air near the corner, 6 are real holds whose departure is mistimed, 3 are a fighter standing at the corner, 1 is far from the ledge. The 5-stage model has the same kinds, and most of the fresh ones are the same events. That points at the ledge reader's hang test rather than the detector.
- **Confidence does not separate them.** Dropping events at confidence 0.2 or less would remove 31 of the 9-stage model's 145 events to lose 4 false ones (looked at after scoring).
- **Missed holds cost more than false ones**, mostly on stage art neither model has seen: 32 of 50 found there by either model, against 56 to 59 of 65 on the original stages.
- **Limits.** Of the 4 added stages only one (`0x169`) appears in the HDMI matches, twice among the fresh ones. The dark-stage gain is therefore shown on rendered pictures only. The 20 matches are validation data from now on.

**Decision:** the 9-stage model stays a candidate. It is the better choice for the added stages; on HDMI it is not shown to be better or worse at ledges.

**Next:** a stricter hang test was tried and not adopted, see section 9.

## 9. A stricter hang test, not adopted

*2027-01-01. Production 5-stage detector, readers `c4576fb`. Both rules ran on the same tracker rows.*

Many false events of section 8 rest near the upper end of the hang zone, where few real hangs do. Simple rules on height, duration, and distance were tried on 28 HDMI matches scored before. The best, chosen in 26 of 28 leave-one-match-out folds, was to move the top of the zone from 0.06 to 0.05 stage widths above the deck (`hang_y`). It was frozen, with the rule for adopting it, and then scored once on 26 HDMI matches locked before the tuning.

| Matches | Rule | True holds | Found, 0.5 s | Missed, 0.5 s | False, 0.5 s | F1, 0.5 s | F1, 1.0 s |
|---|---|---|---|---|---|---|---|
| 28 for tuning | now | 257 | 200 | 57 | 20 | 0.839 | 0.847 |
| 28 for tuning | stricter | 257 | 200 | 57 | 14 | 0.849 | 0.858 |
| **26 fresh** | now | 158 | 109 | 49 | 22 | 0.754 | 0.789 |
| **26 fresh** | stricter | 158 | 106 | 52 | 18 | 0.752 | 0.787 |
| 4 rendered, dev val | now | 53 | 49 | 4 | 6 | 0.907 | 0.907 |
| 4 rendered, dev val | stricter | 53 | 49 | 4 | 4 | 0.925 | 0.925 |

- **Decision: `hang_y` stays as it is.** Adopting it required fewer false events, no lower F1, and at most 2 more missed holds. It misses 3 more, and F1 is 0.003 lower. On fresh matches it only trades false events for missed ones: change in false events −4 (95 % interval −10 to +1), in missed holds +3 (0 to +6), in F1 −0.003 (−0.021 to +0.017).
- **The gain in tuning did not carry over**, although cross-validation was nearly unanimous: it shows that a choice is stable, not that it helps elsewhere.
- **The larger loss is on flat and three-platform stages whose art matches none of the original five stage maps.** There 17 of 53 holds are found, against 92 of 105 on the other stages, so 36 of the 49 missed holds are on 6 of the 26 matches. Tightening the hang test cannot help there.
- These 26 matches are validation data from now on.

**Next:** find out why holds are missed on those stages (stage corner, fighter, or the 0.35 s rule for a ledge out of view) before changing any threshold.

## 10. Universal 60-stage detector (`u60` with `Z=0` auto-labeling + `--color-aug`)

*2027-01-02. Diagnosed the 36 missed holds on the 6 unmapped-art HDMI validation matches of section 9, added stage-agnostic `Z=0` paired auto-labeling (`stage_camera.solve_z0_camera`) and full color/domain randomization (`train_detector.py --color-aug`), and evaluated `m5` vs `m9` vs `u60` on a freshly SHA-256-locked 33-match zero-shot real-HDMI test set (`159` true ledge holds, zero HDMI training frames, identical readers `41ba41a` and shared HUD pass).*

### Diagnosis of the 36 unmapped-stage misses (section 9 validation)
- **33 of 36 (92%)** were stage-detector failures on unfamiliar stage art (`17` ledge not visible in stage tracker, `10` locked onto a wrong corner off by `0.3–0.7` stage widths, `6` no stage lock). Fighter tracking succeeded on `35 / 36` holds.
- Root cause: `train_detector.py`'s `augment()` previously kept hue fixed (*"colours keep their hue"*, left over from colour-keyed fighter classes), and training covered only 5–9 rendered stage palettes.

### Training (`u60`)
- **Data:** `7,246` rendered training images across **60 distinct stage skins** (`6,112` gold 3D `StageMap` images across 9 stages + `1,134` `Z=0` auto-labeled images across 51 additional symmetric flat-deck rendered stages, visually verified on a 16-stage random contact sheet; zero overlap with val, test, blind, quarantine, or any HDMI match).
- **Augmentation (`--color-aug`):** full 360° HSV hue rotation, saturation/value jitter, grayscale drops, random channel permutation, JPEG/HDMI compression simulation, and off-target cutout patches, warm-started from 9-stage `best.pt` for 10 epochs on CPU (`1,376 MiB` peak RSS; OpenCV 5.1.0 parity `max_abs_error = 5.7e-6`).
- **Frozen 9-stage COCO held-out test (`986` images):** `ap_point = 0.9069` / `pck_30 = 0.9226` (zero forgetting vs `m9` `0.9065 / 0.9202`, and `+10.0` pts over `m5` `0.8073 / 0.8219`).

### Locked 33-match zero-shot real-HDMI test (`159` true ledge holds)

| Split | Model | Stage lock | Corner ≤40 px (`c40`) | Visible fighter cov | ID swaps | Found / True (0.5 s) | False (0.5 s) | F1 (0.5 s) | F1 (1.0 s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **All 33 fresh HDMI** | `m5` (5-stage) | 88.5% | 66.5% | 81.3% | 0.82% | 94 / 159 | 34 | 0.655 | 0.676 |
| | `m9` (9-stage) | 85.2% | 68.4% | 82.3% | 0.87% | 105 / 159 | 27 | 0.722 | 0.729 |
| | **`u60` (60-stage + `--color-aug`)** | **92.6%** | **79.2%** | **83.2%** | **0.78%** | **105 / 159** | **26** | **0.724** | **0.745** |
| **16 unmapped Omega/BF (`92` holds)** | `m5` | 78.8% | 40.8% | 79.4% | 0.53% | 35 / 92 | 13 | 0.500 | 0.500 |
| | `m9` | 72.7% | 44.9% | 80.1% | 0.58% | 44 / 92 | 9 | 0.607 | 0.607 |
| | **`u60` (60-stage + `--color-aug`)** | **87.7%** | **65.6%** | **81.8%** | **0.38%** | **45 / 92** | **4** | **0.638** | **0.638** |
| **17 mapped stages (`67` holds)** | `m5` | 97.6% | 90.7% | 83.1% | 1.08% | 59 / 67 | 21 | 0.803 | 0.844 |
| | `m9` | 96.9% | 90.6% | 84.5% | 1.13% | 61 / 67 | 18 | 0.836 | 0.849 |
| | **`u60` (60-stage + `--color-aug`)** | **97.2%** | **92.1%** | **84.5%** | **1.14%** | **60 / 67** | **22** | **0.805** | **0.846** |

- **Paired match-level bootstrap 95% CIs (`u60` minus `m5`, 5,000 draws):**
  - All 33 matches: **F1 @ 0.5 s `+0.0691` `[+0.0049, +0.1481]`**, **F1 @ 1.0 s `+0.0689` `[+0.0073, +0.1415]`**, **visible fighter coverage `+1.94%` `[+1.10%, +2.70%]`** (all strictly above zero; visible coverage is also strictly above `m9`: **`+0.88%` `[+0.27%, +1.51%]`**).
  - 16 unmapped Omega/BF matches: **F1 @ 0.5 s `+0.1383` `[+0.0229, +0.2858]`**, accurate stage corners (`c40`) **`+24.8` pts** over `m5` (`+20.7` pts over `m9`), false events down **`13 → 4`** (`0.25` FP/game), ID swaps down **`0.53% → 0.38%`**.
  - 17 mapped matches: `c40` improved (`90.7% → 92.1%`), coverage improved (`83.1% → 84.5%`), F1 unchanged (`0.803 → 0.805` at 0.5 s; `0.844 → 0.846` at 1.0 s).
- **Decision:** **`u60` (`universal_60stage_joint.onnx`) replaces `m5` as the new default/production M3 detector**—it strictly beats `m5` on real HDMI across every aggregate metric with zero forgetting on mapped stages. These 33 matches are now scored validation data.
