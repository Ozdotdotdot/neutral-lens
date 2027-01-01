# Video to Controller Inputs: Proposals and a Closed Loop

*Written 2026-12-31. Code: `src/smash_vl/m3/inverse_dynamics.py`. The proposal model and the verifier's interface exist. The engine and the search do not.*

## Verdict

- **From video alone, 41% of the frames get an answer.** There the nine-way stick is right in 44% (prior 26%) and the coarse state in 73% (prior 49%). Counting every silent frame as wrong, it is 18% and 30%, below the priors. The tracker's coverage is the bottleneck.
- **On frames with an answer, the tracker costs little.** On the same actions, the stick is right in 51% with the tracker's crops and in 52% with crops from telemetry; the state in 77% against 80%.
- **Looking 133 ms ahead (`offline_vod`) has not been shown to find buttons better.** Jump and attack rose a little, special fell, and all of these differences are within chance. Only the stick clearly improved, from 43.5% to 48.4%, and that model also had twice the training crops and another recipe.
- **Jumps and attacks are still hardly better than guessing.** Shields are found clearly above their base rate.
- **Nothing was replayed in an engine.** The loop below is a design with a tested interface, not a result.

## Why two stages

No picture shows a button. Different inputs can look the same: a jump by button or by stick, a shield held with one trigger or two, any input during hitlag. So a network that reads video once cannot give frame-perfect inputs. It can say which inputs are likely, and where it is unsure. An engine can do the rest, because a replay either reproduces the video or it does not.

```
video ─► readers: HUD, KOs, stage, tracker ─► what was seen per frame: x, y, state, damage
   │                                                             │
   └─► crops ─► inverse dynamics ─► proposals per frame ─► engine replay ─► verify()
                                          ▲                                    │
                                          └── search again, only here ◄── retry windows
```

1. **Propose.** For each fighter and frame: the coarse state, a distribution over 9 stick directions, a stick position, and one probability per button. From these come the `top_k_actions` and the `entropy`.
2. **Verify.** The engine replays the best inputs from a known state. `verify` compares its trajectory with the one the readers saw.
3. **Retry.** Each `DiscrepancyWindow` names the frames whose actions can explain it. The search tries the next candidates there, the most uncertain frame first, and replays from just before the window. It ends when `reproduced` is true or the budget is spent.

**A reproduced video does not prove the inputs.** It proves inputs that look the same. Frames where several candidates reproduce it should be exported as ambiguous.

| Piece | Status |
|---|---|
| `ActionProposal`, `DiscrepancyWindow`, `VerificationFeedback`, JSON round trip | done, tested |
| `verify`: spans, reasons, retry windows, order | done, tested on made-up trajectories only |
| Paired crops, network, calibration, ONNX, scoring | done, one small pilot |
| `InputReplayer`: the engine behind the loop | interface only |
| The search itself | not written |
| `propose_from_video`: crops placed by the video tracker, abstentions where it is blind | done, one small pilot |

## Which frames may be seen

Frame `f` counts fight frames. The action of `f` changes the state of `f` itself: in the paired data, a jump press and the first jump-squat frame have the same number.

| `window_mode` | Pictures | Place of the crop | State head names | For |
|---|---|---|---|---|
| `causal` | `f-5 … f-1` | `f-1` | the state of `f-1` | live use, policy priors |
| `offline_bidir` | `f-2 … f+2` | `f` | the state of `f` | recorded video |
| `offline_vod` | `f-2, f, f+2, f+4, f+6, f+8` | `f` | the state of `f` | recorded video, with time to see a move begin |

- **`causal` predicts what a player will do. The offline modes read what the player did.** For a recording that is allowed, and it should be the easier question: the frames from `f` on show the jump squat, the dash, or the shield that the action caused.
- **`offline_vod` looks 133 ms ahead**, because many moves show late: a jump leaves the ground after three frames of squat, and an attack swings later still. Six pictures at every second frame cost one crop more than the other modes.
- The network sees each picture, and each picture minus the one before it. With `motion = steps_and_first` it also sees each picture minus the first of the window, which is from before the action.
- In causal mode nothing at all comes from `f` or later: no picture, no position, and no camera. A test gives every frame its own brightness and reads the frame numbers back from the crops.
- The mode is stored in every dataset, model, and proposal, and datasets and models also list their exact frame offsets. `load_dataset` and `ProposalModel.from_onnx` refuse another mode, or the same name with other frames. `state_frame` in each proposal says which frame its state belongs to, because it differs between the modes.
- Do not compare the state scores of `causal` with those of the offline modes as if they were one task. The action scores can be compared: all modes are cut from the same actions.

## From video alone

`propose_from_video(video, reader, model)` takes pictures, the frozen `HybridTrackingReader`, and the ONNX file, which runs in OpenCV. It has no argument for telemetry, a stage map, or a timing table.

1. The tracker reads 15 pictures per second and writes `stage_ledges` and `fighter_pos` rows.
2. The two ledges give the scale and the middle of the stage. The only outside number is the stage's width in units, a constant of the stage.
3. The tracker's point is above the head. The feet are taken 16 units below it. That is the convention of the tracker's training labels, and on the validation matches the median was 16 under a tag and 20 for a body without one.
4. A frame between two tracked ones lies on the line between them, if both are known and at most 6 frames apart. In `causal` mode the later one is never used.
5. Every asked frame and fighter gets an `ActionProposal` or an `Abstention` with its reason: fighter unknown, fighter off screen, stage unknown, stage width only assumed, fighter outside the picture, window leaves the video. A stage carried through a moment without ledges counts as known while its confidence is at least 0.2. A stage or fighter that was missed for a single picture is placed on the line between its neighbours.

- **An abstention is not "neutral".** It says that nobody looked.
- **A lost opponent is no reason to abstain.** The context then says that none was seen. Training hides the opponent in part of the rows, so that this is nothing new to the network.
- `seat` is the side of the HUD here, 0 for left, and `frame` is the video frame. Only a scorer that opens the telemetry can translate them.

## What an input is

The labels are the replay's **mapped command** and left stick. They are not raw presses: which physical button made a jump is not in them.

| Target | From |
|---|---|
| `stick_xy` | byte / 120, clamped to ±1, and 0 below 24 on each axis, as in the game |
| `stick_9` | neutral, or the nearest of eight directions |
| `jump` | bits `0x04`, `0x40` |
| `attack` | bits `0x01`, `0x20` |
| `special` | bit `0x02` |
| `shield` | bit `0x08` |
| `grab` | bit `0x10`; a grab button sets `shield` as well |

Bit `0x8000` only says that tap jump is switched on, and is in nearly every stored frame of such a player. The raw bits double others. None of them is a press, so a "neutral" frame can have a command that is not zero. A tap jump shows up as stick `up`, not as `jump`.

Buttons are **held**, not newly pressed. Most positive frames are the middle of a press, which is easier than its first frame.

## Masks

- **`stored = false` means that nobody knows the input.** Its targets are `NaN` and `-1`. It is in no loss, no metric, no calibration, and no prior. Tests fill these rows with lies and require identical results, gradients included.
- **The state is known in every frame**, so an unstored frame still trains and scores the state head.
- **The mask is not random.** The replay leaves a fighter out when, most likely, the pad is neutral. No stored frame of the inspected match has stick and command both zero. The model therefore learns inputs *given that there was one*, and will propose too much on idle frames. Do not repair this by calling them neutral. The loop can offer "no input" as an extra candidate and let the engine decide.
- **`shield` in the telemetry is what is left of the shield**, not whether it is up. The state `shielding` uses the guard statuses only.

## The verifier's contract

- A `TracePoint` is the end of one frame. `None` was not seen, matches anything, and proves nothing. A replay with no comparable frame is not `reproduced`.
- A difference is `|dx| > 3`, `|dy| > 5` stage units, damage off by more than 0.15, or another state. The first two are starting values from the projection errors of the [render preflight](RENDER-PREFLIGHT.md). Tune them on the tracker that is really used.
- Spans with at most 3 quiet frames between them become one.
- **A retry window ends at the first frame that differs.** Actions after it cannot be the reason. It starts 8 frames earlier, because a wrong stick needs some frames to add up to 3 units.
- Windows are sorted by mean entropy, the most uncertain first. **In a deterministic engine, start with the one marked `first`**: everything later may only be its echo.

## First pilot: two narrow windows

Debian CPU, 2026-12-31. Human matches on one stage, as recompiled renders. Whole matches, split by time: 12 to train, then 4 for validation, then 4 to test. Validation chose the epoch, the temperatures, and the button thresholds. Test was scored once per mode.

| | Train | Validation | Test |
|---|---:|---:|---:|
| Cameras tried / not found | 720 / 117 | 128 / 19 | 240 / 16 |
| Crops (one fighter, one action) | 3,440 | 627 | 1,278 |
| Of these with a stored input | 2,489 | 423 | 883 |

One camera serves three nearby actions of both fighters, so neighbouring crops are alike and count for less than their number.

**Test, against priors taken from train.** The prior names the commonest class, or the median stick. Its button F1 is that of always pressing, the better of the two constant answers; its PR-AUC is the share of positives.

| | Prior | `offline_bidir` | `causal` |
|---|---:|---:|---:|
| **State** accuracy | 0.430 / 0.434 | **0.761** | **0.774** |
| State macro-F1 (6 classes) | 0.100 / 0.101 | 0.410 | 0.373 |
| State ECE | 0.032 / 0.033 | 0.047 | 0.055 |
| **Stick** 9-way accuracy | 0.222 | **0.435** | **0.446** |
| Stick 9-way macro-F1 | 0.040 | 0.152 | 0.188 |
| Stick MAE, each axis −1 to 1 | 0.482 | 0.429 | 0.422 |
| Stick ECE | 0.063 | 0.062 | 0.085 |
| Whole input right, first guess | 0.140 | 0.275 | 0.274 |
| Whole input in the top 5 | 0.556 | 0.620 | 0.603 |
| Whole input in the top 20 | 0.889 | 0.913 | 0.913 |

Two priors for the state, because the modes name the state of different frames.

| Button (positives of 883) | Prior F1 | F1 bidir / causal | Prior PR-AUC | PR-AUC bidir / causal | ECE bidir / causal |
|---|---:|---:|---:|---:|---:|
| `jump` (78) | 0.162 | 0.180 / 0.170 | 0.088 | 0.096 / 0.110 | 0.026 / 0.016 |
| `attack` (91) | 0.187 | 0.235 / 0.219 | 0.103 | 0.131 / 0.127 | 0.024 / 0.020 |
| `special` (99) | 0.202 | 0.249 / 0.205 | 0.112 | **0.208 / 0.173** | 0.021 / 0.020 |
| `shield` (57) | 0.121 | 0.246 / 0.284 | 0.065 | **0.300 / 0.342** | 0.063 / 0.086 |
| `grab` (4) | 0.009 | 0.013 / 0.013 | 0.005 | 0.036 / 0.009 | 0.001 / 0.001 |

What the numbers say:

- **The two modes cannot be told apart.** By match, `offline_bidir` has the better stick accuracy in two and the worse in two. Its stick accuracy runs from 0.33 to 0.54 between matches, far more than the gap between the modes. Likely reasons: most inputs are held, so the frames before `f` show them as well, and there is too little data to learn the few first frames of a press.
- **Much of the stick comes from the place, not from the pictures.** Give each test crop the pictures of another one, and `offline_bidir` still has 0.408 of its 0.435. Give it another place, and 0.315 is left. Players tend to move towards the stage and the opponent. For the state it is the other way round: 0.416 with foreign pictures, 0.757 with a foreign place.
- **Rare states are not learned.** F1 for `offline_bidir` is 0.87 grounded, 0.78 airborne, 0.72 shielding (13 crops), but 0.09 hitstun (155), and 0 for `ledge_hang` (20) and `helpless` (8). The tracker already reports ledge holds, and damage changes hint at hitstun: use those where they exist.
- **`grab` says nothing**: four positives.
- **Temperatures did not carry over for the stick.** Its ECE rose from 0.052 to 0.062 on test (causal: 0.052 to 0.085). For the state it fell, from 0.061 to 0.047.

| Cost | |
|---|---|
| Network | 320,439 parameters, five gray 64×64 crops and 8 numbers in |
| Crops, 20 matches, three workers | 8.5 minutes, nearly all of it finding the camera |
| Training and scoring | 2.5 minutes `offline_bidir`, 2.3 minutes `causal`, 4 threads |
| ONNX in OpenCV against PyTorch, 32 test crops | at most 2.6e-6 apart (limit 1e-3) |

An earlier `offline_bidir` run was stopped after seven epochs because its schedule did not fit the time budget. No test score had been computed.

## Second pilot: the wide window, and video alone

Debian CPU, 2026-12-31, 17 minutes. Validation and test are those of the first pilot. The 1,278 test actions are the same ones, and their `causal` and `offline_bidir` crops are identical byte for byte. Validation again chose everything, and test was scored once.

What is new in the model, all at once:

- the window `offline_vod`, with differences to the first picture (322,167 parameters);
- 16 train matches and 6,673 crops (4,817 stored inputs), in place of 12 and 3,440;
- place noise of 2.0 and 3.5 units in training only, near the middle half of the tracker's error on the validation matches;
- the opponent hidden in 30% of the training rows;
- presses weigh double in the loss. The loss is shifted to match, so the probabilities stay those of the data. No row was repeated.

### Crops from telemetry: the same 1,278 actions

| | Prior | `causal`, first pilot | `offline_bidir`, first pilot | `offline_vod` |
|---|---:|---:|---:|---:|
| State accuracy | 0.430 | 0.774 (of `f-1`) | 0.761 | 0.758 |
| State macro-F1 | 0.100 | 0.373 | 0.410 | 0.396 |
| Stick 9-way accuracy | 0.222 | 0.446 | 0.435 | **0.484** |
| Stick MAE | 0.482 | 0.422 | 0.429 | 0.400 |
| Whole input, first guess / top 5 | 0.140 / 0.556 | 0.274 / 0.603 | 0.275 / 0.620 | 0.316 / 0.634 |
| `jump` PR-AUC (78 of 883) | 0.088 | 0.110 | 0.096 | 0.122 |
| `attack` PR-AUC (91) | 0.103 | 0.127 | 0.131 | 0.166 |
| `special` PR-AUC (99) | 0.112 | 0.173 | 0.208 | 0.166 |
| `shield` PR-AUC (57) | 0.065 | 0.342 | 0.300 | 0.326 |

**`offline_vod` minus `offline_bidir`, 95% interval** from 400 resamplings of whole camera groups:

| Stick | State | `jump` | `attack` | `special` | `shield` |
|---:|---:|---:|---:|---:|---:|
| +0.016 to +0.085 | −0.025 to +0.020 | −0.006 to +0.054 | −0.011 to +0.086 | −0.120 to +0.039 | −0.042 to +0.100 |

- **Only the stick is outside chance.** The intervals treat camera groups as independent. Four matches may differ by more than that.
- **The gain cannot be put down to the window.** Data and recipe changed with it. The run that would separate them, `offline_bidir` on the new data with the new recipe, was dropped to stay within the time limit.
- **The late pictures are used, a little.** Give the same model copies of picture `f` in place of all later ones, and `jump` falls from 0.122 to 0.090, `attack` from 0.166 to 0.152, the stick from 0.484 to 0.460, and the state from 0.758 to 0.731. `special` does not move. With real pictures up to `f+4`, most of it is back: 0.112, 0.163, 0.482, 0.751. The model was not trained on frozen pictures, so this is a hint and no measurement of the window.
- Hitstun (F1 0.14), ledge hang, and helpless (both 0) are still not learned.

### Video alone

The crops and the context come from the tracker's rows only. Telemetry was opened after all proposals were written, to score them. Which HUD side is which seat was settled for scoring by the damage curves.

**The same actions.** The tracker covers 493 of 1,278, or 38.6%: by match 23% to 52%.

| | Prior, covered | Telemetry crops, covered | **Video, covered** | **Video, all; silence is wrong** | Prior, all |
|---|---:|---:|---:|---:|---:|
| State accuracy | 0.446 | 0.801 | **0.769** | **0.297** | 0.430 |
| Stick 9-way accuracy | 0.240 | 0.518 | **0.509** | **0.195** | 0.222 |
| Whole input, first guess | 0.157 | 0.293 | 0.275 | 0.105 | 0.140 |
| `jump` PR-AUC (33 / 78) | 0.098 | 0.151 | 0.229 | 0.148 | 0.088 |
| `attack` PR-AUC (35 / 91) | 0.104 | 0.203 | 0.210 | 0.144 | 0.103 |
| `special` PR-AUC (47 / 99) | 0.139 | 0.186 | 0.208 | 0.158 | 0.112 |
| `shield` PR-AUC (25 / 57) | 0.074 | 0.412 | 0.332 | 0.182 | 0.065 |

For PR-AUC over all rows, silent rows rank last. The buttons have 25 to 47 presses in the covered rows: that video beats telemetry on `jump` is noise.

**Every tracked frame with the fighter in play.** This is the fairer number: it includes the close zooms where the stage map finds no camera, which the actions above leave out. 17,257 rows, 12,338 with a stored input. Coverage 40.9%, by match 34% to 56%.

| | Prior, covered | **Video, covered** | **Video, all; silence is wrong** | Prior, all |
|---|---:|---:|---:|---:|
| State accuracy | 0.488 | **0.733** | **0.300** | 0.448 |
| State macro-F1 | 0.109 | 0.370 | 0.219 | 0.103 |
| Stick 9-way accuracy | 0.260 | **0.438** | **0.180** | 0.265 |
| Whole input, first guess / top 5 | 0.186 / 0.523 | 0.307 / 0.597 | 0.126 / 0.245 | 0.185 / 0.515 |
| `jump` PR-AUC (368 / 950) | 0.073 | 0.112 | 0.091 | 0.077 |
| `attack` PR-AUC (492 / 1,346) | 0.097 | 0.142 | 0.121 | 0.109 |
| `special` PR-AUC (634 / 1,461) | 0.125 | 0.196 | 0.152 | 0.118 |
| `shield` PR-AUC (605 / 1,417) | 0.120 | 0.422 | 0.246 | 0.115 |
| `grab` PR-AUC (42 / 112) | 0.008 | 0.011 | 0.010 | 0.009 |

- **An unknown fighter causes about three in four abstentions**, and an unknown or only assumed stage nearly all the others. Hitstun is covered least, 28%: fighters are lost just when they fly.
- Where there is a crop, its place is off by 2.2 units sideways and 3.5 in height in the median, but by 17 and 14 in the worst tenth. There the fighter is at the edge of the crop, or it is the wrong fighter.
- Neighbouring frames are alike, so 17,257 rows count for far fewer.

**With later readers, the same model and the same 17,257 rows.** The readers changed, the model did not.

| | Coverage | State | Stick 9-way | Whole input, first guess |
|---|---:|---:|---:|---:|
| Prior, all rows |  | 0.448 | 0.265 | 0.185 |
| Names weighed over time; silence is wrong | 54.2% | 0.394 | 0.237 | 0.166 |
| And the stage carried through close zoom; silence is wrong | 80.9% | 0.616 | 0.359 | 0.254 |
| The same, covered rows |  | 0.762 | 0.442 | 0.312 |
| Prior, covered rows |  | 0.474 | 0.269 | 0.191 |

On state, stick, and the first guess of the whole input, video alone now beats the prior even when every silent row counts as wrong. Among its first five guesses it does not yet: 0.476 against 0.515. Most of what is still silent is an unknown fighter.

**How the tracker rows were made.** One of the four videos was tracked anew in this run and gave exactly the rows saved from an earlier video-only pass of the same reader and network. For the other three the saved rows were used, because the machine was too busy to track them within the limit.

| Cost | |
|---|---|
| Crops, 24 matches, five workers | 10.7 minutes |
| Training and scoring `offline_vod`, 8 epochs, 4 threads | 3.7 minutes |
| Tracking the shortest video, one thread, busy machine | 4.1 minutes for 1,188 pictures |
| Placing, cutting, and proposing for four videos at once, then scoring | 2.3 minutes |
| ONNX in OpenCV against PyTorch, 32 test crops | at most 2.9e-6 apart (limit 1e-3) |

Validation loss was still falling slowly at the last epoch. More training could help.

## Limits

- **In the first pilot, and in all "telemetry" columns, the crops know where the fighter is.** Telemetry places them, with noise of 0.8 units sideways and 1.5 in height, constant over a window and across the crops of one camera. A real tracker also loses fighters and swaps them. The context (`x`, `y`, ledges, opponent) comes from the same source. These are scores of inverse dynamics behind a good tracker, **not of video to inputs from end to end**.
- **With crops from telemetry, only frames with a camera count.** Close zooms, where the stage map finds no camera, are left out, and so are fighters outside the picture or out of play. `dead_or_standby` never occurs in the crops: that state must come from the KO reader.
- **Renders, one stage.** Recompiled renders are cleaner than broadcasts: no compression to speak of, no overlay, every frame shown. At 30 pictures per second, half of the window is missing.
- **Matches are apart, people may not be.** The same player can be in train and test.
- **The test matches are development data.** The tracking experiment on this stage used the same four. Nothing here was tuned on them, but they are not a sealed benchmark.
- **Entropy treats stick and buttons as independent.** They are not, so the joint candidates are only roughly calibrated.

## Next

1. Raise the tracker's coverage. At 41%, no better inverse dynamics can make up for the silent frames.
2. Train `offline_bidir` and `causal` on the new data with the new recipe, over several seeds. Only that tells what the wide window is worth.
3. Connect an engine to `InputReplayer`, and measure how many stretches of 60 frames are reproduced with `top_1`, `top_5`, and with retries.
4. Score first frames of presses on their own. They decide whether a replay stays in step.
5. More matches and stages, and a target for "was an input stored", which is known in every frame.

## Run it

Everything written here is footage or telemetry: use a private folder. Folders that Git would track are refused.

```bash
python -m smash_vl.m3.inverse_dynamics extract --manifest M.json --split train --out $OUT/data   # also val, test
python -m smash_vl.m3.inverse_dynamics train --data $OUT/data --window-mode offline_bidir --out $OUT/run

# The wide window: add it to extract, for train, val, and test. The second pilot trained with:
python -m smash_vl.m3.inverse_dynamics extract --manifest M.json --split train --sites 84 --noise 2.0 3.5 --window-modes causal offline_bidir offline_vod --out $OUT/data
python -m smash_vl.m3.inverse_dynamics train --data $OUT/data --window-mode offline_vod --epochs 8 --motion steps_and_first --positive-weight 2 --hide-opponent 0.3 --out $OUT/run

# A whole video, from its pictures alone
python -m smash_vl.m3.inverse_dynamics propose game.mp4 --tracker tracker.onnx --model $OUT/run/offline_vod.onnx --source-id game --out $OUT/proposals.jsonl
```

`extract` writes `causal` and `offline_bidir` unless `--window-modes` says otherwise, always on the same actions. `load_manifest` describes the manifest and refuses held-out matches, other stages, and splits out of time order. Only `train` needs PyTorch. `propose` wants 60 pictures per second and refuses other videos.
