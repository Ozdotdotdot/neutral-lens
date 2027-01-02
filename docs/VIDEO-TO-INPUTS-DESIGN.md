# Video to Controller Inputs: Proposals and a Closed Loop

*Written 2026-12-31. Code: `src/smash_vl/m3/inverse_dynamics.py` proposes, `src/smash_vl/m3/closed_loop_verifier.py` replays and searches, `src/smash_vl/m3/mgpt_backend.py` connects the engine. The engine itself is private and not in this repository. It has replayed six seconds of real matches so far.*

## Verdict

From video alone, on 12 unseen games across 5 stages:

- **84% of the frames get an answer.** There the coarse state is right in 80% (prior 45%) and the nine-way stick in 47% (prior 27%). Counting every silent frame as wrong, it is 67% and 40%, still above the priors.
- **The true whole input is among the first five guesses in 62% of the answered frames**, against 52% for the best prior.
- **With silence counted as wrong, the first five guesses only draw level: 52.0% against 52.1%.** They beat a prior of the kind we used to report (46.8%), but that kind is too weak. See [the two priors](#two-priors-for-whole-inputs).
- **Jumps are now found.** PR-AUC on answered frames is 0.37, where the earlier model has 0.16 on the same crops and guessing 0.11. Shields rose from 0.38 to 0.52, attacks from 0.19 to 0.23.
- **Specials (0.17) and attacks are still weak, and grabs are not found at all.**
- **The loop has run once on real pictures in a real engine**, on three stretches of two seconds. It brings the replay much closer to the match, from 28.5 stage units off to 6.6. **It does not find the true inputs more often than the first guesses do**, and 67% of the frames stay unresolved. See [the first pilot in a real engine](#first-pilot-in-a-real-engine).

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
| Paired crops, network, calibration, ONNX, scoring | done, five stages |
| The search: checkpoints, retries, budget, audit by one uninterrupted replay (`closed_loop_verifier.py`) | done, tested on made-up arenas only |
| `SimulatorBackend`: the engine behind the loop | `MgptMatchEnvBackend`, for a private engine; one small pilot |
| `propose_from_video`: crops placed by the video tracker, abstentions where it is blind | done, 12 unseen games on five stages |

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
2. The two ledges give the scale and the middle of the stage. The only outside number is the stage's width in units, a constant of the stage: half of it is 79.99 on four of the mapped stages and 93.67 on `0x6b` (`--ledge-x`).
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

## Whole inputs

The network gives one distribution over the stick and one probability per button. A whole input is a stick direction with a set of buttons, 288 in all.

**The stick and the buttons are not independent.** "Neutral, no button" makes up 1.5% of the stored train inputs, because such frames are mostly not stored. Independence puts it at 11%, and so it took one of the first five places for nothing. A grab without a shield hardly ever happens either, because the grab button sets both.

`fit_coupling` therefore counts on train how much more often each whole input occurs than independence says. `whole_inputs` multiplies by that, to a power chosen on validation (0.7). Only the ranking, `top_k_actions`, and the `entropy` feel it. The stick and button probabilities stay as they were. Models from before have no coupling and work as they did.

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

## Third pilot: five stages

Debian CPU, 2026-12-31, 45 minutes from the first tracked picture to the last score, under 1.6 GiB. Stages `0x15b`, `0x3`, `0x16a`, `0x0`, and `0x6b`. Whole matches, split by time within each stage: 60 to train, 12 for validation, 12 to test. Validation chose the run, epoch, temperatures, thresholds, and the strength of the coupling. Test was scored once.

| | Train | Validation | Test |
|---|---:|---:|---:|
| Matches | 60 | 12 | 12 |
| Crops | 17,406 | 1,697 | 3,506 |
| Of these with a stored input | 11,769 | 1,171 | 2,458 |
| Cameras tried / not found | 2,880 / 515 | 384 / 83 | 720 / 98 |

What is new:

- **The camera is followed to each action** (`carry_camera`). The pilots above held one camera for up to 7 frames, but the game's camera moves: held for 3 frames it is 14 pixels off in the median, for 6 frames 26. So their crops were placed worse than the noise we wrote down. Optical flow on the stage map's own points, then the same solver, stays within 0.2 pixels in the median and 1.1 in the 95th percentile up to 13 frames (one validation match per stage, 172 positions). It lost 4% of the training actions, most likely those with the fastest camera, and they are left out. Drawing a line between two solved cameras 12 frames apart is 5 pixels off.
- One solved camera now serves 8 training crops in place of 6, so neighbours are more alike.
- Training crops are also shifted by up to 3 pixels each way, and training ran 12 epochs in place of 8. The network is the same (322,167 parameters). Its validation loss was 2.845, against 2.890 with the unchanged recipe of the second pilot on the new data.
- The coupling above.

### Two priors for whole inputs

The prior reported so far assumed independence too. The other one takes the commonest whole inputs of train. Over the 12 games its top 5 is the stronger by about 5 points, so **both are given below, and the second is the one to beat.** For the stick, the state, and single buttons they are the same.

### Crops from telemetry

**The very crops of the second pilot**, 1,278 actions of four games on `0x15b`, held camera included:

| | Prior | Second pilot | **Five stages** | Difference, 95% interval |
|---|---:|---:|---:|---:|
| State accuracy | 0.430 | 0.758 | **0.804** | +0.028 to +0.069 |
| State macro-F1 | 0.100 | 0.396 | **0.601** | |
| Stick 9-way accuracy | 0.340 | 0.484 | 0.515 | −0.008 to +0.069 |
| Whole input, first guess | 0.222 / 0.140 | 0.316 | 0.358 | |
| Whole input, top 5 | 0.537 / 0.528 | 0.634 | 0.659 | −0.007 to +0.060 |
| `jump` PR-AUC (78 of 883) | 0.088 | 0.122 | **0.303** | +0.091 to +0.283 |
| `attack` PR-AUC (91) | 0.103 | 0.166 | **0.210** | +0.003 to +0.094 |
| `special` PR-AUC (99) | 0.112 | 0.166 | 0.173 | −0.045 to +0.067 |
| `shield` PR-AUC (57) | 0.065 | 0.326 | 0.389 | −0.012 to +0.131 |

Where two priors are given, the independent one comes first. The stick, state, and buttons have only one. All are from the new train set; the top 5 of the earlier set's prior is 0.556 here.

**All 12 games**, with the camera followed. The second pilot's model never saw four of these stages:

| | Prior | Second pilot | **Five stages** | Difference, 95% interval |
|---|---:|---:|---:|---:|
| State accuracy | 0.438 | 0.672 | **0.792** | +0.101 to +0.140 |
| State macro-F1 | 0.102 | 0.367 | **0.596** | |
| State ECE | | 0.058 | 0.030 | |
| Stick 9-way accuracy | 0.283 | 0.448 | **0.500** | +0.030 to +0.076 |
| Stick ECE | | 0.040 | 0.037 | |
| Whole input, first guess | 0.191 / 0.169 | 0.304 | 0.353 | |
| Whole input, top 5 | 0.494 / 0.535 | 0.550 | **0.622** | +0.052 to +0.092 |
| `jump` PR-AUC (271 of 2,458) | 0.110 | 0.150 | **0.355** | +0.137 to +0.266 |
| `attack` PR-AUC (301) | 0.122 | 0.198 | **0.244** | +0.001 to +0.092 |
| `special` PR-AUC (248) | 0.101 | 0.132 | **0.178** | +0.015 to +0.094 |
| `shield` PR-AUC (276) | 0.112 | 0.308 | **0.452** | +0.103 to +0.196 |

- **State and jumps improved beyond chance even on the old stage. Stick, top 5, specials, and shields did not**, on these 1,278 actions alone.
- **The pictures now carry the jumps.** With the pictures of another crop, `jump` falls from 0.355 to 0.119 and the state from 0.792 to 0.463. With another place, they fall to 0.308 and 0.712.
- Hitstun rose to an F1 of 0.47 and ledge hang to 0.57. `helpless` is still 0 (22 crops).
- On the second pilot's recipe with the new data, `jump` is 0.285 and `shield` 0.425. So most of the gain comes with the new data, which includes the better placed crops. We did not separate the two.

### Video alone

The frozen five-stage tracker, every tracked frame with the fighter in play: 51,310 rows, 37,282 with a stored input. Both models get the same crops.

| | Prior, covered | Second pilot, covered | **Five stages, covered** | **Five stages, all; silence is wrong** | Prior, all |
|---|---:|---:|---:|---:|---:|
| Coverage | | | 83.8% | | |
| State accuracy | 0.446 | 0.670 | **0.795** | **0.666** | 0.423 |
| State macro-F1 | 0.103 | 0.346 | **0.580** | **0.527** | 0.099 |
| State ECE | | 0.062 | 0.020 | | |
| Stick 9-way accuracy | 0.267 | 0.423 | **0.473** | **0.397** | 0.265 |
| Stick ECE | | 0.012 | 0.018 | | |
| Whole input, first guess | 0.185 | 0.294 | **0.340** | **0.286** | 0.181 |
| Whole input, top 5, independent | 0.475 | 0.547 | 0.598 | 0.503 | 0.468 |
| **Whole input, top 5, coupled** | 0.524 | | **0.620** | 0.520 | 0.521 |
| `jump` PR-AUC (3,438 / 4,083) | 0.110 | 0.163 | **0.370** | 0.329 | 0.110 |
| `attack` PR-AUC (4,122 / 4,939) | 0.132 | 0.188 | **0.233** | 0.217 | 0.132 |
| `special` PR-AUC (2,816 / 3,398) | 0.090 | 0.122 | **0.172** | 0.159 | 0.091 |
| `shield` PR-AUC (3,862 / 4,814) | 0.123 | 0.379 | **0.518** | 0.441 | 0.129 |
| `grab` PR-AUC (207 / 293) | 0.007 | 0.008 | 0.012 | 0.011 | 0.008 |

**Per stage**, model / prior. Top 5 is coupled for both.

| Stage (games) | Coverage | State, covered | Stick, covered | Top 5, covered | Top 5, all; silence is wrong |
|---|---:|---:|---:|---:|---:|
| `0x15b` (4) | 82.2% | 0.803 / 0.470 | 0.462 / 0.242 | 0.626 / 0.535 | 0.520 / 0.530 |
| `0x3` (2) | 86.7% | 0.797 / 0.383 | 0.452 / 0.253 | 0.599 / 0.477 | 0.517 / 0.480 |
| `0x16a` (2) | 84.8% | 0.799 / 0.464 | 0.514 / 0.311 | 0.667 / 0.570 | 0.557 / 0.562 |
| `0x0` (2) | 88.5% | 0.765 / 0.380 | 0.457 / 0.259 | 0.573 / 0.468 | 0.504 / 0.464 |
| `0x6b` (2) | 76.6% | 0.825 / 0.550 | 0.506 / 0.307 | 0.666 / 0.603 | 0.517 / 0.596 |

**The 17,257 rows of the second pilot again** (`0x15b`, silence is wrong):

| | Second pilot, later readers | Second pilot, five-stage tracker | **Five stages** | Prior |
|---|---:|---:|---:|---:|
| Coverage | 80.9% | 82.2% | 82.2% | |
| State accuracy | 0.616 | 0.621 | **0.660** | 0.448 |
| Stick 9-way accuracy | 0.359 | 0.365 | **0.384** | 0.265 |
| Whole input, first guess | 0.254 | 0.259 | **0.281** | 0.185 |
| Whole input, top 5 | 0.476 | 0.485 | 0.520 | 0.515 / 0.530 |
| `jump` PR-AUC | | 0.119 | **0.297** | 0.077 |
| `attack` PR-AUC | | 0.142 | 0.159 | 0.109 |
| `special` PR-AUC | | 0.158 | 0.178 | 0.118 |
| `shield` PR-AUC | | 0.379 | **0.462** | 0.115 |

Each prior here is the better of those from the two train sets. For the top 5, the independent one comes first.

- **Does the top 5 beat the prior now? On answered frames yes, on every stage. Over all frames it beats the old, independent prior and ties with the fair one.** On `0x3` and `0x0` it wins, on `0x15b` and `0x16a` it is just below, and on `0x6b`, where coverage is lowest, clearly below.
- **What is left is silence.** Answer each silent row with the prior of train, and the top 5 is right in 60.2%, the first guess in 31.1%. The verifier should do that: a prior is a better first try than nothing. It is not video evidence, so it is not in the tables.
- On answered frames, all gains over the second pilot are outside chance over the 12 games (resampling stretches of 5 seconds). On `0x15b` alone, `special` is not: −0.010 to +0.063.
- Hitstun is still covered less than other states, 73%, and `helpless` least, 53%.
- Crops are off by 1.7 units sideways and 2.6 in height in the median, 7.6 and 9.3 in the worst tenth.

| Cost | |
|---|---|
| Tracking 12 videos, two to six at once | 21 minutes |
| Crops, 84 matches, one to four workers, beside the tracking | 25 minutes |
| Two training runs side by side, 5 threads each | 6.5 minutes |
| Placing, cutting, and proposing for 12 videos with both models, then scoring | 6.7 minutes |
| ONNX in OpenCV against PyTorch, 32 test crops | at most 3.8e-6 apart (limit 1e-3) |

## First pilot in a real engine

`MgptMatchEnvBackend` puts one match of the private `mgpt-core` engine behind `SimulatorBackend`. `bundle_from_observations` turns the rows of the readers into one row per fighter and engine frame:

- **Nothing is filled in.** A frame that no reader looked at, a repeated picture, and a fighter who was not found are blind rows. At 30 pictures per second, every second frame is blind.
- **Places become stage units**: `x = rel_x * ledge_x` and `y = -rel_y * 2 * ledge_x - tag_height_world`. The tracker follows the tip of the tag, 16 units above the feet, where the engine has its origin.
- The state is that of the proposal for this very frame, with its probability as confidence. Damage and stocks come from the HUD.

### What was run

- **Three stretches of 120 frames from two rendered human matches on `0x6b`**, the stage that the engine starts on. Neither match was in any split of the tracker or of the proposals, and neither is held out.
- **One fighter, not two.** No rendered match at hand has two fighters that the local engine build can play. The opponent is a bystander who does nothing, out of the way. So telemetry chose stretches where neither fighter is hit: every one in these matches that starts from standing on the deck, with at least 9 units between the two. No reader's result was looked at for this.
- **Video only, but for the start**: place, damage, and facing of the frame before. Tracker at 30 pictures per second, HUD at 15, proposals in every frame. States below a confidence of 0.9 are not used. The tolerance for damage is 1, as the HUD reader gives whole percents.
- Scored in all 360 frames against the telemetry, and for inputs in the 233 frames where one was stored.

### Results

| | Stored inputs, exact | Stored inputs, nine-way | Video, open loop | **Video, closed loop** | No input at all |
|---|---:|---:|---:|---:|---:|
| Distance, mean, stage units | 0.13 | 16.1 | 28.5 | **6.6** | 25.6 |
| Distance, p95 | 0.45 | 60.0 | 91.0 | **18.4** | 79.9 |
| State accuracy | 0.928 | 0.928 | 0.653 | **0.789** | 0.553 |
| Stick 9-way accuracy | | 1 | 0.468 | **0.455** | 0.305 |
| All five buttons right | | 1 | 0.635 | **0.588** | 0.429 |
| F1 of held buttons | | 1 | 0.528 | **0.474** | 0 |

Distance, mean, per stretch:

| | Stored inputs, exact | Stored inputs, nine-way | Video, open loop | **Video, closed loop** | No input at all | Readers alone | Unresolved |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 0.40 | 0.40 | 32.5 | **5.7** | 19.0 | 7.0 | 89% |
| B | 0.00 | 47.7 | 44.4 | **6.4** | 54.4 | 1.9 | 55% |
| C | 0.00 | 0.28 | 8.7 | **7.7** | 3.4 | 7.1 | 57% |

- **The engine is not the problem.** With the stored inputs it stays within 0.46 units of the match in every frame, and two of the three stretches are exact. The state is below 1 only because a button was already held when stretch A begins. Told so, the engine has every state right.
- **The loop does what it was built for: it stops the drift.** Without it, one wrong dash moves everything after it.
- **It does not read inputs better.** Stick and buttons agree with the stored ones about as often as before, or a little less. Many inputs lead to much the same path, and the search takes one of them. A path that looks right is no evidence for its inputs.
- **On stretch C, doing nothing is better than both.** The fighter hardly moves there, and the tracker sees him 7 units to the left of where he is.
- **67% of the frames are unresolved**, in 25 of 37 searched windows. 24% are ambiguous. No stretch is fully verified.
- **The largest error is the tracker's stage.** On `0x6b` often only one ledge is in view, and the width of the stage is carried on from before. Two of the three stretches are then off by 5 to 7 units sideways, more than the tolerance of 3, so the search follows the error. With the true places and states in the same number of frames, which is *not* video only, the distance is 3.0 units, and 37% of the frames are unresolved.
- **Nine directions at full tilt are too few.** The stored inputs, rounded to them, end up 48 units off in stretch B, which is full of dashes. The search can only make up for that with other inputs. That alone caps how many true inputs it can find.
- **Tap jump was switched off**, although the players had it on, because a diagonal at full tilt would jump where theirs did not. With it on, the closed loop is 6.5 units off and unresolved in 67%. Stored inputs led to this choice, and to the bystander's place, before any result from video was seen.

| Cost, on a CPU | |
|---|---|
| Reading three stretches at once, one thread each, from the start of the video | 3.8 minutes |
| Proposals for 720 rows | 19 seconds |
| Search: 309,152 engine steps | 29 to 37 seconds |
| Memory, engine and search | at most 1.3 GiB, 3 MiB per snapshot |

**Six seconds of one fighter who is never hit are a first sign and not a benchmark.** Hits, two fighters at once, other stages, and compressed footage are untested in the engine.

## Second pilot in the engine: tilts, and the offset at the start

Two changes, both off unless asked for. Without them the first pilot comes out again to the last digit.

- **`VerifierConfig.analog()` searches 25 sticks, not nine.** Each axis can also be at 0.45, alone or with the other axis full or at 0.45. The search also tries the proposal's own `stick_xy`, tries "nothing at all" in every window, and pays three times as much for each change of input.
- **`bundle_from_observations(..., initial_world_pos=...)` takes the tracker's error at the start off the whole stretch.** It uses the known start and the first sighting within 5 frames, and nothing later. A sighting more than 12 units away is passed over. Cut down to 12, it would still move everything by 12.

### Which tilts matter

Stored inputs, rounded to a grid and replayed. Nothing of a video is in this. Distance, mean / p95:

| | A, B, C | B alone | A, B, C with tap jump on |
|---|---:|---:|---:|
| Nine directions, full tilt | 16.1 / 60.0 | 47.7 | 27.2 / 91.5 |
| The nine, and the same at half tilt | 15.7 / 58.7 | 46.5 | 28.0 / 118.9 |
| **25 sticks: each axis 0, 0.45, or 1** | **0.39 / 1.9** | **0.68** | **0.39 / 1.9** |
| Exact stored inputs | 0.13 / 0.45 | 0.00 | |

- **Half tilts were not what was missing.** Alone they gain next to nothing. Fewer than 1 in 20 stored sideways sticks are at half tilt or below.
- **What was missing is "full to the side and a little up or down".** Nine directions turn that into a diagonal with 0.71 on each axis. That is too little to dash, and enough to jump with the stick. Stretch B is full of such dashes.
- So tap jump no longer has to be switched off for stored inputs.

### Results

A, B, and C are the stretches of the first pilot, and were used for development: six variants of the settings were tried once, came out between 3.5 and 5.1 units, and the settings stayed as first written. **D and E are new**, from a match in no split and not in the first pilot. They were opened once, after the code was frozen. The opponent was let as near as 7 units in E, so that there was a second one.

| Video only | A, B, C: first pilot | **A, B, C: now** | D: first pilot | **D: now** | E: first pilot | **E: now** |
|---|---:|---:|---:|---:|---:|---:|
| Distance, mean, open loop | 28.5 | 28.5 | 67.3 | 67.3 | 52.4 | 52.4 |
| **Distance, mean, closed loop** | 6.6 | **4.0** | 3.9 | **2.7** | 58.6 | 44.3 |
| Distance, p95, closed loop | 18.4 | **15.2** | 18.7 | **10.6** | 101.5 | 80.8 |
| *Distance, mean, no input at all* | *25.6* | *25.6* | *3.6* | *3.6* | *31.7* | *31.7* |
| Unresolved frames | 67% | **54%** | 49% | **42%** | 98% | 92% |
| State accuracy | 0.789 | 0.800 | 1.000 | 1.000 | 0.892 | 0.875 |
| Stick 9-way accuracy | 0.455 | 0.412 | 0.653 | 0.408 | 0.719 | 0.544 |
| Stick, mean error of x | 0.638 | 0.577 | 0.367 | 0.274 | 0.420 | 0.562 |
| Stick, mean error of y | 0.326 | 0.329 | 0.232 | 0.319 | 0.076 | 0.076 |
| All five buttons right | 0.588 | 0.618 | 0.449 | 0.531 | 0.351 | 0.351 |
| F1 of held buttons | 0.474 | 0.510 | 0.045 | 0.000 | 0.301 | 0.301 |
| Engine steps | 309,152 | 266,062 | 94,742 | 66,310 | 113,953 | 100,559 |
| Search, seconds | 27 | 23 | 10 | 6 | 12 | 8 |

Each change alone, distance of the closed loop, mean:

| | A | B | C | A, B, C | D | E | Unresolved, A, B, C |
|---|---:|---:|---:|---:|---:|---:|---:|
| First pilot | 5.7 | 6.4 | 7.7 | 6.6 | 3.9 | 58.6 | 67% |
| Offset only | 6.4 | 7.1 | 3.5 | 5.7 | 3.1 | 63.9 | 55% |
| Tilts and a calmer search only | 7.1 | 1.7 | 7.7 | 5.5 | 3.7 | 56.1 | 53% |
| **Both** | **4.9** | **2.9** | **4.3** | **4.0** | **2.7** | **44.3** | **54%** |
| *No input at all* | *19.0* | *54.4* | *3.4* | *25.6* | *3.6* | *31.7* | |
| Both, tap jump on | 4.9 | 2.9 | 4.3 | 4.0 | 4.7 | 44.3 | 54% |

- **The path is closer in all five stretches. The inputs are not read better.** The direction of the stick agrees *less* often with the stored one than before. With more sticks to choose from, more of them lead to the same path.
- **E is a failure of the tracker, and stays one.** Within the first 21 frames both fighters jump by about 125 units at once: the stage was lost. No offset at the start can mend that, and doing nothing is better than either search there. A jump of both fighters at once is easy to notice, and such readings should be refused.
- **Stretch C is much better, and still worse than doing nothing** (4.3 against 3.4).
- **The tracker's error is not constant.** In A it goes from −8 units over +1 back to −9 within two seconds, in C from −8 to −11 to −1. Taking off the first error brings the readings of A, B, and C from 5.3 to 3.8 units, not to zero. That one sighting also brings its own slip in height along.
- **With the true places and states, which is not video only**, A, B, and C go from 3.0 to 1.8 units, and from 37% to 25% unresolved. D and E go from 1.3 to 2.3 units, so the calmer search is not better everywhere.
- **Small changes move single stretches by about 2 units.** Tap jump alone takes D from 2.7 to 4.7. Five stretches of two seconds do not settle differences of that size.

Each search stays below 1.3 GiB. Reading the two new stretches took about a minute.

## Third pilot in the engine: common-mode jump guard and proposal-guided tie-breaking

Two opt-in additions, both off by default so v1 and v2 reproduce bit for bit:

- **`bundle_from_observations(..., reject_stage_jumps=True)` (`filter_stage_jumps`)** causally masks stage-lock snaps (both fighters shifting together by a large common-mode delta while keeping small relative separation), single-seat unphysical teleports, and wildly off-stage on-screen coordinates to `None`, keeping HUD readings intact. It stays masked during sustained stage loss, resumes on snap-back, and recovers from unconfirmed frame-0 glitches.
- **`VerifierConfig.analog_guided()`** adds continuous proposal `stick_xy` L2 affinity (`stick_affinity_nats=2.0`), adjacent-frame stick smoothness (`stick_smoothness_nats=1.5`), and near-equal-residual tie-breaking (`tie_break_slack=2.0`) on top of `VerifierConfig.analog()`. Gentle causal EMA drift tracking was tested on development stretches A–C and rejected because it degraded both video-only B and oracle-position runs.

Tuned strictly on development stretches A–C and synthetic unit tests, then frozen before scoring D and E once:

| Video only | A, B, C: v1 | A, B, C: v2 | **A, B, C: v3** | D: v1 | D: v2 | **D: v3** | E: v1 | E: v2 | **E: v3** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Distance, mean, closed loop | 6.6 | 4.0 | **2.9** | 3.9 | 2.7 | **3.6** | 58.6 | 44.3 | **52.4** |
| Distance, p95, closed loop | 18.4 | 15.2 | **12.1** | 18.7 | 10.6 | **18.5** | 101.5 | 80.8 | **79.9** |
| Unresolved frames | 67% | 54% | **39%** | 49% | 42% | **49%** | 98% | 92% | **0%** |
| State accuracy | 0.789 | 0.800 | **0.897** | 1.000 | 1.000 | **1.000** | 0.892 | 0.875 | **0.458** |
| Stick 9-way accuracy | 0.455 | 0.412 | **0.433** | 0.653 | 0.408 | **0.571** | 0.719 | 0.544 | **0.447** |
| Stick, mean error of x | 0.638 | 0.577 | **0.574** | 0.367 | 0.274 | **0.166** | 0.420 | 0.562 | **0.859** |
| Stick, mean error of y | 0.326 | 0.329 | **0.313** | 0.232 | 0.319 | **0.299** | 0.076 | 0.076 | **0.085** |
| All five buttons right | 0.588 | 0.618 | **0.614** | 0.449 | 0.531 | **0.633** | 0.351 | 0.351 | **0.447** |
| Engine steps | 309,152 | 266,062 | **231,215** | 94,742 | 66,310 | **81,321** | 113,953 | 100,559 | **360** |
| Search, seconds | 30.4 | 24.8 | **19.7** | 10.9 | 7.0 | **8.0** | 11.9 | 9.4 | **0.0** |

- **Jump guard**: zero false positives across A, B, C, and D (239/239 frames kept). On E it masked 52/58 corrupted frames after the stage-lock snap, dropping kept-frame reader error from 102.8 to 5.1 units and avoiding 100k wasted search steps (leaving E as an honest open-loop rollout after frame 12 rather than chasing a 125-unit phantom teleport).
- **Stick tie-breaking**: on A–C, mean error dropped 4.0 to 2.9 (stretch C fell from 4.3 to 2.0, beating doing nothing at 3.4), unresolved fell 54% to 39%, state accuracy rose 0.800 to 0.897, and stick-9 recovered 0.412 to 0.433. On fresh D, stick-9 surged 0.408 to 0.571, `lx` MAE dropped 0.274 to 0.166, and all-five-buttons rose 0.531 to 0.633, with mean distance trading 2.7 to 3.6 (still below v1's 3.9).

## Fourth pilot: two-fighter interactive closed loop in the real engine

Both fighters reconstructed **simultaneously** (`seats=(0, 1)`) in the real Rust engine across three 120-frame stretches of one real match (`720` fighter-frames pooled: neutral spacing, a close-quarters combo/hit exchange, and a low-coverage stress stretch; development data, not a sealed test).

Three targeted upgrades landed from this pilot:

- **`Tolerance(damage_integer_floor=True)`**: video HUD damage readers emit floored integers (`134.83 -> 134`). Measuring continuous distance to `[obs, obs + 1)` eliminates permanent sub-1% neutral discrepancies while keeping `>= 1%` hit detection intact.
- **Proximity-gated two-fighter cross-seat edits (`cross_seat_proximity=25.0`) + zero-improvement guard**: enables opponent-seat retries during close-quarters exchanges even before damage diverges, while requiring pure opponent-seat edits to strictly reduce the failing seat's own residual rather than winning on prior cost alone.
- **Pure Python/NumPy `mgpt_backend.py` + `held_inputs` pre-start**: deferred OpenCV imports allow running inside `cv2`-free engine virtual environments, and `place_fighters(..., held_inputs=...)` seeds `prev_pad` edge-trigger memory before frame 0.

| Pooled (both seats, 720 fighter-frames) | Open loop | No input | Default tol (`dmg=0.15`) | Floor HUD (`prox=None`) | **Floor HUD + guarded `prox=25`** |
|---|---:|---:|---:|---:|---:|
| Distance, mean (stage units) | 21.30 | 14.02 | 9.74 | 9.13 | **9.12** |
| Distance, p95 | 57.80 | 39.65 | 35.70 | **28.41** | 29.92 |
| Damage MAE (%) | 2.83 | 2.65 | 2.65 | **2.42** | **2.42** |
| State accuracy | 0.701 | 0.744 | **0.803** | 0.756 | 0.753 |
| Stick 9-way accuracy | 0.342 | 0.482 | **0.525** | 0.493 | 0.479 |
| All five buttons right | 0.653 | 0.662 | **0.671** | 0.632 | 0.636 |
| Unresolved frames | — | — | 71.5% | **51.7%** | 57.9% |
| Engine steps | 360 | 360 | 518,524 | 401,596 | **360,963** |
| Search, seconds | 26.1 | 23.4 | 78.1 | 74.8 | **35.4** |

- **Neutral stretch:** bit-exact two-fighter oracle floor (`0.00 / 0.00` MAE/p95 on both fighters); guarded `analog_guided()` dropped pooled neutral error to **`5.96`** stage units (`90.0%` state, `74.6%` all-5-buttons) in `12.0 s`.
- **Own-seat residual guard (`passes()`):** requiring pure opponent-seat edits to strictly reduce the *failing seat's own* residual eliminated all bogus cross-seat accepts (`0` across all stretches), dropping pooled both-seat MAE further to **`8.76`** (`76.7%` state, `65.6%` all-5-buttons, `34.4 s`, `518.9 MiB` peak RSS).
- **Extended 160-frame real-hit discovery (`2` hit-exchange stretches, `640` fighter-frames pooled, `520.7 MiB` peak RSS, `45.6 s` total):** extending windows past the HUD hit-flash so post-hit damage settles allowed `ClosedLoopReconstructor` to **synthesize the missing attack/special inputs from video alone**:
  - Pooled across both hit exchanges, closed loop cut position MAE from **`63.42` (open loop) / `34.07` (no input) → `11.07`** (`p95 236.93 → 28.39`), cut damage MAE **`3.38% → 1.63%`**, lifted state accuracy **`54.1% → 74.8%`**, and lifted stick-9 **`40.0% → 62.2%`**.
  - On the clean grounded hit exchange (zero attack buttons in open-loop proposals across the hit window), closed loop synthesized a 3-frame attack press + opponent shift that **landed the real hit just `+2` frames from ground truth** (`+1` frame from oracle, `16` frames *before* the HUD even updated!), cutting defender position MAE **`136.44 → 14.66`** (`9.3×`) and damage MAE **`6.54% → 1.61%`**.
  - On the multi-hit exchange, cross-seat damage search recovered both the early projectile ticks (`special`) and the main heavy hit (`attack`, final damage `74.08%` vs `71.16%` true), cutting victim position MAE **`46.24 → 7.66`** (`6.0×`).
- **Snapshot memory:** pooling full `MatchEnv` instances uses `~7.2 MiB` per snapshot; capping `max_lookback_frames=28` keeps peak RSS at `518–1,311 MiB` (moving `_Pool` to `mgpt_py.Snapshot` once exposed on `MatchEnv` will reduce this ~220×).

## Fourth pilot: 9 stages, `res_conv` backbone, and `u60` end-to-end video-only (`2027-01-02`)

Scaling training from 60 matches (5 stages, `17,406` rows) to **145 matches across 9 stages (`40,318` rows, including Hollow Bastion and two dark stages)**, upgrading the network to the new **`res_conv` residual CNN** (`1.23M` params, identical ONNX I/O contract, OpenCV 5.1.0 parity `3.8e-6`) with `--photometric-jitter`, and pairing it with the new **60-stage `u60` tracker** lifts **every single metric strictly above zero** across all 18 held-out 9-stage test matches (`85,988` pure video-only rows, `61,431` stored, **`85.6%` coverage**; 12 original 5-stage + 6 Wave-2 4-stage matches):

| Split (pure video-only, `u60` tracker) | Model | Coverage | State Acc / F1 | Stick-9 / MAE | Top-1 / Top-5 (covered) | Top-5 overall (`sil=0`) vs joint prior | `jump` AP | `attack` AP | `special` AP | `shield` AP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **All 9 stages (`18` matches, `85,988` rows)** | `conv4` (5-stage) | 85.6% | 77.7% / 0.578 | 47.1% / 0.373 | 33.7% / 61.5% | 52.5% vs 52.7% | 0.374 | 0.221 | 0.164 | 0.529 |
| | **`res_conv` (9-stage)** | **85.6%** | **83.5% / 0.666** | **49.1% / 0.351** | **35.2% / 63.8%** | **54.4% vs 52.7%** | **0.430** | **0.252** | **0.224** | **0.572** |
| **Orig 5 stages (`12` matches, `51,310` rows)** | `conv4` (5-stage) | 85.1% | 79.6% / 0.584 | 47.0% / 0.373 | 33.8% / 62.0% | 52.8% vs 52.1% | 0.375 | 0.233 | 0.172 | 0.518 |
| | **`res_conv` (9-stage)** | **85.1%** | **83.0% / 0.665** | **48.7% / 0.354** | **35.1% / 63.9%** | **54.4% vs 52.1%** | **0.439** | **0.262** | **0.225** | **0.560** |
| **Wave-2 4 stages (`6` matches, `34,678` rows)** | `conv4` (5-stage) | 86.4% | 74.9% / 0.569 | 47.1% / 0.374 | 33.4% / 60.8% | 52.0% vs 53.7% | 0.375 | 0.205 | 0.157 | 0.547 |
| | **`res_conv` (9-stage)** | **86.4%** | **84.2% / 0.665** | **49.6% / 0.347** | **35.4% / 63.7%** | **54.4% vs 53.7%** | **0.423** | **0.237** | **0.226** | **0.588** |

- **24 / 24 bootstrap 95% CIs (`res_conv` 9-stage minus `conv4` 5-stage, across all 8 metrics × all 3 splits) are strictly positive above zero** (on all 18 matches: state `+5.8%` `[+5.3%, +6.4%]`, stick `+2.1%` `[+1.7%, +2.6%]`, top-5 `+2.3%` `[+1.9%, +2.7%]`, jump `+0.056` `[+0.046, +0.069]`, attack `+0.030` `[+0.020, +0.041]`, special `+0.060` `[+0.049, +0.071]`, shield `+0.043` `[+0.034, +0.054]`).
- **Even with every silent frame counted as wrong, pure video-only Top-5 whole input (`54.4%`) now strictly beats the strong joint prior (`52.1%–53.7%`) on every split**, closing the gap noted in the earlier 5-stage pilot.
- **Rare states are now learned:** on the 18-match oracle test (`5,281` crops, `ECE = 0.026`), `grounded` reaches `0.900` F1, `shielding` `0.870`, `airborne` `0.846`, `ledge_hang` `0.830`, and `hitstun` `0.595`.

## Limits

- **In the first pilot, and in all "telemetry" columns, the crops know where the fighter is.** Telemetry places them, with noise of 0.8 units sideways and 1.5 in height, constant over a window and across the crops of one camera. A real tracker also loses fighters and swaps them. The context (`x`, `y`, ledges, opponent) comes from the same source. These are scores of inverse dynamics behind a good tracker, **not of video to inputs from end to end**.
- **With crops from telemetry, only frames with a camera count.** Close zooms, where the stage map finds no camera, are left out, and so are fighters outside the picture or out of play. `dead_or_standby` never occurs in the crops: that state must come from the KO reader.
- **With several stages, time order holds within each stage only.** Some train matches of one stage are younger than test matches of another. No match is in two splits.
- **Renders, five stages.** Recompiled renders are cleaner than broadcasts: no compression to speak of, no overlay, every frame shown. At 30 pictures per second, half of the window is missing.
- **Matches are apart, people may not be.** The same player can be in train and test.
- **The test matches are development data.** The tracking experiment on this stage used the same four. Nothing here was tuned on them, but they are not a sealed benchmark.
- **The coupling is one table for all frames.** It knows that "neutral, no button" is rare, not that a shield is rarer in the air.

## Next

1. Answer silent frames with the prior of train as explicit, marked candidates, and close the remaining 16%, above all on `0x6b`.
2. Refuse readings where both fighters jump at once, and follow the tracker's offset as it drifts: from both ledges in view, or from the engine's own place wherever a window was cleared. Then repeat the engine pilot on many more stretches, with both fighters and with hits.
3. Score first frames of presses on their own. They decide whether a replay stays in step.
4. Train `offline_bidir` and `causal` on the new data with the new recipe, over several seeds. Only that tells what the wide window is worth.
5. More train matches. Validation loss was still falling, and specials and grabs are rare. A target for "was an input stored" is known in every frame.

## Run it

Everything written here is footage or telemetry: use a private folder. Folders that Git would track are refused.

```bash
python -m smash_vl.m3.inverse_dynamics extract --manifest M.json --split train --out $OUT/data   # also val, test
python -m smash_vl.m3.inverse_dynamics train --data $OUT/data --window-mode offline_bidir --out $OUT/run

# The wide window: add it to extract, for train, val, and test. The second pilot trained with:
python -m smash_vl.m3.inverse_dynamics extract --manifest M.json --split train --sites 84 --noise 2.0 3.5 --window-modes causal offline_bidir offline_vod --out $OUT/data
python -m smash_vl.m3.inverse_dynamics train --data $OUT/data --window-mode offline_vod --epochs 8 --motion steps_and_first --positive-weight 2 --hide-opponent 0.3 --out $OUT/run

# Five stages: a manifest with `stages`. The third pilot cut and trained with (64 sites on `0x6b`, where the camera is found less often; validation and test: --sites 30 and 60 with the default actions and noise):
python -m smash_vl.m3.inverse_dynamics extract --manifest M.json --split train --sites 42 --actions 1 5 9 13 --noise 2.0 3.5 --carry-camera --window-modes offline_vod --out $OUT/data
python -m smash_vl.m3.inverse_dynamics train --data $OUT/data --window-mode offline_vod --epochs 12 --shift 3 --motion steps_and_first --positive-weight 2 --hide-opponent 0.3 --time-budget 720 --threads 5 --out $OUT/run

# A whole video, from its pictures alone
python -m smash_vl.m3.inverse_dynamics propose game.mp4 --tracker tracker.onnx --model $OUT/run/offline_vod.onnx --source-id game --out $OUT/proposals.jsonl
```

`extract` writes `causal` and `offline_bidir` unless `--window-modes` says otherwise, always on the same actions. `load_manifest` describes the manifest, for one stage or several, and refuses held-out matches, other stages, and splits out of time order. Only `train` needs PyTorch. `propose` wants 60 pictures per second and refuses other videos.
