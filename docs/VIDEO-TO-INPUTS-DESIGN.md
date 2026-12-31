# Video to Controller Inputs: Proposals and a Closed Loop

*Written 2026-12-31. Code: `src/smash_vl/m3/inverse_dynamics.py`. The proposal model and the verifier's interface exist. The engine and the search do not.*

## Verdict

- **The pilot beats the priors, but its proposals are far from usable inputs.** On four matches kept apart, the nine-way stick is right in 43% of the stored frames, against 22% for always naming the commonest direction. Coarse state is right in 76%, against 43%.
- **Seeing two frames ahead did not help yet.** `offline_bidir` and `causal` score alike. The later frames should tell more, but this pilot does not show it.
- **Jumps and attacks are hardly better than guessing.** Shields and specials are found clearly above their base rate.
- **The network learns 3,440 crops by heart after about six epochs.** More data comes before a larger model.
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
| Crops placed by a video tracker | not done: the pilot uses telemetry |

## Which frames may be seen

Frame `f` counts fight frames. The action of `f` changes the state of `f` itself: in the paired data, a jump press and the first jump-squat frame have the same number.

| `window_mode` | Pictures | Place of the crop | State head names | For |
|---|---|---|---|---|
| `causal` | `f-5 … f-1` | `f-1` | the state of `f-1` | live use, policy priors |
| `offline_bidir` | `f-2 … f+2` | `f` | the state of `f` | recorded video |

- **`causal` predicts what a player will do. `offline_bidir` reads what the player did.** For a recording the second is allowed, and it should be the easier question: `f` to `f+2` show the jump squat, the dash, or the shield that the action caused. The pilot has not confirmed that yet.
- In causal mode nothing at all comes from `f` or later: no picture, no position, and no camera. A test gives every frame its own brightness and reads the frame numbers back from the crops.
- The mode is stored in every dataset, model, and proposal. `load_dataset` refuses files of the other mode. `state_frame` in each proposal says which frame its state belongs to, because it differs between the modes.
- Do not compare the state scores of the two modes as if they were one task. The action scores can be compared: both modes are cut from the same actions.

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

## The pilot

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

## Limits

- **The crops know where the fighter is.** Telemetry places them, with noise of 0.8 units sideways and 1.5 in height, constant over a window and across the crops of one camera. A real tracker also loses fighters and swaps them. The context (`x`, `y`, ledges, opponent) comes from the same source. These are scores of inverse dynamics behind a good tracker, **not of video to inputs from end to end**.
- **Only frames with a camera count.** Close zooms, where the stage map finds no camera, are left out, and so are fighters outside the picture or out of play. `dead_or_standby` never occurs in the crops: that state must come from the KO reader.
- **Renders, one stage.** Recompiled renders are cleaner than broadcasts: no compression to speak of, no overlay, every frame shown. At 30 pictures per second, half of the window is missing.
- **Matches are apart, people may not be.** The same player can be in train and test.
- **The test matches are development data.** The tracking experiment on this stage used the same four. Nothing here was tuned on them, but they are not a sealed benchmark.
- **Entropy treats stick and buttons as independent.** They are not, so the joint candidates are only roughly calibrated.

## Next

1. Put the crops where the video tracker is, and score again. This is the number that matters.
2. Connect an engine to `InputReplayer`, and measure how many stretches of 60 frames are reproduced with `top_1`, `top_5`, and with retries.
3. Score first frames of presses on their own. They decide whether a replay stays in step.
4. More matches and stages, and a target for "was an input stored", which is known in every frame.

## Run it

Everything written here is footage or telemetry: use a private folder. Folders that Git would track are refused.

```bash
python -m smash_vl.m3.inverse_dynamics extract --manifest M.json --split train --out $OUT/data   # also val, test
python -m smash_vl.m3.inverse_dynamics train --data $OUT/data --window-mode offline_bidir --out $OUT/run
```

`extract` writes both modes at once. `load_manifest` describes the manifest and refuses held-out matches, other stages, and splits out of time order. Only `train` needs PyTorch.
