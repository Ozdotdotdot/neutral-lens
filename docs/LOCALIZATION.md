# Automatic HUD Localization

*Measured 2026-12-27 on sections of 15 public videos (23 clips). The footage was used in a temporary directory and deleted. No footage, crops or game artwork are stored in this repo.*

`smash_vl.readers.localize` finds the 16:9 game picture in a stream frame, so nobody has to type `--crop x,y,w,h` by hand. It returns `full`, `crop`, or `unknown`. It is for 1v1 only, uses pixels only, and draws its own `%` and colon shapes in code.

```python
from smash_vl.readers.localize import localize_frames, localize_video

result = localize_video("set.mp4")          # 40 evenly spaced frames
if result.mode == "unknown":
    print(result.why, result.meta["candidates"])
else:
    geometry = result.geometry              # pass to any reader
```

It is not wired into the CLI yet.

## How it works

1. **Prepare.** Take the red channel and resize to 1280 wide. Damage numbers go from white to dark red, and red is the channel where the `%` stays bright. Blank frames are dropped.
2. **Fast path.** Look for both `%` signs and the timer colon within 8 px of their full-frame positions. If at least 60% of frames fit one box, stop here.
3. **Overlay search**, on the frames step 2 did not explain:
   - Find `%`-like spots at about 10 sizes, for scales 0.45 to 1.0.
   - Pair spots on the same line. Their distance gives the scale and their position gives the offset.
   - Keep a pair only if its box is inside the frame and the colon is within 4 px of where that box predicts it. The colon is in the opposite corner, so a chance match is unlikely.
4. **Vote.** Take the box that the most frames propose, within 5 px at every edge.
5. **Refine.** Measure the three marks again in every frame, take the median position of each, and fit the box to them. The result is sub-pixel.
6. **Decide.** Accept only when all of these hold; otherwise return `unknown`:
   - At least 25% of the non-blank frames agree, or at least 6 frames, and never fewer than 3.
   - Each of the three marks is seen in at least a quarter of the agreeing frames.
   - No second box has half as many agreeing frames as the best one.

A frame agrees when at least two of the three marks are found and fit the box within 1.6 px.

`crop_box` is rounded to whole pixels. `geometry` keeps the exact box. `confidence` is the mean match score, reduced when few frames agree; it is not a calibrated probability.

### `%` spacing is 493.4 px, not 494

`ssbu_1v1_clean_v1.json` puts the two `%` boxes 494 px apart, but those corners are rounded. Measured below one pixel on four full-frame broadcasts, the spacing is 493.3–493.5 px. The ink edges in [HUD-LAYOUTS.md](HUD-LAYOUTS.md) also differ by 493. Using 494 would make every box about 1.6 px too narrow at 1280 wide, so this module keeps its own sub-pixel centres. A test checks that they stay within 1 px of the layout's box centres.

## Results on real broadcasts

The sources were 720p, except GOML at 854×470. Boxes are `x, y, w, h` in source pixels.

### Full frame

| Broadcast | Result | Fitted box | Frames agreeing |
|---|---|---|---|
| [Frostbite 2020](https://www.youtube.com/watch?v=9H0-j0NoyXE) | `full` | -0.1, 0.1, 1279.8, 719.9 | 26 / 39 |
| [Smash Factor 9](https://www.youtube.com/watch?v=P5X5UZi52y4) | `full` | 0.1, 0.1, 1279.7, 719.8 | 20 / 39 |
| [Sumapa 246](https://www.youtube.com/watch?v=UtFNXP0eMUk) | `full` | 0.0, 0.0, 1279.7, 719.8 | 31 / 38 |
| [UKIE Circuit](https://www.youtube.com/watch?v=h0xXfbnj2mY) | `full` | 0.2, 0.1, 1279.7, 719.8 | 33 / 39 |
| [ATKO 22](https://www.youtube.com/watch?v=3mvTAS12NcM) | `full` | -0.1, 0.0, 1279.8, 719.9 | 20 / 38 |
| [The Grind 78](https://www.youtube.com/watch?v=I3FUf_Cenq0) | `crop` | 0.7, 0.1, 1284.4, 722.5 | 39 / 39 |

The first four supplied the `%` centres, so their near-perfect boxes are not independent evidence. ATKO 22 was not used for that.

The Grind looks full-frame but is enlarged by 0.3%, so its right edge is cut off by about 5 px. The localizer reports a box slightly larger than the frame. This is intended: it puts the HUD where the readers expect it.

### Shrunk inside an overlay

"True edge" was measured without the localizer. Inside the game the picture changes over time, outside it does not, and the edge is where that change reaches half its height. Edges on or near the frame border could not be measured this way.

| Broadcast | Scale | Localized box | True edges measured | Largest difference |
|---|---|---|---|---|
| [CWA Wifi Weekly 19](https://www.youtube.com/watch?v=Q78IF9W6Bxw) | 0.88 | 76.2, 85.7, 1127.6, 634.3 | left 75.95, right 1204.04, top 85.30 | 0.4 px |
| [Portland vs Ludington](https://www.youtube.com/watch?v=tatnZAb-Hus) | 0.80 | 0.3, 0.0, 1020.1, 573.8 | right 1020.71, bottom 574.05 | 0.4 px |
| [Westview Varsity](https://www.youtube.com/watch?v=jC7CdHoGrxg) | 0.96 | 25.4, 14.8, 1228.4, 691.0 | left 25.20, right 1254.08, top 14.64, bottom 706.04 | 0.3 px |
| [GOML 2019 highlights](https://www.youtube.com/watch?v=rKsYbFX67Wg) | 0.98 | 9.5, 0.0, 834.8, 469.6 | right 844.42 | 0.1 px |

In two overlays the stream draws a border over the outer few pixels of the game, so its true edge cannot be seen. The visible opening is 2–6 px smaller than the localized box on each side:

| Broadcast | Scale | Localized box |
|---|---|---|
| [TomteSmash 2022](https://www.youtube.com/watch?v=vN_uVLeuMBY), shrunk scene only | 0.76 | 24.7, 85.5, 975.0, 548.4 |
| [UBC Weekly 110](https://www.youtube.com/watch?v=yyM7DwSsP4E), left setup | 0.49 | 12.1, 106.3, 622.1, 349.9 |

For all six overlays we also straightened the picture with the localized box and measured the timer digits, which the localizer never uses. Their median edges were within 1 px (canonical) of the values in HUD-LAYOUTS.md. The stock-icon boxes also lined up by eye.

### Real gameplay pasted at a known position

Three of the full-frame clips were shrunk to exact boxes, placed on a busy background, and JPEG-compressed: 640, 832 and 1238 px wide at 720p, and 1498, 1632 and 1920 px wide at 1080p. All 18 cases were found. The worst edge error was 0.4 source pixels.

### Correctly refused

| Input | Result |
|---|---|
| [Glitch 8 doubles](https://www.youtube.com/watch?v=HpKxjxPnCPo), 4 players | `unknown`, no box |
| [European Team Cup](https://www.youtube.com/watch?v=uHSAzrGPeEI), 4 players | `unknown`, no box |
| Westview and CWA, menus and lobby only | `unknown`, no box |
| UBC side stream ([z964UjHmH4U](https://www.youtube.com/watch?v=z964UjHmH4U)), two matches side by side | `unknown`, both boxes in `meta["candidates"]` |
| TomteSmash 2022, section that switches from full frame to overlay | `unknown`, both boxes in `meta["candidates"]` |

There were no wrong boxes on the 23 clips. The thresholds were set before the first run on them and not changed afterwards. But the `%` shape was tuned on the first four full-frame clips and The Grind, and this is a small sample. It is not a benchmark.

## Speed

For 40 frames, single-threaded, on a 12-core desktop that was busy with other work:

| Step | Time |
|---|---|
| Locate, fast path | 0.2–0.5 s |
| Locate, with overlay search | 3–8 s |
| Read 40 frames from a 60 fps 720p file | 15–53 s |

Reading is the slow part, because each seek decodes from the previous keyframe. These times are pessimistic: the machine's load was well above its core count. An idle run was not measured. If time matters, lower `samples`.

## When it fails

- **Two setups, or a layout that changes.** One box per video. If both layouts are common, the answer is `unknown`. If one is rare it is ignored, and frames in that layout will be read with the wrong box. Check `meta["candidates"]`, or run each scene separately.
- **One of two setups is idle.** The active match wins. UBC Weekly 110 returned the left setup because the right one was mostly in menus.
- **Hidden timer or `%`.** All three marks are required. An overlay that covers one of them gives `unknown`.
- **Small games.** Below 0.45 of the frame width nothing is searched, so small previews are ignored. At 0.49 the mean match score can drop to about 0.72, from about 0.88 at full size.
- **Few match frames.** If players, menus or replays fill most of the video, too few frames may agree. Raise `samples`, or pass a section with gameplay.
- **Stretched, tilted or cut-off pictures.** Only upright 16:9 boxes are found. Use `--corners` for webcam footage.
- **More than two players.** Not supported.
- **Not tested on real 1080p files.** The 1080p cases above are enlarged 720p footage.
