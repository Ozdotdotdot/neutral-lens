"""Video-only localization of 1v1 gameplay inside a full or overlaid stream frame.

Pixels in, one `LocalizationResult` out: this module never imports ground-truth
telemetry or game internals, and ships no game artwork. The `%` sign and the timer
colon are matched against simple shapes drawn in code (`percent_template`,
`colon_template`).

Two `%` signs on one line fix the 16:9 game box: their distance gives the scale and
their position gives the offset. The timer colon, far away in the opposite corner, has
to appear where that box predicts it. The answer is the box most sampled frames agree
on, or an explicit `unknown`. If no 16:9 box fits, boxes up to 2.5% wider or narrower
are tried, because some broadcasts stretch the picture a little. See `docs/LOCALIZATION.md`.

The multi-scale `%` voting idea comes from smashscan (MIT, Melee); no code was copied.
"""

from __future__ import annotations

import functools
import math
import pathlib
from dataclasses import dataclass, field
from typing import Iterable, Literal

import cv2
import numpy as np

from smash_vl.geometry import ScreenGeometry

cv2.setNumThreads(1)

MODEL_VERSION = "hud-localize-v1"
LocalizationMode = Literal["full", "crop", "unknown"]

SCREEN = (1280, 720)
# Sub-pixel centres on the canonical 1280x720 plane (pixel edges at whole numbers),
# measured on four full-frame broadcasts. They sit inside the `percent_anchor` and
# `timer.cells.colon` boxes of `ssbu_1v1_clean_v1`, whose corners are rounded.
ANCHORS = np.array([[456.71, 652.21], [950.09, 652.20], [1140.0, 53.0]])
LEFT, RIGHT, COLON = 0, 1, 2
MAX_STRETCH = 0.025  # width over height, relative to 16:9, may be off by this much
MIN_STRETCH = 0.004  # less than this is measuring noise, and the box stays 16:9
SEPARATION = float(ANCHORS[RIGHT, 0] - ANCHORS[LEFT, 0])

# All pixel tolerances below are in 1280-wide analysis pixels.
MIN_PERCENT = 0.60  # correlation needed to call a `%` or colon present
MIN_COLON = 0.60
MIN_PEAK = 0.45  # looser: only proposes candidates
MIN_CONTRAST = 6.0  # grey levels; flatter patches match nothing
MAX_PEAKS = 120
MAX_PAIRS = 60
FIT_ERROR = 1.6  # largest anchor residual within one frame's fitted box
VOTE_RADIUS = 5.0  # corner distance at which two frames propose the same box
FULL_RADIUS = 3.0  # corner distance from the frame edges that still counts as `full`
OVERHANG = 8.0  # how far a box may poke out of the frame (broadcast overscan)
FAST_SHARE = 0.6  # share of usable frames at which the overlay search is skipped
SAME_BOX = 3 * VOTE_RADIUS  # corner distance up to which two boxes show the same game
SAME_STRETCHED = SAME_BOX + MAX_STRETCH * SCREEN[0]  # the same if their stretch may differ
RIVAL_SHARE = 0.5  # a second box with this share of the winner's frames is a conflict
MIN_FRAMES = 3  # never accept on fewer agreeing frames than this


@dataclass(frozen=True)
class LocalizationResult:
    """Where the 16:9 game picture sits in the source frame.

    `crop_box` is `(x, y, w, h)` in source pixels, rounded; `geometry` keeps the
    sub-pixel box. A stretched picture is a `crop` whose box is not quite 16:9, may reach
    past the frame, and has its width factor in `meta["stretch"]`; `scale` is then that of
    the height. `geometry` and `crop_box` are `None` when `mode` is `unknown`.
    """

    mode: LocalizationMode
    geometry: ScreenGeometry | None
    crop_box: tuple[int, int, int, int] | None
    scale: float | None
    confidence: float
    frames_sampled: int
    frames_agreed: int
    why: str
    model_version: str = MODEL_VERSION
    meta: dict = field(default_factory=dict)


# ----------------------------------------------------------------------- templates

_SS = 16  # drawing resolution per output pixel


def _finish(ink: np.ndarray, outline: float, blur: float, size: tuple[int, int]) -> np.ndarray:
    """Bright ink, dark outline, mid-grey surroundings, softened and shrunk to `size`."""
    r = max(1, round(outline))
    ring = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    picture = np.where(ink > 0, 255.0, np.where(ring > 0, 0.0, 90.0)).astype(np.float32)
    picture = cv2.GaussianBlur(picture, (0, 0), blur)
    return cv2.resize(picture, size, interpolation=cv2.INTER_AREA).round().astype(np.uint8)


@functools.lru_cache(maxsize=256)
def percent_template(scale: float) -> np.ndarray:
    """A generic slanted percent sign: two rings and a slash, centred in an odd patch."""
    half = max(3, round(8 * scale))
    n = 2 * half + 1
    k = _SS * scale
    c = n * _SS / 2
    ink = np.zeros((n * _SS, n * _SS), np.uint8)

    def at(x: float, y: float) -> tuple[int, int]:
        return round(c + x * k), round(c + y * k)

    for side in (-1, 1):
        axes = (round(2.0 * k), round(2.65 * k))
        cv2.ellipse(ink, at(side * 3.45, side * 3.05), axes, 15, 0, 360, 255, max(1, round(2.3 * k)))
    cv2.line(ink, at(-4.7, 5.55), at(4.7, -5.55), 255, max(1, round(1.85 * k)))
    return _finish(ink, 3.5 * k, max(0.45 * _SS, 0.73 * k), (n, n))


@functools.lru_cache(maxsize=256)
def colon_template(scale: float) -> np.ndarray:
    """Two stacked squares with a dark outline, centred in an odd patch."""
    half_w, half_h = max(3, round(6 * scale)), max(5, round(12 * scale))
    w, h = 2 * half_w + 1, 2 * half_h + 1
    k = _SS * scale
    cx, cy = w * _SS / 2, h * _SS / 2
    ink = np.zeros((h * _SS, w * _SS), np.uint8)
    for y in (-5.75, 5.75):
        a = (round(cx - 3.2 * k), round(cy + (y - 3.3) * k))
        b = (round(cx + 3.2 * k), round(cy + (y + 3.3) * k))
        cv2.rectangle(ink, a, b, 255, -1)
    return _finish(ink, 2.5 * k, max(0.45 * _SS, 0.7 * k), (w, h))


# ------------------------------------------------------------------------ geometry


# A box is `(x, y, scale, stretch)`: `scale` is that of the height, the width has
# `scale * stretch`. A 16:9 box has stretch 1.


def _fit_box(points: np.ndarray, which: np.ndarray, stretch: float | None = 1.0) -> tuple[np.ndarray, float]:
    """Least-squares box placing `ANCHORS[which]` on `points`, and the largest residual in
    pixels. With `stretch=None` it is fitted too, which takes all three anchors."""
    model = ANCHORS[which]
    if stretch is not None:
        model = model * [stretch, 1.0]
    a, b = model - model.mean(axis=0), points - points.mean(axis=0)
    if stretch is None:
        scales = (a * b).sum(axis=0) / (a * a).sum(axis=0)
        scale, stretch = float(scales[1]), float(scales[0] / scales[1])
    else:
        scales = scale = float((a * b).sum() / (a * a).sum())
    offset = points.mean(axis=0) - scales * model.mean(axis=0)
    error = float(np.abs(scales * model + offset - points).max())
    return np.array([offset[0], offset[1], scale, stretch]), error


def _anchor(box: np.ndarray, k: int) -> np.ndarray:
    return box[:2] + box[2] * ANCHORS[k] * [box[3], 1.0]


def _corners(box: np.ndarray) -> np.ndarray:
    """`(..., 4)` left, top, right, bottom of `(..., 4)` boxes."""
    box = np.asarray(box, float)
    x, y, s, stretch = (box[..., i] for i in range(4))
    return np.stack([x, y, x + s * stretch * SCREEN[0], y + s * SCREEN[1]], axis=-1)


def _distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.abs(_corners(a) - _corners(b)).max(axis=-1)


def _inside(box: np.ndarray, height: int) -> bool:
    left, top, right, bottom = _corners(box)
    # A picture stretched to more than the frame's width has lost its sides.
    side = OVERHANG + max(0.0, box[2] * (box[3] - 1.0)) * SCREEN[0]
    return left >= -side and top >= -OVERHANG and right <= SCREEN[0] + side and bottom <= height + OVERHANG


# ------------------------------------------------------------------------ matching


def _prepare(frame: np.ndarray) -> np.ndarray:
    """Red channel at 1280 wide. Damage numbers go white, orange, red, dark red as they
    rise, so red is the only channel in which the `%` stays bright throughout."""
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(f"frames must be BGR images, got shape {frame.shape}")
    red = frame[..., 2]
    height, width = red.shape
    if width == SCREEN[0]:
        return np.ascontiguousarray(red)
    shape = (SCREEN[0], round(height * SCREEN[0] / width))
    return cv2.resize(red, shape, interpolation=cv2.INTER_AREA if width > SCREEN[0] else cv2.INTER_CUBIC)


def _is_blank(picture: np.ndarray) -> bool:
    return float(picture[::4, ::4].std()) < 4.0


def _peak_offset(low: float, mid: float, high: float) -> float:
    curve = low - 2 * mid + high
    return 0.0 if curve >= -1e-9 else float(np.clip((low - high) / (2 * curve), -0.5, 0.5))


def _locate(picture: np.ndarray, template: np.ndarray, centre: np.ndarray, reach: float, reach_y: float | None = None) -> tuple[float, np.ndarray]:
    """Best match of `template` within `reach` pixels of `centre`: `(score, centre)`."""
    h, w = template.shape
    reach_y = reach if reach_y is None else reach_y
    x0 = math.floor(centre[0] - w / 2 - reach)
    y0 = math.floor(centre[1] - h / 2 - reach_y)
    x1 = x0 + w + 2 * math.ceil(reach) + 1
    y1 = y0 + h + 2 * math.ceil(reach_y) + 1
    x0, y0 = max(x0, 0), max(y0, 0)
    window = picture[y0 : max(y1, 0), x0 : max(x1, 0)]
    if window.shape[0] < h or window.shape[1] < w:
        return 0.0, centre
    response = cv2.matchTemplate(window, template, cv2.TM_CCOEFF_NORMED)
    _, score, _, (px, py) = cv2.minMaxLoc(response)
    if not math.isfinite(score) or window[py : py + h, px : px + w].std() < MIN_CONTRAST:
        return 0.0, centre
    dx = dy = 0.0
    if 0 < px < response.shape[1] - 1:
        dx = _peak_offset(response[py, px - 1], score, response[py, px + 1])
    if 0 < py < response.shape[0] - 1:
        dy = _peak_offset(response[py - 1, px], score, response[py + 1, px])
    return float(score), np.array([x0 + px + dx + w / 2, y0 + py + dy + h / 2])


def _percent_peaks(picture: np.ndarray, scale: float, slack: float) -> np.ndarray:
    """`(x, y, score)` of the strongest `%`-like spots where a box of about `scale`
    could put one."""
    template = percent_template(round(scale, 3))
    n = template.shape[0]
    height = picture.shape[0]
    small, large = scale / slack, min(scale * slack, 1.0 + OVERHANG / SCREEN[0])
    margin = OVERHANG + n / 2 + 1
    # The `%` moves with the box offset, which ranges over what the box leaves free.
    x0 = small * ANCHORS[LEFT, 0] - margin
    x1 = SCREEN[0] - small * (SCREEN[0] - ANCHORS[RIGHT, 0]) + margin
    y0 = small * ANCHORS[LEFT, 1] - margin
    y1 = height - small * (SCREEN[1] - ANCHORS[LEFT, 1]) + margin
    x0, y0 = max(0, math.floor(x0)), max(0, math.floor(y0))
    region = picture[y0 : math.ceil(y1), x0 : math.ceil(x1)]
    if large < small or min(region.shape) < n + 2:
        return np.zeros((0, 3))
    response = cv2.matchTemplate(region, template, cv2.TM_CCOEFF_NORMED)
    top = cv2.dilate(response, np.ones((5, 5), np.uint8))
    ys, xs = np.nonzero((response >= top) & (response > MIN_PEAK) & (response <= 1.001))
    order = np.argsort(-response[ys, xs])[: 2 * MAX_PEAKS]
    xs, ys = xs[order], ys[order]
    patches = np.lib.stride_tricks.sliding_window_view(region, (n, n))[ys, xs].astype(np.float32)
    keep = np.nonzero(patches.std(axis=(1, 2)) >= MIN_CONTRAST)[0][:MAX_PEAKS]
    xs, ys = xs[keep], ys[keep]
    return np.column_stack([x0 + xs + n / 2, y0 + ys + n / 2, response[ys, xs]])


def _propose(
    picture: np.ndarray, scales: np.ndarray, slack: float, peaks_at: list[np.ndarray], stretched: bool = False
) -> list[tuple[np.ndarray, float]]:
    """Boxes in one frame backed by two `%` signs and the timer colon, with scores.

    `peaks_at` holds the `_percent_peaks` of each scale. The two `%` give the width only, so
    a `stretched` box has its colon somewhat higher or lower than a 16:9 one.
    """
    out = []
    for scale, peaks in zip(scales, peaks_at):
        if len(peaks) < 2:
            continue
        ratio = (peaks[None, :, 0] - peaks[:, None, 0]) / (SEPARATION * scale)
        level = np.abs(peaks[None, :, 1] - peaks[:, None, 1]) <= 2.0
        lefts, rights = np.nonzero(level & (ratio >= 1 / slack) & (ratio <= slack))
        order = np.argsort(-(peaks[lefts, 2] + peaks[rights, 2]))[:MAX_PAIRS]
        for i, j in zip(lefts[order], rights[order]):
            pair = peaks[[i, j], :2]
            box, _ = _fit_box(pair, np.array([LEFT, RIGHT]))
            if not stretched and not _inside(box, picture.shape[0]):
                continue
            up = 4.0 + stretched * MAX_STRETCH * box[2] * (ANCHORS[LEFT, 1] - ANCHORS[COLON, 1])
            score, colon = _locate(picture, colon_template(round(box[2], 2)), _anchor(box, COLON), 4.0, up)
            if score < MIN_COLON:
                continue
            box, error = _fit_box(np.vstack([pair, colon]), np.arange(3), None if stretched else 1.0)
            if stretched and (abs(box[3] - 1.0) > MAX_STRETCH + 0.003 or not _inside(box, picture.shape[0])):
                continue
            if error <= FIT_ERROR:
                out.append((box, float(peaks[i, 2] + peaks[j, 2] + score)))
    return out


# ------------------------------------------------------------------------- voting


@dataclass
class _Lock:
    box: np.ndarray
    agreed: list[int]
    score: float
    seen: list[int]  # agreeing frames that show each anchor
    points: np.ndarray  # median measured place of each anchor


def _measure(
    pictures: dict[int, np.ndarray], start: np.ndarray, reach: float, stretched: bool = False
) -> _Lock | None:
    """Re-measure one box on every frame; `reach` is how far the first guess may be off.

    A `stretched` box fits more easily by chance, so only frames with all three anchors count.
    """
    box = start
    for step in (reach, 3.0, 3.0):
        templates = (percent_template(round(box[2], 2)),) * 2 + (colon_template(round(box[2], 2)),)
        agreed, points, scores = [], [], []
        for idx, picture in pictures.items():
            hits = [_locate(picture, templates[k], _anchor(box, k), step) for k in range(3)]
            score = np.array([h[0] for h in hits])
            point = np.array([h[1] for h in hits])
            good = score >= np.array([MIN_PERCENT, MIN_PERCENT, MIN_COLON])
            if good.sum() < (3 if stretched else 2):
                continue
            _, error = _fit_box(point[good], np.nonzero(good)[0], box[3])
            if error > FIT_ERROR:
                continue
            agreed.append(idx)
            points.append(np.where(good[:, None], point, np.nan))
            scores.append(np.where(good, score, np.nan))
        if not agreed:
            return None
        points, scores = np.array(points), np.array(scores)
        seen = np.isfinite(scores).sum(axis=0)
        # All three anchors have to be part of the lock, or the box is under-supported.
        if (seen < max(2, 0.25 * len(agreed))).any():
            return None
        place = np.nanmedian(points, axis=0)
        box, error = _fit_box(place, np.arange(3), None if stretched else 1.0)
        if error > FIT_ERROR or abs(box[3] - 1.0) > MAX_STRETCH + 0.001:
            return None
    if not _inside(box, next(iter(pictures.values())).shape[0]):
        return None
    return _Lock(box, agreed, float(np.nanmean(scores)), [int(n) for n in seen], place)


def _search(
    pictures: dict[int, np.ndarray],
    min_scale: float,
    peaks: dict[int, list[np.ndarray]],
    stretched: bool = False,
    max_boxes: int = 3,
) -> list[_Lock]:
    """The best-supported distinct boxes across frames, strongest first. `peaks` keeps the
    `%`-like spots of each frame for a second search."""
    slack = 1.05
    same = SAME_STRETCHED if stretched else SAME_BOX
    count = max(1, math.ceil(math.log(1.0 / min_scale) / (2 * math.log(slack))) + 1)
    scales = np.geomspace(min_scale, 1.0, count)
    frames, boxes, scores = [], [], []
    for idx, picture in pictures.items():
        if idx not in peaks:
            peaks[idx] = [_percent_peaks(picture, scale, slack) for scale in scales]
        for box, score in _propose(picture, scales, slack, peaks[idx], stretched):
            if box[2] < min_scale / 1.01:
                continue
            frames.append(idx)
            boxes.append(box)
            scores.append(score)
    locks: list[_Lock] = []
    if not boxes:
        return locks
    frame_ids, box_array, score_array = np.array(frames), np.array(boxes), np.array(scores)
    left = np.ones(len(box_array), bool)
    while left.any() and len(locks) < max_boxes:
        ids = np.nonzero(left)[0]
        near = _distance(box_array[ids][:, None], box_array[ids][None]) <= VOTE_RADIUS
        votes = np.array([len(np.unique(frame_ids[ids][row])) for row in near])
        best = int(np.lexsort((score_array[ids], votes))[-1])
        if votes[best] < 2:
            break
        centre = np.median(box_array[ids][near[best]], axis=0)
        lock = _measure(pictures, centre, 3.0, stretched)
        left[ids[near[best]]] = False
        if lock is not None:
            left &= _distance(box_array, lock.box) > same
            if all(_distance(lock.box, other.box) > same for other in locks):
                locks.append(lock)
    return sorted(locks, key=lambda k: (len(k.agreed), k.score), reverse=True)


def _check_stretch(pictures: dict[int, np.ndarray], lock: _Lock, needed: int) -> _Lock | None:
    """Look for the colon a little above and below, where another stretch would have it.

    A box can fit a picture of another shape by mistake: at 0.98 the colon is one dot's height
    away, so one dot still matches, and in a small picture the tolerances hide the error. If
    the colon is found better elsewhere, the box is fitted again with its stretch. `None`
    means the box is wrong and no allowed stretch fits.
    """
    template = colon_template(round(lock.box[2], 2))
    old = lock.points[COLON]
    up = 6.0 + 1.5 * MAX_STRETCH * lock.box[2] * (ANCHORS[LEFT, 1] - ANCHORS[COLON, 1])
    hits = [_locate(pictures[idx], template, old, 4.0, up) for idx in lock.agreed]
    seen = np.array([point for score, point in hits if score >= MIN_COLON])
    if len(seen) < 2:
        return lock
    colon = np.median(seen, axis=0)
    box, _ = _fit_box(np.vstack([lock.points[:COLON], colon]), np.arange(3), None)
    if abs(box[3] - lock.box[3]) < MIN_STRETCH:
        return lock
    better = _measure(pictures, box, 3.0, stretched=True)
    if better is not None and len(better.agreed) >= needed and better.score >= lock.score - 0.05:
        return better
    return None if abs(colon[1] - old[1]) > 4.0 * lock.box[2] else lock


# ---------------------------------------------------------------------- public API


def localize_frames(
    frames: Iterable[np.ndarray],
    *,
    min_scale: float = 0.45,
    min_agree_share: float = 0.25,
    min_agree_frames: int = 6,
) -> LocalizationResult:
    """Locate the 1v1 game picture in BGR frames that share one size and one layout.

    A box is accepted when at least `min_agree_share` of the non-blank frames, or
    `min_agree_frames` of them, agree on it, and never on fewer than three. If a second,
    different box is nearly as well supported, the answer is `unknown`.
    """
    if not 0.2 <= min_scale <= 1.0:
        raise ValueError(f"min_scale must be between 0.2 and 1.0, got {min_scale}")
    sampled, size = 0, None
    pictures: dict[int, np.ndarray] = {}
    for frame in frames:
        picture = _prepare(frame)
        if size is None:
            size = frame.shape[:2]
        elif size != frame.shape[:2]:
            raise ValueError(f"frames differ in size: {size} and {frame.shape[:2]}")
        if not _is_blank(picture):
            pictures[sampled] = picture
        sampled += 1

    usable = len(pictures)
    meta: dict = {"frames_usable": usable, "searched": False, "candidates": []}
    if size is not None:
        meta["source_size"] = [size[1], size[0]]

    def unknown(why: str, agreed: int = 0) -> LocalizationResult:
        return LocalizationResult("unknown", None, None, None, 0.0, sampled, agreed, why, meta=meta)

    if usable < MIN_FRAMES:
        return unknown(f"only {usable} usable frames; need at least {MIN_FRAMES}")

    # Fast path: does the frame as a whole already line up with the HUD?
    height = next(iter(pictures.values())).shape[0]
    whole = np.array([0.0, (height - SCREEN[1]) / 2, 1.0, 1.0])
    needed = max(MIN_FRAMES, min(math.ceil(min_agree_share * usable), min_agree_frames))
    peaks: dict[int, list[np.ndarray]] = {}
    locks = []
    if abs(whole[1]) <= OVERHANG:
        lock = _measure(pictures, whole, OVERHANG)
        locks = [lock] if lock is not None else []
    if not locks or len(locks[0].agreed) < FAST_SHARE * usable:
        meta["searched"] = True
        explained = set(locks[0].agreed) if locks else set()
        rest = {k: v for k, v in pictures.items() if k not in explained}
        for lock in _search(rest, min_scale, peaks):
            if all(_distance(lock.box, other.box) > SAME_BOX for other in locks):
                locks.append(lock)
        locks.sort(key=lambda k: (len(k.agreed), k.score), reverse=True)

    def check(found: list[_Lock]) -> list[_Lock]:
        checked = [_check_stretch(pictures, k, needed) for k in found]
        return sorted((k for k in checked if k), key=lambda k: (len(k.agreed), k.score), reverse=True)

    locks = check(locks)
    if not locks or len(locks[0].agreed) < needed or locks[0].box[3] != 1.0:
        # No 16:9 box will do: some broadcasts stretch the picture by a percent or two. If the
        # best box is a stretched one already, a second setup on screen would be as well.
        meta["searched_stretched"] = True
        found = check(_search(pictures, min_scale, peaks, stretched=True))
        if found and len(found[0].agreed) >= needed:
            locks = found + [k for k in locks if all(_distance(k.box, f.box) > SAME_STRETCHED for f in found)]
            locks.sort(key=lambda k: (len(k.agreed), k.score), reverse=True)

    to_source = size[1] / SCREEN[0]

    def source_box(lock: _Lock) -> tuple[float, float, float, float]:
        left, top, right, bottom = (float(v) * to_source for v in _corners(lock.box))
        return left, top, right - left, bottom - top

    meta["candidates"] = [
        {"box": [round(v, 2) for v in source_box(k)], "frames": len(k.agreed), "score": round(k.score, 3)}
        for k in locks
    ]
    if not locks:
        return unknown("no 16:9 box had two % signs and a timer colon in the right places")
    best = locks[0]
    agreed = len(best.agreed)
    if agreed < needed:
        return unknown(f"best box agreed in {agreed} of {usable} usable frames; need {needed}", agreed)
    if len(locks) > 1 and len(locks[1].agreed) >= max(MIN_FRAMES, RIVAL_SHARE * agreed):
        return unknown(
            f"two different game boxes: {agreed} and {len(locks[1].agreed)} of {usable} usable frames "
            "(two setups on screen, or the layout changes; see meta['candidates'])",
            agreed,
        )

    x, y, w, h = source_box(best)
    is_full = float(_distance(best.box, whole)) <= FULL_RADIUS
    meta["box"] = [round(v, 2) for v in (x, y, w, h)]
    meta["anchors_seen"] = dict(zip(("percent_left", "percent_right", "colon"), best.seen))
    meta["stretch"] = round(float(best.box[3]), 4)
    meta["mean_score"] = round(best.score, 3)
    return LocalizationResult(
        mode="full" if is_full else "crop",
        geometry=ScreenGeometry.full() if is_full else ScreenGeometry.from_crop(f"{x:.3f},{y:.3f},{w:.3f},{h:.3f}"),
        crop_box=(0, 0, size[1], size[0]) if is_full else (round(x), round(y), round(w), round(h)),
        scale=1.0 if is_full else float(best.box[2]),
        confidence=round(best.score * min(1.0, agreed / max(min_agree_frames, 0.5 * usable)), 3),
        frames_sampled=sampled,
        frames_agreed=agreed,
        why=f"{agreed} of {usable} usable frames agree on the HUD position",
        meta=meta,
    )


def sample_frames(video_path: str | pathlib.Path, count: int = 40) -> Iterable[np.ndarray]:
    """Yield up to `count` evenly spaced BGR frames, seeking instead of decoding it all."""
    if count < 1:
        raise ValueError(f"count must be at least 1, got {count}")
    video = cv2.VideoCapture(str(video_path))
    try:
        if not video.isOpened():
            raise FileNotFoundError(f"cannot open video: {video_path}")
        total = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            raise ValueError(f"video reports no frame count: {video_path}")
        wanted = sorted({int((k + 0.5) * total / count) for k in range(count)})
        for idx in wanted:
            video.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = video.read()
            if ok:
                yield frame
    finally:
        video.release()


def localize_video(video_path: str | pathlib.Path, *, samples: int = 40, **options) -> LocalizationResult:
    """`localize_frames` on `samples` evenly spaced frames of a video file."""
    return localize_frames(sample_frames(video_path, samples), **options)
