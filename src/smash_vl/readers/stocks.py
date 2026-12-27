"""Causal video-only stock-icon counter that learns each player's icon from the video.

Pixels in, structured `Observation` rows out: this module never imports ground-truth
telemetry or game internals, and ships no game artwork.

Each side's stock icon is captured from its own first slot at match start, then every
slot is scored by normalized cross-correlation against that learned icon, per colour
channel and only over the pixels that belong to the icon rather than to the scenery. Counting
bright slots instead does not work (1/14 in RunItBack, see `docs/PRIOR-ART.md`).
"""

from __future__ import annotations

import math
from typing import Iterable, Iterator, Literal

import cv2
import numpy as np

from smash_vl.geometry import ScreenGeometry
from smash_vl.readers.timer import _is_duplicate_frame
from smash_vl.schema import ObsStatus, Observation

cv2.setNumThreads(1)

MODEL_VERSION = "stocks-self-template-v3"
Side = Literal["left", "right"]
SIDES: tuple[Side, Side] = ("left", "right")

# Canonical 1280x720 1v1 layout. `scale` and `pad` control the warped ROI: pixels per
# canonical pixel, and canonical border around the icon row.
DEFAULT_STOCK_LAYOUT: dict = {
    "screen": [1280, 720],
    "left": [318, 691],
    "right": [813, 691],
    "icon": [16, 16],
    "pitch": 17,
    "max_stocks": 5,
    "scale": 3,
    "pad": 4,
}


def _icon_size(layout: dict) -> tuple[int, int]:
    w, h = layout.get("icon") or layout["icon_size"]
    return int(w), int(h)


def side_roi_layout(layout: dict, side: Side) -> dict:
    """ROI description of one side's icon row, as `ScreenGeometry.roi_matrix` expects."""
    x, y = layout[side]
    w, h = _icon_size(layout)
    pad = int(layout["pad"])
    width = int(math.ceil(layout["pitch"] * (layout["max_stocks"] - 1) + w + 2 * pad))
    return {"screen": layout["screen"], "roi": [int(x) - pad, int(y) - pad, width, h + 2 * pad], "scale": layout["scale"]}


def stock_region(picture: np.ndarray, matrix: np.ndarray, layout: dict, side: Side) -> np.ndarray:
    """Warp one side's icon row to canonical size; returns the unfiltered BGR ROI."""
    _, _, w, h = side_roi_layout(layout, side)["roi"]
    s = layout["scale"]
    out = cv2.warpPerspective(
        picture, matrix, (w * s, h * s), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )
    return out.astype(np.float32)


def slot_views(roi: np.ndarray, layout: dict, slot: int, shift: int = 1, dx: int = 0) -> np.ndarray:
    """All `(dx, dy)`-shifted views of one slot, shape (views, pixels, 3); the unshifted one is first."""
    s, pad = int(layout["scale"]), int(layout["pad"])
    w, h = _icon_size(layout)
    x0 = pad + slot * float(layout["pitch"]) + dx
    moves = sorted(
        ((mx, my) for my in range(-shift, shift + 1) for mx in range(-shift, shift + 1)),
        key=lambda m: (abs(m[0]) + abs(m[1]), m),
    )
    rows = []
    for mx, my in moves:
        x = int(round((x0 + mx) * s))
        y = int(round((pad + my) * s))
        if x < 0 or y < 0 or x + w * s > roi.shape[1] or y + h * s > roi.shape[0]:
            continue
        rows.append(roi[y : y + h * s : 2, x : x + w * s : 2].reshape(-1, 3))
    return np.stack(rows)


def _centred(views: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Views minus their weighted mean **per colour channel**, times sqrt(weight), and their RMS.

    One mean over all three channels would let any scenery of the icon's overall colour
    match it: orange on orange scores high without a single matching edge.
    """
    w = weights / weights.sum()
    mean = np.einsum("p,npc->nc", w, views)
    out = ((views - mean[:, None, :]) * np.sqrt(w)[None, :, None]).reshape(len(views), -1)
    return out, np.linalg.norm(out, axis=1)


def _alike(views: np.ndarray, icon: np.ndarray, weights: np.ndarray | None = None, faintest: float = 0.25) -> np.ndarray:
    """Correlation of each view with `icon` (pixels, 3). Views much fainter than it score 0."""
    weights = np.ones(len(icon), np.float32) if weights is None else weights
    v, contrast = _centred(views, weights)
    (t,), (strength,) = _centred(icon[None], weights)
    least = max(faintest * float(strength), 3.0)
    return np.where(contrast > least, v @ t / np.maximum(contrast * max(float(strength), 1e-6), 1e-6), 0.0)


class IconTemplate:
    """One player's icon, and which pixels of its box really belong to it.

    The icon is not a rectangle: the corners of its box show moving scenery, and a bright
    stage there used to outweigh the icon itself, which read as a lost stock. Icon pixels
    repeat from one sample to the next and scenery does not, so the pixels that vary most
    are ignored. Until the scenery has moved there is nothing to tell apart and the whole
    box counts. `add` keeps a bounded number of samples.
    """

    def __init__(self, samples: Iterable[np.ndarray], keep: int = 48, scenery: float = 8.0):
        self.samples = [np.asarray(v, np.float32) for v in samples]
        self.keep = keep
        self.scenery = scenery
        self.refresh()

    def refresh(self) -> None:
        stack = np.stack(self.samples)
        self.icon = np.median(stack, axis=0)
        spread = np.abs(stack - self.icon).mean(axis=(0, 2))
        low, high = np.quantile(spread, [0.1, 0.9])
        if high - low < self.scenery:
            self.weights = np.ones(len(spread), np.float32)
        else:
            # 1 below the first quarter of the range, 0 above the third.
            self.weights = np.clip(1.5 - 2.0 * (spread - low) / (high - low), 0.0, 1.0).astype(np.float32)

    def add(self, view: np.ndarray) -> None:
        self.samples.append(np.asarray(view, np.float32))
        if len(self.samples) > self.keep:
            self.samples = self.samples[::2]  # thinning keeps old and new scenery alike
        self.refresh()

    def score(self, views: np.ndarray) -> float:
        return float(_alike(views, self.icon, self.weights).max())


class IconLearner:
    """Learns one side's stock icon from the first stable pictures that show it.

    An icon is accepted only when slot 0 has real structure *and* repeats in the next
    slots at the icon pitch (`min_init_stocks`). This is what separates a stock row from
    whatever scenery is behind the HUD before the match. A texture that also matches at
    half a pitch (a stripe or platform edge running through the row) is refused.
    """

    def __init__(
        self,
        layout: dict,
        init_pictures: int = 5,
        min_init_stocks: int = 2,
        min_contrast: float = 5.0,
        alike: float = 0.65,
    ):
        self.layout = layout
        self.init_pictures = init_pictures
        self.min_init_stocks = min_init_stocks
        self.min_contrast = min_contrast
        self.alike = alike
        self.reset()

    def reset(self) -> None:
        self.stocks: int | None = None
        self.samples: list[list[np.ndarray]] = []
        self.since: float | None = None

    def push(self, t: float, roi: np.ndarray) -> IconTemplate | None:
        """Add one distinct picture; returns the icon template once it is stable."""
        first = slot_views(roi, self.layout, 0, shift=0)[0]
        if float(first.std(axis=0).max()) < self.min_contrast:
            self.reset()
            return None
        between = slot_views(roi, self.layout, 0, shift=0, dx=int(self.layout["pitch"] // 2))
        if float(_alike(between, first).max()) >= self.alike:
            self.reset()
            return None
        views = [first]
        for slot in range(1, self.layout["max_stocks"]):
            near = slot_views(roi, self.layout, slot, shift=1)
            scores = _alike(near, first)
            best = int(np.argmax(scores))
            if scores[best] < self.alike:
                break
            views.append(near[best])
        if len(views) < self.min_init_stocks:
            self.reset()
            return None
        if self.samples:
            before = np.mean([v for picture in self.samples for v in picture], axis=0)
            if self.stocks != len(views) or float(_alike(np.mean(views, axis=0)[None], before)[0]) < self.alike:
                self.reset()
        if self.since is None:
            self.since = t
        self.stocks = len(views)
        self.samples.append(views)
        if len(self.samples) < self.init_pictures:
            return None
        self.samples = self.samples[-2 * self.init_pictures :]
        return IconTemplate(v for picture in self.samples for v in picture)


class StockTracker:
    """Strictly causal stock count of one side. Never fills unreadable frames.

    Every change must be seen on several **distinct pictures** (by `picture_id` when
    supplied) over a minimum time, so neither a flash nor duplicated container frames
    can confirm themselves:

    - `k -> k-1` after `need` pictures over `hold_s` (`zero_hold_s` for the last stock);
    - an *unsteady* icon needs longer to count as gone (`unsteady_hold_s`, and for the last
      stock `unsteady_zero_hold_s`): it dropped out and came back twice in `unsteady_s`;
    - a larger fall (a cut in the video) after `resync_need` pictures over `reset_hold_s`;
    - a rise (a new match) after `resync_need` pictures over `reset_hold_s`.

    The last icon is special: nothing left of it proves that the row is readable. So `doubt`
    (a slot that might still hold the icon) ends a run of zeros, and the run starts again.

    `since` is when the current count was first seen and `before_since` when the previous
    count was last seen, so the loss happened in `(before_since, since]`.
    """

    def __init__(
        self,
        need: int = 3,
        hold_s: float = 0.15,
        zero_hold_s: float = 0.5,
        resync_need: int = 8,
        reset_hold_s: float = 1.0,
        max_gap_s: float = 1.0,
        unsteady_s: float = 10.0,
        unsteady_hold_s: float = 0.5,
        unsteady_zero_hold_s: float = 1.2,
    ):
        self.need = need
        self.hold_s = hold_s
        self.zero_hold_s = zero_hold_s
        self.resync_need = resync_need
        self.reset_hold_s = reset_hold_s
        self.max_gap_s = max_gap_s
        self.unsteady_s = unsteady_s
        self.unsteady_hold_s = unsteady_hold_s
        self.unsteady_zero_hold_s = unsteady_zero_hold_s
        self.reset()

    def reset(self) -> None:
        self.value: int | None = None
        self.initial_stocks: int | None = None
        self.since: float | None = None
        self.before_since: float | None = None
        self.last_seen: float | None = None
        self._wait: dict | None = None
        self._came_back: list[float] = []  # the last two times a missing icon was seen again

    def _end_wait(self, t: float) -> None:
        if self._wait and self.value is not None and self._wait["count"] < self.value:
            self._came_back = [*self._came_back[-1:], t]
        self._wait = None

    def _unsteady(self, t: float) -> bool:
        return len(self._came_back) == 2 and t - self._came_back[0] <= self.unsteady_s

    def push(
        self, t: float, count: int | None, picture_id: int | None = None, doubt: bool = False
    ) -> tuple[int | None, str]:
        if count is None:
            if doubt and self._wait and self._wait["count"] == 0:
                self._end_wait(t)
            return None, "unreadable"
        if count == self.value:
            self._end_wait(t)
            self.last_seen = t
            return count, "ok"
        if self.value is None and count == 0:
            return None, "starting"

        wait = self._wait
        if wait is None or wait["count"] != count or t - wait["last"] > self.max_gap_s:
            wait = self._wait = {"count": count, "first": t, "last": t, "pictures": 1, "id": picture_id}
        else:
            wait["last"] = t
            if picture_id is None or picture_id != wait["id"]:
                wait["pictures"] += 1
                wait["id"] = picture_id

        if self.value is None:
            need, hold = self.need, 0.0
        elif count == self.value - 1:
            need, hold = self.need, self.zero_hold_s if count == 0 else self.hold_s
            if self._unsteady(wait["first"]):
                hold = max(hold, self.unsteady_zero_hold_s if count == 0 else self.unsteady_hold_s)
        else:
            need, hold = self.resync_need, self.reset_hold_s
        if wait["pictures"] < need or t - wait["first"] < hold - 1e-9:
            return None, "starting" if self.value is None else "contradicts"

        before = self.value
        self.value = count
        self.since = wait["first"]
        self.before_since = self.last_seen
        self.last_seen = t
        self._wait, self._came_back = None, []
        if before is None:
            self.initial_stocks = count
            return count, "ok"
        if count > before:
            self.initial_stocks = count
            return count, f"ok, new match {before} -> {count}"
        return count, f"ok, {before} -> {count}"


class _SideState:
    def __init__(self, learner: IconLearner, tracker: StockTracker):
        self.learner = learner
        self.tracker = tracker
        self.template: IconTemplate | None = None
        self.sampled_t = -math.inf


class StockReader:
    """Stateful two-side stock reader: one `(frame, t, bgr)` in, two `Observation`s out.

    Both sides are read together because "no icon left" is only evidence of a last-stock
    loss while the opponent's icons are still on screen. If both rows are gone the HUD
    itself is hidden (flash, results screen), and the answer is unknown, not zero.
    """

    def __init__(
        self,
        geometry: ScreenGeometry,
        *,
        layout: dict | None = None,
        init_pictures: int = 5,
        min_init_stocks: int = 2,
        score: float = 0.75,
        empty_score: float = 0.6,
        gone_score: float = 0.45,
        bright: float = 225.0,
        sample_every_s: float = 0.5,
        shift: int = 1,
        relearn_s: float = 1.0,
        tracker_options: dict | None = None,
        source_id: str | None = None,
        geometry_id: str | None = None,
        dup_tol: float = 0.15,
        model_version: str = MODEL_VERSION,
    ):
        self.geometry = geometry
        self.layout = {**DEFAULT_STOCK_LAYOUT, **(layout or {})}
        if not 1 <= min_init_stocks <= self.layout["max_stocks"]:
            raise ValueError("min_init_stocks must be between 1 and max_stocks")
        if shift > self.layout["pad"]:
            raise ValueError("shift must not exceed the layout pad")
        self.score = score
        self.empty_score = empty_score
        self.gone_score = gone_score
        self.bright = bright
        self.sample_every_s = sample_every_s
        self.shift = shift
        self.relearn_s = relearn_s
        self.source_id = source_id
        self.geometry_id = geometry_id or geometry.mode
        self.dup_tol = dup_tol
        self.model_version = model_version
        self.sides = {
            side: _SideState(
                IconLearner(self.layout, init_pictures, min_init_stocks), StockTracker(**(tracker_options or {}))
            )
            for side in SIDES
        }
        self.picture_id = -1
        self._matrices: dict[Side, np.ndarray] = {}
        self._shape: tuple[int, ...] | None = None
        self._prev_thumb: np.ndarray | None = None
        self._prev_roi: np.ndarray | None = None
        self._seen_since: float | None = None

    def slot_scores(self, roi: np.ndarray, template: IconTemplate) -> list[float]:
        return [
            template.score(slot_views(roi, self.layout, slot, self.shift)) for slot in range(self.layout["max_stocks"])
        ]

    def count(self, scores: list[float], glare: bool = False) -> int | None:
        """Contiguous icons from slot 0, or None if any slot is unclear or out of order.

        `glare` says that slot 0 is almost white, where a camera may wash an icon out: then
        "no icons" is unknown. Later slots need no such care, because the icon left of the
        first missing one was read in the very same picture. For the same reason slot 0 is
        held to the stricter `gone_score`: a faint icon over busy scenery scores in between.
        """
        k = 0
        while k < len(scores) and scores[k] >= self.score:
            k += 1
        if not all(s < self.empty_score for s in scores[k:]):
            return None
        return None if k == 0 and (glare or scores[0] >= self.gone_score) else k

    def push(self, frame: int, t: float, picture: np.ndarray) -> list[Observation]:
        if self._shape != picture.shape[:2]:
            self._shape = picture.shape[:2]
            self._matrices = {
                side: self.geometry.roi_matrix(side_roi_layout(self.layout, side), picture.shape) for side in SIDES
            }
        regions = {side: stock_region(picture, self._matrices[side], self.layout, side) for side in SIDES}
        thumb = cv2.resize(picture, (64, 36), interpolation=cv2.INTER_AREA)
        both = np.stack([regions["left"], regions["right"]])
        is_dup = _is_duplicate_frame(self._prev_thumb, thumb, self._prev_roi, both, self.dup_tol)
        if not is_dup:
            self.picture_id += 1
            self._prev_thumb, self._prev_roi = thumb, both

        scores: dict[Side, list[float]] = {}
        counts: dict[Side, int | None] = {}
        for side in SIDES:
            state = self.sides[side]
            scores[side] = [] if state.template is None else self.slot_scores(regions[side], state.template)
            washed = float(slot_views(regions[side], self.layout, 0, shift=0).mean()) > self.bright
            counts[side] = self.count(scores[side], washed) if scores[side] else None
            if not is_dup:
                self._learn(state, t, regions[side], counts[side])

        t_round = round(float(t), 3)
        rows = []
        for side, other in zip(SIDES, reversed(SIDES)):
            state, raw = self.sides[side], counts[side]
            tracker = state.tracker
            hidden = raw == 0 and not (tracker.value in (0, 1) and counts[other])
            doubt = bool(scores[side]) and scores[side][0] >= self.gone_score
            value, why = tracker.push(t_round, None if hidden else raw, picture_id=self.picture_id, doubt=doubt)
            if state.template is None:
                why = "starting"
            elif hidden:
                why = "no icons visible"
            status: ObsStatus = "unknown"
            if value is not None:
                status = "ok"
            elif why in ("starting", "contradicts"):
                status = why  # type: ignore[assignment]
            live = scores[side][: max(raw or 0, 1)]
            rows.append(
                Observation(
                    frame=frame,
                    t=t_round,
                    seen_since=self._seen_since,
                    screen_side=side,
                    field="stocks",
                    value=value,
                    confidence=round(max(0.0, min(live)), 4) if live else None,
                    status=status,
                    why=why,
                    model_version=self.model_version,
                    picture_id=self.picture_id,
                    decided_t=t_round,
                    source_id=self.source_id,
                    geometry_id=self.geometry_id,
                    meta={
                        "raw": raw,
                        "slot_scores": [round(s, 4) for s in scores[side]],
                        "initial_stocks": tracker.initial_stocks,
                        "since_t": tracker.since,
                        "before_since_t": tracker.before_since,
                        "duplicate_frame": is_dup,
                    },
                )
            )
        self._seen_since = t_round
        return rows

    def _learn(self, state: _SideState, t: float, roi: np.ndarray, count: int | None) -> None:
        """Learn the first icon, or a new one when a new match shows a different fighter."""
        if state.template is not None and state.tracker.value and t >= state.sampled_t + self.sample_every_s:
            # More scenery behind the first icon tells icon and scenery pixels further apart.
            views = slot_views(roi, self.layout, 0, self.shift)
            scores = _alike(views, state.template.icon, state.template.weights)
            if scores.max() >= self.empty_score:
                state.template.add(views[int(scores.argmax())])
                state.sampled_t = t
        if count:
            state.learner.reset()
            return
        icon = state.learner.push(t, roi)
        if icon is None:
            return
        if state.template is not None:
            if t - state.learner.since < self.relearn_s:  # type: ignore[operator]
                return
            if state.template.score(icon.icon[None]) < self.empty_score:
                # The old count belongs to the old fighter; it must not read as a rise or fall.
                state.tracker.reset()
        state.template = icon
        state.learner.reset()


def observe_stocks(
    frames: Iterable[tuple[int, float, np.ndarray]],
    geometry: ScreenGeometry,
    **options,
) -> Iterator[Observation]:
    """Stream causal `field='stocks'` rows, left then right, for each `(frame_idx, t, bgr)`.

    `options` are those of `StockReader`.
    """
    reader = StockReader(geometry, **options)
    for n, t, picture in frames:
        yield from reader.push(n, t, picture)
