"""Causal video-only stock-icon counter that learns each player's icon from the video.

Pixels in, structured `Observation` rows out: this module never imports ground-truth
telemetry or game internals, and ships no game artwork.

Each side's stock icon is captured from its own first slot at match start, then every
slot is scored by normalized cross-correlation against that learned icon. Counting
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

MODEL_VERSION = "stocks-self-template-v1"
Side = Literal["left", "right"]
SIDES: tuple[Side, Side] = ("left", "right")

# Canonical 1280x720 1v1 layout. `scale`, `pad`, and `blur` control the warped ROI:
# pixels per canonical pixel, canonical border around the icon row, high-pass sigma.
DEFAULT_STOCK_LAYOUT: dict = {
    "screen": [1280, 720],
    "left": [318, 691],
    "right": [813, 691],
    "icon": [16, 16],
    "pitch": 17,
    "max_stocks": 5,
    "scale": 3,
    "pad": 4,
    "blur": 18,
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
    """Warp one side's icon row to canonical size; returns the unfiltered grey ROI."""
    _, _, w, h = side_roi_layout(layout, side)["roi"]
    s = layout["scale"]
    out = cv2.warpPerspective(
        picture, matrix, (w * s, h * s), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )
    return cv2.cvtColor(out, cv2.COLOR_BGR2GRAY).astype(np.float32)


def high_pass(grey: np.ndarray, layout: dict) -> np.ndarray:
    return grey - cv2.GaussianBlur(grey, (0, 0), layout["blur"])


def _unit_rows(rows: np.ndarray, flat: float = 2.0) -> np.ndarray:
    """Zero-mean, unit-norm rows. Rows whose contrast is under `flat` grey levels become
    zero, so near-flat scenery correlates with nothing."""
    rows = rows - rows.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    return np.where(norms > flat * rows.shape[1] ** 0.5, rows / np.maximum(norms, 1e-6), 0.0)


def _mean_unit(rows: list[np.ndarray]) -> np.ndarray:
    """Unit-norm average of unit rows."""
    mean = np.mean(rows, axis=0)
    return mean / max(float(np.linalg.norm(mean)), 1e-6)


def slot_views(roi: np.ndarray, layout: dict, slot: int, shift: int = 1, dx: int = 0) -> np.ndarray:
    """All `(dx, dy)`-shifted views of one slot as unit rows; the unshifted view is first."""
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
        rows.append(roi[y : y + h * s : 2, x : x + w * s : 2].ravel())
    return _unit_rows(np.stack(rows))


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
        self.samples: list[np.ndarray] = []
        self.since: float | None = None

    def push(self, t: float, roi: np.ndarray) -> np.ndarray | None:
        """Add one distinct picture; returns the icon template once it is stable."""
        s, pad = self.layout["scale"], self.layout["pad"]
        w, h = self.layout["icon"]
        slot0 = roi[pad * s : (pad + h) * s, pad * s : (pad + w) * s]
        if float(slot0.std()) < self.min_contrast:
            self.reset()
            return None
        first = slot_views(roi, self.layout, 0, shift=0)[0]
        between = slot_views(roi, self.layout, 0, shift=0, dx=self.layout["pitch"] // 2)
        if float((between @ first).max()) >= self.alike:
            self.reset()
            return None
        views = [first]
        for slot in range(1, self.layout["max_stocks"]):
            near = slot_views(roi, self.layout, slot, shift=1)
            scores = near @ first
            best = int(np.argmax(scores))
            if scores[best] < self.alike:
                break
            views.append(near[best])
        if len(views) < self.min_init_stocks:
            self.reset()
            return None
        view = _mean_unit(views)
        if self.samples and (
            self.stocks != len(views) or float(view @ _mean_unit(self.samples)) < self.alike
        ):
            self.reset()
        if self.since is None:
            self.since = t
        self.stocks = len(views)
        self.samples.append(view)
        if len(self.samples) < self.init_pictures:
            return None
        return _mean_unit(self.samples)


class StockTracker:
    """Strictly causal stock count of one side. Never fills unreadable frames.

    Every change must be seen on several **distinct pictures** (by `picture_id` when
    supplied) over a minimum time, so neither a flash nor duplicated container frames
    can confirm themselves:

    - `k -> k-1` after `need` pictures over `hold_s` (`zero_hold_s` for the last stock);
    - a larger fall (a cut in the video) after `resync_need` pictures over `reset_hold_s`;
    - a rise (a new match) after `resync_need` pictures over `reset_hold_s`.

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
    ):
        self.need = need
        self.hold_s = hold_s
        self.zero_hold_s = zero_hold_s
        self.resync_need = resync_need
        self.reset_hold_s = reset_hold_s
        self.max_gap_s = max_gap_s
        self.reset()

    def reset(self) -> None:
        self.value: int | None = None
        self.initial_stocks: int | None = None
        self.since: float | None = None
        self.before_since: float | None = None
        self.last_seen: float | None = None
        self._wait: dict | None = None

    def push(self, t: float, count: int | None, picture_id: int | None = None) -> tuple[int | None, str]:
        if count is None:
            return None, "unreadable"
        if count == self.value:
            self._wait = None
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
        else:
            need, hold = self.resync_need, self.reset_hold_s
        if wait["pictures"] < need or t - wait["first"] < hold - 1e-9:
            return None, "starting" if self.value is None else "contradicts"

        before = self.value
        self.value = count
        self.since = wait["first"]
        self.before_since = self.last_seen
        self.last_seen = t
        self._wait = None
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
        self.template: np.ndarray | None = None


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
        score: float = 0.65,
        empty_score: float = 0.57,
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

    def slot_scores(self, roi: np.ndarray, template: np.ndarray) -> list[float]:
        return [
            float((slot_views(roi, self.layout, slot, self.shift) @ template).max())
            for slot in range(self.layout["max_stocks"])
        ]

    def count(self, scores: list[float]) -> int | None:
        """Contiguous icons from slot 0, or None if any slot is unclear or out of order."""
        k = 0
        while k < len(scores) and scores[k] >= self.score:
            k += 1
        return k if all(s < self.empty_score for s in scores[k:]) else None

    def push(self, frame: int, t: float, picture: np.ndarray) -> list[Observation]:
        if self._shape != picture.shape[:2]:
            self._shape = picture.shape[:2]
            self._matrices = {
                side: self.geometry.roi_matrix(side_roi_layout(self.layout, side), picture.shape) for side in SIDES
            }
        greys = {side: stock_region(picture, self._matrices[side], self.layout, side) for side in SIDES}
        thumb = cv2.resize(picture, (64, 36), interpolation=cv2.INTER_AREA)
        both = np.stack([greys["left"], greys["right"]])
        is_dup = _is_duplicate_frame(self._prev_thumb, thumb, self._prev_roi, both, self.dup_tol)
        if not is_dup:
            self.picture_id += 1
            self._prev_thumb, self._prev_roi = thumb, both

        rois = {side: high_pass(greys[side], self.layout) for side in SIDES}
        scores: dict[Side, list[float]] = {}
        counts: dict[Side, int | None] = {}
        for side in SIDES:
            state = self.sides[side]
            scores[side] = [] if state.template is None else self.slot_scores(rois[side], state.template)
            counts[side] = self.count(scores[side]) if scores[side] else None
            if not is_dup:
                self._learn(state, t, rois[side], counts[side])

        t_round = round(float(t), 3)
        rows = []
        for side, other in zip(SIDES, reversed(SIDES)):
            state, raw = self.sides[side], counts[side]
            tracker = state.tracker
            hidden = raw == 0 and not (tracker.value in (0, 1) and counts[other])
            value, why = tracker.push(t_round, None if hidden else raw, picture_id=self.picture_id)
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
        if count:
            state.learner.reset()
            return
        icon = state.learner.push(t, roi)
        if icon is None:
            return
        if state.template is not None:
            if t - state.learner.since < self.relearn_s:  # type: ignore[operator]
                return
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
