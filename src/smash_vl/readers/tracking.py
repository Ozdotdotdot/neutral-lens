"""Causal main-stage geometry and two-fighter tracking from pictures alone.

Two cues need no character sprites and no game assets:

- the small red (P1) or blue (P2) triangle below each fighter's name tag, and the coloured
  ring of the magnifying bubble that replaces it when a fighter leaves the screen;
- the main stage deck: the longest straight horizontal edge, whose two ends are the ledges.

`x, y` is the tip of the triangle, just above the head. It is not the body or the feet.
Nothing is filled in: a fighter whose marker is not seen in a picture gets `value=None`,
with the prediction kept apart in `meta["predicted"]`. The game itself hides both tags when
the camera is close, so long unknown stretches are normal (docs/M3-TRACKING-DESIGN.md).

This module never imports ground-truth telemetry.
"""

from __future__ import annotations

import itertools
import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Iterable, Iterator, Literal

import cv2
import numpy as np

from smash_vl.geometry import ScreenGeometry
from smash_vl.readers.timer import _is_duplicate_frame
from smash_vl.schema import Observation

cv2.setNumThreads(1)

STAGE_VERSION = "stage-ledges-v1"
FIGHTER_VERSION = "fighter-marker-v1"
Side = Literal["left", "right"]
SIDES: tuple[Side, Side] = ("left", "right")
SCREEN = (1280, 720)

# OpenCV HSV (hue 0..179), measured on real broadcast tags. Red wraps around zero.
MARKER_HSV: dict[Side, list[tuple[tuple[int, int, int], tuple[int, int, int]]]] = {
    "left": [((172, 170, 100), (179, 255, 255)), ((0, 170, 100), (3, 255, 255))],
    "right": [((102, 130, 125), (113, 255, 255))],
}
# The bubble ring is two or three pixels thick, so compression dilutes its colour.
RING_HSV: dict[Side, list[tuple[tuple[int, int, int], tuple[int, int, int]]]] = {
    "left": [((170, 150, 110), (179, 255, 255)), ((0, 150, 110), (4, 255, 255))],
    "right": [((99, 115, 130), (113, 255, 255))],
}
# HUD boxes `x, y, w, h`: portraits, damage, series icon, broadcast name bar and clock.
HUD_BOXES = [(255, 585, 235, 135), (745, 585, 235, 135), (585, 620, 112, 90), (185, 0, 1080, 70)]


# ----------------------------------------------------------------------------- stage


@dataclass(slots=True)
class StageGeometry:
    """Main stage in canonical 1280x720 pixels. Check `status` before using any number.

    A ledge outside the picture has a position worked out from the last full view and the
    camera motion since; `visible` tells the two cases apart, and `extrapolated_s` says how
    long ago both ledges were last seen together.
    """

    left_ledge: tuple[float, float]
    right_ledge: tuple[float, float]
    deck_y: float
    stage_width_px: float
    confidence: float
    status: Literal["ok", "unknown"]
    visible: tuple[bool, bool] = (True, True)
    extrapolated_s: float = 0.0
    why: str = "ok"

    @classmethod
    def unknown(cls, why: str = "no stage deck found") -> StageGeometry:
        nan = math.nan
        return cls((nan, nan), (nan, nan), nan, nan, 0.0, "unknown", (False, False), 0.0, why)

    def relative(self, x: float, y: float) -> tuple[float, float]:
        """`(-1 at the left ledge .. +1 at the right one, height in stage widths, down is +)`."""
        (x0, y0), (x1, y1) = self.left_ledge, self.right_ledge
        across = (x - x0) / (x1 - x0)
        return 2.0 * across - 1.0, (y - (y0 + across * (y1 - y0))) / self.stage_width_px

    def to_value(self) -> dict[str, Any] | None:
        if self.status != "ok":
            return None
        return {
            "left_ledge": [round(v, 2) for v in self.left_ledge],
            "right_ledge": [round(v, 2) for v in self.right_ledge],
            "deck_y": round(self.deck_y, 2),
            "stage_width_px": round(self.stage_width_px, 2),
            "visible": {"left": self.visible[0], "right": self.visible[1]},
        }


@dataclass(slots=True)
class _Line:
    """A straight horizontal edge in half-resolution pixels."""

    x0: float
    x1: float
    y0: float
    y1: float
    density: float

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    def y_at(self, x: float) -> float:
        return self.y0 + (x - self.x0) / max(self.width, 1.0) * (self.y1 - self.y0)


class StageLedgeTracker:
    """Finds the main deck once both ledges are in view, then follows it through the camera.

    Work happens at half resolution. Each row of the edge map is scored by the segment that
    maximises `sum(edge - 0.6)`, which bridges fighters standing in the way but stops where
    the edge stops. Between pictures, optical flow on the stage itself gives camera scale and
    shift; the new edge measurement then corrects it. The scale from flow is the only source
    for a ledge that is off screen.
    """

    def __init__(
        self,
        *,
        need: int = 3,
        min_width: float = 400.0,
        max_width: float = 1210.0,
        corner_tol: float = 26.0,
        coast_s: float = 0.1,
        max_extrapolated_s: float = 12.0,
        cut_level: float = 48.0,
        edge_level: float = 45.0,
    ):
        self.need = need
        self.min_width = min_width
        self.max_width = max_width
        self.corner_tol = corner_tol
        self.coast_s = coast_s
        self.max_extrapolated_s = max_extrapolated_s
        self.cut_level = cut_level
        self.edge_level = edge_level
        self.reentry_px: list[tuple[float, float]] = []  # (t, error) each time a hidden ledge came back
        self._reset()
        self._grey: np.ndarray | None = None
        self._hud = np.ones((SCREEN[1] // 2, SCREEN[0] // 2), np.uint8)
        for x, y, w, h in HUD_BOXES:
            self._hud[y // 2 : (y + h) // 2, x // 2 : (x + w) // 2] = 0

    def _reset(self) -> None:
        self._left: np.ndarray | None = None  # half-resolution points
        self._right: np.ndarray | None = None
        self._measured_t: float | None = None
        self._full_t: float | None = None
        self._pending: list[_Line] = []
        self._rival: list[_Line] = []
        self._returning: list[float] = []
        self._steps: list[float] = []
        self._misses = 0
        self._pictures = 0
        self._visible = (False, False)
        self._density = 0.0

    # ---- edges

    def _edges(self, grey: np.ndarray, y0: int, y1: int) -> list[np.ndarray]:
        """Light-to-dark and dark-to-light horizontal edges, tolerant to one row of slope."""
        band = grey[max(0, y0 - 2) : y1 + 2]
        gy = cv2.Sobel(band, cv2.CV_32F, 0, 1, ksize=3)
        flat = np.abs(cv2.Sobel(band, cv2.CV_32F, 1, 0, ksize=3)) < 0.7 * np.abs(gy) + 8.0
        out = []
        for sign in (1.0, -1.0):
            edge = ((sign * gy > self.edge_level) & flat).astype(np.uint8)
            edge = cv2.dilate(edge, np.ones((3, 1), np.uint8))
            out.append(edge[max(0, y0) - max(0, y0 - 2) :][: y1 - max(0, y0)])
        return out

    @staticmethod
    def _best_segments(
        edge: np.ndarray, open_view: np.ndarray, cost: float = 0.6
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Per row: score, start, end, and density of the segment maximising `sum(edge - cost)`.

        Pixels under the HUD (`open_view` 0) count neither way: the deck may go on behind it.
        """
        total = np.cumsum((edge.astype(np.float32) - cost) * open_view, axis=1)
        total = np.pad(total, ((0, 0), (1, 0)))
        lowest = np.minimum.accumulate(total, axis=1)
        gain = total - lowest
        end = gain.argmax(axis=1)
        rows = np.arange(len(edge))
        score = gain[rows, end]
        start = np.array([int(total[r, : e + 1].argmin()) for r, e in zip(rows, end)])
        known = np.pad(np.cumsum(np.broadcast_to(open_view, edge.shape).astype(np.float32), axis=1), ((0, 0), (1, 0)))
        known = known[rows, end] - known[rows, start]
        return score, start, end, score / (0.4 * np.maximum(known, 1.0))

    def find_deck(self, grey: np.ndarray) -> _Line | None:
        """Front edge of the main deck in the whole picture.

        Floating platforms lie above the deck, so the lowest group of long edges counts. The
        deck is drawn in perspective: of its parallel edges the front one is the widest.
        """
        top = 40
        found: list[_Line] = []
        for edge in self._edges(grey, top, grey.shape[0] - 4):
            score, start, end, density = self._best_segments(edge, self._hud[top : top + len(edge)])
            length = end - start
            # At least half of it must be in the open, not under the HUD.
            for row in np.flatnonzero((length >= 60) & (density >= 0.75) & (score >= 0.15 * length)):
                y = float(top + row)
                found.append(_Line(float(start[row]), float(end[row]), y, y, float(density[row])))
        if not found:
            return None
        longest = max(line.width for line in found)
        long = [line for line in found if line.width >= 0.6 * longest]
        lowest = max(line.y0 for line in long)
        group = [line for line in long if lowest - line.y0 <= 0.12 * line.width]
        widest = max(line.width for line in group)
        return min((line for line in group if line.width >= 0.985 * widest), key=lambda line: line.y0)

    def _beside_hud(self, x: float, y: float) -> bool:
        """An edge that ends at a HUD box is hidden there; that is not a ledge."""
        h, w = self._hud.shape
        row = self._hud[int(np.clip(y, 0, h - 1))]
        return not row[int(np.clip(x - 8, 0, w - 1)) : int(np.clip(x + 9, 1, w))].all()

    def _measure_near(self, grey: np.ndarray, line: _Line) -> _Line | None:
        """Re-find a predicted deck edge in a narrow, slope-corrected band around it."""
        h, w = grey.shape
        mid = 0.5 * (line.y0 + line.y1)
        lean = (line.y1 - line.y0) / max(line.width, 1.0)
        reach = 9
        x_mid = 0.5 * (line.x0 + line.x1)
        # Sheared so that a slightly sloped deck becomes one row; maps band pixels to the picture.
        matrix = np.float32([[1, 0, 0], [lean, 1, mid - lean * x_mid - (reach + 3)]])
        flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        band = cv2.warpAffine(grey, matrix, (w, 2 * reach + 7), flags=flags, borderMode=cv2.BORDER_CONSTANT)
        inside = [max(0.0, line.x0), min(float(w), line.x1)]
        if inside[1] - inside[0] < 40 or not -reach <= mid <= h + reach:
            return None
        best: tuple[float, _Line] | None = None
        open_view = self._hud[int(np.clip(mid, 0, h - 1))][None]
        seen = max(20.0, float(open_view[0, int(inside[0]) : int(inside[1])].sum()))
        for edge in self._edges(band, 0, band.shape[0]):
            score, start, end, density = self._best_segments(edge, open_view)
            for row in range(3, len(score) - 3):
                length = float(end[row] - start[row])
                if length < 40:
                    continue
                shift = row - (reach + 3)
                ends = 0.0
                for got, want, edge_x in ((start[row], line.x0, 0.0), (end[row], line.x1, float(w))):
                    if 0.0 <= want <= w:
                        ends += min(abs(got - want), 30.0)
                    else:
                        ends += min(abs(got - edge_x), 30.0)
                value = score[row] / (0.4 * seen) - 0.02 * ends - 0.03 * abs(shift)
                if best is None or value > best[0]:
                    x0, x1 = float(start[row]), float(end[row])
                    y0 = mid + lean * (x0 - x_mid) + shift
                    y1 = mid + lean * (x1 - x_mid) + shift
                    best = (value, _Line(x0, x1, y0, y1, float(density[row])))
        if best is None or best[0] < 0.25:
            return None
        return best[1]

    # ---- camera

    def _camera(self, grey: np.ndarray) -> np.ndarray | None:
        """2x3 similarity taking stage points from the previous picture to this one."""
        if self._grey is None or self._left is None:
            return None
        h, w = grey.shape
        x0, x1 = int(max(0, self._left[0])), int(min(w, self._right[0]))
        y = 0.5 * (self._left[1] + self._right[1])
        y0, y1 = int(max(35, y - 14)), int(min(h, y + 40))
        if x1 - x0 < 30 or y1 - y0 < 8:
            return None
        region = np.s_[y0:y1, x0:x1]
        points = cv2.goodFeaturesToTrack(self._grey[region].copy(), 90, 0.02, 6, mask=self._hud[region].copy())
        if points is None or len(points) < 8:
            return None
        points += np.float32([x0, y0])
        moved, ok, _ = cv2.calcOpticalFlowPyrLK(self._grey, grey, points, None, winSize=(17, 17), maxLevel=3)
        keep = ok.ravel() == 1
        if keep.sum() < 8:
            return None
        matrix, inliers = cv2.estimateAffinePartial2D(
            points[keep], moved[keep], method=cv2.RANSAC, ransacReprojThreshold=1.0
        )
        if matrix is None or inliers.sum() < max(8, 0.4 * keep.sum()):
            return None
        scale = math.hypot(matrix[0, 0], matrix[1, 0])
        if not 0.8 < scale < 1.25 or abs(math.atan2(matrix[1, 0], matrix[0, 0])) > 0.03:
            return None
        return matrix

    # ---- one picture at a time

    def push(self, t: float, picture: np.ndarray) -> StageGeometry:
        """Advance by one distinct canonical 1280x720 picture."""
        half = cv2.resize(picture, (SCREEN[0] // 2, SCREEN[1] // 2), interpolation=cv2.INTER_AREA)
        grey = cv2.cvtColor(half, cv2.COLOR_BGR2GRAY)
        self._pictures += 1
        if self._grey is not None:
            old, new = (cv2.resize(g, (64, 36), interpolation=cv2.INTER_AREA) for g in (self._grey, grey))
            if float(cv2.absdiff(old, new).mean()) > self.cut_level:
                self._reset()
        if self._left is not None:
            self._follow(t, grey)
        if self._left is None or self._pictures % 3 == 0 or self._rival or self._steps or self._measured_t != t:
            self._search(t, grey)
        self._grey = grey
        return self._geometry(t)

    def _follow(self, t: float, grey: np.ndarray) -> None:
        w = grey.shape[1]
        matrix = self._camera(grey)
        if matrix is not None:
            self._left = matrix[:, :2] @ self._left + matrix[:, 2]
            self._right = matrix[:, :2] @ self._right + matrix[:, 2]
        line = self._measure_near(grey, _Line(self._left[0], self._right[0], self._left[1], self._right[1], 1.0))
        tol = self.corner_tol / 2
        seen = [False, False]
        if line is not None:
            errors = []
            for i, (x, corner) in enumerate(((line.x0, self._left), (line.x1, self._right))):
                if 4 < x < w - 4 and abs(x - corner[0]) <= tol and not self._beside_hud(x, corner[1]):
                    seen[i] = True
                    errors.append(x - corner[0])
            for corner in (self._left, self._right):
                corner[1] += 0.6 * np.clip(line.y_at(float(np.clip(corner[0], line.x0, line.x1))) - corner[1], -9, 9)
            if all(seen):
                self._left[0] += 0.6 * errors[0]
                self._right[0] += 0.6 * errors[1]
                self._full_t = t
            elif errors:  # One ledge fixes the shift; the width stays that of the camera scale.
                self._left[0] += 0.6 * errors[0]
                self._right[0] += 0.6 * errors[0]
            seen = self._welcome_back(t, line, seen, w)
            if any(seen) or (self._left[0] < 0 and self._right[0] > w):
                self._measured_t = t
                self._density = line.density
        self._visible = (seen[0], seen[1])
        width = 2 * float(self._right[0] - self._left[0])
        if (
            t - self._measured_t > 5 * self.coast_s
            or t - self._full_t > self.max_extrapolated_s
            or not 0.6 * self.min_width < width < 4000
        ):
            self._reset()

    def _welcome_back(self, t: float, line: _Line, seen: list[bool], w: int) -> list[bool]:
        """Correct a ledge whose off-screen position had drifted, once it is back in view."""
        if sum(seen) != 1 or line.density < 0.7:
            self._returning.clear()
            return seen
        hidden = 0 if seen[1] else 1
        x, corner = (line.x0, self._left) if hidden == 0 else (line.x1, self._right)
        error = x - corner[0]
        drift = self.corner_tol / 2 + 60.0 * (t - self._full_t)
        if not 6 < x < w - 6 or self._beside_hud(x, corner[1]) or abs(error) > drift:
            self._returning.clear()
            return seen
        if self._returning and abs(error - self._returning[-1]) > 12:
            self._returning.clear()
        self._returning.append(error)
        if len(self._returning) < self.need:
            return seen
        self._returning.clear()
        self.reentry_px.append((round(t, 3), round(2 * float(error), 1)))
        corner[0] = x
        self._full_t = t
        return [True, True]

    def _resync(self, t: float, line: _Line, w: int) -> None:
        """Step from an inner parallel edge of the deck to the front edge, once that is steady.

        Outward at any time; inward only while the followed edge is not being measured.
        """
        gains = []
        for x, corner, sign in ((line.x0, self._left, -1.0), (line.x1, self._right, 1.0)):
            if 5 < x < w - 5 and not self._beside_hud(x, line.y0):
                gains.append(float(sign * (x - corner[0])))
        step = float(np.mean(gains)) if gains else 0.0
        steady = bool(gains) and max(gains) - min(gains) < 8 and line.density >= 0.85
        if not steady or abs(step) < 4 or (step < 0 and t == self._measured_t):
            self._steps.clear()
            return
        if self._steps and abs(step - self._steps[-1]) > 3:
            self._steps.clear()
        self._steps.append(step)
        if len(self._steps) < self.need:
            return
        self._steps.clear()
        # The deck is symmetric: a hidden ledge moves as far as the one in view.
        self._left[0] -= step
        self._right[0] += step
        lift = line.y0 - 0.5 * (self._left[1] + self._right[1])
        self._left[1] += lift
        self._right[1] += lift
        self._measured_t, self._density = t, line.density

    def _miss(self, pending: list[_Line]) -> None:
        """An effect may hide the deck for a picture or two without ending the evidence."""
        self._misses += 1
        if self._misses > 2:
            pending.clear()

    def _search(self, t: float, grey: np.ndarray) -> None:
        """Lock on when the same deck, both ends in view, holds for `need` pictures."""
        w = grey.shape[1]
        line = self.find_deck(grey)
        locked = self._left is not None
        pending = self._rival if locked else self._pending
        in_view = (
            line is not None
            and line.x0 > 5
            and line.x1 < w - 5
            and not self._beside_hud(line.x0, line.y0)
            and not self._beside_hud(line.x1, line.y1)
        )
        if line is None or line.density < (0.75 if locked else 0.85) or (not locked and not in_view):
            self._miss(pending)
            return
        if locked:
            # Parallel edges of the same deck differ by some 30 px. More than that, on an edge at
            # least as wide as the one followed, means the lock sits on something else.
            x0, x1 = max(0.0, self._left[0]), min(float(w), self._right[0])
            same = abs(line.x0 - x0) < 45 and abs(line.x1 - x1) < 45
            if same:
                pending.clear()
                self._resync(t, line, w)
                return
            self._steps.clear()
            lower = line.y0 - max(self._left[1], self._right[1]) > 0.12 * line.width
            if line.width < (0.6 if lower else 0.9) * (x1 - x0):
                pending.clear()
                return
        elif not self.min_width <= 2 * line.width <= self.max_width:
            self._miss(pending)
            return
        if pending and (
            abs(line.x0 - pending[-1].x0) > 20
            or abs(line.x1 - pending[-1].x1) > 20
            or abs(line.y0 - pending[-1].y0) > 14
        ):
            pending.clear()
        pending.append(line)
        self._misses = 0
        if len(pending) >= self.need * (2 if locked else 1):
            wide_enough = self.min_width <= 2 * line.width <= self.max_width
            self._reset()
            if not in_view or not wide_enough:
                return  # The old lock was wrong, and this picture cannot replace it.
            self._left = np.array([line.x0, line.y0], float)
            self._right = np.array([line.x1, line.y1], float)
            self._measured_t = self._full_t = t
            self._visible = (True, True)
            self._density = line.density

    def _geometry(self, t: float) -> StageGeometry:
        if self._left is None:
            return StageGeometry.unknown()
        stale = t - self._measured_t
        if stale > self.coast_s:
            return StageGeometry.unknown("deck edge not seen")
        left, right = 2 * self._left, 2 * self._right
        away = t - self._full_t
        confidence = float(np.clip(self._density, 0, 1)) * (0.5 if stale > 0 else 1.0)
        if not all(self._visible):
            confidence *= 0.8 * math.exp(-away / 10.0)
        return StageGeometry(
            left_ledge=(float(left[0]), float(left[1])),
            right_ledge=(float(right[0]), float(right[1])),
            deck_y=float(0.5 * (left[1] + right[1])),
            stage_width_px=float(right[0] - left[0]),
            confidence=round(confidence, 4),
            status="ok",
            visible=self._visible,
            extrapolated_s=round(away, 3),
            why="ok" if all(self._visible) else ("one ledge in view" if any(self._visible) else "ledges out of view"),
        )


# --------------------------------------------------------------------------- markers


@dataclass(slots=True)
class MarkerDetection:
    """One player-coloured marker in one picture."""

    x: float
    y: float
    side: Side
    kind: Literal["tag", "bubble"]
    quality: float
    label: float = 0.0  # evidence for a name right above the triangle, 0..1
    size: float = 0.0


def _colour_mask(hsv: np.ndarray, ranges: list) -> np.ndarray:
    mask = cv2.inRange(hsv, *ranges[0])
    for low, high in ranges[1:]:
        mask |= cv2.inRange(hsv, low, high)
    return mask


def _in_hud(x: float, y: float) -> bool:
    return any(bx <= x < bx + bw and by <= y < by + bh for bx, by, bw, bh in HUD_BOXES)


def _label_score(picture: np.ndarray, x: float, tip: float) -> float:
    """White letters where a name tag has them: 19 to 33 px above the tip, clean rows around.

    The layout, not the text, is what flames and water lack. Rows were measured on 70 real
    tags; two pixels of play cover rounding and a clipped tip.
    """
    x0, x1 = max(0, int(x) - 24), min(picture.shape[1], int(x) + 25)
    y0 = int(tip) - 43
    if x1 - x0 < 30 or y0 < -20 or y0 + 32 > picture.shape[0]:
        return 0.0
    strip = picture[max(0, y0) : y0 + 32, x0:x1].min(axis=2)
    ink = cv2.morphologyEx(strip, cv2.MORPH_TOPHAT, np.ones((7, 7), np.uint8)) >= 45
    if y0 < 0:  # A tag at the upper border: what is cut off counts as clean.
        ink = np.pad(ink, ((-y0, 0), (0, 0)))
    rows = ink.mean(axis=1)
    best = 0.0
    for shift in range(-2, 3):
        letters = rows[12 + shift : 23 + shift]  # 31 to 21 px above the tip
        margin = max(float(rows[3 + shift : 8 + shift].mean()), float(rows[26 + shift : 29 + shift].mean()))
        share = float(letters.mean())
        filled = float((letters >= 0.08).mean())
        columns = ink[12 + shift : 23 + shift].sum(axis=0) >= 2
        if share < 0.06 or int((np.diff(np.pad(columns.astype(int), 1)) == 1).sum()) < 2:
            continue  # Letters stand in at least two groups of columns.
        score = np.clip(share / 0.16, 0, 1) * np.clip((filled - 0.5) / 0.4, 0, 1)
        best = max(best, float(score * np.clip((0.75 - margin / share) / 0.4, 0, 1)))
    return best


def detect_tags(picture: np.ndarray, hsv: np.ndarray | None = None, *, min_shape: float = 0.6) -> list[MarkerDetection]:
    """Downward player-coloured triangles, about 7 to 26 px wide on the canonical plane.

    `min_shape` is the overlap with an ideal triangle. With clear letters above, a worse
    overlap is enough: compression and effects eat into a shape this small.
    """
    hsv = cv2.cvtColor(picture, cv2.COLOR_BGR2HSV) if hsv is None else hsv
    out: list[MarkerDetection] = []
    for side in SIDES:
        mask = _colour_mask(hsv, MARKER_HSV[side])
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, bw, bh = cv2.boundingRect(contour)
            if not (7 <= bw <= 26 and 4 <= bh <= 16) or _in_hud(x + bw / 2, y + bh / 2):
                continue
            blob = mask[y : y + bh, x : x + bw] > 0
            if blob.sum() < 22:
                continue
            yy, xx = np.mgrid[0:bh, 0:bw] + 0.5
            ideal = np.abs(xx - bw / 2) <= bw / 2 * (1 - yy / bh) + 0.8
            shape = float((blob & ideal).sum() / (blob | ideal).sum())
            if shape < 0.75 * min_shape:
                continue
            cx = x + bw / 2
            label = _label_score(picture, cx, y + bh)
            if shape < min_shape and label < 0.5:
                continue
            out.append(MarkerDetection(cx, float(y + bh), side, "tag", 0.4 * shape + 0.6 * label, label, float(bw)))
    return out


_RING_ANGLES = np.linspace(0, 2 * np.pi, 48, endpoint=False)


def detect_bubbles(
    picture: np.ndarray,
    hsv: np.ndarray | None = None,
    *,
    sides: Iterable[Side] = SIDES,
    radii: tuple[int, int] = (34, 58),
    reach: int = 112,
    min_cover: float = 0.6,
) -> list[MarkerDetection]:
    """Coloured rings near the picture border: a fighter shown in the off-screen bubble."""
    width, height = SCREEN
    hsv = cv2.cvtColor(picture, cv2.COLOR_BGR2HSV) if hsv is None else hsv
    out: list[MarkerDetection] = []
    cos, sin = np.cos(_RING_ANGLES), np.sin(_RING_ANGLES)
    for side in sides:
        mask = _colour_mask(hsv, RING_HSV[side])
        band = reach + radii[1]
        mask[band : height - band, band : width - band] = 0
        # A ring is thin. Water, icons and digits are not: drop everything a 7x7 square fits in.
        solid = cv2.dilate(cv2.erode(mask, np.ones((7, 7), np.uint8)), np.ones((11, 11), np.uint8))
        mask[solid > 0] = 0
        ys, xs = np.nonzero(mask)
        if len(xs) < 60:
            continue
        step = len(xs) // 1200 + 1
        ys, xs = ys[::step], xs[::step]
        near = cv2.dilate(mask, np.ones((3, 3), np.uint8)) > 0
        cells = (width // 8, height // 8)
        seeds: list[tuple[float, int, int, int]] = []
        for radius in range(radii[0], radii[1] + 1, 4):
            cx = (xs[:, None] + radius * cos).ravel() / 8
            cy = (ys[:, None] + radius * sin).ravel() / 8
            keep = (cx >= 0) & (cx < cells[0]) & (cy >= 0) & (cy < cells[1])
            votes = np.bincount(cy[keep].astype(int) * cells[0] + cx[keep].astype(int), minlength=cells[0] * cells[1])
            cell = int(votes.argmax())
            seeds.append((float(votes[cell]) / radius, 8 * (cell % cells[0]) + 4, 8 * (cell // cells[0]) + 4, radius))
        best: tuple[float, float, float, float] | None = None
        for _, x, y, radius in sorted(seeds, reverse=True)[:3]:
            shift = np.arange(-6, 7, 2)
            dx, dy, dr = (v.ravel()[:, None] for v in np.meshgrid(shift, shift, np.arange(-3, 4)))
            px = (x + dx + (radius + dr) * cos).round().astype(int)
            py = (y + dy + (radius + dr) * sin).round().astype(int)
            ok = (px >= 0) & (px < width) & (py >= 0) & (py < height)
            cover = (near[np.clip(py, 0, height - 1), np.clip(px, 0, width - 1)] & ok).mean(axis=1)
            i = int(cover.argmax())
            if best is None or cover[i] > best[0]:
                best = (float(cover[i]), float(x + dx[i, 0]), float(y + dy[i, 0]), float(radius + dr[i, 0]))
        if best is None or best[0] < min_cover:
            continue
        cover, x, y, radius = best
        if min(x, y, width - x, height - y) > reach:
            continue
        inner = 0.75 * radius
        x0, x1 = (int(np.clip(v, 0, width)) for v in (x - inner, x + inner))
        y0, y1 = (int(np.clip(v, 0, height)) for v in (y - inner, y + inner))
        yy, xx = np.mgrid[y0:y1, x0:x1]
        disc = (xx - x) ** 2 + (yy - y) ** 2 <= inner**2
        if disc.any() and float((mask[y0:y1, x0:x1][disc] > 0).mean()) > 0.12:
            continue  # Coloured all over: water or scenery, not a ring around a portrait.
        out.append(MarkerDetection(x, y, side, "bubble", cover, 0.0, 2 * radius))
    return out


# -------------------------------------------------------------------------- tracking


@dataclass(slots=True)
class FighterObservation:
    """One measured fighter position, before it becomes a schema `Observation`."""

    screen_side: Side
    x: float
    y: float
    vx: float
    vy: float
    offscreen: bool
    near_ledge: Side | None
    stage_rel_x: float | None
    stage_rel_y: float | None
    confidence: float

    def to_value(self) -> dict[str, Any]:
        def short(v: float | None, digits: int) -> float | None:
            return None if v is None else round(float(v), digits)

        return {
            "x": short(self.x, 2),
            "y": short(self.y, 2),
            "vx": short(self.vx, 1),
            "vy": short(self.vy, 1),
            "offscreen": self.offscreen,
            "near_ledge": self.near_ledge,
            "stage_rel_x": short(self.stage_rel_x, 4),
            "stage_rel_y": short(self.stage_rel_y, 4),
        }


class _Kalman:
    """Constant-velocity filter; both axes share one covariance."""

    def __init__(self, x: float, y: float, t: float, accel: float, noise: float):
        self.pos, self.vel = np.array([x, y], float), np.zeros(2)
        self.p = np.array([[noise**2, 0.0], [0.0, 600.0**2]])
        self.t, self.accel, self.noise = t, accel, noise

    def predict(self, t: float) -> None:
        dt = max(0.0, t - self.t)
        f = np.array([[1.0, dt], [0.0, 1.0]])
        self.pos = self.pos + dt * self.vel
        self.p = f @ self.p @ f.T + self.accel**2 * np.array([[dt**4 / 4, dt**3 / 2], [dt**3 / 2, dt**2]])
        self.t = t

    def camera(self, before: StageGeometry, after: StageGeometry) -> None:
        """Carry the state along with the stage when the camera pans or zooms."""
        scale = after.stage_width_px / before.stage_width_px
        self.pos = np.array(after.left_ledge) + scale * (self.pos - np.array(before.left_ledge))
        self.vel = scale * self.vel

    @property
    def spread(self) -> float:
        return float(self.p[0, 0] + self.noise**2)

    def update(self, x: float, y: float) -> None:
        gain = self.p[:, 0] / self.spread
        error = np.array([x, y]) - self.pos
        self.pos, self.vel = self.pos + gain[0] * error, self.vel + gain[1] * error
        self.p = self.p - np.outer(gain, self.p[0])


@dataclass(slots=True)
class _Track:
    filter: _Kalman | None = None
    seen_t: float | None = None
    named_t: float | None = None  # last picture in which the marker proved itself: letters or a ring
    kind: str = "tag"
    segment: int = 0
    pending: list[tuple[float, MarkerDetection]] = field(default_factory=list)


def assign_pair(costs: np.ndarray, skip: float) -> list[int | None]:
    """Cheapest joint assignment of two tracks to distinct detections; `skip` leaves one out."""
    options = [None, *range(costs.shape[1])]
    best, chosen = math.inf, [None, None]
    for a, b in itertools.product(options, options):
        if a is not None and a == b:
            continue
        cost = (skip if a is None else costs[0, a]) + (skip if b is None else costs[1, b])
        if cost < best:
            best, chosen = cost, [a, b]
    return chosen


class FighterTracker:
    """Follows P1 (`left`) and P2 (`right`) by marker colour, position, and motion.

    Colour alone names the player, so two crossing fighters cannot swap. Motion picks the
    right one among several blobs of the same colour, and decides how long a lost fighter
    may be picked up again at once. Farther away (respawn, end of a zoom) a marker must show
    in `need` pictures in a row, and starts a new `meta["segment"]`.
    """

    def __init__(
        self,
        *,
        need: int = 3,
        min_label: float = 0.35,
        require_label: bool = True,
        accel: float = 9000.0,
        noise: float = 3.0,
        gate_px: tuple[float, float] = (45.0, 260.0),
        forget_s: float = 0.5,
        find_bubbles: bool = True,
    ):
        self.need = need
        self.min_label = min_label
        self.require_label = require_label
        self.accel = accel
        self.noise = noise
        self.gate_px = gate_px
        self.forget_s = forget_s
        self.find_bubbles = find_bubbles
        self._tracks: dict[Side, _Track] = {side: _Track() for side in SIDES}
        self._stage: StageGeometry | None = None

    def detect(self, picture: np.ndarray) -> list[MarkerDetection]:
        hsv = cv2.cvtColor(picture, cv2.COLOR_BGR2HSV)
        found = detect_tags(picture, hsv)
        if self.find_bubbles:
            named = {d.side for d in found if d.label >= self.min_label}
            missing = [side for side in SIDES if side not in named]
            if missing:
                found += detect_bubbles(picture, hsv, sides=missing)
        return found

    def _gate(self, track: _Track) -> float:
        return float(np.clip(4.0 * math.sqrt(track.filter.spread), *self.gate_px))

    def push(
        self, t: float, picture: np.ndarray, stage: StageGeometry | None = None
    ) -> dict[Side, tuple[FighterObservation | None, dict[str, Any]]]:
        """Advance by one distinct picture. A side that was not seen maps to `(None, meta)`."""
        return self.update(t, self.detect(picture), stage)

    def update(
        self, t: float, found: list[MarkerDetection], stage: StageGeometry | None = None
    ) -> dict[Side, tuple[FighterObservation | None, dict[str, Any]]]:
        stage = stage or StageGeometry.unknown()
        before, self._stage = self._stage, stage
        costs = np.full((2, len(found)), math.inf)
        for row, side in enumerate(SIDES):
            track = self._tracks[side]
            if track.filter is None:
                continue
            if t - track.seen_t > self.forget_s:
                track.filter = None
                continue
            track.filter.predict(t)
            if before and before.status == "ok" and stage.status == "ok" and track.kind == "tag":
                track.filter.camera(before, stage)
            gate = self._gate(track)
            for column, d in enumerate(found):
                if d.side != side or d.kind != track.kind:
                    continue
                away = math.dist((d.x, d.y), track.filter.pos)
                # A bare triangle may only continue a fresh track, close to where it should be.
                bare = d.kind == "tag" and d.label < self.min_label
                if away <= (0.5 * gate if bare else gate) and not (bare and t - track.named_t > 0.15):
                    costs[row, column] = 8.0 * away / gate + 8.0 * (1.0 - d.quality)
        chosen = assign_pair(costs, skip=20.0)
        out = {}
        for side, column in zip(SIDES, chosen):
            track = self._tracks[side]
            if column is not None:
                d = found[column]
                track.filter.update(d.x, d.y)
                track.pending.clear()
            else:
                d = self._acquire(t, side, found)
            if d is None:
                out[side] = (None, self._missing(track, t))
                continue
            track.seen_t, track.kind = t, d.kind
            if d.kind == "bubble" or d.label >= self.min_label:
                track.named_t = t
            out[side] = (self._observe(side, track, d, stage), self._meta(track, d))
        return out

    def _acquire(self, t: float, side: Side, found: list[MarkerDetection]) -> MarkerDetection | None:
        """Start again from a marker that no prediction explains, once it has proven itself."""
        track = self._tracks[side]
        fresh = [
            d
            for d in found
            if d.side == side
            and (d.kind == "bubble" or ((d.label >= 0.5 or not self.require_label) and 9 <= d.size <= 20))
        ]
        if not fresh:
            track.pending.clear()
            return None
        d = max(fresh, key=lambda d: (d.kind == "tag", d.quality))
        if track.pending:
            last_t, last = track.pending[-1]
            reach = 25.0 + 1500.0 * (t - last_t)
            resized = abs(last.size - d.size) > (14 if d.kind == "bubble" else 7)
            if last.kind != d.kind or resized or math.dist((last.x, last.y), (d.x, d.y)) > reach:
                track.pending.clear()
        track.pending.append((t, d))
        need = self.need if d.label >= self.min_label else self.need + 1
        if len(track.pending) < need:
            return None
        t0, first = track.pending[-min(2, need)]
        track.pending = []
        track.named_t = t
        track.filter = _Kalman(first.x, first.y, t0, self.accel, self.noise)
        track.filter.predict(t)
        track.filter.update(d.x, d.y)
        track.segment += 1
        return d

    def _missing(self, track: _Track, t: float) -> dict[str, Any]:
        meta: dict[str, Any] = {"segment": track.segment, "kind": None}
        if track.pending:
            meta["why"] = "starting"
        if track.filter is not None:
            meta["predicted"] = {"x": round(float(track.filter.pos[0]), 1), "y": round(float(track.filter.pos[1]), 1)}
            meta["unseen_s"] = round(t - track.seen_t, 3)
        return meta

    @staticmethod
    def _meta(track: _Track, d: MarkerDetection) -> dict[str, Any]:
        return {"segment": track.segment, "kind": d.kind, "label": round(d.label, 3), "size": d.size}

    @staticmethod
    def _observe(side: Side, track: _Track, d: MarkerDetection, stage: StageGeometry) -> FighterObservation:
        offscreen = d.kind == "bubble"
        rel_x = rel_y = None
        near: Side | None = None
        if stage.status == "ok" and not offscreen:
            rel_x, rel_y = stage.relative(d.x, d.y)
            near = near_ledge(rel_x, rel_y)
        confidence = d.quality if d.kind == "bubble" or d.label > 0 else 0.5 * d.quality
        vx, vy = track.filter.vel
        return FighterObservation(
            side, d.x, d.y, float(vx), float(vy), offscreen, near, rel_x, rel_y, round(min(1.0, confidence), 4)
        )


def near_ledge(
    rel_x: float, rel_y: float, *, across: float = 0.08, above: float = 0.12, below: float = 0.14
) -> Side | None:
    """The ledge within `across` stage widths of a marker that is about level with the deck."""
    if abs(abs(rel_x) - 1.0) / 2.0 > across or not -above <= rel_y <= below:
        return None
    return "left" if rel_x < 0 else "right"


# --------------------------------------------------------------------------- streaming


def observe_tracking(
    frames: Iterable[tuple[int, float, np.ndarray]],
    geometry: ScreenGeometry,
    *,
    source_id: str | None = None,
    geometry_id: str | None = None,
    stage_tracker: StageLedgeTracker | None = None,
    fighter_tracker: FighterTracker | None = None,
    dup_tol: float = 0.15,
) -> Iterator[Observation]:
    """Stream three causal rows per frame: `stage_ledges`, then `fighter_pos` left and right.

    A repeated picture repeats its rows (`meta["duplicate_frame"]`) without counting as new
    evidence, so stretched webcam footage cannot confirm itself.
    """
    stage_tracker = stage_tracker or StageLedgeTracker()
    fighter_tracker = fighter_tracker or FighterTracker()
    geometry_id = geometry_id or geometry.mode
    screen = {"screen": list(SCREEN), "roi": [0, 0, *SCREEN], "scale": 1}
    matrix: np.ndarray | None = None
    shape: tuple[int, ...] | None = None
    thumbs: deque[np.ndarray] = deque(maxlen=1)
    rois: deque[np.ndarray] = deque(maxlen=1)
    picture_id = -1
    seen: dict[str, float | None] = {"global": None, "left": None, "right": None}
    stage = StageGeometry.unknown()
    fighters: dict[Side, tuple[FighterObservation | None, dict[str, Any]]] = {}

    for frame, t, image in frames:
        if shape != image.shape[:2]:
            shape = image.shape[:2]
            matrix = geometry.roi_matrix(screen, image.shape)
        if geometry.mode == "full" and shape == (SCREEN[1], SCREEN[0]):
            picture = image
        else:
            picture = cv2.warpPerspective(
                image, matrix, SCREEN, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )
        thumb = cv2.resize(picture, (64, 36), interpolation=cv2.INTER_AREA)
        roi = cv2.resize(picture, (320, 180), interpolation=cv2.INTER_AREA).astype(np.float32)
        duplicate = _is_duplicate_frame(
            thumbs[0] if thumbs else None, thumb, rois[0] if rois else None, roi, dup_tol
        )
        # A tag is far too small to move the mean: a repeat must also match everywhere.
        duplicate = duplicate and float(np.abs(roi - rois[0]).max()) <= 16.0
        t_round = round(float(t), 3)
        if not duplicate:
            picture_id += 1
            thumbs.append(thumb)
            rois.append(roi)
            stage = stage_tracker.push(float(t), picture)
            fighters = fighter_tracker.push(float(t), picture, stage)
        common = {
            "frame": frame,
            "t": t_round,
            "picture_id": picture_id,
            "decided_t": t_round,
            "source_id": source_id,
            "geometry_id": geometry_id,
        }
        value = stage.to_value()
        yield Observation(
            seen_since=seen["global"],
            screen_side="global",
            field="stage_ledges",
            value=value,
            confidence=stage.confidence if value else None,
            status="ok" if value else "unknown",
            why=stage.why,
            model_version=STAGE_VERSION,
            meta={"duplicate_frame": duplicate, "extrapolated_s": stage.extrapolated_s},
            **common,
        )
        if value:
            seen["global"] = t_round
        for side in SIDES:
            fighter, meta = fighters[side]
            why = "off screen, seen in the bubble" if fighter and fighter.offscreen else "tag seen"
            yield Observation(
                seen_since=seen[side],
                screen_side=side,
                field="fighter_pos",
                value=fighter.to_value() if fighter else None,
                confidence=fighter.confidence if fighter else None,
                status="ok" if fighter else ("starting" if meta.get("why") == "starting" else "unknown"),
                why=why if fighter else meta.get("why", "no marker of this colour"),
                model_version=FIGHTER_VERSION,
                meta={"duplicate_frame": duplicate, **meta},
                **common,
            )
            if fighter:
                seen[side] = t_round
