"""Causal main-stage geometry and two-fighter tracking from pictures alone.

Three cues need no character sprites and no game assets:

- the small red (P1) or blue (P2) triangle below each fighter's name tag, or below a `P1` or `P2`
  where there is no name, and the coloured ring of the magnifying bubble that replaces it when a
  fighter leaves the screen;
- what the fighter below a visible tag looks like, learned online. The game hides both tags when
  the camera is close; the body is then followed for up to three seconds;
- the main stage deck: the longest straight horizontal edge, whose two ends are the ledges.

`x, y` is the tip of the triangle, just above the head, or where it would be above a followed
body. It is not the body or the feet. Rows from a tag have status `ok`; rows from a body have
status `weak`, `meta["source"] = "body_track"`, and as confidence the calibrated chance of being
right. Nothing else is filled in: a fighter that is not seen in a picture gets `value=None`,
with the prediction kept apart in `meta["predicted"]` (docs/M3-TRACKING-DESIGN.md).

This module never imports ground-truth telemetry.
"""

from __future__ import annotations

import itertools
import math
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Any, Iterable, Iterator, Literal, Sequence

import cv2
import numpy as np

from smash_vl.geometry import ScreenGeometry
from smash_vl.readers.broadcast_profile import ExclusionZone, mask_excluded_hsv, point_in_zones
from smash_vl.readers.timer import _is_duplicate_frame
from smash_vl.schema import Observation

cv2.setNumThreads(1)

STAGE_VERSION = "stage-ledges-v2"
FIGHTER_VERSION = "fighter-marker-body-v3"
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
# The thin line under each fighter's percentage has the player's colour. Canonical `x, y, w, h`.
HUD_LINE: dict[Side, tuple[int, int, int, int]] = {"left": (395, 667, 75, 3), "right": (888, 667, 75, 3)}
PORT_TAG = "port_tag"  # `MarkerDetection.source` of a tag that says P1 or P2 instead of a name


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
class _Ghost:
    """Where the stage should be after its edge was lost, in half-resolution pixels."""

    left: np.ndarray
    right: np.ndarray
    doubt: float  # standard deviation of the logarithm of the width
    slack: float  # how far the corners may be off

    @property
    def width(self) -> float:
        return float(self.right[0] - self.left[0])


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


class _CameraFlow:
    """Similarity between consecutive pictures from the scenery, at quarter resolution.

    Scenery far behind the stage moves less than the stage does when the camera zooms, so this
    is a fallback for when the stage itself cannot be followed.
    """

    def __init__(self) -> None:
        self.tracks: tuple[np.ndarray, np.ndarray] | None = None  # points before and now, canonical pixels
        self.scale: float | None = None  # zoom of the scenery since the picture before, if it is known
        self._grey: np.ndarray | None = None
        self._open = np.full((SCREEN[1] // 4, SCREEN[0] // 4), 255, np.uint8)
        for x, y, w, h in HUD_BOXES:
            self._open[y // 4 : (y + h) // 4, x // 4 : (x + w) // 4] = 0

    def push(self, half_grey: np.ndarray) -> np.ndarray | None:
        """2x3 matrix in canonical pixels, or `None` at a cut or without enough texture."""
        grey = cv2.resize(half_grey, (SCREEN[0] // 4, SCREEN[1] // 4), interpolation=cv2.INTER_AREA)
        before, self._grey = self._grey, grey
        self.tracks = self.scale = None
        if before is None:
            return None
        points = cv2.goodFeaturesToTrack(before, 120, 0.01, 9, mask=self._open)
        if points is None or len(points) < 12:
            return None
        moved, ok, _ = cv2.calcOpticalFlowPyrLK(before, grey, points, None, winSize=(13, 13), maxLevel=3)
        keep = ok.ravel() == 1
        self.tracks = 4.0 * points[keep, 0], 4.0 * moved[keep, 0]
        if keep.sum() < 12:
            return None
        matrix, inliers = cv2.estimateAffinePartial2D(
            points[keep], moved[keep], method=cv2.RANSAC, ransacReprojThreshold=0.7
        )
        if matrix is None or inliers.sum() < max(8, 0.2 * keep.sum()):
            return None
        scale = math.hypot(matrix[0, 0], matrix[1, 0])
        if not 0.85 < scale < 1.18:
            return None
        self.scale = scale
        matrix[:, 2] *= 4
        return matrix


class _CornerMemory:
    """What the deck looks like just inside each ledge, in stage widths so that zoom cancels.

    Learned online while both ledges are in view. Later one corner alone can be recognised,
    and the size at which it fits tells the stage width.
    """

    SIZE = (60, 24)  # 0.20 by 0.08 stage widths
    SPAN = (0.20, 0.08)

    def __init__(self, keep: int = 6):
        self.patches: dict[int, deque[np.ndarray]] = {0: deque(maxlen=keep), 1: deque(maxlen=keep)}

    def _cut(self, half: np.ndarray, corner: np.ndarray, width: float, end: int, margin: int = 0) -> np.ndarray | None:
        """Patch inside ledge `end` (0 left, 1 right), always drawn with the ledge on the left."""
        step = width * self.SPAN[0] / self.SIZE[0]
        sign = 1.0 if end == 0 else -1.0
        w, h = self.SIZE[0] + 2 * margin, self.SIZE[1] + 2 * margin
        x0 = corner[0] - sign * margin * step
        y0 = corner[1] - (margin + 1) * step
        far = x0 + sign * w * step
        if min(x0, far) < -2 or max(x0, far) > half.shape[1] + 2 or y0 + h * step > half.shape[0] + 2:
            return None
        matrix = np.float32([[sign * step, 0, x0], [0, step, y0]])
        flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        return cv2.warpAffine(half, matrix, (w, h), flags=flags, borderMode=cv2.BORDER_REPLICATE)

    def fit(self, half: np.ndarray, corner: np.ndarray, width: float, end: int) -> float:
        """Best correlation with what was learned, for this corner and stage width."""
        view = self._cut(half, corner, width, end, margin=2)
        if view is None or not self.patches[end]:
            return -1.0
        return max(float(cv2.matchTemplate(view, p, cv2.TM_CCOEFF_NORMED).max()) for p in self.patches[end])

    def learn(self, half: np.ndarray, corner: np.ndarray, width: float, end: int) -> None:
        patch = self._cut(half, corner, width, end)
        if patch is not None and self.fit(half, corner, width, end) < 0.85:
            self.patches[end].append(patch)

    def scale(
        self, half: np.ndarray, corner: np.ndarray, end: int, low: float, high: float
    ) -> tuple[float, float]:
        """`(stage width, correlation)` of the size that fits best between two widths."""
        best = (0.0, -1.0)
        for width in np.geomspace(low, high, 2 + int(math.log(high / low) / 0.03)):
            fit = self.fit(half, corner, float(width), end)
            if fit > best[1]:
                best = (float(width), fit)
        return best


class StageLedgeTracker:
    """Finds the main deck once both ledges are in view, then follows it through the camera.

    Work happens at half resolution. Each row of the edge map is scored by the segment that
    maximises `sum(edge - 0.6)`, which bridges fighters standing in the way but stops where
    the edge stops. Between pictures, optical flow on the stage itself gives camera scale and
    shift; the new edge measurement then corrects it. The scale from flow is the only source
    for a ledge that is off screen.

    A lost lock leaves a `_Ghost`: the last corners, carried on by camera motion with growing
    doubt. It gives no answer by itself, but with it one ledge in view is enough to lock again.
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
        self.relocks: list[tuple[float, str]] = []  # (t, how) each time a lock began
        self.motion: np.ndarray | None = None  # 2x3, canonical: stage plane, last picture to this one
        self.cut = False  # this picture has little in common with the one before
        self._ghost: _Ghost | None = None
        self._flow = _CameraFlow()
        self._memory = _CornerMemory()
        self._parallax = 3.0  # stage motion over scenery motion
        self._reset()
        self._grey: np.ndarray | None = None
        self._half: np.ndarray | None = None
        self._last_t: float | None = None
        self._hud = np.ones((SCREEN[1] // 2, SCREEN[0] // 2), np.uint8)
        for x, y, w, h in HUD_BOXES:
            self._hud[y // 2 : (y + h) // 2, x // 2 : (x + w) // 2] = 0

    def _reset(self) -> None:
        self._left: np.ndarray | None = None  # half-resolution points
        self._right: np.ndarray | None = None
        self._measured_t: float | None = None
        self._full_t: float | None = None
        self._scale_t: float | None = None  # both ledges seen, or the width confirmed at one corner
        self._both_run = 0
        self._trusted = False  # looked right at a corner, or stood the test of time
        self._pending: list[_Line] = []
        self._pending_one: list[tuple[int, np.ndarray, float, int]] = []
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
        top = 37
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

    @property
    def flow(self) -> _CameraFlow:
        """What moved how far since the picture before, whatever plane it is in."""
        return self._flow

    @property
    def width_px(self) -> float | None:
        """Best guess of the stage width, also without a lock. For sizes, not for positions."""
        if self._left is not None:
            return 2 * float(self._right[0] - self._left[0])
        return 2 * self._ghost.width if self._ghost and self._ghost.doubt < 0.35 else None

    def _camera(self, grey: np.ndarray, left: np.ndarray, right: np.ndarray) -> np.ndarray | None:
        """2x3 similarity taking stage points from the previous picture to this one."""
        if self._grey is None:
            return None
        h, w = grey.shape
        x0, x1 = int(max(0, left[0])), int(min(w, right[0]))
        y = 0.5 * (left[1] + right[1])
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

    def _near_plane(self, far: np.ndarray, at: np.ndarray) -> tuple[np.ndarray, float]:
        """Scenery motion turned into motion of the nearer stage plane, around the point `at`."""
        scale = math.hypot(far[0, 0], far[1, 0])
        shift = far[:, :2] @ at + far[:, 2] - at
        return at + self._parallax * shift, scale**self._parallax

    def _learn_parallax(self, far: np.ndarray, near: np.ndarray) -> None:
        middle = self._left + self._right  # canonical pixels
        a = far[:, :2] @ middle + far[:, 2] - middle
        b = near[:, :2] @ middle + near[:, 2] - middle
        if np.abs(a).max() >= 1.5:
            ratio = float(np.clip(a @ b / (a @ a), 1.0, 6.0))
            self._parallax += 0.03 * (ratio - self._parallax)

    def _lose(self, *, wrong: bool = False) -> None:
        """End the lock but remember it, unless it was wrong or never proved itself."""
        if self._left is not None and not wrong:
            if self._trusted:
                self._ghost = _Ghost(self._left.copy(), self._right.copy(), 0.03, 20.0)
            elif self._ghost is None or self._ghost.doubt > 0.3:
                self._ghost = _Ghost(self._left.copy(), self._right.copy(), 0.2, 60.0)
        self._reset()

    def _carry(self, grey: np.ndarray, far: np.ndarray | None, dt: float) -> None:
        """Move the ghost along with the camera."""
        ghost = self._ghost
        near = self._camera(grey, ghost.left, ghost.right)
        if near is not None:
            ghost.left, ghost.right = (near[:, :2] @ p + near[:, 2] for p in (ghost.left, ghost.right))
            ghost.doubt += 0.02 * dt
            ghost.slack += 30.0 * dt
        elif far is not None:
            middle, scale = self._near_plane(far, ghost.left + ghost.right)
            reach = 0.5 * scale * (ghost.right - ghost.left)
            ghost.left, ghost.right = 0.5 * middle - reach, 0.5 * middle + reach
            ghost.doubt += 0.05 * dt
            ghost.slack += 60.0 * dt
        else:
            ghost.doubt += 0.02
            ghost.slack += 10.0
        ghost.doubt, ghost.slack = min(ghost.doubt, 0.35), min(ghost.slack, 600.0)
        if not 100 < ghost.width < 2000:
            self._ghost = None

    # ---- one picture at a time

    def push(self, t: float, picture: np.ndarray) -> StageGeometry:
        """Advance by one distinct canonical 1280x720 picture."""
        half = cv2.resize(picture, (SCREEN[0] // 2, SCREEN[1] // 2), interpolation=cv2.INTER_AREA)
        grey = cv2.cvtColor(half, cv2.COLOR_BGR2GRAY)
        self._pictures += 1
        far = self._flow.push(grey)
        dt = 0.0 if self._last_t is None else t - self._last_t
        self._last_t = t
        self._half = half
        before = None if self._left is None else (self._left.copy(), self._right.copy())
        self.cut = False
        if self._grey is not None:
            old, new = (cv2.resize(g, (64, 36), interpolation=cv2.INTER_AREA) for g in (self._grey, grey))
            if float(cv2.absdiff(old, new).mean()) > self.cut_level:
                self.cut = True
                self._lose()
                if self._ghost:  # A flash or a cut: the zoom is probably about the same, the place may not be.
                    self._ghost.doubt += 0.1
                    self._ghost.slack += 200.0
                far = None
        if self._left is not None:
            self._follow(t, grey, far)
        if self._ghost and not (self._left is None and before is not None):
            self._carry(grey, far, dt)
        if self._left is None or self._pictures % 3 == 0 or self._rival or self._steps or self._measured_t != t:
            self._search(t, grey)
        self._grey = grey
        self.motion = self._plane_motion(before, far)
        return self._geometry(t)

    def _plane_motion(self, before: tuple[np.ndarray, np.ndarray] | None, far: np.ndarray | None) -> np.ndarray | None:
        """How the plane in which fighters move went from the last picture to this one."""
        if before is not None and self._left is not None:
            scale = float((self._right[0] - self._left[0]) / (before[1][0] - before[0][0]))
            if 0.8 < scale < 1.25:
                shift = (self._left + self._right) - scale * (before[0] + before[1])
                return np.array([[scale, 0.0, shift[0]], [0.0, scale, shift[1]]])
        if far is None:
            return None
        centre = np.array([SCREEN[0] / 2, SCREEN[1] / 2])
        moved, scale = self._near_plane(far, centre)
        shift = moved - scale * centre
        return np.array([[scale, 0.0, shift[0]], [0.0, scale, shift[1]]])

    def _follow(self, t: float, grey: np.ndarray, far: np.ndarray | None = None) -> None:
        w = grey.shape[1]
        matrix = self._camera(grey, self._left, self._right)
        if matrix is not None:
            if far is not None:
                self._learn_parallax(far, np.column_stack([matrix[:, :2], 2 * matrix[:, 2]]))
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
                self._full_t = self._scale_t = t
            elif errors:  # One ledge fixes the shift; the width stays that of the camera scale.
                self._left[0] += 0.6 * errors[0]
                self._right[0] += 0.6 * errors[0]
            seen = self._welcome_back(t, line, seen, w)
            if sum(seen) == 1 and line.density >= 0.8:
                # The deck runs on to the picture border: it is at least that wide.
                end = 0 if seen[0] else 1
                if (line.x1 >= w - 5) if end == 0 else (line.x0 <= 5):
                    least = line.width
                    if self._right[0] - self._left[0] < least:
                        self._set_width(end, least)
            if any(seen) or (self._left[0] < 0 and self._right[0] > w):
                self._measured_t = t
                self._density = line.density
        self._visible = (seen[0], seen[1])
        self._use_memory(t, line)
        width = 2 * float(self._right[0] - self._left[0])
        if (
            t - self._measured_t > 5 * self.coast_s
            or t - self._scale_t > self.max_extrapolated_s
            or not 0.6 * self.min_width < width < 4000
        ):
            self._lose()

    def _use_memory(self, t: float, line: _Line | None) -> None:
        """Learn both corners while both are in view; check the width at one corner otherwise."""
        both = all(self._visible) and line is not None and line.density >= 0.85
        self._both_run = self._both_run + 1 if both else max(0, self._both_run - 2)
        width = float(self._right[0] - self._left[0])
        if both and self._both_run % 9 == 0:
            corners = ((0, self._left), (1, self._right))
            if any(self._memory.fit(self._half, corner, width, end) >= 0.7 for end, corner in corners):
                self._trust()
            elif self._both_run >= (18 if self._ghost is None or self._ghost.doubt > 0.25 else 36):
                self._trust()
            if self._trusted:
                for end, corner in corners:
                    self._memory.learn(self._half, corner, width, end)
        elif sum(self._visible) == 1 and self._pictures % 5 == 0:
            end = 0 if self._visible[0] else 1
            corner = (self._left, self._right)[end]
            found, fit = self._memory.scale(self._half, corner, end, 0.88 * width, 1.14 * width)
            if fit >= 0.75:
                self._set_width(end, width + 0.4 * (found - width))
                self._scale_t = t
                self._trust()
                self._memory.learn(self._half, corner, float(self._right[0] - self._left[0]), end)

    def _trust(self) -> None:
        self._trusted, self._ghost = True, None

    def _set_width(self, end: int, width: float) -> None:
        """Move the ledge that is out of view so that the stage is this wide."""
        if end == 0:
            self._right[0] = self._left[0] + width
        else:
            self._left[0] = self._right[0] - width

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
        self._full_t = self._scale_t = t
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
        # A hanging fighter hides the corner of the front edge but not that of the lower lip: one
        # corner alone may not move the deck far.
        lift = line.y0 - 0.5 * (self._left[1] + self._right[1])
        far = len(gains) == 1 and abs(lift) > 0.06 * float(self._right[0] - self._left[0])
        if not steady or far or abs(step) < 4 or (step < 0 and t == self._measured_t):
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
        if line is not None and not locked and not in_view:
            self._search_one(t, line, w)
            return
        if line is None or line.density < (0.75 if locked else 0.85):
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
        need = self.need * (2 if locked else 1)
        if not locked and self._doubtful(line):
            need = 7 * self.need
        if len(pending) >= need:
            wide_enough = self.min_width <= 2 * line.width <= self.max_width
            if locked:
                self._lose(wrong=True)
            self._reset()
            if not in_view or not wide_enough:
                return  # The old lock was wrong, and this picture cannot replace it.
            self.relocks.append((round(t, 3), "both ledges"))
            self._left = np.array([line.x0, line.y0], float)
            self._right = np.array([line.x1, line.y1], float)
            self._measured_t = self._full_t = self._scale_t = t
            self._visible = (True, True)
            self._density = line.density

    def _doubtful(self, line: _Line) -> bool:
        """An edge with two ends whose size contradicts the stage lost a moment ago: a platform."""
        ghost = self._ghost
        if ghost is None or abs(math.log(line.width / ghost.width)) < 0.15 + 2 * ghost.doubt:
            return False
        ends = ((0, line.x0, line.y0), (1, line.x1, line.y1))
        return all(self._memory.fit(self._half, np.array([x, y]), line.width, end) < 0.6 for end, x, y in ends)

    def _search_one(self, t: float, line: _Line, w: int) -> None:
        """Lock again on one ledge: its place is measured, the stage width is remembered."""
        ends = [i for i, x in enumerate((line.x0, line.x1)) if 5 < x < w - 5 and not self._beside_hud(x, line.y0)]
        ghost = self._ghost
        if ghost is None or line.density < 0.8 or len(ends) != 1:
            self._miss(self._pending_one)
            return
        end = ends[0]
        corner = np.array([line.x0, line.y0] if end == 0 else [line.x1, line.y1], float)
        low, high = (ghost.width * math.exp(k * (0.06 + 1.5 * ghost.doubt)) for k in (-1, 1))
        width, fit = self._memory.scale(self._half, corner, end, low, high)
        off = math.dist(corner, ghost.left if end == 0 else ghost.right)
        # How the width is known: seen at this corner, carried by the camera, or hardly at all.
        if fit >= 0.7 and off <= 3 * ghost.slack + 60:
            how = 0
        else:
            how = 1 if ghost.doubt <= 0.3 and off <= ghost.slack + 20 else 2
            width = max(ghost.width, line.width)
        if (
            (how == 2 and line.density < 0.85)
            or not (0.35 if how == 2 else 0.12) * width <= line.width <= 1.08 * width
            or not self.min_width <= 2 * width <= 4000
        ):
            self._miss(self._pending_one)
            return
        pending = self._pending_one
        if pending and (pending[-1][0] != end or math.dist(pending[-1][1], corner) > 34):
            pending.clear()
        pending.append((end, corner, width, how))
        self._misses = 0
        how = max(p[3] for p in pending[-self.need :])
        if len(pending) < self.need * (2 if how == 2 else 1):
            return
        width = float(np.median([p[2] for p in pending[-self.need :]]))
        doubt = ghost.doubt
        self._reset()
        if how == 0:
            self._trust()
        self._left, self._right = corner.copy(), corner.copy()
        self._set_width(end, max(width, line.width))
        self._measured_t = self._full_t = t
        # Without a fit the width is only as good as the ghost: let it expire sooner.
        self._scale_t = t - (0.0, min(20.0 * doubt, 0.5 * self.max_extrapolated_s), 0.6 * self.max_extrapolated_s)[how]
        self._full_t = self._scale_t
        self._visible = (end == 0, end == 1)
        self._density = line.density
        self.relocks.append((round(t, 3), f"one ledge, width {('recognised', 'carried', 'uncertain')[how]}"))

    def _geometry(self, t: float) -> StageGeometry:
        if self._left is None:
            return StageGeometry.unknown()
        stale = t - self._measured_t
        if stale > self.coast_s:
            return StageGeometry.unknown("deck edge not seen")
        left, right = 2 * self._left, 2 * self._right
        away = t - self._scale_t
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
    """One player-coloured marker in one picture, or a body found by a learned detector.

    A body (`learned_tracking`) has no `side` unless its model names players, and `size` is then the
    width of its box. `x, y` is the tip of the triangle in either case, or where it would be.
    """

    x: float
    y: float
    side: Side | None
    kind: Literal["tag", "bubble", "body"]
    quality: float
    label: float = 0.0  # evidence for a name right above the triangle, 0..1
    size: float = 0.0
    source: str = "marker"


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
    patch = picture[max(0, y0) : y0 + 32, x0:x1]
    strip = patch.min(axis=2)
    # Real tag letters are white (low chroma); glowing coloured stage lights are not.
    ink = (cv2.morphologyEx(strip, cv2.MORPH_TOPHAT, np.ones((7, 7), np.uint8)) >= 45) & (patch.max(axis=2) - strip <= 80)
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


def _is_port_tag(mask: np.ndarray, x: int, y: int, w: int, h: int) -> bool:
    """Is this blob of a player's colour the triangle under a `P1` or `P2` of the same colour?

    It needs both the triangle and the letters in the player's colour, so it is strict: scenery that
    passes for the white letters of a name does not pass here.
    """
    middle, tip = x + w / 2, y + h
    if not (12 <= w <= 20 and 6 <= h <= 12) or tip < 40 or _in_hud(middle, tip - h / 2):
        return False
    blob = mask[y:tip, x : x + w] > 0
    yy, xx = np.mgrid[0:h, 0:w] + 0.5
    ideal = np.abs(xx - w / 2) <= w / 2 * (1 - yy / h) + 0.8
    if (blob & ideal).sum() < 0.6 * (blob | ideal).sum():
        return False
    left = max(0, round(middle) - 18)
    letters = mask[tip - 37 : tip - 14, left : round(middle) + 18] > 0
    around = mask[max(0, tip - 46) : tip - 11, max(0, left - 10) : round(middle) + 28] > 0
    return bool(letters.mean() >= 0.35 and around.sum() - letters.sum() <= 0.25 * letters.sum())


def port_tags(picture: np.ndarray) -> list[tuple[Side, float, float]]:
    """`(side, x, y)` of the triangle tip under every coloured `P1` or `P2` on a canonical picture.

    A player without a name gets these coloured letters. `side` goes by colour: red is `left`.
    """
    hsv = cv2.cvtColor(picture, cv2.COLOR_BGR2HSV)
    out: list[tuple[Side, float, float]] = []
    for side in SIDES:
        mask = _colour_mask(hsv, MARKER_HSV[side])
        for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            x, y, w, h = cv2.boundingRect(contour)
            if _is_port_tag(mask, x, y, w, h):
                out.append((side, x + w / 2, float(y + h)))
    return out


def hud_colours(picture: np.ndarray) -> dict[Side, str | None]:
    """The player colour of each HUD panel on a canonical picture; `None` where it is not clearly red or blue.

    Only the line under the percentage counts. The rest of a panel proves nothing: the digits turn
    red with damage, and the portrait has the colours of the character.
    """
    out: dict[Side, str | None] = {}
    for side, (x, y, w, h) in HUD_LINE.items():
        hue, full, bright = np.moveaxis(cv2.cvtColor(picture[y : y + h, x : x + w], cv2.COLOR_BGR2HSV), 2, 0)
        strong = (full > 120) & (bright > 90)
        share = {
            "red": float((strong & ((hue >= 170) | (hue <= 6))).mean()),
            "blue": float((strong & (hue >= 99) & (hue <= 116)).mean()),
        }
        best = max(share, key=share.get)
        out[side] = best if share[best] >= 0.8 and sum(share.values()) - share[best] <= 0.1 else None
    return out


def detect_tags(picture: np.ndarray, hsv: np.ndarray | None = None, *, min_shape: float = 0.6) -> list[MarkerDetection]:
    """Downward player-coloured triangles, about 7 to 26 px wide on the canonical plane.

    `min_shape` is the overlap with an ideal triangle. With clear letters above, a worse
    overlap is enough: compression and effects eat into a shape this small. A `P1` or `P2` in the
    player's colour is as good as a name, and marked by `source`.
    """
    hsv = cv2.cvtColor(picture, cv2.COLOR_BGR2HSV) if hsv is None else hsv
    h, w = picture.shape[:2]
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
            port = _is_port_tag(mask, x, y, bw, bh)
            if not port:
                if not (8 <= bw <= 26 and 1.0 <= bw / bh <= 2.6):
                    continue
                # Blue scenery/crystals are paler cyan (H~102-104, S~135-165) than real P2 blue (H~104-108, S~185-215).
                if side == "right":
                    tri_hsv = hsv[y : y + bh, x : x + bw][blob]
                    if float(np.median(tri_hsv[:, 0])) < 104.0 or float(np.median(tri_hsv[:, 1])) < 170.0:
                        continue
                # A real name-tag triangle sits isolated beside its flanks (never check directly above,
                # where partially-obscured P1/P2 port letters share the same mask, nor below the tip).
                oy0, oy1 = max(0, y - 4), min(h, y + bh + 2)
                ox0, ox1 = max(0, x - 12), min(w, x + bw + 12)
                iy0, iy1 = max(oy0, y - 2), min(oy1, y + bh + 2)
                ix0, ix1 = max(ox0, x - 2), min(ox1, x + bw + 2)
                inner = int((mask[iy0:iy1, ix0:ix1] > 0).sum())
                surr = int((mask[oy0:oy1, ox0:ox1] > 0).sum()) - inner
                if surr >= 18 and surr > 0.35 * max(inner, 1):
                    continue
            label = 1.0 if port else _label_score(picture, cx, y + bh)
            if shape < min_shape and label < 0.5:
                continue
            source = PORT_TAG if port else "marker"
            quality = 0.4 * shape + 0.6 * label
            out.append(MarkerDetection(cx, float(y + bh), side, "tag", quality, label, float(bw), source))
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
    ignore: Iterable[tuple[float, float, float]] = (),
) -> list[MarkerDetection]:
    """Coloured rings near the picture border: a fighter shown in the off-screen bubble.

    At most one per side. Nothing inside the discs `ignore`, each `x, y, radius`, counts.
    """
    width, height = SCREEN
    hsv = cv2.cvtColor(picture, cv2.COLOR_BGR2HSV) if hsv is None else hsv
    out: list[MarkerDetection] = []
    cos, sin = np.cos(_RING_ANGLES), np.sin(_RING_ANGLES)
    for side in sides:
        mask = _colour_mask(hsv, RING_HSV[side])
        band = reach + radii[1]
        mask[band : height - band, band : width - band] = 0
        for x, y, radius in ignore:
            cv2.circle(mask, (round(x), round(y)), round(radius), 0, -1)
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


@dataclass(slots=True)
class _Place:
    """Where a ring has been seen in the picture, whatever the camera did."""

    x: float
    y: float
    size: float
    last_t: float
    still_t: float | None = None  # when its pixels were last found unchanged
    still_s: float = 0.0  # for how long in all they were seen unchanged
    since: float = 0.0  # start of the present unbroken stay, changing inside or not


class OverlayGuard:
    """Tells the magnifying bubble from round artwork of the broadcast, such as the logo of an event.

    Both are rings of a player's colour near the border. But the bubble shows a living fighter and
    follows it, while a logo keeps its very pixels as the game moves on around it. So a ring is
    dropped when its whole disc is the same as `LOOK_BACK_S` before. That needs no warm-up: a
    bubble that has just opened differs from what was there before, and a logo does not.

    - A new picture of the encoder (a keyframe) redraws the logo a little. A place found still is
      therefore distrusted for `DISTRUST_S` more.
    - A place seen still for `LEARN_S` in all, or a ring that has not moved for as long in one go,
      whatever it shows, is an overlay for the rest of the video. Its disc is then left out of the
      search, so that it cannot hide a real bubble of the same colour either.
    - While the whole picture stands still, nothing can be told. Then only a bubble that was alive
      just before goes on.
    """

    LOOK_BACK_S = 0.06
    STILL = 3.0  # mean change of the disc, of 255. Logos: 0.5 or less in 95% of pictures; real bubbles: 22 and more
    SCENE = 0.01  # least share of the picture that must have changed for stillness to mean anything
    DISTRUST_S = 0.5
    LEARN_S = 2.5
    SAME_PX = 12.0  # a logo with two rings is measured now by one, now by the other
    FIXED_PX = 4.0
    GAP_S = 0.25

    def __init__(self) -> None:
        self.overlays: list[tuple[float, float, float]] = []  # learned discs: x, y, radius
        self._places: list[_Place] = []
        self._past: deque[tuple[float, np.ndarray]] = deque()
        self._alive: dict[Side, tuple[float, float, float]] = {}  # t, x, y of the last living bubble

    def find(self, t: float, picture: np.ndarray, hsv: np.ndarray, sides: Iterable[Side]) -> list[MarkerDetection]:
        """The living bubbles of these sides. Call it for every picture, also with no side to look for."""
        while len(self._past) > 1 and t - self._past[1][0] >= self.LOOK_BACK_S - 1e-3:
            self._past.popleft()
        before = self._past[0][1] if self._past and t - self._past[0][0] >= self.LOOK_BACK_S - 1e-3 else None
        self._places = [p for p in self._places if p.still_s > 0 or t - p.last_t <= self.DISTRUST_S]
        out = []
        for side in sides:
            skip = list(self.overlays)
            for _ in range(3):  # Artwork must not hide a bubble elsewhere.
                found = detect_bubbles(picture, hsv, sides=(side,), ignore=skip)
                if not found:
                    break
                if self._is_alive(t, picture, before, found[0]):
                    out += found
                    break
                skip.append((found[0].x, found[0].y, found[0].size / 2 + 6))
        self._past.append((t, picture))
        return out

    def _is_alive(self, t: float, picture: np.ndarray, before: np.ndarray | None, d: MarkerDetection) -> bool:
        still = None if before is None else self._still(picture, before, d)
        if still is None:
            seen_t, x, y = self._alive.get(d.side, (-math.inf, 0.0, 0.0))
            return t - seen_t <= self.DISTRUST_S and math.dist((x, y), (d.x, d.y)) <= d.size
        place = self._note(t, d, still)
        if max(place.still_s, t - place.since) >= self.LEARN_S:
            self.overlays.append((place.x, place.y, place.size / 2 + 6))
            self._places.remove(place)
            return False
        if still or (place.still_t is not None and t - place.still_t <= self.DISTRUST_S):
            return False
        self._alive[d.side] = (t, d.x, d.y)
        return True

    def _note(self, t: float, d: MarkerDetection, still: bool) -> _Place:
        """Remember the ring, and how long it has been where it is."""
        at = (d.x, d.y)
        place = min(self._places, key=lambda p: math.dist((p.x, p.y), at), default=None)
        if place is None or math.dist((place.x, place.y), at) > self.SAME_PX:
            place = _Place(d.x, d.y, d.size, t, since=t)
            self._places.append(place)
        if t - place.last_t > self.GAP_S or math.dist((place.x, place.y), at) > self.FIXED_PX:
            place.since = t
            place.x, place.y = at
        if still:
            if place.still_t is not None and t - place.still_t <= self.GAP_S:
                place.still_s += t - place.still_t
            place.still_t = t
        place.last_t, place.size = t, max(place.size, d.size)
        return place

    def _still(self, picture: np.ndarray, before: np.ndarray, d: MarkerDetection) -> bool | None:
        """Is the disc what it was, although the game moved? `None` if the game stood still too."""
        r = d.size / 2
        x0, x1 = (int(np.clip(v, 0, SCREEN[0])) for v in (d.x - r, d.x + r + 1))
        y0, y1 = (int(np.clip(v, 0, SCREEN[1])) for v in (d.y - r, d.y + r + 1))
        box = np.s_[y0:y1, x0:x1]
        yy, xx = np.mgrid[box]
        disc = (xx - d.x) ** 2 + (yy - d.y) ** 2 <= r**2  # with the ring, which tells when it moves
        if not disc.any() or cv2.absdiff(picture[box], before[box]).max(axis=2)[disc].mean() > self.STILL:
            return False
        small = [cv2.resize(p, (160, 90), interpolation=cv2.INTER_AREA) for p in (picture, before)]
        moved = float((cv2.absdiff(*small).max(axis=2) > 16).mean())
        return True if moved >= self.SCENE else None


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


def assign_pair(costs: np.ndarray, skip: float, clash: np.ndarray | None = None) -> list[int | None]:
    """Cheapest joint assignment of two tracks to distinct detections; `skip` leaves one out.

    `clash[a, b]` is an extra cost for choosing `a` and `b` together.
    """
    options = [None, *range(costs.shape[1])]
    best, chosen = math.inf, [None, None]
    for a, b in itertools.product(options, options):
        if a is not None and a == b:
            continue
        cost = (skip if a is None else costs[0, a]) + (skip if b is None else costs[1, b])
        if clash is not None and a is not None and b is not None:
            cost += clash[a, b]
        if cost < best:
            best, chosen = cost, [a, b]
    return chosen


class _Body:
    """What one fighter looks like below the tag, learned online, and where it is now.

    Everything is measured on a view scaled so that the stage is `UNIT` pixels wide; zoom
    then changes neither sizes nor patches. No picture of any character is stored in advance.
    """

    UNIT = 320.0
    BOX = (40, 46)  # body box: this wide, and this far down from the tip
    BINS = 12
    FAINT = 1e-3  # histogram share below which a colour is no evidence
    WHITE = 0.35  # how far the flash goes towards white
    CUT = 0.3  # likelihood of an ordinary pixel around the body

    def __init__(self) -> None:
        self.inside: np.ndarray | None = None  # colour histogram of the fighter
        self.glow: np.ndarray | None = None  # the same, flashing white: how the game draws intangible fighters
        self.outside: np.ndarray | None = None  # and of what surrounds it
        self.shape = self._prior()  # soft silhouette in the body box
        self.usual = 0.0  # colour score at places confirmed by a tag
        self.lessons = 0
        self.patch: np.ndarray | None = None
        self.pos: np.ndarray | None = None  # tip of the triangle, canonical pixels
        self.vel = np.zeros(2)  # stage widths per second, camera motion removed
        self.flown = np.zeros(2)  # the velocity used for the last prediction
        self.tag_t: float | None = None
        self.good_t: float | None = None
        self.trust: np.ndarray | None = None  # motion, margin, colour contrast; smoothed over 0.2 s
        self.refound = False  # lost since the last tag, and found again by looks alone
        self.shown_t: float | None = None  # last time it was sure enough to be reported
        self.steady = 0  # pictures in a row in which it was measured
        self.sightings: list[np.ndarray] = []  # the same far place, in nearly consecutive pictures
        self.blinks = 0

    @classmethod
    def _prior(cls) -> np.ndarray:
        w, h = cls.BOX
        yy, xx = np.mgrid[0:h, 0:w] + 0.5
        return np.exp(-(((xx - w / 2) / 11.0) ** 2) - ((yy - 24.0) / 15.0) ** 2).astype(np.float32)

    @classmethod
    def codes(cls, view: np.ndarray) -> np.ndarray:
        """One colour bin per pixel."""
        lab = cv2.cvtColor(view, cv2.COLOR_BGR2LAB).astype(np.int32)
        light = lab[..., 0] * cls.BINS // 256
        a, b = (np.clip((lab[..., k] - 128) // 8 + cls.BINS // 2, 0, cls.BINS - 1) for k in (1, 2))
        return (light * cls.BINS + a) * cls.BINS + b

    @classmethod
    def histogram(cls, codes: np.ndarray, weight: np.ndarray) -> np.ndarray:
        counts = np.bincount(codes.ravel(), weight.ravel(), cls.BINS**3).reshape((cls.BINS,) * 3).astype(np.float32)
        for axis in range(3):  # neighbouring bins are nearly the same colour
            counts += 0.25 * (np.roll(counts, 1, axis) + np.roll(counts, -1, axis))
        return counts.ravel() / max(float(counts.sum()), 1e-6)


# Logistic fit of "within 0.1 stage widths of the hidden tag" on 1,232 body-tracked positions in
# three DEV clips whose tags were withheld from the tracker (docs/M3-TRACKING-DESIGN.md).
_BODY_FIT = (3.26, 2.50, 1.02, -0.96, -1.06)


def _body_confidence(cues: np.ndarray, unseen: float) -> float:
    """Chance that a body track is still on its fighter.

    A close patch match is no cue: the tracks that fail mostly do so by settling on scenery,
    which matches itself perfectly. Moving against the scenery is what tells a fighter.
    """
    z = float(np.dot(_BODY_FIT, [*cues, unseen, 1.0]))
    return 1.0 / (1.0 + math.exp(-z))


class FighterTracker:
    """Follows the fighters of the left and the right HUD panel by marker colour, position, and motion.

    P1 is red and usually has the left panel. The game may give it to P2 blue instead, so the colour of
    the line in each panel decides, once both say so in `need_hud` pictures without a contradiction
    (`read_hud_sides`). Until then, and where the lines are not clearly red and blue, red is `left`.
    After such a change both tracks start anew, for they were kept under the wrong names.

    A colour whose tag says `P1` or `P2` has no name to show. Once that is clear, white letters above
    a blob of this colour are scenery, and count no more.

    Colour alone names the player, so two crossing fighters cannot swap. Motion picks the
    right one among several blobs of the same colour, and decides how long a lost fighter
    may be picked up again at once. Farther away (respawn, end of a zoom) a marker must show
    in `need` pictures in a row, and starts a new `meta["segment"]`.

    While a tag is in view, `_Body` learns the fighter below it. When the tag goes, that body is
    followed for at most `max_body_s`. It is reported only while the stage is known and the match
    is sure, and such rows say `meta["source"] = "body_track"`. A readable tag next to a reported
    body takes over in the same picture and keeps the segment.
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
        follow_bodies: bool = True,
        max_body_s: float = 3.0,
        min_likeness: float = 0.5,
        min_body_confidence: float = 0.85,
        min_match: float = 0.2,
        need_stage: bool = True,
        read_hud_sides: bool = True,
        need_hud: int = 8,
        exclude_zones: Sequence[ExclusionZone] = (),
    ):
        self.need = need
        self.min_label = min_label
        self.require_label = require_label
        self.accel = accel
        self.noise = noise
        self.gate_px = gate_px
        self.forget_s = forget_s
        self.find_bubbles = find_bubbles
        self.follow_bodies = follow_bodies
        self.max_body_s = max_body_s
        self.min_likeness = min_likeness
        self.min_body_confidence = min_body_confidence
        self.min_match = min_match
        self.need_stage = need_stage
        self.read_hud_sides = read_hud_sides
        self.need_hud = need_hud
        self.exclude_zones: tuple[ExclusionZone, ...] = tuple(exclude_zones)
        self.swapped = False  # blue has the left HUD panel
        self.hud_disagrees = False  # the last readable panel, one or both, spoke against `swapped`
        self._against = 0  # pictures since the HUD last agreed with `swapped`, in which it did not
        self._port_seen: dict[Side, deque[bool]] = {side: deque(maxlen=8) for side in SIDES}  # by colour
        self._port: dict[Side, bool] = dict.fromkeys(SIDES, False)
        self.relock_px: list[tuple[float, Side, float, float]] = []  # (t, side, error in stage widths, unseen s)
        self._bodies: dict[Side, _Body] = {side: _Body() for side in SIDES}
        self._width = 900.0  # a common stage width, until the stage has been seen
        self._merged_t: float | None = None  # since when both bodies are at one place
        self._scene: np.ndarray | None = None
        self._last: np.ndarray | None = None
        self._last_t: float | None = None
        self.markers: list[MarkerDetection] = []  # all that was found in the last picture, accepted or not
        self._tracks: dict[Side, _Track] = {side: _Track() for side in SIDES}
        self._stage: StageGeometry | None = None
        self._overlays = OverlayGuard()

    def detect(self, picture: np.ndarray, t: float | None = None) -> list[MarkerDetection]:
        """The markers in one picture. With its time `t`, rings that are artwork are left out (`OverlayGuard`)."""
        hsv = cv2.cvtColor(picture, cv2.COLOR_BGR2HSV)
        if self.exclude_zones:
            hsv = mask_excluded_hsv(hsv, self.exclude_zones)
        found = self._without_look_alikes(detect_tags(picture, hsv))
        if self.find_bubbles:
            named = {d.side for d in found if d.label >= self.min_label}
            missing = [side for side in SIDES if side not in named]
            if t is not None:
                found += self._overlays.find(t, picture, hsv, missing)
            elif missing:
                found += detect_bubbles(picture, hsv, sides=missing)
        if self.exclude_zones:
            found = [d for d in found if not point_in_zones(d.x, d.y, self.exclude_zones)]
        return found

    def _without_look_alikes(self, found: list[MarkerDetection]) -> list[MarkerDetection]:
        """Takes the letters from tags that are no `P1` or `P2` where this colour is known to have one."""
        for side in SIDES:
            self._port_seen[side].append(any(d.source == PORT_TAG for d in found if d.side == side))
            self._port[side] = self._port[side] or sum(self._port_seen[side]) >= 5
        return [
            replace(d, label=0.0, quality=d.quality - 0.6 * d.label) if self._port[d.side] and d.source != PORT_TAG else d
            for d in found
        ]

    def _read_hud(self, picture: np.ndarray) -> None:
        """Whose panel is on the left? Changes `swapped` only on clear and repeated evidence."""
        colours = hud_colours(picture)
        said = {(side == "left") == (colour == "blue") for side, colour in colours.items() if colour}
        if len(said) == 1:
            self.hud_disagrees = said != {self.swapped}
        if set(colours.values()) != {"red", "blue"}:
            return
        self._against = self._against + 1 if (colours["left"] == "blue") != self.swapped else 0
        if self._against >= self.need_hud:
            self.swapped, self._against, self.hud_disagrees = not self.swapped, 0, False
            self._tracks = {side: _Track(segment=track.segment) for side, track in self._tracks.items()}
            self._bodies = {side: _Body() for side in SIDES}
            self._merged_t = None

    def _gate(self, track: _Track) -> float:
        return float(np.clip(4.0 * math.sqrt(track.filter.spread), *self.gate_px))

    def push(
        self,
        t: float,
        picture: np.ndarray,
        stage: StageGeometry | None = None,
        *,
        motion: np.ndarray | None = None,
        width_px: float | None = None,
        found: list[MarkerDetection] | None = None,
    ) -> dict[Side, tuple[FighterObservation | None, dict[str, Any]]]:
        """Advance by one distinct picture. A side that was not seen maps to `(None, meta)`.

        `motion` and `width_px` come from the stage tracker: how the plane of the fighters moved
        since the last picture, and the stage width, which sets the size of a body. The markers in
        `found` keep the side they come with; those found here get theirs from colour and HUD.
        """
        stage = stage or StageGeometry.unknown()
        if found is None:
            if self.read_hud_sides:
                self._read_hud(picture)
            found = self.detect(picture, t)
            if self.swapped:
                found = [replace(d, side="right" if d.side == "left" else "left") for d in found]
        self.markers = found
        out = self.update(t, found, stage)
        if self.follow_bodies:
            self._width = width_px or self._width
            self._follow_bodies(t, picture, stage, motion, self._width, out)
            self._last, self._last_t = picture, t
        return out

    # ---- bodies

    def note_body(self, t: float, side: Side, x: float, y: float, width_px: float) -> None:
        """A body reported by somebody else (`learned_tracking`), while `follow_bodies` is off.

        A readable tag next to it then takes over in the same picture, on the same segment.
        """
        body = self._bodies[side]
        body.pos, body.shown_t, self._width = np.array([x, y], float), t, width_px

    def _follow_bodies(
        self,
        t: float,
        picture: np.ndarray,
        stage: StageGeometry,
        motion: np.ndarray | None,
        width: float,
        out: dict[Side, tuple[FighterObservation | None, dict[str, Any]]],
    ) -> None:
        dt = 0.0 if self._last_t is None else t - self._last_t
        if motion is None:
            motion = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        step = width / _Body.UNIT
        self._learn_scene(picture)
        lost: list[Side] = []
        for side in SIDES:
            body, (seen, meta) = self._bodies[side], out[side]
            if body.pos is not None:
                body.pos = motion[:, :2] @ body.pos + motion[:, 2]
            if seen and seen.offscreen:
                body.pos = None
            elif seen:
                tip = np.array([seen.x, seen.y])
                if body.pos is not None and dt > 0:
                    if body.tag_t is not None and t - body.tag_t > 0.1:
                        error = math.dist(tip, body.pos + dt * width * body.vel) / width
                        self.relock_px.append((round(t, 3), side, round(error, 4), round(t - body.tag_t, 3)))
                        body.vel = np.zeros(2)
                    else:
                        body.vel += 0.4 * ((tip - body.pos) / (width * dt) - body.vel)
                body.pos, body.tag_t, body.good_t, body.trust = tip, t, t, None
                body.refound, body.steady = False, 0
            elif body.pos is not None:
                if t - body.tag_t > self.max_body_s or t - body.good_t > 0.3 or body.lessons < 3:
                    body.pos = None
                    body.sightings.clear()
                else:
                    body.flown = body.vel.copy()
                    body.pos = body.pos + dt * width * body.flown
                    lost.append(side)
        for side in SIDES:
            body = self._bodies[side]
            if body.pos is not None or out[side][0] is not None:
                continue
            if body.lessons >= 3 and t - body.tag_t <= self.max_body_s:
                body.sightings = [motion[:, :2] @ p + motion[:, 2] for p in body.sightings]
                if self._find_again(side, picture, motion, step):
                    body.good_t = t
                    lost.append(side)
        if lost:
            self._search_bodies(t, picture, motion, width, lost, out, stage)
        for side in SIDES:  # Learn last, so that nothing is matched with itself.
            seen, meta = out[side]
            if seen and not seen.offscreen:
                tagged = meta.get("label", 0.0) >= self.min_label
                if tagged or "source" in meta:
                    self._learn_body(side, picture, step, confirmed=tagged)

    def _surroundings(self, body: _Body) -> np.ndarray:
        """Colours near the fighter, and those common anywhere in the picture."""
        return np.maximum(body.outside, 0.5 * self._scene)

    @staticmethod
    def _share(body: _Body, rest: np.ndarray, flashing: bool) -> np.ndarray:
        """Per colour: how much more likely it is on the fighter than around it, 0..1."""
        plain = body.inside / (body.inside + rest + body.FAINT)
        if flashing:
            plain = np.maximum(plain, 0.9 * body.glow / (body.glow + rest + body.FAINT))
        return plain.astype(np.float32)

    @staticmethod
    def _may_flash(pos: np.ndarray, stage: StageGeometry) -> bool:
        """At a ledge a hanging fighter is intangible and flashes white; elsewhere white is smoke."""
        if stage.status != "ok":
            return False
        rel_x, rel_y = stage.relative(float(pos[0]), float(pos[1]))
        return near_ledge(rel_x, rel_y, across=0.1, above=0.18, below=0.18) is not None

    def _learn_scene(self, picture: np.ndarray) -> None:
        small = cv2.resize(picture, (160, 90), interpolation=cv2.INTER_AREA)
        fresh = _Body.histogram(_Body.codes(small), self._open_view(0.0, 0.0, 8.0, (160, 90)))
        self._scene = fresh if self._scene is None else self._scene + 0.1 * (fresh - self._scene)

    @staticmethod
    def _open_view(x0: float, y0: float, step: float, size: tuple[int, int]) -> np.ndarray:
        """1 where the view shows the game, 0 under the HUD and beyond the picture border."""
        xs, ys = x0 + step * (np.arange(size[0]) + 0.5), y0 + step * (np.arange(size[1]) + 0.5)
        view = np.outer((ys >= 0) & (ys < SCREEN[1]), (xs >= 0) & (xs < SCREEN[0])).astype(np.float32)
        for x, y, w, h in HUD_BOXES:
            view[np.outer((ys >= y) & (ys < y + h), (xs >= x) & (xs < x + w))] = 0
        return view

    @staticmethod
    def _view(picture: np.ndarray, x0: float, y0: float, step: float, size: tuple[int, int]) -> np.ndarray:
        """`size` view pixels from `(x0, y0)`, each `step` canonical pixels wide."""
        matrix = np.float32([[step, 0, x0 + step / 2], [0, step, y0 + step / 2]])
        if step > 2.0:
            fine = 2 if step < 4 else 3
            big = np.float32([[step / fine, 0, x0], [0, step / fine, y0]])
            flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
            view = cv2.warpAffine(
                picture, big, (size[0] * fine, size[1] * fine), flags=flags, borderMode=cv2.BORDER_REPLICATE
            )
            return cv2.resize(view, size, interpolation=cv2.INTER_AREA)
        flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        return cv2.warpAffine(picture, matrix, size, flags=flags, borderMode=cv2.BORDER_REPLICATE)

    def _learn_body(self, side: Side, picture: np.ndarray, step: float, confirmed: bool = True) -> None:
        """Learn colours, silhouette, and patch at a tag; without a tag, only the surroundings."""
        body = self._bodies[side]
        w, h = body.BOX
        pad = 24
        size = (w + 2 * pad, h + 2 * pad)
        x0, y0 = body.pos[0] - step * size[0] / 2, body.pos[1] - step * pad
        view = self._view(picture, x0, y0, step, size)
        codes = body.codes(view)
        box = np.s_[pad : pad + h, pad : pad + w]
        clear = self._open_view(x0, y0, step, size)
        around = clear.copy()
        around[pad - 14 : pad + h, pad + 4 : pad + w - 4] = 0  # body and tag
        other = self._bodies["right" if side == "left" else "left"]
        if other.pos is not None:
            ox, oy = (other.pos - (x0, y0)) / step
            if abs(ox - size[0] / 2) < 0.4 * w and abs(oy - pad) < 0.5 * h:
                return  # The two overlap: whose pixels are whose?
            around[max(0, int(oy)) : max(0, int(oy) + h), max(0, int(ox) - w // 2) : max(0, int(ox) + w // 2)] = 0
        if around.sum() < 500 or clear[box].mean() < 0.6:
            return
        outside = body.histogram(codes, around)
        body.outside = outside if body.outside is None else 0.5 * (body.outside + outside)
        if not confirmed:
            return
        first = body.histogram(codes[box], body._prior())
        known = first if body.inside is None else 0.5 * (first + body.inside)
        share = known / (known + self._surroundings(body) + body.FAINT)
        likely = share[codes[box]] * clear[box]
        weight = body.shape * likely
        fresh = body.histogram(codes[box], weight)
        rate = max(0.08, 1.0 / (body.lessons + 1))
        body.inside = fresh if body.inside is None else body.inside + rate * (fresh - body.inside)
        white = cv2.addWeighted(view[box], 1 - body.WHITE, np.full_like(view[box], 255), body.WHITE, 0.0)
        pale = body.histogram(body.codes(white), weight)
        body.glow = pale if body.glow is None else body.glow + rate * (pale - body.glow)
        body.shape = body.shape + 0.5 * rate * (np.clip(likely, 0, 1) * np.sqrt(body._prior()) - body.shape)
        score = float(((likely - body.CUT) * body.shape).sum() / body.shape.sum())
        body.usual += rate * (score - body.usual)
        body.patch = view[box].copy()
        body.lessons += 1

    def _find_again(self, side: Side, picture: np.ndarray, motion: np.ndarray, step: float) -> bool:
        """Look for a lost body anywhere in the picture; it must stand out, move, and stay found."""
        body = self._bodies[side]
        w, h = body.BOX
        size = (int(SCREEN[0] / step), int(SCREEN[1] / step))
        view = self._view(picture, 0.0, 0.0, step, size)
        rest = self._surroundings(body)
        other = self._bodies["right" if side == "left" else "left"]
        if other.inside is not None:
            rest = np.maximum(rest, 0.7 * other.inside)
        likely = self._share(body, rest, False)[body.codes(view)]
        likely *= self._open_view(0.0, 0.0, step, size)
        if other.pos is not None:
            ox, oy = other.pos / step
            likely[max(0, int(oy)) : max(0, int(oy) + h), max(0, int(ox) - w // 3) : max(0, int(ox) + w // 3)] = 0
        kernel = body.shape / body.shape.sum()
        colour = cv2.filter2D(likely - body.CUT, cv2.CV_32F, kernel, anchor=(w // 2, 0), borderType=cv2.BORDER_REPLICATE)
        colour /= max(body.usual, 0.1)
        if self._last is None:
            return False
        scale = motion[0, 0]
        old = self._view(self._last, *(-motion[:, 2] / scale), step / scale, size)
        moving = np.minimum(cv2.absdiff(view, old).max(axis=2).astype(np.float32) / 40.0, 1.0)
        moving = cv2.boxFilter(moving, -1, (w // 2, h // 2), anchor=(w // 4, 0))
        total = colour + moving
        y, x = np.unravel_index(int(total.argmax()), total.shape)
        best, seen, moved = float(total[y, x]), float(colour[y, x]), float(moving[y, x])
        total[max(0, y - 20) : y + 21, max(0, x - 20) : x + 21] = -9.0
        place = np.array([step * x, step * y])
        if seen < 0.8 or moved < 0.25 or best - float(total.max()) < 0.25:
            body.blinks += 1
            if body.blinks > 2:
                body.sightings.clear()
            return False
        if body.sightings and math.dist(body.sightings[-1], place) > 22 * step * (1 + body.blinks):
            body.sightings.clear()
        body.blinks = 0
        body.sightings.append(place)
        if len(body.sightings) < self.need:
            return False
        body.sightings.clear()
        body.refound, body.steady = True, 0
        body.pos, body.vel, body.flown, body.trust = place, np.zeros(2), np.zeros(2), None
        body.patch = self._view(picture, place[0] - step * w / 2, place[1], step, (w, h))
        return True

    def _search_bodies(
        self,
        t: float,
        picture: np.ndarray,
        motion: np.ndarray,
        width: float,
        lost: list[Side],
        out: dict[Side, tuple[FighterObservation | None, dict[str, Any]]],
        stage: StageGeometry,
    ) -> None:
        """Find the lost bodies near where they should be, both at once so that they cannot swap."""
        w, h = _Body.BOX
        step = width / _Body.UNIT
        maps: dict[Side, tuple[np.ndarray, np.ndarray, np.ndarray, float, float, np.ndarray]] = {}
        spots: list[np.ndarray] = []
        for side in lost:
            body = self._bodies[side]
            reach = 28 if t - body.good_t < 0.05 else 40
            size = (w + 2 * reach, h + 2 * reach)
            x0, y0 = body.pos[0] - step * size[0] / 2, body.pos[1] - step * reach
            view = self._view(picture, x0, y0, step, size)
            codes = body.codes(view)
            clear = self._open_view(x0, y0, step, size)
            rest = self._surroundings(body)
            other_side: Side = "right" if side == "left" else "left"
            other = self._bodies[other_side]
            if other.pos is not None and other.inside is not None:
                if math.dist(other.pos, body.pos) < 1.6 * w * step:
                    rest = np.maximum(rest, 0.7 * other.inside)
            likely = self._share(body, rest, self._may_flash(body.pos, stage))[codes] * clear
            kernel = body.shape / body.shape.sum()
            colour = cv2.filter2D(likely - body.CUT, cv2.CV_32F, kernel, anchor=(w // 2, h // 2))
            colour = colour[h // 2 : h // 2 + 2 * reach + 1, w // 2 : w // 2 + 2 * reach + 1]
            like = cv2.matchTemplate(view, body.patch, cv2.TM_CCOEFF_NORMED, mask=body.shape)
            like = np.nan_to_num(like, nan=0.0, posinf=0.0, neginf=0.0)
            total = colour / max(body.usual, 0.1) + 0.1 * like
            moves = np.zeros_like(total)
            if self._last is not None:
                scale = motion[0, 0]
                back = ((np.array([x0, y0]) - motion[:, 2]) / scale, step / scale)
                old = self._view(self._last, back[0][0], back[0][1], back[1], size)
                moving = np.minimum(cv2.absdiff(view, old).max(axis=2).astype(np.float32) / 40.0, 1.0)
                moving = cv2.boxFilter(moving, -1, (w // 2, h // 2))
                moves = moving[h // 2 : h // 2 + 2 * reach + 1, w // 2 : w // 2 + 2 * reach + 1]
                total += 1.2 * moves
            yy, xx = np.mgrid[-reach : reach + 1, -reach : reach + 1]
            total = total - 0.5 * (xx**2 + yy**2) / reach**2
            seen_other = out[other_side][0]
            if seen_other and not seen_other.offscreen:
                ox, oy = (seen_other.x - body.pos[0]) / step, (seen_other.y - body.pos[1]) / step
                total = total - np.exp(-((xx - ox) ** 2 + (yy - oy) ** 2) / 12.0**2)
            maps[side] = (total, colour / max(body.usual, 0.1), like, x0, y0, moves)
            left = total.copy()
            for _ in range(2):
                y, x = np.unravel_index(int(left.argmax()), left.shape)
                spots.append(np.array([x0 + step * (x + w / 2), y0 + step * y]))
                left[max(0, y - 9) : y + 10, max(0, x - 9) : x + 10] = -9.0
        # One place may be proposed by both; keep it once.
        places: list[np.ndarray] = []
        for spot in spots:
            if all(math.dist(spot, p) > 0.2 * w * step for p in places):
                places.append(spot)
        costs = np.full((2, len(places)), math.inf)
        index: dict[tuple[int, int], tuple[int, int]] = {}
        for row, side in enumerate(SIDES):
            if side not in maps:
                continue
            total, _, _, x0, y0, _ = maps[side]
            for column, place in enumerate(places):
                x, y = round((place[0] - x0) / step - w / 2), round((place[1] - y0) / step)
                if 0 <= y < total.shape[0] and 0 <= x < total.shape[1]:
                    costs[row, column] = 3.0 - float(total[y, x])
                    index[row, column] = (y, x)
        clash = np.zeros((len(places), len(places)))
        for a, b in itertools.permutations(range(len(places)), 2):
            clash[a, b] = 9.0 if math.dist(places[a], places[b]) < 0.45 * w * step else 0.0
        chosen = assign_pair(costs, 2.4, clash)
        dt = 0.0 if self._last_t is None else t - self._last_t

        def miss(body: _Body) -> None:
            """Do not fly on: a fighter that vanished from its path has mostly just stopped."""
            body.pos = body.pos - dt * width * body.flown
            body.vel = np.zeros(2)
            body.steady = 0

        for row, side in enumerate(SIDES):
            if side not in maps:
                continue
            body, column = self._bodies[side], chosen[row]
            body.vel *= 0.85
            if column is None:
                miss(body)
                continue
            likeness = float(maps[side][1][index[row, column]])
            match = float(np.clip(maps[side][2][index[row, column]], 0.0, 1.0))
            if likeness < self.min_likeness and not (likeness > 0.6 * self.min_likeness and match >= 0.6):
                miss(body)
                continue
            moves = float(maps[side][5][index[row, column]])
            score = float(maps[side][0][index[row, column]])
            y, x = index[row, column]
            others = maps[side][0].copy()
            others[max(0, y - 9) : y + 10, max(0, x - 9) : x + 10] = -9.0
            cues = np.array([moves, score - float(others.max()), body.usual])
            keep = math.exp(-dt / 0.2) if body.trust is not None else 0.0
            body.trust = cues if body.trust is None else keep * body.trust + (1 - keep) * cues
            move = 0.7 * (places[column] - body.pos)
            body.pos = body.pos + move
            if dt > 0:
                body.vel += 0.35 * move / (width * dt)
                body.vel *= min(1.0, 2.5 / max(float(np.hypot(*body.vel)), 1e-6))
            body.good_t = t
            body.steady += 1
            x0, y0 = body.pos[0] - step * w / 2, body.pos[1]
            fresh = self._view(picture, x0, y0, step, (w, h))
            body.patch = cv2.addWeighted(body.patch, 0.4, fresh, 0.6, 0.0)
            unseen = t - body.tag_t
            confidence = _body_confidence(body.trust, unseen)
            if not (-20 <= body.pos[0] <= SCREEN[0] + 20 and -40 <= body.pos[1] <= SCREEN[1]):
                body.pos = None
                continue
            if confidence < self.min_body_confidence:
                out[side][1]["why"] = "body track too uncertain"
                continue
            if self.need_stage and stage.status != "ok":
                # Camera motion is then a guess from the far scenery, and all of it seems to move.
                out[side][1]["why"] = "body followed, but the stage is unknown"
                continue
            if match < self.min_match or (body.refound and body.steady < self.need):
                # It jumped, or was picked up again by looks alone: wait until it has proven itself.
                out[side][1]["why"] = "body track not steady"
                continue
            body.shown_t = t
            out[side] = self._observe_body(side, body, stage, width, confidence, unseen, likeness, match)
        self._part_bodies(t, 0.5 * w * step, lost, out)

    def _part_bodies(
        self,
        t: float,
        near: float,
        lost: list[Side],
        out: dict[Side, tuple[FighterObservation | None, dict[str, Any]]],
    ) -> None:
        """Two tracks on one body: only the surer one answers, and soon the other is given up."""
        a, b = (self._bodies[side] for side in SIDES)
        if a.pos is None or b.pos is None or math.dist(a.pos, b.pos) > near:
            self._merged_t = None
            return
        self._merged_t = t if self._merged_t is None else self._merged_t

        def sure(side: Side) -> float:
            body = self._bodies[side]
            if side not in lost:
                return 1.0
            return 0.0 if body.trust is None else _body_confidence(body.trust, t - body.tag_t)

        doubted = min(lost, key=sure)
        out[doubted] = (None, {**self._missing(self._tracks[doubted], t), "why": "covered by the other fighter"})
        if t - self._merged_t > 0.15:
            self._bodies[doubted].pos = None
            self._bodies[doubted].sightings.clear()

    def _observe_body(
        self,
        side: Side,
        body: _Body,
        stage: StageGeometry,
        width: float,
        confidence: float,
        unseen: float,
        likeness: float,
        match: float,
    ) -> tuple[FighterObservation, dict[str, Any]]:
        x, y = (float(v) for v in body.pos)
        rel_x = rel_y = None
        near: Side | None = None
        if stage.status == "ok":
            rel_x, rel_y = stage.relative(x, y)
            near = near_ledge(rel_x, rel_y)
        vx, vy = (float(v) for v in width * body.vel)
        meta = {
            "segment": self._tracks[side].segment,
            "kind": "body",
            "source": "body_track",
            "unseen_tag_s": round(unseen, 3),
            "likeness": round(likeness, 3),
            "match": round(match, 3),
            "refound": body.refound,
            "steady": body.steady,
        }
        return FighterObservation(side, x, y, vx, vy, False, near, rel_x, rel_y, round(confidence, 4)), meta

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
        # A readable tag at a body that was just reported proves itself at once. A body followed
        # in silence does not count: it may sit on the very scenery that looks like a tag.
        body = self._bodies[side]
        reported = body.pos is not None and body.shown_t is not None and t - body.shown_t <= 0.15
        bridge_px = 0.15 * self._width if d.source == PORT_TAG else min(0.08 * self._width, 90.0)
        bridged = d.kind == "tag" and reported and math.dist(body.pos, (d.x, d.y)) <= bridge_px
        if bridged and d.label >= self.min_label:
            need = 1
        if len(track.pending) < need:
            return None
        t0, first = track.pending[-min(2, need)]
        track.pending = []
        track.named_t = t
        track.filter = _Kalman(first.x, first.y, t0, self.accel, self.noise)
        track.filter.predict(t)
        track.filter.update(d.x, d.y)
        track.segment += not bridged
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

    Other trackers fit in if they have the same `push`, as those in `learned_tracking` do. Their
    rows carry their own `version`.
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
            fighters = fighter_tracker.push(
                float(t), picture, stage, motion=stage_tracker.motion, width_px=stage_tracker.width_px
            )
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
            model_version=getattr(stage_tracker, "version", STAGE_VERSION),
            meta={"duplicate_frame": duplicate, "extrapolated_s": stage.extrapolated_s},
            **common,
        )
        if value:
            seen["global"] = t_round
        for side in SIDES:
            fighter, meta = fighters[side]
            status, why = "ok", "tag seen"
            if meta.get("source") == "body_track":
                status, why = "weak", "body followed, tag not in view"
            elif meta.get("source") == "learned_body":
                status, why = "weak", "body detected, tag not in view"
            elif fighter and fighter.offscreen:
                why = "off screen, seen in the bubble"
            yield Observation(
                seen_since=seen[side],
                screen_side=side,
                field="fighter_pos",
                value=fighter.to_value() if fighter else None,
                confidence=fighter.confidence if fighter else None,
                status=status if fighter else ("starting" if meta.get("why") == "starting" else "unknown"),
                why=why if fighter else meta.get("why", "no marker of this colour"),
                model_version=getattr(fighter_tracker, "version", FIGHTER_VERSION),
                meta={"duplicate_frame": duplicate, **meta},
                **common,
            )
            if fighter:
                seen[side] = t_round
