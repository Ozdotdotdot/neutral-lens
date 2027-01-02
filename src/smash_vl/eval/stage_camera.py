"""Where the game camera stands in each picture, from fixed points of the stage alone.

Two ledges fix only shift, zoom, and roll. The real camera also turns and looks down, and a stage
with depth has no single edge to take as "the ledge". A `StageMap` holds a few thousand small
features of one stage with their 3-D place in telemetry units. Matching a picture against it gives
the full camera, and with it the pixel of any world position on the fighters' plane.

No fighter, tag, or telemetry is used here, so a camera from this module can test telemetry.
A map is made from pictures of the game: keep it out of Git. docs/CAPTURE-CARD-PREFLIGHT.md says
how the first one was made. One map covers one stage model, and no other.
"""

from __future__ import annotations

import pathlib
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from smash_vl.readers.tracking import HUD_BOXES, SCREEN

MIN_INLIERS = 25
INLIER_PX = 4.0


@dataclass(frozen=True, slots=True)
class StageCamera:
    """A pinhole camera in world units: x right, y up, z towards the viewer. Angles in radians."""

    x: float
    y: float
    z: float
    yaw: float
    pitch: float
    roll: float
    focal: float
    inliers: int = 0
    rms_px: float = 0.0

    def project(self, points: np.ndarray) -> np.ndarray:
        """Pixels `(n, 2)` on the canonical picture for world points `(n, 2)` on z = 0, or `(n, 3)`."""
        points = np.asarray(points, float).reshape(len(points), -1)
        if points.shape[1] == 2:
            points = np.c_[points, np.zeros(len(points))]
        return _project(np.array([self.yaw, self.x, self.y, self.z, self.pitch, self.roll]), points, self.focal)

    @property
    def px_per_unit(self) -> float:
        """Zoom at the middle of the fighters' plane, for turning pixels into world units."""
        return self.focal / self.z

    def to_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in self.__slots__}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> StageCamera:
        return cls(**{name: data[name] for name in cls.__slots__})


def _project(p: np.ndarray, points: np.ndarray, focal: float) -> np.ndarray:
    yaw, cx, cy, cz, pitch, roll = p
    d = points - (cx, cy, cz)
    x = np.cos(yaw) * d[:, 0] - np.sin(yaw) * d[:, 2]
    back = np.sin(yaw) * d[:, 0] + np.cos(yaw) * d[:, 2]
    up = np.cos(pitch) * d[:, 1] - np.sin(pitch) * back
    depth = -(np.sin(pitch) * d[:, 1] + np.cos(pitch) * back)
    depth = np.where(depth > 1e-3, depth, np.nan)
    u, v = x / depth, -up / depth
    u, v = np.cos(roll) * u - np.sin(roll) * v, np.sin(roll) * u + np.cos(roll) * v
    return np.c_[SCREEN[0] / 2 + focal * u, SCREEN[1] / 2 + focal * v]


class StageMap:
    """Features of one stage: `points` (n, 3), and `descriptors` (m, 128) with the point of each."""

    def __init__(
        self,
        points: np.ndarray,
        descriptors: np.ndarray,
        point_of: np.ndarray,
        focal: float,
        pitch: float,
        roll: float = 0.0,
    ):
        self.points = np.asarray(points, float)
        self.descriptors = np.asarray(descriptors, np.float32)
        self.point_of = np.asarray(point_of, int)
        if self.points.ndim != 2 or self.points.shape[1] != 3 or len(self.descriptors) != len(self.point_of):
            raise ValueError("a stage map needs points (n, 3) and one point index per descriptor")
        self.focal, self.pitch, self.roll = float(focal), float(pitch), float(roll)
        self._sift = cv2.SIFT_create(2500, contrastThreshold=0.02)
        length = np.linalg.norm(self.descriptors, axis=1, keepdims=True)
        self._unit = (self.descriptors / np.maximum(length, 1e-6)).T
        self._mask = np.full((SCREEN[1], SCREEN[0]), 255, np.uint8)
        for x, y, w, h in HUD_BOXES[:3]:
            self._mask[y : y + h, x : x + w] = 0

    @classmethod
    def load(cls, path: str | pathlib.Path) -> StageMap:
        with np.load(path, allow_pickle=False) as z:
            return cls(*(z[k] for k in ("points", "descriptors", "point_of")), *(float(z[k]) for k in ("focal", "pitch", "roll")))

    def save(self, path: str | pathlib.Path) -> None:
        np.savez_compressed(
            path, points=self.points.astype(np.float32), descriptors=self.descriptors.astype(np.uint8),
            point_of=self.point_of, focal=self.focal, pitch=self.pitch, roll=self.roll,
        )  # fmt: skip

    def locate(self, picture: np.ndarray) -> StageCamera | None:
        """The camera of one canonical 1280x720 picture, or `None` when the stage does not settle it."""
        keys, found = self._sift.detectAndCompute(picture, self._mask)
        if found is None or len(keys) < MIN_INLIERS:
            return None
        found = found / np.maximum(np.linalg.norm(found, axis=1, keepdims=True), 1e-6)
        alike = found @ self._unit
        near = np.argpartition(-alike, 3, axis=1)[:, :4]
        score = np.take_along_axis(alike, near, axis=1)
        first = near[np.arange(len(near)), score.argmax(axis=1)]
        # The runner-up must be another point: one point has several descriptors.
        rival = np.where(self.point_of[near] == self.point_of[first][:, None], -1.0, score).max(axis=1)
        # Squared distance of unit vectors is 2 - 2 cos.
        away, second = (np.sqrt(np.clip(2 - 2 * v, 0, None)) for v in (score.max(axis=1), rival))
        sure = (away < 0.8 * second) & (away < 0.6)
        pixels = np.array([k.pt for k in keys], float)[sure]
        return self.solve(pixels, self.points[self.point_of[first[sure]]])

    def solve(self, pixels: np.ndarray, points: np.ndarray) -> StageCamera | None:
        """The camera that sees `points` at `pixels`, some of which may be wrong matches."""
        if len(pixels) < MIN_INLIERS:
            return None
        matrix = np.array([[self.focal, 0, SCREEN[0] / 2], [0, self.focal, SCREEN[1] / 2], [0, 0, 1.0]])
        cv2.setRNGSeed(0)
        ok, turn, shift, inliers = cv2.solvePnPRansac(
            points * (1, -1, -1), pixels, matrix, None, iterationsCount=300, reprojectionError=6.0, confidence=0.999
        )  # OpenCV looks along +z with y down
        if not ok or inliers is None or len(inliers) < MIN_INLIERS:
            return None
        rotation = cv2.Rodrigues(turn)[0]
        at = (-rotation.T @ shift).ravel() * (1, -1, -1)
        yaw = float(np.arctan2(-rotation[0, 2], rotation[0, 0]))
        best = None
        for sign in (1, -1):
            p = self._refine(np.array([sign * yaw, *at, self.pitch, self.roll]), pixels, points)
            away = np.linalg.norm(_project(p, points, self.focal) - pixels, axis=1)
            good = away < INLIER_PX
            if best is None or good.sum() > best[1].sum():
                best = p, good, away
        p, good, away = best
        spread = pixels[good].std(axis=0) if good.any() else np.zeros(2)
        # A real game camera hangs in front of the stage. Few or crowded matches fix no camera.
        if good.sum() < MIN_INLIERS or max(spread) < 60 or not 40 < p[3] < 800 or abs(p[0]) > 0.6:
            return None
        rms = float(np.sqrt(np.mean(away[good] ** 2)))
        return StageCamera(*map(float, (p[1], p[2], p[3], p[0], p[4], p[5])), self.focal, int(good.sum()), rms)

    def _refine(self, p: np.ndarray, pixels: np.ndarray, points: np.ndarray, rounds: int = 12) -> np.ndarray:
        """Robust least squares. The game never rolls its camera and hardly changes its pitch."""
        steps = np.array([1e-5, 1e-3, 1e-3, 1e-3, 1e-5, 1e-5])
        prior, stiff = np.array([0, 0, 0, 0, self.pitch, self.roll]), np.array([0, 0, 0, 0, 2e4, 2e4])
        width = 20.0
        for _ in range(rounds):
            off = np.nan_to_num(_project(p, points, self.focal) - pixels, nan=1e4)
            jac = np.stack(
                [(_project(p + d, points, self.focal) - _project(p - d, points, self.focal)) / (2 * s) for s, d in zip(steps, np.diag(steps))],
                axis=-1,
            )  # fmt: skip
            jac = np.nan_to_num(jac)
            weight = 1 / (1 + (off**2).sum(axis=1) / width**2) ** 2
            normal = np.einsum("nij,nik,n->jk", jac, jac, weight) + np.diag(stiff**2 + 1e-9)
            slope = np.einsum("nij,ni,n->j", jac, off, weight) + stiff**2 * (p - prior)
            p = p - np.linalg.solve(normal, slope)
            width = max(2.0, width * 0.7)
        return p


def similarity_camera(
    left: Sequence[float], right: Sequence[float], world: Mapping[str, Sequence[float]]
) -> np.ndarray:
    """2x3 matrix from world `(x, y, 1)` to pixels that puts both world ledges on the two seen ones.

    This is `eval_m3.world_to_screen` as a matrix: no perspective, for when there is no stage map.
    """
    a, b = (complex(world[k][0], -world[k][1]) for k in ("left", "right"))
    scale = (complex(*right) - complex(*left)) / (b - a)
    shift = complex(*left) - scale * a
    return np.array([[scale.real, scale.imag, shift.real], [scale.imag, -scale.real, shift.imag]])


# --------------------------------------------------------------------------- Z=0 telemetry camera


@dataclass(frozen=True, slots=True)
class Z0Camera:
    """Stage-agnostic `Z=0` similarity camera solved from two fighter observations and world `(x, y)`.

    Projects any world point `(x, y, 0)` onto canonical 1280x720 pixels via:
        px = cx + scale * x
        py = deck_y - scale * y
    Used offline to bootstrap training labels on stages that lack a 3D SIFT `StageMap`.
    """

    scale: float
    cx: float
    deck_y: float
    dy_err_units: float

    def project_world(self, x: float, y: float = 0.0) -> tuple[float, float]:
        return float(self.cx + self.scale * x), float(self.deck_y - self.scale * y)

    def ledges(self, edge_x: float) -> tuple[tuple[float, float], tuple[float, float]]:
        return self.project_world(-edge_x, 0.0), self.project_world(edge_x, 0.0)


def infer_symmetric_edge_x(
    xs: np.ndarray,
    ys: np.ndarray,
    status: np.ndarray | None = None,
    situation: np.ndarray | None = None,
    *,
    standby_status: int = 0x1D6,
    max_asymmetry: float = 3.0,
    min_edge: float = 55.0,
    max_edge: float = 115.0,
    canonical_edges: Sequence[float] = (79.99, 93.67),
    snap_tol: float = 1.2,
    min_samples: int = 100,
) -> float | None:
    """Infer symmetric main-deck half-width `edge_x` from grounded `y≈0` telemetry, or `None` if asymmetric/walk-off."""
    mask = np.isfinite(xs) & np.isfinite(ys) & (np.abs(ys) < 0.35)
    if status is not None:
        mask = mask & (status != standby_status)
    if situation is not None:
        mask = mask & (situation == 0)
    gx = xs[mask]
    if gx.size < min_samples:
        return None
    lx = float(-np.percentile(gx, 0.2))
    rx = float(np.percentile(gx, 99.8))
    edge = 0.5 * (lx + rx)
    if abs(lx - rx) > max_asymmetry or not (min_edge <= edge <= max_edge):
        return None
    for canon in canonical_edges:
        if abs(edge - canon) <= snap_tol:
            return float(canon)
    return float(edge)


def solve_z0_camera(
    pixel_a: tuple[float, float],
    pixel_b: tuple[float, float],
    world_a: tuple[float, float],
    world_b: tuple[float, float],
    *,
    head_up_world: float = 16.0,
    min_world_dx: float = 48.0,
    scale_bounds: tuple[float, float] = (3.2, 12.0),
    max_dy_err_units: float = 2.2,
    deck_y_bounds: tuple[float, float] = (120.0, 670.0),
) -> Z0Camera | None:
    """Solve a `Z=0` similarity camera from two detected fighter points (`head_up_world` above feet) and world `(x, y)`.

    Matches left-to-right horizontally (camera is never mirrored) and rejects frames where the vertical
    separation between the two fighters disagrees with telemetry by more than `max_dy_err_units`.
    """
    wx0, wy0 = float(world_a[0]), float(world_a[1])
    wx1, wy1 = float(world_b[0]), float(world_b[1])
    if abs(wx1 - wx0) < min_world_dx:
        return None
    p_left, p_right = (pixel_a, pixel_b) if pixel_a[0] <= pixel_b[0] else (pixel_b, pixel_a)
    pk0, pk1 = (p_left, p_right) if wx0 < wx1 else (p_right, p_left)
    scale = (pk1[0] - pk0[0]) / (wx1 - wx0)
    if not (scale_bounds[0] <= scale <= scale_bounds[1]):
        return None
    dy_err = abs((pk0[1] - pk1[1]) / scale - (wy1 - wy0))
    if dy_err > max_dy_err_units:
        return None
    cx = 0.5 * ((pk0[0] - scale * wx0) + (pk1[0] - scale * wx1))
    deck_y = 0.5 * ((pk0[1] + scale * (head_up_world + wy0)) + (pk1[1] + scale * (head_up_world + wy1)))
    if not (deck_y_bounds[0] <= deck_y <= deck_y_bounds[1]):
        return None
    return Z0Camera(scale=float(scale), cx=float(cx), deck_y=float(deck_y), dy_err_units=float(dy_err))
