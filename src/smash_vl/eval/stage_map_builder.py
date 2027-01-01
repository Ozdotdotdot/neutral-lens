"""Make a `StageMap` from pictures whose fighters' world positions are known.

    python -m smash_vl.eval.stage_map_builder --match VIDEO TIMING.csv STATE.npz --match ... --out map.npz

The name tags give each picture a first, rough camera: both hang over fighters whose place telemetry
knows. Features seen in many pictures then become 3-D points, and a bundle adjustment settles
cameras, points, and focal length together. Three things fix the world axes: the tags fix scale, turn,
and shift, all fighters stand on z = 0, and the top of the deck is the plane y = 0.

Only what is rigid may stay. A moving sky or a castle that drifts by can look still for a moment, so
a point must fit the same place from clearly different directions, at clearly different times, and,
where there are several matches, in more than one of them. It must also lie near the stage.

This is evaluation code, and it reads telemetry: nothing under `smash_vl.readers` may import it.
A map is made from pictures of the game: keep it, and everything else this writes, out of Git.
"""

from __future__ import annotations

import argparse
import pathlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Iterable, Iterator, Mapping, NamedTuple, Sequence

import cv2
import numpy as np

from smash_vl.eval.capture_preflight import (
    ProjectionAudit, cameras_from_rows, load_state_rows, load_timing_csv, port_tags, tag_rows_of, validate_camera_projection,
)  # fmt: skip
from smash_vl.eval.stage_camera import StageCamera, StageMap
from smash_vl.geometry import ScreenGeometry
from smash_vl.readers.tracking import SCREEN, SIDES

YAW, X, Y, Z, PITCH, ROLL = range(6)  # columns of a camera array, the order that `StageMap` solves in
_STEPS = np.array([1e-5, 1e-3, 1e-3, 1e-3, 1e-5, 1e-5])


class TagFix(NamedTuple):
    """A name tag at pixel `(u, v)` over a fighter whose origin is at world `(x, y)`."""

    fighter: str  # tags of one name hang at one height
    x: float
    y: float
    u: float
    v: float


@dataclass(slots=True)
class Keyframe:
    """The features of one canonical picture, and what telemetry says about it."""

    pixels: np.ndarray  # (n, 2)
    descriptors: np.ndarray  # (n, 128)
    tags: tuple[TagFix, ...] = ()
    match: str = ""
    t: float = 0.0  # seconds within the match


@dataclass(frozen=True, slots=True)
class BuildConfig:
    """Lengths are world units, errors are pixels at 1280x720."""

    focal: float = 1360.0  # first guesses, measured on another stage of the same game
    pitch: float = 0.094
    roll: float = 0.0
    tag_height: float = 17.0
    min_tag_gap: float = 25.0  # between two fighters, for a first camera
    neighbours: int = 8  # pictures of a similar view that each picture is compared with
    ratio: float = 0.75  # best against second-best match
    adjust_frames: int = 100  # bundle adjustment takes at most so many pictures and points
    adjust_points: int = 2000
    inlier_px: float = 2.5
    min_views: int = 4
    min_inlier_share: float = 0.6
    min_matches: int = 2  # or all of them, if there are fewer
    min_seconds: float = 8.0  # between the first and the last sight in some match
    min_angle_deg: float = 2.0  # between the directions a point is seen from
    box: tuple[tuple[float, float], ...] = ((-130.0, 130.0), (-90.0, 90.0), (-130.0, 90.0))
    deck_half_width: float = 78.0
    deck_depth: float = 40.0
    descriptors_per_point: int = 4
    max_points: int = 4000  # the most seen; more only make `locate` slow
    workers: int = 1


# ------------------------------------------------------------------------- geometry


def project(cameras: np.ndarray, points: np.ndarray, focal: float) -> np.ndarray:
    """Pixels `(n, 2)` of point k through camera k: `StageCamera.project` for many cameras at once."""
    yaw, cx, cy, cz, pitch, roll = np.asarray(cameras, float).T
    dx, dy, dz = points[:, 0] - cx, points[:, 1] - cy, points[:, 2] - cz
    x = np.cos(yaw) * dx - np.sin(yaw) * dz
    back = np.sin(yaw) * dx + np.cos(yaw) * dz
    up = np.cos(pitch) * dy - np.sin(pitch) * back
    depth = -(np.sin(pitch) * dy + np.cos(pitch) * back)
    depth = np.where(depth > 1e-3, depth, np.nan)
    u, v = x / depth, -up / depth
    u, v = np.cos(roll) * u - np.sin(roll) * v, np.sin(roll) * u + np.cos(roll) * v
    return np.c_[SCREEN[0] / 2 + focal * u, SCREEN[1] / 2 + focal * v]


def rotations(cameras: np.ndarray) -> np.ndarray:
    """World to camera axes `(n, 3, 3)`; the camera's axes are right, up, and back."""
    cameras = np.atleast_2d(cameras)
    (sy, sp, sr), (cy, cp, cr) = (f(cameras[:, [YAW, PITCH, ROLL]]).T for f in (np.sin, np.cos))
    o, i = np.zeros(len(cameras)), np.ones(len(cameras))
    turn = np.array([[cy, o, -sy], [o, i, o], [sy, o, cy]])
    tilt = np.array([[i, o, o], [o, cp, -sp], [o, sp, cp]])
    lean = np.array([[cr, sr, o], [-sr, cr, o], [o, o, i]])
    return np.einsum("abn,bcn,cdn->nad", lean, tilt, turn)


def _angles(rotation: np.ndarray) -> tuple[float, float, float]:
    """`(yaw, pitch, roll)` of one matrix from `rotations`."""
    yaw = np.arctan2(rotation[2, 0], rotation[2, 2])
    pitch = np.arctan2(rotation[2, 1], np.hypot(rotation[2, 0], rotation[2, 2]))
    return float(yaw), float(pitch), float(np.arctan2(rotation[0, 1], rotation[1, 1]))


def rays(cameras: np.ndarray, pixels: np.ndarray, focal: float) -> np.ndarray:
    """Unit world directions `(n, 3)` in which camera k sees pixel k."""
    seen = np.c_[(pixels[:, 0] - SCREEN[0] / 2) / focal, -(pixels[:, 1] - SCREEN[1] / 2) / focal, -np.ones(len(pixels))]
    way = np.einsum("nji,nj->ni", rotations(cameras), seen)
    return way / np.linalg.norm(way, axis=1, keepdims=True)


def camera_from_tags(
    tags: Sequence[TagFix], config: BuildConfig = BuildConfig(), heights: Mapping[str, float] | None = None
) -> np.ndarray | None:
    """A rough camera that looks straight ahead and puts the fighters under their tags."""
    if len(tags) < 2 or np.ptp([t.x for t in tags]) < config.min_tag_gap:
        return None
    u, v = ((np.array(p) - s / 2) / config.focal for p, s in zip(([t.u for t in tags], [t.v for t in tags]), SCREEN))
    s, c = np.sin(config.pitch), np.cos(config.pitch)
    across, up = u / (c - v * s), -(v * c + s) / (c - v * s)
    one, none = np.ones(len(tags)), np.zeros(len(tags))
    high = [t.y + (heights or {}).get(t.fighter, config.tag_height) for t in tags]
    at = np.linalg.lstsq(np.r_[np.c_[one, none, across], np.c_[none, one, up]], np.r_[[t.x for t in tags], high], rcond=None)[0]
    return np.array([0.0, *at, config.pitch, config.roll]) if 40 < at[2] < 800 else None


def epipolar_px(a: np.ndarray, b: np.ndarray, pixels_a: np.ndarray, pixels_b: np.ndarray, focal: float) -> np.ndarray:
    """How far each pixel lies from the line that its partner allows, the larger of both pictures."""
    turn_a, turn_b = rotations(a)[0], rotations(b)[0]
    turn = turn_b @ turn_a.T
    x, y, z = turn_b @ (a[X : Z + 1] - b[X : Z + 1])
    essential = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]]) @ turn
    inside = np.array([[1 / focal, 0, -SCREEN[0] / 2 / focal], [0, -1 / focal, SCREEN[1] / 2 / focal], [0, 0, -1.0]])
    matrix = inside.T @ essential @ inside
    pa, pb = np.c_[pixels_a, np.ones(len(pixels_a))], np.c_[pixels_b, np.ones(len(pixels_b))]
    in_b, in_a = pa @ matrix.T, pb @ matrix
    off = np.abs((pb * in_b).sum(axis=1))
    return off / np.maximum(np.minimum(np.hypot(*in_b[:, :2].T), np.hypot(*in_a[:, :2].T)), 1e-12)


# --------------------------------------------------------------------------- tracks


@dataclass(slots=True)
class Tracks:
    """Sightings: keypoint `key[k]` of picture `frame[k]` shows point `point[k]` at `pixels[k]`."""

    frame: np.ndarray
    point: np.ndarray
    key: np.ndarray
    pixels: np.ndarray
    count: int  # points

    def only(self, keep: np.ndarray) -> Tracks:
        return Tracks(self.frame[keep], self.point[keep], self.key[keep], self.pixels[keep], self.count)


def _unit(descriptors: np.ndarray) -> np.ndarray:
    d = np.asarray(descriptors, np.float32)
    return d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-6)


def match_features(a: np.ndarray, b: np.ndarray, ratio: float) -> np.ndarray:
    """Index pairs `(n, 2)` of unit descriptors that are each other's best and clearly beat the runner-up."""
    if len(a) < 2 or len(b) < 2:
        return np.empty((0, 2), int)
    alike = a @ b.T
    row = np.arange(len(a))
    best = alike.argmax(axis=1)
    top = alike[row, best].copy()
    alike[row, best] = -1
    away, second = (np.sqrt(np.clip(2 - 2 * v, 0, None)) for v in (top, alike.max(axis=1)))
    good = np.flatnonzero(away < ratio * second)
    alike[row, best] = top
    good = good[(alike[:, best[good]] <= top[good]).all(axis=0)]  # only few columns: the slow direction
    return np.c_[good, best[good]]


def similar_views(cameras: np.ndarray, frames: Sequence[Keyframe], count: int) -> list[tuple[int, int]]:
    """Picture pairs worth comparing: each with its nearest views, half of them from another time.

    Neighbours in time share the light, but only others tie the changing light of a stage together.
    """
    view = np.c_[3 * np.log(cameras[:, Z]), cameras[:, X] / 40, cameras[:, Y] / 40]
    away = np.linalg.norm(view[:, None] - view[None], axis=2)
    np.fill_diagonal(away, np.inf)
    match, t = np.array([f.match for f in frames]), np.array([f.t for f in frames])
    other = (match[:, None] != match[None]) | (np.abs(t[:, None] - t[None]) > 15)
    pairs = set()
    for grid, n in ((away, count - count // 2), (np.where(other, away, np.inf), count // 2)):
        near = np.argsort(grid, axis=1)[:, :n]
        pairs |= {(min(i, int(j)), max(i, int(j))) for i in range(len(frames)) for j in near[i] if np.isfinite(grid[i, j])}
    return sorted(pairs)


def link_tracks(frames: Sequence[Keyframe], matches: Mapping[tuple[int, int], np.ndarray], min_views: int = 3) -> Tracks:
    """Join pairwise matches into tracks. A join that would show one point twice in a picture is refused."""
    start = np.cumsum([0] + [len(f.pixels) for f in frames])
    parent: dict[int, int] = {}
    members: dict[int, dict[int, int]] = {}  # root -> picture -> node

    def root(n: int) -> int:
        while parent[n] != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n

    for (i, j), found in matches.items():
        for a, b in (found + (start[i], start[j])).tolist():
            for n, f in ((a, i), (b, j)):
                if n not in parent:
                    parent[n], members[n] = n, {f: n}
            ra, rb = root(a), root(b)
            if ra == rb:
                continue
            if len(members[ra]) < len(members[rb]):
                ra, rb = rb, ra
            if members[ra].keys().isdisjoint(members[rb]):
                parent[rb] = ra
                members[ra].update(members.pop(rb))
    kept = [m for m in members.values() if len(m) >= min_views]
    frame = np.array([f for m in kept for f in m], int)
    key = np.array([n - start[f] for m in kept for f, n in m.items()], int)
    pixels = np.array([frames[f].pixels[k] for f, k in zip(frame, key)], float).reshape(-1, 2)
    return Tracks(frame, np.repeat(np.arange(len(kept)), [len(m) for m in kept]), key, pixels, len(kept))


def find_tracks(frames: Sequence[Keyframe], cameras: np.ndarray, focal: float, config: BuildConfig, *, trusted: bool) -> Tracks:
    """Match similar views. `trusted` cameras check each match; rough ones leave that to the pictures alone."""

    def one(pair: tuple[int, int]) -> np.ndarray:
        i, j = pair
        found = match_features(_unit(frames[i].descriptors), _unit(frames[j].descriptors), config.ratio)
        if len(found) < 15:
            return found[:0]
        a, b = frames[i].pixels[found[:, 0]], frames[j].pixels[found[:, 1]]
        if trusted:
            return found[epipolar_px(cameras[i], cameras[j], a, b, focal) < config.inlier_px]
        _, good = cv2.findFundamentalMat(np.float32(a), np.float32(b), cv2.FM_RANSAC, 2.0, 0.999)
        fm_ok = np.zeros(len(found), bool) if good is None else (good.ravel() > 0)
        epi_ok = epipolar_px(cameras[i], cameras[j], a, b, focal) < 20.0
        return found[fm_ok | epi_ok]

    pairs = similar_views(cameras, frames, config.neighbours)
    with ThreadPoolExecutor(config.workers) as pool:
        return link_tracks(frames, dict(zip(pairs, pool.map(one, pairs))))


def triangulate(cameras: np.ndarray, focal: float, tracks: Tracks) -> np.ndarray:
    """The place `(count, 3)` nearest to all rays of each point; NaN where the rays are parallel."""
    way = rays(cameras[tracks.frame], tracks.pixels, focal)
    across = np.eye(3) - way[:, :, None] * way[:, None]
    normal, side = np.zeros((tracks.count, 3, 3)), np.zeros((tracks.count, 3))
    np.add.at(normal, tracks.point, across)
    np.add.at(side, tracks.point, np.einsum("nij,nj->ni", across, cameras[tracks.frame, X : Z + 1]))
    flat = np.linalg.eigvalsh(normal)[:, 0] < 1e-7
    normal[flat] = np.eye(3)
    points = np.linalg.solve(normal, side[..., None])[..., 0]
    points[flat] = np.nan
    return points


def errors(cameras: np.ndarray, points: np.ndarray, focal: float, tracks: Tracks) -> np.ndarray:
    """Pixels between each sighting and its projected point; infinite where there is none."""
    away = np.linalg.norm(project(cameras[tracks.frame], points[tracks.point], focal) - tracks.pixels, axis=1)
    return np.nan_to_num(away, nan=np.inf)


def triangulate_robust(cameras: np.ndarray, focal: float, tracks: Tracks, limit: float, rounds: int = 4) -> np.ndarray:
    """Triangulate, drop the sightings that disagree, and repeat with a limit that tightens to `limit`."""
    points = triangulate(cameras, focal, tracks)
    for k in range(rounds):
        good = errors(cameras, points, focal, tracks) < limit * 2 ** (rounds - 1 - k)
        views = np.bincount(tracks.point[good], minlength=tracks.count)
        again = triangulate(cameras, focal, tracks.only(good))
        points = np.where((views >= 2)[:, None], again, np.nan)
    return points


# ---------------------------------------------------------------- bundle adjustment


@dataclass(slots=True)
class Solution:
    cameras: np.ndarray  # (n, 6)
    points: np.ndarray  # (m, 3), NaN where unknown
    focal: float
    heights: dict[str, float]  # of the tags, world units over each fighter's origin


def _tag_arrays(frames: Sequence[Keyframe], names: Sequence[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Picture, fighter index, world `(x, y, 0)`, and pixel of every tag."""
    rows = [(i, names.index(t.fighter), t.x, t.y, 0.0, t.u, t.v) for i, f in enumerate(frames) for t in f.tags]
    a = np.array(rows, float).reshape(-1, 7)
    return a[:, 0].astype(int), a[:, 1].astype(int), a[:, 2:5], a[:, 5:]


def tag_errors(solution: Solution, frames: Sequence[Keyframe]) -> tuple[np.ndarray, np.ndarray]:
    """Picture of each tag, and its `(dx, dy)` in pixels: projected minus seen."""
    names = sorted(solution.heights)
    at, who, world, seen = _tag_arrays(frames, names)
    world = world + np.c_[np.zeros(len(at)), np.array([solution.heights[n] for n in names])[who], np.zeros(len(at))] if len(at) else world
    return at, project(solution.cameras[at], world, solution.focal) - seen


def bundle_adjust(
    solution: Solution,
    frames: Sequence[Keyframe],
    tracks: Tracks,
    *,
    tag_weight: float = 0.3,
    scale_px: float = 1.5,
    rounds: int = 25,
    fix_focal: bool = False,
    focal_bounds: tuple[float, float] = (700.0, 2400.0),
) -> Solution:
    """Move cameras, points, focal length, and tag heights until all sightings and tags fit best.

    Levenberg-Marquardt on a soft-L1 cost. Points are eliminated first (Schur complement), so the
    system to solve has six rows per camera. The game hardly changes pitch or roll: each camera is
    held near the common value. Give only sightings that nearly fit already.
    """
    names = sorted(solution.heights)
    used, q = np.unique(tracks.point, return_inverse=True)
    f, uv, n, m = tracks.frame, tracks.pixels, len(solution.cameras), len(used)
    at, who, world, seen = _tag_arrays(frames, names)
    size = 6 * n + 1 + len(names)
    camera_columns = 6 * f[:, None] + np.arange(6)
    of_camera = [np.flatnonzero(f == i) for i in range(n)]
    tag_columns = np.c_[6 * at[:, None] + np.arange(6), np.full(len(at), 6 * n), 6 * n + 1 + who]
    stiff = np.array([2e3, 2e3])
    lo_f, hi_f = focal_bounds

    def off(cams: np.ndarray, pts: np.ndarray, focal: float, high: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        lifted = world + np.c_[np.zeros(len(at)), high[who], np.zeros(len(at))]
        still = cams[:, [PITCH, ROLL]]
        return (
            np.nan_to_num(project(cams[f], pts[q], focal) - uv, nan=1e4),
            np.nan_to_num(project(cams[at], lifted, focal) - seen, nan=1e4) * tag_weight,
            (still - np.median(still, axis=0)) * stiff,
        )

    def cost(r: tuple[np.ndarray, ...]) -> float:
        soft = sum((2 * scale_px**2 * (np.sqrt(1 + (k**2).sum(axis=1) / scale_px**2) - 1)).sum() for k in r[:2])
        return float(soft + (r[2] ** 2).sum())

    def slopes(cams: np.ndarray, pts: np.ndarray, focal: float) -> tuple[np.ndarray, np.ndarray]:
        """Derivatives by camera and focal length `(k, 2, 7)`, and by the point `(k, 2, 3)`."""
        out = [(project(cams + d, pts, focal) - project(cams - d, pts, focal)) / (2 * s) for s, d in zip(_STEPS, np.diag(_STEPS))]
        out.append(np.zeros_like(out[0]) if fix_focal else (project(cams, pts, focal + 0.1) - project(cams, pts, focal - 0.1)) / 0.2)
        by_point = [(project(cams, pts + d, focal) - project(cams, pts - d, focal)) / 2e-3 for d in np.eye(3) * 1e-3]
        return np.nan_to_num(np.stack(out, axis=-1)), np.nan_to_num(np.stack(by_point, axis=-1))

    cams, pts, focal = solution.cameras.copy(), solution.points[used].copy(), float(np.clip(solution.focal, lo_f, hi_f))
    high = np.array([solution.heights[k] for k in names], float)
    r = off(cams, pts, focal, high)
    value, damp = cost(r), 1e-3
    for _ in range(rounds):
        w, tag_w = (1 / np.sqrt(1 + (k**2).sum(axis=1) / scale_px**2) for k in r[:2])
        by_cam, by_point = slopes(cams[f], pts[q], focal)
        tag_cam, tag_point = slopes(cams[at], world + np.c_[np.zeros(len(at)), high[who], np.zeros(len(at))], focal)
        tag_all = np.concatenate([tag_cam, tag_point[:, :, 1:2]], axis=2) * tag_weight
        normal, slope = np.zeros((size, size)), np.zeros(size)
        for i, mine in enumerate(of_camera):
            jac, col = by_cam[mine].reshape(-1, 7), [*range(6 * i, 6 * i + 6), 6 * n]
            heavy = jac.T * np.repeat(w[mine], 2)
            normal[np.ix_(col, col)] += heavy @ jac
            slope[col] += heavy @ r[0][mine].ravel()
        np.add.at(normal, (tag_columns[:, :, None], tag_columns[:, None, :]), np.einsum("nij,nik,n->njk", tag_all, tag_all, tag_w))
        np.add.at(slope, tag_columns, np.einsum("nij,ni,n->nj", tag_all, r[1], tag_w))
        for k, column in enumerate((PITCH, ROLL)):
            i = 6 * np.arange(n) + column
            normal[i, i] += stiff[k] ** 2
            slope[i] += r[2][:, k] * stiff[k]
        if fix_focal:
            normal[6 * n, 6 * n] += 1e12
        own, own_slope = np.zeros((m, 3, 3)), np.zeros((m, 3))
        np.add.at(own, q, np.einsum("nij,nik,n->njk", by_point, by_point, w))
        np.add.at(own_slope, q, np.einsum("nij,ni,n->nj", by_point, r[0], w))
        cross = np.zeros((m, size, 3))
        both = np.einsum("nij,nik,n->njk", by_cam, by_point, w)
        cross[q[:, None], camera_columns] = both[:, :6]  # a picture shows a point at most once
        np.add.at(cross[:, 6 * n], q, both[:, 6])
        better = False
        for _ in range(8):
            inverse = np.linalg.inv(own + (damp * np.einsum("nii->ni", own)[:, :, None] + 1e-9) * np.eye(3))
            carried = np.einsum("pdi,pij->pdj", cross, inverse)
            left = normal + np.diag(damp * np.diag(normal) + 1e-9)
            left -= carried.transpose(1, 0, 2).reshape(size, -1) @ cross.transpose(1, 0, 2).reshape(size, -1).T
            step = -np.linalg.solve(left, slope - np.einsum("pdi,pi->d", carried, own_slope))
            moved = -np.einsum("pij,pj->pi", inverse, own_slope + np.einsum("pdi,d->pi", cross, step))
            next_focal = focal if fix_focal else float(np.clip(focal + float(step[6 * n]), lo_f, hi_f))
            new = cams + step[: 6 * n].reshape(n, 6), pts + moved, next_focal, high + step[6 * n + 1 :]
            fresh = off(*new)
            if cost(fresh) < value:
                better = True
                break
            damp *= 5
        if not better:
            break
        gain, value = value - cost(fresh), cost(fresh)
        (cams, pts, focal, high), r, damp = new, fresh, max(damp / 5, 1e-9)
        if gain < 1e-4 * value:
            break
    points = solution.points.copy()
    points[used] = pts
    return Solution(cams, points, focal, dict(zip(names, high.tolist())))


# ---------------------------------------------------------------------- world axes


def move_world(solution: Solution, scale: float, turn: np.ndarray, shift: np.ndarray) -> Solution:
    """Express everything in new axes, where `old = scale * turn @ new + shift`. No pixel changes."""
    cameras = solution.cameras.copy()
    cameras[:, X : Z + 1] = (cameras[:, X : Z + 1] - shift) @ turn / scale
    for camera, rotation in zip(cameras, rotations(solution.cameras) @ turn):
        camera[YAW], camera[PITCH], camera[ROLL] = _angles(rotation)
    return replace(solution, cameras=cameras, points=(solution.points - shift) @ turn / scale)


@dataclass(frozen=True, slots=True)
class Deck:
    """The plane `y = height + slope_x x + slope_z z` that holds the most points near the stage's top."""

    height: float
    slope_x: float
    slope_z: float
    points: int
    rms: float


def find_deck(points: np.ndarray, config: BuildConfig = BuildConfig(), *, reach: float = 12.0, width: float = 0.4) -> Deck:
    """Try every height within `reach` of 0, let the plane tilt a little, and keep the fullest one."""
    near = points[np.isfinite(points).all(axis=1)]
    near = near[(np.abs(near[:, 0]) < config.deck_half_width) & (np.abs(near[:, 2]) < config.deck_depth) & (np.abs(near[:, 1]) < reach + 8)]
    best = None
    for start in np.arange(-reach, reach + 0.1, 0.5):
        plane = np.array([start, 0.0, 0.0])
        for w in (3.0, 2.0, 1.2, 0.8, width, width):
            inside = np.abs(near[:, 1] - np.c_[np.ones(len(near)), near[:, [0, 2]]] @ plane) < w
            if inside.sum() < 12:
                break
            pts_in = near[inside]
            if pts_in[:, 2].std() < 1.0:
                line = np.linalg.lstsq(np.c_[np.ones(len(pts_in)), pts_in[:, 0]], pts_in[:, 1], rcond=None)[0]
                plane = np.array([line[0], line[1], 0.0])
            else:
                plane = np.linalg.lstsq(np.c_[np.ones(len(pts_in)), pts_in[:, [0, 2]]], pts_in[:, 1], rcond=None)[0]
        else:
            away = near[:, 1] - np.c_[np.ones(len(near)), near[:, [0, 2]]] @ plane
            inside = np.abs(away) < width
            if np.abs(plane[1:]).max() < 0.15 and inside.sum() >= 12 and (best is None or inside.sum() > best.points):
                best = Deck(*map(float, plane), int(inside.sum()), float(np.sqrt(np.mean(away[inside] ** 2))))
    if best is None:
        raise ValueError("no flat deck near y = 0: too few points on it, or the first cameras are wrong")
    return best


def align_world(
    solution: Solution, frames: Sequence[Keyframe], config: BuildConfig = BuildConfig(), rounds: int = 3
) -> tuple[Solution, Deck]:
    """Lay the deck on y = 0, then take scale, turn about the vertical, x, and z from the tags.

    Tags alone cannot tell a high stage from a high tag. The deck can: fighters stand on it at y = 0.
    """
    solution = _fit_tags(solution, frames)
    deck = None
    for _ in range(rounds):
        deck = find_deck(solution.points, config)
        up = np.array([-deck.slope_x, 1.0, -deck.slope_z])
        up /= np.linalg.norm(up)
        right = np.array([1.0, 0, 0]) - up[0] * up
        right /= np.linalg.norm(right)
        solution = move_world(solution, 1.0, np.c_[right, up, np.cross(right, up)], np.array([0.0, deck.height, 0.0]))
        solution = _fit_tags(solution, frames)
    return solution, deck


def _fit_tags(solution: Solution, frames: Sequence[Keyframe], scale_px: float = 3.0) -> Solution:
    names = sorted(solution.heights)
    at, who, world, seen = _tag_arrays(frames, names)
    cams = solution.cameras[at]

    def off(p: np.ndarray) -> np.ndarray:
        s, c = np.sin(p[1]), np.cos(p[1])
        x, y = world[:, 0], world[:, 1] + p[4:][who]
        moved = np.exp(p[0]) * np.c_[c * x, y, -s * x] + (p[2], 0.0, p[3])
        return np.nan_to_num(project(cams, moved, solution.focal) - seen, nan=1e4)

    p = np.r_[0.0, 0.0, 0.0, 0.0, [solution.heights[k] for k in names]]
    steps = np.r_[1e-4, 1e-4, np.full(2 + len(names), 1e-2)]
    for _ in range(40):
        r = off(p)
        jac = np.stack([(off(p + d) - off(p - d)) / (2 * s) for s, d in zip(steps, np.diag(steps))], axis=-1)
        w = 1 / np.sqrt(1 + (r**2).sum(axis=1) / scale_px**2)
        step = np.linalg.solve(np.einsum("nij,nik,n->jk", jac, jac, w) + 1e-6 * np.eye(len(p)), np.einsum("nij,ni,n->j", jac, r, w))
        p = p - step
        if np.abs(step).max() < 1e-6:
            break
    s, c = np.sin(p[1]), np.cos(p[1])
    turned = move_world(solution, float(np.exp(p[0])), np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]), np.array([p[2], 0.0, p[3]]))
    return replace(turned, heights=dict(zip(names, p[4:].tolist())))


# --------------------------------------------------------------------------- the map


def rigid_points(solution: Solution, frames: Sequence[Keyframe], tracks: Tracks, config: BuildConfig = BuildConfig()) -> np.ndarray:
    """Which points stand still in the world, by every test of the module's first lines."""
    count, points = tracks.count, solution.points
    good = errors(solution.cameras, points, solution.focal, tracks) < config.inlier_px
    views = np.bincount(tracks.point, minlength=count)
    fits = np.bincount(tracks.point[good], minlength=count)
    keep = (fits >= config.min_views) & (fits >= config.min_inlier_share * views)
    low, high = np.array(config.box, float).T
    with np.errstate(invalid="ignore"):
        keep &= ((points >= low) & (points <= high)).all(axis=1)
    ids, seen = tracks.point[good], tracks.frame[good]

    match = np.unique([f.match for f in frames], return_inverse=True)[1][seen]
    kinds = int(match.max()) + 1 if len(match) else 1
    in_match = np.zeros((count, kinds), bool)
    in_match[ids, match] = True
    keep &= in_match.sum(axis=1) >= min(config.min_matches, kinds)
    t = np.array([f.t for f in frames])[seen]
    first, last = np.full((count, kinds), np.inf), np.full((count, kinds), -np.inf)
    np.minimum.at(first, (ids, match), t)
    np.maximum.at(last, (ids, match), t)
    keep &= (last - first).max(axis=1) >= config.min_seconds

    way = np.nan_to_num(points[ids] - solution.cameras[seen, X : Z + 1])
    way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9)
    mean = np.zeros((count, 3))
    np.add.at(mean, ids, way)
    mean /= np.maximum(np.linalg.norm(mean, axis=1, keepdims=True), 1e-9)
    widest = np.zeros(count)
    np.maximum.at(widest, ids, np.arccos(np.clip((way * mean[ids]).sum(axis=1), -1, 1)))
    return keep & (2 * np.degrees(widest) >= config.min_angle_deg)


def assemble_map(solution: Solution, frames: Sequence[Keyframe], tracks: Tracks, config: BuildConfig = BuildConfig()) -> StageMap:
    """Rigid points with a few descriptors each, as different from one another as the light makes them."""
    keep = rigid_points(solution, frames, tracks, config)
    fits = errors(solution.cameras, solution.points, solution.focal, tracks) < config.inlier_px
    views = np.bincount(tracks.point[fits], minlength=tracks.count) * keep
    keep[np.argsort(-views, kind="stable")[config.max_points :]] = False
    good = keep[tracks.point] & fits
    if not keep.any():
        raise ValueError("no point passed as rigid")
    order = np.flatnonzero(good)[np.argsort(tracks.point[good], kind="stable")]
    raw = np.array([frames[f].descriptors[k] for f, k in zip(tracks.frame[order], tracks.key[order])], np.float32)
    ids, start = np.unique(tracks.point[order], return_index=True)
    into = _same_place(solution.points[ids], np.array([_unit(raw[a:b]).mean(axis=0) for a, b in zip(start, [*start[1:], len(order)])]))
    groups: dict[int, list[int]] = {}
    for k, (a, b) in enumerate(zip(start, [*start[1:], len(order)])):
        groups.setdefault(int(into[k]), []).extend(range(a, b))
    chosen, point_of = [], []
    for n, rows in enumerate(groups.values()):
        unit = _unit(raw[rows])
        # A look that no second picture confirms may belong to something in front of the point.
        # Without this, choosing the most different looks would choose just those.
        backed = np.sort(unit @ unit.T, axis=1)[:, -2] > 0.85 if len(rows) > 1 else np.ones(1, bool)
        if backed.any():
            rows, unit = [r for r, ok in zip(rows, backed) if ok], unit[backed]
        pick = [int(np.argmax(unit @ unit.mean(axis=0)))]
        nearest = unit @ unit[pick[0]]
        while len(pick) < min(config.descriptors_per_point, len(rows)) and nearest.min() < 0.98:
            pick.append(int(nearest.argmin()))
            nearest = np.maximum(nearest, unit @ unit[pick[-1]])
        chosen += [raw[rows[k]] for k in pick]
        point_of += [n] * len(pick)
    level = np.median(solution.cameras, axis=0)
    return StageMap(solution.points[ids[list(groups)]], np.array(chosen), np.array(point_of), solution.focal, level[PITCH], level[ROLL])


def _same_place(points: np.ndarray, looks: np.ndarray, reach: float = 0.5, alike: float = 0.8) -> np.ndarray:
    """For each point, the first one that it repeats. Light can break one corner into several tracks,
    and those would then rival each other in `StageMap.locate`."""
    into = np.arange(len(points))
    looks = _unit(looks)
    for i in range(len(points)):
        if into[i] != i:
            continue
        near = np.flatnonzero(np.abs(points[i + 1 :] - points[i]).max(axis=1) < reach) + i + 1
        near = near[(np.linalg.norm(points[near] - points[i], axis=1) < reach) & (looks[near] @ looks[i] > alike)]
        into[near[into[near] == near]] = i
    return into


def register(stage: StageMap, frame: Keyframe, *, max_tag_px: float = 40.0) -> StageCamera | None:
    """`StageMap.locate` for features that are already known. A camera that contradicts the tags is refused."""
    unit = _unit(frame.descriptors)
    if len(unit) < 5 or len(stage.descriptors) < 5:
        return None
    alike = unit @ stage._unit
    row = np.arange(len(unit))
    near, score = [], []
    for _ in range(4):  # the four best, as `locate` takes them; far faster than sorting
        near.append(alike.argmax(axis=1))
        score.append(alike[row, near[-1]].copy())
        alike[row, near[-1]] = -2
    top, owner = score[0], stage.point_of[near[0]]
    rival = np.where(stage.point_of[np.array(near)] == owner, -1.0, np.array(score)).max(axis=0)
    away, second = (np.sqrt(np.clip(2 - 2 * v, 0, None)) for v in (top, rival))
    sure = (away < 0.8 * second) & (away < 0.6)
    camera = stage.solve(np.asarray(frame.pixels, float)[sure], stage.points[owner[sure]])
    if camera is None or not frame.tags:
        return camera
    off = camera.project(np.array([(t.x, t.y) for t in frame.tags]))[:, 0] - [t.u for t in frame.tags]
    return camera if np.median(np.abs(off)) <= max_tag_px else None


def _as_row(camera: StageCamera) -> np.ndarray:
    return np.array([camera.yaw, camera.x, camera.y, camera.z, camera.pitch, camera.roll])


def attach(
    solution: Solution, frames: Sequence[Keyframe], tracks: Tracks, keep: np.ndarray, *, reach_px: float = 2.0, alike: float = 0.7
) -> Tracks:
    """Add sightings that matching missed: a free keypoint where a kept point must be, and like it.

    This is what gives a point its look in every light. The camera already knows where to look. The
    keypoint must also be the most alike of the whole picture: something always lies near by chance.
    """
    ids = np.flatnonzero(keep)
    looks = np.zeros((tracks.count, 128), np.float32)
    for f in range(len(frames)):
        mine = tracks.frame == f
        np.add.at(looks, tracks.point[mine], _unit(frames[f].descriptors[tracks.key[mine]]))
    looks = _unit(looks[ids])
    new: list[tuple[int, int, int]] = []
    for f, frame in enumerate(frames):
        mine = tracks.frame == f
        free = np.ones(len(frame.pixels), bool)
        free[tracks.key[mine]] = False
        todo = np.flatnonzero(~np.isin(ids, tracks.point[mine]))
        at = project(np.repeat(solution.cameras[f : f + 1], len(todo), axis=0), solution.points[ids[todo]], solution.focal)
        inside = np.nan_to_num((at > 0).all(axis=1) & (at < SCREEN).all(axis=1))
        todo, at, keys = todo[inside], at[inside], np.flatnonzero(free)
        if not len(todo) or not len(keys):
            continue
        close = np.linalg.norm(at[:, None] - frame.pixels[keys][None], axis=2) < reach_px
        score = looks[todo] @ _unit(frame.descriptors[keys]).T
        score = np.where(close & (score >= score.max(axis=1, keepdims=True)), score, -1)
        best = score.argmax(axis=1)
        for a in np.flatnonzero((score.max(axis=1) > alike) & (score.argmax(axis=0)[best] == np.arange(len(todo)))):
            new.append((f, int(ids[todo[a]]), int(keys[best[a]])))
    if not new:
        return tracks
    add = np.array(new, int)
    pixels = np.array([frames[f].pixels[k] for f, _, k in new], float)
    frame, point, key = (np.r_[old, column] for old, column in zip((tracks.frame, tracks.point, tracks.key), add.T))
    return Tracks(frame, point, key, np.r_[tracks.pixels, pixels], tracks.count)


def spread(values: np.ndarray, count: int) -> np.ndarray:
    """Indices of at most `count` rows that lie far from each other."""
    pick = [int(np.argmin(np.linalg.norm(values - np.median(values, axis=0), axis=1)))]
    away = np.full(len(values), np.inf)
    while len(pick) < min(count, len(values)):
        away = np.minimum(away, np.linalg.norm(values - values[pick[-1]], axis=1))
        pick.append(int(away.argmax()))
    return np.sort(np.unique(pick))


def _adjust(
    solution: Solution, frames: Sequence[Keyframe], tracks: Tracks, limits: Sequence[float], config: BuildConfig, tag_weight: float
) -> Solution:
    """Adjust on the sightings within each limit in turn, and triangulate all points anew after each."""
    low, high = np.array(config.box, float).T
    for limit in limits:
        good = errors(solution.cameras, solution.points, solution.focal, tracks) < limit
        with np.errstate(invalid="ignore"):
            in_box = ((solution.points >= low * 1.2) & (solution.points <= high * 1.2)).all(axis=1)
        if (good & in_box[tracks.point]).sum() >= 200:
            good &= in_box[tracks.point]
        views = np.bincount(tracks.point[good], minlength=tracks.count)
        # Long tracks tie the cameras together best, and a few thousand sightings are plenty.
        busy = np.argsort(-views, kind="stable")[: config.adjust_points]
        chosen = np.zeros(tracks.count, bool)
        chosen[busy[views[busy] >= 3]] = True
        good &= chosen[tracks.point]
        if good.sum() < 100:
            raise ValueError(f"only {int(good.sum())} sightings agree within {limit:g} px: the first cameras are too far off")
        solution = bundle_adjust(solution, frames, tracks.only(good), tag_weight=tag_weight, fix_focal=(limit >= 15.0))
        solution.points = triangulate_robust(solution.cameras, solution.focal, tracks, max(config.inlier_px, limit / 4))
    return solution


@dataclass(slots=True)
class BuildReport:
    frames: int = 0
    first_cameras: int = 0  # pictures with two tags far enough apart
    registered: int = 0  # pictures that the first map could place
    points: int = 0
    descriptors: int = 0
    focal: float = 0.0
    pitch_deg: float = 0.0
    roll_deg: float = 0.0
    reprojection_median_px: float = 0.0
    tag_dx_median_px: float = 0.0
    tag_dx_p95_px: float = 0.0
    deck: Deck | None = None
    tag_heights: dict[str, float] = field(default_factory=dict)


def build_stage_map(
    frames: Sequence[Keyframe], config: BuildConfig = BuildConfig(), *, say: Callable[[str], Any] = lambda _: None
) -> tuple[StageMap, BuildReport]:
    """The map of one stage from pictures of it, of which some show two fighters with their tags."""
    frames = list(frames)
    rough = [camera_from_tags(f.tags, config) for f in frames]
    ready = np.array([i for i, c in enumerate(rough) if c is not None], int)
    if len(ready) < 8:
        raise ValueError(f"only {len(ready)} pictures show two tags {config.min_tag_gap:g} units apart, need 8")
    report = BuildReport(frames=len(frames), first_cameras=len(ready))

    def pick(rows: np.ndarray, cameras: np.ndarray) -> np.ndarray:
        kinds = np.unique([f.match for f in frames], return_inverse=True)[1]
        view = np.c_[3 * np.log(cameras[:, Z]), cameras[:, X] / 40, cameras[:, Y] / 40, [frames[i].t / 60 for i in rows], kinds[rows]]
        return spread(view, config.adjust_frames)

    def solve(rows: np.ndarray, start: Solution, *, trusted: bool, limits: Sequence[float]) -> tuple[StageMap, Solution, Tracks, Deck]:
        mine = [frames[i] for i in rows]
        tracks = find_tracks(mine, start.cameras, start.focal, config, trusted=trusted)
        say(f"{len(mine)} pictures, {tracks.count} tracks, {len(tracks.frame)} sightings")
        start.points = triangulate_robust(start.cameras, start.focal, tracks, limits[0] / 2)
        found = _adjust(start, mine, tracks, limits, config, 0.3)
        found, deck = align_world(found, mine, config)
        keep = rigid_points(found, mine, tracks, config)
        say(f"focal {found.focal:.0f}, deck {deck}, {int(keep.sum())} rigid points")
        return assemble_map(found, mine, tracks, config), found, tracks, deck

    cameras = np.array([rough[i] for i in ready])
    some = pick(ready, cameras)
    names = sorted({t.fighter for f in frames for t in f.tags})
    start = Solution(cameras[some], np.empty((0, 3)), config.focal, {n: config.tag_height for n in names})
    stage, found, _, _ = solve(ready[some], start, trusted=False, limits=(60.0, 20.0, 8.0, 4.0))

    # The first map places the other pictures too, also those with one tag or none.
    with ThreadPoolExecutor(config.workers) as pool:
        placed = list(pool.map(lambda f: register(stage, f), frames))
    there = np.array([i for i, c in enumerate(placed) if c is not None], int)
    report.registered = len(there)
    say(f"{len(there)} of {len(frames)} pictures placed by the first map")
    if len(there) < 8:
        raise ValueError(f"the first map places only {len(there)} of {len(frames)} pictures")
    cameras = np.array([_as_row(placed[i]) for i in there])
    some = pick(there, cameras)
    core = Solution(cameras[some], np.empty((0, 3)), stage.focal, dict(found.heights))
    stage, found, tracks, deck = solve(there[some], core, trusted=True, limits=(6.0, 3.0))

    # All pictures again, now with the settled map, to see each point in every light.
    with ThreadPoolExecutor(config.workers) as pool:
        placed = list(pool.map(lambda f: register(stage, f), frames))
    there = np.array([i for i, c in enumerate(placed) if c is not None], int)
    mine = [frames[i] for i in there]
    final = Solution(np.array([_as_row(placed[i]) for i in there]), np.empty((0, 3)), stage.focal, dict(found.heights))
    # Half the comparisons will do: `attach` finds the sightings that they miss.
    tracks = find_tracks(mine, final.cameras, final.focal, replace(config, neighbours=max(2, config.neighbours // 2)), trusted=True)
    final.points = triangulate_robust(final.cameras, final.focal, tracks, config.inlier_px)
    tracks = attach(final, mine, tracks, rigid_points(final, mine, tracks, config))
    final.points = triangulate_robust(final.cameras, final.focal, tracks, config.inlier_px)
    final, deck = align_world(final, mine, config)
    stage = assemble_map(final, mine, tracks, config)
    off = errors(final.cameras, final.points, final.focal, tracks)[rigid_points(final, mine, tracks, config)[tracks.point]]
    dx = np.abs(tag_errors(final, mine)[1][:, 0])
    report.points, report.descriptors, report.focal = len(stage.points), len(stage.descriptors), stage.focal
    report.pitch_deg, report.roll_deg = float(np.degrees(stage.pitch)), float(np.degrees(stage.roll))
    report.reprojection_median_px = float(np.median(off))
    report.tag_dx_median_px, report.tag_dx_p95_px = (float(np.quantile(dx, q)) for q in (0.5, 0.95))
    report.deck, report.tag_heights = deck, dict(final.heights)
    say(f"map: {report}")
    return stage, report


# --------------------------------------------------------------------------- pictures


# An empty map, only for its detector and mask: builder and `StageMap.locate` must see the same features.
_EMPTY = StageMap(np.empty((0, 3)), np.empty((0, 128)), np.empty(0, int), 1.0, 0.0)


def features_of(picture: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Keypoints and descriptors of one canonical picture, as `StageMap.locate` finds them."""
    keys, found = _EMPTY._sift.detectAndCompute(picture, _EMPTY._mask)
    if found is None:
        return np.empty((0, 2)), np.empty((0, 128), np.uint8)
    return np.array([k.pt for k in keys], float), found.astype(np.uint8)


def sample_pictures(video: str | pathlib.Path, numbers: Iterable[int]) -> Iterator[tuple[int, float, np.ndarray]]:
    """`(number, seconds, image)` of single pictures of a 60 fps video, found by seeking."""
    film = cv2.VideoCapture(str(video))
    if not film.isOpened():
        raise FileNotFoundError(f"cannot open video: {video}")
    try:
        for n in numbers:
            film.set(cv2.CAP_PROP_POS_FRAMES, n)
            ok, image = film.read()
            if ok:
                yield n, n / 60, image
    finally:
        film.release()


def spread_numbers(shown: Mapping[int, int], count: int, skip_s: float = 3.0) -> list[int]:
    """`count` evenly spread pictures of the fight, without its first and last `skip_s` seconds."""
    numbers = np.array(sorted(shown))
    numbers = numbers[(numbers >= numbers[0] + skip_s * 60) & (numbers <= numbers[-1] - skip_s * 60)]
    return np.unique(numbers[np.linspace(0, len(numbers) - 1, count).astype(int)]).tolist() if len(numbers) else []


def keyframes_of(
    video: str | pathlib.Path, timing_csv: str | pathlib.Path, states: str | pathlib.Path, *, count: int = 90, match: str = "",
    fighters: Sequence[str] = ("seat0", "seat1"),
) -> Iterator[Keyframe]:  # fmt: skip
    """Keyframes of a recompiled render, which has seat 0 in red and seat 1 in blue.

    The render's own table says which fight frame each picture shows, so no timing is guessed here.
    """
    shown = load_timing_csv(timing_csv).fight_frame
    rows = {(r.frame, r.seat): r for r in load_state_rows(states, clock="frame")}
    for n, t, image in sample_pictures(video, spread_numbers(shown, count)):
        picture = image if image.shape[:2] == SCREEN[::-1] else cv2.resize(image, SCREEN, interpolation=cv2.INTER_AREA)
        seen = port_tags(picture)
        tags = []
        for seat, side in enumerate(SIDES):  # `port_tags` calls red left
            here, state = [(u, v) for s, u, v in seen if s == side], rows.get((shown[n], seat))
            if len(here) == 1 and state is not None and state.in_play:
                tags.append(TagFix(fighters[seat], state.x, state.y, *here[0]))
        yield Keyframe(*features_of(picture), tuple(tags), match, t)


def map_rows(
    stage: StageMap, video: str | pathlib.Path, timing_csv: str | pathlib.Path, *, count: int = 120, part: tuple[int, int] = (0, 1)
) -> list[dict[str, Any]]:
    """Tag and camera rows of `count` spread pictures. `part` (k, n) is every n-th of them, for n processes."""
    numbers = spread_numbers(load_timing_csv(timing_csv).fight_frame, count)[part[0] :: part[1]]
    return list(tag_rows_of(sample_pictures(video, numbers), ScreenGeometry.full(), stage))


def check_map(
    rows: Sequence[Mapping[str, Any]], timing_csv: str | pathlib.Path, states: str | pathlib.Path, *, ledge: float = 79.99
) -> ProjectionAudit:
    """Measure a finished map on `map_rows` of a render that it was not made from, by the rules of the preflight.

    `camera_frames / video_frames` of the answer is the share of pictures with a camera. The timing
    comes from the render's table, so this tests the map alone. It is no GO: the preflight gives that.
    """
    shown = load_timing_csv(timing_csv).fight_frame
    return validate_camera_projection(
        rows, load_state_rows(states, clock="frame"), world_ledges={"left": (-ledge, 0.0), "right": (ledge, 0.0)},
        offset_s=float(np.median([n - f for n, f in shown.items()])) / 60, seat_to_side=dict(enumerate(SIDES)),
        cameras=cameras_from_rows(rows),
    )  # fmt: skip


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m smash_vl.eval.stage_map_builder", description="Make the private map of one stage.")
    parser.add_argument("--match", nargs=3, action="append", required=True, type=pathlib.Path, metavar=("VIDEO", "TIMING", "STATES"))
    parser.add_argument("--count", type=int, default=90, help="pictures of each match")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", type=pathlib.Path, required=True, help="npz; keep it private")
    args = parser.parse_args(argv)
    frames: list[Keyframe] = []
    for n, (video, timing, states) in enumerate(args.match):
        names = (f"match{n}-seat0", f"match{n}-seat1")
        frames += keyframes_of(video, timing, states, count=args.count, match=f"match{n}", fighters=names)
    stage, _ = build_stage_map(frames, BuildConfig(workers=args.workers), say=print)
    stage.save(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
