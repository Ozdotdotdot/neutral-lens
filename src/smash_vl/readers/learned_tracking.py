"""Fighters and ledges from a learned detector, joined with the name tags of `tracking`.

    python -m smash_vl.readers.learned_tracking game.mp4 --fighters fighters.onnx --out rows.jsonl

The network (`smash_vl.m3.train_detector`) says where a body is, never whose it is. So:

- a readable tag always wins, and is the only thing that gives a fighter a name;
- when the tag goes, as at close zoom, `NameFilter` weighs which body is whose: by its path, by the
  colours learned under the tags, and by where the other fighter is. A body gets a name only once that
  name is right with a chance of at least 0.9;
- when two bodies have touched, position proves nothing any more, and both names stay open until the
  colours have settled them. In a mirror match with the same costume they never do, and the next tag
  decides.

The ONNX file runs in OpenCV itself. ONNX Runtime can be used instead where it is installed. Any
function from a `1x3xHxW` array to the output maps works as a network too, which is how the tests
do without one.

Rows are causal, and a repeated picture is no new evidence: both come from `observe_tracking`,
which drives these trackers like its own. This module never imports ground-truth telemetry, and
no training library.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
from dataclasses import dataclass, replace
from functools import partial
from typing import Any, Callable, Iterable, Iterator, Literal, Mapping, Sequence

import cv2
import numpy as np

from smash_vl.geometry import ScreenGeometry, iter_frames
from smash_vl.readers.broadcast_profile import ExclusionZone, point_in_zones
from smash_vl.readers.tracking import (
    FIGHTER_VERSION,
    PORT_TAG,
    SCREEN,
    SIDES,
    STAGE_VERSION,
    FighterObservation,
    FighterTracker,
    MarkerDetection,
    Side,
    StageGeometry,
    StageLedgeTracker,
    _Body,
    near_ledge,
    observe_tracking,
)
from smash_vl.schema import Observation, write_jsonl

FORMAT = "centernet-anchor-v1"
LEARNED_BODY = "learned_body"
Backend = Callable[[np.ndarray], np.ndarray]  # 1x3xHxW float32 -> 1x(classes+4)x(H/stride)x(W/stride)
LEDGE_NAMES = {"ledge_left": "left", "left_ledge": "left", "ledge_right": "right", "right_ledge": "right"}
FIGHTER_NAMES: dict[str, Side | None] = {"fighter": None, "p1_fighter": "left", "p2_fighter": "right"}
_OTHER: dict[Side, Side] = {"left": "right", "right": "left"}
BODY_ASPECT = _Body.BOX[1] / _Body.BOX[0]  # height over width


# ----------------------------------------------------------------------------- model


@dataclass(frozen=True, slots=True)
class ModelMeta:
    """What a reader must know about a model file, from the JSON that the trainer writes next to it.

    The output maps are one per class (scores 0..1), then log width and log height in cells, then
    the offset of the point inside its cell in x and y. The point is the one that M3 reports: the
    tip of the name tag above a fighter, the corner of a ledge.
    """

    input_size: tuple[int, int]  # width, height
    stride: int
    classes: tuple[str, ...]
    mean: tuple[float, float, float]  # RGB, of pictures in 0..1
    std: tuple[float, float, float]
    onnx_sha256: str | None = None

    def __post_init__(self) -> None:
        width, height = self.input_size
        if self.stride < 1 or width % self.stride or height % self.stride:
            raise ValueError(f"input size {self.input_size} is no multiple of the stride {self.stride}")
        if unknown := set(self.classes) - set(LEDGE_NAMES) - set(FIGHTER_NAMES):
            raise ValueError(f"unknown classes {sorted(unknown)}")
        if not self.classes or min(self.std) <= 0:
            raise ValueError("a model needs classes, and a std above 0")

    @property
    def grid(self) -> tuple[int, int]:
        """Columns and rows of the output maps."""
        return self.input_size[0] // self.stride, self.input_size[1] // self.stride

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ModelMeta:
        if data.get("format") != FORMAT:
            raise ValueError(f"model format {data.get('format')!r} is not {FORMAT!r}")
        scale = data["normalization"]
        if scale["channels"] != "RGB" or scale["scale"] != "1/255":
            raise ValueError("unknown normalization")
        return cls(
            tuple(data["input_size"]), int(data["stride"]), tuple(data["classes"]),
            tuple(scale["mean"]), tuple(scale["std"]), data.get("onnx_sha256"),
        )  # fmt: skip


def meta_path_of(onnx_path: str | pathlib.Path) -> pathlib.Path:
    """`fighters.onnx` is described by `fighters_meta.json`, and `model.onnx` by `model_meta.json`."""
    path = pathlib.Path(onnx_path)
    return path.with_name(f"{path.stem}_meta.json")


def preprocess(picture: np.ndarray, meta: ModelMeta) -> np.ndarray:
    """Canonical BGR picture to network input. Training uses this too, so the two cannot differ."""
    small = cv2.resize(picture, meta.input_size, interpolation=cv2.INTER_AREA)
    rgb = small[..., ::-1].astype(np.float32) / 255.0
    scaled = (rgb - np.float32(meta.mean)) / np.float32(meta.std)
    return np.ascontiguousarray(scaled.transpose(2, 0, 1)[None])


@dataclass(frozen=True, slots=True)
class Detection:
    """One object in canonical pixels: its point, and the size of its box."""

    name: str
    score: float
    x: float
    y: float
    w: float
    h: float

    @property
    def box(self) -> tuple[float, float, float, float]:
        """A fighter hangs from its point; a ledge is centred on it."""
        top = self.y - self.h / 2 if self.name in LEDGE_NAMES else self.y
        return self.x - self.w / 2, top, self.x + self.w / 2, top + self.h


def decode_maps(
    maps: np.ndarray, meta: ModelMeta, *, min_score: float = 0.3, top_k: int = 8, apart: float = 0.25
) -> list[Detection]:
    """Objects at the peaks of the score maps, best first.

    A peak is the highest of its 3x3 cells. Two peaks of one class closer than `apart` box widths
    are one object. That is little on purpose: fighters who touch are still two.
    """
    maps = np.asarray(maps, np.float32)
    maps = maps[0] if maps.ndim == 4 else maps
    columns, rows = meta.grid
    if maps.shape != (len(meta.classes) + 4, rows, columns):
        raise ValueError(f"output {maps.shape} does not fit {len(meta.classes)} classes on {columns}x{rows} cells")
    log_w, log_h, dx, dy = maps[-4:]
    sx, sy = (SCREEN[k] / meta.input_size[k] * meta.stride for k in (0, 1))  # canonical pixels per cell
    out: list[Detection] = []
    for name, score in zip(meta.classes, maps):
        score = np.nan_to_num(score, nan=0.0)
        peaks = (score >= min_score) & (score >= cv2.dilate(score, np.ones((3, 3), np.uint8)))
        ys, xs = np.nonzero(peaks)
        kept: list[Detection] = []
        for k in np.argsort(-score[ys, xs], kind="stable"):
            r, c = int(ys[k]), int(xs[k])
            w, h = (math.exp(min(max(float(m[r, c]), -4.0), 6.0)) for m in (log_w, log_h))
            x, y = c + min(max(float(dx[r, c]), 0.0), 1.0), r + min(max(float(dy[r, c]), 0.0), 1.0)
            found = Detection(name, float(score[r, c]), x * sx, y * sy, w * sx, h * sy)
            if all(math.dist((found.x, found.y), (o.x, o.y)) > apart * max(found.w, o.w) for o in kept):
                kept.append(found)
                if len(kept) == top_k:
                    break
        out += kept
    return sorted(out, key=lambda d: -d.score)


def _opencv_backend(data: bytes, threads: int | None) -> Backend:
    net = cv2.dnn.readNetFromONNX(np.frombuffer(data, np.uint8))

    def run(blob: np.ndarray) -> np.ndarray:
        # The readers set OpenCV to one thread. That setting is global, so it is put back.
        before = cv2.getNumThreads()
        try:
            if threads is not None:
                cv2.setNumThreads(threads)
            net.setInput(blob)
            return net.forward()
        finally:
            cv2.setNumThreads(before)

    return run


def _onnxruntime_backend(data: bytes, threads: int | None) -> Backend:
    import onnxruntime  # optional, and never needed

    options = onnxruntime.SessionOptions()
    if threads is not None:
        options.intra_op_num_threads = threads
    session = onnxruntime.InferenceSession(data, options, providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    return lambda blob: session.run(None, {name: blob})[0]


class LearnedDetector:
    """A network with its decoding: `fighters(picture)` and `stage(picture)` in canonical pixels.

    The last picture is remembered with its answer. One model that serves as both the fighter and the
    stage detector therefore runs once per picture.

    `detect` and `stage` keep to `min_score`. `fighters(picture, min_score=...)` can ask for less sure
    bodies too, down to `WEAKEST`, for a caller that knows where to trust them.
    """

    WEAKEST = 0.1

    def __init__(self, backend: Backend, meta: ModelMeta, *, min_score: float = 0.3, version: str = "learned"):
        self.backend, self.meta, self.min_score, self.version = backend, meta, min_score, version
        self._last: tuple[np.ndarray, np.ndarray, list[Detection]] | None = None  # picture, some pixels, answer

    @classmethod
    def from_onnx(
        cls,
        path: str | pathlib.Path,
        meta_path: str | pathlib.Path | None = None,
        *,
        runtime: Literal["opencv", "onnxruntime"] = "opencv",
        threads: int | None = None,
        min_score: float = 0.3,
    ) -> LearnedDetector:
        """`threads=None` keeps the thread setting of the process, which the readers put at one."""
        path = pathlib.Path(path)
        beside = [meta_path_of(path), path.with_name("model_meta.json")]
        chosen = pathlib.Path(meta_path) if meta_path else next((p for p in beside if p.is_file()), beside[0])
        meta = ModelMeta.from_dict(json.loads(chosen.read_text(encoding="utf-8")))
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if meta.onnx_sha256 not in (None, digest):
            raise ValueError(f"{chosen.name} describes another model than {path.name}")
        make = {"opencv": _opencv_backend, "onnxruntime": _onnxruntime_backend}[runtime]
        return cls(make(data, threads), meta, min_score=min_score, version=f"learned-{digest[:12]}")

    def detect(self, picture: np.ndarray, *, min_score: float | None = None) -> list[Detection]:
        least = self.min_score if min_score is None else min_score
        # The same array may hold another picture by now, if a caller reuses its buffer: compare some pixels.
        some = picture[::16, ::16]
        if self._last is None or self._last[0] is not picture or not np.array_equal(self._last[1], some):
            maps = self.backend(preprocess(picture, self.meta))
            self._last = picture, some.copy(), decode_maps(
                maps, self.meta, min_score=min(self.min_score, self.WEAKEST)
            )
        return [d for d in self._last[2] if d.score >= least]

    def fighters(self, picture: np.ndarray, *, min_score: float | None = None) -> list[MarkerDetection]:
        return body_markers(self.detect(picture, min_score=min_score))

    def stage(self, picture: np.ndarray) -> StageGeometry:
        return stage_from_ledges(self.detect(picture))


def body_markers(found: Iterable[Detection]) -> list[MarkerDetection]:
    return [
        MarkerDetection(d.x, d.y, FIGHTER_NAMES[d.name], "body", min(1.0, d.score), size=d.w, source=LEARNED_BODY)
        for d in found
        if d.name in FIGHTER_NAMES
    ]


def _best_ledges(found: Iterable[Detection]) -> dict[Side, Detection]:
    best: dict[Side, Detection] = {}
    for d in found:
        side = LEDGE_NAMES.get(d.name)
        if side and (side not in best or d.score > best[side].score):
            best[side] = d
    return best


def stage_from_ledges(
    found: Iterable[Detection], *, min_width: float = 300.0, max_slope: float = 0.08
) -> StageGeometry:
    """The stage between the best left and the best right ledge.

    With one ledge the width is not known, and nothing here can be relative to it: `unknown`.
    `HybridStageTracker` remembers the width, and then goes on with `stage_from_one_ledge`.
    """
    best = _best_ledges(found)
    if len(best) < 2:
        return StageGeometry.unknown("only one ledge detected" if best else "no ledge detected")
    left, right = best["left"], best["right"]
    width = right.x - left.x
    if width < min_width or abs(right.y - left.y) > max_slope * width:
        return StageGeometry.unknown("detected ledges do not fit together")
    confidence = round(min(1.0, left.score, right.score), 4)
    return StageGeometry(
        (left.x, left.y), (right.x, right.y), 0.5 * (left.y + right.y), width, confidence, "ok",
        why="both ledges detected",
    )  # fmt: skip


def stage_from_one_ledge(
    side: Side, ledge: Detection, width: float, *, extrapolated_s: float, confidence: float, why: str
) -> StageGeometry:
    """The stage from its only ledge in view, exactly where it was detected, and a width known from elsewhere.

    A place near this ledge hardly depends on the width: an error of 10% there moves a hanging fighter,
    some 0.03 stage widths away, by 0.003.
    """
    here = (ledge.x, ledge.y)
    there = (ledge.x + width if side == "left" else ledge.x - width, ledge.y)
    left, right = (here, there) if side == "left" else (there, here)
    return StageGeometry(
        left, right, ledge.y, width, round(min(1.0, confidence), 4), "ok",
        visible=(side == "left", side == "right"), extrapolated_s=round(extrapolated_s, 3), why=why,
    )  # fmt: skip


# ---------------------------------------------------------------------------- hybrid


@dataclass(slots=True)
class _Identity:
    """What is known about one player."""

    tag_t: float | None = None  # when a tag or bubble was last seen
    look: np.ndarray | None = None  # colours below the tag
    lessons: int = 0
    lean: float | None = None  # how much its own body fitted `left` better than `right`, on average


def box_iou(a: np.ndarray, size_a: float, b: np.ndarray, size_b: float) -> float:
    """Overlap of two bodies, each a box of the usual shape hanging from its point."""
    w = min(a[0] + size_a / 2, b[0] + size_b / 2) - max(a[0] - size_a / 2, b[0] - size_b / 2)
    h = min(a[1] + BODY_ASPECT * size_a, b[1] + BODY_ASPECT * size_b) - max(a[1], b[1])
    both = max(0.0, float(w)) * max(0.0, float(h))
    return both / (BODY_ASPECT * (size_a**2 + size_b**2) - both)


def body_colours(picture: np.ndarray, x: float, y: float, size: float) -> np.ndarray:
    """Colour histogram of the body below `(x, y)`, at a scale that takes the zoom out."""
    w, h = _Body.BOX
    step = size / w
    view = FighterTracker._view(picture, x - size / 2, y, step, (w, h))
    clear = FighterTracker._open_view(x - size / 2, y, step, (w, h))
    return _Body.histogram(_Body.codes(view), _Body._prior() * clear)


def likeness(a: np.ndarray, b: np.ndarray) -> float:
    """1 for equal colours, 0 for none in common."""
    return float(np.sqrt(a * b).sum())


def hangs_at_ledge(
    d: MarkerDetection,
    stage: StageGeometry,
    *,
    out: tuple[float, float] = (-0.02, 0.06),
    y: tuple[float, float] = (-0.06, 0.05),
) -> bool:
    """Is this body where a fighter hangs: just outside the corner, its tip about level with the deck?"""
    if stage.status != "ok":
        return False
    rel_x, rel_y = stage.relative(d.x, d.y)
    return out[0] <= (abs(rel_x) - 1.0) / 2.0 <= out[1] and y[0] <= rel_y <= y[1]


@dataclass(frozen=True, slots=True)
class NameOdds:
    """How much each cue says about where the two fighters are, as natural logarithms of odds per picture.

    Distances are in box widths. The numbers were read off DEV matches with known positions: how often a
    peak of some score is a fighter, how far a body strays from its predicted path, and how much better
    colours fit their owner. Colours of neighbouring pictures repeat each other, so they count for less
    than one picture alone would justify.
    """

    score_slope: float = 21.0
    score_even: float = 0.29  # a peak with this score is as often a fighter as not
    hang_bonus: float = 3.0  # hardly anything but a fighter looks like a body at a ledge
    port: float = 4.0  # a `P1` or `P2` above the body that the tag reader has not accepted yet
    colour: float = 50.0  # per unit of `_favours`, once it has lasted; neighbouring pictures mostly repeat
    colour_s: float = 0.3  # each other, so this is an average over such a time, and no sum
    apart: tuple[float, float] = (0.05, 0.2)  # own colours fit this much better: too alike to tell, and clearly different
    veto: float = -10.0  # colours this clear (times `colour`) hold a name back, however sure all the rest is
    fit: float = 8.0  # per unit of likeness to the nearer of the two looks, above `fit_even`
    fit_even: float = 0.67
    spread: tuple[float, float, float] = (0.15, 2.5, 2.5)  # least, growth per second unseen, most
    touch: float = 0.8  # two fighters closer than this may leave with
    exchange: float = -2.0  # each other's name: a hit changes any path
    steady: float = 1.0  # scenery that looks like a body stays in place too
    jump: float = -5.0  # a place that the path does not explain
    crowd: float = -2.0  # a second peak next to a fighter is mostly the same fighter again
    crowd_width: float = 1.2
    cover: float = -1.3  # one body for both, one in front of the other
    miss: tuple[float, float] = (-3.0, -0.5)  # in view, but no peak: the first picture, and each one after it
    vanish: float = -5.8  # KO, or off the screen
    appear: float = -3.9


@dataclass(slots=True)
class _Guesses:
    """What may be true: `n` joint guesses about both fighters, the most likely first.

    Positions are canonical pixels, and the second axis is the side: left, right.
    """

    logp: np.ndarray  # (n,)
    pos: np.ndarray  # (n, 2, 2)
    vel: np.ndarray  # (n, 2, 2), pixels per second
    size: np.ndarray  # (n, 2), box width
    seen_t: np.ndarray  # (n, 2)
    sighting: np.ndarray  # (n, 2): number of the last sighting, or -1 for a fighter who is nowhere in the picture
    at: np.ndarray  # (n, 2): the body of the present picture, or -1
    colour: np.ndarray  # (n,): the part of `logp` that comes from colours

    @classmethod
    def nothing(cls) -> _Guesses:
        return cls(
            np.zeros(1), np.zeros((1, 2, 2)), np.zeros((1, 2, 2)), np.full((1, 2), 100.0), np.zeros((1, 2)),
            np.full((1, 2), -1), np.full((1, 2), -1), np.zeros(1),
        )  # fmt: skip


class NameFilter:
    """Which body is which fighter, over time.

    A single picture seldom proves a name: colours alone are right in some nine of ten. But two bodies
    that move on smoothly keep their names, and what the colours say adds up along the way. So the filter
    carries every pair of tracks that is still plausible, and each new picture weighs them: how good the
    peaks are, whether they lie on the path, whose colours they show, and where a tag is. Whoever is not
    in a guess's picture may be hidden, or gone. After two bodies have touched, the guesses with exchanged
    names stay alive next to the others until something tells them apart.

    `push` returns the chance of each fighter to be at each body. Nothing is decided here for good.
    """

    def __init__(self, odds: NameOdds = NameOdds(), *, keep: int = 32):
        self.odds, self.keep = odds, keep
        self.guesses = _Guesses.nothing()
        self._t: float | None = None
        self._sightings = 0

    def push(
        self,
        t: float,
        places: np.ndarray,  # (m, 3): x, y, box width of each body, then of each tag
        body: np.ndarray,  # (2, bodies): is this a fighter at all, and is this side's tag above it?
        colour: np.ndarray,  # (2, bodies): do the colours fit this side better than the other?
        tags: Sequence[int | None],  # per side: its row in `places`, or None
        gone: Sequence[bool] = (False, False),  # per side: known to be off the screen
        *,
        motion: np.ndarray | None = None,
    ) -> np.ndarray:
        """The chances `(2, m)` after one more picture."""
        o = self.odds
        places = np.asarray(places, float).reshape(-1, 3)
        dt = 0.0 if self._t is None else t - self._t
        self._t = t
        self._predict(t, dt, motion)
        self._exchange()
        g = self.guesses
        m, n, bodies = len(places), len(g.logp), body.shape[1]
        fade = math.exp(-(dt or 1 / 15) / o.colour_s)
        colour = (1.0 - fade) * colour
        area = np.log(SCREEN[0] * SCREEN[1] / places[:, 2] ** 2)  # chance of a place, against anywhere in the picture
        near = np.full((2, n, m), -np.inf)  # how well each place lies on the path of each guess
        cost = np.full((2, n, m + 2), -np.inf)  # each body or tag, then hidden, then gone
        for k in (0, 1):
            away = g.sighting[:, k] < 0
            if not gone[k] and m:
                size = np.maximum(g.size[:, k, None], places[:, 2])
                r2 = ((places[None, :, :2] - g.pos[:, k, None]) ** 2).sum(-1) / size**2
                s2 = np.clip(o.spread[1] * (t - g.seen_t[:, k]), o.spread[0], o.spread[2])[:, None] ** 2
                on_path = area - o.steady - np.log(np.pi * s2) - 2.0 * np.log1p(r2 / s2)
                near[k] = np.where(away[:, None], o.appear, np.maximum(on_path, o.jump))
            if tags[k] is not None:
                cost[k][:, tags[k]] = near[k][:, tags[k]]
                continue
            cost[k][:, :bodies] = near[k][:, :bodies] + body[k] + colour[k]
            fresh = g.seen_t[:, k] >= t - 1.5 * dt
            outside = ((g.pos[:, k] < 0) | (g.pos[:, k] > SCREEN)).any(axis=1)
            hidden = np.where(outside, 0.0, np.where(fresh, *o.miss))
            cost[k][:, m] = np.where(away | gone[k], -np.inf, hidden)
            cost[k][:, m + 1] = np.where(away | gone[k], 0.0, o.vanish)
        total = (g.logp - (1.0 - fade) * g.colour)[:, None, None] + cost[0][:, :, None] + cost[1][:, None, :]
        total[:, :m, :m] += self._together(places, body, colour, area, tags)
        self._choose(t, dt, places, total, fade * g.colour, np.pad(colour, ((0, 0), (0, m + 2 - bodies))))
        chance = np.zeros((2, m))
        p = np.exp(self.guesses.logp)
        for k in (0, 1):
            here = self.guesses.at[:, k] >= 0
            np.add.at(chance[k], self.guesses.at[here, k], p[here])
        return chance

    def _predict(self, t: float, dt: float, motion: np.ndarray | None) -> None:
        g = self.guesses
        if motion is not None:
            g.pos = g.pos @ motion[:, :2].T + motion[:, 2]
            g.vel, g.size = float(motion[0, 0]) * g.vel, float(motion[0, 0]) * g.size
        # A body that is not seen has mostly just stopped: do not let it fly far.
        g.pos = g.pos + dt * g.vel * np.exp(-np.maximum(t - dt - g.seen_t, 0.0) / 0.1)[..., None]

    def _exchange(self) -> None:
        """Where the two touch, each guess is joined by the one with exchanged names."""
        o, g = self.odds, self.guesses
        close = np.linalg.norm(g.pos[:, 0] - g.pos[:, 1], axis=1) < o.touch * g.size.max(axis=1)
        close &= (g.sighting >= 0).all(axis=1)
        if not close.any():
            return
        swapped = {name: getattr(g, name)[close][:, ::-1] for name in ("pos", "vel", "size", "seen_t", "sighting", "at")}
        swapped |= {"logp": g.logp[close] + o.exchange, "colour": g.colour[close]}
        g.logp = np.where(close, g.logp + math.log1p(-math.exp(o.exchange)), g.logp)
        self.guesses = _Guesses(**{name: np.concatenate([getattr(g, name), more]) for name, more in swapped.items()})

    def _together(
        self, places: np.ndarray, body: np.ndarray, colour: np.ndarray, area: np.ndarray, tags: Sequence[int | None]
    ) -> np.ndarray:
        """What it says about two places that each has one of the fighters."""
        o, bodies = self.odds, body.shape[1]
        size = np.maximum(places[:, None, 2], places[None, :, 2]).clip(1.0)
        apart = np.linalg.norm(places[:, None, :2] - places[None, :, :2], axis=-1) / size
        extra = np.where(apart < o.crowd_width, o.crowd, 0.0)
        most = area - o.steady - math.log(math.pi * o.spread[0] ** 2)  # what a place right on the path would add
        for i in range(bodies):
            extra[i, i] = o.cover - most[i] - body[:, i].mean() - colour[:, i].sum()  # one peak proves one body, not two
        for k, tag in enumerate(tags):
            if tag is None or not bodies:
                continue
            under = int(apart[tag, :bodies].argmin())
            if apart[tag, under] < 0.6:  # the body of the tagged fighter
                extra[(tag, under) if k == 0 else (under, tag)] = o.cover - most[under] - body[1 - k, under] - colour[1 - k, under]
        return extra

    def _choose(self, t: float, dt: float, places: np.ndarray, total: np.ndarray, old: np.ndarray, new: np.ndarray) -> None:
        """The likeliest continuations. Those that end at the same two sightings are one guess."""
        g, m = self.guesses, len(places)
        flat = total.ravel()
        order = np.argsort(-flat, kind="stable")[: 8 * self.keep]
        order = order[flat[order] > flat[order[0]] - 16.0]
        parent, *chosen = np.unravel_index(order, total.shape)
        chosen = np.stack(chosen, axis=1)
        fresh = self._sightings + np.arange(m + 2)
        sighting = np.where(chosen < m, fresh[chosen], np.where(chosen == m, g.sighting[parent], -1))
        self._sightings += m
        merged: dict[tuple[int, int], int] = {}
        rows, weight = [], []
        for row, key in enumerate(map(tuple, sighting.tolist())):
            if key in merged:
                weight[merged[key]] = np.logaddexp(weight[merged[key]], flat[order[row]])
            else:
                merged[key] = len(rows)
                rows.append(row)
                weight.append(flat[order[row]])
        best = np.argsort(-np.array(weight), kind="stable")[: self.keep]
        rows, logp = np.array(rows)[best], np.array(weight)[best]
        logp = logp - logp.max()
        logp = logp - math.log(np.exp(logp).sum())
        parent, chosen = parent[rows], chosen[rows]
        pos, vel, size, seen_t = (a[parent].copy() for a in (g.pos, g.vel, g.size, g.seen_t))
        known = g.sighting[parent] >= 0
        for k in (0, 1):
            here = chosen[:, k] < m
            to = places[chosen[here, k]]
            moved = (to[:, :2] - pos[here, k]) / np.maximum(max(dt, 1e-3), t - seen_t[here, k])[:, None]
            vel[here, k] = np.where(known[here, k, None], vel[here, k] + 0.5 * moved, 0.0)
            size[here, k] = np.where(known[here, k], 0.5 * (size[here, k] + to[:, 2]), to[:, 2])
            pos[here, k], seen_t[here, k] = to[:, :2], t
        self.guesses = _Guesses(
            logp, pos, vel, size, seen_t, sighting[rows], np.where(chosen < m, chosen, -1),
            old[parent] + new[0, chosen[:, 0]] + new[1, chosen[:, 1]],
        )  # fmt: skip


class HybridFighterTracker:
    """`FighterTracker` for tags and bubbles, and a detector for bodies without one.

    It has the `push` of `FighterTracker`, so `observe_tracking` takes it as `fighter_tracker`. The
    detector runs only while a tag is missing.

    A `NameFilter` weighs which body is whose. A body is reported once its name is right with a chance of
    at least `min_sure`, and no sooner. `detect` should also give bodies with a low score, down to
    `min_score`: next to a known path they are mostly right, and the filter knows how little they prove.
    """

    def __init__(
        self,
        detect: Callable[[np.ndarray], list[MarkerDetection]],
        tags: FighterTracker | None = None,
        *,
        version: str = "learned",
        max_hidden_s: float = 15.0,
        min_score: float = 0.1,
        min_sure: float = 0.9,
        odds: NameOdds = NameOdds(),
        exclude_zones: Sequence[ExclusionZone] = (),
    ):
        self.detect = detect
        self.exclude_zones: tuple[ExclusionZone, ...] = tuple(exclude_zones)
        self.tags = tags or FighterTracker(follow_bodies=False, exclude_zones=self.exclude_zones)
        if self.tags.follow_bodies:
            raise ValueError("bodies are followed here: use FighterTracker(follow_bodies=False)")
        if self.exclude_zones and not self.tags.exclude_zones:
            self.tags.exclude_zones = self.exclude_zones
        self.version = f"{FIGHTER_VERSION}+{version}"
        self.max_hidden_s, self.min_score, self.min_sure, self.odds = max_hidden_s, min_score, min_sure, odds
        self._swapped = self.tags.swapped
        self._forget()

    def _forget(self) -> None:
        self._who: dict[Side, _Identity] = {side: _Identity() for side in SIDES}
        self.names = NameFilter(self.odds)
        self._ratio = 1.0  # box width of the detector over that of `_Body`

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
        """Advance by one distinct picture, like `FighterTracker.push`. `found` replaces the tag reader only."""
        stage = stage or StageGeometry.unknown()
        out = self.tags.push(t, picture, stage, motion=motion, width_px=width_px, found=found)
        if self.tags.swapped != self._swapped:
            # The HUD has shown that the names were the wrong way round. What was learned went with them.
            self._swapped = self.tags.swapped
            self._forget()
        if width_px:
            self._width = width_px * _Body.BOX[0] / _Body.UNIT
        seen = {side: out[side][0] for side in SIDES}
        for side in SIDES:
            if seen[side] is not None:
                self._who[side].tag_t = t
        hidden = [side for side in SIDES if seen[side] is None and self._who[side].tag_t is not None]
        bodies = (
            [
                d
                for d in self.detect(picture)
                if d.kind == "body"
                and d.size > 0
                and d.quality >= self.min_score
                and not (self.exclude_zones and point_in_zones(d.x, d.y, self.exclude_zones))
            ]
            if hidden
            else []
        )
        looks = [body_colours(picture, d.x, d.y, d.size) for d in bodies]
        tagged = {side: s for side, s in seen.items() if s is not None and not s.offscreen}
        boxes = {side: (s.x, s.y, 0.0) for side, s in tagged.items()}  # where to learn the colours
        for side, s in tagged.items():
            under = min(bodies, key=lambda d: math.dist((d.x, d.y), (s.x, s.y)), default=None)
            if under is not None and under.quality >= 0.3 and math.dist((under.x, under.y), (s.x, s.y)) < 0.3 * under.size:
                self._ratio += 0.1 * (float(np.clip(under.size / self._width, 0.4, 1.6)) - self._ratio)
                boxes[side] = (under.x, under.y, under.size)
        places = [(d.x, d.y, d.size) for d in bodies] + [(s.x, s.y, self._ratio * self._width) for s in tagged.values()]
        rows = {side: len(bodies) + k for k, side in enumerate(tagged)}
        body, colour = self._evidence(bodies, looks, stage)
        chance = self.names.push(
            t, np.array(places), body, colour, [rows.get(side) for side in SIDES],
            [seen[side] is not None and seen[side].offscreen for side in SIDES], motion=motion,
        )  # fmt: skip
        self._report_sure(t, hidden, bodies, looks, chance, colour, out, stage)
        self._learn(picture, out, {side: (x, y, size or self._ratio * self._width) for side, (x, y, size) in boxes.items()})
        return out

    # ---- cues

    _width = 900.0 * _Body.BOX[0] / _Body.UNIT  # a common body, until the stage has been seen

    def _evidence(self, bodies: list[MarkerDetection], looks: list[np.ndarray], stage: StageGeometry) -> tuple[np.ndarray, np.ndarray]:
        """What score, place, and colours say: is this a fighter, and does it fit one side better?"""
        o, body, colour = self.odds, np.zeros((2, len(bodies))), np.zeros((2, len(bodies)))
        ports = [m for m in self.tags.markers if m.source == PORT_TAG]
        # A look with many colours fits every body a little. What counts is the middle between the two fighters.
        leans = [who.lean for who in self._who.values() if who.lean is not None]
        centre = sum(leans) / 2 if len(leans) == 2 else 0.0
        differ = leans[0] - leans[1] if len(leans) == 2 else 0.0
        weight = o.colour * float(np.interp(differ, o.apart, (0.0, 1.0)))
        for i, (d, look) in enumerate(zip(bodies, looks)):
            body[:, i] = o.score_slope * (min(d.quality, 0.5) - o.score_even) + o.hang_bonus * hangs_at_ledge(d, stage)
            fits = [likeness(who.look, look) for who in self._who.values() if who.look is not None]
            if fits:
                body[:, i] += o.fit * (max(fits) - o.fit_even)
            for k, side in enumerate(SIDES):
                favour = self._favours(side, look)
                favour = 0.0 if favour is None else favour - (centre if side == "left" else -centre)
                colour[k, i] = weight * favour - 3.0 * (d.side not in (None, side))
                if any(m.side == side and math.dist((m.x, m.y), (d.x, d.y)) < 0.35 * d.size for m in ports):
                    body[k, i] += o.port
        return body, colour

    def _favours(self, side: Side, look: np.ndarray) -> float | None:
        """How much better these colours fit this player than the other one."""
        mine, theirs = self._who[side].look, self._who[_OTHER[side]].look
        return None if mine is None or theirs is None else likeness(mine, look) - likeness(theirs, look)

    def _learn(self, picture: np.ndarray, out: dict, tagged: Mapping[Side, tuple[float, float, float]]) -> None:
        """Colours are learned under readable tags only, so that a wrong track cannot teach itself."""
        best = self.names.guesses
        for k, side in enumerate(SIDES):
            if side not in tagged or out[side][1].get("label", 0.0) < self.tags.min_label:
                continue
            (x, y, size), me = tagged[side], self._who[side]
            if best.sighting[0, 1 - k] >= 0 and box_iou((x, y), size, best.pos[0, 1 - k], best.size[0, 1 - k]) > 0.05:
                continue
            fresh = body_colours(picture, x, y, size)
            left, right = (self._who[s].look for s in SIDES)
            if left is not None and right is not None:
                lean = likeness(left, fresh) - likeness(right, fresh)
                me.lean = lean if me.lean is None else me.lean + 0.05 * (lean - me.lean)
            me.lessons += 1
            me.look = fresh if me.look is None else me.look + max(0.08, 1.0 / me.lessons) * (fresh - me.look)

    # ---- answers

    def _report_sure(
        self,
        t: float,
        hidden: list[Side],
        bodies: list[MarkerDetection],
        looks: list[np.ndarray],
        chance: np.ndarray,
        colour: np.ndarray,
        out: dict[Side, tuple[FighterObservation | None, dict[str, Any]]],
        stage: StageGeometry,
    ) -> None:
        chance = chance[:, : len(bodies)]
        for side in hidden:
            k = SIDES.index(side)
            if not bodies or chance[k].sum() < 0.5:
                out[side][1].setdefault("why", "tag hidden, no body found for it")
                continue
            i = int(chance[k].argmax())
            if self.tags.hud_disagrees:
                out[side][1]["why"] = "the colours of the HUD speak against the names"
                continue
            if t - self._who[side].tag_t > self.max_hidden_s:
                out[side][1]["why"] = "tag hidden for too long"
            elif colour[k, i] < self.odds.veto:
                out[side][1]["why"] = "the body in view has the colours of the other fighter"
            elif chance[k, i] >= self.min_sure and chance[1 - k, i] < chance[k, i]:
                self._report(t, side, bodies[i], looks[i], stage, out, float(chance[k, i]))
            elif chance[1 - k, i] >= chance[k, i] and chance[k, i] >= self.min_sure:
                out[side][1]["why"] = "covered by the other fighter"
            else:
                out[side][1]["why"] = "body in view, but nothing says yet which is which"

    def _report(
        self,
        t: float,
        side: Side,
        d: MarkerDetection,
        look: np.ndarray,
        stage: StageGeometry,
        out: dict[Side, tuple[FighterObservation | None, dict[str, Any]]],
        sure: float,
    ) -> None:
        me, best = self._who[side], self.names.guesses
        rel_x = rel_y = None
        near: Side | None = None
        if stage.status == "ok":
            rel_x, rel_y = stage.relative(d.x, d.y)
            near = near_ledge(rel_x, rel_y)
        meta = {
            "segment": out[side][1].get("segment", 0),
            "kind": "body",
            "source": LEARNED_BODY,
            "unseen_tag_s": round(t - me.tag_t, 3),
            "box_width": round(d.size, 1),
            "name_chance": round(sure, 3),
        }
        if me.look is not None:
            meta["likeness"] = round(likeness(me.look, look), 3)
        vx, vy = (float(v) for v in best.vel[0, SIDES.index(side)])
        # The score of the network. It is no calibrated chance of being right.
        seen = FighterObservation(side, d.x, d.y, vx, vy, False, near, rel_x, rel_y, round(d.quality, 4))
        out[side] = (seen, meta)
        self.tags.note_body(t, side, d.x, d.y, d.size * _Body.UNIT / _Body.BOX[0])


class BodyRuler:
    """Tells the zoom from how large the bodies are drawn, also with no ledge in the picture.

    The detector learned boxes of one fixed size in the world, whoever the fighter is: a body is some
    0.08 stage widths wide. Each picture with both ledges corrects that for the detector at hand. One
    body tells the stage width to some 6%, and that error does not grow with time.
    """

    SHARE = (0.0815, 0.112)  # width and height of a body box, in stage widths, for a stage as wide as `MIDDLE`
    MIDDLE = 1250.0
    SHRINK = 0.93  # like most detectors, it draws small bodies a little too large, and large ones too small
    WEIGHT = 20  # `SHARE` counts like this many pictures
    PULL = 0.3  # share of a difference to the carried width that one picture corrects

    def __init__(self) -> None:
        self._middle = np.log(self.SHARE) + math.log(self.MIDDLE)  # logarithms of the box for a stage as wide as `MIDDLE`
        self._lessons = self.WEIGHT

    @staticmethod
    def _size(bodies: Sequence[Detection]) -> np.ndarray:
        return np.log([(d.w, d.h) for d in bodies]).mean(axis=0)

    def learn(self, bodies: Sequence[Detection], width: float) -> None:
        if bodies:
            self._lessons += 1
            middle = self._size(bodies) - self.SHRINK * math.log(width / self.MIDDLE)
            self._middle = self._middle + (middle - self._middle) / self._lessons

    def stage_width(self, bodies: Sequence[Detection]) -> float | None:
        if not bodies:
            return None
        return self.MIDDLE * math.exp(float((self._size(bodies) - self._middle).mean()) / self.SHRINK)


@dataclass(slots=True)
class _Anchor:
    """The ledge that was seen last, carried along with the camera."""

    side: Side
    at: np.ndarray  # canonical pixels, mostly outside the picture
    seen_t: float


class HybridStageTracker:
    """`StageLedgeTracker`, and detected ledges where it has no answer. For `observe_tracking`.

    `detect` gives the `Detection`s of a picture, or a finished `StageGeometry`.

    At close zoom, as at most ledge hangs, the other ledge is out of view. The stage width is therefore
    remembered from the last picture with both ledges, zoomed along with the camera, and held to what
    the size of the bodies says (`BodyRuler`). One detected ledge of at least `min_single` then gives the
    stage, with the hidden ledge `visible` false and `extrapolated_s` since both were last seen. If
    nothing has told the width for `carry_s`, or ever, a `usual_width` takes its place, at a much lower
    confidence. It is wider than most full views, for the camera is closer when a ledge is out of view.

    In a scramble at mid-stage both ledges are out of view. Then the ledge seen last is carried along with
    what moves near the deck, for at most `max_blind_s`, and `visible` is false for both. A cut or a
    picture without texture ends that. Such a stage says where on it a fighter is to some 0.03 stage
    widths. That is too coarse for a hang, which `LedgeDepartureDetector` knows.

    The classical tracker counts only while the detector and the bodies do not contradict it.
    """

    WIDTHS = (300.0, 2800.0)

    def __init__(
        self,
        detect: Callable[[np.ndarray], StageGeometry | Iterable[Detection]],
        deck: StageLedgeTracker | None = None,
        *,
        version: str = "learned",
        min_single: float = 0.35,
        carry_s: float = 15.0,
        usual_width: float = 1100.0,
        settle_s: float = 1.0,
        max_blind_s: float = 2.0,
    ):
        self.detect = detect
        self.deck = deck or StageLedgeTracker()
        self.version = f"{STAGE_VERSION}+{version}"
        self.min_single, self.carry_s = min_single, carry_s
        self.usual_width, self.settle_s = usual_width, settle_s
        self.max_blind_s = max_blind_s
        self.ruler = BodyRuler()
        self._width: float | None = None
        self._carried: float | None = None  # stage width in the present picture
        self._sized_t: float | None = None  # when both ledges or a body last told it
        self._told_t: float | None = None  # when a body last told it
        self._full_t: float | None = None  # when both ledges were last seen
        self._start_t: float | None = None
        self._anchor: _Anchor | None = None

    def push(self, t: float, picture: np.ndarray) -> StageGeometry:
        self._start_t = t if self._start_t is None else self._start_t
        deck = self.deck.push(t, picture)
        answer = self.detect(picture)
        finished = answer if isinstance(answer, StageGeometry) else None
        seen = [] if finished else list(answer)
        bodies = [d for d in seen if d.name in FIGHTER_NAMES and d.score >= 0.3 and min(d.w, d.h) > 0]
        self._follow_camera(t, bodies)
        self._width = self.deck.width_px
        if deck.status == "ok" and not self._contradicted(t, deck, seen):
            self._remember(t - deck.extrapolated_s, deck.stage_width_px, 1.0)
            self._hold(t, deck)
            return deck
        found = finished or stage_from_ledges(seen)
        if found.status == "ok":
            self._remember(t, found.stage_width_px, 0.5)
            self.ruler.learn(bodies, found.stage_width_px)
        else:
            why = f"{deck.why}; {found.why}"
            found = self._single(t, seen) or self._blind(t)
            if found is None:
                return StageGeometry.unknown(why)
        self._hold(t, found)
        self._width = found.stage_width_px
        return found

    def _contradicted(self, t: float, deck: StageGeometry, seen: Sequence[Detection]) -> bool:
        """The classical tracker takes any long edge for the deck. Ledges elsewhere, or bodies of another size, say no."""
        if self._told_t is not None and t - self._told_t <= self.settle_s:
            if abs(math.log(deck.stage_width_px / self._carried)) > 0.25:
                return True
        ledges = {side: d for side, d in _best_ledges(seen).items() if d.score >= self.min_single}
        places = {"left": deck.left_ledge, "right": deck.right_ledge}
        return any(math.dist((d.x, d.y), places[side]) > 0.06 * deck.stage_width_px for side, d in ledges.items())

    # ---- what the camera did

    def _follow_camera(self, t: float, bodies: Sequence[Detection]) -> None:
        """Carry the width and the ledge seen last into this picture."""
        flow = getattr(self.deck, "flow", None)
        if flow is not None:
            zoom = flow.scale or 1.0
        else:
            zoom = 1.0 if self.motion is None else float(self.motion[0, 0])
        told = self.ruler.stage_width(bodies)
        before = self._carried
        if before is not None:
            width = before * zoom
            if told is not None:
                width *= (told / width) ** self.ruler.PULL
            self._carried = float(np.clip(width, *self.WIDTHS))
        elif told is not None:
            self._carried = float(np.clip(told, *self.WIDTHS))
        if told is not None:
            self._sized_t = self._told_t = t
        if self._anchor is None:
            return
        shift = None
        if before is not None and flow is not None and flow.tracks is not None and not self.deck.cut:
            zoom = self._carried / before
            shift = self._shift(*flow.tracks, zoom, bodies)
        if shift is None:
            self._anchor = None
        else:
            self._anchor.at = zoom * self._anchor.at + shift

    def _shift(self, a: np.ndarray, b: np.ndarray, zoom: float, bodies: Sequence[Detection], least: int = 6) -> np.ndarray | None:
        """How the stage moved besides the zoom: the middle of what moved near the deck, fighters left out."""
        free = np.ones(len(a), bool)
        for d in bodies:
            free &= (np.abs(a[:, 0] - d.x) > 0.6 * d.w) | (a[:, 1] < d.y - 10) | (a[:, 1] > d.y + d.h)
        below = (a[:, 1] - self._anchor.at[1]) / self._carried
        near = free & (below > -0.06) & (below < 0.2)
        # Behind the deck the scenery moves a little less, but still nearly alike.
        for chosen in (near, free):
            if chosen.sum() >= least:
                return np.median(b[chosen] - zoom * a[chosen], axis=0)
        return None

    # ---- what is remembered

    def _remember(self, seen_t: float, width: float, rate: float) -> None:
        """Both ledges were seen: smooth over the jitter of the detector, but not over a jump."""
        before, width = self._carried, float(np.clip(width, *self.WIDTHS))
        jump = before is None or abs(width / before - 1.0) > 0.15
        self._carried = width if jump else before + rate * (width - before)
        self._full_t = seen_t
        self._sized_t = max(seen_t, self._sized_t or seen_t)

    def _hold(self, t: float, stage: StageGeometry) -> None:
        """Of two ledges in view, the one that is nearer to the middle of the picture goes last."""
        places = {side: at for side, at, seen in zip(SIDES, (stage.left_ledge, stage.right_ledge), stage.visible) if seen}
        if places:
            side = min(places, key=lambda s: abs(places[s][0] - SCREEN[0] / 2))
            self._anchor = _Anchor(side, np.array(places[side], float), t)

    def _known(self, t: float) -> bool:
        return self._sized_t is not None and t - self._sized_t <= self.carry_s

    def _single(self, t: float, answer: Iterable[Detection]) -> StageGeometry | None:
        best = _best_ledges(answer)
        if len(best) != 1:
            return None
        ((side, ledge),) = best.items()
        if ledge.score < self.min_single:
            return None
        away = t - (self._start_t if self._full_t is None else self._full_t)
        known = self._known(t)
        width = self._carried if known else self.usual_width
        if not known or away > self.settle_s:
            # The other ledge is not in the picture, so the stage reaches at least to its border.
            width = max(width, SCREEN[0] - ledge.x if side == "left" else ledge.x)
        width = float(np.clip(width, *self.WIDTHS))
        if known:
            self._carried = width
        return stage_from_one_ledge(
            side, ledge, width, extrapolated_s=away,
            confidence=ledge.score * (0.8 * math.exp(-(t - self._sized_t) / 10.0) if known else 0.15),
            why=f"single ledge + {'carried' if known else 'usual'} width",
        )  # fmt: skip

    def _blind(self, t: float) -> StageGeometry | None:
        """No ledge in view: the stage where the camera has carried it, for a short while."""
        anchor = self._anchor
        if anchor is None or not self._known(t) or t - anchor.seen_t > self.max_blind_s:
            return None
        (x, y), width = (float(v) for v in anchor.at), self._carried
        left, right = ((x, y), (x + width, y)) if anchor.side == "left" else ((x - width, y), (x, y))
        away = t - anchor.seen_t
        return StageGeometry(
            left, right, y, width, round(0.5 * math.exp(-away / 2.5), 4), "ok",
            visible=(False, False), extrapolated_s=round(away, 3), why="flow-carried stage",
        )  # fmt: skip

    @property
    def motion(self) -> np.ndarray | None:
        return self.deck.motion

    @property
    def width_px(self) -> float | None:
        return self._width


class HybridTrackingReader:
    """The three rows of `observe_tracking` per frame, with learned help for what it cannot see.

    Give a detector for `fighters`, for `stage`, or both; one model with all classes can be both.
    Reading a new video needs a new reader.
    """

    def __init__(
        self,
        geometry: ScreenGeometry,
        *,
        fighters: LearnedDetector | None = None,
        stage: LearnedDetector | None = None,
        **options: Any,
    ):
        if fighters is None and stage is None:
            raise ValueError("give at least one detector")
        if fighters and not set(fighters.meta.classes) & set(FIGHTER_NAMES):
            raise ValueError("the fighter model has no fighter class")
        if stage and len({LEDGE_NAMES[c] for c in stage.meta.classes if c in LEDGE_NAMES}) < 2:
            raise ValueError("the stage model has not both ledge classes")
        self.geometry = geometry
        self.fighter_tracker = None
        if fighters:
            weak = partial(fighters.fighters, min_score=min(fighters.min_score, fighters.WEAKEST))
            self.fighter_tracker = HybridFighterTracker(weak, version=fighters.version, **options)
        self.stage_tracker = HybridStageTracker(stage.detect, version=stage.version) if stage else None

    def observe(
        self, frames: Iterable[tuple[int, float, np.ndarray]], *, source_id: str | None = None
    ) -> Iterator[Observation]:
        return observe_tracking(
            frames,
            self.geometry,
            source_id=source_id,
            stage_tracker=self.stage_tracker,
            fighter_tracker=self.fighter_tracker,
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Track fighters and ledges with learned help. Writes JSONL rows.")
    parser.add_argument("video")
    parser.add_argument("--fighters", help="ONNX model with a fighter class")
    parser.add_argument("--stage", help="ONNX model with both ledge classes")
    parser.add_argument("--out", required=True, help="rows for smash_vl.m3.eval_m3")
    parser.add_argument("--crop", help="gameplay box 'x,y,w,h'")
    parser.add_argument("--corners", help="four-corner file of a filmed screen")
    parser.add_argument("--source-id", help="name of the video in the rows, as in the truth")
    parser.add_argument("--min-score", type=float, default=0.3, help="of a ledge; weaker bodies are weighed, not cut off")
    parser.add_argument("--threads", type=int, default=4, help="for the network only")
    parser.add_argument("--runtime", choices=("opencv", "onnxruntime"), default="opencv")
    args = parser.parse_args(argv)
    if args.crop and args.corners:
        parser.error("give at most one of --crop and --corners")
    if not (args.fighters or args.stage):
        parser.error("give --fighters, --stage, or both")
    geometry = ScreenGeometry.full()
    if args.crop:
        geometry = ScreenGeometry.from_crop(args.crop)
    elif args.corners:
        geometry = ScreenGeometry.from_corners_file(args.corners)
    options = {"runtime": args.runtime, "threads": args.threads, "min_score": args.min_score}
    models = {
        name: LearnedDetector.from_onnx(path, **options)
        for name, path in (("fighters", args.fighters), ("stage", args.stage))
        if path
    }
    reader = HybridTrackingReader(geometry, **models)
    write_jsonl(args.out, reader.observe(iter_frames(args.video), source_id=args.source_id))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
