"""Fighters and ledges from a learned detector, joined with the name tags of `tracking`.

    python -m smash_vl.readers.learned_tracking game.mp4 --fighters fighters.onnx --out rows.jsonl

The network (`smash_vl.m3.train_detector`) says where a body is, never whose it is. So:

- a readable tag always wins, and is the only thing that gives a fighter a name;
- when the tag goes, as at close zoom, the detected body that continues the track keeps the name;
- when one fighter is known to be elsewhere, a body that hangs from a ledge is the other one;
- when two bodies have touched, position proves nothing any more. Colours learned under the tags
  must then confirm who is who, and until they do both are `unknown`. In a mirror match with the
  same costume they never do, and the next tag decides.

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
from collections import deque
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Any, Callable, Iterable, Iterator, Literal, Mapping, Sequence

import cv2
import numpy as np

from smash_vl.geometry import ScreenGeometry, iter_frames
from smash_vl.readers.tracking import (
    FIGHTER_VERSION,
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
    assign_pair,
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
    """What is known about one player's body. Positions are canonical pixels, camera motion removed."""

    pos: np.ndarray | None = None  # tip above the head; None: lost
    vel: np.ndarray = field(default_factory=lambda: np.zeros(2))  # pixels per second
    size: float = 112.5  # box width
    seen_t: float | None = None
    tag_t: float | None = None
    look: np.ndarray | None = None  # colours below the tag
    lessons: int = 0
    pending: list[np.ndarray] = field(default_factory=list)  # sightings of a lost body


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


class HybridFighterTracker:
    """`FighterTracker` for tags and bubbles, and a detector for bodies without one.

    It has the `push` of `FighterTracker`, so `observe_tracking` takes it as `fighter_tracker`. The
    detector runs only while a tag is missing.

    `detect` may also give bodies below `min_score`. They count only where a fighter hangs from a ledge,
    and from `min_ledge_score` on.

    `margin` is how much better the colours must fit one way round than the other before they
    decide who is who. It has not been tuned on real footage yet.
    """

    def __init__(
        self,
        detect: Callable[[np.ndarray], list[MarkerDetection]],
        tags: FighterTracker | None = None,
        *,
        version: str = "learned",
        need: int = 3,
        gate: tuple[float, float] = (0.7, 1.6),  # box widths: seen in the last picture, and about to be lost
        lost_s: float = 0.4,
        max_hidden_s: float = 15.0,
        touching: float = 1.0,  # box widths
        margin: float = 0.15,
        min_score: float = 0.3,
        min_ledge_score: float = 0.1,
        apart: float = 0.5,  # box widths from the other fighter, for a body named by elimination
    ):
        self.detect = detect
        self.tags = tags or FighterTracker(follow_bodies=False)
        if self.tags.follow_bodies:
            raise ValueError("bodies are followed here: use FighterTracker(follow_bodies=False)")
        self.version = f"{FIGHTER_VERSION}+{version}"
        self.need, self.gate, self.lost_s, self.max_hidden_s = need, gate, lost_s, max_hidden_s
        self.touching, self.margin = touching, margin
        self.min_score, self.min_ledge_score, self.apart = min_score, min_ledge_score, apart
        self._who: dict[Side, _Identity] = {side: _Identity() for side in SIDES}
        self._doubt = False  # the two have touched since they were last told apart
        self._evidence: deque[float] = deque(maxlen=need)
        self._last_t: float | None = None
        self._swapped = self.tags.swapped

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
            self._who = {side: _Identity() for side in SIDES}
            self._doubt = False
            self._evidence.clear()
        dt = 0.0 if self._last_t is None else t - self._last_t
        self._last_t = t
        for who in self._who.values():
            self._predict(who, t, dt, motion)
        tagged = [side for side in SIDES if out[side][0] is not None and not out[side][0].offscreen]
        self._see_tags(t, dt, out, tagged, width_px)
        hidden = [side for side in SIDES if out[side][0] is None and self._who[side].tag_t is not None]
        if hidden:
            bodies = self._unclaimed(self._credible(self.detect(picture), stage), tagged)
            looks = [body_colours(picture, d.x, d.y, d.size) for d in bodies]
            self._follow(t, dt, hidden, bodies, looks, out, stage)
            self._eliminate(t, hidden, bodies, looks, out, stage)
        self._learn(picture, out, tagged)
        return out

    # ---- state

    def _predict(self, who: _Identity, t: float, dt: float, motion: np.ndarray | None) -> None:
        if motion is not None:
            scale = float(motion[0, 0])
            who.pending = [motion[:, :2] @ p + motion[:, 2] for p in who.pending]
            who.vel, who.size = scale * who.vel, scale * who.size
            if who.pos is not None:
                who.pos = motion[:, :2] @ who.pos + motion[:, 2]
        if who.pos is None:
            return
        if t - who.seen_t > self.lost_s:
            who.pos = None
        else:  # A body that is not seen has mostly just stopped: do not let it fly far.
            who.pos = who.pos + dt * who.vel * math.exp(-(t - dt - who.seen_t) / 0.1)

    def _see_tags(self, t: float, dt: float, out: dict, tagged: list[Side], width_px: float | None) -> None:
        for side in SIDES:
            seen, me, other = out[side][0], self._who[side], self._who[_OTHER[side]]
            if seen is None:
                continue
            if seen.offscreen:
                me.pos, me.tag_t, self._doubt = None, t, False
                continue
            tip = np.array([seen.x, seen.y])
            back = me.tag_t is not None and t - me.tag_t > 1.5 * dt  # it was hidden until now
            if self._doubt and back and other.pos is not None and out[_OTHER[side]][0] is None:
                # The names came out of the contact the wrong way round, and this tag says so.
                if me.pos is None or math.dist(me.pos, tip) > math.dist(other.pos, tip):
                    self._swap_places()
        for side in tagged:
            me, seen = self._who[side], out[side][0]
            tip = np.array([seen.x, seen.y])
            if me.pos is not None and me.seen_t < t and dt > 0:
                me.vel = me.vel + 0.4 * (tip - me.pos) / dt
            else:
                me.vel = np.zeros(2)
            if width_px:
                me.size = width_px * _Body.BOX[0] / _Body.UNIT
            me.pos, me.seen_t, me.tag_t = tip, t, t
            me.pending.clear()
        if len(tagged) == 2:
            self._doubt = False
        elif tagged and self._doubt and not self._close():
            self._doubt = False  # One name is certain, and the other body is somewhere else.
        if not self._doubt:
            self._evidence.clear()

    def _swap_places(self) -> None:
        """Each name takes the other's body. What belongs to the name, its colours and tag, stays."""
        a, b = (self._who[side] for side in SIDES)
        for name in ("pos", "vel", "size", "seen_t"):
            mine, theirs = getattr(a, name), getattr(b, name)
            setattr(a, name, theirs)
            setattr(b, name, mine)

    def _close(self) -> bool:
        a, b = (self._who[side] for side in SIDES)
        if a.pos is None or b.pos is None:
            return False
        return math.dist(a.pos, b.pos) < self.touching * max(a.size, b.size)

    def _credible(self, bodies: Iterable[MarkerDetection], stage: StageGeometry) -> list[MarkerDetection]:
        """Bodies with a good score, and those with a lower one that hang from a ledge.

        A hanging fighter is half hidden by the stage and in a pose of its own, so the network is less
        sure there. Little else looks like a body at just that place.
        """
        return [
            d for d in bodies
            if d.quality >= self.min_score or (d.quality >= self.min_ledge_score and hangs_at_ledge(d, stage))
        ]  # fmt: skip

    def _unclaimed(self, bodies: Sequence[MarkerDetection], tagged: list[Side]) -> list[MarkerDetection]:
        """Bodies that are not simply the one under a visible tag."""
        bodies = [d for d in bodies if d.kind == "body" and d.size > 0]
        for side in tagged:
            tip = self._who[side].pos
            near = min(bodies, key=lambda d: math.dist((d.x, d.y), tip), default=None)
            if near is not None and math.dist((near.x, near.y), tip) < 0.6 * near.size:
                bodies.remove(near)
        return bodies

    def _learn(self, picture: np.ndarray, out: dict, tagged: list[Side]) -> None:
        """Colours are learned under readable tags only, so that a wrong track cannot teach itself."""
        a, b = (self._who[side] for side in SIDES)
        if a.pos is not None and b.pos is not None and box_iou(a.pos, a.size, b.pos, b.size) > 0.05:
            return
        for side in tagged:
            me = self._who[side]
            if out[side][1].get("label", 0.0) < self.tags.min_label:
                continue
            fresh = body_colours(picture, me.pos[0], me.pos[1], me.size)
            me.lessons += 1
            rate = max(0.08, 1.0 / me.lessons)
            me.look = fresh if me.look is None else me.look + rate * (fresh - me.look)

    # ---- bodies without a tag

    def _favours(self, side: Side, look: np.ndarray) -> float | None:
        """How much better these colours fit this player than the other one."""
        mine, theirs = self._who[side].look, self._who[_OTHER[side]].look
        return None if mine is None or theirs is None else likeness(mine, look) - likeness(theirs, look)

    def _follow(
        self,
        t: float,
        dt: float,
        hidden: list[Side],
        bodies: list[MarkerDetection],
        looks: list[np.ndarray],
        out: dict[Side, tuple[FighterObservation | None, dict[str, Any]]],
        stage: StageGeometry,
    ) -> None:
        followed = [side for side in hidden if self._who[side].pos is not None]
        self._doubt = self._doubt or self._close()
        costs = np.full((2, len(bodies)), math.inf)
        for row, side in enumerate(SIDES):
            if side in followed:
                for column, (d, look) in enumerate(zip(bodies, looks)):
                    costs[row, column] = self._cost(t, side, d, look)
        chosen = dict(zip(SIDES, assign_pair(costs, skip=4.0)))
        # Not measured in this picture, whatever the reason.
        for side in hidden:
            if chosen[side] is None:
                out[side][1].setdefault("why", "tag hidden, no body found for it")
        taken = {side: column for side, column in chosen.items() if column is not None}
        for side, column in taken.items():
            me, d = self._who[side], bodies[column]
            at = np.array([d.x, d.y])
            if dt > 0:
                me.vel = me.vel + 0.5 * (at - me.pos) / max(dt, t - me.seen_t)
            me.pos, me.seen_t = at, t
            me.size += 0.5 * (d.size - me.size)
        sure = {side: True for side in taken}
        if self._doubt and taken:
            sure = self._settle(taken, looks)
        for side, column in taken.items():
            if not sure[side]:
                out[side][1]["why"] = "two bodies touched, and nothing says yet which is which"
                continue
            self._report(t, side, bodies[column], looks[column], stage, out)
        self._find_lost(t, [s for s in hidden if s not in followed], bodies, looks, set(taken.values()), stage, out)

    def _cost(self, t: float, side: Side, d: MarkerDetection, look: np.ndarray) -> float:
        me = self._who[side]
        if t - me.tag_t > self.max_hidden_s or not 0.4 < d.size / me.size < 2.5:
            return math.inf
        size = max(d.size, me.size)
        away = math.dist((d.x, d.y), me.pos) / size
        gate = float(np.interp(t - me.seen_t, [0.05, self.lost_s], self.gate))
        if away > gate:
            return math.inf
        cost = 2.0 * away / gate + 0.5 * (1.0 - box_iou(np.array([d.x, d.y]), d.size, me.pos, me.size))
        cost += 0.5 * (1.0 - d.quality) + 0.5 * (d.side not in (None, side))
        favour = self._favours(side, look)
        if favour is not None:
            # While the two touch, colours count for more than places.
            cost -= float(np.clip(favour / self.margin, -1.0, 1.0)) * (1.0 if self._doubt else 0.2)
        return cost

    def _settle(self, taken: dict[Side, int], looks: list[np.ndarray]) -> dict[Side, bool]:
        """After a contact: which names do the colours confirm? Swaps the two tracks if they say so."""
        favours = {side: self._favours(side, looks[column]) for side, column in taken.items()}
        if any(f is None for f in favours.values()):
            return dict.fromkeys(taken, False)
        if len(taken) == 2 and not self._close():
            self._evidence.append(sum(favours.values()))
            mean = sum(self._evidence) / len(self._evidence)
            if len(self._evidence) == self.need and abs(mean) >= self.margin:
                if mean < 0:
                    self._swap_places()
                    taken["left"], taken["right"] = taken["right"], taken["left"]
                self._doubt = False
                self._evidence.clear()
                return dict.fromkeys(taken, True)
        return {side: f >= 0.5 * self.margin for side, f in favours.items()}

    def _find_lost(
        self,
        t: float,
        lost: list[Side],
        bodies: list[MarkerDetection],
        looks: list[np.ndarray],
        used: set[int],
        stage: StageGeometry,
        out: dict[Side, tuple[FighterObservation | None, dict[str, Any]]],
    ) -> None:
        """Pick a lost fighter up again by its colours alone, once they have fitted `need` times in a row."""
        for side in lost:
            me = self._who[side]
            best: tuple[float, int] | None = None
            if t - me.tag_t <= self.max_hidden_s:
                for column, look in enumerate(looks):
                    favour = None if column in used else self._favours(side, look)
                    if favour is not None and favour >= 0.5 * self.margin and (best is None or favour > best[0]):
                        best = favour, column
            if best is None:
                me.pending.clear()
                continue
            d = bodies[best[1]]
            at = np.array([d.x, d.y])
            if me.pending and math.dist(me.pending[-1], at) > self.gate[0] * d.size:
                me.pending.clear()
            me.pending.append(at)
            out[side][1]["why"] = "body found again, not steady yet"
            if len(me.pending) >= self.need:
                me.pos, me.vel, me.size, me.seen_t = at, np.zeros(2), d.size, t
                me.pending.clear()
                self._report(t, side, d, looks[best[1]], stage, out)

    def _eliminate(
        self,
        t: float,
        hidden: list[Side],
        bodies: list[MarkerDetection],
        looks: list[np.ndarray],
        out: dict[Side, tuple[FighterObservation | None, dict[str, Any]]],
        stage: StageGeometry,
    ) -> None:
        """There are only two fighters: with one accounted for, a body that hangs from a ledge is the other."""
        missing = [side for side in SIDES if out[side][0] is None]
        if len(missing) != 1 or missing[0] not in hidden:
            return
        side = missing[0]
        me, other = self._who[side], out[_OTHER[side]][0]
        if t - me.tag_t > self.max_hidden_s or other.offscreen:
            return
        best: tuple[float, int] | None = None
        for column, (d, look) in enumerate(zip(bodies, looks)):
            if not hangs_at_ledge(d, stage) or math.dist((d.x, d.y), (other.x, other.y)) < self.apart * d.size:
                continue
            favour = self._favours(side, look)
            if (favour is None or favour > -self.margin) and (best is None or d.quality > best[0]):
                best = d.quality, column
        if best is not None:
            d = bodies[best[1]]
            me.pos, me.vel, me.size, me.seen_t = np.array([d.x, d.y]), np.zeros(2), d.size, t
            me.pending.clear()
            self._report(t, side, d, looks[best[1]], stage, out)

    def _report(
        self,
        t: float,
        side: Side,
        d: MarkerDetection,
        look: np.ndarray,
        stage: StageGeometry,
        out: dict[Side, tuple[FighterObservation | None, dict[str, Any]]],
    ) -> None:
        me = self._who[side]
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
        }
        if me.look is not None:
            meta["likeness"] = round(likeness(me.look, look), 3)
        # The score of the network. It is no calibrated chance of being right.
        seen = FighterObservation(
            side, d.x, d.y, float(me.vel[0]), float(me.vel[1]), False, near, rel_x, rel_y, round(d.quality, 4)
        )
        out[side] = (seen, meta)
        self.tags.note_body(t, side, d.x, d.y, d.size * _Body.UNIT / _Body.BOX[0])


class HybridStageTracker:
    """`StageLedgeTracker`, and detected ledges where it has no answer. For `observe_tracking`.

    `detect` gives the `Detection`s of a picture, or a finished `StageGeometry`.

    At close zoom, as at most ledge hangs, the other ledge is out of view. The stage width is therefore
    remembered from the last picture with both ledges, and zoomed along with the camera. One detected
    ledge of at least `min_single` then gives the stage, with the hidden ledge `visible` false and
    `extrapolated_s` since both were last seen. After `carry_s`, or before both were ever seen, a
    `usual_width` takes its place, at a much lower confidence. It is wider than most full views, for the
    camera is closer when a ledge is out of view.
    """

    WIDTHS = (300.0, 1600.0)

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
    ):
        self.detect = detect
        self.deck = deck or StageLedgeTracker()
        self.version = f"{STAGE_VERSION}+{version}"
        self.min_single, self.carry_s = min_single, carry_s
        self.usual_width, self.settle_s = usual_width, settle_s
        self._width: float | None = None
        self._carried: float | None = None  # stage width in the present picture
        self._full_t: float | None = None  # when both ledges were last seen
        self._start_t: float | None = None

    def push(self, t: float, picture: np.ndarray) -> StageGeometry:
        self._start_t = t if self._start_t is None else self._start_t
        geometry = self.deck.push(t, picture)
        self._width = self.deck.width_px
        if self._carried is not None and self.motion is not None:
            self._carried = float(np.clip(self._carried * float(self.motion[0, 0]), *self.WIDTHS))
        if geometry.status == "ok":
            self._remember(t - geometry.extrapolated_s, geometry.stage_width_px, 1.0)
            return geometry
        answer = self.detect(picture)
        if isinstance(answer, StageGeometry):
            found, single = answer, None
        else:
            answer = list(answer)
            found, single = stage_from_ledges(answer), self._single(t, answer)
        if found.status == "ok":
            self._remember(t, found.stage_width_px, 0.5)
        elif single is not None:
            found = single
        else:
            return replace(geometry, why=f"{geometry.why}; {found.why}")
        self._width = found.stage_width_px
        return found

    def _remember(self, seen_t: float, width: float, rate: float) -> None:
        """Both ledges were seen: smooth over the jitter of the detector, but not over a jump."""
        before, width = self._carried, float(np.clip(width, *self.WIDTHS))
        jump = before is None or abs(width / before - 1.0) > 0.15
        self._carried = width if jump else before + rate * (width - before)
        self._full_t = seen_t

    def _single(self, t: float, answer: Iterable[Detection]) -> StageGeometry | None:
        best = _best_ledges(answer)
        if len(best) != 1:
            return None
        ((side, ledge),) = best.items()
        if ledge.score < self.min_single:
            return None
        away = t - (self._start_t if self._full_t is None else self._full_t)
        known = self._full_t is not None and away <= self.carry_s
        width = self._carried if known else self.usual_width
        if not known or away > self.settle_s:
            # The other ledge is not in the picture, so the stage reaches at least to its border.
            width = max(width, SCREEN[0] - ledge.x if side == "left" else ledge.x)
        width = float(np.clip(width, *self.WIDTHS))
        if known:
            self._carried = width
        return stage_from_one_ledge(
            side, ledge, width, extrapolated_s=away,
            confidence=ledge.score * (0.8 * math.exp(-away / 10.0) if known else 0.15),
            why=f"single ledge + {'carried' if known else 'usual'} width",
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
            options = {"min_score": fighters.min_score} | options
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
    parser.add_argument("--min-score", type=float, default=0.3)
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
