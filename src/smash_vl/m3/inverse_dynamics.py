"""Propose fighter states and controller inputs from video, for an engine to check (Pillar 2).

    python -m smash_vl.m3.inverse_dynamics extract --manifest M.json --split train --out data/idm
    python -m smash_vl.m3.inverse_dynamics train --data data/idm --out data/idm_run --window-mode offline_bidir

No picture shows a button. This model only *proposes*: a distribution over inputs for each frame,
with its uncertainty. An engine then replays the proposals, `verify` compares its trajectory with
the one seen in the video, and only the frames that can explain a difference are searched again.
docs/VIDEO-TO-INPUTS-DESIGN.md has the design and the measured numbers.

Three promises that the rest of this file keeps:

- `action[f]` changes `state[f]`, so in `causal` mode nothing from frame `f` or later is an input:
  no picture, no position, no camera. `offline_bidir` looks at `f-2 .. f+2`, and every dataset,
  model, and proposal carries the mode it was made with.
- An input that the replay did not store is unknown. Its targets are NaN and -1 with
  `stored=False`, and it is in no loss and no score. It never becomes a neutral stick.
- Crops are placed with telemetry plus noise, in place of a tracker. Scores are therefore those of
  inverse dynamics behind a good tracker, not of the whole chain from video.

Labels are the *mapped command* and left stick of the replay, not raw controller presses.
PyTorch is imported only inside the functions that train or export. The rest works without.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import pathlib
import re
import time
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Iterable, Literal, Mapping, Protocol, Sequence, get_args

import cv2
import numpy as np

from smash_vl.eval.paired_ingest import GUARD_STATUS, STANDBY
from smash_vl.m3.eval_m3 import DEAD_STATUS
from smash_vl.m3.pseudo_label import check_ignored
from smash_vl.readers.tracking import SCREEN
from smash_vl.schema import read_jsonl, write_jsonl

FORMAT = "neutral-lens-inverse-dynamics-v1"
FPS = 60.0
OPSET = 13
LICENSE = "MIT/BSD-3-Clause"

WindowMode = Literal["causal", "offline_bidir"]
WINDOW_MODES: tuple[str, ...] = get_args(WindowMode)
CoarseState = Literal["grounded", "airborne", "ledge_hang", "shielding", "hitstun", "helpless", "dead_or_standby"]
STATES: tuple[str, ...] = get_args(CoarseState)

STICK_9 = ("neutral", "right", "up_right", "up", "up_left", "left", "down_left", "down", "down_right")
_STICK_MIRROR = np.array([0, 5, 4, 3, 2, 1, 8, 7, 6])
STICK_FULL = 120  # the game divides the mapped byte by this, clamps to 1, and calls less than 24 neutral
STICK_DEAD = 24
# Bits of the mapped command. 0x8000 (tap jump is on) and the *_RAW bits are settings and doubles,
# not presses. A grab button sets both GUARD and CATCH, so `shield` is true there too.
BUTTON_BITS = {"jump": 0x04 | 0x40, "attack": 0x01 | 0x20, "special": 0x02, "shield": 0x08, "grab": 0x10}
BUTTONS = tuple(BUTTON_BITS)

FALL_SPECIAL = 0x10
_SITUATION_GROUND, _SITUATION_LEDGE, _SITUATION_AIR = 0, 1, 2

CROP_PX = 64
CROP_WORLD = 44.0  # side of a crop in stage units: a fighter and what is within its reach
CROP_UP = 8.0  # the telemetry point is at the feet
CONTEXT = ("x", "y", "to_left_ledge", "to_right_ledge", "opponent_dx", "opponent_dy", "opponent_seen", "zoom")
WORLD_SCALE = 100.0
OUTPUTS = len(STATES) + len(STICK_9) + 2 + len(BUTTONS)


# ------------------------------------------------------------------ frames and windows


def window_frames(frame: int, mode: str) -> tuple[int, ...]:
    """The five fight frames whose pictures may be seen when proposing the action of `frame`."""
    if mode == "causal":
        return tuple(range(frame - 5, frame))
    if mode == "offline_bidir":
        return tuple(range(frame - 2, frame + 3))
    raise ValueError(f"window mode must be one of {WINDOW_MODES}, got {mode!r}")


def anchor_frame(frame: int, mode: str) -> int:
    """The frame whose position places the crop, and whose state the state head names."""
    return frame - 1 if mode == "causal" else window_frames(frame, mode)[2]


# ------------------------------------------------------------- telemetry to the targets


def coarse_state(status: int, situation: int, hitstun: float = 0.0) -> CoarseState:
    """One of `STATES`. The first rule that fits decides.

    The telemetry's `shield` is what is left of the shield, which stays low for seconds after
    letting go. Only the guard statuses say that it is up.
    """
    if status in (DEAD_STATUS, STANDBY) or situation not in (_SITUATION_GROUND, _SITUATION_LEDGE, _SITUATION_AIR):
        return "dead_or_standby"
    if situation == _SITUATION_LEDGE:
        return "ledge_hang"  # holding it, or on the way up from it
    if status in GUARD_STATUS:
        return "shielding"
    if hitstun > 0:
        return "hitstun"
    if status == FALL_SPECIAL:
        return "helpless"
    return "grounded" if situation == _SITUATION_GROUND else "airborne"


def stick_to_xy(stick: np.ndarray) -> np.ndarray:
    """Mapped int8 bytes as the game reads them: -1 to 1, each axis with its own dead zone."""
    raw = np.asarray(stick).astype(np.int32)
    return np.where(np.abs(raw) < STICK_DEAD, 0.0, np.clip(raw / STICK_FULL, -1, 1)).astype(np.float32)


def stick_to_9(xy: np.ndarray) -> np.ndarray:
    """Index into `STICK_9` for sticks that went through `stick_to_xy`."""
    xy = np.asarray(xy, float)
    eighth = np.rint(np.arctan2(xy[..., 1], xy[..., 0]) / (math.pi / 4)).astype(int) % 8
    return np.where((xy == 0).all(axis=-1), 0, 1 + eighth)


@dataclass(frozen=True, slots=True)
class ActionTargets:
    """Inputs of one fighter, one row per frame. Rows that were not stored hold NaN and -1."""

    stored: np.ndarray  # (n,) bool
    stick_xy: np.ndarray  # (n, 2) float32
    stick_9: np.ndarray  # (n,) int8
    buttons: np.ndarray  # (n, len(BUTTONS)) int8

    @classmethod
    def from_commands(cls, command: np.ndarray, stick: np.ndarray, stored: np.ndarray) -> ActionTargets:
        command, stored = np.asarray(command).astype(np.uint32), np.asarray(stored)
        if stored.dtype != bool:
            raise ValueError("`stored` must be a bool array")
        if np.any(command[~stored]) or np.any(np.asarray(stick)[~stored]):
            raise ValueError("a frame that was not stored has an input")
        xy = stick_to_xy(stick)
        nine = stick_to_9(xy).astype(np.int8)
        buttons = np.stack([(command & bits) != 0 for bits in BUTTON_BITS.values()], axis=-1).astype(np.int8)
        xy[~stored], nine[~stored], buttons[~stored] = np.nan, -1, -1
        return cls(stored, xy, nine, buttons)


# ------------------------------------------------------------------- what is written out


def _probabilities(name: str, values: Mapping[str, float], keys: Sequence[str], *, whole: bool) -> None:
    if tuple(values) != tuple(keys):
        raise ValueError(f"{name} must have the keys {tuple(keys)}")
    if not all(0.0 <= p <= 1.0 for p in values.values()):  # false for NaN as well
        raise ValueError(f"{name} must lie between 0 and 1")
    if whole and abs(sum(values.values()) - 1) > 1e-3:
        raise ValueError(f"{name} must sum to 1")


@dataclass(frozen=True, slots=True)
class CandidateAction:
    """One complete input that the engine can try."""

    stick: str
    buttons: tuple[str, ...]
    p: float


@dataclass(slots=True)
class ActionProposal:
    """What the video says about one fighter's input in `frame`. `entropy` is in nats."""

    source_id: str
    seat: int
    frame: int
    t: float  # video second of `frame`
    window_mode: WindowMode
    state: CoarseState
    state_frame: int  # `state` is that of this frame: the one before `frame` in causal mode
    state_probs: dict[str, float]
    stick_probs: dict[str, float]
    stick_xy: tuple[float, float]
    button_probs: dict[str, float]
    top_k_actions: list[CandidateAction]
    entropy: float
    model_version: str = FORMAT

    def __post_init__(self) -> None:
        if self.window_mode not in WINDOW_MODES:
            raise ValueError(f"window mode must be one of {WINDOW_MODES}, got {self.window_mode!r}")
        if self.state_frame != anchor_frame(self.frame, self.window_mode):
            raise ValueError(f"state_frame {self.state_frame} does not fit {self.window_mode} at frame {self.frame}")
        _probabilities("state_probs", self.state_probs, STATES, whole=True)
        _probabilities("stick_probs", self.stick_probs, STICK_9, whole=True)
        _probabilities("button_probs", self.button_probs, BUTTONS, whole=False)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ActionProposal:
        x, y = data["stick_xy"]
        top = [CandidateAction(a["stick"], tuple(a["buttons"]), a["p"]) for a in data["top_k_actions"]]
        return cls(**{**data, "stick_xy": (x, y), "top_k_actions": top})


def write_proposals(path: str | pathlib.Path, rows: Iterable[ActionProposal]) -> int:
    return write_jsonl(path, rows)


def read_proposals(path: str | pathlib.Path) -> list[ActionProposal]:
    return [ActionProposal.from_dict(row) for row in read_jsonl(path)]


_COMBOS = np.array(list(itertools.product((0, 1), repeat=len(BUTTONS))))


def _top_actions(stick: np.ndarray, buttons: np.ndarray, k: int) -> list[CandidateAction]:
    """The likeliest whole inputs, with the stick and each button taken as independent."""
    combos = np.where(_COMBOS == 1, buttons, 1 - buttons).prod(axis=1)
    joint = np.outer(stick, combos).ravel()
    out = []
    for i in np.argsort(-joint, kind="stable")[:k]:
        way, combo = divmod(int(i), len(_COMBOS))
        pressed = tuple(b for b, on in zip(BUTTONS, _COMBOS[combo]) if on)
        out.append(CandidateAction(STICK_9[way], pressed, float(joint[i])))
    return out


def _entropy(p: np.ndarray, axis: int = -1) -> np.ndarray:
    return -(p * np.log(np.clip(p, 1e-12, None))).sum(axis=axis)


# ----------------------------------------------------------------- closed-loop interface


@dataclass(frozen=True, slots=True)
class TracePoint:
    """One fighter at the end of one frame, in stage units. `None` was not seen, and matches anything."""

    frame: int
    x: float | None = None
    y: float | None = None
    state: str | None = None
    damage: float | None = None


@dataclass(frozen=True, slots=True)
class Tolerance:
    """How far a right simulation may be from what the readers saw. Height is read less well than place."""

    x: float = 3.0
    y: float = 5.0
    damage: float = 0.15  # the HUD shows tenths
    merge_gap: int = 3  # spans with at most this many quiet frames between them are one


@dataclass(slots=True)
class DiscrepancyWindow:
    """Frames where engine and video disagree, and the actions that can be the reason."""

    start_frame: int
    end_frame: int  # inclusive
    reasons: tuple[str, ...]  # of "x", "y", "state", "damage"
    max_dx: float
    max_dy: float
    retry_from: int
    retry_to: int  # inclusive; never after `start_frame`, as a later action cannot be the reason
    uncertainty: float | None  # mean entropy of the proposals to retry; `None` when there are none
    retry_frames: list[int]  # frames to retry that have a proposal, the most uncertain first
    first: bool  # nothing before it differs. Later windows may only be its echo.

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DiscrepancyWindow:
        return cls(**{**data, "reasons": tuple(data["reasons"]), "retry_frames": list(data["retry_frames"])})


@dataclass(slots=True)
class VerificationFeedback:
    """The answer of one replay. `reproduced` needs every compared frame to agree, and at least one."""

    source_id: str
    seat: int
    compared_frames: int
    unseen_frames: int  # of the video's trace, without a counterpart or with nothing to compare
    reproduced: bool
    first_divergence: int | None
    windows: list[DiscrepancyWindow] = field(default_factory=list)  # the most uncertain first

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> VerificationFeedback:
        return cls(**{**data, "windows": [DiscrepancyWindow.from_dict(w) for w in data["windows"]]})


class InputReplayer(Protocol):
    """What an engine must offer. None is part of this repository."""

    def replay(self, actions: Mapping[int, CandidateAction], first_frame: int, last_frame: int) -> list[TracePoint]:
        """Run the inputs from the known state before `first_frame` and return each frame's end state."""
        ...


def _differences(seen: TracePoint, run: TracePoint, tolerance: Tolerance) -> tuple[bool, dict[str, float]]:
    """Whether anything could be compared, and the size of each difference beyond the tolerance."""
    compared, out = False, {}
    for name in ("x", "y", "damage"):
        a, b = getattr(seen, name), getattr(run, name)
        if a is None or b is None:
            continue
        compared = True
        if not abs(a - b) <= getattr(tolerance, name):  # a NaN is a difference
            out[name] = abs(a - b)
    if seen.state is not None and run.state is not None:
        compared = True
        if seen.state != run.state:
            out["state"] = 1.0
    return compared, out


def verify(
    seen: Sequence[TracePoint],
    simulated: Sequence[TracePoint],
    proposals: Sequence[ActionProposal],
    *,
    source_id: str,
    seat: int,
    tolerance: Tolerance = Tolerance(),
    lookback: int = 8,
) -> VerificationFeedback:
    """Where the replay left the video, and which actions to try again.

    The windows come with the most uncertain first. A driver that can only fix one thing should
    begin with the window marked `first`: in a deterministic engine all others can follow from it.
    """
    run = {p.frame: p for p in simulated}
    entropy = {p.frame: p.entropy for p in proposals if p.source_id == source_id and p.seat == seat}
    if len(run) != len(simulated) or len({p.frame for p in seen}) != len(seen):
        raise ValueError("two trace points of one frame")
    compared = 0
    spans: list[list[tuple[int, dict[str, float]]]] = []
    for point in sorted(seen, key=lambda p: p.frame):
        if point.frame not in run:
            continue
        known, away = _differences(point, run[point.frame], tolerance)
        compared += known
        if not away:
            continue
        if spans and point.frame - spans[-1][-1][0] - 1 <= tolerance.merge_gap:
            spans[-1].append((point.frame, away))
        else:
            spans.append([(point.frame, away)])
    windows = []
    for i, span in enumerate(spans):
        start = span[0][0]
        retry = [f for f in range(start - lookback, start + 1) if f in entropy]
        windows.append(
            DiscrepancyWindow(
                start_frame=start,
                end_frame=span[-1][0],
                reasons=tuple(n for n in ("x", "y", "state", "damage") if any(n in away for _, away in span)),
                max_dx=max(away.get("x", 0.0) for _, away in span),
                max_dy=max(away.get("y", 0.0) for _, away in span),
                retry_from=start - lookback,
                retry_to=start,
                uncertainty=float(np.mean([entropy[f] for f in retry])) if retry else None,
                retry_frames=sorted(retry, key=lambda f: (-entropy[f], f)),
                first=i == 0,
            )
        )
    first = windows[0].start_frame if windows else None
    windows.sort(key=lambda w: (-math.inf if w.uncertainty is None else w.uncertainty, -w.start_frame), reverse=True)
    return VerificationFeedback(source_id, seat, compared, len(seen) - compared, compared > 0 and not windows, first, windows)


# ------------------------------------------------------------------------- paired crops


@dataclass(frozen=True, slots=True)
class PairedMatch:
    """Files of one rendered match, as named by a private manifest."""

    match_id: str
    video: pathlib.Path
    timing: pathlib.Path
    state: pathlib.Path
    labels: pathlib.Path
    meta: pathlib.Path


@dataclass(frozen=True, slots=True)
class ExtractConfig:
    """Pictures are read in a few blocks per match. One camera serves the actions right after it."""

    sites: int = 60  # cameras per match
    blocks: int = 4
    spacing: int = 24  # frames from one camera to the next
    actions: tuple[int, ...] = (1, 4, 7)  # frames after the camera; both fighters, so six crops per camera
    noise: tuple[float, float] = (0.8, 1.5)  # tracker error in stage units, sideways and in height
    ledge_x: float = 79.99
    seed: int = 0

    def __post_init__(self) -> None:
        if min(self.actions) < 1:
            raise ValueError("a camera from the action's own frame would leak it")
        if self.spacing < max(self.actions) + 8:
            raise ValueError("spacing is too small: the windows of two cameras would overlap")


def match_number(match_id: str) -> int:
    found = re.search(r"\d+", match_id)
    if found is None:
        raise ValueError(f"{match_id!r} has no number to put it in order")
    return int(found.group())


def load_manifest(path: str | pathlib.Path) -> tuple[dict[str, Any], dict[str, list[PairedMatch]]]:
    """Read and check a private manifest: whole matches, in time order, none of them held out.

    `{"stage_map", "stage_id", "allowed_split", "forbidden": [...], "splits": {"train": [{...}]}}`
    """
    data = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    splits = {
        name: [PairedMatch(m["match_id"], *(pathlib.Path(m[k]) for k in ("video", "timing", "state", "labels", "meta"))) for m in rows]
        for name, rows in data["splits"].items()
    }  # fmt: skip
    check_match_splits({k: [m.match_id for m in v] for k, v in splits.items()}, data["forbidden"])
    for match in itertools.chain(*splits.values()):
        meta = json.loads(match.meta.read_text(encoding="utf-8"))
        want = (match.match_id, data["stage_id"], data["allowed_split"])
        if (meta["match_id"], meta["stage_id"], meta["split"]) != want or meta["status"] != "verified":
            raise ValueError(f"{match.match_id}: its meta.json does not allow this use")
    return data, splits


def check_match_splits(splits: Mapping[str, Sequence[str]], forbidden: Iterable[str] = ()) -> None:
    """Raise unless train, val, and test are apart, in this order in time, and free of held-out matches."""
    if set(splits) - {"train", "val", "test"}:
        raise ValueError(f"unknown splits {sorted(set(splits) - {'train', 'val', 'test'})}")
    numbers = {k: [match_number(m) for m in splits.get(k, ())] for k in ("train", "val", "test")}
    everything = list(itertools.chain(*numbers.values()))
    if len(set(everything)) != len(everything):
        raise ValueError("a match is there twice")
    if held := set(everything) & {match_number(m) for m in forbidden}:
        raise ValueError(f"held-out matches in the manifest: {sorted(held)}")
    order = [v for v in numbers.values() if v]
    if any(max(a) >= min(b) for a, b in zip(order, order[1:])):
        raise ValueError("train must be before val, and val before test")


def read_timing(path: str | pathlib.Path) -> dict[int, int]:
    """Fight frame to video frame. A fight frame on no picture is not in it."""
    with open(path, encoding="utf-8", newline="") as fh:
        return {int(r["fight_frame"]): int(r["video_frame"]) for r in csv.DictReader(fh) if r["fight_frame"].strip()}


def context_vector(own: np.ndarray, opponent: np.ndarray | None, ledge_x: float, zoom: float) -> np.ndarray:
    """`CONTEXT` of one crop, from positions of the anchor frame only: no speed, no status."""
    x, y = own
    dx, dy = (0.0, 0.0) if opponent is None else opponent - own
    far = np.array([x, y, x + ledge_x, ledge_x - x, dx, dy]) / WORLD_SCALE
    return np.array([*far, float(opponent is not None), zoom / 10], np.float32)


def crop_fighter(gray: np.ndarray, centre: Sequence[float], px_per_unit: float) -> np.ndarray:
    """A `CROP_PX` square of `CROP_WORLD` stage units around a pixel of the canonical picture."""
    side = max(8, int(round(CROP_WORLD * px_per_unit)))
    patch = cv2.getRectSubPix(gray, (side, side), (float(centre[0]), float(centre[1])))
    shrink = cv2.INTER_AREA if side > CROP_PX else cv2.INTER_LINEAR
    return cv2.resize(patch, (CROP_PX, CROP_PX), interpolation=shrink)


def _read_pictures(path: pathlib.Path, wanted: Sequence[int]) -> Iterable[tuple[int, np.ndarray]]:
    """The wanted video frames as canonical pictures, in order. Long gaps are jumped over."""
    capture = cv2.VideoCapture(str(path))
    at = 0
    try:
        for index in wanted:
            if index - at > 300:
                capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                at = index
            while at < index and capture.grab():
                at += 1
            ok, picture = capture.read()
            if at != index or not ok:
                raise ValueError(f"cannot read video frame {index}")
            at += 1
            yield index, cv2.resize(picture, SCREEN, interpolation=cv2.INTER_AREA)
    finally:
        capture.release()


def camera_frames(first: int, last: int, config: ExtractConfig, rng: np.random.Generator) -> list[int]:
    """Fight frames to take a camera from: blocks spread evenly over the match, with a little jitter."""
    first, last = first + 5, last - max(config.actions) - 2
    per_block = -(-config.sites // config.blocks)
    length = per_block * config.spacing
    if last - first < length * config.blocks:
        per_block = max(0, (last - first) // (config.blocks * config.spacing))
        length = per_block * config.spacing
    slack = config.spacing - max(config.actions) - 7
    starts = np.linspace(first, last - length, config.blocks).astype(int)
    return [int(s + i * config.spacing + rng.integers(slack)) for s in starts for i in range(per_block)]


def extract_match(
    match: PairedMatch, stage_map: Any, config: ExtractConfig = ExtractConfig()
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, int]]:
    """Crops and targets of one match for both window modes, on exactly the same actions.

    An action is left out for both modes if either cannot show it: no camera, fighter out of the
    picture or out of play. An input that was not stored is no reason: its state still counts.
    """
    rng = np.random.default_rng([config.seed, match_number(match.match_id)])
    video_of = read_timing(match.timing)
    with np.load(match.state, allow_pickle=False) as z:
        state = {k: z[k] for k in ("frame", "x", "y", "status", "situation", "hitstun")}
    with np.load(match.labels, allow_pickle=False) as z:
        same = np.array_equal(z["frame"], state["frame"])
        targets = [ActionTargets.from_commands(*(z[f"seat{s}_{k}"] for k in ("command", "stick", "stored"))) for s in (0, 1)]
    if not same or not np.array_equal(state["frame"], np.arange(1, len(state["frame"]) + 1)):
        raise ValueError(f"{match.match_id}: states and labels do not hold the same frames from 1 on")
    names = [[coarse_state(*map(float, row)) for row in zip(*(state[k][:, s] for k in ("status", "situation", "hitstun")))] for s in (0, 1)]
    where = np.stack([state["x"], state["y"]], axis=-1).astype(float)  # (frame, seat, xy)

    cameras = [c for c in camera_frames(min(video_of), max(video_of), config, rng) if all(f in video_of for f in range(c - 4, c + max(config.actions) + 3))]
    needed = {c: sorted({f for a in config.actions for m in WINDOW_MODES for f in window_frames(c + a, m)} | {c}) for c in cameras}
    pictures = _read_pictures(match.video, sorted({video_of[f] for frames in needed.values() for f in frames}))
    rows: dict[str, list[dict[str, Any]]] = {m: [] for m in WINDOW_MODES}
    stats = dict.fromkeys(("cameras", "no_camera", "crops", "out_of_play", "out_of_picture", "stored"), 0)
    for c in cameras:
        gray: dict[int, np.ndarray] = {}
        for f in needed[c]:
            index, picture = next(pictures)
            if index != video_of[f]:
                raise RuntimeError("pictures and frames went out of step")
            gray[f] = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
            if f == c:
                camera = stage_map.locate(picture)
        stats["cameras"] += 1
        if camera is None:
            stats["no_camera"] += 1
            continue
        noise = rng.normal(0, config.noise, (2, 2))  # one error per fighter, the same for both modes
        for action, seat in itertools.product((c + a for a in config.actions), (0, 1)):
            if "dead_or_standby" in (names[seat][action - 1], names[seat][action - 2]):  # row = frame - 1
                stats["out_of_play"] += 1
                continue
            made = {}
            for mode in WINDOW_MODES:
                anchor = anchor_frame(action, mode)
                own, other = where[anchor - 1, seat] + noise[seat], where[anchor - 1, 1 - seat] + noise[1 - seat]
                centre = camera.project(np.array([own + (0, CROP_UP)]))[0]
                if not (0 <= centre[0] < SCREEN[0] and 0 <= centre[1] < SCREEN[1]):
                    break
                opponent = None if names[1 - seat][anchor - 1] == "dead_or_standby" else other
                made[mode] = {
                    "crops": np.stack([crop_fighter(gray[f], centre, camera.px_per_unit) for f in window_frames(action, mode)]),
                    "context": context_vector(own, opponent, config.ledge_x, camera.px_per_unit),
                    "state": STATES.index(names[seat][anchor - 1]),
                }
            if len(made) < len(WINDOW_MODES):
                stats["out_of_picture"] += 1
                continue
            mine, i = targets[seat], action - 1
            common = {
                "frame": action, "seat": seat, "t": video_of[action] / FPS, "stored": mine.stored[i],
                "stick_xy": mine.stick_xy[i], "stick_9": mine.stick_9[i], "buttons": mine.buttons[i],
            }  # fmt: skip
            for mode in WINDOW_MODES:
                rows[mode].append(common | made[mode])
            stats["crops"] += 1
            stats["stored"] += int(mine.stored[i])
    return {m: _columns(r, match.match_id) for m, r in rows.items()}, stats


_DTYPES = {
    "crops": np.uint8, "context": np.float32, "state": np.int8, "frame": np.int32, "seat": np.int8, "t": np.float64,
    "stored": bool, "stick_xy": np.float32, "stick_9": np.int8, "buttons": np.int8,
}  # fmt: skip
_SHAPES = {"crops": (5, CROP_PX, CROP_PX), "context": (len(CONTEXT),), "stick_xy": (2,), "buttons": (len(BUTTONS),)}


def _columns(rows: Sequence[Mapping[str, Any]], match_id: str) -> dict[str, np.ndarray]:
    out = {k: np.array([r[k] for r in rows], t).reshape(len(rows), *_SHAPES.get(k, ())) for k, t in _DTYPES.items()}
    return out | {"match_id": np.array([match_id] * len(rows))}


def save_dataset(path: str | pathlib.Path, parts: Sequence[Mapping[str, np.ndarray]], mode: str) -> None:
    window_frames(0, mode)
    joined = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    np.savez(path, window_mode=np.array(mode), **joined)


def load_dataset(paths: Iterable[str | pathlib.Path], mode: str) -> dict[str, np.ndarray]:
    """Join the files of one split. Files of the other window mode are refused."""
    parts = []
    for path in paths:
        with np.load(path, allow_pickle=False) as z:
            if str(z["window_mode"]) != mode:
                raise ValueError(f"{pathlib.Path(path).name} was made for {z['window_mode']}, not {mode}")
            parts.append({k: z[k] for k in z.files if k != "window_mode"})
    if not parts:
        raise ValueError(f"no {mode} dataset files")
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


# ------------------------------------------------------------ outputs, loss, calibration


def split_outputs(raw: np.ndarray) -> dict[str, Any]:
    """The parts of the network's one output: logits, except `stick_xy`. Works on tensors too."""
    if raw.shape[-1] != OUTPUTS:
        raise ValueError(f"expected {OUTPUTS} outputs, got {raw.shape[-1]}")
    a = len(STATES)
    b = a + len(STICK_9)
    return {"state": raw[:, :a], "stick_9": raw[:, a:b], "stick_xy": raw[:, b : b + 2], "buttons": raw[:, b + 2 :]}


def _log_softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))


def _softmax(z: np.ndarray) -> np.ndarray:
    return np.exp(_log_softmax(np.asarray(z, float)))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return np.exp(-np.logaddexp(0, -np.asarray(z, float)))


def masked_mean(values: np.ndarray, mask: np.ndarray) -> float:
    """Mean of the rows that count; 0 without any. What is masked is never read, not even a NaN."""
    kept = np.asarray(values)[np.asarray(mask, bool)]
    return float(kept.mean()) if kept.size else 0.0


LOSS_WEIGHTS = {"state": 1.0, "stick_9": 1.0, "stick_xy": 1.0, "buttons": 2.0}


def loss_parts(raw: np.ndarray, data: Mapping[str, np.ndarray]) -> dict[str, float]:
    """The training loss in NumPy. It picks the best epoch, and the tests hold PyTorch's against it."""
    out, stored = split_outputs(np.asarray(raw, float)), data["stored"]
    rows = np.arange(len(stored))
    z, y = out["buttons"], data["buttons"]
    parts = {
        "state": masked_mean(-_log_softmax(out["state"])[rows, data["state"]], np.ones(len(rows), bool)),
        "stick_9": masked_mean(-_log_softmax(out["stick_9"])[rows, data["stick_9"]], stored),
        "stick_xy": masked_mean(np.abs(out["stick_xy"] - data["stick_xy"]), stored),
        "buttons": masked_mean(np.logaddexp(0, z) - z * y, stored),
    }
    return parts | {"total": sum(LOSS_WEIGHTS[k] * v for k, v in parts.items())}


@dataclass(frozen=True, slots=True)
class Calibration:
    """Temperatures that divide the logits, and the thresholds for a yes. Both come from val only."""

    state: float = 1.0
    stick_9: float = 1.0
    buttons: tuple[float, ...] = (1.0,) * len(BUTTONS)
    thresholds: tuple[float, ...] = (0.5,) * len(BUTTONS)

    def apply(self, raw: np.ndarray) -> dict[str, np.ndarray]:
        """Probabilities `state`, `stick_9`, `buttons`, and the stick position."""
        out = split_outputs(np.asarray(raw, float))
        return {
            "state": _softmax(out["state"] / self.state),
            "stick_9": _softmax(out["stick_9"] / self.stick_9),
            "stick_xy": np.clip(out["stick_xy"], -1, 1),
            "buttons": _sigmoid(out["buttons"] / np.array(self.buttons)),
        }


def fit_calibration(raw: np.ndarray, data: Mapping[str, np.ndarray]) -> Calibration:
    out, stored = split_outputs(np.asarray(raw, float)), data["stored"]
    grid = np.exp(np.linspace(math.log(0.25), math.log(8), 71))

    def softmax_t(z: np.ndarray, y: np.ndarray) -> float:
        if not len(y):
            return 1.0
        return float(min(grid, key=lambda t: -_log_softmax(z / t)[np.arange(len(y)), y].mean()))

    temperatures, thresholds = [], []
    for k in range(len(BUTTONS)):
        z, y = out["buttons"][stored, k], data["buttons"][stored, k]
        both = 0 < y.sum() < len(y)  # one class alone would push the temperature to the edge
        t = float(min(grid, key=lambda t: (np.logaddexp(0, z / t) - z / t * y).mean())) if both else 1.0
        temperatures.append(t)
        thresholds.append(best_f1_threshold(_sigmoid(z / t), y) if both else 0.5)
    return Calibration(
        softmax_t(out["state"], data["state"]),
        softmax_t(out["stick_9"][stored], data["stick_9"][stored]),
        tuple(temperatures),
        tuple(thresholds),
    )


def propose(
    raw: np.ndarray, data: Mapping[str, np.ndarray], mode: str, calibration: Calibration = Calibration(), *, top_k: int = 5
) -> list[ActionProposal]:
    """One proposal per row. Only ids, frames, and times are read from `data`, never a target."""
    p = calibration.apply(raw)
    entropy = _entropy(p["stick_9"]) + _entropy(np.stack([p["buttons"], 1 - p["buttons"]], -1)).sum(axis=-1)
    rows = []
    for i in range(len(raw)):
        frame = int(data["frame"][i])
        rows.append(
            ActionProposal(
                source_id=str(data["match_id"][i]),
                seat=int(data["seat"][i]),
                frame=frame,
                t=float(data["t"][i]),
                window_mode=mode,  # type: ignore[arg-type]
                state=STATES[int(p["state"][i].argmax())],  # type: ignore[arg-type]
                state_frame=anchor_frame(frame, mode),
                state_probs=dict(zip(STATES, p["state"][i].tolist())),
                stick_probs=dict(zip(STICK_9, p["stick_9"][i].tolist())),
                stick_xy=(float(p["stick_xy"][i, 0]), float(p["stick_xy"][i, 1])),
                button_probs=dict(zip(BUTTONS, p["buttons"][i].tolist())),
                top_k_actions=_top_actions(p["stick_9"][i], p["buttons"][i], top_k),
                entropy=float(entropy[i]),
            )
        )
    return rows


# ------------------------------------------------------------------------------ scoring


def _f1(guess: np.ndarray, truth: np.ndarray) -> float:
    hits = int((guess & truth).sum())
    return 2 * hits / max(1, int(guess.sum()) + int(truth.sum()))


def macro_f1(guess: np.ndarray, truth: np.ndarray) -> float | None:
    """Mean F1 of the classes that occur in the truth."""
    kinds = np.unique(truth)
    return float(np.mean([_f1(guess == k, truth == k) for k in kinds])) if len(kinds) else None


def best_f1_threshold(p: np.ndarray, y: np.ndarray) -> float:
    levels = np.unique(np.quantile(p, np.linspace(0, 1, 201)))
    return float(max(levels, key=lambda t: _f1(p >= t, y == 1)))


def average_precision(p: np.ndarray, y: np.ndarray) -> float | None:
    """Area under precision and recall, with equal scores taken together. `None` without a positive."""
    if not (y == 1).any():
        return None
    order = np.argsort(-p, kind="stable")
    last = np.r_[np.diff(p[order]) != 0, True]
    hits = np.cumsum(y[order] == 1)[last]
    precision = hits / (np.flatnonzero(last) + 1)
    return float((np.diff(np.r_[0, hits]) * precision).sum() / hits[-1])


def expected_calibration_error(p: np.ndarray, right: np.ndarray, bins: int = 15) -> float | None:
    if not len(p):
        return None
    which = np.minimum((np.asarray(p) * bins).astype(int), bins - 1)
    gaps = [abs(float(np.sum(p[which == b])) - float(np.sum(right[which == b]))) for b in range(bins)]
    return float(sum(gaps) / len(p))


@dataclass(frozen=True, slots=True)
class Prior:
    """What one can say without looking: how often each thing occurs in train, among stored inputs."""

    state: tuple[float, ...]
    stick_9: tuple[float, ...]
    stick_median: tuple[float, float]
    buttons: tuple[float, ...]

    @classmethod
    def fit(cls, data: Mapping[str, np.ndarray]) -> Prior:
        stored = data["stored"]
        if not stored.any():
            raise ValueError("no stored input to learn from")
        return cls(
            tuple(np.bincount(data["state"], minlength=len(STATES)) / len(stored)),
            tuple(np.bincount(data["stick_9"][stored], minlength=len(STICK_9)) / stored.sum()),
            tuple(np.median(data["stick_xy"][stored], axis=0).tolist()),
            tuple(data["buttons"][stored].mean(axis=0)),
        )

    def predict(self, rows: int) -> dict[str, np.ndarray]:
        return {k: np.tile(getattr(self, a), (rows, 1)) for k, a in (("state", "state"), ("stick_9", "stick_9"), ("stick_xy", "stick_median"), ("buttons", "buttons"))}


def _joint_rank(p: Mapping[str, np.ndarray], data: Mapping[str, np.ndarray], stored: np.ndarray) -> np.ndarray:
    """How many whole inputs were thought likelier than the true one, per stored row."""
    ranks = []
    for stick, buttons, way, pressed in zip(p["stick_9"][stored], p["buttons"][stored], data["stick_9"][stored], data["buttons"][stored]):
        joint = np.outer(stick, np.where(_COMBOS == 1, buttons, 1 - buttons).prod(axis=1))
        ranks.append((joint > joint[way, int((_COMBOS == pressed).all(axis=1).argmax())]).sum())
    return np.array(ranks)


def score(p: Mapping[str, np.ndarray], data: Mapping[str, np.ndarray], thresholds: Sequence[float] = (0.5,) * len(BUTTONS)) -> dict[str, Any]:
    """Every metric for one set of probabilities. Inputs count where they were stored, states everywhere."""
    stored = data["stored"]
    state, way = p["state"].argmax(axis=1), p["stick_9"][stored].argmax(axis=1)
    truth, stick, pressed = data["state"], data["stick_9"][stored], data["buttons"][stored]
    out: dict[str, Any] = {
        "rows": len(stored),
        "stored_rows": int(stored.sum()),
        "state": {
            "accuracy": masked_mean(state == truth, np.ones(len(truth), bool)),
            "macro_f1": macro_f1(state, truth),
            "ece": expected_calibration_error(p["state"].max(axis=1), state == truth),
            "f1": {STATES[k]: _f1(state == k, truth == k) for k in np.unique(truth)},
            "support": {STATES[k]: int((truth == k).sum()) for k in np.unique(truth)},
        },
    }
    if not stored.any():
        return out
    ranks = _joint_rank(p, data, stored)
    out["stick"] = {
        "accuracy_9": float((way == stick).mean()),
        "macro_f1_9": macro_f1(way, stick),
        "mae": float(np.abs(p["stick_xy"][stored] - data["stick_xy"][stored]).mean()),
        "ece": expected_calibration_error(p["stick_9"][stored].max(axis=1), way == stick),
    }
    out["buttons"] = {}
    for k, name in enumerate(BUTTONS):
        q, y = p["buttons"][stored, k], pressed[:, k]
        out["buttons"][name] = {
            "positives": int(y.sum()),
            "f1": _f1(q >= thresholds[k], y == 1),
            "pr_auc": average_precision(q, y),
            "ece": expected_calibration_error(q, y),
        }
    out["whole_input"] = {f"top_{k}": float((ranks < k).mean()) for k in (1, 5, 20)}
    return out


def evaluate(raw: np.ndarray, data: Mapping[str, np.ndarray], prior: Prior, calibration: Calibration) -> dict[str, Any]:
    """The model beside its priors. F1 of a prior is the better of never and always pressing."""
    base = score(prior.predict(len(raw)), data, thresholds=(0.0,) * len(BUTTONS))
    return {
        "model": score(calibration.apply(raw), data, calibration.thresholds),
        "ece_before_calibration": {
            k: v["ece"] for k, v in score(Calibration().apply(raw), data).items() if k in ("state", "stick")
        },
        "prior": base,
        "per_match": {
            m: score(calibration.apply(raw[data["match_id"] == m]), {k: v[data["match_id"] == m] for k, v in data.items()}, calibration.thresholds)
            for m in np.unique(data["match_id"]).tolist()
        },
    }  # fmt: skip


# --------------------------------------------------------------------- network, training


@dataclass(frozen=True, slots=True)
class TrainConfig:
    epochs: int = 16
    batch: int = 64
    lr: float = 1.5e-3
    weight_decay: float = 1e-2
    threads: int = 4
    seed: int = 0
    time_budget_s: float = 300.0  # no new epoch begins after this, and the metadata say so: the rate is then still high


def build_network() -> Any:
    """`InverseDynamicsNet`: five gray crops and their differences in, one row of `OUTPUTS` out."""
    import torch
    from torch import nn

    def step(a: int, b: int) -> Any:
        return nn.Sequential(nn.Conv2d(a, b, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU())

    class InverseDynamicsNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.eye = nn.Sequential(step(9, 32), step(32, 48), step(48, 64), step(64, 96), nn.Flatten())
            self.look = nn.Sequential(nn.Dropout(0.3), nn.Linear(96 * (CROP_PX // 16) ** 2, 128), nn.ReLU())
            self.place = nn.Sequential(nn.Linear(len(CONTEXT), 32), nn.ReLU())
            self.trunk = nn.Sequential(nn.Dropout(0.3), nn.Linear(160, 128), nn.ReLU())
            self.state, self.stick_9 = nn.Linear(128, len(STATES)), nn.Linear(128, len(STICK_9))
            self.stick_xy, self.buttons = nn.Linear(128, 2), nn.Linear(128, len(BUTTONS))

        def forward(self, crops: Any, context: Any) -> Any:
            motion = crops[:, 1:] - crops[:, :-1]
            seen = self.look(self.eye(torch.cat([crops - 0.5, motion], 1)))
            y = self.trunk(torch.cat([seen, self.place(context)], 1))
            return torch.cat([self.state(y), self.stick_9(y), torch.tanh(self.stick_xy(y)), self.buttons(y)], 1)

    return InverseDynamicsNet()


def torch_loss(raw: Any, batch: Mapping[str, Any]) -> Any:
    """`loss_parts(...)["total"]` in PyTorch. Rows without a stored input are taken out before any sum."""
    from torch.nn import functional

    out, stored = split_outputs(raw), batch["stored"]
    total = LOSS_WEIGHTS["state"] * functional.cross_entropy(out["state"], batch["state"].long())
    if stored.any():
        total = total + LOSS_WEIGHTS["stick_9"] * functional.cross_entropy(out["stick_9"][stored], batch["stick_9"][stored].long())
        total = total + LOSS_WEIGHTS["stick_xy"] * (out["stick_xy"][stored] - batch["stick_xy"][stored]).abs().mean()
        total = total + LOSS_WEIGHTS["buttons"] * functional.binary_cross_entropy_with_logits(out["buttons"][stored], batch["buttons"][stored].float())
    return total


def mirror(data: Mapping[str, np.ndarray], flip: np.ndarray) -> dict[str, np.ndarray]:
    """The rows in `flip` as if the stage were seen in a mirror. Masked targets stay masked."""
    out = {k: v.copy() for k, v in data.items()}
    out["crops"][flip] = data["crops"][flip][..., ::-1]
    left, right = CONTEXT.index("to_left_ledge"), CONTEXT.index("to_right_ledge")
    for name in ("x", "opponent_dx"):
        out["context"][flip, CONTEXT.index(name)] *= -1
    out["context"][flip, left], out["context"][flip, right] = data["context"][flip, right], data["context"][flip, left]
    out["stick_xy"][flip, 0] *= -1
    known = flip & data["stored"]
    out["stick_9"][known] = _STICK_MIRROR[data["stick_9"][known]]
    return out


_FED = ("crops", "context", "state", "stored", "stick_xy", "stick_9", "buttons")


def _tensors(data: Mapping[str, np.ndarray]) -> dict[str, Any]:
    import torch

    out = {k: torch.from_numpy(np.ascontiguousarray(data[k])) for k in _FED if k in data}
    return out | {"crops": out["crops"].float() / 255}


def predict_torch(model: Any, data: Mapping[str, np.ndarray], batch: int = 256) -> np.ndarray:
    import torch

    model.eval()
    out = []
    with torch.inference_mode():
        for i in range(0, len(data["crops"]), batch):
            part = _tensors({k: data[k][i : i + batch] for k in ("crops", "context")})
            out.append(model(part["crops"], part["context"]).numpy())
    return np.concatenate(out)


def predict_onnx(path: str | pathlib.Path, crops: np.ndarray, context: np.ndarray) -> np.ndarray:
    """Raw outputs from OpenCV, one row at a time: what runs without PyTorch."""
    net = cv2.dnn.readNetFromONNX(np.fromfile(path, np.uint8))
    out = []
    for picture, place in zip(crops, context):
        net.setInput(picture[None].astype(np.float32) / 255, "crops")
        net.setInput(place[None].astype(np.float32), "context")
        out.append(net.forward().reshape(-1).copy())
    return np.array(out).reshape(len(crops), OUTPUTS)


def export(model: Any, path: str | pathlib.Path, crops: np.ndarray, context: np.ndarray) -> dict[str, Any]:
    """Write the ONNX file and raise unless OpenCV answers on real crops as PyTorch does."""
    import torch

    path = pathlib.Path(path)
    model.eval()
    sample = _tensors({"crops": crops[:1], "context": context[:1]})
    torch.onnx.export(
        model, (sample["crops"], sample["context"]), str(path), opset_version=OPSET,
        input_names=["crops", "context"], output_names=["outputs"], dynamo=False,
    )  # fmt: skip
    want = predict_torch(model, {"crops": crops, "context": context})
    error = float(np.abs(predict_onnx(path, crops, context) - want).max())
    if not error < 1e-3:
        raise RuntimeError(f"OpenCV {cv2.__version__} differs from PyTorch by {error:.3g}")
    return {
        "opset": OPSET,
        "onnx_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "opencv_check": {"version": cv2.__version__, "crops": len(crops), "max_abs_error": error},
    }


def train(
    splits: Mapping[str, Mapping[str, np.ndarray]], out_dir: str | pathlib.Path, mode: str, config: TrainConfig = TrainConfig()
) -> dict[str, Any]:
    """Train on `train`, choose the epoch, temperatures, and thresholds on `val`, score `test` once."""
    window_frames(0, mode)
    check_match_splits({k: np.unique(v["match_id"]).tolist() for k, v in splits.items()})
    import torch

    torch.manual_seed(config.seed)
    torch.set_num_threads(config.threads)
    rng = np.random.default_rng(config.seed)
    root = pathlib.Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    data = splits["train"]
    rows = len(data["stored"])
    steps = -(-rows // config.batch)
    model = build_network()
    optimiser = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, config.lr, total_steps=steps * config.epochs, pct_start=0.15)
    best, best_epoch, best_state, history = math.inf, -1, None, []
    start = time.monotonic()
    for epoch in range(config.epochs):
        if time.monotonic() - start > config.time_budget_s:
            break
        model.train()
        order, losses = rng.permutation(rows), []
        for i in range(steps):
            pick = np.sort(order[i * config.batch : (i + 1) * config.batch])
            if len(pick) < 2:
                continue  # BatchNorm needs company
            batch = _tensors(mirror({k: data[k][pick] for k in _FED}, rng.random(len(pick)) < 0.5))
            loss = torch_loss(model(batch["crops"], batch["context"]), batch)
            if not torch.isfinite(loss):
                raise RuntimeError(f"the loss is {loss.item()} in epoch {epoch}")
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimiser.step()
            schedule.step()
            losses.append(loss.item())
        val = loss_parts(predict_torch(model, splits["val"]), splits["val"])
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val": val, "seconds": time.monotonic() - start})
        print(f"{mode} epoch {epoch}: train {np.mean(losses):.3f} val {val['total']:.3f}", flush=True)
        if val["total"] < best:
            best, best_epoch = val["total"], epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if best_state is None:
        raise RuntimeError("no epoch was finished")
    model.load_state_dict(best_state)
    torch.save({"state": best_state, "window_mode": mode}, root / f"{mode}.pt")

    calibration = fit_calibration(predict_torch(model, splits["val"]), splits["val"])
    prior = Prior.fit(data)
    test = splits["test"]
    raw = predict_torch(model, test)
    # Which input carries the score? Give each row the pictures, or the place, of another row.
    other = rng.permutation(len(raw))
    shuffled = {k: score(calibration.apply(predict_torch(model, {**test, k: test[k][other]})), test, calibration.thresholds) for k in ("crops", "context")}
    info = {
        "format": FORMAT,
        "license": LICENSE,
        "window_mode": mode,
        "window": [f - 100 for f in window_frames(100, mode)],
        "crop_position": "telemetry of the anchor frame plus noise, not a video tracker",
        "inputs": {"crops": [1, *_SHAPES["crops"]], "context": list(CONTEXT)},
        "outputs": {"state": list(STATES), "stick_9": list(STICK_9), "stick_xy": ["x", "y"], "buttons": list(BUTTONS)},
        "parameters": sum(p.numel() for p in model.parameters()),
        "config": asdict(config),
        "torch": torch.__version__,
        "best_epoch": best_epoch,
        "stopped_by_budget": len(history) < config.epochs,
        "train_seconds": time.monotonic() - start,
        "history": history,
        "calibration": asdict(calibration),
        "prior": asdict(prior),
        "rows": {k: {"rows": len(v["stored"]), "stored": int(v["stored"].sum()), "matches": len(np.unique(v["match_id"]))} for k, v in splits.items()},
        "test": evaluate(raw, test, prior, calibration),
        "test_with_shuffled_input": shuffled,
    }  # fmt: skip
    info |= export(model, root / f"{mode}.onnx", test["crops"][:32], test["context"][:32])
    (root / f"{mode}_meta.json").write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")
    write_proposals(root / f"{mode}_test_proposals.jsonl", propose(raw, test, mode, calibration))
    return info


# ------------------------------------------------------------------------- command line


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Propose fighter states and inputs from video (Pillar 2).")
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("extract", help="cut paired crops of one split, for both window modes")
    p.add_argument("--manifest", required=True, help="private JSON, see load_manifest")
    p.add_argument("--split", required=True, choices=("train", "val", "test"))
    p.add_argument("--match", help="only this match, so that several can run side by side")
    p.add_argument("--sites", type=int, default=ExtractConfig.sites, help="cameras per match")
    p.add_argument("--out", required=True, help="private or gitignored folder")
    p = commands.add_parser("train", help="train, calibrate, export, and score one window mode")
    p.add_argument("--data", required=True, help="folder written by extract")
    p.add_argument("--window-mode", required=True, choices=WINDOW_MODES)
    p.add_argument("--out", required=True, help="private or gitignored folder")
    p.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    p.add_argument("--threads", type=int, default=TrainConfig.threads)
    p.add_argument("--time-budget", type=float, default=TrainConfig.time_budget_s, help="seconds")
    args = parser.parse_args(argv)
    os.umask(0o077)  # crops are footage
    check_ignored(args.out)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.command == "extract":
        from smash_vl.eval.stage_camera import StageMap

        cv2.setNumThreads(1)
        manifest, splits = load_manifest(args.manifest)
        matches = [m for m in splits[args.split] if args.match in (None, m.match_id)]
        if not matches:
            raise SystemExit(f"{args.match} is not in {args.split}")
        config = ExtractConfig(sites=args.sites, ledge_x=float(manifest.get("ledge_x", ExtractConfig.ledge_x)))
        stage_map = StageMap.load(manifest["stage_map"])
        for match in matches:
            data, stats = extract_match(match, stage_map, config)
            for mode, columns in data.items():
                save_dataset(out / f"{args.split}__{match.match_id}__{mode}.npz", [columns], mode)
            print(json.dumps({"match": match.match_id, "split": args.split, **stats}), flush=True)
        return 0
    data = {
        s: load_dataset(sorted(pathlib.Path(args.data).glob(f"{s}__*__{args.window_mode}.npz")), args.window_mode)
        for s in ("train", "val", "test")
    }
    config = replace(TrainConfig(), epochs=args.epochs, threads=args.threads, time_budget_s=args.time_budget)
    info = train(data, out, args.window_mode, config)
    shown = {k: {n: v for n, v in info["test"][k].items() if n != "rows"} for k in ("model", "prior")}
    print(json.dumps({"best_epoch": info["best_epoch"], "opencv_check": info["opencv_check"], "test": shown}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
