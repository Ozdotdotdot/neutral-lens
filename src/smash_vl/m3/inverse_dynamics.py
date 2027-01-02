"""Propose fighter states and controller inputs from video, for an engine to check (Pillar 2).

    python -m smash_vl.m3.inverse_dynamics extract --manifest M.json --split train --out data/idm
    python -m smash_vl.m3.inverse_dynamics train --data data/idm --out data/idm_run --window-mode offline_bidir
    python -m smash_vl.m3.inverse_dynamics propose game.mp4 --tracker T.onnx --model data/idm_run/offline_vod.onnx --out data/p.jsonl

No picture shows a button. This model only *proposes*: a distribution over inputs for each frame,
with its uncertainty. An engine then replays the proposals, `verify` compares its trajectory with
the one seen in the video, and only the frames that can explain a difference are searched again.
docs/VIDEO-TO-INPUTS-DESIGN.md has the design and the measured numbers.

Three promises that the rest of this file keeps:

- `action[f]` changes `state[f]`, so in `causal` mode nothing from frame `f` or later is an input:
  no picture, no position, no camera. `offline_bidir` looks at `f-2 .. f+2`, `offline_vod` at every
  second frame of `f-2 .. f+8`. Every dataset, model, and proposal carries the mode it was made with.
- An input that the replay did not store is unknown. Its targets are NaN and -1 with
  `stored=False`, and it is in no loss and no score. It never becomes a neutral stick.
- Crops for training are placed with telemetry plus noise. `propose_from_video` never sees telemetry:
  the tracker's own rows place its crops, and where the tracker knows nothing the answer is an
  `Abstention`, not a guess.

Labels are the *mapped command* and left stick of the replay, not raw controller presses.
PyTorch is imported only inside the functions that train or export. The rest works without.
"""

from __future__ import annotations

import argparse
import bisect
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
from typing import TYPE_CHECKING, Any, Callable, Iterable, Literal, Mapping, Protocol, Sequence, get_args

import numpy as np

from smash_vl.schema import Observation, read_jsonl, write_jsonl

try:
    import cv2
except ImportError:  # video/ONNX helpers need OpenCV; closed-loop replay & verification do not
    cv2 = None  # type: ignore[assignment]

if TYPE_CHECKING:
    from smash_vl.geometry import ScreenGeometry

# SSBU fighter status & canonical screen constants (kept in sync with paired_ingest, eval_m3, and readers.tracking).
GUARD_STATUS = frozenset((0x1B, 0x1C, 0x1E))
DEAD_STATUS = 0xB5
STANDBY = 0x1D6
SCREEN = (1280, 720)
SIDES: tuple[Literal["left", "right"], Literal["left", "right"]] = ("left", "right")
HUD_BOXES = [(255, 585, 235, 135), (745, 585, 235, 135), (585, 620, 112, 90), (185, 0, 1080, 70)]


def check_ignored(path: str | pathlib.Path) -> None:
    from smash_vl.m3.pseudo_label import check_ignored as _check_ignored

    _check_ignored(path)

FORMAT = "neutral-lens-inverse-dynamics-v1"
FPS = 60.0
OPSET = 13
LICENSE = "MIT/BSD-3-Clause"

WindowMode = Literal["causal", "offline_bidir", "offline_vod"]
WINDOW_MODES: tuple[str, ...] = get_args(WindowMode)
# Frames whose pictures are seen, relative to the frame of the action.
WINDOW_OFFSETS: dict[str, tuple[int, ...]] = {
    "causal": (-5, -4, -3, -2, -1),
    "offline_bidir": (-2, -1, 0, 1, 2),
    "offline_vod": (-2, 0, 2, 4, 6, 8),  # -33 to +133 ms: a jump squat, a dash, a shield, the swing of an attack
}
FIRST_MODES = ("causal", "offline_bidir")  # what `extract_match` cuts unless told otherwise
MotionMode = Literal["steps", "steps_and_first"]
MOTION_MODES: tuple[str, ...] = get_args(MotionMode)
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
    """The frames whose pictures may be seen when proposing the action of `frame`, in order."""
    if mode not in WINDOW_OFFSETS:
        raise ValueError(f"window mode must be one of {WINDOW_MODES}, got {mode!r}")
    return tuple(frame + k for k in WINDOW_OFFSETS[mode])


def anchor_frame(frame: int, mode: str) -> int:
    """The frame whose position places the crop, and whose state the state head names."""
    window_frames(frame, mode)
    return frame - 1 if mode == "causal" else frame


def frame_channels(crops: Any, motion: str = "steps", *, join: Callable[..., Any] = np.concatenate) -> Any:
    """What the network sees of float crops `(n, frames, h, w)` in 0..1. Works on tensors with `join=torch.cat`.

    The pictures around 0, then each picture minus the one before it. `steps_and_first` adds each
    picture minus the first one of the window, which is from before the action: what has moved since.
    """
    if motion not in MOTION_MODES:
        raise ValueError(f"motion must be one of {MOTION_MODES}, got {motion!r}")
    if isinstance(crops, np.ndarray) and not np.issubdtype(crops.dtype, np.floating):
        raise ValueError("differences of integer pictures wrap around: scale them to 0..1 first")
    parts = [crops - 0.5, crops[:, 1:] - crops[:, :-1]]
    if motion == "steps_and_first":
        parts.append(crops[:, 2:] - crops[:, :1])  # the second picture minus the first is there already
    return join(parts, 1)


def channel_count(mode: str, motion: str) -> int:
    frames = len(window_frames(0, mode))
    return 2 * frames - 1 + (frames - 2) * (motion == "steps_and_first")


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
    """What the video says about one fighter's input in `frame`. `entropy` is in nats.

    From paired data, `frame` counts fight frames and `seat` is the seat of the replay. From
    `propose_from_video`, `frame` is the video frame, and `seat` is 0 for the left side of the HUD and
    1 for the right one: nothing in a video tells more.
    """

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
    provenance: str = "visual"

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


def whole_inputs(stick: np.ndarray, buttons: np.ndarray, coupling: Sequence[float] = ()) -> np.ndarray:
    """Probability of each whole input, `(n, 9 * 32)`: the stick's direction first, then `_COMBOS`.

    Without a `coupling` the stick and each button are independent. They are not in the data: a stored
    input is hardly ever "neutral, and no button", and a grab button sets `shield` too. The coupling is
    the log of how much more often than that each whole input occurs, see `fit_coupling`.
    """
    combos = np.where(_COMBOS == 1, buttons[:, None], 1 - buttons[:, None]).prod(axis=-1)
    joint = (stick[:, :, None] * combos[:, None]).reshape(len(stick), -1)
    if len(coupling):
        joint = joint * np.exp(np.asarray(coupling))
        joint /= np.maximum(joint.sum(axis=1, keepdims=True), 1e-300)
    return joint


def _whole_index(stick_9: np.ndarray, buttons: np.ndarray) -> np.ndarray:
    """Column of `whole_inputs` for stored targets."""
    return stick_9.astype(int) * len(_COMBOS) + buttons.astype(int) @ (1 << np.arange(len(BUTTONS))[::-1])


def fit_coupling(stick_9: np.ndarray, buttons: np.ndarray, pseudo: float = 32.0) -> np.ndarray:
    """Log of how often each whole input occurs over how often it would, were its parts independent.

    Takes stored inputs only. `pseudo` rows of the independent kind are mixed in, so that an input that
    was never seen becomes unlikely but not impossible.
    """
    size = len(STICK_9) * len(_COMBOS)
    if not len(stick_9):
        return np.zeros(size)
    stick = np.bincount(stick_9, minlength=len(STICK_9)) / len(stick_9)
    apart = whole_inputs(stick[None], buttons.mean(axis=0)[None])[0]
    seen = np.bincount(_whole_index(stick_9, buttons), minlength=size)
    return np.log((seen + pseudo * apart + 1e-9) / ((len(stick_9) + pseudo) * apart + 1e-9))


def _top_actions(joint: np.ndarray, k: int) -> list[CandidateAction]:
    """The likeliest whole inputs of one row of `whole_inputs`."""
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
    damage_integer_floor: bool = False  # True when HUD damage readings are floored integers ([obs, obs + 1))


def damage_residual(obs_damage: float, sim_damage: float, *, integer_floor: bool = False) -> float:
    """Distance between observed and simulated damage.

    When `integer_floor=True`, `obs_damage` is a floored integer HUD percentage representing the display
    interval `[obs_damage, obs_damage + 1.0)`: any simulated damage inside that interval has residual `0.0`,
    and anything outside is measured by continuous distance to the nearest endpoint.
    """
    if not (math.isfinite(obs_damage) and math.isfinite(sim_damage)):
        return abs(sim_damage - obs_damage)
    if integer_floor:
        if obs_damage <= sim_damage < obs_damage + 1.0:
            return 0.0
        return min(abs(sim_damage - obs_damage), abs(sim_damage - (obs_damage + 1.0)))
    return abs(sim_damage - obs_damage)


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
        gap = damage_residual(a, b, integer_floor=tolerance.damage_integer_floor) if name == "damage" else abs(a - b)
        if not gap <= getattr(tolerance, name):  # a NaN is a difference
            out[name] = gap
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
    stage_id: str = ""


@dataclass(frozen=True, slots=True)
class ExtractConfig:
    """Pictures are read in a few blocks per match. One camera serves the actions right after it."""

    sites: int = 60  # cameras per match
    blocks: int = 4
    spacing: int = 24  # frames from one camera to the next
    actions: tuple[int, ...] = (1, 4, 7)  # frames after the camera; both fighters, so six crops per camera
    carry: bool = False  # follow the camera to each action with `carry_camera`. Else it is held: several pixels off per frame.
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

    One stage: `{"stage_map", "stage_id", "ledge_x", "allowed_split", "forbidden": [...], "splits": {"train": [{...}]}}`.
    Several: `"stages": {"<id>": {"stage_map", "ledge_x"}}` in place of the first three, and a `stage_id` in each match.
    The time order then holds within each stage. What is returned has `stages` in both cases.
    """
    data = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    if "stages" not in data:
        data["stages"] = {data["stage_id"]: {k: data[k] for k in ("stage_map", "ledge_x") if k in data}}
    only = next(iter(data["stages"])) if len(data["stages"]) == 1 else None
    splits = {
        name: [
            PairedMatch(m["match_id"], *(pathlib.Path(m[k]) for k in ("video", "timing", "state", "labels", "meta")), m.get("stage_id", only))
            for m in rows
        ]
        for name, rows in data["splits"].items()
    }
    everything = list(itertools.chain(*splits.values()))
    if unknown := {m.stage_id for m in everything} - set(data["stages"]):
        raise ValueError(f"matches on stages that the manifest does not describe: {sorted(map(str, unknown))}")
    stage_of = {m.match_id: m.stage_id for m in everything}
    check_match_splits({k: [m.match_id for m in v] for k, v in splits.items()}, data["forbidden"], stage_of)
    for match in everything:
        meta = json.loads(match.meta.read_text(encoding="utf-8"))
        want = (match.match_id, match.stage_id, data["allowed_split"])
        if (meta["match_id"], meta["stage_id"], meta["split"]) != want or meta["status"] != "verified":
            raise ValueError(f"{match.match_id}: its meta.json does not allow this use")
    return data, splits


def check_match_splits(
    splits: Mapping[str, Sequence[str]], forbidden: Iterable[str] = (), stage_of: Mapping[str, str] | None = None
) -> None:
    """Raise unless train, val, and test are apart, in this order in time, and free of held-out matches.

    With `stage_of` the order must hold on each stage by itself: a train match of one stage may then be
    younger than a test match of another.
    """
    if set(splits) - {"train", "val", "test"}:
        raise ValueError(f"unknown splits {sorted(set(splits) - {'train', 'val', 'test'})}")
    numbers = {k: [match_number(m) for m in splits.get(k, ())] for k in ("train", "val", "test")}
    everything = list(itertools.chain(*numbers.values()))
    if len(set(everything)) != len(everything):
        raise ValueError("a match is there twice")
    if held := set(everything) & {match_number(m) for m in forbidden}:
        raise ValueError(f"held-out matches in the manifest: {sorted(held)}")
    groups: dict[str, dict[str, list[int]]] = {}
    for name in numbers:
        for match, number in zip(splits.get(name, ()), numbers[name]):
            groups.setdefault(stage_of[match] if stage_of else "", {}).setdefault(name, []).append(number)
    for stage, group in groups.items():
        order = list(group.values())
        if any(max(a) >= min(b) for a, b in zip(order, order[1:])):
            raise ValueError("train must be before val, and val before test" + f" on stage {stage}" * bool(stage))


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


def _canonical(picture: np.ndarray, geometry: ScreenGeometry | None) -> np.ndarray:
    if geometry is None or geometry.mode == "full":
        return cv2.resize(picture, SCREEN, interpolation=cv2.INTER_AREA)
    matrix = geometry.roi_matrix({"screen": list(SCREEN), "roi": [0, 0, *SCREEN], "scale": 1}, picture.shape)
    return cv2.warpPerspective(picture, matrix, SCREEN, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _read_pictures(
    path: str | pathlib.Path, wanted: Sequence[int], geometry: ScreenGeometry | None = None
) -> Iterable[tuple[int, np.ndarray]]:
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
            yield index, _canonical(picture, geometry)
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


def carry_camera(stage_map: Any, camera: Any, before: np.ndarray, after: np.ndarray, most: int = 400) -> Any | None:
    """The camera of the gray picture `after`, from the one that `stage_map` found in `before` a few frames earlier.

    The game's camera moves several pixels per frame, and `StageMap.locate` takes most of a second. Optical
    flow follows the map's own points instead, and the same robust solver places the camera again. Points
    that do not find their way back, and points on a moving fighter, drop out. `None` if too few are left.
    """
    pixels = camera.project(stage_map.points)
    margin = 4
    usable = ((pixels >= margin) & (pixels < np.array(SCREEN) - margin)).all(axis=1)  # false for a point behind the camera
    for x, y, w, h in HUD_BOXES[:3]:
        usable &= ~((pixels >= (x, y)) & (pixels < (x + w, y + h))).all(axis=1)
    pick = np.flatnonzero(usable)
    if len(pick) > most:
        pick = pick[np.linspace(0, len(pick) - 1, most).astype(int)]
    if not len(pick):
        return None
    start = pixels[pick].astype(np.float32)[:, None]
    how = {"winSize": (21, 21), "maxLevel": 4}
    there, seen, _ = cv2.calcOpticalFlowPyrLK(before, after, start, None, **how)
    back, again, _ = cv2.calcOpticalFlowPyrLK(after, before, there, None, **how)
    good = (seen[:, 0] > 0) & (again[:, 0] > 0) & (np.abs(back - start).max(axis=(1, 2)) < 0.5)
    return stage_map.solve(there[good, 0].astype(float), stage_map.points[pick[good]])


@dataclass(frozen=True, slots=True)
class MatchTruth:
    """Telemetry of one match. Row `f - 1` is fight frame `f`. For training and scoring only."""

    where: np.ndarray  # (frame, seat, xy)
    states: tuple[list[CoarseState], list[CoarseState]]  # per seat
    targets: tuple[ActionTargets, ActionTargets]

    def row(self, frame: int, seat: int) -> dict[str, Any]:
        mine, i = self.targets[seat], frame - 1
        return {"stored": mine.stored[i], "stick_xy": mine.stick_xy[i], "stick_9": mine.stick_9[i], "buttons": mine.buttons[i]}


def load_truth(match: PairedMatch) -> MatchTruth:
    with np.load(match.state, allow_pickle=False) as z:
        state = {k: z[k] for k in ("frame", "x", "y", "status", "situation", "hitstun")}
    with np.load(match.labels, allow_pickle=False) as z:
        same = np.array_equal(z["frame"], state["frame"])
        targets = tuple(ActionTargets.from_commands(*(z[f"seat{s}_{k}"] for k in ("command", "stick", "stored"))) for s in (0, 1))
    if not same or not np.array_equal(state["frame"], np.arange(1, len(state["frame"]) + 1)):
        raise ValueError(f"{match.match_id}: states and labels do not hold the same frames from 1 on")
    names = tuple([coarse_state(*map(float, row)) for row in zip(*(state[k][:, s] for k in ("status", "situation", "hitstun")))] for s in (0, 1))
    return MatchTruth(np.stack([state["x"], state["y"]], axis=-1).astype(float), names, targets)


def extract_match(
    match: PairedMatch, stage_map: Any, config: ExtractConfig = ExtractConfig(), modes: Sequence[str] = FIRST_MODES
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, int]]:
    """Crops and targets of one match for each window mode, on exactly the same actions.

    An action is left out for all modes if one of them cannot show it: no camera, fighter out of the
    picture or out of play. An input that was not stored is no reason: its state still counts.
    Another choice of `modes` keeps cameras and noise, and so the actions, except at the very end.
    """
    rng = np.random.default_rng([config.seed, match_number(match.match_id)])
    video_of = read_timing(match.timing)
    truth = load_truth(match)
    where, names = truth.where, truth.states

    reach = max(config.actions) + max(window_frames(0, m)[-1] for m in modes)
    cameras = [c for c in camera_frames(min(video_of), max(video_of), config, rng) if all(f in video_of for f in range(c - 4, c + reach + 1))]
    needed = {c: sorted({f for a in config.actions for m in modes for f in window_frames(c + a, m)} | {c}) for c in cameras}
    fight_of = {video_of[f]: f for frames in needed.values() for f in frames}
    pictures = _read_pictures(match.video, sorted(fight_of))
    rows: dict[str, list[dict[str, Any]]] = {m: [] for m in modes}
    stats = dict.fromkeys(("cameras", "no_camera", "camera_lost", "crops", "out_of_play", "out_of_picture", "stored"), 0)
    gray: dict[int, np.ndarray] = {}
    colour: dict[int, np.ndarray] = {}
    for c in cameras:
        gray = {f: g for f, g in gray.items() if f >= c - 4}  # a wide window shares pictures with the next camera
        for f in needed[c]:
            while f not in gray:
                index, picture = next(pictures)  # type: ignore[call-overload]
                at = fight_of[index]
                gray[at] = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
                if at in needed:
                    colour[at] = picture
        camera = stage_map.locate(colour.pop(c))
        stats["cameras"] += 1
        if camera is None:
            stats["no_camera"] += 1
            continue
        noise = rng.normal(0, config.noise, (2, 2))  # one error per fighter, the same for all modes
        carried = {c: camera}
        for action, seat in itertools.product((c + a for a in config.actions), (0, 1)):
            if "dead_or_standby" in (names[seat][action - 1], names[seat][action - 2]):  # row = frame - 1
                stats["out_of_play"] += 1
                continue
            made = {}
            anchors = {mode: anchor_frame(action, mode) for mode in modes}
            if config.carry:
                for f in set(anchors.values()) - set(carried):
                    carried[f] = carry_camera(stage_map, camera, gray[c], gray[f])
                if any(carried[f] is None for f in anchors.values()):
                    stats["camera_lost"] += 1
                    continue
            for mode, anchor in anchors.items():
                view = carried[anchor] if config.carry else camera
                own, other = where[anchor - 1, seat] + noise[seat], where[anchor - 1, 1 - seat] + noise[1 - seat]
                centre = view.project(np.array([own + (0, CROP_UP)]))[0]
                if not (0 <= centre[0] < SCREEN[0] and 0 <= centre[1] < SCREEN[1]):
                    break
                opponent = None if names[1 - seat][anchor - 1] == "dead_or_standby" else other
                made[mode] = {
                    "crops": np.stack([crop_fighter(gray[f], centre, view.px_per_unit) for f in window_frames(action, mode)]),
                    "context": context_vector(own, opponent, config.ledge_x, view.px_per_unit),
                    "state": STATES.index(names[seat][anchor - 1]),
                }
            if len(made) < len(modes):
                stats["out_of_picture"] += 1
                continue
            common = {"frame": action, "seat": seat, "t": video_of[action] / FPS, **truth.row(action, seat)}
            for mode in modes:
                rows[mode].append(common | made[mode])
            stats["crops"] += 1
            stats["stored"] += int(common["stored"])
    return {m: _columns(r, match, m) for m, r in rows.items()}, stats


_DTYPES = {
    "crops": np.uint8, "context": np.float32, "state": np.int8, "frame": np.int32, "seat": np.int8, "t": np.float64,
    "stored": bool, "stick_xy": np.float32, "stick_9": np.int8, "buttons": np.int8,
}  # fmt: skip
_SHAPES = {"context": (len(CONTEXT),), "stick_xy": (2,), "buttons": (len(BUTTONS),)}


def crop_shape(mode: str) -> tuple[int, int, int]:
    return len(window_frames(0, mode)), CROP_PX, CROP_PX


def _columns(rows: Sequence[Mapping[str, Any]], match: PairedMatch, mode: str) -> dict[str, np.ndarray]:
    shapes = {**_SHAPES, "crops": crop_shape(mode)}
    out = {k: np.array([r[k] for r in rows], t).reshape(len(rows), *shapes.get(k, ())) for k, t in _DTYPES.items()}
    return out | {"match_id": np.array([match.match_id] * len(rows), str), "stage_id": np.array([match.stage_id] * len(rows), str)}


def save_dataset(path: str | pathlib.Path, parts: Sequence[Mapping[str, np.ndarray]], mode: str) -> None:
    joined = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    if joined["crops"].shape[1:] != crop_shape(mode):
        raise ValueError(f"crops {joined['crops'].shape[1:]} are not those of {mode}")
    np.savez(path, window_mode=np.array(mode), window=np.array(WINDOW_OFFSETS[mode]), **joined)


def load_dataset(paths: Iterable[str | pathlib.Path], mode: str) -> dict[str, np.ndarray]:
    """Join the files of one split. Files of another window mode, or with other frames in it, are refused."""
    parts = []
    for path in paths:
        name = pathlib.Path(path).name
        with np.load(path, allow_pickle=False) as z:
            if str(z["window_mode"]) != mode:
                raise ValueError(f"{name} was made for {z['window_mode']}, not {mode}")
            if "window" in z.files and tuple(z["window"].tolist()) != WINDOW_OFFSETS[mode]:
                raise ValueError(f"{name} holds the frames {z['window'].tolist()}, and {mode} is {WINDOW_OFFSETS[mode]}")
            parts.append({k: z[k] for k in z.files if k not in ("window_mode", "window")})
            parts[-1].setdefault("stage_id", np.full(len(parts[-1]["stored"]), ""))  # files from before there were several
        if parts[-1]["crops"].shape[1:] != crop_shape(mode):
            raise ValueError(f"{name}: crops {parts[-1]['crops'].shape[1:]} are not those of {mode}")
    if not parts:
        raise ValueError(f"no {mode} dataset files")
    return {k: np.concatenate([p.pop(k) for p in parts]) for k in list(parts[0])}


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
    """Temperatures that divide the logits, and the thresholds for a yes. Both come from val only.

    `coupling` ties the stick to the buttons in `whole_inputs`. Its shape comes from train and its
    strength from val. The parts themselves, `apply`, do not feel it.
    """

    state: float = 1.0
    stick_9: float = 1.0
    buttons: tuple[float, ...] = (1.0,) * len(BUTTONS)
    thresholds: tuple[float, ...] = (0.5,) * len(BUTTONS)
    coupling: tuple[float, ...] = ()  # empty, or one number per whole input

    def apply(self, raw: np.ndarray) -> dict[str, np.ndarray]:
        """Probabilities `state`, `stick_9`, `buttons`, and the stick position."""
        out = split_outputs(np.asarray(raw, float))
        return {
            "state": _softmax(out["state"] / self.state),
            "stick_9": _softmax(out["stick_9"] / self.stick_9),
            "stick_xy": np.clip(out["stick_xy"], -1, 1),
            "buttons": _sigmoid(out["buttons"] / np.array(self.buttons)),
        }


def fit_calibration(raw: np.ndarray, data: Mapping[str, np.ndarray], coupling: Sequence[float] = ()) -> Calibration:
    """Fit on val. A `coupling` from train is used as strongly as makes the whole inputs of val likeliest, or not at all."""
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
    fitted = Calibration(
        softmax_t(out["state"], data["state"]),
        softmax_t(out["stick_9"][stored], data["stick_9"][stored]),
        tuple(temperatures),
        tuple(thresholds),
    )
    if not len(coupling) or not stored.any():
        return fitted
    p, truth = fitted.apply(np.asarray(raw)[stored]), _whole_index(data["stick_9"][stored], data["buttons"][stored])

    def surprise(strength: float) -> float:
        joint = whole_inputs(p["stick_9"], p["buttons"], strength * np.asarray(coupling))
        return -float(np.log(np.clip(joint[np.arange(len(truth)), truth], 1e-12, None)).mean())

    strength = min(np.linspace(0, 1.5, 31), key=surprise)
    return replace(fitted, coupling=tuple((strength * np.asarray(coupling)).tolist()) if strength else ())


def propose(
    raw: np.ndarray, data: Mapping[str, np.ndarray], mode: str, calibration: Calibration = Calibration(), *, top_k: int = 5
) -> list[ActionProposal]:
    """One proposal per row. Only ids, frames, and times are read from `data`, never a target."""
    p = calibration.apply(raw)
    joint = whole_inputs(p["stick_9"], p["buttons"], calibration.coupling)
    entropy = _entropy(joint)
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
                top_k_actions=_top_actions(joint[i], top_k),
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
    coupling: tuple[float, ...] = ()  # with it, `whole_inputs` of this prior are the whole inputs of train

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
            tuple(fit_coupling(data["stick_9"][stored], data["buttons"][stored]).tolist()),
        )

    def predict(self, rows: int) -> dict[str, np.ndarray]:
        return {k: np.tile(getattr(self, a), (rows, 1)) for k, a in (("state", "state"), ("stick_9", "stick_9"), ("stick_xy", "stick_median"), ("buttons", "buttons"))}


def _joint_rank(p: Mapping[str, np.ndarray], data: Mapping[str, np.ndarray], stored: np.ndarray, coupling: Sequence[float]) -> np.ndarray:
    """How many whole inputs were thought likelier than the true one, per stored row."""
    joint = whole_inputs(p["stick_9"][stored], p["buttons"][stored], coupling)
    truth = _whole_index(data["stick_9"][stored], data["buttons"][stored])
    return (joint > joint[np.arange(len(joint)), truth][:, None]).sum(axis=1)


def button_onset_metrics(
    p: Mapping[str, np.ndarray],
    data: Mapping[str, np.ndarray],
    thresholds: Sequence[float] = (0.5,) * len(BUTTONS),
    covered: np.ndarray | None = None,
) -> dict[str, dict[str, Any]]:
    """Score first frames of button presses (`0 -> 1` transitions) under strict consecutive-stored masking.

    A row `i` enters button `k`'s candidate onset pool only when both `frame[i]` and `frame[i] - 1` exist
    for the same `(match_id, seat)`, both have `stored=True`, and `buttons[prev, k] == 0`. Held frames
    (`1 -> 1`) and gaps (`f != prev + 1` or unstored predecessor) are excluded so held inputs or missing
    frames never invent false onsets.
    """
    stored = np.asarray(data["stored"], bool)
    known = np.ones(len(stored), bool) if covered is None else np.asarray(covered, bool)
    frames = np.asarray(data["frame"], np.int64)
    seats = np.asarray(data["seat"], np.int64)
    matches = data["match_id"]
    buttons = np.asarray(data["buttons"], np.int8)
    probs = np.where(known[:, None], np.asarray(p["buttons"], float), -1.0)

    groups: dict[tuple[Any, int], list[int]] = {}
    for idx in range(len(stored)):
        groups.setdefault((str(matches[idx]), int(seats[idx])), []).append(idx)

    cand_idx: list[list[int]] = [[] for _ in BUTTONS]
    onset_hits_1f: list[list[bool]] = [[] for _ in BUTTONS]
    for idxs in groups.values():
        idxs.sort(key=lambda i: int(frames[i]))
        by_frame = {int(frames[i]): i for i in idxs}
        for pos in range(1, len(idxs)):
            cur, prev = idxs[pos], idxs[pos - 1]
            if not (stored[cur] and stored[prev]) or int(frames[cur]) != int(frames[prev]) + 1:
                continue
            f = int(frames[cur])
            for k in range(len(BUTTONS)):
                if buttons[prev, k] != 0:
                    continue
                cand_idx[k].append(cur)
                if buttons[cur, k] == 1:
                    hit = any(
                        (j := by_frame.get(nf)) is not None and probs[j, k] >= thresholds[k]
                        for nf in (f - 1, f, f + 1)
                    )
                    onset_hits_1f[k].append(hit)

    out: dict[str, dict[str, Any]] = {}
    for k, name in enumerate(BUTTONS):
        idx_arr = np.asarray(cand_idx[k], np.int64)
        if len(idx_arr) == 0:
            out[name] = {"candidates": 0, "onsets": 0, "f1": None, "pr_auc": None, "within_1f_recall": None}
            continue
        q = probs[idx_arr, k]
        y = buttons[idx_arr, k]
        onsets = int((y == 1).sum())
        out[name] = {
            "candidates": int(len(idx_arr)),
            "onsets": onsets,
            "f1": _f1(q >= thresholds[k], y == 1),
            "pr_auc": average_precision(q, y),
            "within_1f_recall": float(np.mean(onset_hits_1f[k])) if onset_hits_1f[k] else None,
        }
    return out


def score(
    p: Mapping[str, np.ndarray],
    data: Mapping[str, np.ndarray],
    thresholds: Sequence[float] = (0.5,) * len(BUTTONS),
    covered: np.ndarray | None = None,
    coupling: Sequence[float] = (),
) -> dict[str, Any]:
    """Every metric for one set of probabilities. Inputs count where they were stored, states everywhere.
    Only the ranks of whole inputs feel the `coupling`.

    Rows outside `covered` had no answer, and count as wrong: no state, no direction, and no button,
    ranked behind every row with an answer. What needs an answer, `mae` and `ece`, is then `None`.
    For the scores of the answers alone, pass only the rows that have one.
    """
    stored = data["stored"]
    known = np.ones(len(stored), bool) if covered is None else np.asarray(covered, bool)
    whole = bool(known.all())
    state, way = np.where(known, p["state"].argmax(axis=1), -1), np.where(known, p["stick_9"].argmax(axis=1), -1)[stored]
    truth, stick, pressed = data["state"], data["stick_9"][stored], data["buttons"][stored]
    out: dict[str, Any] = {
        "rows": len(stored),
        "stored_rows": int(stored.sum()),
        "state": {
            "accuracy": masked_mean(state == truth, np.ones(len(truth), bool)),
            "macro_f1": macro_f1(state, truth),
            "ece": expected_calibration_error(p["state"].max(axis=1), state == truth) if whole else None,
            "f1": {STATES[k]: _f1(state == k, truth == k) for k in np.unique(truth)},
            "support": {STATES[k]: int((truth == k).sum()) for k in np.unique(truth)},
        },
    }
    if not stored.any():
        return out
    ranks = np.where(known[stored], _joint_rank(p, data, stored, coupling), len(STICK_9) * len(_COMBOS))
    out["stick"] = {
        "accuracy_9": float((way == stick).mean()),
        "macro_f1_9": macro_f1(way, stick),
        "mae": float(np.abs(p["stick_xy"][stored] - data["stick_xy"][stored]).mean()) if whole else None,
        "ece": expected_calibration_error(p["stick_9"][stored].max(axis=1), way == stick) if whole else None,
    }
    out["buttons"] = {}
    for k, name in enumerate(BUTTONS):
        q, y = np.where(known, p["buttons"][:, k], -1.0)[stored], pressed[:, k]
        out["buttons"][name] = {
            "positives": int(y.sum()),
            "f1": _f1(q >= thresholds[k], y == 1),
            "pr_auc": average_precision(q, y),
            "ece": expected_calibration_error(q, y) if whole else None,
        }
    if {"frame", "seat", "match_id"} <= set(data):
        out["button_onsets"] = button_onset_metrics(p, data, thresholds, known)
    out["whole_input"] = {f"top_{k}": float((ranks < k).mean()) for k in (1, 5, 20)}
    return out


def evaluate(raw: np.ndarray, data: Mapping[str, np.ndarray], prior: Prior, calibration: Calibration) -> dict[str, Any]:
    """The model beside its priors. F1 of a prior is the better of never and always pressing.

    `prior_whole` names the commonest whole inputs of train, and `prior` those that would be common if
    the stick and the buttons were independent: the weaker one of the two. Nothing else differs.
    """
    guess, never = prior.predict(len(raw)), (0.0,) * len(BUTTONS)

    def parts(column: str) -> dict[str, Any]:
        rows = {name: data[column] == name for name in np.unique(data[column]).tolist()}
        return {
            n: score(calibration.apply(raw[r]), {k: v[r] for k, v in data.items()}, calibration.thresholds, None, calibration.coupling)
            for n, r in rows.items()
        }

    return {
        "model": score(calibration.apply(raw), data, calibration.thresholds, None, calibration.coupling),
        "ece_before_calibration": {
            k: v["ece"] for k, v in score(Calibration().apply(raw), data).items() if k in ("state", "stick")
        },
        "whole_input_uncoupled": score(calibration.apply(raw), data).get("whole_input"),
        "prior": score(guess, data, never),
        "prior_whole": score(guess, data, never, None, prior.coupling).get("whole_input"),
        "per_match": parts("match_id"),
        "per_stage": parts("stage_id") if "stage_id" in data else {},
    }


# --------------------------------------------------------------------- network, training


BACKBONES = ("conv4", "res_conv")


@dataclass(frozen=True, slots=True)
class TrainConfig:
    epochs: int = 16
    batch: int = 64
    lr: float = 1.5e-3
    weight_decay: float = 1e-2
    threads: int = 4
    seed: int = 0
    motion: str = "steps"  # one of MOTION_MODES
    backbone: str = "conv4"  # "conv4" (original 322k) or "res_conv" (deeper residual CNN, same ONNX I/O)
    positive_weight: float = 1.0  # weight of a pressed button in the loss. Its probability stays that of the data.
    shift: int = 0  # most pixels by which a training crop is moved, each way: a tracker never stands still
    hide_opponent: float = 0.0  # share of rows trained as if the opponent were not found, as a tracker often reports
    photometric_jitter: bool = False  # brightness/contrast jitter on training crops for dark stages & HDMI transfer
    time_budget_s: float = 300.0  # no new epoch begins after this, and the metadata say so: the rate is then still high


def build_network(mode: str = "offline_bidir", motion: str = "steps", backbone: str = "conv4") -> Any:
    """`InverseDynamicsNet`: gray crops in, seen with `frame_channels`, and one row of `OUTPUTS` out."""
    if backbone not in BACKBONES:
        raise ValueError(f"backbone must be one of {BACKBONES}, got {backbone!r}")
    import torch
    from torch import nn

    def step(a: int, b: int) -> Any:
        return nn.Sequential(nn.Conv2d(a, b, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU())

    class _ResStage(nn.Module):
        def __init__(self, a: int, b: int) -> None:
            super().__init__()
            self.down = nn.Sequential(nn.Conv2d(a, b, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU())
            self.conv1 = nn.Sequential(nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU())
            self.conv2 = nn.Sequential(nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b))
            self.act = nn.ReLU()

        def forward(self, x: Any) -> Any:
            h = self.down(x)
            return self.act(h + self.conv2(self.conv1(h)))

    class InverseDynamicsNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            in_ch = channel_count(mode, motion)
            if backbone == "res_conv":
                self.eye = nn.Sequential(_ResStage(in_ch, 48), _ResStage(48, 64), _ResStage(64, 96), _ResStage(96, 128), nn.Flatten())
                self.look = nn.Sequential(nn.Dropout(0.25), nn.Linear(128 * (CROP_PX // 16) ** 2, 192), nn.ReLU())
                self.place = nn.Sequential(nn.Linear(len(CONTEXT), 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU())
                self.trunk = nn.Sequential(nn.Dropout(0.25), nn.Linear(256, 192), nn.ReLU())
                dim = 192
            else:
                self.eye = nn.Sequential(step(in_ch, 32), step(32, 48), step(48, 64), step(64, 96), nn.Flatten())
                self.look = nn.Sequential(nn.Dropout(0.3), nn.Linear(96 * (CROP_PX // 16) ** 2, 128), nn.ReLU())
                self.place = nn.Sequential(nn.Linear(len(CONTEXT), 32), nn.ReLU())
                self.trunk = nn.Sequential(nn.Dropout(0.3), nn.Linear(160, 128), nn.ReLU())
                dim = 128
            self.state, self.stick_9 = nn.Linear(dim, len(STATES)), nn.Linear(dim, len(STICK_9))
            self.stick_xy, self.buttons = nn.Linear(dim, 2), nn.Linear(dim, len(BUTTONS))

        def forward(self, crops: Any, context: Any) -> Any:
            seen = self.look(self.eye(frame_channels(crops, motion, join=torch.cat)))
            y = self.trunk(torch.cat([seen, self.place(context)], 1))
            return torch.cat([self.state(y), self.stick_9(y), torch.tanh(self.stick_xy(y)), self.buttons(y)], 1)

    return InverseDynamicsNet()


def torch_loss(raw: Any, batch: Mapping[str, Any], positive_weight: float = 1.0) -> Any:
    """`loss_parts(...)["total"]` in PyTorch. Rows without a stored input are taken out before any sum.

    With a `positive_weight` the presses pull harder. The loss then sees each logit moved by the log of
    the weight, which is just what the weight does to the odds: the least loss is still at the true ones.
    """
    import torch
    from torch.nn import functional

    out, stored = split_outputs(raw), batch["stored"]
    total = LOSS_WEIGHTS["state"] * functional.cross_entropy(out["state"], batch["state"].long())
    if stored.any():
        total = total + LOSS_WEIGHTS["stick_9"] * functional.cross_entropy(out["stick_9"][stored], batch["stick_9"][stored].long())
        total = total + LOSS_WEIGHTS["stick_xy"] * (out["stick_xy"][stored] - batch["stick_xy"][stored]).abs().mean()
        total = total + LOSS_WEIGHTS["buttons"] * functional.binary_cross_entropy_with_logits(
            out["buttons"][stored] + math.log(positive_weight), batch["buttons"][stored].float(),
            pos_weight=torch.tensor(float(positive_weight)),
        )  # fmt: skip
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


def shift_crops(data: Mapping[str, np.ndarray], by: np.ndarray) -> dict[str, np.ndarray]:
    """Crops as if they had been cut `by` (n, 2) pixels further right and down. All pictures of a window move alike."""
    crops, line = data["crops"], np.arange(CROP_PX)
    x, y = (np.clip(line + by[:, k : k + 1], 0, CROP_PX - 1) for k in (0, 1))
    n, t = np.arange(len(crops))[:, None, None, None], np.arange(crops.shape[1])[None, :, None, None]
    return {**data, "crops": crops[n, t, y[:, None, :, None], x[:, None, None, :]]}


def hide_opponent(data: Mapping[str, np.ndarray], hide: np.ndarray) -> dict[str, np.ndarray]:
    """The rows in `hide` with the context of a fighter whose opponent was not found."""
    context = data["context"].copy()
    context[np.ix_(hide, [CONTEXT.index(k) for k in ("opponent_dx", "opponent_dy", "opponent_seen")])] = 0
    return {**data, "context": context}


def photometric_jitter_crops(data: Mapping[str, np.ndarray], rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Apply consistent per-window brightness/contrast jitter to uint8 crops for dark-stage & HDMI transfer."""
    crops = data["crops"].astype(np.float32)
    n = len(crops)
    gain = rng.uniform(0.75, 1.25, size=(n, 1, 1, 1)).astype(np.float32)
    bias = rng.uniform(-22.0, 22.0, size=(n, 1, 1, 1)).astype(np.float32)
    jittered = np.clip(crops * gain + bias, 0.0, 255.0).round().astype(np.uint8)
    return {**data, "crops": jittered}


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


def _onnx_runner(content: bytes) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    net = cv2.dnn.readNetFromONNX(np.frombuffer(content, np.uint8))

    def run(crops: np.ndarray, context: np.ndarray) -> np.ndarray:
        out = []
        for picture, place in zip(crops, context):
            net.setInput(picture[None].astype(np.float32) / 255, "crops")
            net.setInput(place[None].astype(np.float32), "context")
            out.append(net.forward().reshape(-1).copy())
        return np.array(out).reshape(len(crops), OUTPUTS)

    return run


def predict_onnx(path: str | pathlib.Path, crops: np.ndarray, context: np.ndarray) -> np.ndarray:
    """Raw outputs from OpenCV, one row at a time: what runs without PyTorch."""
    return _onnx_runner(pathlib.Path(path).read_bytes())(crops, context)


@dataclass(frozen=True, slots=True)
class ProposalModel:
    """A trained model as `propose_from_video` needs it. Any function from uint8 crops and context will do."""

    run: Callable[[np.ndarray, np.ndarray], np.ndarray]  # (n, frames, 64, 64), (n, len(CONTEXT)) -> (n, OUTPUTS)
    window_mode: str
    calibration: Calibration = Calibration()
    version: str = FORMAT

    def __post_init__(self) -> None:
        window_frames(0, self.window_mode)

    @classmethod
    def from_onnx(cls, path: str | pathlib.Path, meta_path: str | pathlib.Path | None = None) -> ProposalModel:
        """Read the ONNX file and the JSON that `train` wrote beside it, and refuse any disagreement."""
        path = pathlib.Path(path)
        meta = json.loads(pathlib.Path(meta_path or path.with_name(f"{path.stem}_meta.json")).read_text(encoding="utf-8"))
        if meta["format"] != FORMAT:
            raise ValueError(f"model format {meta['format']!r} is not {FORMAT!r}")
        mode = meta["window_mode"]
        window_frames(0, mode)
        if tuple(meta["window"]) != WINDOW_OFFSETS[mode]:
            raise ValueError(f"the model was trained on the frames {meta['window']}, and {mode} is {WINDOW_OFFSETS[mode]}")
        shapes = {"crops": [1, *crop_shape(mode)], "context": list(CONTEXT)}
        names = {"state": list(STATES), "stick_9": list(STICK_9), "stick_xy": ["x", "y"], "buttons": list(BUTTONS)}
        if meta["inputs"] != shapes or meta["outputs"] != names:
            raise ValueError("the model has other inputs or outputs than this code")
        content = path.read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        if digest != meta["onnx_sha256"]:
            raise ValueError(f"the metadata describe another model than {path.name}")
        c = {k: tuple(v) if isinstance(v, list) else v for k, v in meta["calibration"].items()}
        return cls(_onnx_runner(content), mode, Calibration(**c), f"{FORMAT}+{digest[:12]}")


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
    if config.motion not in MOTION_MODES or not config.positive_weight > 0:
        raise ValueError(f"motion must be one of {MOTION_MODES}, and positive_weight above 0")
    if config.backbone not in BACKBONES:
        raise ValueError(f"backbone must be one of {BACKBONES}, got {config.backbone!r}")
    stage_of = {m: s for v in splits.values() if "stage_id" in v for m, s in zip(v["match_id"].tolist(), v["stage_id"].tolist())}
    check_match_splits({k: np.unique(v["match_id"]).tolist() for k, v in splits.items()}, (), stage_of or None)
    import torch

    torch.manual_seed(config.seed)
    torch.set_num_threads(config.threads)
    rng = np.random.default_rng(config.seed)
    root = pathlib.Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    data = splits["train"]
    rows = len(data["stored"])
    steps = -(-rows // config.batch)
    model = build_network(mode, config.motion, config.backbone)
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
            part = mirror({k: data[k][pick] for k in _FED}, rng.random(len(pick)) < 0.5)
            if config.shift:
                part = shift_crops(part, rng.integers(-config.shift, config.shift + 1, (len(pick), 2)))
            if config.hide_opponent:
                part = hide_opponent(part, rng.random(len(pick)) < config.hide_opponent)
            if config.photometric_jitter:
                part = photometric_jitter_crops(part, rng)
            batch = _tensors(part)
            loss = torch_loss(model(batch["crops"], batch["context"]), batch, config.positive_weight)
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
    torch.save({"state": best_state, "window_mode": mode, "window": list(WINDOW_OFFSETS[mode]), "motion": config.motion}, root / f"{mode}.pt")

    prior = Prior.fit(data)
    calibration = fit_calibration(predict_torch(model, splits["val"]), splits["val"], prior.coupling)
    test = splits["test"]
    raw = predict_torch(model, test)
    # Which input carries the score? Give each row the pictures, or the place, of another row.
    other = rng.permutation(len(raw))
    shuffled = {k: score(calibration.apply(predict_torch(model, {**test, k: test[k][other]})), test, calibration.thresholds, None, calibration.coupling) for k in ("crops", "context")}
    info = {
        "format": FORMAT,
        "license": LICENSE,
        "window_mode": mode,
        "window": list(WINDOW_OFFSETS[mode]),
        "anchor": anchor_frame(0, mode),
        "motion": config.motion,
        "channels": channel_count(mode, config.motion),
        "crop_position": "telemetry of the anchor frame plus noise, not a video tracker",
        "inputs": {"crops": [1, *crop_shape(mode)], "context": list(CONTEXT)},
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


# ---------------------------------------------------------------- from video, end to end


class TrackingReader(Protocol):
    """`HybridTrackingReader`, or anything that gives the rows of `observe_tracking`."""

    geometry: ScreenGeometry

    def observe(self, frames: Iterable[tuple[int, float, np.ndarray]], *, source_id: str | None = None) -> Iterable[Observation]: ...


@dataclass(frozen=True, slots=True)
class VideoPlacement:
    """How tracker rows place a crop. The stage's width is a fact about the stage, not about the match."""

    ledge_x: float = ExtractConfig().ledge_x
    tag_up: float = 16.0  # stage units from the feet to the point that the tracker reports
    max_gap: int = 6  # frames between two tracked pictures that may be bridged
    max_blink: int = 8  # frames between two sightings with none in between: one missed picture at 15 per second
    min_stage_confidence: float = 0.2  # a stage width that the reader only assumed stays below


OFF_SCREEN = "fighter off screen"


@dataclass(frozen=True, slots=True)
class TrackedFrame:
    """One frame of the tracker, in canonical pixels. A string in place of numbers says why there are none."""

    frame: int
    t: float
    stage: np.ndarray | str  # middle x, height of the deck, pixels per stage unit
    fighters: tuple[np.ndarray | str, np.ndarray | str]  # left and right: the point above the head


def tracked_frames(rows: Iterable[Observation], placement: VideoPlacement = VideoPlacement()) -> list[TrackedFrame]:
    """`stage_ledges` and `fighter_pos` rows, joined by frame. Only values that a row calls known are used."""
    frames: dict[int, dict[str, Any]] = {}
    for row in rows:
        entry = frames.setdefault(row.frame, {"t": row.t})
        known = row.value is not None and row.status in ("ok", "weak")
        if row.field == "stage_ledges":
            entry["stage"] = "stage unknown"
            if known and (row.confidence or 0.0) < placement.min_stage_confidence:
                entry["stage"] = "stage width only assumed"
            elif known:
                (x0, y0), (x1, y1) = row.value["left_ledge"], row.value["right_ledge"]
                entry["stage"] = np.array([(x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / (2 * placement.ledge_x)])
        elif row.field == "fighter_pos":
            entry[row.screen_side] = "fighter unknown"
            if known:
                entry[row.screen_side] = OFF_SCREEN if row.value["offscreen"] else np.array([row.value["x"], row.value["y"]], float)
    return [
        TrackedFrame(f, e["t"], e.get("stage", "stage unknown"), tuple(e.get(side, "fighter unknown") for side in SIDES))
        for f, e in sorted(frames.items())
    ]


def _between(a: np.ndarray | str, b: np.ndarray | str, share: float) -> np.ndarray | str:
    if isinstance(a, str) or isinstance(b, str):
        return a if isinstance(a, str) else b
    return a + share * (b - a)


def _over_a_blink(
    now: np.ndarray | str, tracked: Sequence[TrackedFrame], i: int, anchor: int, seat: int | None, max_blink: int
) -> np.ndarray | str:
    """`now`, or if that is unknown, the place on the line between the last sighting and the next one.

    It is the stage's place if `seat` is `None`. `i` is the last tracked frame up to the anchor. Whoever
    is off the screen was seen to be there: nothing is drawn across that.
    """
    if not isinstance(now, str) or now == OFF_SCREEN:
        return now
    ends = []
    for steps in (range(i, -1, -1), range(i + 1, len(tracked))):
        for k in steps:
            value = tracked[k].stage if seat is None else tracked[k].fighters[seat]
            if not isinstance(value, str):
                ends.append((tracked[k].frame, value))
                break
            if value == OFF_SCREEN or abs(tracked[k].frame - anchor) > max_blink:
                return now
    if len(ends) < 2 or ends[1][0] - ends[0][0] > max_blink:
        return now
    (f0, a), (f1, b) = ends
    return a + (anchor - f0) / (f1 - f0) * (b - a)


@dataclass(frozen=True, slots=True)
class Placed:
    """Where one crop goes, and what the model is told about the place."""

    centre: np.ndarray
    px_per_unit: float
    context: np.ndarray


def place_crop(tracked: Sequence[TrackedFrame], frame: int, seat: int, mode: str, placement: VideoPlacement = VideoPlacement()) -> Placed | str:
    """The crop for the action of `frame`, from tracker rows alone, or the reason why there is none.

    A frame between two tracked ones lies on the line between them, if both are known. So does the stage
    or a fighter that the tracker missed for a single picture (`max_blink`). In causal mode the later
    one must not be used: the last one at or before the anchor frame stands for it.
    """
    anchor = anchor_frame(frame, mode)
    i = bisect.bisect_right(tracked, anchor, key=lambda k: k.frame) - 1
    if i < 0:
        return "no tracked picture"
    a = tracked[i]
    if a.frame == anchor or mode == "causal":
        if anchor - a.frame > placement.max_gap:
            return "no tracked picture"
        stage, points = a.stage, a.fighters
    else:
        if i + 1 == len(tracked) or tracked[i + 1].frame - a.frame > placement.max_gap:
            return "no tracked picture"
        b = tracked[i + 1]
        share = (anchor - a.frame) / (b.frame - a.frame)
        stage = _between(a.stage, b.stage, share)
        points = tuple(_between(p, q, share) for p, q in zip(a.fighters, b.fighters))
    if mode != "causal":
        stage = _over_a_blink(stage, tracked, i, anchor, None, placement.max_blink)
        points = tuple(_over_a_blink(p, tracked, i, anchor, k, placement.max_blink) for k, p in enumerate(points))
    own, other = points[seat], points[1 - seat]
    if isinstance(own, str):
        return own
    if isinstance(stage, str):
        return stage
    middle, deck, scale = stage

    def feet(point: np.ndarray) -> np.ndarray:
        return np.array([point[0] - middle, deck - point[1]]) / scale - (0, placement.tag_up)

    centre = own + (0, (placement.tag_up - CROP_UP) * scale)
    if not (0 <= centre[0] < SCREEN[0] and 0 <= centre[1] < SCREEN[1]):
        return "fighter outside the picture"
    opponent = None if isinstance(other, str) else feet(other)
    return Placed(centre, float(scale), context_vector(feet(own), opponent, placement.ledge_x, scale))


@dataclass(frozen=True, slots=True)
class Abstention:
    """A frame without a proposal, and why. It says nothing about the input, least of all "neutral"."""

    source_id: str
    seat: int
    frame: int
    t: float
    window_mode: str
    abstained: str


@dataclass(slots=True)
class VideoProposals:
    """The answer for each asked frame and fighter: a visual proposal, or an abstention (with optional prior fallback)."""

    proposals: list[ActionProposal]
    abstentions: list[Abstention]

    @property
    def coverage(self) -> float:
        visual = sum(p.provenance == "visual" for p in self.proposals)
        return visual / max(1, visual + len(self.abstentions))

    def summary(self) -> dict[str, Any]:
        why = [a.abstained for a in self.abstentions]
        visual = sum(p.provenance == "visual" for p in self.proposals)
        fallbacks = len(self.proposals) - visual
        out: dict[str, Any] = {
            "asked": visual + len(why),
            "proposals": visual,
            "coverage": self.coverage,
            "abstained": {k: why.count(k) for k in sorted(set(why))},
        }
        if fallbacks:
            out["prior_fallbacks"] = fallbacks
        return out

    def write(self, path: str | pathlib.Path) -> int:
        rows = [*self.proposals, *(asdict(a) for a in self.abstentions)]
        return write_jsonl(path, sorted(rows, key=lambda r: (r["frame"], r["seat"]) if isinstance(r, dict) else (r.frame, r.seat)))

    @classmethod
    def read(cls, path: str | pathlib.Path) -> VideoProposals:
        rows = read_jsonl(path)
        return cls(
            [ActionProposal.from_dict(r) for r in rows if "abstained" not in r],
            [Abstention(**r) for r in rows if "abstained" in r],
        )


def _prior_proposal(
    prior: Prior,
    *,
    source_id: str,
    seat: int,
    frame: int,
    t: float,
    window_mode: WindowMode,
    model_version: str,
    top_k: int,
) -> ActionProposal:
    """Build one explicitly marked low-confidence prior fallback `ActionProposal` for an abstained frame."""
    st = np.asarray(prior.state, float)
    sk = np.asarray(prior.stick_9, float)
    bt = np.asarray(prior.buttons, float)
    joint = whole_inputs(sk[None], bt[None], prior.coupling)[0]
    return ActionProposal(
        source_id=source_id,
        seat=seat,
        frame=frame,
        t=t,
        window_mode=window_mode,
        state=STATES[int(st.argmax())],
        state_frame=anchor_frame(frame, window_mode),
        state_probs={k: float(v) for k, v in zip(STATES, st)},
        stick_probs={k: float(v) for k, v in zip(STICK_9, sk)},
        stick_xy=(float(prior.stick_median[0]), float(prior.stick_median[1])),
        button_probs={k: float(v) for k, v in zip(BUTTONS, bt)},
        top_k_actions=_top_actions(joint, top_k),
        entropy=float(_entropy(joint)),
        model_version=f"{model_version}+prior_fallback",
        provenance="prior_fallback",
    )


def propose_from_observations(
    video: str | pathlib.Path,
    rows: Iterable[Observation],
    model: ProposalModel,
    *,
    source_id: str,
    geometry: ScreenGeometry | None = None,
    action_frames: Iterable[int] | None = None,
    placement: VideoPlacement = VideoPlacement(),
    top_k: int = 5,
    batch: int = 64,
    fallback_prior: Prior | None = None,
) -> VideoProposals:
    """The second half of `propose_from_video`, for rows that a tracker has written before."""
    tracked = tracked_frames(rows, placement)
    capture = cv2.VideoCapture(str(video))
    fps, length = capture.get(cv2.CAP_PROP_FPS), int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    if abs(fps - FPS) > 1:
        raise ValueError(f"the windows are made for {FPS:.0f} pictures per second, and this video has {fps:.4g}")
    asked = sorted(set((k.frame for k in tracked) if action_frames is None else action_frames))
    out = VideoProposals([], [])
    mode = model.window_mode
    first = tracked[0] if tracked else TrackedFrame(0, 0.0, "", ("", ""))

    def seconds(frame: int) -> float:
        near = tracked[max(0, bisect.bisect_right(tracked, frame, key=lambda k: k.frame) - 1)] if tracked else first
        return near.t + (frame - near.frame) / fps

    def abstain(frame: int, seat: int, why: str) -> None:
        ts = seconds(frame)
        out.abstentions.append(Abstention(source_id, seat, frame, ts, mode, why))
        if fallback_prior is not None:
            out.proposals.append(
                _prior_proposal(
                    fallback_prior,
                    source_id=source_id,
                    seat=seat,
                    frame=frame,
                    t=ts,
                    window_mode=mode,  # type: ignore[arg-type]
                    model_version=model.version,
                    top_k=top_k,
                )
            )

    places: dict[int, list[tuple[int, Placed]]] = {}  # by action frame
    for frame in asked:
        window = window_frames(frame, mode)
        for seat in (0, 1):
            place = "window leaves the video" if window[0] < 0 or window[-1] >= length else place_crop(tracked, frame, seat, mode, placement)
            if isinstance(place, str):
                abstain(frame, seat, place)
            else:
                places.setdefault(frame, []).append((seat, place))

    waiting: list[tuple[int, int, np.ndarray, np.ndarray]] = []

    def answer() -> None:
        if waiting:
            raw = model.run(np.stack([w[2] for w in waiting]), np.stack([w[3] for w in waiting]))
            keys = {"frame": [w[0] for w in waiting], "seat": [w[1] for w in waiting]}
            keys |= {"t": [seconds(w[0]) for w in waiting], "match_id": [source_id] * len(waiting)}
            for p in propose(raw, keys, mode, model.calibration, top_k=top_k):
                p.model_version = model.version
                out.proposals.append(p)
            waiting.clear()

    pictures = iter(_read_pictures(video, sorted({f for a in places for f in window_frames(a, mode)}), geometry))
    gray: dict[int, np.ndarray] = {}
    broken = False
    for frame, fighters in places.items():
        window = window_frames(frame, mode)
        gray = {f: g for f, g in gray.items() if f >= window[0]}
        while not broken and window[-1] not in gray:
            try:
                index, picture = next(pictures)
            except ValueError:  # a damaged end: the container promised more pictures than it holds
                broken = True
            else:
                gray[index] = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
        for seat, place in fighters:
            if broken and any(f not in gray for f in window):
                abstain(frame, seat, "picture cannot be read")
                continue
            crops = np.stack([crop_fighter(gray[f], place.centre, place.px_per_unit) for f in window])
            waiting.append((frame, seat, crops, place.context))
        if len(waiting) >= batch:
            answer()
    answer()
    return out


def propose_from_video(
    video: str | pathlib.Path,
    reader: TrackingReader,
    model: ProposalModel,
    *,
    source_id: str,
    sample_fps: float = 15.0,
    action_frames: Iterable[int] | None = None,
    placement: VideoPlacement = VideoPlacement(),
    top_k: int = 5,
    fallback_prior: Prior | None = None,
) -> VideoProposals:
    """Inputs of both fighters from the pictures of a video and nothing else.

    The tracker reads `sample_fps` pictures per second, and its rows place the crops. Asked are the
    tracked frames, or `action_frames` (video frames). No stage map, no telemetry, and no timing table
    is an argument here, and none can be: where the tracker is blind, the answer is an `Abstention`.
    A reader that has seen another video before must not be used again.
    """
    from smash_vl.dataset.builder import iter_sampled_frames

    rows = list(reader.observe(iter_sampled_frames(video, sample_fps), source_id=source_id))
    return propose_from_observations(
        video, rows, model, source_id=source_id, geometry=reader.geometry, action_frames=action_frames, placement=placement, top_k=top_k, fallback_prior=fallback_prior
    )  # fmt: skip


def align_proposals(proposals: Iterable[ActionProposal], frames: np.ndarray, seats: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Probabilities for given rows as `score` takes them, and which rows have any. The others hold zeros."""
    found = {(p.frame, p.seat): p for p in proposals}
    out = {"state": np.zeros((len(frames), len(STATES))), "stick_9": np.zeros((len(frames), len(STICK_9))),
           "stick_xy": np.zeros((len(frames), 2)), "buttons": np.zeros((len(frames), len(BUTTONS)))}  # fmt: skip
    covered = np.zeros(len(frames), bool)
    for i, key in enumerate(zip(np.asarray(frames).tolist(), np.asarray(seats).tolist())):
        if (p := found.get(key)) is not None:
            covered[i] = True
            out["state"][i], out["stick_9"][i] = list(p.state_probs.values()), list(p.stick_probs.values())
            out["stick_xy"][i], out["buttons"][i] = p.stick_xy, list(p.button_probs.values())
    return out, covered


# ------------------------------------------------------------------------- command line


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Propose fighter states and inputs from video (Pillar 2).")
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("extract", help="cut paired crops of one split, on the same actions for each window mode")
    p.add_argument("--manifest", required=True, help="private JSON, see load_manifest")
    p.add_argument("--split", required=True, choices=("train", "val", "test"))
    p.add_argument("--match", help="only this match, so that several can run side by side")
    p.add_argument("--sites", type=int, default=ExtractConfig().sites, help="cameras per match")
    p.add_argument("--noise", type=float, nargs=2, default=ExtractConfig().noise, help="error of the place in stage units, x and y")
    p.add_argument("--actions", type=int, nargs="+", default=list(ExtractConfig().actions), help="frames after each camera to cut")
    p.add_argument("--carry-camera", action="store_true", help="follow the camera from the solved picture to each action")
    p.add_argument("--window-modes", nargs="+", choices=WINDOW_MODES, default=list(FIRST_MODES))
    p.add_argument("--out", required=True, help="private or gitignored folder")
    p = commands.add_parser("train", help="train, calibrate, export, and score one window mode")
    p.add_argument("--data", required=True, help="folder written by extract")
    p.add_argument("--window-mode", required=True, choices=WINDOW_MODES)
    p.add_argument("--out", required=True, help="private or gitignored folder")
    p.add_argument("--epochs", type=int, default=TrainConfig().epochs)
    p.add_argument("--threads", type=int, default=TrainConfig().threads)
    p.add_argument("--motion", choices=MOTION_MODES, default=TrainConfig().motion, help="frame differences that the network sees")
    p.add_argument("--backbone", choices=BACKBONES, default=TrainConfig().backbone, help="CNN backbone architecture (conv4 or res_conv)")
    p.add_argument("--positive-weight", type=float, default=TrainConfig().positive_weight, help="weight of pressed buttons in the loss")
    p.add_argument("--shift", type=int, default=TrainConfig().shift, help="most pixels by which training crops are moved")
    p.add_argument("--hide-opponent", type=float, default=TrainConfig().hide_opponent, help="share of rows trained without the opponent")
    p.add_argument("--photometric-jitter", action="store_true", help="brightness/contrast jitter on training crops")
    p.add_argument("--time-budget", type=float, default=TrainConfig().time_budget_s, help="seconds")
    p = commands.add_parser("propose", help="proposals for a whole video, from its pictures alone")
    p.add_argument("video")
    p.add_argument("--tracker", required=True, help="ONNX model with fighter and ledge classes, for HybridTrackingReader")
    p.add_argument("--model", required=True, help="ONNX model written by train, with its _meta.json beside it")
    p.add_argument("--ledge-x", type=float, default=VideoPlacement().ledge_x, help="half the width of the stage, in stage units")
    p.add_argument("--crop", help="gameplay box 'x,y,w,h'")
    p.add_argument("--source-id", required=True, help="name of the video in the rows")
    p.add_argument("--threads", type=int, default=1, help="for the tracker's network")
    p.add_argument("--out", required=True, help="JSONL file in a private or gitignored folder")
    args = parser.parse_args(argv)
    os.umask(0o077)  # crops are footage
    check_ignored(args.out)
    out = pathlib.Path(args.out)
    if args.command == "propose":
        from smash_vl.geometry import ScreenGeometry
        from smash_vl.readers.learned_tracking import HybridTrackingReader, LearnedDetector

        detector = LearnedDetector.from_onnx(args.tracker, threads=args.threads)
        geometry = ScreenGeometry.from_crop(args.crop) if args.crop else ScreenGeometry.full()
        reader = HybridTrackingReader(geometry, fighters=detector, stage=detector)
        model = ProposalModel.from_onnx(args.model)
        found = propose_from_video(args.video, reader, model, source_id=args.source_id, placement=VideoPlacement(ledge_x=args.ledge_x))
        found.write(out)
        print(json.dumps(found.summary(), indent=1))
        return 0
    out.mkdir(parents=True, exist_ok=True)
    if args.command == "extract":
        from smash_vl.eval.stage_camera import StageMap

        cv2.setNumThreads(1)
        manifest, splits = load_manifest(args.manifest)
        matches = [m for m in splits[args.split] if args.match in (None, m.match_id)]
        if not matches:
            raise SystemExit(f"{args.match} is not in {args.split}")
        config = ExtractConfig(sites=args.sites, noise=tuple(args.noise), actions=tuple(args.actions), carry=args.carry_camera)
        maps: dict[str, Any] = {}
        for match in matches:
            stage = manifest["stages"][match.stage_id]
            if match.stage_id not in maps:
                maps[match.stage_id] = StageMap.load(stage["stage_map"])
            here = replace(config, ledge_x=float(stage.get("ledge_x", config.ledge_x)))
            data, stats = extract_match(match, maps[match.stage_id], here, args.window_modes)
            for mode, columns in data.items():
                save_dataset(out / f"{args.split}__{match.match_id}__{mode}.npz", [columns], mode)
            print(json.dumps({"match": match.match_id, "stage": match.stage_id, "split": args.split, **stats}), flush=True)
        return 0
    data = {
        s: load_dataset(sorted(pathlib.Path(args.data).glob(f"{s}__*__{args.window_mode}.npz")), args.window_mode)
        for s in ("train", "val", "test")
    }
    config = replace(
        TrainConfig(), epochs=args.epochs, threads=args.threads, time_budget_s=args.time_budget,
        motion=args.motion, backbone=args.backbone, positive_weight=args.positive_weight,
        hide_opponent=args.hide_opponent, shift=args.shift, photometric_jitter=args.photometric_jitter,
    )  # fmt: skip
    info = train(data, out, args.window_mode, config)
    shown = {k: {n: v for n, v in info["test"][k].items() if n != "rows"} for k in ("model", "prior")}
    print(json.dumps({"best_epoch": info["best_epoch"], "opencv_check": info["opencv_check"], "test": shown}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
