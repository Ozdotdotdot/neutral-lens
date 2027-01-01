"""Replay proposed inputs in an engine, find where the video disagrees, and search only there (Pillar 2).

    result = ClosedLoopReconstructor(engine).reconstruct(proposals, observations)
    result.write_jsonl("inputs.jsonl")

`inverse_dynamics` proposes an input for each frame from pictures. Many of them are wrong. This file
closes the loop: it runs the first guesses in a deterministic engine, compares every frame with what
the video readers saw, goes back to a checkpoint before the first difference, tries other inputs
there, and moves on. No engine is part of this repository. `SimulatorBackend` is what one must offer.

Four promises that the rest of this file keeps:

- What was not seen is no evidence. A blind frame neither starts a search nor confirms an input. When
  sight returns after a gap and the fighter is elsewhere, the whole gap is searched.
- Nothing is called verified that the engine does not reproduce. A window without an answer within the
  tolerance and the step budget is `unresolved`, with the best residual that was found.
- The final numbers come from one uninterrupted replay of the final inputs, not from the pieces of the
  search. If that replay differs from the pieces, the engine does not restore its state, and we raise.
- A reproduced video does not prove the inputs. It proves inputs that look the same within the
  tolerance. Frames where another tried input also passed are marked `ambiguous`.

Only Python and NumPy are used. The same arguments always give the same result.
"""

from __future__ import annotations

import math
import pathlib
from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from itertools import zip_longest
from typing import Any, Callable, Iterable, Iterator, Literal, Mapping, NamedTuple, Protocol, Sequence, get_args

import numpy as np

from smash_vl.m3.inverse_dynamics import (
    BUTTONS,
    STATES,
    STICK_9,
    STICK_DEAD,
    ActionProposal,
    DiscrepancyWindow,
    Tolerance,
    TracePoint,
    VerificationFeedback,
    damage_residual,
    verify,
)
from smash_vl.schema import read_jsonl, write_jsonl

FORMAT = "neutral-lens-closed-loop-v1"

Provenance = Literal["proposal_top1", "verified_retry", "unresolved", "abstained_fill"]
PROVENANCES: tuple[str, ...] = get_args(Provenance)
StopReason = Literal["cleared", "no_candidate_cleared", "window_budget", "total_budget", "not_searched"]

_DIAGONAL = math.sqrt(0.5)
_STICK_XY = dict(
    zip(STICK_9, [(0.0, 0.0), (1.0, 0.0), (_DIAGONAL,) * 2, (0.0, 1.0), (-_DIAGONAL, _DIAGONAL), (-1.0, 0.0), (-_DIAGONAL,) * 2, (0.0, -1.0), (_DIAGONAL, -_DIAGONAL)])
)
_STICK_DEAD = STICK_DEAD / 127  # a full tilt is sent as 127, and the game calls less than `STICK_DEAD` neutral
_UNPROPOSED_PRESS = 0.1  # chance of a button in a frame without a proposal: about the base rate of the pilot
_HUGE = 1e6  # residual of a NaN
_UNSEEN, _AGREES, _DIFFERS = 0, 1, 2


# --------------------------------------------------------------------------- the engine


def stick_zone(x: float, y: float) -> str:
    """The one of `STICK_9` that the game's dead zone and the angle give for a tilt of -1 to 1 on each axis."""
    if not (abs(x) <= 1 and abs(y) <= 1):  # false for NaN as well
        raise ValueError(f"no such input: the stick at {(x, y)}")
    x, y = (0.0 if abs(v) < _STICK_DEAD else v for v in (x, y))
    return STICK_9[1 + round(math.atan2(y, x) / (math.pi / 4)) % 8] if x or y else "neutral"


@dataclass(frozen=True, slots=True)
class SimAction:
    """The complete input of one fighter in one frame. Buttons are held, not newly pressed.

    `stick` is a direction at full tilt, unless `tilt` says where the stick really is. See `tilted`.
    """

    stick: str = "neutral"
    buttons: tuple[str, ...] = ()  # always in the order of `BUTTONS`
    tilt: tuple[float, float] | None = None  # `None` for the full tilt, so that equal inputs are equal

    def __post_init__(self) -> None:
        if self.stick not in _STICK_XY or not set(self.buttons) <= set(BUTTONS):
            raise ValueError(f"no such input: {self.stick!r} with {self.buttons!r}")
        object.__setattr__(self, "buttons", tuple(b for b in BUTTONS if b in self.buttons))
        if self.tilt is not None:
            x, y = self.tilt
            if (zone := stick_zone(x, y)) != self.stick:
                raise ValueError(f"no such input: the stick at {(x, y)} is {zone}, not {self.stick}")
            full = zone == "neutral" or (x, y) == _STICK_XY[zone]
            object.__setattr__(self, "tilt", None if full else (float(x), float(y)))

    @classmethod
    def tilted(cls, x: float, y: float, buttons: Iterable[str] = ()) -> SimAction:
        """The stick at a place of its own, -1 to 1 on each axis: `tilted(0.45, 0)` walks where `right` dashes."""
        return cls(stick_zone(x, y), tuple(buttons), (x, y))

    @property
    def stick_xy(self) -> tuple[float, float]:
        return self.tilt or _STICK_XY[self.stick]


JointAction = tuple[SimAction, ...]


class FighterFrame(NamedTuple):
    """One fighter at the end of one frame, in the units of the observations. `None`: the engine does not say."""

    x: float
    y: float
    state: str | None = None  # one of `STATES`
    damage: float | None = None
    stocks: int | None = None


class SimFrame(NamedTuple):
    """The end of one simulated frame: one entry per fighter, in the order of the actions."""

    fighters: tuple[FighterFrame, ...]


class SimulatorBackend(Protocol):
    """What an engine must offer: three methods, for one fighter or for two.

    - `step` plays one frame. It gets one `SimAction` per reconstructed fighter, as a tuple in the
      order of `seats`. A fighter who is not reconstructed is the engine's own business.
    - `snapshot` returns everything that the next frames depend on, random numbers included. Later
      steps must not change what it returned, and it is restored many times.
    - The same snapshot and the same actions must give exactly the same frames.
    """

    def snapshot(self) -> Any: ...

    def restore(self, state: Any) -> None: ...

    def step(self, action: JointAction) -> SimFrame: ...


@dataclass(slots=True)
class CallbackBackend:
    """Three functions of a foreign engine as a `SimulatorBackend`.

    `encode` turns one `SimAction` into the engine's own input, `decode` the engine's answer into one
    `FighterFrame` per fighter. The engine's step gets the encoded inputs as separate arguments.

        CallbackBackend(env.save_state, env.load_state, env.advance, encode=to_pad, decode=read_fighters)
    """

    save: Callable[[], Any]
    load: Callable[[Any], None]
    advance: Callable[..., Any]
    encode: Callable[[SimAction], Any] = lambda action: action
    decode: Callable[[Any], Iterable[FighterFrame]] = lambda answer: answer

    def snapshot(self) -> Any:
        return self.save()

    def restore(self, state: Any) -> None:
        self.load(state)

    def step(self, action: JointAction) -> SimFrame:
        return SimFrame(tuple(self.decode(self.advance(*map(self.encode, action)))))


class BackendError(RuntimeError):
    """The engine broke its contract: the same state and inputs gave other frames."""


# ---------------------------------------------------------------------------- the video


@dataclass(frozen=True, slots=True)
class VideoObservationFrame:
    """What the readers saw of one fighter at the end of one frame. `None` was not seen.

    `x` and `y` must be in the engine's coordinates: see `moved`. With `visible=False` the tracker
    abstained, and any place, state, or number here is only its last guess.
    """

    frame: int
    seat: int = 0
    x: float | None = None
    y: float | None = None
    coarse_state: str | None = None
    damage_pct: float | None = None
    stocks: int | None = None
    visible: bool = True
    state_confidence: float | None = None  # below `VerifierConfig.min_state_confidence` the state is not used

    def __post_init__(self) -> None:
        if self.coarse_state is not None and self.coarse_state not in STATES:
            raise ValueError(f"no such state: {self.coarse_state!r}")

    def moved(self, dx: float = 0.0, dy: float = 0.0, scale: float = 1.0) -> VideoObservationFrame:
        """In other coordinates: `scale * x + dx`, `scale * y + dy`."""
        return replace(self, x=None if self.x is None else scale * self.x + dx, y=None if self.y is None else scale * self.y + dy)


@dataclass(frozen=True, slots=True)
class VerifierConfig:
    """Residuals are counted in tolerances, so the weights compare like with like."""

    tolerance: Tolerance = Tolerance()
    lookback_frames: int = 8  # searched before the last frame that agreed. Doubled at each new attempt.
    max_lookback_frames: int = 60  # a longer blind gap is searched only in its last part
    horizon_frames: int = 12  # replayed after the difference, to tell a cure from a coincidence
    confirm_frames: int = 3  # frames after the difference that must agree too
    beam_width: int = 3
    beam_rounds: int = 5  # changes that can be combined in one attempt
    top_k_candidates: int = 5
    max_retries_per_window: int = 3  # attempts. They share the window's steps evenly.
    max_candidates_per_round: int = 50  # for each member of the beam
    max_start_points: int = 12  # frames of one window where a change may begin
    max_sim_steps_per_window: int = 15_000
    max_total_sim_steps: int = 1_000_000  # everything counts: first replay, search, and final replay
    prior_weight: float = 0.05  # per nat of the proposal
    change_nats: float = 1.0  # price of each newly moved stick or button: inputs are held, not redrawn
    pos_weight: float = 1.0
    state_weight: float = 1.5
    damage_weight: float = 1.0
    stock_weight: float = 3.0
    min_state_confidence: float = 0.0
    min_improvement: float = 0.1  # an unresolved window takes the best attempt only if it is this much better
    ignore_lone_outliers: bool = True  # a difference that the seen frames before and after deny is a reader's slip
    abstention_safe: bool = True  # False trusts the values of frames that are not `visible`. For comparison only.
    stick_levels: tuple[float, ...] = ()  # tilts between neutral and full that are tried on each axis. See `stick_grid`.
    partial_nats: float = 3.0  # price per frame of a stick that is full on neither axis: about 1 of 20 stored ones
    use_proposed_tilt: bool = False  # try the proposal's own `stick_xy` too, and lean its diagonals the way it points
    try_rest: bool = False  # try "nothing at all" in every window, whatever the proposals say
    rest_nats: float | None = None  # the most that a frame without any input may cost. `None`: what the proposal says.
    stick_affinity_nats: float = 0.0  # penalty per unit L2 distance from the proposal's `stick_xy` (applied after `rest_nats`)
    stick_smoothness_nats: float = 0.0  # penalty per unit L2 stick change between adjacent frames (including window exit)
    tie_break_slack: float = 0.0  # among candidates within this residual of the best, prefer lower prior cost
    cross_seat_proximity: float | None = None  # include opponent edits when min 2D seat distance in window is <= this

    @classmethod
    def analog(cls, **changes: Any) -> VerifierConfig:
        """Sticks between neutral and full, and a search that prefers to stand still and to hold on.

        The default searches full tilts only. That is what an engine needs whose fighters know no others.
        """
        return cls(**{"stick_levels": (0.45,), "use_proposed_tilt": True, "try_rest": True, "rest_nats": 1.0, "change_nats": 3.0,
                      "max_candidates_per_round": 80, **changes})  # fmt: skip

    @classmethod
    def analog_guided(cls, **changes: Any) -> VerifierConfig:
        """`analog()` plus proposal-affinity, stick-smoothness, integer-floor HUD damage, and proximity cross-seat edits.

        Among trajectories with nearly equal mismatch, prefers sticks close to the inverse-dynamics proposal's
        `(lx, ly)` and smooth across adjacent frames rather than arbitrary mixed-axis tilts. Enables integer-floor
        HUD damage matching and close-quarters two-fighter cross-seat coordination.
        """
        return cls.analog(
            **{
                "tolerance": Tolerance(damage_integer_floor=True),
                "stick_affinity_nats": 2.0,
                "stick_smoothness_nats": 1.5,
                "tie_break_slack": 2.0,
                "cross_seat_proximity": 25.0,
                **changes,
            }
        )

    def __post_init__(self) -> None:
        if not all(_STICK_DEAD <= v < 1 for v in self.stick_levels):
            raise ValueError("stick_levels must lie between the dead zone and 1")
        if any(not math.isfinite(v) or v < 0 for v in (self.stick_affinity_nats, self.stick_smoothness_nats, self.tie_break_slack)):
            raise ValueError("stick_affinity_nats, stick_smoothness_nats, and tie_break_slack must be finite and non-negative")
        if self.cross_seat_proximity is not None and (not math.isfinite(self.cross_seat_proximity) or self.cross_seat_proximity < 0):
            raise ValueError("cross_seat_proximity must be finite and non-negative")
        for name in ("lookback_frames", "horizon_frames", "beam_width", "beam_rounds", "top_k_candidates", "max_retries_per_window",
                     "max_candidates_per_round", "max_start_points", "max_sim_steps_per_window", "max_total_sim_steps"):  # fmt: skip
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1")
        if not 0 <= self.confirm_frames <= self.horizon_frames or self.max_lookback_frames < self.lookback_frames:
            raise ValueError("needs 0 <= confirm_frames <= horizon_frames and lookback_frames <= max_lookback_frames")
        if min(self.tolerance.x, self.tolerance.y, self.tolerance.damage) <= 0:
            raise ValueError("tolerances must be positive")


def stick_grid(levels: Sequence[float] = ()) -> tuple[SimAction, ...]:
    """Every stick that is tried: `STICK_9` at full tilt, then each axis at each level, alone and with the other.

    `(0.45,)` gives 25. Among them are `(1, 0.45)` and its like, and these matter more than the half tilts: a
    diagonal at full tilt has 0.71 on each axis, which is too little to dash and enough to jump with the stick.
    """
    axis = (0.0, *levels, 1.0)
    signed = [s * v for v in axis for s in ((1,) if v == 0 else (1, -1))]
    partial = [SimAction.tilted(x, y) for x in signed for y in signed if {abs(x), abs(y)} & set(levels)]
    return tuple(dict.fromkeys([*map(SimAction, STICK_9), *partial]))


# --------------------------------------------------------------------------- the answer


def _pair(value: Sequence[float] | None) -> tuple[float, float] | None:
    return None if value is None else (value[0], value[1])


@dataclass(frozen=True, slots=True)
class ReconstructedInput:
    """The chosen input of one fighter in one frame, and what speaks for it.

    `proposal_top1`: the first guess, not contradicted. `verified_retry`: found by the search, and the
    replay then agreed with the video. `unresolved`: the replay differs from the video around here.
    `abstained_fill`: there was no proposal, and the input before it was held on.
    """

    seat: int
    frame: int
    stick: str
    buttons: tuple[str, ...]
    provenance: Provenance
    observed: bool  # the video showed something to compare in this very frame
    ambiguous: bool  # another tried input passed as well. False does not mean that there is none.
    tilt: tuple[float, float] | None = None  # as in `SimAction`

    @property
    def action(self) -> SimAction:
        return SimAction(self.stick, self.buttons, self.tilt)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ReconstructedInput:
        return cls(**{**data, "buttons": tuple(data["buttons"]), "tilt": _pair(data.get("tilt"))})


@dataclass(frozen=True, slots=True)
class TrajectoryMetrics:
    """A replay against what was seen. `None` where there was nothing to compare."""

    compared_frames: int
    position_mae: float | None  # mean distance in stage units
    position_p95: float | None
    position_max: float | None
    x_mae: float | None
    y_mae: float | None
    state_accuracy: float | None
    damage_match: float | None  # share within the tolerance
    stock_match: float | None
    divergent_frames: int
    divergence_count: int  # windows of `verify`, and spans with other stocks


@dataclass(frozen=True, slots=True)
class Edit:
    """One change to the inputs of `start` to `stop`. `stick=None` leaves the stick alone."""

    motif: Literal["hold_stick", "press", "release", "candidate", "shift", "tilt", "rest"]
    seat: int
    start: int
    stop: int  # inclusive
    stick: str | None = None
    press: tuple[str, ...] = ()
    release: tuple[str, ...] = ()
    tilt: tuple[float, float] | None = None  # of `stick`

    def apply(self, action: SimAction) -> SimAction:
        buttons = tuple(b for b in BUTTONS if b in self.press or (b in action.buttons and b not in self.release))
        return SimAction(self.stick, buttons, self.tilt) if self.stick else SimAction(action.stick, buttons, action.tilt)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Edit:
        return cls(**{**data, "press": tuple(data["press"]), "release": tuple(data["release"]), "tilt": _pair(data.get("tilt"))})


@dataclass(slots=True)
class RetryRecord:
    """One searched window. Residuals are weighted sums over `search_from` to `horizon_to`, without the prior."""

    seat: int
    window: DiscrepancyWindow
    search_from: int
    search_to: int  # inclusive
    horizon_to: int  # inclusive
    attempts: int
    candidates_tried: int
    sim_steps: int
    residual_before: float
    residual_after: float
    accepted: bool  # the difference is gone and stayed away for `confirm_frames`
    stop_reason: StopReason
    alternatives: int  # other tried inputs that passed as well
    edits: list[Edit]  # what was changed. Of an unresolved window: the best attempt, if it was worth it.

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RetryRecord:
        return cls(**{**data, "window": DiscrepancyWindow.from_dict(data["window"]), "edits": [Edit.from_dict(e) for e in data["edits"]]})


@dataclass(slots=True)
class ReconstructionResult:
    source_id: str
    seats: tuple[int, ...]
    first_frame: int
    last_frame: int
    reconstructed_inputs: list[ReconstructedInput]  # by frame, then seat
    open_loop_metrics: dict[int, TrajectoryMetrics]  # per seat
    closed_loop_metrics: dict[int, TrajectoryMetrics]
    feedback: dict[int, VerificationFeedback]  # `verify` on the final replay, nothing left out
    retry_log: list[RetryRecord]
    outliers: list[tuple[int, int]]  # (seat, frame) of differences in the final replay that count as slips of a reader
    sim_steps: int
    budget_exhausted: bool
    format: str = FORMAT

    @property
    def unresolved(self) -> list[RetryRecord]:
        return [r for r in self.retry_log if not r.accepted]

    @property
    def fully_verified(self) -> bool:
        """No frame is unresolved, and every fighter was seen at least once."""
        return all(m.compared_frames for m in self.closed_loop_metrics.values()) and not any(
            i.provenance == "unresolved" for i in self.reconstructed_inputs
        )

    def summary(self) -> dict[str, Any]:
        """Everything but the inputs and the log."""
        count = Counter(i.provenance for i in self.reconstructed_inputs)
        return {
            "format": self.format,
            "source_id": self.source_id,
            "seats": list(self.seats),
            "first_frame": self.first_frame,
            "last_frame": self.last_frame,
            "fully_verified": self.fully_verified,
            "provenance": {p: count[p] for p in PROVENANCES},
            "windows": len(self.retry_log),
            "windows_unresolved": len(self.unresolved),
            "sim_steps": self.sim_steps,
            "budget_exhausted": self.budget_exhausted,
            "open_loop_metrics": {str(s): asdict(m) for s, m in self.open_loop_metrics.items()},
            "closed_loop_metrics": {str(s): asdict(m) for s, m in self.closed_loop_metrics.items()},
            "feedback": {str(s): f.to_dict() for s, f in self.feedback.items()},
            "outliers": [list(o) for o in self.outliers],
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.summary(),
            "reconstructed_inputs": [asdict(i) for i in self.reconstructed_inputs],
            "retry_log": [asdict(r) for r in self.retry_log],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ReconstructionResult:
        def metrics(name: str) -> dict[int, TrajectoryMetrics]:
            return {int(s): TrajectoryMetrics(**m) for s, m in data[name].items()}

        return cls(
            source_id=data["source_id"],
            seats=tuple(data["seats"]),
            first_frame=data["first_frame"],
            last_frame=data["last_frame"],
            reconstructed_inputs=[ReconstructedInput.from_dict(i) for i in data["reconstructed_inputs"]],
            open_loop_metrics=metrics("open_loop_metrics"),
            closed_loop_metrics=metrics("closed_loop_metrics"),
            feedback={int(s): VerificationFeedback.from_dict(f) for s, f in data["feedback"].items()},
            retry_log=[RetryRecord.from_dict(r) for r in data["retry_log"]],
            outliers=[(s, f) for s, f in data["outliers"]],
            sim_steps=data["sim_steps"],
            budget_exhausted=data["budget_exhausted"],
            format=data["format"],
        )

    def write_jsonl(self, path: str | pathlib.Path) -> int:
        """The summary, then one row per input, then one per searched window. Each row names its `kind`."""
        rows = [{"kind": "summary", **self.summary()}]
        rows += [{"kind": "input", **asdict(i)} for i in self.reconstructed_inputs]
        rows += [{"kind": "retry", **asdict(r)} for r in self.retry_log]
        return write_jsonl(path, rows)

    @classmethod
    def read_jsonl(cls, path: str | pathlib.Path) -> ReconstructionResult:
        by_kind: dict[str, list[dict[str, Any]]] = {"summary": [], "input": [], "retry": []}
        for row in read_jsonl(path):
            by_kind[row.pop("kind")].append(row)
        (summary,) = by_kind["summary"]
        return cls.from_dict({**summary, "reconstructed_inputs": by_kind["input"], "retry_log": by_kind["retry"]})


# --------------------------------------------------------------------------- comparison


def _number(value: float | None) -> float | None:
    return None if value is None or not math.isfinite(value) else float(value)


def usable(row: VideoObservationFrame, config: VerifierConfig = VerifierConfig()) -> FighterFrame | None:
    """What of an observation may be compared, or `None`. The only place that decides about abstentions."""
    if config.abstention_safe and not row.visible:
        return None
    sure = row.state_confidence is None or row.state_confidence >= config.min_state_confidence
    seen = FighterFrame(_number(row.x), _number(row.y), row.coarse_state if sure else None, _number(row.damage_pct), row.stocks)  # type: ignore[arg-type]
    return None if all(v is None for v in seen) else seen


def _bend(r: float) -> float:
    """Square up to one tolerance, then a logarithm: far away still counts more than near, but not everything."""
    return r * r if r <= 1 else 1 + 2 * math.log(r)


def _residual(seen: FighterFrame | None, run: FighterFrame, c: VerifierConfig) -> tuple[float, int]:
    """Weighted residual of one fighter in one frame, and whether `verify` would call it a difference."""
    if seen is None:
        return 0.0, _UNSEEN
    total, away, known = 0.0, False, False
    for name, a, b, limit, weight in (
        ("x", seen.x, run.x, c.tolerance.x, c.pos_weight),
        ("y", seen.y, run.y, c.tolerance.y, c.pos_weight),
        ("damage", seen.damage, run.damage, c.tolerance.damage, c.damage_weight),
    ):
        if a is None or b is None:
            continue
        known = True
        gap = damage_residual(a, b, integer_floor=c.tolerance.damage_integer_floor) if name == "damage" else abs(a - b)
        inside = gap <= limit
        away |= not inside
        total += weight * _bend(gap / limit if gap < _HUGE * limit else _HUGE)  # a NaN is huge
    for a, b, weight in ((seen.state, run.state, c.state_weight), (seen.stocks, run.stocks, c.stock_weight)):
        if a is None or b is None:
            continue
        known = True
        if a != b:
            away = True
            total += weight
    return total, (_DIFFERS if away else _AGREES) if known else _UNSEEN


def _points(rows: Iterable[tuple[int, FighterFrame | None]]) -> list[TracePoint]:
    return [TracePoint(f, *(row[:4] if row else ())) for f, row in rows]


def _spans(frames: Iterable[int], gap: int) -> list[tuple[int, int]]:
    """First and last frame of each run with at most `gap` missing frames inside."""
    out: list[tuple[int, int]] = []
    for f in frames:
        if out and f - out[-1][1] - 1 <= gap:
            out[-1] = (out[-1][0], f)
        else:
            out.append((f, f))
    return out


def trajectory_metrics(
    run: Mapping[int, FighterFrame], observations: Iterable[VideoObservationFrame], config: VerifierConfig = VerifierConfig()
) -> TrajectoryMetrics:
    """Score one fighter's replay, by frame, against observations of the same fighter."""
    pairs = [(o.frame, s, run[o.frame]) for o in sorted(observations, key=lambda o: o.frame) if o.frame in run and (s := usable(o, config))]
    flags = {f: _residual(s, r, config)[1] for f, s, r in pairs}
    dx = np.array([abs(s.x - r.x) for _, s, r in pairs if s.x is not None])
    dy = np.array([abs(s.y - r.y) for _, s, r in pairs if s.y is not None])
    far = np.array([math.hypot(s.x - r.x, s.y - r.y) for _, s, r in pairs if s.x is not None and s.y is not None])

    def share(name: str, limit: float | None = None) -> float | None:
        both = [(a, b) for _, s, r in pairs if (a := getattr(s, name)) is not None and (b := getattr(r, name)) is not None]
        if not both:
            return None
        if limit is None:
            return float(np.mean([a == b for a, b in both]))
        if name == "damage":
            return float(np.mean([damage_residual(a, b, integer_floor=config.tolerance.damage_integer_floor) <= limit for a, b in both]))
        return float(np.mean([abs(a - b) <= limit for a, b in both]))

    def mean(values: np.ndarray) -> float | None:
        return float(values.mean()) if len(values) else None

    return TrajectoryMetrics(
        compared_frames=sum(v != _UNSEEN for v in flags.values()),
        position_mae=mean(far),
        position_p95=float(np.percentile(far, 95)) if len(far) else None,
        position_max=float(far.max()) if len(far) else None,
        x_mae=mean(dx),
        y_mae=mean(dy),
        state_accuracy=share("state"),
        damage_match=share("damage", config.tolerance.damage),
        stock_match=share("stocks"),
        divergent_frames=sum(v == _DIFFERS for v in flags.values()),
        divergence_count=len(_spans((f for f, v in flags.items() if v == _DIFFERS), config.tolerance.merge_gap)),
    )


# ---------------------------------------------------------------------------- the search


class _OutOfSteps(Exception):
    pass


@dataclass(slots=True, eq=False)
class _Node:
    """One tried sequence of a window. Lists hold one entry per frame from the window's start."""

    edits: tuple[Edit, ...]
    actions: list[JointAction]
    prior: float
    frames: list[SimFrame] = field(default_factory=list)
    seen: list[float] = field(default_factory=list)  # residual up to and including this frame
    flags: list[tuple[int, ...]] = field(default_factory=list)  # per seat
    passed: bool = False

    @property
    def residual(self) -> float:
        return self.seen[-1]

    @property
    def cost(self) -> float:
        return self.seen[-1] + self.prior


class _Prior:
    """The proposals of one fighter as a price for every input, in nats. No proposal: any stick is as good."""

    def __init__(self, proposals: Mapping[int, ActionProposal], frames: range, config: VerifierConfig = VerifierConfig()) -> None:
        self.proposals, self.config = proposals, config
        self.grid = stick_grid(config.stick_levels)
        self.first_guess: dict[int, SimAction] = {}
        held = SimAction()
        for f in frames:
            if (p := proposals.get(f)) is not None:
                if p.top_k_actions:
                    held = self.leaning(f, p.top_k_actions[0].stick, tuple(p.top_k_actions[0].buttons))
                else:
                    pressed = tuple(b for b, chance in p.button_probs.items() if chance > 0.5)
                    held = self.leaning(f, max(p.stick_probs, key=p.stick_probs.__getitem__), pressed)
            self.first_guess[f] = held
        self.ignorance = math.log(len(STICK_9)) + len(BUTTONS) * math.log(2)

    def leaning(self, frame: int, stick: str, buttons: tuple[str, ...]) -> SimAction:
        """A proposed direction at full tilt. Of a diagonal, the one in the grid nearest to where the proposal points.

        Only the angle of `stick_xy` is used. Its length is short where the network is unsure, and says little about the tilt.
        """
        plain = SimAction(stick, buttons)
        x, y = self.proposals[frame].stick_xy
        if not self.config.use_proposed_tilt or not (x or y) or 0 in _STICK_XY[stick]:
            return plain
        way = math.atan2(y, x)
        full = [a for a in self.grid if a.stick == stick and (a.tilt is None or max(map(abs, a.tilt)) == 1)]
        best = min(full, key=lambda a: abs(math.remainder(math.atan2(a.stick_xy[1], a.stick_xy[0]) - way, math.tau)))
        return SimAction(stick, buttons, best.tilt)

    def proposed_tilt(self, frame: int) -> SimAction | None:
        """The stick just where the proposal has it, in hundredths. `None` if that is neutral, or the grid has it."""
        p = self.proposals.get(frame)
        if p is None or not self.config.use_proposed_tilt:
            return None
        action = SimAction.tilted(*(round(min(1.0, max(-1.0, v)), 2) for v in p.stick_xy))
        return None if action.tilt is None or action in self.grid else action

    def stick(self, frame: int, stick: str) -> float:
        p = self.proposals.get(frame)
        return -math.log(max(p.stick_probs[stick] if p else 1 / len(STICK_9), 1e-4))

    def press(self, frame: int, button: str) -> float:
        p = self.proposals.get(frame)
        return p.button_probs[button] if p else _UNPROPOSED_PRESS

    def uncertainty(self, frame: int) -> float:
        """Entropy of the proposal. A frame without one is as uncertain as can be."""
        p = self.proposals.get(frame)
        return p.entropy if p else self.ignorance

    def price(self, frame: int, action: SimAction) -> float:
        chances = ((self.press(frame, b), b in action.buttons) for b in BUTTONS)
        cost = self.stick(frame, action.stick) - sum(math.log(max(p if on else 1 - p, 1e-4)) for p, on in chances)
        if self.config.rest_nats is not None and action.stick == "neutral" and not action.buttons:
            cost = min(cost, self.config.rest_nats)
        else:
            cost += self.config.partial_nats * (action.tilt is not None and max(map(abs, action.tilt)) < _DIAGONAL)
        if self.config.stick_affinity_nats > 0 and (p := self.proposals.get(frame)) is not None:
            ax, ay = action.stick_xy
            px, py = p.stick_xy
            cost += self.config.stick_affinity_nats * math.hypot(ax - px, ay - py)
        return cost


def _changes(before: SimAction, after: SimAction) -> int:
    return ((before.stick, before.tilt) != (after.stick, after.tilt)) + len(set(before.buttons) ^ set(after.buttons))


def _stick_jump(before: SimAction, after: SimAction) -> float:
    if before.stick == after.stick and before.tilt == after.tilt:
        return 0.0
    ax, ay = before.stick_xy
    bx, by = after.stick_xy
    return math.hypot(ax - bx, ay - by)


def _mixed(inputs: Sequence[Any], starts: Sequence[int], stops: Sequence[int | None], tap: int | None = None) -> list[tuple[Any, int, Any]]:
    """All combinations, those first that are early in every list. With `tap`, the stop `None` is two frames on."""
    order = sorted(np.ndindex(len(inputs), len(starts), len(stops)), key=lambda i: (sum(i), i))
    return [(inputs[i], starts[j], min(starts[j] + 2, tap) if stops[k] is None and tap is not None else stops[k]) for i, j, k in order]


@dataclass(slots=True)
class _Window:
    """A difference in seat number `who` at frame `at`. Inputs of `lo` to `hi` are tried."""

    who: int
    at: int
    lo: int
    hi: int
    reasons: tuple[str, ...]


@dataclass(slots=True)
class _Outcome:
    best: _Node
    before: float
    passed: list[_Node]
    tried: int
    stop: StopReason


class _Run:
    """The state of one reconstruction."""

    def __init__(self, backend: SimulatorBackend, config: VerifierConfig, seats: tuple[int, ...], frames: range,
                 proposals: Sequence[ActionProposal], observations: Sequence[VideoObservationFrame], source_id: str) -> None:  # fmt: skip
        self.backend, self.config, self.seats, self.frames, self.source_id = backend, config, seats, frames, source_id
        self.proposals = [sorted((p for p in proposals if p.seat == s), key=lambda p: p.frame) for s in seats]
        self.observations = [[o for o in observations if o.seat == s] for s in seats]
        self.seen: list[dict[int, FighterFrame]] = [{o.frame: u for o in rows if (u := usable(o, config))} for rows in self.observations]
        self.priors = [_Prior({p.frame: p for p in rows}, frames, config) for rows in self.proposals]
        self.joints: dict[JointAction, JointAction] = {}  # one object for equal inputs: compared and hashed by `id`
        self.applied: dict[tuple[Any, ...], JointAction] = {}
        self.prices: dict[tuple[int, int], float] = {}
        self.moves: dict[tuple[int, int], int] = {}
        self.stick_jumps: dict[tuple[int, int], float] = {}
        self.plan: dict[int, JointAction] = {f: self.one(tuple(p.first_guess[f] for p in self.priors)) for f in frames}
        self.first_plan = dict(self.plan)
        self.start = backend.snapshot()
        self.checkpoints = {frames.start: self.start}  # state before the frame
        self.trace: dict[int, SimFrame] = {}
        self.flags: dict[int, tuple[int, ...]] = {}
        self.steps = 0
        self.limit = config.max_total_sim_steps
        self.unresolved: list[set[int]] = [set() for _ in seats]
        self.ambiguous: list[set[int]] = [set() for _ in seats]
        self.cursor = [frames.start] * len(seats)  # what is before it is settled, for better or worse
        self.log: list[RetryRecord] = []

    def one(self, joint: JointAction) -> JointAction:
        return self.joints.setdefault(joint, joint)

    def change(self, base: Sequence[JointAction], edits: Iterable[Edit], lo: int) -> list[JointAction]:
        actions = list(base)
        for e in edits:
            for i in range(e.start - lo, e.stop - lo + 1):
                key = (id(actions[i]), e.seat, e.stick, e.tilt, e.press, e.release)
                if key not in self.applied:
                    joint = list(actions[i])
                    joint[e.seat] = e.apply(joint[e.seat])
                    self.applied[key] = self.one(tuple(joint))
                actions[i] = self.applied[key]
        return actions

    # -- stepping

    def step(self, action: JointAction) -> SimFrame:
        if self.steps >= self.limit:
            raise _OutOfSteps
        self.steps += 1
        return self.backend.step(action)

    def replay(self) -> dict[int, SimFrame]:
        """All frames of the plan, from the start, without a stop."""
        self.backend.restore(self.start)
        return {f: self.step(self.plan[f]) for f in self.frames}

    def judge(self, frame: int, run: SimFrame) -> tuple[float, tuple[int, ...]]:
        pairs = [_residual(seen.get(frame), fighter, self.config) for seen, fighter in zip(self.seen, run.fighters)]
        return sum(p[0] for p in pairs), tuple(p[1] for p in pairs)

    def extend(self, to: int) -> None:
        """Play the plan up to `to`, with a checkpoint before every frame."""
        at = max(self.trace, default=self.frames.start - 1) + 1
        if at > to:
            return
        self.backend.restore(self.checkpoints[at])
        for f in range(at, to + 1):
            run = self.step(self.plan[f])
            self.trace[f], self.flags[f] = run, self.judge(f, run)[1]
            self.checkpoints[f + 1] = self.backend.snapshot()
        reach = self.config.max_lookback_frames + 4 * self.config.horizon_frames
        for f in [f for f in self.checkpoints if f < at - reach]:
            del self.checkpoints[f]

    # -- where it differs

    def differing(self, flags: Mapping[int, tuple[int, ...]], who: int) -> tuple[list[int], list[int]]:
        """Frames that differ, and those that only seem to: the seen frames next to them agree."""
        rows = [(f, flags[f][who]) for f in sorted(flags) if flags[f][who] != _UNSEEN]
        real, slips = [], []
        for i, (f, flag) in enumerate(rows):
            if flag == _DIFFERS:
                alone = i + 1 < len(rows) and rows[i + 1][1] == _AGREES and (i == 0 or rows[i - 1][1] == _AGREES)
                (slips if alone and self.config.ignore_lone_outliers else real).append(f)
        return real, slips

    def first_difference(self) -> tuple[int, int] | None:
        """(frame, seat number) of the earliest difference that is not a slip, from each fighter's cursor on."""
        ahead = [{f: v for f, v in self.flags.items() if f >= cursor} for cursor in self.cursor]
        found = [(real[0], who) for who, flags in enumerate(ahead) if (real := self.differing(flags, who)[0])]
        return min(found, default=None)

    def windows(self, who: int, run: Mapping[int, SimFrame], flags: Mapping[int, tuple[int, ...]], lo: int, hi: int) -> list[DiscrepancyWindow]:
        """The windows of `verify` without slips, by frame. It knows no stocks, so theirs are added."""
        real, _ = self.differing({f: flags[f] for f in range(lo, hi + 1) if f in flags}, who)
        if not real:
            return []
        rows = self.seen[who]
        near = [p for p in self.proposals[who] if lo - self.config.lookback_frames <= p.frame <= hi]
        found = verify(
            _points((f, rows.get(f)) for f in real),
            _points((f, run[f].fighters[who]) for f in real),
            near, source_id=self.source_id, seat=self.seats[who], tolerance=self.config.tolerance, lookback=self.config.lookback_frames,
        ).windows  # fmt: skip
        covered = {f for w in found for f in range(w.start_frame, w.end_frame + 1)}
        for a, b in _spans((f for f in real if f not in covered), self.config.tolerance.merge_gap):
            retry = {p.frame: p.entropy for p in near if a - self.config.lookback_frames <= p.frame <= a}
            order = sorted(retry, key=lambda f: (-retry[f], f))
            mean = float(np.mean(list(retry.values()))) if retry else None
            found.append(DiscrepancyWindow(a, b, ("stocks",), 0.0, 0.0, a - self.config.lookback_frames, a, mean, order, False))
        found.sort(key=lambda w: w.start_frame)
        return [replace(w, first=i == 0) for i, w in enumerate(found)]

    def last_agreement(self, who: int, before: int) -> int:
        """The last frame before `before` where this fighter was seen and right."""
        return next((f for f in range(before - 1, self.frames.start - 1, -1) if self.flags[f][who] == _AGREES), self.frames.start - 1)

    # -- one window

    def prior_cost(self, w: _Window, actions: Sequence[JointAction]) -> float:
        last = self.plan.get(w.lo - 1, actions[0])
        total, moves, smooth = 0.0, 0, 0.0
        smooth_w = self.config.stick_smoothness_nats
        for f, joint in enumerate(actions, w.lo):
            key = (f, id(joint))
            if key not in self.prices:
                self.prices[key] = sum(p.price(f, a) for p, a in zip(self.priors, joint))
            total += self.prices[key]
            if joint is not last:
                pair = (id(last), id(joint))
                if pair not in self.moves:
                    self.moves[pair] = sum(map(_changes, last, joint))
                moves += self.moves[pair]
                if smooth_w > 0:
                    if pair not in self.stick_jumps:
                        self.stick_jumps[pair] = sum(map(_stick_jump, last, joint))
                    smooth += self.stick_jumps[pair]
                last = joint
        if smooth_w > 0 and (after := self.plan.get(w.hi + 1)) is not None and after is not last:
            pair = (id(last), id(after))
            if pair not in self.stick_jumps:
                self.stick_jumps[pair] = sum(map(_stick_jump, last, after))
            smooth += self.stick_jumps[pair]
        return self.config.prior_weight * (total + self.config.change_nats * moves + smooth_w * smooth)

    def play(self, w: _Window, node: _Node, parent: _Node | None, checkpoints: Mapping[int, Any], bound: float) -> bool:
        """Simulate a sequence from where it leaves its parent. False if it was given up as too expensive."""
        same = 0
        if parent is not None:
            same = next(i for i, (a, b) in enumerate(zip(node.actions, parent.actions)) if a is not b)
            node.frames, node.seen, node.flags = parent.frames[:same], parent.seen[:same], parent.flags[:same]
        total = node.seen[-1] if same else 0.0
        self.backend.restore(checkpoints[w.lo + same])
        for i in range(same, len(node.actions)):
            run = self.step(node.actions[i])
            more, flags = self.judge(w.lo + i, run)
            total += more
            if total + node.prior > bound:
                return False
            node.frames.append(run)
            node.seen.append(total)
            node.flags.append(flags)
        return True

    def passes(self, w: _Window, node: _Node, root: _Node) -> bool:
        """Whether the difference is gone until `confirm_frames` after it, and nothing else got worse.

        Slips are forgiven, and so are frames that were given up before.
        """
        if node.residual > root.residual:
            return False
        if node.residual >= root.residual - 1e-6 and node.flags == root.flags:
            return False
        if node.edits and all(e.seat != w.who for e in node.edits):
            # A pure opponent-seat edit must actually improve the failing seat's own residual,
            # not merely lower the opponent's residual while leaving `w.who` unchanged.
            own_now = sum(
                _residual(self.seen[w.who].get(f), node.frames[f - w.lo].fighters[w.who], self.config)[0]
                for f in range(w.lo, w.hi + 1)
                if f not in self.unresolved[w.who]
            )
            own_root = sum(
                _residual(self.seen[w.who].get(f), root.frames[f - w.lo].fighters[w.who], self.config)[0]
                for f in range(w.lo, w.hi + 1)
                if f not in self.unresolved[w.who]
            )
            if own_now >= own_root - 1e-6:
                return False
        for who in range(len(self.seats)):
            now, then = (
                self.differing({f: v for f, v in enumerate(n.flags, w.lo) if f not in self.unresolved[who]}, who)[0] for n in (node, root)
            )
            if who == w.who:
                if now and now[0] <= min(w.at + self.config.confirm_frames, w.hi):
                    return False
            elif len(now) > len(then):
                return False
        return True

    def starts(self, w: _Window, who: int) -> list[int]:
        """Frames where a change may begin, the most uncertain first.

        All frames of a blind gap are equally uncertain. They come from coarse to fine, so that the
        first few already lie all over the gap.
        """
        rank = sorted(range(w.lo, w.at + 1), key=lambda f: (-self.priors[who].uncertainty(f), f"{f - w.lo:016b}"[::-1]))
        return rank[: self.config.max_start_points]

    def _seats_within_proximity(self, w: _Window, node: _Node) -> bool:
        """Whether any pair of seats comes within `cross_seat_proximity` (simulated or observed) over `[w.lo - 2, w.hi]`."""
        limit = self.config.cross_seat_proximity
        if limit is None or len(self.seats) < 2:
            return False
        for f in range(w.lo - 2, w.hi + 1):
            sim_frame = node.frames[f - w.lo] if 0 <= f - w.lo < len(node.frames) else self.trace.get(f)
            if sim_frame is not None:
                sim_pts = [(p.x, p.y) for p in sim_frame.fighters if math.isfinite(p.x) and math.isfinite(p.y)]
                for i in range(len(sim_pts)):
                    for j in range(i + 1, len(sim_pts)):
                        if math.hypot(sim_pts[i][0] - sim_pts[j][0], sim_pts[i][1] - sim_pts[j][1]) <= limit:
                            return True
            obs_pts = [
                (obs.x, obs.y)
                for seat_seen in self.seen
                if (obs := seat_seen.get(f)) is not None and obs.x is not None and obs.y is not None
            ]
            for i in range(len(obs_pts)):
                for j in range(i + 1, len(obs_pts)):
                    if math.hypot(obs_pts[i][0] - obs_pts[j][0], obs_pts[i][1] - obs_pts[j][1]) <= limit:
                        return True
        return False

    def edits(self, w: _Window, node: _Node) -> Iterator[Edit]:
        """Changes worth a try. The kinds take turns, and so do places and inputs, as a small budget ends early."""
        run = node.frames[w.at - w.lo].fighters[w.who]
        seen = self.seen[w.who][w.at]
        seats = [w.who]
        if (
            {"damage", "stocks"} & set(w.reasons)
            or "hitstun" in (run.state, seen.state)
            or self._seats_within_proximity(w, node)
        ):  # the other one may have hit, missed, or interacted at close quarters
            seats += [i for i in range(len(self.seats)) if i != w.who]
        families = []
        for who in seats:
            prior, starts, k = self.priors[who], self.starts(w, who), self.config.top_k_candidates
            span = range(w.lo, w.at + 1)
            sticks = sorted(STICK_9, key=lambda s: sum(prior.stick(f, s) for f in span))[:k]
            likely = sorted(BUTTONS, key=lambda b: -max(prior.press(f, b) for f in span))
            if who == w.who:  # a stable sort: the button that explains the state comes first
                likely.sort(key=lambda b: b != {"shielding": "shield", "airborne": "jump"}.get(seen.state or ""))
            held = [b for b in BUTTONS if any(b in node.actions[f - w.lo][who].buttons for f in span)]
            both = list(dict.fromkeys((w.hi, w.at)))
            families += [
                [Edit("press", who, f, stop, press=(b,)) for b, f, stop in _mixed(likely, starts, (None, *both), tap=w.hi)],
                [Edit("hold_stick", who, f, stop, stick=s) for s, f, stop in _mixed(sticks, starts, both)],
                [Edit("release", who, f, stop, release=(b,)) for b, f, stop in _mixed(held, starts, both)],
                [
                    Edit("candidate", who, f, stop or f, c.stick, tuple(c.buttons), tuple(b for b in BUTTONS if b not in c.buttons),
                         prior.leaning(f, c.stick, ()).tilt)  # fmt: skip
                    for i, f, stop in _mixed(range(1, k), [f for f in starts if f in prior.proposals], (None, w.at))
                    for c in prior.proposals[f].top_k_actions[i : i + 1]
                ],
                self.shifts(w, node, who),
            ]
            if self.config.try_rest:
                places = list(dict.fromkeys((w.lo, *starts)))
                families.append([Edit("rest", who, f, stop, "neutral", release=BUTTONS) for _, f, stop in _mixed([None], places, both)])
            if self.config.stick_levels:
                tilts = [a for a in prior.grid if a.tilt and a.stick in sticks]
                tilts.sort(key=lambda a: sum(prior.price(f, a) for f in span))
                families.append([Edit("tilt", who, f, stop, a.stick, tilt=a.tilt) for a, f, stop in _mixed(tilts, starts, both)])
            if self.config.use_proposed_tilt:
                own = [(a, f, stop) for _, f, stop in _mixed([None], starts, both) if (a := prior.proposed_tilt(f))]
                families.append([Edit("tilt", who, f, stop, a.stick, tilt=a.tilt) for a, f, stop in own])
        for turn in zip_longest(*families):
            yield from (e for e in turn if e is not None)

    def shifts(self, w: _Window, node: _Node, who: int) -> list[Edit]:
        """Every change of input in the window, a little sooner or later: the ambiguous first, then the latest."""
        mine = [joint[who] for joint in node.actions[: w.at - w.lo + 1]]
        out = []
        for d in (1, 2, 4):
            for f in sorted(range(w.lo + 1, w.at + 1), key=lambda f: (not {f - 1, f} & self.ambiguous[who], -f)):
                old, new = mine[f - w.lo - 1], mine[f - w.lo]
                if old != new:
                    for a, start, stop in ((new, f - d, f - 1), (old, f, f + d - 1)):
                        release = tuple(b for b in BUTTONS if b not in a.buttons)
                        out.append(Edit("shift", who, max(w.lo, start), min(w.hi, stop), a.stick, a.buttons, release, a.tilt))
        return out

    def variants(self, w: _Window, node: _Node) -> Iterator[tuple[Edit, ...]]:
        """Earlier changes a little sooner, later, longer, or shorter; then one more change."""
        for i, e in enumerate(node.edits):
            for a, b in ((-1, 0), (1, 0), (-2, 0), (2, 0), (0, -1), (0, 1), (0, -3), (0, 3), (-4, 0), (4, 0), (-1, -1), (1, 1)):
                start, stop = max(w.lo, e.start + a), min(w.hi, e.stop + b)
                if start <= min(stop, w.at):
                    yield (*node.edits[:i], replace(e, start=start, stop=stop), *node.edits[i + 1 :])
        for e in self.edits(w, node):
            yield (*node.edits, e)

    def search(self, w: _Window) -> _Outcome:
        """Beam search over changes to the plan of one window."""
        c = self.config
        base = [self.plan[f] for f in range(w.lo, w.hi + 1)]
        root = _Node((), base, self.prior_cost(w, base))
        for f in range(w.lo, w.hi + 1):  # already played by `extend`
            more, flags = self.judge(f, self.trace[f])
            root.frames.append(self.trace[f])
            root.seen.append(more + (root.seen[-1] if root.seen else 0.0))
            root.flags.append(flags)
        beam, passed, tried = [root], [], 0
        known = {tuple(map(id, base))}
        opened: set[int] = set()
        stop: StopReason = "no_candidate_cleared"
        try:
            for _ in range(c.beam_rounds):
                pool = list(beam)
                for parent in list(beam):
                    if id(parent) in opened:
                        continue
                    opened.add(id(parent))
                    checkpoints = self.checkpoints if parent is root else self.open(w, parent)
                    fresh = 0
                    for edits in self.variants(w, parent):
                        actions = self.change(base, edits, w.lo)
                        if (key := tuple(map(id, actions))) in known:
                            continue
                        known.add(key)
                        fresh += 1
                        tried += 1
                        node = _Node(edits, actions, self.prior_cost(w, actions))
                        bound = pool[c.beam_width - 1].cost if len(pool) >= c.beam_width else math.inf
                        if self.play(w, node, parent, checkpoints, bound):
                            node.passed = self.passes(w, node, root)
                            if node.passed:
                                passed.append(node)
                            pool.append(node)
                            pool.sort(key=lambda n: n.cost)
                            beam = self.leaders(w, pool)  # what we have, should the steps run out
                        if fresh >= c.max_candidates_per_round:
                            break
                    del pool[4 * c.beam_width :]
                if any(not self.differing(dict(enumerate(n.flags)), w.who)[0] for n in passed):
                    break  # one that is right to the end of the horizon. Others may be right by chance.
                beam = self.leaders(w, pool)
        except _OutOfSteps:
            stop = "window_budget" if self.limit < self.search_limit else "total_budget"
        if passed:
            stop = "cleared"
            if c.tie_break_slack > 0:
                min_res = min(n.residual for n in passed)
                near = [n for n in passed if n.residual <= min_res + c.tie_break_slack]
                best = min(near, key=lambda n: (n.prior, n.residual))
            else:
                best = min(passed, key=lambda n: n.cost)
        else:
            improved = [n for n in beam if n is not root and n.residual < root.residual - 1e-6]
            if not improved:
                best = root
            elif c.tie_break_slack > 0:
                min_res = min(n.residual for n in improved)
                near = [n for n in improved if n.residual <= min_res + c.tie_break_slack]
                best = min(near, key=lambda n: (n.prior, n.residual))
            else:
                best = min(improved, key=lambda n: n.residual)
        return _Outcome(best, root.residual, [n for n in passed if n is not best], tried, stop)

    def leaders(self, w: _Window, pool: Sequence[_Node]) -> list[_Node]:
        """The cheapest sequences that lead to different places. Of those that end alike, one is enough."""
        out: dict[Any, _Node] = {}
        for node in pool:
            ends = tuple((round(f.x), round(f.y), *f[2:]) for i in (w.at - w.lo, -1) for f in node.frames[i].fighters if math.isfinite(f.x + f.y))
            out.setdefault(ends, node)
            if len(out) == self.config.beam_width:
                break
        return list(out.values())

    def open(self, w: _Window, node: _Node) -> dict[int, Any]:
        """Checkpoints along a tried sequence: its children may leave it at any frame."""
        out = {w.lo: self.checkpoints[w.lo]}
        self.backend.restore(out[w.lo])
        for f in range(w.lo, w.hi):
            self.step(node.actions[f - w.lo])
            out[f + 1] = self.backend.snapshot()
        return out

    # -- the loop

    def solve(self, search_limit: int) -> None:
        """Go through the frames once, from difference to difference."""
        self.limit = self.search_limit = search_limit
        c, last = self.config, self.frames.stop - 1
        try:
            while (to := min(self.cursor)) <= last:
                while True:  # what looks like a difference may be a slip with more in view
                    self.extend(min(to + c.horizon_frames, last))
                    found = self.first_difference()
                    if found is None or found[0] <= to:
                        break
                    to = found[0]
                if found is None:
                    self.cursor = [max(cursor, to + 1) for cursor in self.cursor]
                else:
                    self.retry(*found)
        except _OutOfSteps:
            pass
        finally:
            self.limit = c.max_total_sim_steps

    def retry(self, at: int, who: int) -> None:
        """Search one window, change the plan, and move this fighter's cursor past it."""
        c, before = self.config, self.steps
        hi = min(at + c.horizon_frames, self.frames.stop - 1)
        window = self.windows(who, self.trace, self.flags, at, hi)[0]
        good = self.last_agreement(who, at)
        # An input after the last frame seen has nothing that speaks for it.
        hi = max(f for f in range(at, hi + 1) if f in self.seen[who])
        tried, best = 0, None
        for attempt in range(1, c.max_retries_per_window + 1):
            lo = min(good + 1, at) - c.lookback_frames * 2 ** (attempt - 1)
            if attempt == c.max_retries_per_window:  # an earlier window may have been cleared by the wrong one of several ways
                unsure = [r.search_from for r in self.log if r.accepted and r.alternatives and r.seat == self.seats[who]]
                lo = min([lo, *unsure[-2:]])
            lo = max(min(self.checkpoints), at - c.max_lookback_frames, lo)
            if best is not None and lo == best[0].lo:
                break
            w = _Window(who, at, lo, hi, window.reasons)
            share = (before + c.max_sim_steps_per_window - self.steps) // (c.max_retries_per_window + 1 - attempt)
            self.limit = min(self.search_limit, self.steps + max(0, share))
            outcome = self.search(w)
            tried += outcome.tried
            if best is None or outcome.passed or outcome.stop == "cleared" or outcome.best.residual / outcome.before < best[1].best.residual / best[1].before:
                best = (w, outcome)
            stop, attempts = outcome.stop, attempt
            if stop in ("cleared", "total_budget"):
                break
        assert best is not None
        self.limit = self.search_limit
        w, outcome = best
        node, accepted = outcome.best, stop == "cleared"
        own = sum(
            _residual(self.seen[who].get(f), self.trace[f].fighters[who], c)[0] for f in range(w.lo, w.hi + 1) if f not in self.unresolved[who]
        )
        if not accepted and outcome.before - node.residual < c.min_improvement * own:
            node = replace(node, edits=(), actions=[self.plan[f] for f in range(w.lo, w.hi + 1)])
        self.log.append(
            RetryRecord(self.seats[who], window, w.lo, at, w.hi, attempts, tried, self.steps - before, outcome.before, outcome.best.residual, accepted, stop,
                        len(outcome.passed), [replace(e, seat=self.seats[e.seat]) for e in node.edits])  # fmt: skip
        )
        touched = [f for f, action in enumerate(node.actions, w.lo) if action != self.plan[f]]
        for f in touched:
            self.plan[f] = node.actions[f - w.lo]
        if touched:
            for f in [f for f in self.trace if f >= touched[0]]:
                del self.trace[f], self.flags[f]
            for f in [f for f in self.checkpoints if f > touched[0]]:
                del self.checkpoints[f]
        if accepted:
            for i in range(len(self.seats)):
                self.ambiguous[i] -= set(range(w.lo, at + 1))
                self.ambiguous[i] |= {f for f in range(w.lo, at + 1) if any(n.actions[f - w.lo][i] != node.actions[f - w.lo][i] for n in outcome.passed)}
            self.cursor[who] = min(at + c.confirm_frames, w.hi) + 1
            return
        go_on = min(at + max(1, c.horizon_frames // 2), self.frames.stop - 1) + 1
        self.unresolved[who] |= set(range(min(good + 1, at), go_on))
        for e in node.edits:  # guesses that did not bring the replay back to the video
            self.unresolved[e.seat] |= set(range(e.start, e.stop + 1))
        self.cursor[who] = go_on

    def close(self, run: Mapping[int, SimFrame]) -> list[tuple[int, int]]:
        """Judge the final replay. Whatever still differs is unresolved, searched or not. Returns the slips."""
        flags = {f: self.judge(f, r)[1] for f, r in run.items()}
        slips = []
        exhausted = self.steps >= getattr(self, "search_limit", 0) or any(r.stop_reason == "total_budget" for r in self.log)
        for who, seat in enumerate(self.seats):
            real, odd = self.differing(flags, who)
            slips += [(seat, f) for f in odd]
            agreed = [f for f in run if flags[f][who] == _AGREES]
            for w in self.windows(who, run, flags, self.frames.start, self.frames.stop - 1):
                logged = any(r.seat == seat and not r.accepted and w.start_frame <= r.horizon_to and r.window.start_frame <= w.end_frame for r in self.log)
                if not logged:
                    residual = sum(_residual(self.seen[who].get(f), run[f].fighters[who], self.config)[0] for f in range(w.start_frame, w.end_frame + 1))
                    self.log.append(RetryRecord(seat, w, max(self.frames.start, w.retry_from), w.start_frame, w.end_frame, 0, 0, 0, residual, residual, False,
                                                "total_budget" if exhausted else "not_searched", 0, []))
            for f in real:  # the inputs since the last agreement and until the next one are in doubt
                i = int(np.searchsorted(agreed, f))
                self.unresolved[who] |= set(range(agreed[i - 1] + 1 if i else self.frames.start, agreed[i] if i < len(agreed) else self.frames.stop))
        self.log.sort(key=lambda r: (r.window.start_frame, r.seat))
        return sorted(slips, key=lambda s: (s[1], s[0]))

    def inputs(self) -> list[ReconstructedInput]:
        out = []
        for f in self.frames:
            for who, seat in enumerate(self.seats):
                action = self.plan[f][who]
                if f in self.unresolved[who]:
                    provenance: Provenance = "unresolved"
                elif action != self.first_plan[f][who]:
                    provenance = "verified_retry"
                else:
                    provenance = "proposal_top1" if f in self.priors[who].proposals else "abstained_fill"
                out.append(ReconstructedInput(seat, f, action.stick, action.buttons, provenance, f in self.seen[who], f in self.ambiguous[who], action.tilt))
        return out


class ClosedLoopReconstructor:
    """Turns proposals and observations into inputs that an engine confirms, as far as it does."""

    def __init__(self, backend: SimulatorBackend, config: VerifierConfig = VerifierConfig()) -> None:
        self.backend, self.config = backend, config

    def reconstruct(
        self,
        proposals: Sequence[ActionProposal],
        observations: Sequence[VideoObservationFrame],
        *,
        seats: Sequence[int] = (0,),
        first_frame: int | None = None,
        last_frame: int | None = None,
    ) -> ReconstructionResult:
        """Search the inputs of `seats` from `first_frame` to `last_frame`, both included.

        The engine must stand right before `first_frame`, and stands there again afterwards. Rows of
        other seats are not used. A fighter whose opponent is reconstructed too is searched when the
        opponent is hit.
        """
        seats = tuple(seats)
        proposals = [p for p in proposals if p.seat in seats]
        observations = sorted((o for o in observations if o.seat in seats), key=lambda o: (o.frame, o.seat))
        sources = {p.source_id for p in proposals}
        if not seats or len(set(seats)) != len(seats) or len(sources) > 1:
            raise ValueError("needs distinct seats and the proposals of one source")
        for rows in (proposals, observations):
            if len({(r.frame, r.seat) for r in rows}) != len(rows):  # type: ignore[attr-defined]
                raise ValueError("two rows for one fighter in one frame")
        known = [r.frame for r in (*proposals, *observations)]
        if not known and (first_frame is None or last_frame is None):
            raise ValueError("nothing to reconstruct")
        frames = range(min(known) if first_frame is None else first_frame, (max(known) if last_frame is None else last_frame) + 1)
        limit = self.config.max_total_sim_steps
        if not frames or limit < len(frames):
            raise ValueError(f"{len(frames)} frames cannot be replayed once in {limit} steps")

        run = _Run(self.backend, self.config, seats, frames, proposals, observations, next(iter(sources), ""))
        try:
            opened = run.replay()
            if any(len(f.fighters) != len(seats) for f in opened.values()):
                raise BackendError(f"the engine must return one fighter for each of the seats {seats}")
            closed = opened
            if limit > 2 * len(frames):  # the final replay is paid for in advance
                run.solve(limit - len(frames))
                closed = run.replay()
                for f, piece in run.trace.items():
                    if repr(piece) != repr(closed[f]):  # as text, a NaN equals itself
                        raise BackendError(f"frame {f} differs between two replays of the same inputs: snapshot() or restore() misses something")
            slips = run.close(closed)
        finally:
            self.backend.restore(run.start)

        def metrics(trace: Mapping[int, SimFrame]) -> dict[int, TrajectoryMetrics]:
            return {s: trajectory_metrics({f: r.fighters[i] for f, r in trace.items()}, run.observations[i], self.config) for i, s in enumerate(seats)}

        feedback = {
            s: verify(
                _points((o.frame, run.seen[i].get(o.frame)) for o in run.observations[i]), _points((f, r.fighters[i]) for f, r in closed.items()),
                run.proposals[i], source_id=run.source_id, seat=s, tolerance=self.config.tolerance, lookback=self.config.lookback_frames,
            )
            for i, s in enumerate(seats)
        }  # fmt: skip
        return ReconstructionResult(
            source_id=run.source_id,
            seats=seats,
            first_frame=frames.start,
            last_frame=frames.stop - 1,
            reconstructed_inputs=run.inputs(),
            open_loop_metrics=metrics(opened),
            closed_loop_metrics=metrics(closed),
            feedback=feedback,
            retry_log=run.log,
            outliers=slips,
            sim_steps=run.steps,
            budget_exhausted=any(r.stop_reason == "total_budget" for r in run.log),
        )
