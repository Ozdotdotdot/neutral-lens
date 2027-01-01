"""The `mgpt_py.MatchEnv` physics engine as the `SimulatorBackend` of the closed loop (Pillar 2).

    backend = MgptMatchEnvBackend.from_matchup("marth", "robot")
    result = ClosedLoopReconstructor(backend).reconstruct(proposals, observations, seats=(0, 1))

The engine is not part of this repository. It is imported in `from_matchup` only, so everything else
here works without it. Four things about it are easy to get wrong, and decide how this file looks:

- `take_state` copies the fight, and not the scorekeeper beside it. Stocks in `info`, the step count, and
  `done` keep what happened in branches that were given up since. So the stocks are counted here and
  saved with each snapshot, and `restore` resets the scorekeeper before it copies the fight.
- `take_state` copies one environment into *all* of the target's, so each snapshot needs a `MatchEnv`
  of its own. They come from a pool, and go back when the verifier drops the snapshot.
- After the last stock `step_inputs` raises. A search may well try an input that loses the match, so a
  finished match stands still here instead.
- GUARD_HOLD means that two shield buttons are held. It locks the shield: no roll, no dodge, and no jump
  out of it. One shield button never sets it, so it is off unless asked for.

`bundle_from_observations` turns the rows of the video readers into what the verifier compares with.

Only Python and NumPy are used. Run `python -m smash_vl.m3.mgpt_backend --help` for the command line.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Callable, Iterable, Literal, Mapping, Sequence, get_args

import numpy as np

from smash_vl.m3.closed_loop_verifier import (
    BackendError,
    ClosedLoopReconstructor,
    FighterFrame,
    JointAction,
    ReconstructionResult,
    SimAction,
    SimFrame,
    VerifierConfig,
    VideoObservationFrame,
)
from smash_vl.m3.inverse_dynamics import (
    BUTTON_BITS,
    FPS,
    STICK_9,
    ActionProposal,
    ExtractConfig,
    Tolerance,
    VideoPlacement,
    coarse_state,
    stick_to_9,
    stick_to_xy,
)
from smash_vl.schema import Observation, read_jsonl, write_jsonl

FORMAT = "neutral-lens-mgpt-closed-loop-v1"

# SSBU common fighter status codes (game version 13.0.5), kept in sync with paired_ingest & eval_m3.
DAMAGE_STATUS = frozenset(range(0x47, 0x4F))  # DAMAGE .. DAMAGE_FLY_REFLECT_D
DEAD_STATUS = 0xB5
STANDBY = 0x1D6

Side = Literal["left", "right"]
CoordMode = Literal["world", "stage_relative"]
SIDES: tuple[Side, ...] = get_args(Side)  # seat 0 is the left side of the HUD, as in `ActionProposal`
COORD_MODES: tuple[str, ...] = get_args(CoordMode)

ATTACK, SPECIAL, JUMP, GUARD, CATCH = 0x1, 0x2, 0x4, 0x8, 0x10
TAP_JUMP = 0x8000  # a setting of the player, sent with every input: the stick jumps too
GUARD_HOLD = 0x10000
STICK_MAX = 127
# A grab button sends both bits. Alone, CATCH is a jab in the engine, and no pad can send it.
_PRESS = {"jump": JUMP, "attack": ATTACK, "special": SPECIAL, "shield": GUARD, "grab": CATCH | GUARD}

# Places in the tuples of `info["fighters"]`, and the time left in hitstun in those of `info["values"]`.
_X, _Y, _FACING, _DAMAGE, _STATUS, _GROUNDED, _STOCKS, _REBIRTH, _NAME = 2, 3, 4, 5, 6, 8, 10, 11, 16
_HITSTUN = 0
_KO_STATUS = frozenset((DEAD_STATUS, STANDBY))  # entering one of them costs a stock
# Catching the ledge, hanging, and the ways up, until he stands. On the way to the ledge (0x75) and in the
# later part of a ledge jump (0x7C, 0x7D) the engine has him in the air, and so has the telemetry's `situation`.
_LEDGE_STATUS = frozenset(range(0x76, 0x7C))

CALIBRATION_FRAMES = 5  # from the first one on, in which the first sighting of a fighter may still stand for his start
MAX_OFFSET = 12.0  # stage units. More than that is another fighter or a slip, and not a badly placed stage.


# ------------------------------------------------------------------------------- inputs


def stick_byte(value: float) -> int:
    """An axis of -1 to 1 as the engine's signed byte."""
    if not math.isfinite(value):
        raise ValueError(f"no such stick: {value}")
    return round(min(1.0, max(-1.0, value)) * STICK_MAX)


def pack_input(buttons: int, lstick_x: int = 0, lstick_y: int = 0, rstick_x: int = 0, rstick_y: int = 0) -> int:
    """The engine's 8-byte input as one number: the buttons in the low half, then four signed bytes."""
    sticks = (lstick_x, lstick_y, rstick_x, rstick_y)
    if not 0 <= buttons < 1 << 32 or any(not -128 <= s < 128 for s in sticks):
        raise ValueError(f"does not fit: {buttons:#x}, {sticks}")
    return buttons | sum((s & 0xFF) << 32 + 8 * i for i, s in enumerate(sticks))


def unpack_input(word: int) -> tuple[int, int, int, int, int]:
    """The reverse of `pack_input`."""
    word = int(word)
    signed = [((word >> shift & 0xFF) ^ 0x80) - 0x80 for shift in (32, 40, 48, 56)]
    return (word & 0xFFFFFFFF, *signed)  # type: ignore[return-value]


def pack_discrete_action(
    action: SimAction, *, stick_xy: Sequence[float] | None = None, guard_hold_bit: bool = False, tap_jump: bool = False
) -> int:
    """A `SimAction` as the engine's input. `stick_xy` gives the exact tilt, in place of the action's own."""
    buttons = TAP_JUMP if tap_jump else 0
    for name in action.buttons:
        buttons |= _PRESS[name]
    if guard_hold_bit and "shield" in action.buttons:
        buttons |= GUARD_HOLD
    x, y = action.stick_xy if stick_xy is None else stick_xy
    return pack_input(buttons, stick_byte(x), stick_byte(y))


def unpack_action_word(word: int) -> SimAction:
    """What `inverse_dynamics` would call this input. A grab button reads as shield and grab there, and here."""
    buttons, x, y, _, _ = unpack_input(word)
    zone = STICK_9[int(stick_to_9(stick_to_xy(np.array([x, y]))))]
    return SimAction(zone, tuple(b for b, bits in BUTTON_BITS.items() if buttons & bits))


# ------------------------------------------------------------------------------- config


@dataclass(frozen=True, slots=True)
class MgptBackendConfig:
    """How the engine's match lines up with the video.

    With `stage_relative`, x is -1 at the left ledge and +1 at the right one, and y is in stage widths with
    down positive, as in `StageGeometry.relative`. Then `VerifierConfig.tolerance` must be given in these
    units too: see `tolerance`. `world` is the better choice for a search, as the beam rounds places to whole
    units to tell its members apart.
    """

    coord_mode: CoordMode = "world"
    ledge_x: float = ExtractConfig().ledge_x  # half the width of the stage, in stage units
    side_of_port: tuple[Side, Side] = ("left", "right")  # where port 0 and port 1 are on the HUD
    seats: tuple[int, ...] = (0, 1)  # who is reconstructed, in the order of the actions. 0 is the left side.
    guard_hold_bit: bool = False  # True locks every shield: no roll, dodge, or jump out of it
    tap_jump: bool = False  # True if the players had it on, as the game's default is: the stick jumps too
    rebirth_is_standby: bool = False  # `coarse_state` calls a fighter on the revival platform airborne
    stocks: int = 3
    max_steps: int = 25_198
    start_path: str | None = None
    unfinished: bool = False
    max_snapshots: int = 512  # alive at once. See `snapshots_needed`.

    def __post_init__(self) -> None:
        if self.coord_mode not in COORD_MODES:
            raise ValueError(f"coord_mode must be one of {COORD_MODES}, got {self.coord_mode!r}")
        if not (math.isfinite(self.ledge_x) and self.ledge_x > 0):
            raise ValueError("ledge_x must be positive")
        if sorted(self.side_of_port) != sorted(SIDES):
            raise ValueError(f"side_of_port must name both of {SIDES}, got {self.side_of_port!r}")
        if not self.seats or len(set(self.seats)) != len(self.seats) or not set(self.seats) <= {0, 1}:
            raise ValueError(f"seats must be distinct and 0 or 1, got {self.seats!r}")
        if min(self.stocks, self.max_steps, self.max_snapshots) < 1:
            raise ValueError("stocks, max_steps, and max_snapshots must be at least 1")

    def port_of(self, seat: int) -> int:
        return self.side_of_port.index(SIDES[seat])

    def from_world(self, x: float, y: float) -> tuple[float, float]:
        """Stage units with y up, as the engine has them, in the coordinates of the observations."""
        return (x, y) if self.coord_mode == "world" else (x / self.ledge_x, -y / (2 * self.ledge_x))

    def to_world(self, x: float, y: float) -> tuple[float, float]:
        return (x, y) if self.coord_mode == "world" else (x * self.ledge_x, -y * 2 * self.ledge_x)

    def tolerance(self, world: Tolerance = Tolerance()) -> Tolerance:
        """A tolerance in stage units, in the coordinates of the observations."""
        x, y = self.from_world(world.x, world.y)
        return replace(world, x=x, y=abs(y))


@dataclass(frozen=True, slots=True)
class Placement:
    """Where a fighter stands before the first frame, in the coordinates of the observations."""

    x: float
    y: float = 0.0
    damage: float = 0.0
    facing: float | None = None  # +1 or -1. `None` looks to the middle of the stage.
    stocks: int | None = None  # `None` keeps what he has


# ------------------------------------------------------------------------------ readout


def engine_state(info: Mapping[str, Any], port: int, *, rebirth_is_standby: bool = False) -> str:
    """The `CoarseState` of one port. `inverse_dynamics.coarse_state` decides, as for the training labels."""
    row = info["fighters"][port]
    status = int(row[_STATUS])
    if rebirth_is_standby and row[_REBIRTH]:
        return "dead_or_standby"
    values = info.get("values")
    hitstun = float(values[port][_HITSTUN]) if values is not None else float(status in DAMAGE_STATUS)
    situation = 0 if row[_GROUNDED] else 1 if status in _LEDGE_STATUS else 2  # ground, ledge, air
    return coarse_state(status, situation, hitstun)


def info_to_sim_frame(
    info: Mapping[str, Any], config: MgptBackendConfig = MgptBackendConfig(), *, stocks: Sequence[int] | None = None, fighters: int | None = None
) -> SimFrame:
    """`MatchEnv.info(0)` as one `FighterFrame` per seat of `config`, or for the first `fighters` of them.

    `stocks` are by port. Without them those of `info` are taken, which are wrong after a `take_state`.
    """
    out = []
    for seat in config.seats[:fighters]:
        port = config.port_of(seat)
        row = info["fighters"][port]
        x, y = config.from_world(float(row[_X]), float(row[_Y]))
        state = engine_state(info, port, rebirth_is_standby=config.rebirth_is_standby)
        out.append(FighterFrame(x, y, state, float(row[_DAMAGE]), int(row[_STOCKS] if stocks is None else stocks[port])))
    return SimFrame(tuple(out))


# ------------------------------------------------------------------------------ backend


def snapshots_needed(config: VerifierConfig = VerifierConfig()) -> int:
    """The most snapshots that `ClosedLoopReconstructor` holds at once.

    The start, one before each frame that a window can reach back to or look ahead at, and those along
    two tried sequences of a window: the next are taken before the last are dropped.
    """
    back, ahead = config.max_lookback_frames, config.horizon_frames
    return 1 + (back + 4 * ahead) + 2 * (ahead + 1) + 2 * (back + ahead + 1)


class _Pool:
    """Environments of one match each, to keep a fight in. Made when needed, and used again."""

    def __init__(self, make: Callable[[], Any], most: int) -> None:
        self.make, self.most = make, most
        self.free: list[Any] = []
        self.made = 0

    def take(self) -> Any:
        if self.free:
            return self.free.pop()
        if self.made >= self.most:
            raise BackendError(f"{self.most} snapshots are in use: release some, or raise max_snapshots (see snapshots_needed)")
        env = self.make()
        self.made += 1
        return env


@dataclass(slots=True, eq=False)
class MgptSnapshot:
    """One saved fight. Its environment goes back to the pool when nobody holds the snapshot any more."""

    env: Any  # `None` once released
    state_hash: int
    stocks: tuple[int, int]  # by port
    down: tuple[bool, bool]  # in a KO status, whose stock has been counted
    last: dict[str, Any]  # the answer of `info`, for a match that is over
    over: bool
    pool: _Pool = field(repr=False)

    def release(self) -> None:
        env, self.env = self.env, None
        if env is not None:
            self.pool.free.append(env)

    def __del__(self) -> None:
        self.release()


class MgptMatchEnvBackend:
    """One `MatchEnv` of one match, for `ClosedLoopReconstructor`.

    `make` returns another environment for the same fighters, to keep snapshots in. Two actions play the
    `seats` of the config in their order. One action plays the first seat, and the opponent does nothing.
    """

    def __init__(self, env: Any, make: Callable[[], Any], config: MgptBackendConfig = MgptBackendConfig()) -> None:
        self.config = config
        self._env = env
        self._pool = _Pool(make, config.max_snapshots)
        self._words = np.zeros((1, 2), np.uint64)  # by port
        self._packed: dict[SimAction, int] = {}
        self._last = env.info(0)
        self._over = bool(self._last["done"])
        rows = self._last["fighters"]
        self._stocks = (int(rows[0][_STOCKS]), int(rows[1][_STOCKS]))
        self._down = self._in_ko()

    @classmethod
    def from_matchup(
        cls, port0: str, port1: str, config: MgptBackendConfig = MgptBackendConfig(), *, seat_id: int | None = None, seed: int | None = None
    ) -> MgptMatchEnvBackend:
        """Start a match of two fighters, by the game's names (`marth`, `robot`, `captain`, ...) for port 0 and port 1.

        `seat_id` is the engine's number of the pair. It is needed only if `mgpt_py` has no `seat_of`, and
        then the engine's own names are checked against the two given.
        """
        import mgpt_py  # here and nowhere else: this repository works without the engine

        if seat_id is None:
            if not hasattr(mgpt_py, "seat_of"):
                raise BackendError("this mgpt_py has no seat_of: give the engine's seat_id for the pair")
            seat = int(mgpt_py.seat_of(port0, port1))
        else:
            seat = seat_id

        def make() -> Any:
            return mgpt_py.MatchEnv(
                num_envs=1, threads=1, seats=[seat], stocks=config.stocks, max_steps=config.max_steps,
                start_path=config.start_path, unfinished=config.unfinished,
            )  # fmt: skip

        env = make()
        if seat_id is not None:
            found = tuple(row[_NAME] for row in env.info(0)["fighters"])
            if found != (port0, port1):
                raise BackendError(f"seat_id {seat_id} is {found}, not {(port0, port1)}")
        if seed is not None:
            env.reset(seed)
        return cls(env, make, config)

    @property
    def snapshots_made(self) -> int:
        """Environments made for snapshots so far: the most that were alive at once."""
        return self._pool.made

    @property
    def frame(self) -> SimFrame:
        """The fighters as they are now."""
        return self._read(len(self.config.seats))

    def _in_ko(self) -> tuple[bool, bool]:
        a, b = (int(row[_STATUS]) in _KO_STATUS for row in self._last["fighters"])
        return a, b

    def _read(self, fighters: int) -> SimFrame:
        return info_to_sim_frame(self._last, self.config, stocks=self._stocks, fighters=fighters)

    def snapshot(self) -> MgptSnapshot:
        slot = self._pool.take()
        slot.take_state(self._env, 0)
        return MgptSnapshot(slot, self._env.state_hash(0), self._stocks, self._down, self._last, self._over, self._pool)

    def release_snapshot(self, state: MgptSnapshot) -> None:
        """Give the snapshot's environment back now. Dropping the last reference does the same."""
        state.release()

    def restore(self, state: MgptSnapshot) -> None:
        if state.env is None:
            raise BackendError("this snapshot was released")
        # For the scorekeeper alone, see the top of this file. Everything that it does to the fight, random numbers
        # included, is overwritten by the next line.
        self._env.reset(0)
        self._env.take_state(state.env, 0)
        found = self._env.state_hash(0)
        if found != state.state_hash:
            raise BackendError(f"the restored fight has the hash {found:#x}, and the saved one {state.state_hash:#x}")
        self._stocks, self._down, self._last, self._over = state.stocks, state.down, state.last, state.over

    def step(self, action: JointAction | SimAction) -> SimFrame:
        joint = (action,) if isinstance(action, SimAction) else tuple(action)
        if not 1 <= len(joint) <= len(self.config.seats):
            raise ValueError(f"got {len(joint)} actions for the seats {self.config.seats}")
        self._play({seat: self._word(one) for seat, one in zip(self.config.seats, joint)})
        return self._read(len(joint))

    def step_words(self, words: Mapping[int, int]) -> SimFrame:
        """Play one frame of the engine's own inputs, by seat, as a replay stores them: tilts and all.

        It measures the engine without the search: the same inputs as in the match, and what is left is the
        engine's own error. A seat that is not named does nothing.
        """
        if not set(words) <= {0, 1}:
            raise ValueError(f"seats must be 0 or 1, got {sorted(words)}")
        self._play(words)
        return self.frame

    def _play(self, words: Mapping[int, int]) -> None:
        if not self._over:
            self._words[:] = self._word(SimAction())
            for seat, word in words.items():
                self._words[0, self.config.port_of(seat)] = word
            self._env.step_inputs(self._words, 0.0, 0)
            self._last, before = self._env.info(0), self._down
            self._down = self._in_ko()
            a, b = (max(0, n - (now and not was)) for n, now, was in zip(self._stocks, self._down, before))
            self._stocks = a, b
            self._over = bool(self._last["done"])

    def _word(self, action: SimAction) -> int:
        if action not in self._packed:
            self._packed[action] = pack_discrete_action(action, guard_hold_bit=self.config.guard_hold_bit, tap_jump=self.config.tap_jump)
        return self._packed[action]

    def place_fighters(
        self,
        places: Mapping[int, Placement],
        *,
        held_inputs: Mapping[int, int] | None = None,
    ) -> SimFrame:
        """Put fighters somewhere before a run, by seat. They stand, with no speed.

        The engine leaves a placed fighter on the ground that he stood on before: taken from a platform to
        the deck, he walks on over the ledge and does not fall. So first play both onto the deck. `stocks`
        are counted here only. The engine ends the match by its own count.

        When `held_inputs` (packed input words held on frame `-1`, by seat) is given, both fighters are
        first parked far apart on the deck and stepped 1 frame with those words before being placed at
        `places`. That seeds the engine's internal `prev_pad` edge-trigger memory so buttons or sticks
        already held at the start of an excerpt do not fire spurious frame-0 dashes, jumps, or specials,
        without altering the requested start positions, damage, facing, or stocks.
        """
        if held_inputs is not None and not set(held_inputs) <= {0, 1}:
            raise ValueError(f"seats must be 0 or 1, got {sorted(held_inputs)}")
        stocks = list(self._stocks)
        if held_inputs is not None and not self._over:
            saved_rows = self._last["fighters"]
            park_x = 0.5 * self.config.ledge_x
            self._env.place_fighter(0, 0, -park_x, 0.0, 0.0, -1.0)
            self._env.place_fighter(0, 1, park_x, 0.0, 0.0, 1.0)
            self._words[:] = self._word(SimAction())
            for seat, word in held_inputs.items():
                self._words[0, self.config.port_of(seat)] = word
            self._env.step_inputs(self._words, 0.0, 0)
            placed_ports = {self.config.port_of(seat) for seat in places}
            for port in (0, 1):
                if port not in placed_ports:
                    row = saved_rows[port]
                    self._env.place_fighter(0, port, float(row[_X]), float(row[_Y]), float(row[_DAMAGE]), float(row[_FACING]))
        for seat, p in places.items():
            port = self.config.port_of(seat)
            x, y = self.config.to_world(p.x, p.y)
            facing = p.facing if p.facing is not None else (1.0 if x <= 0 else -1.0)
            self._env.place_fighter(0, port, x, y, p.damage, facing)
            if p.stocks is not None:
                stocks[port] = p.stocks
        self._last, self._stocks = self._env.info(0), (stocks[0], stocks[1])
        self._down, self._over = self._in_ko(), bool(self._last["done"])
        return self.frame


# ------------------------------------------------------------------ one bundle, one report


@dataclass(slots=True)
class Bundle:
    """What a video gave: proposals, observations, and how to start.

    `start` is by seat, for an engine that must not begin at its own start. Places there and in the
    observations are in `coord_mode`. `first_frame` is the frame after the start, if nothing was seen in it.
    `offsets` is what `calibrate_initial_offset` has taken off the places of a seat already, in stage units.
    """

    proposals: list[ActionProposal]
    observations: list[VideoObservationFrame]
    coord_mode: CoordMode = "world"
    start: dict[int, Placement] = field(default_factory=dict)
    first_frame: int | None = None
    last_frame: int | None = None
    offsets: dict[int, tuple[float, float]] = field(default_factory=dict)

    @property
    def seats(self) -> tuple[int, ...]:
        return tuple(sorted({r.seat for r in (*self.proposals, *self.observations)}))

    def write(self, path: str | pathlib.Path) -> int:
        """One header row, then the rest. Each row names its `kind`."""
        header = {
            "kind": "header", "coord_mode": self.coord_mode, "start": {str(s): asdict(p) for s, p in self.start.items()},
            "first_frame": self.first_frame, "last_frame": self.last_frame, "offsets": {str(s): list(o) for s, o in self.offsets.items()},
        }  # fmt: skip
        rows = [{"kind": "proposal", **p.to_dict()} for p in self.proposals] + [{"kind": "observation", **asdict(o)} for o in self.observations]
        return write_jsonl(path, [header, *rows])

    @classmethod
    def read(cls, *paths: str | pathlib.Path) -> Bundle:
        """Rows without a `kind` are told by their fields, so a file of `write_proposals` can stand beside one of observations."""
        out = cls([], [])
        for row in (r for path in paths for r in read_jsonl(path)):
            kind = row.pop("kind", "proposal" if "stick_probs" in row else "observation")
            if kind == "proposal":
                out.proposals.append(ActionProposal.from_dict(row))
            elif kind == "observation":
                out.observations.append(VideoObservationFrame(**row))
            elif kind == "header":
                out.coord_mode = row.get("coord_mode", "world")
                out.start = {int(s): Placement(**p) for s, p in row.get("start", {}).items()}
                out.first_frame, out.last_frame = row.get("first_frame"), row.get("last_frame")
                out.offsets = {int(s): (x, y) for s, (x, y) in row.get("offsets", {}).items()}
            else:
                raise ValueError(f"no such kind of row: {kind!r}")
        return out

    def in_coordinates_of(self, config: MgptBackendConfig) -> Bundle:
        """The same bundle with every place as `config` has it."""
        source = replace(config, coord_mode=self.coord_mode)

        def moved(row: Any) -> Any:
            x, y = config.from_world(*source.to_world(math.nan if row.x is None else row.x, math.nan if row.y is None else row.y))
            return replace(row, x=None if row.x is None else x, y=None if row.y is None else y)

        if self.coord_mode == config.coord_mode:
            return self
        return replace(
            self, coord_mode=config.coord_mode, observations=[moved(o) for o in self.observations], start={s: moved(p) for s, p in self.start.items()}
        )


def calibrate_initial_offset(
    bundle: Bundle, places: Mapping[int, tuple[float, float]], *, max_shift: float = MAX_OFFSET, within: int = CALIBRATION_FRAMES
) -> Bundle:
    """Take the tracker's constant error at the start off all of its places. `places` are the true ones before the first frame, by seat.

    With one ledge in view the tracker guesses the width of the stage, and everyone is off by the same few units.
    Nothing but the known start and the first sighting in the first `within` frames is used, so a live video could
    be corrected in the same way. A sighting more than `max_shift` away is passed over, and the next one is taken:
    cut down to `max_shift`, it would still move the whole excerpt by that much. Without a fit sighting the seat stays as it is.

    The error of that one sighting goes into every frame, and so does what the fighter moved until then.
    """
    if bundle.coord_mode != "world":
        raise ValueError("offsets are in stage units: needs a bundle in world coordinates")
    if not (math.isfinite(max_shift) and max_shift >= 0) or within < 1:
        raise ValueError("max_shift must not be negative, and within must be at least 1")
    if bundle.offsets:
        raise ValueError("this bundle was calibrated before")
    first = min((o.frame for o in bundle.observations), default=0) if bundle.first_frame is None else bundle.first_frame
    offsets: dict[int, tuple[float, float]] = {}
    for o in sorted(bundle.observations, key=lambda o: o.frame):
        if o.seat in places and o.seat not in offsets and first <= o.frame < first + within and o.visible and o.x is not None and o.y is not None:
            dx, dy = o.x - places[o.seat][0], o.y - places[o.seat][1]
            if math.hypot(dx, dy) <= max_shift:  # false for NaN as well
                offsets[o.seat] = dx, dy
    moved = [o.moved(-offsets[o.seat][0], -offsets[o.seat][1]) if o.seat in offsets else o for o in bundle.observations]
    return replace(bundle, observations=moved, offsets=offsets)


@dataclass(frozen=True, slots=True)
class StageJumpGuard:
    """Strictly causal, video-only thresholds for rejecting stage-lock snaps and unphysical teleports."""

    common_base: float = 20.0  # stage units of common-mode shift of both fighters at once
    common_per_frame: float = 3.5  # additional allowed common-mode movement per elapsed frame
    common_rel_ratio: float = 0.6  # max |d0 - d1| / |cm| for a shift to count as common-mode
    single_base: float = 35.0  # stage units of single-fighter jump in one step (above knockback)
    single_per_frame: float = 8.0  # additional allowed single-fighter motion per elapsed frame
    max_world_x_factor: float = 2.4  # on-screen |x| beyond this multiple of ledge_x is wildly off-stage
    min_world_y: float = -120.0
    max_world_y: float = 180.0
    confirm_observations: int = 3  # consistent frames needed to lock an unanchored initial reference
    max_recovery_dt: int = 12  # cap on dt when testing whether a snapped stream returned to the trusted anchor

    def __post_init__(self) -> None:
        if any(
            not math.isfinite(v) or v < 0
            for v in (self.common_base, self.common_per_frame, self.common_rel_ratio, self.single_base, self.single_per_frame)
        ):
            raise ValueError("jump guard thresholds must be finite and non-negative")
        if not (math.isfinite(self.max_world_x_factor) and self.max_world_x_factor > 0):
            raise ValueError("max_world_x_factor must be positive")
        if not (math.isfinite(self.min_world_y) and math.isfinite(self.max_world_y) and self.min_world_y < self.max_world_y):
            raise ValueError("min_world_y must be less than max_world_y")
        if self.confirm_observations < 1 or self.max_recovery_dt < 1:
            raise ValueError("confirm_observations and max_recovery_dt must be at least 1")


def _mask_position(o: VideoObservationFrame) -> VideoObservationFrame:
    """Drop corrupted world coordinates (and their stage-dependent state) while keeping HUD readings."""
    if o.x is None and o.y is None and o.coarse_state is None:
        return o
    return replace(
        o, x=None, y=None, coarse_state=None, state_confidence=None,
        visible=any(v is not None for v in (o.damage_pct, o.stocks)),
    )  # fmt: skip


def filter_stage_jumps(
    bundle: Bundle,
    *,
    ledge_x: float = ExtractConfig().ledge_x,
    initial_places: Mapping[int, tuple[float, float]] | None = None,
    guard: StageJumpGuard = StageJumpGuard(),
) -> Bundle:
    """Causally mask stage-lock snaps (common-mode jumps) and unphysical single-seat teleports to `None`.

    Frames are processed in strict ascending order using only observations at or before the current frame
    (and `initial_places` before `first_frame`, when known). When both seats shift together by a large
    common-mode vector while keeping small relative separation, the guard enters a stage-snapped state and
    keeps masking while the tracker stays on the jumped frame, resuming immediately if it snaps back near
    the trusted anchor. If an unconfirmed bad reading occurs right at the start (before `confirm_observations`
    consistent frames and without `initial_places`), a consistent challenger track replaces it.
    """
    if bundle.coord_mode != "world":
        raise ValueError("stage jump guard requires a bundle in world coordinates")
    if not (math.isfinite(ledge_x) and ledge_x > 0):
        raise ValueError("ledge_x must be positive")
    if not bundle.observations:
        return bundle

    first = min(o.frame for o in bundle.observations) if bundle.first_frame is None else bundle.first_frame
    max_x = guard.max_world_x_factor * ledge_x

    def in_bounds(x: float, y: float) -> bool:
        return math.isfinite(x) and math.isfinite(y) and abs(x) <= max_x and guard.min_world_y <= y <= guard.max_world_y

    def dist(a: tuple[float, float], b: tuple[float, float]) -> float:
        return math.hypot(a[0] - b[0], a[1] - b[1])

    by_frame: dict[int, list[tuple[int, VideoObservationFrame]]] = {}
    for idx, obs in enumerate(bundle.observations):
        by_frame.setdefault(obs.frame, []).append((idx, obs))

    out = list(bundle.observations)
    ref_pos: dict[int, tuple[float, float]] = {}
    ref_frame: dict[int, int] = {}
    ref_stocks: dict[int, int] = {}
    latest_stocks: dict[int, int] = {}
    stock_dropped: dict[int, bool] = {}
    seat_count: dict[int, int] = {}
    stage_count = 0
    stage_confirmed = False

    if initial_places:
        for seat, (ix, iy) in initial_places.items():
            if math.isfinite(ix) and math.isfinite(iy):
                ref_pos[seat] = (float(ix), float(iy))
                ref_frame[seat] = first - 1
                seat_count[seat] = guard.confirm_observations
        if ref_pos:
            stage_confirmed = True
            stage_count = guard.confirm_observations

    stage_snapped = False
    stage_snap_pos: dict[int, tuple[float, float]] = {}
    stage_snap_frame: dict[int, int] = {}
    stage_snap_count = 0

    seat_snapped: dict[int, bool] = {}
    seat_snap_pos: dict[int, tuple[float, float]] = {}
    seat_snap_frame: dict[int, int] = {}
    seat_snap_count: dict[int, int] = {}

    for f in sorted(by_frame):
        entries = by_frame[f]
        cand: dict[int, tuple[float, float]] = {}
        idx_by_seat: dict[int, int] = {}
        oob_seats: set[int] = set()
        for idx, o in entries:
            idx_by_seat[o.seat] = idx
            if o.visible and o.stocks is not None:
                if o.seat in ref_stocks and o.stocks < ref_stocks[o.seat]:
                    stock_dropped[o.seat] = True
                latest_stocks[o.seat] = o.stocks
            if o.visible and o.x is not None and o.y is not None:
                if in_bounds(o.x, o.y):
                    cand[o.seat] = (o.x, o.y)
                else:
                    out[idx] = _mask_position(o)
                    oob_seats.add(o.seat)

        if not cand:
            continue

        # 1. If currently in a common-mode stage-snapped state, check whether the tracker snapped back
        #    to the trusted reference frame or stayed continuously on the jumped frame.
        if stage_snapped:
            shared_ref = [s for s in cand if s in ref_pos]
            shared_snap = [s for s in cand if s in stage_snap_pos]
            d_ref = {s: dist(cand[s], ref_pos[s]) for s in shared_ref}
            d_snap = {s: dist(cand[s], stage_snap_pos[s]) for s in shared_snap}
            recovered = False
            if shared_ref:
                closer_to_ref = (not shared_snap) or (
                    sum(d_ref.values()) / len(d_ref) < sum(d_snap.values()) / len(d_snap)
                )
                left_snap = bool(shared_snap) and all(
                    d_snap[s] > guard.common_base + guard.common_per_frame * max(1, f - stage_snap_frame[s])
                    for s in shared_snap
                )
                near_ref_tight = all(
                    d_ref[s] <= guard.common_base + guard.common_per_frame * min(max(1, f - ref_frame[s]), guard.max_recovery_dt)
                    for s in shared_ref
                )
                near_ref_loose = all(
                    d_ref[s] <= guard.single_base + guard.single_per_frame * min(max(1, f - ref_frame[s]), guard.max_recovery_dt)
                    for s in shared_ref
                )
                recovered = closer_to_ref and (near_ref_tight or (left_snap and near_ref_loose))

            if recovered:
                stage_snapped = False
                stage_snap_pos.clear()
                stage_snap_frame.clear()
                stage_snap_count = 0
                for s in list(seat_snapped):
                    seat_snapped[s] = False
                    seat_snap_pos.pop(s, None)
                    seat_snap_frame.pop(s, None)
                    seat_snap_count.pop(s, None)
                for s, pos in cand.items():
                    ref_pos[s] = pos
                    ref_frame[s] = f
                    seat_count[s] = seat_count.get(s, 0) + 1
                    if s in latest_stocks:
                        ref_stocks[s] = latest_stocks[s]
                    stock_dropped[s] = False
                stage_count += 1
                if stage_count >= guard.confirm_observations:
                    stage_confirmed = True
                continue
            else:
                continuous_snap = bool(shared_snap) and all(
                    d_snap[s] <= guard.common_base + guard.common_per_frame * max(1, f - stage_snap_frame[s])
                    for s in shared_snap
                )
                if continuous_snap:
                    for s, pos in cand.items():
                        stage_snap_pos[s] = pos
                        stage_snap_frame[s] = f
                    stage_snap_count += 1
                    if not stage_confirmed and stage_snap_count >= guard.confirm_observations and stage_snap_count > stage_count:
                        # Unconfirmed start glitch: promote the consistent challenger stream.
                        for s, pos in stage_snap_pos.items():
                            ref_pos[s] = pos
                            ref_frame[s] = stage_snap_frame[s]
                            seat_count[s] = stage_snap_count
                            if s in latest_stocks:
                                ref_stocks[s] = latest_stocks[s]
                            stock_dropped[s] = False
                        stage_count = stage_snap_count
                        stage_confirmed = True
                        stage_snapped = False
                        stage_snap_pos.clear()
                        stage_snap_frame.clear()
                        stage_snap_count = 0
                        continue
                else:
                    # Jumped to another inconsistent reference frame: track it without confirming.
                    stage_snap_pos = dict(cand)
                    stage_snap_frame = {s: f for s in cand}
                    stage_snap_count = 1
                for s in cand:
                    out[idx_by_seat[s]] = _mask_position(out[idx_by_seat[s]])
                continue

        # 2. Check for a new common-mode stage-snap jump when both seats have trusted references.
        if len(cand) >= 2 and all(s in ref_pos for s in cand):
            seats_here = sorted(cand)
            s0, s1 = seats_here[0], seats_here[1]
            d0 = (cand[s0][0] - ref_pos[s0][0], cand[s0][1] - ref_pos[s0][1])
            d1 = (cand[s1][0] - ref_pos[s1][0], cand[s1][1] - ref_pos[s1][1])
            dt = max(1, f - ref_frame[s0], f - ref_frame[s1])
            cm_mag = math.hypot(0.5 * (d0[0] + d1[0]), 0.5 * (d0[1] + d1[1]))
            rel_mag = math.hypot(d0[0] - d1[0], d0[1] - d1[1])
            cm_limit = guard.common_base + guard.common_per_frame * dt
            if cm_mag > cm_limit and rel_mag <= guard.common_rel_ratio * cm_mag:
                stage_snapped = True
                stage_snap_pos = dict(cand)
                stage_snap_frame = {s: f for s in cand}
                stage_snap_count = 1
                for s in cand:
                    out[idx_by_seat[s]] = _mask_position(out[idx_by_seat[s]])
                continue

        # 3. Per-seat unphysical teleport guard (handles single visible fighter or identity swaps).
        rejected_seats: set[int] = set()
        accepted_seats: dict[int, tuple[float, float]] = {}
        for s, pos in cand.items():
            if s not in ref_pos:
                continue
            if stock_dropped.get(s, False):
                # Genuine KO/respawn resets the seat's anchor.
                seat_snapped[s] = False
                seat_snap_pos.pop(s, None)
                seat_snap_frame.pop(s, None)
                seat_snap_count.pop(s, None)
                accepted_seats[s] = pos
                continue
            if seat_snapped.get(s, False):
                d_r = dist(pos, ref_pos[s])
                d_s = dist(pos, seat_snap_pos[s])
                dt_r = max(1, f - ref_frame[s])
                dt_s = max(1, f - seat_snap_frame[s])
                left_s = d_s > guard.single_base + guard.single_per_frame * dt_s
                near_r = d_r <= guard.single_base + guard.single_per_frame * min(dt_r, guard.max_recovery_dt)
                if d_r < d_s and (d_r <= guard.common_base + guard.common_per_frame * min(dt_r, guard.max_recovery_dt) or (left_s and near_r)):
                    seat_snapped[s] = False
                    seat_snap_pos.pop(s, None)
                    seat_snap_frame.pop(s, None)
                    seat_snap_count.pop(s, None)
                    accepted_seats[s] = pos
                else:
                    if d_s <= guard.single_base + guard.single_per_frame * dt_s:
                        seat_snap_pos[s] = pos
                        seat_snap_frame[s] = f
                        seat_snap_count[s] = seat_snap_count.get(s, 0) + 1
                        if seat_count.get(s, 0) < guard.confirm_observations and seat_snap_count[s] >= guard.confirm_observations and seat_snap_count[s] > seat_count.get(s, 0):
                            seat_snapped[s] = False
                            seat_count[s] = seat_snap_count[s]
                            seat_snap_pos.pop(s, None)
                            seat_snap_frame.pop(s, None)
                            seat_snap_count.pop(s, None)
                            accepted_seats[s] = pos
                            continue
                    else:
                        seat_snap_pos[s] = pos
                        seat_snap_frame[s] = f
                        seat_snap_count[s] = 1
                    rejected_seats.add(s)
                continue

            dt_s = max(1, f - ref_frame[s])
            if dist(pos, ref_pos[s]) > guard.single_base + guard.single_per_frame * dt_s:
                seat_snapped[s] = True
                seat_snap_pos[s] = pos
                seat_snap_frame[s] = f
                seat_snap_count[s] = 1
                rejected_seats.add(s)
            else:
                accepted_seats[s] = pos

        # Do not initialize an unanchored seat on a frame where another seat teleported or went out of bounds.
        for s, pos in cand.items():
            if s not in ref_pos:
                if rejected_seats or oob_seats:
                    rejected_seats.add(s)
                else:
                    accepted_seats[s] = pos

        for s in rejected_seats:
            out[idx_by_seat[s]] = _mask_position(out[idx_by_seat[s]])
        for s, pos in accepted_seats.items():
            ref_pos[s] = pos
            ref_frame[s] = f
            seat_count[s] = seat_count.get(s, 0) + 1
            if s in latest_stocks:
                ref_stocks[s] = latest_stocks[s]
            stock_dropped[s] = False
        if accepted_seats and not rejected_seats:
            stage_count += 1
            if stage_count >= guard.confirm_observations:
                stage_confirmed = True

    return replace(bundle, observations=out)


def bundle_from_observations(
    observations: Iterable[Observation],
    proposals: Iterable[ActionProposal] = (),
    *,
    ledge_x: float = ExtractConfig().ledge_x,
    tag_height_world: float = VideoPlacement().tag_up,
    min_stage_confidence: float = VideoPlacement().min_stage_confidence,
    video_fps: float = FPS,
    first_frame: int | None = None,
    last_frame: int | None = None,
    start: Mapping[int, Placement] | None = None,
    initial_world_pos: Mapping[Side, tuple[float, float]] | None = None,
    max_initial_shift: float = MAX_OFFSET,
    reject_stage_jumps: bool = False,
    stage_jump_guard: StageJumpGuard = StageJumpGuard(),
) -> Bundle:
    """What the readers saw, as one row per fighter and engine frame, in `world` coordinates.

    Takes the rows of `stage_ledges`, `fighter_pos`, `damage_pct`, and `stocks`, and passes over all others.
    Seat 0 is the left side of the HUD. `video_fps` is the rate at which the video counts its frames, and not
    that at which the readers sampled it. Proposals count engine frames already.

    Nothing is filled in. A frame that no reader looked at, a repeated picture, and a fighter who was not
    found are rows with `visible=False`. So at 15 pictures per second three of four frames are blind. A state
    is used only where the tracker saw the fighter in that very frame, although proposals have one for the
    frames between: their crops lie on a line between two sightings.

    The tracker reports the tip of the tag, `tag_height_world` above the feet, where the engine has its origin.
    The height is that of a standing fighter. Crouching or in the air the tag is a few units off.

    `initial_world_pos` is where fighters stood before the first frame, by side. With it the constant error of the
    tracker is taken off: see `calibrate_initial_offset`. With `reject_stage_jumps=True`, stage-lock snaps and
    unphysical teleports are causally masked to `None`: see `filter_stage_jumps`.
    """
    if not (math.isfinite(video_fps) and video_fps > 0):
        raise ValueError("video_fps must be positive")
    if initial_world_pos is not None and not set(initial_world_pos) <= set(SIDES):
        raise ValueError(f"initial_world_pos must be by {SIDES}, got {sorted(initial_world_pos)}")
    to_world = MgptBackendConfig(coord_mode="stage_relative", ledge_x=ledge_x).to_world
    proposals = sorted(proposals, key=lambda p: (p.frame, p.seat))
    seen: dict[tuple[int, int], dict[str, Any]] = {}  # by frame and seat
    stage_sure: dict[int, bool] = {}
    frames = {p.frame for p in proposals}
    for row in observations:
        if row.field not in ("stage_ledges", "fighter_pos", "damage_pct", "stocks"):
            continue
        frame = round(row.frame * FPS / video_fps)
        frames.add(frame)
        known = row.value is not None and row.status in ("ok", "weak") and not row.meta.get("duplicate_frame")
        if row.field == "stage_ledges":
            stage_sure[frame] = known and (row.confidence or 0.0) >= min_stage_confidence
            continue
        entry = seen.setdefault((frame, SIDES.index(row.screen_side)), {})  # type: ignore[arg-type]
        if row.field in entry:
            raise ValueError(f"two rows of {row.field} for the {row.screen_side} side in frame {frame}")
        entry[row.field] = row.value if known else None
    if not frames and (first_frame is None or last_frame is None):
        raise ValueError("nothing was observed")
    first = min(frames) if first_frame is None else first_frame
    last = max(frames) if last_frame is None else last_frame
    states = {(p.state_frame, p.seat): (p.state, p.state_probs[p.state]) for p in proposals}

    def observed(frame: int, seat: int) -> VideoObservationFrame:
        entry = seen.get((frame, seat), {})
        place, damage, stocks = (entry.get(name) for name in ("fighter_pos", "damage_pct", "stocks"))
        x = y = state = sure = None
        # Without a stage there is no place. Off the screen the tracker reports the bubble, not the fighter.
        if place and not place["offscreen"] and place["stage_rel_x"] is not None and stage_sure.get(frame, True):
            x, tip = to_world(place["stage_rel_x"], place["stage_rel_y"])
            y = tip - tag_height_world
            state, sure = states.get((frame, seat), (None, None))
        return VideoObservationFrame(
            frame, seat, x, y, state, None if damage is None else float(damage), None if stocks is None else int(stocks),
            visible=any(v is not None for v in (x, damage, stocks)), state_confidence=sure,
        )  # fmt: skip

    bundle = Bundle(
        [p for p in proposals if first <= p.frame <= last],
        [observed(f, seat) for f in range(first, last + 1) for seat in range(len(SIDES))],
        start=dict(start or {}), first_frame=first, last_frame=last,
    )  # fmt: skip
    places = {SIDES.index(side): place for side, place in initial_world_pos.items()} if initial_world_pos is not None else None
    if places is not None:
        bundle = calibrate_initial_offset(bundle, places, max_shift=max_initial_shift)
    if reject_stage_jumps:
        bundle = filter_stage_jumps(bundle, ledge_x=ledge_x, initial_places=places, guard=stage_jump_guard)
    return bundle


def audit_report(result: ReconstructionResult, backend: MgptMatchEnvBackend) -> dict[str, Any]:
    """What the engine made of the proposals. No path of this machine is in it."""
    c = backend.config
    inputs = result.reconstructed_inputs
    frames = result.last_frame - result.first_frame + 1

    def change(seat: int) -> dict[str, Any]:
        before, after = result.open_loop_metrics[seat], result.closed_loop_metrics[seat]
        names = ("position_mae", "position_p95", "state_accuracy", "damage_match", "stock_match", "divergent_frames", "compared_frames")
        return {name: {"open_loop": getattr(before, name), "closed_loop": getattr(after, name)} for name in names}

    return {
        "format": FORMAT,
        "engine": {
            "coord_mode": c.coord_mode, "ledge_x": c.ledge_x, "side_of_port": list(c.side_of_port),
            "guard_hold_bit": c.guard_hold_bit, "tap_jump": c.tap_jump, "stocks": c.stocks, "snapshots_made": backend.snapshots_made,
        },
        "frames": frames,
        "fully_verified": result.fully_verified,
        "open_loop_to_closed_loop": {str(s): change(s) for s in result.seats},
        "unresolved_rate": sum(i.provenance == "unresolved" for i in inputs) / len(inputs),
        "ambiguous_rate": sum(i.ambiguous for i in inputs) / len(inputs),
        "sim_steps": result.sim_steps,
        "sim_steps_per_frame": result.sim_steps / frames,
        "reconstruction": result.to_dict(),
    }  # fmt: skip


def run_closed_loop_on_bundle(
    bundle: Bundle | str | pathlib.Path | Iterable[str | pathlib.Path],
    backend: MgptMatchEnvBackend,
    report: str | pathlib.Path | None = None,
    *,
    verifier: VerifierConfig = VerifierConfig(),
    held_inputs: Mapping[int, int] | None = None,
) -> dict[str, Any]:
    """Reconstruct the seats of `backend` from a bundle, and write what came of it as JSON.

    The backend must stand where the match begins, unless the bundle has a `start`. Places are converted to
    the coordinates of the backend. `verifier.tolerance` is in stage units, whatever these are.
    """
    if not isinstance(bundle, Bundle):
        bundle = Bundle.read(*([bundle] if isinstance(bundle, (str, pathlib.Path)) else bundle))
    config = backend.config
    if snapshots_needed(verifier) > config.max_snapshots:
        raise ValueError(f"this search can hold {snapshots_needed(verifier)} snapshots, and max_snapshots is {config.max_snapshots}")
    here = bundle.in_coordinates_of(config)
    if here.start or held_inputs is not None:
        backend.place_fighters(here.start, held_inputs=held_inputs)
    result = ClosedLoopReconstructor(backend, replace(verifier, tolerance=config.tolerance(verifier.tolerance))).reconstruct(
        here.proposals, here.observations, seats=config.seats, first_frame=here.first_frame, last_frame=here.last_frame
    )
    out = audit_report(result, backend)
    if report is not None:
        pathlib.Path(report).write_text(json.dumps(out, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    return out


def main(argv: Sequence[str] | None = None) -> int:
    defaults = MgptBackendConfig()
    p = argparse.ArgumentParser(description="Replay proposed inputs in mgpt_py, search where the video disagrees, and write an audit (Pillar 2).")
    p.add_argument("bundle", nargs="+", help="JSONL with proposals and observations, in one file or in several")
    p.add_argument("--out", required=True, help="JSON report, in a private or gitignored folder")
    p.add_argument("--fighters", nargs=2, required=True, metavar=("PORT0", "PORT1"), help="names in the game's files, such as marth robot")
    p.add_argument("--seat-id", type=int, help="the engine's number of this pair, if mgpt_py has no seat_of")
    p.add_argument("--seed", type=int)
    p.add_argument("--port0-side", choices=SIDES, default="left", help="side of the HUD where port 0 is")
    p.add_argument("--ledge-x", type=float, default=defaults.ledge_x, help="half the width of the stage, in stage units")
    p.add_argument("--start-path", help="recorded start of the match, for the engine")
    p.add_argument("--stocks", type=int, default=defaults.stocks)
    p.add_argument("--tap-jump", action="store_true", help="the players had tap jump on")
    p.add_argument("--guard-hold", action="store_true", help="lock every shield, as two shield buttons do")
    p.add_argument("--analog", action="store_true", help="also try sticks between neutral and full: VerifierConfig.analog")
    p.add_argument("--max-sim-steps", type=int, default=VerifierConfig().max_total_sim_steps)
    args = p.parse_args(argv)
    bundle = Bundle.read(*args.bundle)
    config = MgptBackendConfig(
        ledge_x=args.ledge_x, side_of_port=("left", "right") if args.port0_side == "left" else ("right", "left"), seats=bundle.seats,
        guard_hold_bit=args.guard_hold, tap_jump=args.tap_jump, stocks=args.stocks, start_path=args.start_path,
    )  # fmt: skip
    backend = MgptMatchEnvBackend.from_matchup(*args.fighters, config, seat_id=args.seat_id, seed=args.seed)
    verifier = (VerifierConfig.analog if args.analog else VerifierConfig)(max_total_sim_steps=args.max_sim_steps)
    report = run_closed_loop_on_bundle(bundle, backend, args.out, verifier=verifier)
    print(json.dumps({k: v for k, v in report.items() if k != "reconstruction"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
