"""`MgptMatchEnvBackend` against a stand-in for `mgpt_py`, so that no engine is needed.

`FakeMatchEnv` keeps what makes the real one tricky: words of 8 bytes, tuples in `info`, and a scorekeeper
that `take_state` does not copy. Its physics are those of `Arena`.
"""

from __future__ import annotations

import gc
import itertools
import json
import math
import subprocess
import sys
import types
from dataclasses import replace

import numpy as np
import pytest

import smash_vl.m3.inverse_dynamics as idm
import smash_vl.m3.mgpt_backend as mb
from smash_vl.m3.closed_loop_verifier import BackendError, ClosedLoopReconstructor, SimAction, VerifierConfig, VideoObservationFrame, stick_grid
from smash_vl.m3.mgpt_backend import Bundle, MgptBackendConfig, MgptMatchEnvBackend, Placement
from smash_vl.readers.tracking import FighterObservation, StageGeometry
from smash_vl.schema import Observation
from test_closed_loop_verifier import Arena, Fighter, blind_frames, film, guess, perform

STATUS = {"grounded": 0x00, "airborne": 0x0B, "ledge_hang": 0x77, "shielding": 0x1C, "hitstun": 0x48, "dead_or_standby": 0x1D6}
WORD = np.dtype([("buttons", "<u4"), ("lx", "i1"), ("ly", "i1"), ("rx", "i1"), ("ry", "i1")])
NAMES = ("marth", "robot", "captain")
SWAPPED = ("right", "left")


class FakeMatchEnv:
    made = 0

    def __init__(self, num_envs=1, threads=1, seats=None, stocks=3, max_steps=25_198, start_path=None, unfinished=False) -> None:
        assert num_envs == threads == len(seats) == 1
        type(self).made += 1
        self.names = NAMES[seats[0] // 3], NAMES[seats[0] % 3]
        self.stocks, self.max_steps = stocks, max_steps
        self.reset()

    def reset(self, seeds=None) -> None:
        self.arena = Arena(-20.0, 20.0)
        self.clock, self.random = 0, 1 + (seeds or 0)
        self.deaths, self.was_ko, self.steps, self.over = [0, 0], [False, False], 0, False  # the scorekeeper

    def step_inputs(self, inputs, weight=0.0, reward_terms=0):
        assert inputs.shape == (1, 2) and inputs.dtype == np.uint64 and inputs.flags.c_contiguous
        if self.over:
            raise ValueError("reset required for env 0")
        actions = []
        for w in inputs.view(WORD)[0]:
            x, y = (int(v / 80) for v in (w["lx"], w["ly"]))  # -1, 0, or 1
            stick = {(0, 0): "neutral", (1, 0): "right", (1, 1): "up_right", (0, 1): "up", (-1, 1): "up_left", (-1, 0): "left",
                     (-1, -1): "down_left", (0, -1): "down", (1, -1): "down_right"}[x, y]  # fmt: skip
            down = [b for b, bit in (("attack", 1), ("special", 2), ("jump", 4), ("shield", 8), ("grab", 16)) if w["buttons"] & bit]
            actions.append(SimAction(stick, tuple(down)))
        self.arena.step(actions)
        self.clock, self.random = self.clock + 1, self.random * 48271 % 0x7FFFFFFF
        for i, f in enumerate(self.arena.fighters):
            ko = f.gone > 0
            self.deaths[i] += ko and not self.was_ko[i]
            self.was_ko[i] = ko
        self.steps += 1
        self.over = max(self.deaths) >= self.stocks or self.steps >= self.max_steps

    def take_state(self, other, env_idx) -> None:
        assert other is not self and env_idx == 0
        self.arena.restore(other.arena.snapshot())
        self.clock, self.random = other.clock, other.random

    def state_hash(self, env_idx) -> int:
        return hash((self.arena.snapshot(), self.clock, self.random)) & 0xFFFFFFFFFFFFFFFF

    def place_fighter(self, env_idx, port, x, y, damage, facing) -> None:
        held = self.arena.fighters[port].held
        self.arena.fighters[port] = Fighter(x, y, facing=int(facing), damage=damage, held=held)
        self.was_ko[port] = False

    def info(self, env_idx):
        rows = tuple(
            row(f.x, f.y, STATUS[f.state], facing=float(f.facing), grounded=not (f.air or f.ledge or f.gone), damage=f.damage,
                stocks=max(0, self.stocks - self.deaths[i]), name=self.names[i])
            for i, f in enumerate(self.arena.fighters)
        )  # fmt: skip
        values = [[float(f.stun)] for f in self.arena.fighters]
        return {"frame": self.clock, "step": self.steps, "done": self.over, "fighters": rows, "values": values}


def row(x=0.0, y=0.0, status=0, *, facing=1.0, grounded=True, damage=0.0, stocks=3, rebirth=False, name="marth"):
    """A tuple of `info["fighters"]`, as the engine lays it out."""
    return (0, 21, x, y, facing, damage, status, 0.0, int(grounded), 2, stocks, int(rebirth), 0, 0.0, 0.0, 50.0, name, "", "")


def make(stocks=3, max_steps=25_198) -> FakeMatchEnv:
    return FakeMatchEnv(seats=[1], stocks=stocks, max_steps=max_steps)


def engine(config=MgptBackendConfig(), **rules) -> MgptMatchEnvBackend:
    return MgptMatchEnvBackend(make(**rules), lambda: make(**rules), config)


@pytest.fixture
def mgpt_py(monkeypatch):
    module = types.ModuleType("mgpt_py")
    module.MatchEnv = FakeMatchEnv
    module.seat_of = lambda a, b: NAMES.index(a) * 3 + NAMES.index(b)
    monkeypatch.setitem(sys.modules, "mgpt_py", module)
    return module


# ------------------------------------------------------------------------------- inputs

ZONES = {
    "neutral": (0, 0), "right": (127, 0), "up_right": (90, 90), "up": (0, 127), "up_left": (-90, 90),
    "left": (-127, 0), "down_left": (-90, -90), "down": (0, -127), "down_right": (90, -90),
}  # fmt: skip
BITS = {"attack": 0x1, "special": 0x2, "jump": 0x4, "shield": 0x8, "grab": 0x18}


def test_every_input_has_its_exact_bits_and_comes_back():
    assert set(ZONES) == set(idm.STICK_9) and set(BITS) == set(idm.BUTTONS)
    assert (mb.ATTACK, mb.SPECIAL, mb.JUMP, mb.GUARD, mb.CATCH, mb.GUARD_HOLD, mb.TAP_JUMP) == (1, 2, 4, 8, 0x10, 0x10000, 0x8000)
    for zone, (x, y) in ZONES.items():
        for pressed in itertools.product((False, True), repeat=5):
            names = tuple(b for b, on in zip(BITS, pressed) if on)
            bits = sum({1 << i for b in names for i in range(5) if BITS[b] >> i & 1})
            word = mb.pack_discrete_action(SimAction(zone, names))
            assert word == bits | (x & 0xFF) << 32 | (y & 0xFF) << 40
            assert np.array([word], np.uint64).view(WORD)[0].tolist() == (bits, x, y, 0, 0)
            seen = {*names, "shield"} if "grab" in names else set(names)
            assert mb.unpack_action_word(word) == SimAction(zone, tuple(seen))


def test_settings_add_bits_and_sticks_are_rounded():
    shield, grab = SimAction(buttons=("shield",)), SimAction(buttons=("grab",))
    assert mb.pack_discrete_action(shield) == 0x8
    assert mb.pack_discrete_action(shield, guard_hold_bit=True) == 0x10008
    assert mb.pack_discrete_action(grab, guard_hold_bit=True) == 0x18  # no shield is held
    assert mb.pack_discrete_action(SimAction(), tap_jump=True) == 0x8000
    assert mb.unpack_action_word(0x18008) == shield
    assert [mb.stick_byte(v) for v in (-2, -1, -0.5, 0, 0.5, 1, 2)] == [-127, -127, -64, 0, 64, 127, 127]
    assert mb.unpack_input(mb.pack_discrete_action(shield, stick_xy=(0.25, -0.75))) == (8, 32, -95, 0, 0)
    assert mb.unpack_input(mb.pack_input(0xDEADBEEF, -128, 127, -1, 1)) == (0xDEADBEEF, -128, 127, -1, 1)
    for bad in ((1 << 32, 0), (-1, 0), (0, 128), (0, -129)):
        with pytest.raises(ValueError, match="does not fit"):
            mb.pack_input(*bad)
    with pytest.raises(ValueError, match="no such stick"):
        mb.stick_byte(float("nan"))


def test_a_half_tilt_is_57_and_a_full_one_127():
    for zone, sign in (("right", 1), ("left", -1)):
        assert mb.unpack_input(mb.pack_discrete_action(SimAction(zone))) == (0, sign * 127, 0, 0, 0)
        assert mb.unpack_input(mb.pack_discrete_action(SimAction.tilted(sign * 0.45, 0, ("jump",)))) == (4, sign * 57, 0, 0, 0)
    assert mb.unpack_input(mb.pack_discrete_action(SimAction.tilted(0, -0.45))) == (0, 0, -57, 0, 0)
    assert mb.unpack_input(mb.pack_discrete_action(SimAction.tilted(-1, 0.45))) == (0, -127, 57, 0, 0)
    assert mb.pack_discrete_action(SimAction.tilted(0.45, 0), stick_xy=(1, 0)) == mb.pack_discrete_action(SimAction("right"))
    for action in stick_grid((0.45,)):  # the direction survives the engine's bytes
        assert mb.unpack_action_word(mb.pack_discrete_action(action)).stick == action.stick
    b = engine()
    sent = []
    play, b._env.step_inputs = b._env.step_inputs, lambda words, *rest: (sent.append(words.tolist()[0][0]), play(words, *rest))
    for action in (SimAction("right"), SimAction.tilted(0.45, 0), SimAction("right")):  # words are kept by action
        b.step((action,))
    assert sent == [127 << 32, 57 << 32, 127 << 32]


def test_actions_reach_the_port_of_their_seat():
    jump, left = SimAction(buttons=("jump",)), SimAction("left")
    for sides, seats, actions, want in (
        (("left", "right"), (0, 1), (jump, left), (4, 0x81 << 32)),
        (SWAPPED, (0, 1), (jump, left), (0x81 << 32, 4)),
        (("left", "right"), (1, 0), (jump, left), (0x81 << 32, 4)),
        (("left", "right"), (0, 1), (jump,), (4, 0)),  # the opponent does nothing
        (("left", "right"), (1,), (jump,), (0, 4)),
        (SWAPPED, (1,), (jump,), (4, 0)),
    ):
        b = engine(MgptBackendConfig(side_of_port=sides, seats=seats))
        sent = []
        play, b._env.step_inputs = b._env.step_inputs, lambda words, *rest: (sent.append(words.copy()), play(words, *rest))
        assert len(b.step(actions).fighters) == len(actions)
        assert sent[0].tolist() == [list(want)]
    with pytest.raises(ValueError, match="2 actions"):
        b.step((jump, left))


# ------------------------------------------------------------------------------ readout


def test_places_in_both_coordinates_and_on_both_sides():
    info = {"fighters": (row(40.0, 16.0, damage=12.5, stocks=2), row(-80.0, -8.0, stocks=1))}
    world, relative = MgptBackendConfig(ledge_x=80.0), MgptBackendConfig(coord_mode="stage_relative", ledge_x=80.0)
    a, b = mb.info_to_sim_frame(info, world).fighters
    assert (a.x, a.y, a.damage, a.stocks) == (40.0, 16.0, 12.5, 2) and (b.x, b.y, b.stocks) == (-80.0, -8.0, 1)
    a, b = mb.info_to_sim_frame(info, relative).fighters
    assert (a.x, a.y) == (0.5, -0.1) and (b.x, b.y) == (-1.0, 0.05)
    for config in (world, relative):
        turned = mb.info_to_sim_frame(info, replace(config, side_of_port=SWAPPED))
        assert turned.fighters == mb.info_to_sim_frame(info, config).fighters[::-1]
        assert config.to_world(*config.from_world(33.0, -7.0)) == pytest.approx((33.0, -7.0))
    assert [f.stocks for f in mb.info_to_sim_frame(info, replace(world, side_of_port=SWAPPED), stocks=(3, 2)).fighters] == [2, 3]


def test_stage_relative_is_what_the_tracker_calls_so():
    """A camera that shows 4 pixels per unit, with the picture's y down."""
    config = MgptBackendConfig(coord_mode="stage_relative", ledge_x=80.0)

    def pixel(x: float, y: float) -> tuple[float, float]:
        return 640 + 4 * x, 500 - 4 * y

    stage = StageGeometry(pixel(-80, 0), pixel(80, 0), 500.0, 640.0, 1.0, "ok")
    for x, y in ((-80, 0), (80, 0), (0, 30), (95, -20)):
        assert config.from_world(x, y) == pytest.approx(stage.relative(*pixel(x, y)))


def test_tolerances_follow_the_coordinates():
    world = idm.Tolerance()
    assert MgptBackendConfig().tolerance(world) == world
    small = MgptBackendConfig(coord_mode="stage_relative", ledge_x=80.0).tolerance(world)
    assert (small.x, small.y, small.damage) == (3 / 80, 5 / 160, world.damage)


@pytest.mark.parametrize(
    "status, grounded, hitstun, state",
    [
        (0x00, True, 0, "grounded"), (0x16, True, 0, "grounded"), (0x0B, False, 0, "airborne"), (0x0E, False, 0, "airborne"),
        (0x76, False, 0, "ledge_hang"), (0x77, False, 0, "ledge_hang"), (0x79, False, 0, "ledge_hang"), (0x7B, False, 0, "ledge_hang"),
        (0x79, True, 0, "grounded"), (0x75, False, 0, "airborne"), (0x7C, False, 0, "airborne"),
        (0x1B, True, 0, "shielding"), (0x1C, True, 0, "shielding"), (0x1E, True, 3, "shielding"), (0x1D, True, 0, "grounded"),
        (0x48, False, 9, "hitstun"), (0x47, True, 9, "hitstun"), (0x0E, False, 2, "hitstun"), (0x48, False, 0, "airborne"),
        (0x10, False, 0, "helpless"), (0xB5, False, 0, "dead_or_standby"), (0x1D6, False, 0, "dead_or_standby"),
    ],
)  # fmt: skip
def test_states_are_those_of_the_training_labels(status, grounded, hitstun, state):
    info = {"fighters": (row(), row(status=status, grounded=grounded)), "values": [[0.0], [float(hitstun)]]}
    assert mb.engine_state(info, 1) == state and mb.engine_state(info, 0) == "grounded"


def test_states_without_hitstun_and_on_the_revival_platform():
    for status in range(0x47, 0x4F):
        assert mb.engine_state({"fighters": (row(status=status, grounded=False),)}, 0) == "hitstun"
    info = {"fighters": (row(status=0xB6, grounded=False, rebirth=True),)}
    assert mb.engine_state(info, 0) == idm.coarse_state(0xB6, 2) == "airborne"
    assert mb.engine_state(info, 0, rebirth_is_standby=True) == "dead_or_standby"


# ---------------------------------------------------------------------------- snapshots


def test_a_restored_fight_goes_on_as_before():
    inputs, real = perform(160, 3, -20.0, 20.0)
    b = engine()
    saved, hashes = [], []
    for joint, frame in zip(zip(*inputs), real):
        saved.append(b.snapshot())
        hashes.append(b._env.state_hash(0))
        assert b.step(joint) == frame
    for start in (150, 0, 77, 0):
        b.restore(saved[start])
        assert b._env.state_hash(0) == hashes[start] == saved[start].state_hash
        assert [b.step(joint) for joint in zip(*(i[start:] for i in inputs))] == real[start:]


def test_environments_are_used_again():
    b = engine(MgptBackendConfig(max_snapshots=3))
    before = FakeMatchEnv.made
    for _ in range(50):
        kept = b.snapshot()  # the one before is dropped here
        b.step((SimAction("right"),))
    gc.collect()
    b.release_snapshot(kept)
    b.release_snapshot(kept)  # twice is once
    assert b.snapshots_made == FakeMatchEnv.made - before == 2 and len(b._pool.free) == 2
    with pytest.raises(BackendError, match="released"):
        b.restore(kept)
    three = [b.snapshot() for _ in range(3)]
    assert len({id(s.env) for s in three}) == 3
    with pytest.raises(BackendError, match="max_snapshots"):
        b.snapshot()


def test_a_damaged_snapshot_is_refused():
    b = engine()
    saved = b.snapshot()
    saved.env.random += 1  # the next random number is part of the fight
    with pytest.raises(BackendError, match="hash"):
        b.restore(saved)
    saved = b.snapshot()
    saved.state_hash ^= 1
    with pytest.raises(BackendError, match="hash"):
        b.restore(saved)


OFF = SimAction("down_left")  # off the stage, and off the ledge


def lose_a_stock(b: MgptMatchEnvBackend) -> list:
    return [b.step((OFF, SimAction())) for _ in range(150)]


def test_stocks_lost_in_a_dropped_branch_come_back():
    b = engine()
    start = b.snapshot()
    first = lose_a_stock(b)
    assert first[-1].fighters[0].stocks == 2 and first[-1].fighters[1].stocks == 3
    for _ in range(4):  # the engine's own count would end the match in the third
        b.restore(start)
        assert lose_a_stock(b) == first
    naive, slot = make(), make()
    slot.take_state(naive, 0)
    for _ in range(150):
        naive.step_inputs(np.array([[mb.pack_discrete_action(OFF), 0]], np.uint64))
    naive.take_state(slot, 0)
    assert naive.info(0)["fighters"][0][10] == 2  # so the stand-in has the trap


def test_a_snapshot_in_the_middle_of_a_ko_does_not_count_it_twice():
    b = engine()
    assert any(b.step((OFF,)).fighters[0].state == "dead_or_standby" for _ in range(150))
    saved = b.snapshot()
    for _ in range(2):
        assert b.step((SimAction(),)).fighters[0][2:] == ("dead_or_standby", 0.0, 2)
        b.restore(saved)


@pytest.mark.parametrize("rules", [{"stocks": 1}, {"max_steps": 100}])
def test_a_finished_match_stands_still(rules):
    b = engine(**rules)
    start = b.snapshot()
    frames = lose_a_stock(b)
    end = b.snapshot()
    assert frames[-1] == frames[-20] == b.step((SimAction("right"), SimAction("left")))
    b.restore(start)
    assert b.step((OFF, SimAction())) == frames[0]
    b.restore(end)
    assert b.step((SimAction(), SimAction())) == frames[-1]


def test_fighters_are_placed_by_seat():
    config = MgptBackendConfig(coord_mode="stage_relative", ledge_x=80.0, side_of_port=SWAPPED)
    b = engine(config)
    left, right = b.place_fighters({0: Placement(-0.5, -0.1, 30.0, stocks=2), 1: Placement(0.25, facing=1.0)}).fighters
    assert (left.x, left.y, left.damage, left.stocks) == (-0.5, pytest.approx(-0.1), 30.0, 2) and (right.x, right.stocks) == (0.25, 3)
    rows = b._env.info(0)["fighters"]
    assert rows[1][2:6] == (-40.0, pytest.approx(16.0), 1.0, 30.0) and rows[0][2:6] == (20.0, 0.0, 1.0, 0.0)
    saved = b.snapshot()
    b.step((SimAction(), SimAction()))
    b.restore(saved)
    assert b.frame.fighters == (left, right)


# ------------------------------------------------------------------------------- import


def test_the_engine_is_imported_only_when_a_match_is_made():
    code = """
import sys
sys.modules["mgpt_py"] = None  # importing it raises
from smash_vl.m3.mgpt_backend import MgptMatchEnvBackend
try:
    MgptMatchEnvBackend.from_matchup("marth", "robot")
except ImportError:
    print("ok")
"""
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env={"PYTHONPATH": ":".join(sys.path)}).stdout == "ok\n"


def test_a_match_is_made_by_name(mgpt_py):
    config = MgptBackendConfig(stocks=2)
    b = MgptMatchEnvBackend.from_matchup("captain", "robot", config, seed=7)
    assert b._env.names == ("captain", "robot") and b._env.stocks == 2 and b._env.random == 8
    assert b.snapshot().env.names == ("captain", "robot") and b.snapshot().env.stocks == 2
    del mgpt_py.seat_of
    with pytest.raises(BackendError, match="seat_id"):
        MgptMatchEnvBackend.from_matchup("captain", "robot")
    assert MgptMatchEnvBackend.from_matchup("captain", "robot", seat_id=7)._env.names == ("captain", "robot")
    with pytest.raises(BackendError, match="seat_id 5"):
        MgptMatchEnvBackend.from_matchup("captain", "robot", seat_id=5)


def test_bad_settings_are_refused():
    for change in ({"coord_mode": "pixels"}, {"ledge_x": 0.0}, {"side_of_port": ("left", "left")}, {"seats": ()}, {"seats": (0, 0)},
                   {"seats": (2,)}, {"stocks": 0}, {"max_snapshots": 0}):  # fmt: skip
        with pytest.raises(ValueError):
            MgptBackendConfig(**change)


# -------------------------------------------------------------------------- end to end

FRAMES = 80


def filmed(side_of_port=("left", "right"), ports=(0, 1)) -> tuple[Bundle, list]:
    """A match in the engine, and what half of its frames tell: proposals like the pilot's, and noisy places."""
    inputs, real = perform(FRAMES, 1, -20.0, 20.0)
    proposals, seen = [], []
    for port in ports:
        seat = mb.SIDES.index(side_of_port[port])
        blind = blind_frames(FRAMES, 0.5, np.random.default_rng([1, 4, port]))
        proposals += guess(inputs[port], 1, seat=seat, blind=blind)
        seen += [replace(o, seat=seat) for o in film(real, 1, seat=port, blind=blind)]
    return Bundle(proposals, seen), real


def gaps(report: dict, real, config: MgptBackendConfig) -> dict[int, float]:
    """Mean distance of the reconstructed match from the real one, in all frames, seen or not."""
    b = engine(replace(config, coord_mode="world"))
    rows = iter(report["reconstruction"]["reconstructed_inputs"])
    out: dict[int, list[float]] = {s: [] for s in config.seats}
    for frame in real:
        run = b.step(tuple(SimAction(r["stick"], tuple(r["buttons"])) for r in itertools.islice(rows, len(config.seats))))
        for seat, f in zip(config.seats, run.fighters):
            there = frame.fighters[config.port_of(seat)]
            out[seat].append(float(np.hypot(f.x - there.x, f.y - there.y)))
    return {s: float(np.mean(v)) for s, v in out.items()}


@pytest.mark.parametrize("coord_mode, sides", [("world", ("left", "right")), ("world", SWAPPED), ("stage_relative", SWAPPED)])
def test_the_loop_closes_through_the_engine(tmp_path, coord_mode, sides):
    bundle, real = filmed(sides)
    config = MgptBackendConfig(coord_mode=coord_mode, side_of_port=sides, ledge_x=80.0)
    blind = [o for o in bundle.observations if not o.visible]
    assert 0.45 < len(blind) / len(bundle.observations) < 0.55
    bundle.write(tmp_path / "bundle.jsonl")
    assert Bundle.read(tmp_path / "bundle.jsonl") == bundle
    b = engine(config)
    report = mb.run_closed_loop_on_bundle(tmp_path / "bundle.jsonl", b, tmp_path / "report.json")
    assert json.loads((tmp_path / "report.json").read_text()) == json.loads(json.dumps(report))
    unit = 1.0 if coord_mode == "world" else 1 / 80
    for seat in ("0", "1"):
        m = report["open_loop_to_closed_loop"][seat]
        assert m["position_mae"]["open_loop"] > 8 * unit > 2.5 * unit > m["position_mae"]["closed_loop"]
        assert m["state_accuracy"]["closed_loop"] > max(0.85, m["state_accuracy"]["open_loop"])
        assert m["divergent_frames"]["closed_loop"] < m["divergent_frames"]["open_loop"] / 4
    assert max(gaps(report, real, config).values()) < 4  # and where nothing was seen
    assert report["unresolved_rate"] < 0.15
    assert report["sim_steps"] > FRAMES * 2 and report["frames"] == FRAMES
    assert b.snapshots_made <= mb.snapshots_needed()


def test_one_fighter_against_one_who_does_nothing(tmp_path):
    move = [SimAction("left")] * 20 + [SimAction("left", ("jump",))] * 4 + [SimAction("left")] * 26
    config = MgptBackendConfig(seats=(1,))
    b = engine(config)
    real = [b.step((a,)) for a in move]
    seen = [VideoObservationFrame(i, 1, *f.fighters[0][:3]) for i, f in enumerate(real, 1)]
    proposals = guess([SimAction("left")] * 50, 1, seat=1, accuracy=1.0)
    report = mb.run_closed_loop_on_bundle(Bundle(proposals, seen), engine(config))
    assert report["fully_verified"] and list(report["open_loop_to_closed_loop"]) == ["1"]
    assert any("jump" in i["buttons"] and 18 <= i["frame"] <= 24 for i in report["reconstruction"]["reconstructed_inputs"])


def test_an_engine_that_restores_only_a_part_is_caught():
    b = engine()
    forget = b._env.take_state
    b._env.take_state = lambda other, i: (forget(other, i), setattr(b._env.arena.fighters[0], "vx", 0.5))
    bundle, _ = filmed()
    with pytest.raises(BackendError, match="hash"):
        ClosedLoopReconstructor(b).reconstruct(bundle.proposals, bundle.observations, seats=(0, 1))


def test_the_start_of_a_bundle_and_its_first_frame():
    config = MgptBackendConfig(ledge_x=80.0)
    places = {0: Placement(-0.5, damage=20.0), 1: Placement(0.5)}
    b = engine(config)
    b.place_fighters({0: Placement(-40.0, damage=20.0), 1: Placement(40.0)})
    end = [b.step((SimAction("right"), SimAction())) for _ in range(10)][-1].fighters
    seen = [VideoObservationFrame(10, s, f.x / 80, -f.y / 160, f.state, f.damage) for s, f in enumerate(end)]
    sure = [replace(p, top_k_actions=[idm.CandidateAction("right", (), 0.9)]) for p in guess([SimAction("right")] * 10, 1)]
    report = mb.run_closed_loop_on_bundle(Bundle(sure, seen, "stage_relative", places, first_frame=1), engine(config))
    assert report["frames"] == 10 and report["open_loop_to_closed_loop"]["0"]["position_mae"]["open_loop"] < 1e-9
    with pytest.raises(ValueError, match="max_snapshots"):
        mb.run_closed_loop_on_bundle(Bundle(sure, seen), engine(replace(config, max_snapshots=5)))


def test_exact_inputs_reach_the_port_of_their_seat():
    b = engine(MgptBackendConfig(side_of_port=SWAPPED, seats=(0,)))
    sent = []
    play, b._env.step_inputs = b._env.step_inputs, lambda words, *rest: (sent.append(words.tolist()), play(words, *rest))
    word = mb.pack_input(0x8004, 100, -3)
    assert len(b.step_words({0: word}).fighters) == 1 and b.frame == b.step_words({0: word, 1: 8})
    assert sent == [[[0, word]], [[8, word]]]
    with pytest.raises(ValueError, match="seats must be 0 or 1"):
        b.step_words({2: 0})


# ------------------------------------------------------------- from the readers' rows

LEDGE_X = 80.0
TAG = 16.0


def watched(frame: int, *fighters, damage=(None, None), stocks=(None, None), stage=True, sure=1.0, duplicate=False, turn=0.0) -> list[Observation]:
    """The readers' rows for one picture of a camera with 4 pixels per unit. A fighter is where the engine has him, or `None`, or "off"."""

    def pixel(x: float, y: float) -> tuple[float, float]:
        return 640 + 4 * x, 500 - 4 * y + turn * x

    def told(side: str, name: str, value, confidence=0.9) -> Observation:
        status = "unknown" if value is None else "ok"
        return Observation(frame, frame / 60, None, side, name, value, confidence, status, "", "test", meta={"duplicate_frame": duplicate})

    deck = StageGeometry(pixel(-LEDGE_X, 0), pixel(LEDGE_X, 0), 500.0, 8 * LEDGE_X, sure, "ok")
    rows = [told("global", "stage_ledges", deck.to_value() if stage else None, sure), told("global", "timer", 120.0)]
    for side, f, d, n in zip(mb.SIDES, fighters, damage, stocks):
        value = None
        if f is not None:
            at = pixel(0, 50) if f == "off" else pixel(f[0], f[1] + TAG)
            relative = deck.relative(*at) if stage and f != "off" else (None, None)
            value = FighterObservation(side, *at, 0.0, 0.0, f == "off", None, *relative, 0.9).to_value()
        rows += [told(side, "fighter_pos", value), told(side, "damage_pct", d), told(side, "stocks", n)]
    return rows


def proposed(frames, seat: int = 0, state: str = "airborne", chance: float = 0.9) -> list[idm.ActionProposal]:
    rest = (1 - chance) / (len(idm.STATES) - 1)
    some = guess([SimAction("right")] * (max(frames) + 1), 1, seat=seat, accuracy=1.0)[0]
    probs = {s: chance if s == state else rest for s in idm.STATES}
    return [replace(some, frame=f, state_frame=f, state=state, state_probs=probs) for f in frames]


def test_pictures_at_15_per_second_leave_the_frames_between_blind():
    rows = [r for f in (8, 12, 16) for r in watched(f, (f, 0.0), (-f, 25.0), damage=(f, 0), stocks=(3, 2))]
    bundle = mb.bundle_from_observations(rows, [*proposed(range(8, 17)), *proposed(range(8, 17), 1, "grounded", 0.6)], ledge_x=LEDGE_X)
    assert (bundle.first_frame, bundle.last_frame, bundle.coord_mode, bundle.seats) == (8, 16, "world", (0, 1))
    assert [(o.frame, o.seat) for o in bundle.observations] == [(f, s) for f in range(8, 17) for s in (0, 1)]
    assert len(bundle.proposals) == 18  # an input is proposed for the frames between as well
    for o in bundle.observations:
        if o.frame % 4:
            assert o == VideoObservationFrame(o.frame, o.seat, visible=False)
        else:
            left = o.seat == 0
            assert o.visible and (o.x, o.y) == pytest.approx((o.frame, 0.0) if left else (-o.frame, 25.0), abs=0.02)
            assert (o.damage_pct, o.stocks) == ((o.frame, 3) if left else (0.0, 2))
            assert (o.coarse_state, o.state_confidence) == (("airborne", 0.9) if left else ("grounded", 0.6))


def test_every_frame_of_60_per_second_is_used_and_other_frame_counts_are_converted():
    path = [(-40.0 + f, 2.0 * f) for f in range(10)]
    bundle = mb.bundle_from_observations([r for f, p in enumerate(path) for r in watched(f, p, None)], ledge_x=LEDGE_X)
    left, right = bundle.observations[::2], bundle.observations[1::2]
    assert all(o.visible for o in left) and not any(o.visible for o in right)
    assert np.array([(o.x, o.y) for o in left]) == pytest.approx(np.array(path), abs=0.02)
    half = mb.bundle_from_observations([r for f in range(5) for r in watched(f, path[2 * f], None)], ledge_x=LEDGE_X, video_fps=30.0)
    assert [o.frame for o in half.observations if o.visible] == [0, 2, 4, 6, 8]
    assert [o for o in half.observations if o.visible] == [o for o in left if o.frame % 2 == 0]
    with pytest.raises(ValueError, match="two rows"):  # two pictures cannot both be the same engine frame
        mb.bundle_from_observations([r for f in range(4) for r in watched(f, path[f], None)], video_fps=240.0)


def test_the_tag_is_above_the_feet_and_a_tilted_deck_is_level():
    at = {}
    for tag in (0.0, TAG, 20.0):
        rows = watched(0, (0.0, 30.0), (95.0, -20.0), turn=0.2)
        at[tag] = mb.bundle_from_observations(rows, ledge_x=LEDGE_X, tag_height_world=tag).observations
    assert [(o.x, o.y) for o in at[TAG]] == [pytest.approx((0.0, 30.0), abs=0.02), pytest.approx((95.0, -20.0), abs=0.02)]
    for a, b, c in zip(at[0.0], at[TAG], at[20.0]):
        assert (a.y - b.y, b.y - c.y) == pytest.approx((16.0, 4.0)) and a.x == b.x == c.x
    assert mb.bundle_from_observations(watched(0, (0.0, 30.0), None), ledge_x=LEDGE_X).observations[0].y == pytest.approx(30.0, abs=0.02)


def test_what_the_readers_did_not_know_stays_unknown():
    def first(rows, **more):
        return mb.bundle_from_observations(rows, proposed([0]), ledge_x=LEDGE_X, **more).observations[0]

    here = (10.0, 0.0)
    assert first(watched(0, None, here)) == VideoObservationFrame(0, 0, visible=False)  # a proposal alone is no sighting
    assert first(watched(0, None, here, damage=(42, 0))) == VideoObservationFrame(0, 0, damage_pct=42.0)
    for rows in (watched(0, "off", here, stocks=(2, 3)), watched(0, here, here, stage=False, stocks=(2, 3)), watched(0, here, here, sure=0.1, stocks=(2, 3))):
        assert first(rows) == VideoObservationFrame(0, 0, stocks=2)
    assert first(watched(0, here, here, sure=0.1), min_stage_confidence=0.0).x == pytest.approx(10.0, abs=0.02)
    assert first(watched(0, here, here, damage=(5, 5), duplicate=True)) == VideoObservationFrame(0, 0, visible=False)
    rows = watched(0, here, here)
    weak, contradicted = ([replace(r, status=s) for r in rows] for s in ("weak", "contradicts"))
    assert first(weak).visible and not first(contradicted).visible
    with pytest.raises(ValueError, match="two rows of fighter_pos for the left side in frame 0"):
        first([*rows, *rows])
    with pytest.raises(ValueError, match="nothing was observed"):
        mb.bundle_from_observations([])
    with pytest.raises(ValueError, match="video_fps"):
        mb.bundle_from_observations(rows, video_fps=0.0)


def test_a_bundle_of_readings_can_be_cut_and_survives_json(tmp_path):
    rows = [r for f in range(0, 40, 4) for r in watched(f, (f, 0.0), None, damage=(7, None))]
    start = {0: Placement(9.0, damage=7.0, facing=1.0)}
    bundle = mb.bundle_from_observations(rows, proposed(range(40)), ledge_x=LEDGE_X, first_frame=10, last_frame=21, start=start)
    assert [o.frame for o in bundle.observations if o.visible] == [12, 16, 20]
    assert [p.frame for p in bundle.proposals] == list(range(10, 22)) and len(bundle.observations) == 24
    bundle.write(tmp_path / "bundle.jsonl")
    assert Bundle.read(tmp_path / "bundle.jsonl") == bundle
    empty = mb.bundle_from_observations([], first_frame=1, last_frame=3)
    assert len(empty.observations) == 6 and not any(o.visible for o in empty.observations)


@pytest.mark.parametrize("sides", [("left", "right"), SWAPPED])
def test_readings_of_either_side_close_the_loop(sides):
    """A jump that was not proposed is found from pictures at 30 per second, whichever port is on the left of the HUD."""
    config = MgptBackendConfig(side_of_port=sides, ledge_x=LEDGE_X)
    still, b = SimAction(), engine(config)
    b.place_fighters({0: Placement(-40.0), 1: Placement(40.0)})
    move = [SimAction("right")] * 20 + [SimAction("right", ("jump",))] * 4 + [SimAction("right")] * 26
    real = [b.step((a, still)).fighters for a in move]
    assert max(f[0].y for f in real) > 10
    rows = [r for i, f in enumerate(real, 1) if i % 2 == 0 for r in watched(i, f[0][:2], f[1][:2], damage=(0, 0), stocks=(3, 3))]
    proposals = guess([SimAction("right")] * 50, 1, accuracy=1.0)
    start = {0: Placement(-40.0), 1: Placement(40.0)}
    bundle = mb.bundle_from_observations(rows, proposals, ledge_x=LEDGE_X, first_frame=1, start=start)
    report = mb.run_closed_loop_on_bundle(bundle, engine(config))
    left = report["open_loop_to_closed_loop"]["0"]
    assert left["compared_frames"]["closed_loop"] == 25
    assert left["position_mae"]["open_loop"] > 3 > 1.5 > left["position_mae"]["closed_loop"]
    assert any("jump" in i["buttons"] for i in report["reconstruction"]["reconstructed_inputs"] if i["seat"] == 0)
    assert report["open_loop_to_closed_loop"]["1"]["position_mae"]["closed_loop"] < 0.1


# ---------------------------------------------------------- the tracker's error at the start


def places(bundle: Bundle, seat: int = 0) -> dict[int, tuple[float, float]]:
    return {o.frame: (o.x, o.y) for o in bundle.observations if o.seat == seat and o.x is not None}


def test_a_constant_offset_is_taken_off_from_the_start_alone():
    path = {f: (-30.0 + f, 0.5 * f) for f in range(1, 21, 2)}
    off = {f: (x - 7.0, y + 3.0) for f, (x, y) in path.items()}
    rows = [r for f, p in off.items() for r in watched(f, p, (50.0, 0.0), damage=(7, 8))]
    raw = mb.bundle_from_observations(rows, ledge_x=LEDGE_X)
    fixed = mb.bundle_from_observations(rows, ledge_x=LEDGE_X, initial_world_pos={"left": path[1]})
    assert fixed.offsets == {0: pytest.approx((-7.0, 3.0), abs=0.05)} and raw.offsets == {}
    assert np.array(list(places(fixed).values())) == pytest.approx(np.array(list(path.values())), abs=0.05)
    assert places(fixed, 1) == places(raw, 1)  # nobody said where he stood
    assert [replace(o, x=None, y=None) for o in fixed.observations] == [replace(o, x=None, y=None) for o in raw.observations]
    both = mb.bundle_from_observations(rows, ledge_x=LEDGE_X, initial_world_pos={"left": path[1], "right": (52.0, 0.0)})
    assert both.offsets[0] == fixed.offsets[0] and both.offsets[1] == pytest.approx((-2.0, 0.0), abs=0.05)


def test_nothing_after_the_first_sighting_changes_the_offset():
    start = {"left": (0.0, 0.0)}
    calm = [watched(f, (4.0, 1.0), None) for f in range(20)]
    wild = [calm[0], *(watched(f, (70.0 - 7 * f, 30.0), None) for f in range(1, 20))]
    a, b = (mb.bundle_from_observations([r for rows in film for r in rows], ledge_x=LEDGE_X, initial_world_pos=start) for film in (calm, wild))
    assert a.offsets == b.offsets == {0: pytest.approx((4.0, 1.0), abs=0.05)}


def test_an_outlier_at_the_start_moves_nothing():
    def offsets(*xs, **more):
        rows = [r for f, x in enumerate(xs) for r in watched(f, None if x is None else (x, 0.0), None)]
        bundle = mb.bundle_from_observations(rows, ledge_x=LEDGE_X, initial_world_pos={"left": (0.0, 0.0)}, **more)
        if not bundle.offsets:
            assert bundle == mb.bundle_from_observations(rows, ledge_x=LEDGE_X)
        return bundle.offsets.get(0)

    assert offsets(60.0, 5.0, 5.0) == pytest.approx((5.0, 0.0), abs=0.05)  # passed over, not cut down to 12
    assert offsets(*[60.0] * 9) is None
    assert offsets(13.0) is None and offsets(11.5) is not None and offsets(13.0, max_initial_shift=20.0) is not None
    assert offsets(None, None, None, None, 6.0) is not None and offsets(None, None, None, None, None, 6.0) is None  # too late to be his start


def test_the_offset_is_told_and_taken_off_only_once(tmp_path):
    rows = watched(0, (3.0, 0.0), None)
    bundle = mb.bundle_from_observations(rows, ledge_x=LEDGE_X, initial_world_pos={"left": (0.0, 0.0)})
    bundle.write(tmp_path / "b.jsonl")
    assert Bundle.read(tmp_path / "b.jsonl") == bundle and bundle.offsets
    with pytest.raises(ValueError, match="before"):
        mb.calibrate_initial_offset(bundle, {0: (0.0, 0.0)})
    with pytest.raises(ValueError, match="world"):
        mb.calibrate_initial_offset(Bundle([], [], "stage_relative"), {})
    with pytest.raises(ValueError, match="max_shift"):
        mb.calibrate_initial_offset(Bundle([], []), {}, max_shift=-1)
    with pytest.raises(ValueError, match="initial_world_pos"):
        mb.bundle_from_observations(rows, initial_world_pos={"top": (0.0, 0.0)})


def test_the_loop_closes_on_a_tracker_that_is_six_units_off():
    config = MgptBackendConfig(seats=(0,), ledge_x=LEDGE_X)
    b = engine(config)
    b.place_fighters({0: Placement(-40.0)})
    move = [SimAction()] * 10 + [SimAction("right")] * 30
    real = [b.step((a,)).fighters[0] for a in move]
    rows = [r for i, f in enumerate(real, 1) if i % 2 for r in watched(i, (f.x - 6.0, f.y), None, damage=(0, None))]
    reports = [
        mb.run_closed_loop_on_bundle(
            mb.bundle_from_observations(
                rows, guess(move, 3, accuracy=1.0), ledge_x=LEDGE_X, first_frame=1, start={0: Placement(-40.0)}, initial_world_pos=known
            ),
            engine(config), verifier=VerifierConfig.analog(),
        )
        for known in (None, {"left": (-40.0, 0.0)})
    ]  # fmt: skip
    inputs = [[SimAction(i["stick"], tuple(i["buttons"]), i["tilt"]) for i in r["reconstruction"]["reconstructed_inputs"]] for r in reports]
    errors = []
    for actions in inputs:
        again = engine(config)
        again.place_fighters({0: Placement(-40.0)})
        errors.append(np.mean([abs(again.step((a,)).fighters[0].x - f.x) for a, f in zip(actions, real)]))
    assert errors[1] < 1.5 < 3 < errors[0] and reports[1]["fully_verified"] and not reports[0]["fully_verified"]


def test_the_command_line(tmp_path, mgpt_py, capsys):
    bundle, _ = filmed(SWAPPED)
    idm.write_proposals(tmp_path / "proposals.jsonl", bundle.proposals)
    replace(bundle, proposals=[]).write(tmp_path / "seen.jsonl")
    files = [str(tmp_path / n) for n in ("proposals.jsonl", "seen.jsonl")]
    args = ["--fighters", "marth", "robot", "--port0-side", "right", "--start-path", "secret/start", "--max-sim-steps", "4000"]
    assert mb.main([*files, "--out", str(tmp_path / "out.json"), *args]) == 0
    text = (tmp_path / "out.json").read_text()
    report = json.loads(text)
    assert report["format"] == mb.FORMAT and report["sim_steps"] <= 4000 and "secret" not in text
    assert report["engine"]["side_of_port"] == ["right", "left"] and "unresolved_rate" in capsys.readouterr().out
    assert mb.main([*files, "--out", str(tmp_path / "analog.json"), *args, "--analog"]) == 0
    assert json.loads((tmp_path / "analog.json").read_text())["reconstruction"]["retry_log"] != report["reconstruction"]["retry_log"]


# ------------------------------------------------ common-mode stage-snap jump & teleport guard


def test_common_mode_stage_snap_sustained_and_brief_glitch():
    # Frames 0..18 normal, 20..58 both seats jump +125 together (sustained stage loss) while moving smoothly.
    rows = []
    for f in range(0, 60, 2):
        shift = 125.0 if f >= 20 else 0.0
        p0 = (-20.0 + 0.5 * f + shift, 0.0)
        p1 = (15.0 + 0.3 * f + shift, 0.0)
        rows += watched(f, p0, p1, damage=(10, 20), stocks=(3, 3))

    # Default is bit-for-bit off (backward compatible).
    raw = mb.bundle_from_observations(rows, ledge_x=LEDGE_X)
    assert len(places(raw, 0)) == 30 and len(places(raw, 1)) == 30

    # Opt-in guard rejects all frames from 20 onward while keeping HUD damage/stocks intact.
    guarded = mb.bundle_from_observations(rows, ledge_x=LEDGE_X, reject_stage_jumps=True)
    assert sorted(places(guarded, 0)) == list(range(0, 20, 2))
    assert sorted(places(guarded, 1)) == list(range(0, 20, 2))
    masked_20 = [o for o in guarded.observations if o.frame == 20 and o.seat == 0][0]
    assert masked_20.x is None and masked_20.y is None and masked_20.damage_pct == 10.0 and masked_20.stocks == 3 and masked_20.visible

    # Brief glitch (frames 20..26 shifted +125, then snaps back at frame 28): only 20..26 are masked.
    brief_rows = []
    for f in range(0, 60, 2):
        shift = 125.0 if 20 <= f <= 26 else 0.0
        brief_rows += watched(f, (-20.0 + 0.4 * f + shift, 0.0), (15.0 + 0.2 * f + shift, 0.0))
    brief = mb.bundle_from_observations(brief_rows, ledge_x=LEDGE_X, reject_stage_jumps=True)
    assert sorted(places(brief, 0)) == [f for f in range(0, 60, 2) if not (20 <= f <= 26)]
    assert sorted(places(brief, 1)) == [f for f in range(0, 60, 2) if not (20 <= f <= 26)]

    # Sustained gradual drift (-8 -> +1 -> -9 over 120 frames) is NOT rejected.
    drift_rows = []
    for f in range(0, 120, 2):
        drift = -8.0 + 9.0 * math.sin(math.pi * f / 120.0)
        drift_rows += watched(f, (-10.0 + drift, 0.0), (20.0 + drift, 0.0))
    drifted = mb.bundle_from_observations(drift_rows, ledge_x=LEDGE_X, reject_stage_jumps=True)
    assert len(places(drifted, 0)) == 60 and len(places(drifted, 1)) == 60


def test_single_seat_unphysical_teleport_vs_genuine_knockback_and_ko():
    # Genuine heavy knockback on seat 0 (24 units in 2 frames while seat 1 stands still): accepted.
    kb_rows = []
    for f in range(0, 20, 2):
        x0 = -10.0 if f < 10 else -10.0 + 12.0 * (f - 8)  # 24 units per 2 frames, clamped inside stage
        x0 = min(x0, 70.0)
        kb_rows += watched(f, (x0, 0.0), (30.0, 0.0))
    kb = mb.bundle_from_observations(kb_rows, ledge_x=LEDGE_X, reject_stage_jumps=True)
    assert len(places(kb, 0)) == 10 and len(places(kb, 1)) == 10

    # Single-seat unphysical teleport (+110 units in 2 frames, no stock lost): only seat 0 masked, then resumes on return.
    tp_rows = []
    for f in range(0, 30, 2):
        x0 = -40.0 + (110.0 if 10 <= f <= 16 else 0.0)
        tp_rows += watched(f, (x0, 0.0), (30.0, 0.0), stocks=(3, 3))
    tp = mb.bundle_from_observations(tp_rows, ledge_x=LEDGE_X, reject_stage_jumps=True)
    assert sorted(places(tp, 0)) == [f for f in range(0, 30, 2) if not (10 <= f <= 16)]
    assert len(places(tp, 1)) == 15  # opponent unaffected

    # Genuine KO + respawn: stock drops from 3 to 2 while offscreen, then reappears across stage -> accepted.
    ko_rows = []
    for f in range(0, 20, 2):
        if f < 8:
            ko_rows += watched(f, (130.0, 20.0), (-20.0, 0.0), stocks=(3, 3))
        elif f < 12:
            ko_rows += watched(f, "off", (-20.0, 0.0), stocks=(2, 3))
        else:
            ko_rows += watched(f, (0.0, 30.0), (-20.0, 0.0), stocks=(2, 3))
    ko = mb.bundle_from_observations(ko_rows, ledge_x=LEDGE_X, reject_stage_jumps=True)
    assert 12 in places(ko, 0) and places(ko, 0)[12] == pytest.approx((0.0, 30.0), abs=0.05)


def test_frame_zero_corrupted_observation_and_strict_causality():
    # Case 1: With initial_world_pos, bad frame 0 (+125) is masked immediately on frame 0 and frames 2+ are accepted.
    rows = []
    for f in range(0, 20, 2):
        shift = 125.0 if f == 0 else 0.0
        rows += watched(f, (-10.0 + shift, 0.0), (20.0 + shift, 0.0))
    anchored = mb.bundle_from_observations(
        rows, ledge_x=LEDGE_X, initial_world_pos={"left": (-10.0, 0.0)}, reject_stage_jumps=True
    )
    assert 0 not in places(anchored, 0) and 0 not in places(anchored, 1)
    assert sorted(places(anchored, 0)) == list(range(2, 20, 2))
    assert sorted(places(anchored, 1)) == list(range(2, 20, 2))

    # Case 2: Purely video-only (no initial_world_pos), bad frame 0 (+125) is superseded once 3 consistent frames arrive.
    video_only = mb.bundle_from_observations(rows, ledge_x=LEDGE_X, reject_stage_jumps=True)
    assert sorted(places(video_only, 0))[1:] == list(range(6, 20, 2))
    assert sorted(places(video_only, 1))[1:] == list(range(6, 20, 2))

    # Case 3: Wildly off-stage coordinates at frame 0 are rejected immediately even without initial_world_pos.
    oob_rows = watched(0, (260.0, 0.0), (290.0, 0.0)) + [r for f in range(2, 10, 2) for r in watched(f, (0.0, 0.0), (20.0, 0.0))]
    oob = mb.bundle_from_observations(oob_rows, ledge_x=LEDGE_X, reject_stage_jumps=True)
    assert 0 not in places(oob, 0) and sorted(places(oob, 0)) == [2, 4, 6, 8]

    # Case 4: Strict causality — altering observations after frame 10 never changes frames <= 10.
    base_rows = [r for f in range(0, 30, 2) for r in watched(f, (-10.0 + 0.5 * f, 0.0), (20.0 + 0.5 * f, 0.0))]
    future_bad = [
        r for f in range(0, 30, 2)
        for r in watched(f, (-10.0 + 0.5 * f + (125.0 if f > 10 else 0.0), 0.0), (20.0 + 0.5 * f + (125.0 if f > 10 else 0.0), 0.0))
    ]
    a = mb.bundle_from_observations(base_rows, ledge_x=LEDGE_X, reject_stage_jumps=True)
    b = mb.bundle_from_observations(future_bad, ledge_x=LEDGE_X, reject_stage_jumps=True)
    assert [o for o in a.observations if o.frame <= 10] == [o for o in b.observations if o.frame <= 10]
    assert not any(f > 10 for f in places(b, 0))

    # Validation checks.
    with pytest.raises(ValueError, match="world"):
        mb.filter_stage_jumps(Bundle([], [], "stage_relative"))
    with pytest.raises(ValueError, match="non-negative"):
        mb.StageJumpGuard(common_base=-1.0)


# ----------------------------------------- pure-Python/NumPy import & held_inputs preservation


def test_mgpt_backend_imports_without_cv2_and_status_constants_match():
    from smash_vl.eval import paired_ingest
    from smash_vl.m3 import eval_m3

    assert mb.DAMAGE_STATUS == paired_ingest.DAMAGE_STATUS
    assert mb.STANDBY == paired_ingest.STANDBY
    assert mb.DEAD_STATUS == eval_m3.DEAD_STATUS

    code = """
import sys
sys.modules["cv2"] = None
import smash_vl.m3.mgpt_backend as mb
from smash_vl.m3.closed_loop_verifier import VerifierConfig
cfg = VerifierConfig.analog_guided()
assert cfg.tolerance.damage_integer_floor is True
assert cfg.cross_seat_proximity == 25.0
assert mb.DEAD_STATUS == 0xB5 and mb.STANDBY == 0x1D6
print("cv2-free-ok")
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env={"PYTHONPATH": ":".join(sys.path)})
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == "cv2-free-ok\n"


def test_tolerance_conversion_preserves_damage_integer_floor():
    world = idm.Tolerance(damage_integer_floor=True)
    rel = MgptBackendConfig(coord_mode="stage_relative", ledge_x=80.0).tolerance(world)
    assert rel.damage_integer_floor is True and rel.damage == world.damage


@pytest.mark.parametrize("sides", [("left", "right"), SWAPPED])
def test_place_fighters_held_inputs_preserves_edge_trigger_memory_and_start_state(sides):
    jump_word = mb.pack_discrete_action(SimAction(buttons=("jump",)))
    attack_word = mb.pack_discrete_action(SimAction(buttons=("attack",)))
    config = MgptBackendConfig(side_of_port=sides, ledge_x=80.0)
    places = {0: Placement(-2.0, 0.0, damage=42.5, facing=1.0, stocks=2), 1: Placement(2.0, 0.0, damage=17.25, facing=-1.0, stocks=3)}

    # Without held_inputs: holding jump on frame 0 fires a spurious jump (edge trigger from empty prev_pad).
    b_unseeded = engine(config)
    b_unseeded.place_fighters(places)
    unseeded_frames = [b_unseeded.step((SimAction(buttons=("jump",)), SimAction(buttons=("attack",)))) for _ in range(6)]
    assert any(f.fighters[0].state == "airborne" and f.fighters[0].y > 0 for f in unseeded_frames)
    assert b_unseeded._env.arena.fighters[config.port_of(1)].swing > 0

    # With held_inputs: fighters are parked far apart for 1 seed step, then placed at exact start positions/damage.
    b_seeded = engine(config)
    frame0 = b_seeded.place_fighters(places, held_inputs={0: jump_word, 1: attack_word})
    f0, f1 = frame0.fighters
    assert (f0.x, f0.y, f0.damage, f0.stocks, f0.state) == (-2.0, 0.0, 42.5, 2, "grounded")
    assert (f1.x, f1.y, f1.damage, f1.stocks, f1.state) == (2.0, 0.0, 17.25, 3, "grounded")

    # Snapshot + restore preserves seeded prev_pad edge-trigger memory.
    snap = b_seeded.snapshot()
    seeded_frames = [b_seeded.step((SimAction(buttons=("jump",)), SimAction(buttons=("attack",)))) for _ in range(6)]
    assert all(f.fighters[0].state == "grounded" and f.fighters[0].y == 0.0 for f in seeded_frames)
    assert all(f.fighters[0].damage == 42.5 and f.fighters[1].damage == 17.25 for f in seeded_frames)
    assert b_seeded._env.arena.fighters[config.port_of(1)].swing == 0

    # Releasing jump for 1 frame and pressing again triggers a genuine jump.
    b_seeded.restore(snap)
    b_seeded.step((SimAction(), SimAction()))
    after_repress = [b_seeded.step((SimAction(buttons=("jump",)), SimAction())) for _ in range(6)]
    assert any(f.fighters[0].state == "airborne" and f.fighters[0].y > 0 for f in after_repress)

    # Partial placement with held_inputs restores the unplaced seat to its pre-seeding position/damage.
    b_partial = engine(config)
    b_partial.place_fighters({0: Placement(-10.0, 0.0, damage=11.0), 1: Placement(15.0, 0.0, damage=22.0)})
    partial_frame = b_partial.place_fighters({0: Placement(-5.0, 0.0, damage=33.0)}, held_inputs={0: jump_word})
    assert (partial_frame.fighters[0].x, partial_frame.fighters[0].damage) == (-5.0, 33.0)
    assert (partial_frame.fighters[1].x, partial_frame.fighters[1].damage) == (15.0, 22.0)

    with pytest.raises(ValueError, match="seats must be 0 or 1"):
        b_seeded.place_fighters(places, held_inputs={2: jump_word})
