"""`MgptMatchEnvBackend` against a stand-in for `mgpt_py`, so that no engine is needed.

`FakeMatchEnv` keeps what makes the real one tricky: words of 8 bytes, tuples in `info`, and a scorekeeper
that `take_state` does not copy. Its physics are those of `Arena`.
"""

from __future__ import annotations

import gc
import itertools
import json
import subprocess
import sys
import types
from dataclasses import replace

import numpy as np
import pytest

import smash_vl.m3.inverse_dynamics as idm
import smash_vl.m3.mgpt_backend as mb
from smash_vl.m3.closed_loop_verifier import BackendError, ClosedLoopReconstructor, SimAction, VideoObservationFrame
from smash_vl.m3.mgpt_backend import Bundle, MgptBackendConfig, MgptMatchEnvBackend, Placement
from smash_vl.readers.tracking import StageGeometry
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
        self.arena.fighters[port] = Fighter(x, y, facing=int(facing), damage=damage)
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
