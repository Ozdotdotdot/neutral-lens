"""The closed loop against a small platform fighter: noisy proposals, blind video, budgets, and honesty.

`Arena` is made up. It has the parts that make inputs matter later (jump squats, held shields, air
drift, ledges, hits), and none of the numbers of a real game.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass, replace

import numpy as np
import pytest

import smash_vl.m3.closed_loop_verifier as clv
import smash_vl.m3.inverse_dynamics as idm
from smash_vl.m3.closed_loop_verifier import (
    CallbackBackend,
    ClosedLoopReconstructor,
    FighterFrame,
    ReconstructionResult,
    SimAction,
    SimFrame,
    VerifierConfig,
    VideoObservationFrame,
)

# ------------------------------------------------------------------------- the simulator

LEDGE_X, LEDGE_Y = 80.0, -8.0
BLAST_X, BLAST_Y = 170.0, -70.0
RUN, RUN_GAIN, FRICTION = 1.8, 0.25, 0.15
DRIFT, DRIFT_GAIN = 1.3, 0.08
GRAVITY, FALL, JUMP, AIR_JUMP = 0.11, 1.9, 2.9, 2.7
SQUAT, SWING, HIT_AT, REACH = 3, 22, 5, 14.0


@dataclass(slots=True)
class Fighter:
    x: float
    y: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    facing: int = 1
    air: bool = False
    jumps: int = 1
    squat: int = 0
    swing: int = 0  # frames left of an attack
    stun: int = 0
    ledge: int = 0  # frames on the ledge
    no_ledge: int = 0
    guard: bool = False
    gone: int = 0
    damage: float = 0.0
    stocks: int = 3
    held: tuple[str, ...] = ()

    @property
    def state(self) -> str:
        if self.gone:
            return "dead_or_standby"
        if self.stun:
            return "hitstun"
        if self.ledge:
            return "ledge_hang"
        if self.guard:
            return "shielding"
        return "airborne" if self.air else "grounded"


FIELDS = tuple(Fighter.__slots__)


class Arena:
    """One deck with two ledges, for one fighter or two. `steps` counts every frame ever played."""

    def __init__(self, *places: float) -> None:
        self.fighters = [Fighter(x, facing=1 if x <= 0 else -1) for x in places or (0.0,)]
        self.steps = 0

    def snapshot(self):
        return tuple(tuple(getattr(f, k) for k in FIELDS) for f in self.fighters)

    def restore(self, state) -> None:
        self.fighters = [Fighter(*row) for row in state]

    def step(self, action) -> SimFrame:
        self.steps += 1
        for f, a in zip(self.fighters, action, strict=True):
            self.move(f, a)
        if len(self.fighters) == 2:
            a, b = self.fighters
            hits = [self.hits(a, b), self.hits(b, a)]  # both are judged before either is thrown
            for hit, by, to in zip(hits, (a, b), (b, a)):
                if hit:
                    to.damage = round(to.damage + 9.0, 1)
                    to.stun, to.swing, to.squat, to.ledge, to.air = 14 + int(to.damage / 10), 0, 0, 0, True
                    to.vx, to.vy = by.facing * (1.0 + to.damage / 60), 1.6 + to.damage / 90
        return SimFrame(tuple(FighterFrame(f.x, f.y, f.state, f.damage, f.stocks) for f in self.fighters))

    @staticmethod
    def hits(by: Fighter, to: Fighter) -> bool:
        ahead = (to.x - by.x) * by.facing
        return by.swing == SWING - HIT_AT and -4 < ahead < REACH and abs(to.y - by.y) < 10 and not (to.guard or to.gone or to.stun)

    @staticmethod
    def move(f: Fighter, action: SimAction) -> None:
        sx, sy = action.stick_xy
        new = [b for b in action.buttons if b not in f.held]
        f.held = action.buttons
        f.no_ledge = max(0, f.no_ledge - 1)
        if f.gone:
            f.gone -= 1
            if not f.gone:
                f.x, f.y, f.vx, f.vy, f.air, f.jumps, f.damage = 0.0, 30.0, 0.0, 0.0, True, 1, 0.0
            return
        if f.ledge:
            f.ledge += 1
            if f.ledge > 8 and ("jump" in new or sy > 0.5):
                f.ledge, f.no_ledge, f.vy = 0, 30, AIR_JUMP
            elif f.ledge > 8 and sx * f.x < 0:  # towards the stage: climb up
                f.ledge, f.air, f.x, f.y = 0, False, math.copysign(LEDGE_X - 6, f.x), 0.0
            elif f.ledge > 8 and sy < -0.5:
                f.ledge, f.no_ledge = 0, 30
            return
        busy = f.stun > 0 or f.swing > 0
        f.stun, f.swing = max(0, f.stun - 1), max(0, f.swing - 1)
        if not f.air:
            f.guard = "shield" in action.buttons and not busy and not f.squat
            if f.squat:
                f.squat -= 1
                if not f.squat:
                    f.air, f.jumps, f.vy = True, 1, JUMP
            elif not busy:
                if "jump" in new:
                    f.squat, f.guard = SQUAT, False
                elif "attack" in new and not f.guard:
                    f.swing, busy = SWING, True
            if sx and not (busy or f.guard or f.squat or f.air):
                f.facing = 1 if sx > 0 else -1
                f.vx = min(max(f.vx + RUN_GAIN * sx, -RUN), RUN)
            elif not f.air:
                f.vx = math.copysign(max(0.0, abs(f.vx) - FRICTION), f.vx)
        else:
            f.guard = False
            if not f.stun:
                f.vx = min(max(f.vx + DRIFT_GAIN * sx, -DRIFT), DRIFT) if sx else f.vx * 0.99
                if "jump" in new and f.jumps:
                    f.jumps, f.vy = f.jumps - 1, AIR_JUMP
                elif "attack" in new and not f.swing:
                    f.swing = SWING
            f.vy = max(f.vy - GRAVITY, -FALL * (1.4 if sy < -0.5 and f.vy < 0 else 1.0))
        above = f.y >= 0
        f.x, f.y = f.x + f.vx, f.y + (f.vy if f.air else 0.0)
        if f.air and above and f.y <= 0 and abs(f.x) <= LEDGE_X:
            f.y, f.vy, f.air, f.jumps, f.stun = 0.0, 0.0, False, 1, 0
        elif not f.air and abs(f.x) > LEDGE_X:
            f.air, f.squat = True, 0
        elif f.air and f.vy < 0 and not f.stun and not f.no_ledge and LEDGE_X < abs(f.x) < LEDGE_X + 9 and -20 < f.y < 0:
            f.x, f.y, f.vx, f.vy, f.ledge, f.jumps, f.swing = math.copysign(LEDGE_X + 2, f.x), LEDGE_Y, 0.0, 0.0, 1, 1, 0
        if abs(f.x) > BLAST_X or f.y < BLAST_Y:
            f.stocks, f.gone, f.stun, f.swing, f.x, f.y = f.stocks - 1, 40, 0, 0, 0.0, 30.0


def play(arena: Arena, *inputs) -> list[SimFrame]:
    """Frame `f` of the match is row `f - 1`."""
    return [arena.step(joint) for joint in zip(*inputs, strict=True)]


# ------------------------------------------------------- a match, and what a video tells of it




def perform(frames: int, seed: int, *places: float) -> tuple[list[list[SimAction]], list[SimFrame]]:
    """Inputs as a person makes them: held for a while, and back to the stage in time."""
    rng, arena = np.random.default_rng([seed, 1]), Arena(*places)
    seats = range(len(arena.fighters))
    left, stick, button, press = ([0] * len(seats) for _ in range(4))
    inputs, trace = [[] for _ in seats], []
    for _ in range(frames):
        joint = []
        for i in seats:
            f = arena.fighters[i]
            if left[i] == 0:
                left[i] = int(rng.integers(8, 26))
                stick[i] = str(rng.choice(["left", "right", "neutral", "up_left", "up_right", "down"], p=[0.31, 0.31, 0.14, 0.08, 0.08, 0.08]))
                button[i] = str(rng.choice(["jump", "shield", "attack", ""], p=[0.36, 0.2, 0.22, 0.22]))
                press[i] = {"jump": 4, "shield": left[i], "attack": 3, "": 0}[button[i]]
                near = [g.x - f.x for g in arena.fighters if g is not f and abs(g.x - f.x) < 40 and abs(g.y - f.y) < 15]
                if near and rng.random() < 0.7:  # go for the other one
                    stick[i], button[i], press[i], left[i] = "right" if near[0] > 0 else "left", "attack", 3, 12
            if abs(f.x) > 62:
                stick[i] = "left" if f.x > 0 else "right"
            joint.append(SimAction(stick[i], (button[i],) if press[i] > 0 else ()))
            left[i], press[i] = left[i] - 1, press[i] - 1
        for i in seats:
            inputs[i].append(joint[i])
        trace.append(arena.step(tuple(joint)))
    return inputs, trace


def blind_frames(frames: int, share: float, rng: np.random.Generator) -> np.ndarray:
    """A tracker is lost for a while, not for single frames: gaps of 6 frames on average."""
    out, leave = np.zeros(frames, bool), 1 / 6
    while abs(out.mean() - share) > 0.03:
        lost = False
        for i in range(frames):
            lost = rng.random() < (1 - leave if lost else leave * share / (1 - share))
            out[i] = lost
    return out


def guess(actions, seed: int, *, seat: int = 0, blind=None, accuracy: float = 0.5) -> list[idm.ActionProposal]:
    """Proposals about as good as the pilot: the first stick is right in half of the frames.

    The errors last for some frames, as neighbouring pictures look alike. Most jump and attack
    presses are missed, and half of the shields. The right answer keeps some probability.
    """
    rng = np.random.default_rng([seed, 2, seat])
    rows, wrong, other, faint, left = [], False, 0, {}, 0
    for i, a in enumerate(actions):
        truth = idm.STICK_9.index(a.stick)
        if left == 0:
            left = int(rng.integers(2, 8))
            wrong, other = rng.random() > accuracy, int(rng.integers(1, 9))
            faint = {b: rng.random() < miss for b, miss in (("jump", 0.8), ("attack", 0.8), ("special", 0.8), ("shield", 0.5), ("grab", 0.8))}
        left -= 1
        if blind is not None and blind[i]:
            continue
        raw = np.zeros((1, idm.OUTPUTS))
        out = idm.split_outputs(raw)
        weight = rng.uniform(0.2, 1.0, 9)
        weight[truth] = 3.0 if wrong else 6.0
        if wrong:
            weight[(truth + other) % 9] = 5.0
        out["stick_9"][:] = np.log(weight)
        for j, b in enumerate(idm.BUTTONS):
            p = (rng.uniform(0.1, 0.4) if faint[b] else rng.uniform(0.55, 0.9)) if b in a.buttons else rng.beta(1, 14)
            out["buttons"][0, j] = math.log(p / (1 - p))
        rows.append(idm.propose(raw, {"frame": [i + 1], "seat": [seat], "t": [(i + 1) / 60], "match_id": ["m-1"]}, "offline_vod")[0])
    return rows


def film(trace, seed: int, *, seat: int = 0, blind=None, noise=(0.7, 1.0)) -> list[VideoObservationFrame]:
    """What the readers saw. A blind frame keeps the tracker's last guess, marked as not visible."""
    rng = np.random.default_rng([seed, 3, seat])
    rows = []
    for i, frame in enumerate(trace):
        f = frame.fighters[seat]
        if blind is not None and blind[i]:
            last = rows[-1] if rows else VideoObservationFrame(0, seat, 0.0, 0.0)
            rows.append(replace(last, frame=i + 1, visible=False))
            continue
        x, y = (float(v) for v in rng.normal((f.x, f.y), noise))
        rows.append(VideoObservationFrame(i + 1, seat, x, y, f.state, f.damage, f.stocks))
    return rows


def truth(trace, seat: int = 0) -> list[VideoObservationFrame]:
    return film(trace, 0, seat=seat, noise=(0, 0))


def replayed(result: ReconstructionResult, arena: Arena) -> list[SimFrame]:
    """The inputs of a result in an engine of its own."""
    by = {(i.frame, i.seat): SimAction(i.stick, i.buttons) for i in result.reconstructed_inputs}
    return [arena.step(tuple(by[f, s] for s in result.seats)) for f in range(result.first_frame, result.last_frame + 1)]


def scored(trace, real, seat: int = 0) -> clv.TrajectoryMetrics:
    """Against the real match in every frame, seen or not."""
    return clv.trajectory_metrics({i + 1: f.fighters[seat] for i, f in enumerate(trace)}, truth(real, seat))


def presses(actions, button: str) -> list[int]:
    """Frames in which a button goes down."""
    return [i + 1 for i, a in enumerate(actions) if button in a.buttons and (i == 0 or button not in actions[i - 1].buttons)]


def takeoffs(trace, seat: int = 0) -> list[int]:
    """Frames in which a fighter is thrown upwards by its own jump, from the deck or in the air."""
    y = [f.fighters[seat].y for f in trace]
    calm = [f.fighters[seat].state == "airborne" for f in trace]
    return [i + 1 for i in range(2, len(y)) if calm[i] and (y[i] - y[i - 1]) - (y[i - 1] - y[i - 2]) > 1.0]


def recall(real: list[int], found: list[int], slack: int = 3) -> float:
    return sum(any(abs(r - f) <= slack for f in found) for r in real) / max(1, len(real))


def shielded(trace, real, seat: int = 0) -> float:
    """Share of the real shield frames in which the replay shields too."""
    both = [(t.fighters[seat].state, r.fighters[seat].state) for t, r in zip(trace, real)]
    return float(np.mean([a == "shielding" for a, b in both if b == "shielding"]))


@dataclass
class Case:
    """A match, what the video gave, the result, and the replays of both sets of inputs."""

    places: tuple[float, ...]
    inputs: list[list[SimAction]]
    real: list[SimFrame]
    proposals: list[idm.ActionProposal]
    observations: list[VideoObservationFrame]
    first: ReconstructionResult  # without a search
    result: ReconstructionResult
    opened: list[SimFrame]
    closed: list[SimFrame]


def case(seed: int, frames: int, *places: float, blind_share: float = 0.5, config: VerifierConfig = VerifierConfig()) -> Case:
    inputs, real = perform(frames, seed, *places)
    seats, proposals, observations = tuple(range(len(places))), [], []
    for s in seats:
        blind = blind_frames(frames, blind_share, np.random.default_rng([seed, 4, s]))
        proposals += guess(inputs[s], seed, seat=s, blind=blind)
        observations += film(real, seed, seat=s, blind=blind)

    def run(c: VerifierConfig) -> ReconstructionResult:
        return ClosedLoopReconstructor(Arena(*places), c).reconstruct(proposals, observations, seats=seats)

    result = run(config)
    first = run(replace(config, max_total_sim_steps=frames))  # just enough for the first guesses
    return Case(places, inputs, real, proposals, observations, first, result, replayed(first, Arena(*places)), replayed(result, Arena(*places)))


@pytest.fixture(scope="module")
def solo() -> Case:
    return case(1, 260, 0.0)


@pytest.fixture(scope="module")
def duel() -> Case:
    return case(1, 160, -20.0, 20.0)


def steer(proposals, changes: dict[int, tuple[str, tuple[str, ...]]]) -> list[idm.ActionProposal]:
    """Other first guesses in some frames. The probabilities stay."""
    out = []
    for p in proposals:
        if p.frame in changes:
            first = idm.CandidateAction(*changes[p.frame], 0.5)
            p = replace(p, top_k_actions=[first, *p.top_k_actions[: len(p.top_k_actions) - 1]])
        out.append(p)
    return out


def sure(actions, **wrong: tuple[str, ...]) -> list[idm.ActionProposal]:
    """Right proposals but for `f<frame>=(stick, *buttons)`, where the first guess is another one."""
    proposals = []
    for i, a in enumerate(actions):
        raw = np.zeros((1, idm.OUTPUTS))
        out = idm.split_outputs(raw)
        out["stick_9"][0, idm.STICK_9.index(a.stick)] = 4
        out["buttons"][0] = [1.5 if b in a.buttons else -2.5 for b in idm.BUTTONS]
        proposals += idm.propose(raw, {"frame": [i + 1], "seat": [0], "t": [0.0], "match_id": ["m-1"]}, "offline_vod")
    return steer(proposals, {int(k[1:]): (v[0], v[1:]) for k, v in wrong.items()})


def script(*parts: tuple[int, str, tuple[str, ...]]) -> list[SimAction]:
    return [SimAction(stick, buttons) for frames, stick, buttons in parts for _ in range(frames)]


def reconstruct(proposals, observations, config: VerifierConfig = VerifierConfig(), arena: Arena | None = None, **more) -> ReconstructionResult:
    return ClosedLoopReconstructor(arena or Arena(), config).reconstruct(proposals, observations, **more)


# -------------------------------------------------------------- the benchmark, end to end


def test_the_noise_is_that_of_the_pilot(solo, duel):
    for c in (solo, duel):
        for s in range(len(c.places)):
            rows = [p for p in c.proposals if p.seat == s]
            right = np.mean([p.top_k_actions[0].stick == c.inputs[s][p.frame - 1].stick for p in rows])
            assert 0.35 < right < 0.6
            assert 0.4 < len(rows) / len(c.real) < 0.6
            assert 0.4 < np.mean([o.visible for o in c.observations if o.seat == s]) < 0.6
    guessed = {p.frame: "jump" in p.top_k_actions[0].buttons for p in solo.proposals}
    downs = presses(solo.inputs[0], "jump")
    assert sum(any(guessed.get(f + d, False) for d in range(4)) for f in downs) <= len(downs) / 2  # most jumps are missed


def test_one_fighter_is_found_again_from_half_of_the_frames(solo):
    before, after = scored(solo.opened, solo.real), scored(solo.closed, solo.real)
    # Against the real match in all frames, also those that the video did not show.
    assert before.position_mae > 25 and after.position_mae < 4
    assert after.position_mae < before.position_mae / 10 and after.position_p95 < before.position_p95 / 5
    assert before.state_accuracy < 0.6 and after.state_accuracy > 0.9
    jumps = takeoffs(solo.real)
    assert len(jumps) >= 3
    assert recall(jumps, takeoffs(solo.opened)) <= 0.5
    assert recall(jumps, takeoffs(solo.closed)) >= 0.75
    assert shielded(solo.closed, solo.real) > shielded(solo.opened, solo.real) + 0.2
    right = [np.mean([i.stick == a.stick for i, a in zip(r.reconstructed_inputs, solo.inputs[0], strict=True)]) for r in (solo.first, solo.result)]
    assert right[1] > right[0] + 0.05


def test_two_fighters_are_found_together(duel):
    before, after = ([scored(trace, duel.real, s) for s in (0, 1)] for trace in (duel.opened, duel.closed))
    assert all(a.position_mae < b.position_mae / 3 for a, b in zip(after, before))
    assert np.mean([m.position_mae for m in after]) < 5
    assert np.mean([m.state_accuracy for m in after]) > np.mean([m.state_accuracy for m in before]) + 0.15
    assert max(f.damage for f in duel.real[-1].fighters) > 0  # somebody was hit
    assert np.mean([m.damage_match for m in after]) > max(0.9, np.mean([m.damage_match for m in before]))


def test_the_audit_says_what_the_replay_says(solo, duel):
    for c in (solo, duel):
        r = c.result
        for s in r.seats:
            seen = [o for o in c.observations if o.seat == s]
            for trace, told in ((c.opened, r.open_loop_metrics), (c.closed, r.closed_loop_metrics)):
                assert clv.trajectory_metrics({i + 1: f.fighters[s] for i, f in enumerate(trace)}, seen) == told[s]
            assert r.closed_loop_metrics[s].divergent_frames < r.open_loop_metrics[s].divergent_frames / 2
            assert len(r.feedback[s].windows) == r.closed_loop_metrics[s].divergence_count
            # Every frame that differs is owned up to: unresolved, or named as a slip of the reader.
            state = {i.frame: i.provenance for i in r.reconstructed_inputs if i.seat == s}
            tol = VerifierConfig().tolerance
            for o in seen:
                f = c.closed[o.frame - 1].fighters[s]
                if o.visible and (abs(o.x - f.x) > tol.x or abs(o.y - f.y) > tol.y or o.coarse_state != f.state or o.damage_pct != f.damage):
                    assert state[o.frame] == "unresolved" or (s, o.frame) in r.outliers
        for log in r.retry_log:
            assert log.accepted == (log.stop_reason == "cleared")
            assert log.residual_after <= log.residual_before
            assert all(log.search_from <= e.start <= log.search_to and e.stop <= log.horizon_to for e in log.edits)
        used = Counter(i.provenance for i in r.reconstructed_inputs)
        assert used["verified_retry"] and used["proposal_top1"] and used["abstained_fill"]
        assert r.sim_steps <= VerifierConfig().max_total_sim_steps


# ------------------------------------------------------------------- one mistake at a time


def test_right_proposals_are_left_alone():
    inputs, real = perform(150, 7, 0.0)
    r = reconstruct(sure(inputs[0]), film(real, 7))
    assert r.fully_verified and r.retry_log == [] and r.feedback[0].reproduced
    assert {i.provenance for i in r.reconstructed_inputs} == {"proposal_top1"}
    assert [SimAction(i.stick, i.buttons) for i in r.reconstructed_inputs] == inputs[0]
    assert r.open_loop_metrics == r.closed_loop_metrics
    assert r.sim_steps == 3 * 150  # first replay, one careful pass, final replay


@pytest.mark.parametrize(
    "parts, button",
    [
        ([(20, "right", ()), (4, "right", ("jump",)), (40, "right", ())], "jump"),
        ([(20, "right", ()), (25, "neutral", ("shield",)), (20, "left", ())], "shield"),
    ],
)
def test_a_missed_press_is_put_back(parts, button):
    actions = script(*parts)
    real = play(Arena(), actions)
    down = presses(actions, button)[0]
    missed = {f"f{i + 1}": (a.stick,) for i, a in enumerate(actions) if button in a.buttons}
    r = reconstruct(sure(actions, **missed), film(real, 0))
    assert r.open_loop_metrics[0].divergent_frames > 5 and r.fully_verified
    got = [SimAction(i.stick, i.buttons) for i in r.reconstructed_inputs]
    assert any(abs(f - down) <= 1 for f in presses(got, button))
    assert scored(replayed(r, Arena()), real).position_mae < 1
    (log, *_) = r.retry_log
    assert log.accepted and log.window.first and any(button in e.press for e in log.edits)
    for i in r.reconstructed_inputs:
        guessed = SimAction(*missed.get(f"f{i.frame}", (actions[i.frame - 1].stick,)))
        assert i.provenance == ("proposal_top1" if SimAction(i.stick, i.buttons) == guessed else "verified_retry")


def test_a_hit_is_explained_by_the_other_fighter():
    actions = [script((10, "neutral", ()), (3, "neutral", ("attack",)), (40, "neutral", ())), script((53, "neutral", ()))]
    real = play(Arena(-5.0, 5.0), *actions)
    assert real[-1].fighters[1].damage == 9.0
    proposals = sure(actions[0], f11=("neutral",), f12=("neutral",), f13=("neutral",)) + [replace(p, seat=1) for p in sure(actions[1])]
    seen = film(real, 0) + film(real, 0, seat=1)
    r = reconstruct(proposals, seen, arena=Arena(-5.0, 5.0), seats=(0, 1))
    assert r.open_loop_metrics[1].damage_match < 0.5 and r.closed_loop_metrics[1].damage_match == 1 and r.fully_verified
    assert r.retry_log[0].seat == 1 and "damage" in r.retry_log[0].window.reasons
    assert {(e.seat, e.press) for e in r.retry_log[0].edits} == {(0, ("attack",))}


def test_other_stocks_are_a_difference_although_verify_knows_none():
    actions = script((40, "neutral", ()))
    seen = [VideoObservationFrame(f, stocks=3 if f < 20 else 2) for f in range(1, 41)]
    r = reconstruct(sure(actions), seen, VerifierConfig(max_sim_steps_per_window=300))
    assert r.closed_loop_metrics[0].stock_match == 19 / 40 and not r.fully_verified
    assert r.retry_log[0].window.reasons == ("stocks",) and r.retry_log[0].window.start_frame == 20


# ------------------------------------------------------------------------------ blindness


def test_what_was_not_seen_starts_no_search():
    inputs, _ = perform(120, 3, 0.0)
    wild = [
        VideoObservationFrame(f, x=900.0, y=-900.0, coarse_state="hitstun", damage_pct=300.0, stocks=0, visible=False)
        if f % 2
        else VideoObservationFrame(f, x=math.nan if f % 4 else None)
        for f in range(1, 121)
    ]
    r = reconstruct(guess(inputs[0], 3), wild)
    assert r.retry_log == [] and r.outliers == [] and r.closed_loop_metrics[0].compared_frames == 0
    assert r.closed_loop_metrics[0].position_mae is None and r.closed_loop_metrics[0].divergent_frames == 0
    assert not r.fully_verified and not r.feedback[0].reproduced  # nor is it any proof
    assert not any(i.observed or i.provenance == "verified_retry" for i in r.reconstructed_inputs)
    # The same rows, trusted: now each of them is a difference.
    r = reconstruct(guess(inputs[0], 3), wild, VerifierConfig(abstention_safe=False, max_total_sim_steps=2000))
    assert r.closed_loop_metrics[0].divergent_frames == 60 and r.unresolved


def test_stale_places_of_a_blind_tracker_are_harmless():
    inputs, real = perform(200, 5, 0.0)
    blind = blind_frames(200, 0.5, np.random.default_rng(5))
    seen = film(real, 5, blind=blind)
    assert reconstruct(sure(inputs[0]), seen).retry_log == []
    trusting = VerifierConfig(abstention_safe=False, max_total_sim_steps=3000)
    assert reconstruct(sure(inputs[0]), seen, trusting).retry_log != []


def test_a_blind_gap_is_searched_when_sight_returns():
    actions = script((30, "right", ()), (4, "right", ("jump",)), (12, "right", ()), (50, "left", ()))
    real = play(Arena(-60.0), actions)
    blind = np.zeros(96, bool)
    blind[25:56] = True  # frames 26 to 56: the jump at 31 and the turn at 47 are hidden
    seen = film(real, 0, blind=blind)
    proposals = [p for p in sure(actions) if not blind[p.frame - 1]]
    r = reconstruct(proposals, seen, arena=Arena(-60.0))
    log = r.retry_log[0]
    assert log.window.start_frame == 57  # not before there was something to see
    assert log.search_from <= 26 and log.edits and min(e.start for e in log.edits) < 57
    assert r.fully_verified
    before = r.open_loop_metrics[0]
    after = scored(replayed(r, Arena(-60.0)), real)
    assert before.position_mae > 10 and after.position_mae < 5
    hidden = [i for i in r.reconstructed_inputs if blind[i.frame - 1]]
    assert {i.provenance for i in hidden} <= {"verified_retry", "abstained_fill"} and not any(i.observed for i in hidden)
    assert any(i.ambiguous for i in hidden)  # several ways through the dark fit


def test_a_lone_slip_of_the_reader_is_no_search_but_is_told():
    inputs, real = perform(60, 7, 0.0)
    seen = film(real, 7)
    seen[29] = replace(seen[29], x=seen[29].x + 40)
    r = reconstruct(sure(inputs[0]), seen)
    assert r.retry_log == [] and r.outliers == [(0, 30)] and r.fully_verified
    assert not r.feedback[0].reproduced and r.closed_loop_metrics[0].divergent_frames == 1
    strict = reconstruct(sure(inputs[0]), seen, VerifierConfig(ignore_lone_outliers=False, max_sim_steps_per_window=500))
    assert strict.outliers == [] and not strict.fully_verified and strict.unresolved


def test_a_state_can_be_too_unsure_to_be_used():
    row = VideoObservationFrame(1, x=1.0, coarse_state="hitstun", state_confidence=0.4)
    assert clv.usable(row).state == "hitstun"
    assert clv.usable(row, VerifierConfig(min_state_confidence=0.5)) == FighterFrame(1.0, None)
    assert clv.usable(replace(row, x=None), VerifierConfig(min_state_confidence=0.5)) is None
    assert replace(row, y=2.0).moved(dx=1, dy=-1, scale=10) == replace(row, x=11.0, y=19.0)


# ------------------------------------------------------------------------------- honesty


def test_an_impossible_video_is_unresolved_and_not_forced():
    inputs, real = perform(120, 7, 0.0)
    seen = [replace(o, x=o.x + 400) if 50 <= o.frame <= 80 else o for o in film(real, 7)]
    config = VerifierConfig(max_sim_steps_per_window=1500)
    r = reconstruct(sure(inputs[0]), seen, config)
    assert not r.fully_verified and r.unresolved and not r.feedback[0].reproduced
    state = {i.frame: i for i in r.reconstructed_inputs}
    assert all(state[f].provenance == "unresolved" for f in range(50, 81))
    assert all(state[f].provenance == "proposal_top1" for f in (*range(1, 40), *range(90, 121)))
    assert [SimAction(i.stick, i.buttons) for i in r.reconstructed_inputs] == inputs[0]  # no chase after nonsense
    assert all(log.sim_steps <= 1500 + 2 * config.horizon_frames and log.residual_after > 1 and not log.edits for log in r.unresolved)


@pytest.mark.parametrize("limit", [150, 200, 301, 450, 700, 3000])
def test_the_step_budget_is_kept_and_the_rest_is_unresolved(limit):
    inputs, real = perform(150, 1, 0.0)
    arena = Arena()
    r = reconstruct(guess(inputs[0], 1), film(real, 1), VerifierConfig(max_total_sim_steps=limit), arena)
    assert arena.steps == r.sim_steps <= limit
    assert not r.fully_verified and r.budget_exhausted and r.unresolved[-1].stop_reason == "total_budget"
    assert len(r.reconstructed_inputs) == 150 and r.closed_loop_metrics[0].divergent_frames
    if limit <= 300:  # nothing is left for a search
        assert r.open_loop_metrics == r.closed_loop_metrics and all(log.attempts == 0 for log in r.retry_log)


def test_too_few_steps_for_even_one_replay_is_an_error():
    inputs, real = perform(50, 1, 0.0)
    with pytest.raises(ValueError, match="cannot be replayed once in 49 steps"):
        reconstruct(sure(inputs[0]), film(real, 1), VerifierConfig(max_total_sim_steps=49))


def test_an_input_that_nothing_follows_is_not_called_verified():
    """The jump is found, but the inputs after the last sight of the fighter are not vouched for."""
    actions = script((20, "right", ()), (4, "right", ("jump",)), (40, "right", ()))
    real = play(Arena(), actions)
    seen = [o if o.frame <= 34 else replace(o, visible=False) for o in film(real, 0)]
    r = reconstruct(sure(actions, **{f"f{f}": ("right",) for f in range(21, 25)}), seen)
    assert r.fully_verified and any(i.provenance == "verified_retry" for i in r.reconstructed_inputs)
    assert not any(i.provenance == "verified_retry" for i in r.reconstructed_inputs if i.frame > 34)


# --------------------------------------------------------------- the engine and the files


def test_the_same_arguments_give_the_same_result():
    inputs, real = perform(80, 2, 0.0)
    blind = blind_frames(80, 0.5, np.random.default_rng(2))
    proposals, seen = guess(inputs[0], 2, blind=blind), film(real, 2, blind=blind)
    arena = Arena()
    first = reconstruct(proposals, seen, arena=arena)
    again = reconstruct(proposals[::-1], seen[::-1], arena=arena)  # the engine was put back, and order is nothing
    assert first.retry_log and first.to_dict() == again.to_dict()


def test_a_restored_arena_goes_on_as_before():
    inputs, real = perform(200, 4, -20.0, 20.0)
    arena = Arena(-20.0, 20.0)
    saved = []
    for joint in zip(*inputs):
        saved.append(arena.snapshot())
        arena.step(joint)
    for start in (0, 57, 130):
        arena.restore(saved[start])
        assert play(arena, *(i[start:] for i in inputs)) == real[start:]


def test_an_engine_that_forgets_something_is_caught():
    class Leaky(Arena):
        def restore(self, state) -> None:
            speed = [f.vx for f in self.fighters]
            super().restore(state)
            for f, vx in zip(self.fighters, speed):
                f.vx = vx

    inputs, real = perform(60, 1, 0.0)
    with pytest.raises(clv.BackendError, match="restore"):
        reconstruct(guess(inputs[0], 1), film(real, 1), VerifierConfig(max_sim_steps_per_window=500), Leaky())
    nobody = CallbackBackend(lambda: None, lambda state: None, lambda pad: [])
    with pytest.raises(clv.BackendError, match="one fighter for each"):
        ClosedLoopReconstructor(nobody).reconstruct(sure(inputs[0]), film(real, 1))


def test_three_functions_make_a_backend():
    """An engine with its own inputs and answers, where the other fighter is not reconstructed."""
    arena = Arena(-30.0, 30.0)
    actions = script((20, "right", ()), (4, "right", ("jump",)), (30, "right", ()))
    idle = SimAction()

    def advance(pad: dict) -> dict:
        me, _ = arena.step((SimAction(pad["way"], pad["down"]), idle)).fighters
        return {"pos": (me.x * 10, me.y * 10), "what": me.state}

    engine = CallbackBackend(
        arena.snapshot,
        arena.restore,
        advance,
        encode=lambda a: {"way": a.stick, "down": a.buttons},
        decode=lambda out: [FighterFrame(out["pos"][0] / 10, out["pos"][1] / 10, out["what"])],
    )
    real = play(Arena(-30.0, 30.0), actions, [idle] * 54)
    missed = sure(actions, **{f"f{f}": ("right",) for f in range(21, 25)})
    r = ClosedLoopReconstructor(engine).reconstruct(missed, film(real, 0))
    assert r.fully_verified and r.retry_log[0].accepted and r.closed_loop_metrics[0].damage_match is None


def test_a_result_survives_json(tmp_path, duel):
    r = duel.result
    assert ReconstructionResult.from_dict(json.loads(json.dumps(r.to_dict(), allow_nan=False))) == r
    path = tmp_path / "r.jsonl"
    assert r.write_jsonl(path) == 1 + len(r.reconstructed_inputs) + len(r.retry_log)
    assert ReconstructionResult.read_jsonl(path) == r
    assert json.loads(path.read_text().splitlines()[0])["windows_unresolved"] == len(r.unresolved)


def test_bad_arguments_are_refused():
    inputs, real = perform(20, 1, 0.0)
    proposals, seen = sure(inputs[0]), film(real, 1)
    for change in ({"beam_width": 0}, {"confirm_frames": 99}, {"max_lookback_frames": 2}, {"tolerance": idm.Tolerance(x=0)}):
        with pytest.raises(ValueError):
            VerifierConfig(**change)
    with pytest.raises(ValueError, match="two rows"):
        reconstruct(proposals, [*seen, seen[0]])
    with pytest.raises(ValueError, match="one source"):
        reconstruct([*proposals[1:], replace(proposals[0], source_id="m-2")], seen)
    with pytest.raises(ValueError, match="nothing"):
        reconstruct([], [])
    with pytest.raises(ValueError, match="no such input"):
        SimAction("sideways")
    with pytest.raises(ValueError, match="no such state"):
        VideoObservationFrame(1, coarse_state="asleep")
    assert SimAction("up", ("shield", "jump")) == SimAction("up", ("jump", "shield"))


# ------------------------------------------------------- sticks between neutral and full

HALF = 0.45


class Stroll(Arena):
    """A stick that is not full walks: the top speed follows the tilt, as it does in the real game."""

    def step(self, action) -> SimFrame:
        before = [f.vx for f in self.fighters]
        out = super().step(action)
        for f, a, old in zip(self.fighters, action, before):
            limit = RUN * abs(a.stick_xy[0])
            if limit and not f.air and abs(f.vx) > limit:
                slower = math.copysign(max(limit, abs(old) - FRICTION), f.vx)
                f.x, f.vx = f.x + slower - f.vx, slower
        return SimFrame(tuple(seen._replace(x=f.x) for seen, f in zip(out.fighters, self.fighters)))


def steady(frames: int, stick: str, xy: tuple[float, float] = (0.0, 0.0), chance: float = 0.8) -> list[idm.ActionProposal]:
    """The same guess in every frame: a direction, and where the network has the stick."""
    (first, *_) = sure([SimAction(stick)])
    rest = (1 - chance) / 8
    probs = {s: chance if s == stick else rest for s in idm.STICK_9}
    return [replace(first, frame=f, state_frame=f, stick_probs=probs, stick_xy=xy) for f in range(1, frames + 1)]


def moves(r: ReconstructionResult) -> int:
    inputs = [i.action for i in r.reconstructed_inputs]
    return sum(a != b for a, b in zip(inputs, inputs[1:]))


def test_a_tilt_is_an_input_of_its_own_and_a_full_one_is_not():
    walk = SimAction.tilted(HALF, 0, ("shield",))
    assert (walk.stick, walk.stick_xy, walk.buttons) == ("right", (HALF, 0.0), ("shield",)) and walk != SimAction("right", ("shield",))
    assert SimAction.tilted(1, 0) == SimAction("right") and SimAction.tilted(0.1, -0.1) == SimAction()
    assert SimAction.tilted(*SimAction("down_left").stick_xy) == SimAction("down_left")
    assert [SimAction.tilted(*xy).stick for xy in ((1, 0.2), (1, HALF), (HALF, 1), (-HALF, -HALF), (0, -HALF))] == ["right", "up_right", "up_right", "down_left", "down"]
    for bad in ((1.5, 0), (math.nan, 0)):
        with pytest.raises(ValueError, match="no such input"):
            SimAction.tilted(*bad)
    with pytest.raises(ValueError, match="is right, not left"):
        SimAction("left", tilt=(HALF, 0))


def test_the_grid_has_25_sticks_and_the_old_nine_come_first():
    assert clv.stick_grid() == tuple(map(SimAction, idm.STICK_9))
    grid = clv.stick_grid((HALF,))
    assert len(grid) == len({a.stick_xy for a in grid}) == 25 and grid[:9] == clv.stick_grid()
    assert {(HALF, 0.0), (0.0, -HALF), (-HALF, HALF), (1.0, HALF), (-HALF, -1.0)} < {a.stick_xy for a in grid}
    assert VerifierConfig().stick_levels == () and VerifierConfig.analog(beam_width=2).beam_width == 2
    for levels in ((0.1,), (1.0,), (math.nan,)):
        with pytest.raises(ValueError, match="stick_levels"):
            VerifierConfig(stick_levels=levels)


@pytest.mark.parametrize("way", [1, -1])
def test_a_walk_is_found_only_with_partial_tilts(way):
    """The proposals have the direction right, and say nothing about how far the stick is tilted."""
    actions = [SimAction()] * 10 + [SimAction.tilted(way * HALF, 0)] * 50
    real = play(Stroll(), actions)
    first = [replace(p, frame=f, state_frame=f) for f, p in enumerate([*steady(10, "neutral"), *steady(50, "right" if way > 0 else "left")], 1)]
    dash = reconstruct(first, film(real, 0), arena=Stroll())
    walk = reconstruct(first, film(real, 0), VerifierConfig.analog(), Stroll())
    assert all(i.tilt is None for i in dash.reconstructed_inputs)
    assert walk.fully_verified and moves(walk) < moves(dash)
    assert sum(i.tilt is not None and i.tilt[0] * way > 0 for i in walk.reconstructed_inputs) > 25
    error = [np.mean([abs(i.action.stick_xy[0] - a.stick_xy[0]) for i, a in zip(r.reconstructed_inputs, actions)]) for r in (walk, dash)]
    assert error[0] < 0.2 and error[0] < error[1] / 1.5


def test_a_dash_is_not_slowed_to_a_walk():
    actions = [SimAction()] * 10 + [SimAction("right")] * 40
    r = reconstruct(steady(50, "neutral"), film(play(Stroll(), actions), 0), VerifierConfig.analog(), Stroll())
    assert r.fully_verified and np.mean([i.stick == "right" and i.tilt is None for i in r.reconstructed_inputs[15:]]) > 0.8


def test_the_tilt_of_the_proposal_is_tried_and_leans_its_diagonals():
    config = VerifierConfig.analog()
    prior = clv._Prior({p.frame: p for p in steady(3, "up_right", (0.6, 0.2))}, range(1, 4), config)
    assert prior.first_guess[1].tilt == (1.0, HALF)  # low, as proposed, and at full tilt: a short stick is an unsure one
    assert prior.proposed_tilt(1) == SimAction.tilted(0.6, 0.2) and prior.proposed_tilt(9) is None
    plain = clv._Prior(prior.proposals, range(1, 4))
    assert plain.first_guess[1] == SimAction("up_right") and plain.proposed_tilt(1) is None
    pace = [SimAction.tilted(0.7, 0)] * 50  # between the levels of the grid
    r = reconstruct(steady(50, "right", (0.7, 0.05)), film(play(Stroll(), pace), 0), config, Stroll())
    assert r.fully_verified and any(i.tilt == (0.7, 0.05) for i in r.reconstructed_inputs)


def test_standing_still_is_tried_whatever_the_proposals_say():
    """A fighter who never moves, seen with the noise of a tracker, and sure proposals that he runs about."""
    real = play(Stroll(), [SimAction()] * 80)
    ways = {way: steady(1, way, chance=0.95)[0] for way in ("left", "right")}
    jitter = [replace(ways["left" if f // 6 % 2 else "right"], frame=f + 1, state_frame=f + 1) for f in range(80)]
    seen = film(real, 4, noise=(1.0, 1.0))
    plain = reconstruct(jitter, seen, VerifierConfig(top_k_candidates=1), Stroll())
    calm = reconstruct(jitter, seen, VerifierConfig.analog(top_k_candidates=1), Stroll())
    assert any(e.motif == "rest" for log in calm.retry_log for e in log.edits) and calm.fully_verified
    still = [np.mean([i.action == SimAction() for i in r.reconstructed_inputs]) for r in (calm, plain)]
    assert still[0] > still[1] + 0.3 and moves(calm) < moves(plain)
    assert scored(replayed(calm, Stroll()), real).position_mae < 1.5
    # And where nothing was wrong with standing still, nothing is invented.
    r = reconstruct(steady(80, "neutral"), seen, VerifierConfig.analog(), Stroll())
    assert r.retry_log == [] and {i.action for i in r.reconstructed_inputs} == {SimAction()}


def test_doing_nothing_has_a_ceiling_and_a_half_tilt_a_price():
    (p,) = steady(1, "right", chance=0.99)
    plain, calm = (clv._Prior({1: p}, range(1, 2), c) for c in (VerifierConfig(), VerifierConfig.analog()))
    assert calm.price(1, SimAction()) == 1.0 < plain.price(1, SimAction())
    assert calm.price(1, SimAction("right")) == plain.price(1, SimAction("right"))
    assert calm.price(1, SimAction.tilted(HALF, 0)) == pytest.approx(calm.price(1, SimAction("right")) + 3)
    assert calm.price(1, SimAction.tilted(1, HALF)) == calm.price(1, SimAction("up_right"))  # full on one axis


def test_tilts_survive_json_and_rows_from_before_them_are_read(tmp_path):
    real = play(Stroll(), [SimAction.tilted(HALF, 0)] * 40)
    r = reconstruct(steady(40, "right"), film(real, 0), VerifierConfig.analog(), Stroll())
    assert any(i.tilt for i in r.reconstructed_inputs) and any(e.tilt for log in r.retry_log for e in log.edits)
    r.write_jsonl(tmp_path / "r.jsonl")
    assert ReconstructionResult.read_jsonl(tmp_path / "r.jsonl") == r
    old = reconstruct(steady(40, "right"), film(real, 0), arena=Stroll())
    data = json.loads(json.dumps(old.to_dict()))
    for row in (*data["reconstructed_inputs"], *(e for log in data["retry_log"] for e in log["edits"])):
        assert row.pop("tilt") is None
    assert old.retry_log and ReconstructionResult.from_dict(data) == old


# ------------------------------------ proposal-guided stick tie-breaking & temporal smoothness


def test_tie_breaker_defaults_are_backward_compatible_and_validated():
    plain, analog, guided = VerifierConfig(), VerifierConfig.analog(), VerifierConfig.analog_guided()
    assert (plain.stick_affinity_nats, plain.stick_smoothness_nats, plain.tie_break_slack) == (0.0, 0.0, 0.0)
    assert (analog.stick_affinity_nats, analog.stick_smoothness_nats, analog.tie_break_slack) == (0.0, 0.0, 0.0)
    assert guided.stick_affinity_nats > 0 and guided.stick_smoothness_nats > 0 and guided.tie_break_slack > 0
    for bad in ({"stick_affinity_nats": -0.1}, {"stick_smoothness_nats": math.nan}, {"tie_break_slack": -1.0}):
        with pytest.raises(ValueError, match="non-negative"):
            VerifierConfig(**bad)


def test_proposal_affinity_prices_continuous_stick_distance_and_smoothness():
    # Strongly right-pointing proposal: right (1, 0) is much cheaper than mixed-axis down_right (0.45, -1) or rest.
    (p_right,) = steady(1, "right", xy=(0.95, 0.0), chance=0.8)
    (p_idle,) = steady(1, "right", xy=(0.0, 0.0), chance=0.8)
    guided = VerifierConfig.analog_guided()
    pr_right = clv._Prior({1: p_right}, range(1, 2), guided)
    pr_idle = clv._Prior({1: p_idle}, range(1, 2), guided)

    # Mixed-axis stick in the same zone or adjacent zone pays L2 affinity penalty relative to (1, 0).
    assert pr_right.price(1, SimAction("right")) < pr_right.price(1, SimAction.tilted(1.0, HALF))
    assert pr_right.price(1, SimAction.tilted(1.0, HALF)) < pr_right.price(1, SimAction.tilted(HALF, -1.0))
    # Rest stays cheap when proposal stick_xy is near (0, 0), and becomes more expensive when stick_xy is (0.95, 0).
    assert pr_idle.price(1, SimAction()) < pr_right.price(1, SimAction())
    assert pr_right.price(1, SimAction("right")) < pr_right.price(1, SimAction())

    # Smoothness penalizes full reversal more than a mild nudge.
    assert clv._stick_jump(SimAction("right"), SimAction("right")) == 0.0
    assert clv._stick_jump(SimAction("right"), SimAction.tilted(1.0, HALF)) == pytest.approx(HALF)
    assert clv._stick_jump(SimAction("right"), SimAction("left")) == pytest.approx(2.0)


def test_proposal_guided_tie_breaking_prefers_proposed_stick_on_equal_residual_paths():
    # On grounded Stroll, right (1, 0), up_right (1, 0.45), and down_right (1, -0.45) produce identical physics (same sx=1.0).
    actions = [SimAction("right")] * 35
    real = play(Stroll(), actions)
    assert play(Stroll(), [SimAction.tilted(1.0, HALF)] * 35) == real
    assert play(Stroll(), [SimAction.tilted(1.0, -HALF)] * 35) == real

    # Proposal has wrong first guess (left) so a search runs, with equal stick_probs for right/up_right/down_right,
    # but continuous stick_xy strongly supports pure right (0.95, 0.0).
    raw = np.zeros((1, idm.OUTPUTS))
    out = idm.split_outputs(raw)
    out["stick_9"][0, idm.STICK_9.index("left")] = 2.0
    for s in ("right", "up_right", "down_right"):
        out["stick_9"][0, idm.STICK_9.index(s)] = 1.5
    base_p = idm.propose(raw, {"frame": [1], "seat": [0], "t": [0.0], "match_id": ["m-1"]}, "offline_vod")[0]
    proposals = [replace(base_p, frame=f, state_frame=f, stick_xy=(0.95, 0.0)) for f in range(1, 36)]

    # Slightly noisy observations so multiple sticks pass within tolerance.
    seen = film(real, 11, noise=(0.4, 0.2))
    r_guided = reconstruct(proposals, seen, VerifierConfig.analog_guided(), Stroll())
    assert r_guided.fully_verified
    assert scored(replayed(r_guided, Stroll()), real).position_mae < 1.0
    # Guided tie-breaker chooses the proposed pure-right axis (full right or exact proposed tilt) rather than mixed-axis diagonals.
    right_share = np.mean([i.stick == "right" and i.action.stick_xy[1] == 0.0 for i in r_guided.reconstructed_inputs])
    assert right_share > 0.8
    assert not any(i.stick in ("up_right", "down_right") for i in r_guided.reconstructed_inputs)

    # Tie-break slack must NOT sacrifice genuine position accuracy when a higher-prior candidate is much closer.
    walk = [SimAction.tilted(HALF, 0)] * 40
    walk_real = play(Stroll(), walk)
    r_walk = reconstruct(steady(40, "right", xy=(0.9, 0.0)), film(walk_real, 0), VerifierConfig.analog_guided(), Stroll())
    walk_trace = play(Stroll(), [i.action for i in r_walk.reconstructed_inputs])
    assert r_walk.fully_verified and scored(walk_trace, walk_real).position_mae < 1.5


# ------------------------------------ integer-floor HUD damage & proximity cross-seat edits


def test_integer_floor_damage_in_verifier_config_residual_and_metrics():
    plain, analog, guided = VerifierConfig(), VerifierConfig.analog(), VerifierConfig.analog_guided()
    assert plain.tolerance.damage_integer_floor is False and analog.tolerance.damage_integer_floor is False
    assert guided.tolerance.damage_integer_floor is True
    assert plain.cross_seat_proximity is None and analog.cross_seat_proximity is None
    assert guided.cross_seat_proximity == 25.0
    for bad in ({"cross_seat_proximity": -1.0}, {"cross_seat_proximity": math.nan}, {"cross_seat_proximity": math.inf}):
        with pytest.raises(ValueError, match="cross_seat_proximity"):
            VerifierConfig(**bad)

    floor_cfg = VerifierConfig(tolerance=idm.Tolerance(damage=0.15, damage_integer_floor=True))
    strict_cfg = VerifierConfig()
    seen_134 = FighterFrame(0.0, 0.0, "grounded", 134.0, 3)

    # 134.83 floors to 134 -> 0 residual under integer_floor=True, mismatch under default.
    res_floor, flag_floor = clv._residual(seen_134, FighterFrame(0.0, 0.0, "grounded", 134.83, 3), floor_cfg)
    assert res_floor == 0.0 and flag_floor == clv._AGREES
    res_strict, flag_strict = clv._residual(seen_134, FighterFrame(0.0, 0.0, "grounded", 134.83, 3), strict_cfg)
    assert res_strict > 0.0 and flag_strict == clv._DIFFERS

    # Sub-tolerance boundary jitter (133.95 vs 134.0) passes; >= 1% overshoot (135.25 vs 134.0) fails.
    res_jitter, flag_jitter = clv._residual(seen_134, FighterFrame(0.0, 0.0, "grounded", 133.95, 3), floor_cfg)
    assert res_jitter > 0.0 and flag_jitter == clv._AGREES
    _, flag_over = clv._residual(seen_134, FighterFrame(0.0, 0.0, "grounded", 135.25, 3), floor_cfg)
    assert flag_over == clv._DIFFERS

    # trajectory_metrics respects damage_integer_floor consistently.
    run = {1: FighterFrame(0.0, 0.0, "grounded", 134.83, 3), 2: FighterFrame(0.0, 0.0, "grounded", 133.95, 3)}
    obs = [VideoObservationFrame(1, 0, 0.0, 0.0, "grounded", 134.0, 3), VideoObservationFrame(2, 0, 0.0, 0.0, "grounded", 134.0, 3)]
    m_floor = clv.trajectory_metrics(run, obs, floor_cfg)
    m_strict = clv.trajectory_metrics(run, obs, strict_cfg)
    assert m_floor.damage_match == 1.0 and m_floor.divergent_frames == 0
    assert m_strict.damage_match == 0.5 and m_strict.divergent_frames == 1

    # End-to-end reconstruction with fractional damage (134.83) and floored HUD (134.0) triggers zero spurious retries.
    arena = Arena(0.0)
    arena.fighters[0].damage = 134.83
    actions = script((30, "neutral", ()))
    real = play(arena, actions)
    seen = [replace(o, damage_pct=math.floor(o.damage_pct)) for o in film(real, 0, noise=(0.0, 0.0))]

    fresh_a = Arena(0.0)
    fresh_a.fighters[0].damage = 134.83
    r_floor = reconstruct(sure(actions), seen, floor_cfg, arena=fresh_a)
    assert r_floor.fully_verified and r_floor.retry_log == [] and r_floor.closed_loop_metrics[0].damage_match == 1.0

    fresh_b = Arena(0.0)
    fresh_b.fighters[0].damage = 134.83
    r_strict = reconstruct(sure(actions), seen, VerifierConfig(max_sim_steps_per_window=300), arena=fresh_b)
    assert not r_strict.fully_verified and r_strict.closed_loop_metrics[0].damage_match == 0.0


class ShieldPushArena(Arena):
    """Arena with Smash-style shield pushback: attacking a shielding opponent pushes them back with 0 damage/hitstun."""

    def step(self, action) -> SimFrame:
        out = super().step(action)
        if len(self.fighters) == 2:
            a, b = self.fighters
            for by, to in ((a, b), (b, a)):
                ahead = (to.x - by.x) * by.facing
                if by.swing == SWING - HIT_AT and -4 < ahead < REACH and abs(to.y - by.y) < 10 and to.guard and not to.gone:
                    to.vx += by.facing * 2.5
                    to.x += to.vx
            return SimFrame(tuple(FighterFrame(f.x, f.y, f.state, f.damage, f.stocks) for f in self.fighters))
        return out


def test_proximity_gated_cross_seat_edits_recover_close_interaction_without_damage_or_hitstun():
    # Seat 0 attacks Seat 1's shield at close range: Seat 1 slides right while staying grounded/shielding with 0 damage.
    actions = [
        script((10, "neutral", ()), (3, "neutral", ("attack",)), (30, "neutral", ())),
        script((43, "neutral", ("shield",))),
    ]
    real = play(ShieldPushArena(-4.0, 4.0), *actions)
    assert real[-1].fighters[1].x > 10.0  # pushed significantly by shield pushback
    assert all(f.fighters[1].damage == 0.0 and f.fighters[1].state == "shielding" for f in real)

    # Seat 0's attack is missed in proposals (and leaves Seat 0 stationary), so only Seat 1 diverges — on x alone!
    proposals = sure(actions[0], f11=("neutral",), f12=("neutral",), f13=("neutral",)) + [
        replace(p, seat=1) for p in sure(actions[1])
    ]
    seen = film(real, 0, seat=0, noise=(0.0, 0.0)) + film(real, 0, seat=1, noise=(0.0, 0.0))

    # Without cross_seat_proximity, Seat 1 cannot explain its own shield pushback (no damage/stocks/hitstun flag).
    r_off = reconstruct(
        proposals,
        seen,
        VerifierConfig(cross_seat_proximity=None, max_sim_steps_per_window=1500),
        arena=ShieldPushArena(-4.0, 4.0),
        seats=(0, 1),
    )
    assert not r_off.fully_verified
    assert r_off.retry_log and r_off.retry_log[0].seat == 1 and r_off.retry_log[0].window.reasons == ("x",)
    assert not any(e.seat == 0 for log in r_off.retry_log for e in log.edits)

    # With cross_seat_proximity=25.0, proximity enables Seat 0 edits and recovers the full two-fighter trajectory.
    r_on = reconstruct(
        proposals,
        seen,
        VerifierConfig(cross_seat_proximity=25.0),
        arena=ShieldPushArena(-4.0, 4.0),
        seats=(0, 1),
    )
    assert r_on.fully_verified
    assert r_on.open_loop_metrics[1].position_mae > 3.0 and r_on.closed_loop_metrics[1].position_mae < 1.0
    assert r_on.retry_log[0].seat == 1 and r_on.retry_log[0].window.reasons == ("x",)
    assert any(e.seat == 0 and "attack" in e.press for e in r_on.retry_log[0].edits)

    # Far-apart fighters (> 25.0) must NOT trigger opponent-seat edits when no damage/stocks/hitstun occurred,
    # while observed-only proximity (simulated far apart, observed close) MUST trigger them.
    far_actions = [script((30, "neutral", ())), script((30, "neutral", ("shield",)))]
    far_real = play(ShieldPushArena(-40.0, 40.0), *far_actions)
    far_seen = film(far_real, 0, seat=0, noise=(0.0, 0.0)) + [
        replace(o, x=o.x + (15.0 if o.frame >= 15 else 0.0)) for o in film(far_real, 0, seat=1, noise=(0.0, 0.0))
    ]
    far_props = sure(far_actions[0]) + [replace(p, seat=1) for p in sure(far_actions[1])]
    far_run = clv._Run(
        ShieldPushArena(-40.0, 40.0),
        VerifierConfig(cross_seat_proximity=25.0),
        (0, 1),
        range(1, 31),
        far_props,
        far_seen,
        "m-1",
    )
    far_run.extend(25)
    w = clv._Window(who=1, at=15, lo=7, hi=25, reasons=("x",))
    base = [far_run.plan[f] for f in range(w.lo, w.hi + 1)]
    node = clv._Node((), base, 0.0, frames=[far_run.trace[f] for f in range(w.lo, w.hi + 1)])
    assert not far_run._seats_within_proximity(w, node)
    assert all(e.seat == 1 for e in list(far_run.edits(w, node))[:40])

    # Simulated seats stay 80 units apart, but observed positions come within 10 units at frame 15 -> proximity triggers.
    far_run.seen[0][15] = FighterFrame(50.0, 0.0, "grounded", 0.0, 3)
    assert far_run._seats_within_proximity(w, node)
    assert any(e.seat == 0 for e in list(far_run.edits(w, node))[:20])


def test_zero_improvement_cross_seat_edit_cannot_win_passes_or_tie_break() -> None:
    """A pure opponent-seat edit with identical residual must not clear a window or beat root on tie-break."""
    actions = [script((30, "neutral", ())), script((30, "right", ()))]
    real = play(Arena(-5.0, 5.0), *actions)
    # Corrupt seat 0 observations far beyond any reachable single-window fix so no candidate clears it.
    seen = [
        replace(o, x=o.x + (50.0 if o.frame >= 15 else 0.0)) for o in film(real, 0, seat=0, noise=(0.0, 0.0))
    ] + film(real, 0, seat=1, noise=(0.0, 0.0))
    props = sure(actions[0]) + [replace(p, seat=1) for p in sure(actions[1])]

    cfg = VerifierConfig.analog_guided(cross_seat_proximity=25.0, max_sim_steps_per_window=2000)
    run = clv._Run(Arena(-5.0, 5.0), cfg, (0, 1), range(1, 31), props, seen, "m-noop-cross")
    run.extend(25)
    w = clv._Window(who=0, at=15, lo=8, hi=25, reasons=("x",))
    base = [run.plan[f] for f in range(w.lo, w.hi + 1)]
    root = clv._Node((), base, run.prior_cost(w, base))
    for f in range(w.lo, w.hi + 1):
        more, flags = run.judge(f, run.trace[f])
        root.frames.append(run.trace[f])
        root.seen.append(more + (root.seen[-1] if root.seen else 0.0))
        root.flags.append(flags)

    # A fake opponent-only 'rest' edit that leaves residual identical to root must NOT pass `passes()`.
    noop_cross = clv._Node(
        (clv.Edit("rest", 1, w.lo, w.at, "neutral", release=clv.BUTTONS),),
        base,
        0.0,
        frames=list(root.frames),
        seen=list(root.seen),
        flags=list(root.flags),
    )
    assert not run.passes(w, noop_cross, root)

    # Even if a pure cross-seat edit lowers the *other* seat's residual slightly, leaving w.who's own
    # residual unchanged must still be rejected by passes().
    other_only_better = clv._Node(
        (clv.Edit("rest", 1, w.lo, w.at, "neutral", release=clv.BUTTONS),),
        base,
        0.0,
        frames=list(root.frames),
        seen=[max(0.0, s - 0.5) for s in root.seen],
        flags=list(root.flags),
    )
    assert other_only_better.residual < root.residual
    assert not run.passes(w, other_only_better, root)

    # Full search must not accept a zero-improvement cross-seat 'rest' edit on seat 1.
    out = run.search(w)
    if out.best.edits:
        assert out.best.residual < out.before - 1e-6 or not all(e.seat != w.who for e in out.best.edits)


def test_close_does_not_flag_total_budget_after_late_trace_invalidation() -> None:
    """Deleting tail trace frames on the final retry must not falsely mark budget_exhausted when steps < limit."""
    actions = [script((24, "right", ()))]
    real = play(Arena(), *actions)
    seen = [replace(o, x=o.x + (40.0 if o.frame >= 18 else 0.0)) for o in film(real, 0, seat=0, noise=(0.0, 0.0))]
    props = sure(actions[0])
    cfg = VerifierConfig(max_sim_steps_per_window=400, max_total_sim_steps=500_000)
    run = clv._Run(Arena(), cfg, (0,), range(1, 25), props, seen, "m-tail")
    run.replay()
    run.solve(cfg.max_total_sim_steps - 24)
    closed = run.replay()
    # Simulate tail trace invalidation from a final-window commit while well below search_limit.
    run.trace = {f: v for f, v in run.trace.items() if f < 18}
    assert run.steps < run.search_limit
    run.close(closed)
    assert not any(r.stop_reason == "total_budget" for r in run.log)
