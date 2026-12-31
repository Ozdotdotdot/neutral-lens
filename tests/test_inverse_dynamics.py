"""Pillar 2: states, masks, windows, and the verifier's interface. Synthetic data; PyTorch is optional."""

from __future__ import annotations

import csv
import json
import math
import os
import pathlib
import subprocess
import sys

import cv2
import numpy as np
import pytest

import smash_vl.m3.inverse_dynamics as idm
from smash_vl.eval.stage_camera import StageCamera

SRC = pathlib.Path(__file__).resolve().parents[1] / "src"


def outputs(rows: int, seed: int = 0) -> np.ndarray:
    raw = np.random.default_rng(seed).normal(0, 1.5, (rows, idm.OUTPUTS))
    idm.split_outputs(raw)["stick_xy"][:] = np.tanh(idm.split_outputs(raw)["stick_xy"])
    return raw


def dataset(rows: int = 60, seed: int = 0, match: str = "m-1") -> dict[str, np.ndarray]:
    """Random inputs of which about a third was not stored."""
    rng = np.random.default_rng(seed)
    stored = rng.random(rows) < 0.67
    command = rng.integers(0, 32, rows).astype(np.uint32) * stored
    stick = rng.integers(-127, 128, (rows, 2)).astype(np.int8) * stored[:, None]
    t = idm.ActionTargets.from_commands(command, stick, stored)
    return {
        "crops": rng.integers(0, 256, (rows, 5, 64, 64)).astype(np.uint8),
        "context": rng.normal(size=(rows, len(idm.CONTEXT))).astype(np.float32),
        "state": rng.integers(0, 6, rows).astype(np.int8),
        "frame": np.arange(10, 10 + rows, dtype=np.int32),
        "seat": np.zeros(rows, np.int8),
        "t": np.arange(rows) / 60,
        "stored": stored,
        "stick_xy": t.stick_xy,
        "stick_9": t.stick_9,
        "buttons": t.buttons,
        "match_id": np.array([match] * rows),
    }


def garbage_where_unstored(data: dict[str, np.ndarray], stick: float, way: int, button: int) -> dict[str, np.ndarray]:
    out = {k: v.copy() for k, v in data.items()}
    out["stick_xy"][~data["stored"]] = stick
    out["stick_9"][~data["stored"]] = way
    out["buttons"][~data["stored"]] = button
    return out


def proposal(frame: int, entropy: float, **changes) -> idm.ActionProposal:
    raw = np.zeros((1, idm.OUTPUTS))
    row = {"frame": [frame], "seat": [0], "t": [frame / 60], "match_id": ["m-1"]}
    p = idm.propose(raw, row, "offline_bidir")[0]
    p.entropy = entropy
    for k, v in changes.items():
        setattr(p, k, v)
    return p


# ------------------------------------------------------------------------------ states


@pytest.mark.parametrize(
    "status, situation, hitstun, want",
    [
        (0x00, 0, 0, "grounded"),
        (0x0B, 2, 0, "airborne"),
        (0x76, 1, 0, "ledge_hang"),
        (0x1B, 0, 0, "shielding"),
        (0x1C, 0, 0, "shielding"),
        (0x1E, 0, 5, "shielding"),  # a blocked hit is not hitstun
        (0x1D, 0, 0, "grounded"),  # letting go of the shield
        (0x49, 2, 12, "hitstun"),
        (0x48, 0, 3, "hitstun"),
        (0x10, 2, 0, "helpless"),
        (0xB5, 2, 40, "dead_or_standby"),
        (0x1D6, 5, 0, "dead_or_standby"),
        (0x00, 5, 0, "dead_or_standby"),
        (0x00, 3, 0, "dead_or_standby"),  # nobody knows this situation: say so, not "grounded"
    ],
)
def test_coarse_state(status, situation, hitstun, want):
    assert idm.coarse_state(status, situation, hitstun) == want
    assert want in idm.STATES


# --------------------------------------------------------------------- inputs and masks


def test_stick_has_the_games_dead_zone_and_scale():
    xy = idm.stick_to_xy(np.array([[23, -23], [24, 0], [127, -127], [-128, 0], [60, 0]], np.int8))
    assert xy.tolist() == [[0, 0], [pytest.approx(0.2), 0], [1, -1], [-1, 0], [0.5, 0]]


def test_nine_ways_and_their_mirror():
    sticks = {"neutral": (5, 5), "right": (127, 0), "up_right": (90, 90), "up": (0, 127), "up_left": (-90, 90),
              "left": (-127, 0), "down_left": (-90, -90), "down": (0, -127), "down_right": (90, -90)}  # fmt: skip
    xy = idm.stick_to_xy(np.array(list(sticks.values()), np.int8))
    assert [idm.STICK_9[i] for i in idm.stick_to_9(xy)] == list(sticks) == list(idm.STICK_9)
    assert idm.stick_to_9(xy * (-1, 1)).tolist() == idm._STICK_MIRROR.tolist()


def test_buttons_come_from_presses_and_not_from_settings():
    command = np.array([0x8000, 0x04, 0x201, 0x20802, 0x18, 0x20, 0x800], np.uint32)
    t = idm.ActionTargets.from_commands(command, np.zeros((7, 2), np.int8), np.ones(7, bool))
    pressed = [{b for b, on in zip(idm.BUTTONS, row) if on} for row in t.buttons]
    assert pressed == [set(), {"jump"}, {"attack"}, {"special"}, {"shield", "grab"}, {"attack"}, set()]


def test_an_unstored_input_is_never_neutral():
    stored = np.array([True, False])
    t = idm.ActionTargets.from_commands(np.zeros(2, np.uint32), np.zeros((2, 2), np.int8), stored)
    assert t.stick_9.tolist() == [0, -1] and t.buttons[1].tolist() == [-1] * 5  # a stored zero is a real one
    assert np.isnan(t.stick_xy[1]).all() and not np.isnan(t.stick_xy[0]).any()
    with pytest.raises(ValueError, match="not stored"):
        idm.ActionTargets.from_commands(np.array([0, 1], np.uint32), np.zeros((2, 2), np.int8), stored)
    with pytest.raises(ValueError, match="bool"):
        idm.ActionTargets.from_commands(np.zeros(2, np.uint32), np.zeros((2, 2), np.int8), np.array([1, 0]))


def test_unstored_rows_change_no_loss_no_score_and_no_prior():
    data, raw = dataset(), outputs(60)
    assert 0 < data["stored"].sum() < 60
    calibration = idm.fit_calibration(raw, data)
    want = idm.loss_parts(raw, data), idm.evaluate(raw, data, idm.Prior.fit(data), calibration)
    assert all(math.isfinite(v) for v in want[0].values())
    for lie in ((0.0, 0, 0), (1.0, 3, 1)):
        other = garbage_where_unstored(data, *lie)
        assert idm.fit_calibration(raw, other) == calibration
        assert (idm.loss_parts(raw, other), idm.evaluate(raw, other, idm.Prior.fit(other), calibration)) == want
    # The same scores as if those rows were not there, except for the state, which is always known.
    kept = {k: v[data["stored"]] for k, v in data.items()}
    alone = idm.score(calibration.apply(raw[data["stored"]]), kept, calibration.thresholds)
    assert {k: alone[k] for k in ("stick", "buttons", "whole_input")} == {
        k: want[1]["model"][k] for k in ("stick", "buttons", "whole_input")
    }
    parts = idm.loss_parts(raw[data["stored"]], kept)
    assert all(parts[k] == pytest.approx(want[0][k]) for k in ("stick_9", "stick_xy", "buttons"))


def test_nothing_stored_gives_no_action_loss_and_no_action_score():
    data = dataset()
    data = garbage_where_unstored({**data, "stored": np.zeros(60, bool)}, np.nan, -1, -1)
    parts = idm.loss_parts(outputs(60), data)
    assert parts["stick_9"] == parts["stick_xy"] == parts["buttons"] == 0 and parts["state"] > 0
    assert set(idm.score(idm.Calibration().apply(outputs(60)), data)) == {"rows", "stored_rows", "state"}
    with pytest.raises(ValueError, match="no stored input"):
        idm.Prior.fit(data)


def test_mirror_turns_everything_and_keeps_the_mask():
    data = dataset()
    flip = np.arange(60) % 2 == 0
    once, twice = idm.mirror(data, flip), idm.mirror(idm.mirror(data, flip), flip)
    for k in data:
        assert np.array_equal(twice[k], data[k], equal_nan=k == "stick_xy"), k
        assert np.array_equal(once[k][~flip], data[k][~flip], equal_nan=k == "stick_xy"), k
    known = flip & data["stored"]
    assert np.array_equal(idm.stick_to_9(once["stick_xy"][known]), once["stick_9"][known])
    assert (once["stick_9"][flip & ~data["stored"]] == -1).all()
    assert np.array_equal(once["context"][flip, 2], data["context"][flip, 3])


# ----------------------------------------------------------------------------- windows


def test_windows_hold_exactly_the_promised_frames():
    assert idm.window_frames(100, "causal") == (95, 96, 97, 98, 99)
    assert idm.window_frames(100, "offline_bidir") == (98, 99, 100, 101, 102)
    assert idm.anchor_frame(100, "causal") == 99 and idm.anchor_frame(100, "offline_bidir") == 100
    with pytest.raises(ValueError, match="window mode"):
        idm.window_frames(100, "live")


class FixedCamera:
    """Stands in for a StageMap and notes the brightness, and so the frame, of what it is shown."""

    def __init__(self):
        self.shown: list[float] = []

    def locate(self, picture):
        self.shown.append(float(picture.mean()))
        return StageCamera(0, 20, 200, 0, 0, 0, 1000)


FRAMES = 118


@pytest.fixture(scope="module")
def rendered(tmp_path_factory) -> idm.PairedMatch:
    """A match whose picture of fight frame f is one flat gray of 2 f, shown on video frame f + 2. Lossless."""
    root = tmp_path_factory.mktemp("match")
    video = cv2.VideoWriter(str(root / "video.avi"), cv2.VideoWriter_fourcc(*"FFV1"), 60, (1280, 720))
    assert video.isOpened()
    with open(root / "timing.csv", "w", newline="") as fh:
        table = csv.writer(fh)
        table.writerow(["video_frame", "video_s", "fight_frame"])
        for v in range(FRAMES + 3):
            f = v - 2
            video.write(np.full((720, 1280, 3), max(0, 2 * f) if f <= FRAMES else 0, np.uint8))
            table.writerow([v, v / 60, f if 1 <= f <= FRAMES else ""])
    video.release()
    frame = np.arange(1, FRAMES + 1)
    status = np.zeros((FRAMES, 2), np.int32)
    status[69:, 1] = 0xB5  # seat 1 is dead from frame 70 on
    np.savez(root / "state.npz", frame=frame, x=np.stack([frame * 0.5, -frame * 0.25], 1), y=np.zeros((FRAMES, 2)),
             status=status, situation=np.zeros((FRAMES, 2), np.int32), hitstun=np.zeros((FRAMES, 2)))  # fmt: skip
    stored = frame % 3 != 0
    labels = {}
    for s in (0, 1):
        labels |= {f"seat{s}_stored": stored, f"seat{s}_command": np.where(stored & (frame % 2 == 0), 4, 0).astype(np.uint32),
                   f"seat{s}_stick": np.stack([np.where(stored, frame, 0), 0 * frame], 1).astype(np.int8)}  # fmt: skip
    np.savez(root / "labels.npz", frame=frame, **labels)
    return idm.PairedMatch("m-7", *(root / n for n in ("video.avi", "timing.csv", "state.npz", "labels.npz", "meta.json")))


def test_extracted_crops_show_no_frame_they_should_not(rendered):
    camera = FixedCamera()
    config = idm.ExtractConfig(sites=4, blocks=2, noise=(0.0, 0.0))
    data, stats = idm.extract_match(rendered, camera, config)
    causal, both = data["causal"], data["offline_bidir"]
    assert len(causal["frame"]) == stats["crops"] > 10
    for k in ("frame", "seat", "stored", "stick_9", "buttons", "t"):
        assert np.array_equal(causal[k], both[k])  # one set of actions, so the modes can be compared
    seen = {m: np.rint(d["crops"].mean(axis=(2, 3)) / 2).astype(int) for m, d in data.items()}
    for i, f in enumerate(causal["frame"].tolist()):
        assert seen["causal"][i].tolist() == [f - 5, f - 4, f - 3, f - 2, f - 1]
        assert seen["offline_bidir"][i].tolist() == [f - 2, f - 1, f, f + 1, f + 2]
        rate = (0.5, -0.25)[causal["seat"][i]]
        assert causal["context"][i, 0] * 100 == pytest.approx(rate * (f - 1), abs=1e-4)  # the place before the action
        assert both["context"][i, 0] * 100 == pytest.approx(rate * f, abs=1e-4)
        assert causal["stored"][i] == (f % 3 != 0) and causal["t"][i] == pytest.approx((f + 2) / 60)
        if causal["stored"][i]:
            assert causal["stick_xy"][i, 0] == pytest.approx(0 if f < 24 else min(1, f / 120))
            assert causal["buttons"][i, 0] == (f % 2 == 0)
        else:
            assert causal["stick_9"][i] == -1
    # The camera, too, is from before every action it serves.
    assert len(camera.shown) == stats["cameras"] == 4
    cameras = [round(v / 2) for v in camera.shown]
    assert all(any(f - c in config.actions for c in cameras) for f in causal["frame"].tolist())
    # Seat 1 is gone from frame 70 on, and then it is no opponent either.
    assert stats["out_of_play"] and causal["frame"][causal["seat"] == 1].max() < 70
    late = causal["frame"] > 71
    assert late.any() and (causal["context"][late, idm.CONTEXT.index("opponent_seen")] == 0).all()


def test_changing_the_future_changes_no_causal_input(rendered, tmp_path):
    config = idm.ExtractConfig(sites=1, blocks=1)
    before = idm.extract_match(rendered, FixedCamera(), config)[0]
    f = int(before["causal"]["frame"][0])
    with np.load(rendered.state) as z:
        state = dict(z)
    state["x"][f - 1 :] += 10  # row f - 1 is frame f, the one that the action changes
    np.savez(tmp_path / "state.npz", **state)
    changed = idm.PairedMatch("m-7", rendered.video, rendered.timing, tmp_path / "state.npz", rendered.labels, rendered.meta)
    after = idm.extract_match(changed, FixedCamera(), config)[0]
    row = before["causal"]["frame"] == f
    assert np.array_equal(before["causal"]["context"][row], after["causal"]["context"][row])
    assert np.array_equal(before["causal"]["crops"][row], after["causal"]["crops"][row])
    assert not np.array_equal(before["offline_bidir"]["context"][row], after["offline_bidir"]["context"][row])


def test_a_camera_from_the_actions_own_frame_is_refused():
    with pytest.raises(ValueError, match="leak"):
        idm.ExtractConfig(actions=(0, 3))
    with pytest.raises(ValueError, match="overlap"):
        idm.ExtractConfig(spacing=12)


def test_a_dataset_knows_its_window_mode(tmp_path):
    a, b = dataset(20, 1), dataset(10, 2)
    idm.save_dataset(tmp_path / "a.npz", [a], "causal")
    idm.save_dataset(tmp_path / "b.npz", [b], "causal")
    joined = idm.load_dataset([tmp_path / "a.npz", tmp_path / "b.npz"], "causal")
    assert len(joined["frame"]) == 30 and np.array_equal(joined["crops"][20:], b["crops"])
    with pytest.raises(ValueError, match="made for causal"):
        idm.load_dataset([tmp_path / "a.npz"], "offline_bidir")


# ------------------------------------------------------------------------------ splits


def test_splits_are_whole_matches_in_time_order():
    idm.check_match_splits({"train": ["m-1", "m-3"], "val": ["m-4"], "test": ["m-9"]}, ["m-5"])
    for bad, why in (
        ({"train": ["m-1"], "val": ["m-0001"]}, "twice"),
        ({"train": ["m-5"], "val": ["m-4"]}, "before"),
        ({"train": ["m-1"], "test": ["m-5"], "val": ["m-6"]}, "before"),
        ({"train": ["m-1"], "holdout": ["m-2"]}, "unknown"),
    ):
        with pytest.raises(ValueError, match=why):
            idm.check_match_splits(bad)
    with pytest.raises(ValueError, match="held-out"):
        idm.check_match_splits({"train": ["m-1"]}, ["m-01"])


def test_a_manifest_cannot_name_a_sealed_match(tmp_path):
    def manifest(**meta):
        (tmp_path / "meta.json").write_text(
            json.dumps({"match_id": "m-1", "stage_id": "s", "split": "pool", "status": "verified"} | meta)
        )
        row = {"match_id": "m-1", "meta": str(tmp_path / "meta.json")} | dict.fromkeys(("video", "timing", "state", "labels"), "x")
        data = {"stage_id": "s", "allowed_split": "pool", "forbidden": [], "splits": {"train": [row]}}
        (tmp_path / "m.json").write_text(json.dumps(data))
        return idm.load_manifest(tmp_path / "m.json")

    assert manifest()[1]["train"][0].match_id == "m-1"
    for bad in ({"split": "sealed"}, {"stage_id": "other"}, {"match_id": "m-2"}, {"status": "failed"}):
        with pytest.raises(ValueError, match="does not allow"):
            manifest(**bad)


# --------------------------------------------------------------------------- proposals


def test_proposals_survive_jsonl(tmp_path):
    data = dataset(8)
    for mode in idm.WINDOW_MODES:
        rows = idm.propose(outputs(8), data, mode)
        assert idm.write_proposals(tmp_path / "p.jsonl", rows) == 8
        assert idm.read_proposals(tmp_path / "p.jsonl") == rows
        assert {r.window_mode for r in rows} == {mode}
        assert all(r.state_frame == r.frame - (mode == "causal") for r in rows)


def test_proposals_do_not_look_at_the_targets():
    data = dataset(8)
    blind = {k: data[k] for k in ("frame", "seat", "t", "match_id")}
    assert idm.propose(outputs(8), blind, "causal") == idm.propose(outputs(8), data, "causal")


def test_the_likeliest_actions_and_the_entropy():
    raw = np.zeros((2, idm.OUTPUTS))
    out = idm.split_outputs(raw)
    out["stick_9"][0, idm.STICK_9.index("left")] = 20
    out["buttons"][0] = [-20, 20, -20, 0.5, -20]  # attack for sure, shield perhaps
    sure, unsure = idm.propose(raw, {"frame": [5, 6], "seat": [0, 0], "t": [0, 0], "match_id": ["m-1"] * 2}, "causal")
    assert [(a.stick, a.buttons) for a in sure.top_k_actions[:2]] == [("left", ("attack", "shield")), ("left", ("attack",))]
    assert sure.top_k_actions[0].p == pytest.approx(1 / (1 + math.exp(-0.5)), abs=1e-3)
    assert unsure.entropy == pytest.approx(math.log(9) + 5 * math.log(2)) and sure.entropy < 0.7
    assert len(sure.top_k_actions) == 5


def test_a_proposal_refuses_nonsense():
    row = proposal(9, 1.0).to_dict()
    for change, why in (
        ({"window_mode": "live"}, "window mode"),
        ({"state_frame": 8}, "state_frame"),
        ({"stick_probs": dict.fromkeys(idm.STICK_9, 0.5)}, "sum to 1"),
        ({"button_probs": dict.fromkeys(idm.BUTTONS, math.nan)}, "between 0 and 1"),
        ({"state_probs": {"grounded": 1.0}}, "keys"),
    ):
        with pytest.raises(ValueError, match=why):
            idm.ActionProposal.from_dict({**row, **change})


# ---------------------------------------------------------------------------- verifier


def trace(**away) -> list[idm.TracePoint]:
    """Frames 1 to 60 of a walk to the right; `away` maps a field to `{frame: value}`."""
    base = {"x": lambda f: f * 1.0, "y": lambda f: 0.0, "state": lambda f: "grounded", "damage": lambda f: 10.0}
    return [idm.TracePoint(f, **{k: away.get(k, {}).get(f, v(f)) for k, v in base.items()}) for f in range(1, 61)]


def check(seen, run, proposals=(), **more) -> idm.VerificationFeedback:
    return idm.verify(seen, run, proposals, source_id="m-1", seat=0, **more)


def test_a_replay_within_the_tolerance_is_a_reproduction():
    near = trace(x={f: f + 2.9 for f in range(1, 61)}, damage={5: 10.1})
    fb = check(trace(), near)
    assert fb.reproduced and fb.windows == [] and fb.first_divergence is None and fb.compared_frames == 60


def test_the_exact_span_the_reason_and_the_frames_that_can_explain_it():
    run = trace(x={f: f + (f - 19) * 2 for f in range(20, 61)}, state={f: "airborne" for f in range(24, 31)})
    proposals = [proposal(f, 1 + (f == 17) + 0.5 * (f == 21)) for f in range(1, 61)]
    fb = check(trace(), run, proposals)
    (w,) = fb.windows
    # +2 at frame 20 is within 3 units; +4 at frame 21 is the first that is not.
    assert (w.start_frame, w.end_frame, fb.first_divergence) == (21, 60, 21)
    assert w.reasons == ("x", "state") and w.max_dx == 82 and w.max_dy == 0
    assert (w.retry_from, w.retry_to) == (13, 21)
    assert w.retry_frames[:2] == [17, 21] and sorted(w.retry_frames) == list(range(13, 22))  # none after the split
    assert w.uncertainty == pytest.approx((7 + 2 + 1.5) / 9) and w.first and not fb.reproduced


def test_windows_come_with_the_most_uncertain_first():
    run = trace(y={**{f: 9.0 for f in (15, 16)}, **{f: -9.0 for f in range(40, 44)}}, damage={57: 12.0})
    proposals = [proposal(f, 3.0 if 32 <= f <= 40 else 1.0) for f in range(1, 46)]
    fb = check(trace(), run, proposals)
    assert [w.start_frame for w in fb.windows] == [40, 15, 57]  # no proposal for the last: it ends the list
    assert [w.first for w in fb.windows] == [False, True, False] and fb.first_divergence == 15
    assert fb.windows[2].uncertainty is None and fb.windows[2].retry_frames == []
    assert fb.windows[2].reasons == ("damage",)


def test_short_quiet_gaps_join_two_spans():
    run = trace(y={20: 9.0, 24: 9.0, 29: 9.0})
    assert [(w.start_frame, w.end_frame) for w in check(trace(), run).windows] == [(20, 24), (29, 29)]
    apart = check(trace(), run, tolerance=idm.Tolerance(merge_gap=0)).windows
    assert [w.start_frame for w in apart] == [20, 24, 29]


def test_what_was_not_seen_is_no_difference_and_no_proof():
    blank = [idm.TracePoint(f) for f in range(1, 61)]
    fb = check(blank, trace())
    assert fb.windows == [] and not fb.reproduced and (fb.compared_frames, fb.unseen_frames) == (0, 60)
    fb = check(trace(), trace()[:30])  # the engine stopped half-way
    assert (fb.compared_frames, fb.unseen_frames) == (30, 30)
    assert check([idm.TracePoint(5, x=5.0)], [idm.TracePoint(5, x=math.nan)]).windows[0].reasons == ("x",)


def test_only_the_same_fighters_proposals_count():
    others = [proposal(f, 9.0, seat=1) for f in range(1, 61)] + [proposal(f, 9.0, source_id="m-2") for f in range(1, 61)]
    assert check(trace(), trace(y={20: 9.0}), others).windows[0].uncertainty is None
    with pytest.raises(ValueError, match="one frame"):
        check(trace() + trace()[:1], trace())


def test_feedback_survives_json():
    fb = check(trace(), trace(y={20: 9.0, 50: 9.0}), [proposal(f, 1.0) for f in range(1, 40)])
    assert len(fb.windows) == 2
    assert idm.VerificationFeedback.from_dict(json.loads(json.dumps(fb.to_dict()))) == fb


# ----------------------------------------------------------------------------- metrics


def test_metrics_on_small_known_cases():
    y = np.array([1, 0, 1, 0])
    assert idm.average_precision(np.array([0.9, 0.8, 0.7, 0.1]), y) == pytest.approx((1 + 2 / 3) / 2)
    assert idm.average_precision(np.full(4, 0.3), y) == pytest.approx(0.5)  # no ranking: the share of positives
    assert idm.average_precision(np.ones(3), np.zeros(3)) is None
    assert idm.macro_f1(np.array([0, 0, 0, 0]), np.array([0, 0, 0, 1])) == pytest.approx((6 / 7) / 2)
    assert idm.expected_calibration_error(np.array([0.8] * 5), np.array([1, 1, 1, 1, 0])) == pytest.approx(0)
    assert idm.expected_calibration_error(np.array([0.9] * 4), np.array([1, 0, 1, 0])) == pytest.approx(0.4)
    assert 0.2 < idm.best_f1_threshold(np.array([0.1, 0.2, 0.3, 0.4]), np.array([0, 0, 1, 1])) <= 0.3


def test_the_prior_scores_as_it_must():
    data = dataset(400)
    prior = idm.Prior.fit(data)
    s = idm.score(prior.predict(400), data, (0.0,) * 5)
    stored = data["stored"]
    assert s["stick"]["accuracy_9"] == pytest.approx(np.bincount(data["stick_9"][stored]).max() / stored.sum())
    share = data["buttons"][stored, 0].mean()
    assert s["buttons"]["jump"]["pr_auc"] == pytest.approx(share)
    assert s["buttons"]["jump"]["f1"] == pytest.approx(2 * share / (1 + share))  # always pressing


def test_calibration_cools_what_is_too_sure():
    rng = np.random.default_rng(0)
    data = dataset(3000)
    raw = np.zeros((3000, idm.OUTPUTS))
    out = idm.split_outputs(raw)
    guess = np.where(rng.random(3000) < 0.6, data["state"], rng.integers(0, 6, 3000))
    out["state"][np.arange(3000), guess] = 12  # quite sure, and right in two of three
    calibration = idm.fit_calibration(raw, data)
    before, after = (idm.score(c.apply(raw), data)["state"] for c in (idm.Calibration(), calibration))
    assert calibration.state > 2 and before["accuracy"] == after["accuracy"] and after["ece"] < 0.05 < before["ece"]


# ------------------------------------------------------------------------- the borders


def test_the_module_works_without_pytorch():
    code = "import sys; sys.modules['torch'] = None; import smash_vl.m3.inverse_dynamics as m; print(m.window_frames(9, 'causal'))"
    env = {**os.environ, "PYTHONPATH": str(SRC)}
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "(4, 5, 6, 7, 8)"


def test_no_reader_knows_this_module():
    for path in (SRC / "smash_vl" / "readers").glob("*.py"):
        assert "inverse_dynamics" not in path.read_text(encoding="utf-8"), path.name


def test_pytorch_loss_equals_the_numpy_one_and_ignores_the_mask():
    torch = pytest.importorskip("torch")
    data, raw = dataset(), outputs(60)
    want = idm.loss_parts(raw, data)["total"]
    grads = []
    for d in (data, garbage_where_unstored(data, 1.0, 3, 1)):
        x = torch.tensor(raw, requires_grad=True)
        loss = idm.torch_loss(x, idm._tensors(d))
        loss.backward()
        assert loss.item() == pytest.approx(want, rel=1e-5)
        grads.append(x.grad.numpy())
    assert np.array_equal(*grads)
    assert (grads[0][~data["stored"], len(idm.STATES) :] == 0).all() and (grads[0][data["stored"]] != 0).any()


def test_training_exports_a_model_that_opencv_runs_alike(tmp_path):
    pytest.importorskip("torch")
    splits = {s: dataset(40, i, f"m-{i + 1}") for i, s in enumerate(("train", "val", "test"))}
    info = idm.train(splits, tmp_path, "causal", idm.TrainConfig(epochs=2, batch=16, threads=1))
    assert info["opencv_check"]["max_abs_error"] < 1e-3 and info["window"] == [-5, -4, -3, -2, -1]
    rows = idm.read_proposals(tmp_path / "causal_test_proposals.jsonl")
    assert len(rows) == 40 and {r.window_mode for r in rows} == {"causal"}
    raw = idm.predict_onnx(tmp_path / "causal.onnx", splits["test"]["crops"][:3], splits["test"]["context"][:3])
    again = idm.propose(raw, {k: v[:3] for k, v in splits["test"].items()}, "causal", idm.Calibration(**info["calibration"]))
    assert again[0].stick_probs == pytest.approx(rows[0].stick_probs, abs=1e-3)
    with pytest.raises(ValueError, match="before"):
        idm.train({**splits, "val": splits["test"], "test": splits["val"]}, tmp_path, "causal")
