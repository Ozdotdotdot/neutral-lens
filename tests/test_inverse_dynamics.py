"""Pillar 2: states, masks, windows, and the verifier's interface. Synthetic data; PyTorch is optional."""

from __future__ import annotations

import csv
import inspect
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
from smash_vl.eval.stage_camera import StageCamera, StageMap
from smash_vl.geometry import ScreenGeometry
from smash_vl.schema import Observation

SRC = pathlib.Path(__file__).resolve().parents[1] / "src"


def outputs(rows: int, seed: int = 0) -> np.ndarray:
    raw = np.random.default_rng(seed).normal(0, 1.5, (rows, idm.OUTPUTS))
    idm.split_outputs(raw)["stick_xy"][:] = np.tanh(idm.split_outputs(raw)["stick_xy"])
    return raw


def dataset(rows: int = 60, seed: int = 0, match: str = "m-1", mode: str = "causal") -> dict[str, np.ndarray]:
    """Random inputs of which about a third was not stored."""
    rng = np.random.default_rng(seed)
    stored = rng.random(rows) < 0.67
    command = rng.integers(0, 32, rows).astype(np.uint32) * stored
    stick = rng.integers(-127, 128, (rows, 2)).astype(np.int8) * stored[:, None]
    t = idm.ActionTargets.from_commands(command, stick, stored)
    return {
        "crops": rng.integers(0, 256, (rows, *idm.crop_shape(mode))).astype(np.uint8),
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


def test_the_wide_window_holds_exactly_its_six_frames():
    assert idm.WINDOW_OFFSETS["offline_vod"] == (-2, 0, 2, 4, 6, 8)
    assert idm.window_frames(100, "offline_vod") == (98, 100, 102, 104, 106, 108)
    assert idm.anchor_frame(100, "offline_vod") == 100 and idm.crop_shape("offline_vod") == (6, 64, 64)
    assert tuple(idm.WINDOW_OFFSETS) == idm.WINDOW_MODES
    assert idm.FIRST_MODES == ("causal", "offline_bidir")  # what `extract_match` cuts by default has not changed
    with pytest.raises(ValueError, match="window mode"):
        idm.anchor_frame(100, "live")


def test_frame_differences_are_against_the_picture_before_and_the_first():
    crops = np.random.default_rng(0).random((2, 6, 4, 4)).astype(np.float32)
    old, new = idm.frame_channels(crops), idm.frame_channels(crops, "steps_and_first")
    assert old.shape[1] == 11 == idm.channel_count("offline_vod", "steps")
    assert new.shape[1] == 15 == idm.channel_count("offline_vod", "steps_and_first")
    assert idm.channel_count("causal", "steps") == 9  # the network of the first pilot
    assert np.array_equal(new[:, :11], old) and np.array_equal(old[:, :6], crops - 0.5)
    for k in range(1, 6):
        assert np.array_equal(old[:, 5 + k], crops[:, k] - crops[:, k - 1])
    for k in range(2, 6):
        assert np.array_equal(new[:, 9 + k], crops[:, k] - crops[:, 0])
    still = idm.frame_channels(np.repeat(crops[:, :1], 6, axis=1), "steps_and_first")
    assert not still[:, 6:].any()
    with pytest.raises(ValueError, match="wrap"):
        idm.frame_channels((crops * 255).astype(np.uint8))
    with pytest.raises(ValueError, match="motion"):
        idm.frame_channels(crops, "flow")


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


def test_the_wide_window_is_cut_from_its_frames_on_the_same_actions(rendered):
    config = idm.ExtractConfig(sites=4, blocks=2)
    before, old = idm.extract_match(rendered, FixedCamera(), config)
    data, stats = idm.extract_match(rendered, FixedCamera(), config, idm.WINDOW_MODES)
    vod = data["offline_vod"]
    assert stats["crops"] == len(vod["frame"]) > 10 and vod["crops"].shape[1:] == (6, 64, 64)
    seen = np.rint(vod["crops"].mean(axis=(2, 3)) / 2).astype(int)
    for f, frames in zip(vod["frame"].tolist(), seen.tolist()):
        assert frames == [f - 2, f, f + 2, f + 4, f + 6, f + 8]
    assert np.array_equal(vod["context"], data["offline_bidir"]["context"])  # both stand at the action's own frame
    # The two older modes are what they were, less the cameras at the very end that cannot show frame f + 8.
    n = len(vod["frame"])
    assert stats["cameras"] <= old["cameras"]
    for mode in idm.FIRST_MODES:
        assert all(np.array_equal(data[mode][k], before[mode][k][:n], equal_nan=k == "stick_xy") for k in before[mode])


def test_windows_of_two_cameras_may_share_pictures(rendered):
    config = idm.ExtractConfig(sites=4, blocks=1, spacing=15)  # the first windows end at c + 15, the next begin at c' - 4
    data = idm.extract_match(rendered, FixedCamera(), config, ("offline_vod",))[0]["offline_vod"]
    seen = np.rint(data["crops"].mean(axis=(2, 3)) / 2).astype(int)
    assert len(seen) > 12 and np.array_equal(seen, data["frame"][:, None] + np.array(idm.WINDOW_OFFSETS["offline_vod"]))


def test_a_carried_camera_is_the_one_that_took_the_later_picture():
    rng = np.random.default_rng(0)
    points = np.c_[rng.uniform(-90, 90, 500), rng.uniform(-30, 70, 500), rng.uniform(-40, 10, 500)]

    def taken(camera: StageCamera) -> np.ndarray:
        """One soft dot per point of the map, so each keeps its look and moves with its own depth."""
        picture = np.full((720, 1280), 20, np.float32)
        for i, (u, v) in enumerate(camera.project(points)):
            if 0 <= u < 1280 and 0 <= v < 720:
                x, y = np.meshgrid(np.arange(max(0, int(u) - 9), min(1280, int(u) + 10)), np.arange(max(0, int(v) - 9), min(720, int(v) + 10)))
                picture[y, x] += (60 + i % 7 * 20) * np.exp(-((x - u) ** 2 + (y - v) ** 2) / 12)
        return np.clip(picture, 0, 255).astype(np.uint8)

    stage = StageMap(points, np.ones((500, 128)), np.arange(500), focal=1000, pitch=0.0)
    first, later = StageCamera(0, 20, 200, 0, 0, 0, 1000), StageCamera(5, 22, 194, 0.01, 0, 0, 1000)
    found = idm.carry_camera(stage, first, taken(first), taken(later))
    where = np.array([[0.0, 8.0], [-60.0, 30.0], [50.0, 0.0]])
    off = lambda camera: np.linalg.norm(camera.project(where) - later.project(where), axis=1)  # noqa: E731
    assert off(first).min() > 10 and off(found).max() < 1
    assert idm.carry_camera(stage, first, taken(first), np.full((720, 1280), 20, np.uint8)) is None  # nothing to follow


def test_every_action_gets_the_camera_of_its_own_anchor_and_never_a_later_one(rendered, monkeypatch):
    asked = []

    def carry(stage_map, camera, before, after):
        start, end = (round(float(g.mean()) / 2) for g in (before, after))
        asked.append((start, end))
        return None if end == start + 7 else StageCamera(0, 20, 200 - end, 0, 0, 0, 1000)

    monkeypatch.setattr(idm, "carry_camera", carry)
    config = idm.ExtractConfig(sites=4, blocks=2, noise=(0.0, 0.0), carry=True)
    data, stats = idm.extract_match(rendered, FixedCamera(), config)
    starts = {a for a, _ in asked}
    zoom = idm.CONTEXT.index("zoom")
    for mode in idm.FIRST_MODES:
        for f, context in zip(data[mode]["frame"].tolist(), data[mode]["context"]):
            anchor = idm.anchor_frame(f, mode)
            assert context[zoom] == pytest.approx(1000 / (200 - (0 if anchor in starts else anchor)) / 10)
    # The action 7 frames after the camera is lost for both modes, though causal mode could still show it.
    assert stats["camera_lost"] and {min(f - c for c in starts if c < f) for f in data["causal"]["frame"].tolist()} == {1, 4}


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


def test_a_dataset_with_other_frames_in_its_window_is_refused(tmp_path, monkeypatch):
    wide = dataset(6, mode="offline_vod")
    idm.save_dataset(tmp_path / "v.npz", [wide], "offline_vod")
    assert idm.load_dataset([tmp_path / "v.npz"], "offline_vod")["crops"].shape == (6, 6, 64, 64)
    with pytest.raises(ValueError, match="not those of"):
        idm.save_dataset(tmp_path / "x.npz", [wide], "causal")
    old = {k: v for k, v in dataset(6).items()}  # a file of the first pilot does not say which frames it has
    np.savez(tmp_path / "old.npz", window_mode=np.array("causal"), **old)
    assert len(idm.load_dataset([tmp_path / "old.npz"], "causal")["frame"]) == 6
    monkeypatch.setitem(idm.WINDOW_OFFSETS, "offline_vod", (-2, 0, 2, 4, 6, 7))
    with pytest.raises(ValueError, match="holds the frames"):
        idm.load_dataset([tmp_path / "v.npz"], "offline_vod")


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


def test_with_several_stages_the_time_order_holds_within_each():
    splits = {"train": ["m-1", "m-7"], "val": ["m-2", "m-8"], "test": ["m-3", "m-9"]}
    stage_of = {"m-1": "a", "m-2": "a", "m-3": "a", "m-7": "b", "m-8": "b", "m-9": "b"}
    idm.check_match_splits(splits, (), stage_of)
    with pytest.raises(ValueError, match="before"):
        idm.check_match_splits(splits)  # as one stage, m-7 is after m-3
    with pytest.raises(ValueError, match="on stage b"):
        idm.check_match_splits({**splits, "train": ["m-1", "m-9"], "test": ["m-3", "m-7"]}, (), stage_of)
    with pytest.raises(ValueError, match="held-out"):
        idm.check_match_splits(splits, ["m-9"], stage_of)


def test_each_stage_brings_its_own_map_and_width(rendered, tmp_path, monkeypatch):
    rows = []
    for i, stage in ((7, "a"), (8, "b")):
        meta = tmp_path / f"{i}.json"
        meta.write_text(json.dumps({"match_id": f"m-{i}", "stage_id": stage, "split": "pool", "status": "verified"}))
        files = {k: str(getattr(rendered, k)) for k in ("video", "timing", "state", "labels")}
        rows.append({"match_id": f"m-{i}", "stage_id": stage, "meta": str(meta), **files})
    stages = {"a": {"stage_map": "map-a", "ledge_x": 79.99}, "b": {"stage_map": "map-b", "ledge_x": 93.67}}
    data = {"stages": stages, "allowed_split": "pool", "forbidden": [], "splits": {"train": rows}}
    (tmp_path / "m.json").write_text(json.dumps(data))
    loaded = []
    monkeypatch.setattr(StageMap, "load", classmethod(lambda cls, path: loaded.append(path) or FixedCamera()))
    monkeypatch.setattr(idm, "check_ignored", lambda path: None)
    out = tmp_path / "out"
    try:
        umask = os.umask(0o077)
        idm.main(["extract", "--manifest", str(tmp_path / "m.json"), "--split", "train", "--sites", "4", "--actions", "1", "5", "--out", str(out)])
    finally:
        os.umask(umask)
    assert loaded == ["map-a", "map-b"]
    both = idm.load_dataset(sorted(out.glob("*__causal.npz")), "causal")
    width = both["context"][:, [idm.CONTEXT.index("to_left_ledge"), idm.CONTEXT.index("to_right_ledge")]].sum(axis=1) * 50
    assert set(both["stage_id"]) == {"a", "b"}
    for stage, want in (("a", 79.99), ("b", 93.67)):
        assert width[both["stage_id"] == stage] == pytest.approx(want, abs=1e-3)
    (tmp_path / "m.json").write_text(json.dumps({**data, "stages": {"a": stages["a"]}}))
    monkeypatch.undo()
    with pytest.raises(ValueError, match="does not describe"):
        idm.load_manifest(tmp_path / "m.json")


def test_a_dataset_from_one_stage_days_still_loads(tmp_path):
    data = dataset(12)
    idm.save_dataset(tmp_path / "old.npz", [data], "causal")
    idm.save_dataset(tmp_path / "new.npz", [{**data, "stage_id": np.array(["0x3"] * 12)}], "causal")
    both = idm.load_dataset([tmp_path / "old.npz", tmp_path / "new.npz"], "causal")
    assert both["stage_id"].tolist() == [""] * 12 + ["0x3"] * 12 and np.array_equal(both["crops"][12:], data["crops"])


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


def tied_inputs(rows: int, seed: int) -> dict[str, np.ndarray]:
    """Like the real ones: a direction or a button, hardly ever neither, and a grab always with its shield."""
    data, rng = dataset(rows, seed), np.random.default_rng(seed + 100)
    stored = data["stored"]
    way = np.where(rng.random(rows) < 0.5, 0, rng.integers(1, 9, rows))
    buttons = np.zeros((rows, 5), np.int8)
    buttons[np.arange(rows), rng.integers(1, 4, rows)] = (way == 0) | (rng.random(rows) < 0.1)
    buttons[rng.random(rows) < 0.03] = [0, 0, 0, 1, 1]
    data["stick_9"] = np.where(stored, way, -1).astype(np.int8)
    data["buttons"] = np.where(stored[:, None], buttons, -1).astype(np.int8)
    return data


def test_the_coupling_makes_whole_inputs_as_common_as_they_are():
    data = tied_inputs(6000, 0)
    prior, stored = idm.Prior.fit(data), data["stored"]
    p = prior.predict(1)
    apart, tied = (idm.whole_inputs(p["stick_9"], p["buttons"], c)[0] for c in ((), prior.coupling))
    neutral = idm._whole_index(np.array([0]), np.zeros((1, 5), int))[0]
    grab = idm._whole_index(np.array([0, 0]), np.array([[0, 0, 0, 0, 1], [0, 0, 0, 1, 1]]))
    assert apart.sum() == pytest.approx(1) and tied.sum() == pytest.approx(1) and len(tied) == 9 * 32
    want = np.bincount(idm._whole_index(data["stick_9"][stored], data["buttons"][stored]), minlength=288) / stored.sum()
    assert np.abs(tied - want).max() < 0.005 and np.abs(apart - want).max() > 0.15
    assert apart[neutral] > 0.15 and tied[neutral] < 0.003  # what never happens was the first guess
    assert tied[grab[0]] < 1e-3 < tied[grab[1]] and (tied[apart > 0] > 0).all()
    assert not idm.fit_coupling(np.zeros(0, int), np.zeros((0, 5), int)).any()


def test_val_decides_how_strongly_the_coupling_counts():
    train, val = tied_inputs(6000, 0), tied_inputs(3000, 1)
    prior, raw = idm.Prior.fit(train), np.zeros((3000, idm.OUTPUTS))
    idm.split_outputs(raw)["stick_9"][:] = np.log(prior.stick_9)
    idm.split_outputs(raw)["buttons"][:] = [math.log((q + 1e-6) / (1 - q + 1e-6)) for q in prior.buttons]
    fitted, plain = idm.fit_calibration(raw, val, prior.coupling), idm.fit_calibration(raw, val)
    tie = np.array(prior.coupling)
    strength = np.array(fitted.coupling)[tie != 0] / tie[tie != 0]
    assert plain.coupling == () and np.ptp(strength) < 1e-9 and 0.8 < strength[0] <= 1.2
    assert plain.thresholds == fitted.thresholds and plain.stick_9 == fitted.stick_9
    result = idm.evaluate(raw, val, prior, fitted)
    assert result["model"]["whole_input"]["top_1"] > result["whole_input_uncoupled"]["top_1"] + 0.1
    assert result["prior_whole"]["top_1"] > result["prior"]["whole_input"]["top_1"] + 0.1
    for part in ("stick", "buttons", "state"):  # the parts do not feel it
        assert result["model"][part] == idm.score(plain.apply(raw), val, plain.thresholds)[part]
    unrelated = dataset(3000, 5)
    weak = idm.fit_calibration(outputs(3000), unrelated, prior.coupling).coupling
    assert weak == () or abs(np.array(weak)[tie != 0] / tie[tie != 0]).max() < 0.3
    row = {"frame": [9], "seat": [0], "t": [0.0], "match_id": ["m-1"]}
    first, other = (idm.propose(raw[:1], row, "causal", c)[0] for c in (fitted, plain))
    assert other.top_k_actions[0].buttons == () and other.top_k_actions[0].stick == "neutral"
    assert first.top_k_actions[0].stick == "neutral" and first.top_k_actions[0].buttons and first.entropy < other.entropy
    assert first.button_probs == other.button_probs and first.stick_probs == other.stick_probs


def test_scores_are_given_per_stage():
    data = {**dataset(90), "stage_id": np.repeat(["a", "b"], 45)}
    raw, prior = outputs(90), idm.Prior.fit(data)
    result = idm.evaluate(raw, data, prior, idm.Calibration())
    only = {k: v[45:] for k, v in data.items()}
    assert set(result["per_stage"]) == {"a", "b"}
    assert result["per_stage"]["b"] == idm.score(idm.Calibration().apply(raw[45:]), only)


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


# ------------------------------------------------------------- from video, end to end

WIDTH = 800.0  # of the stage in pixels: five per stage unit
PLACE = idm.VideoPlacement(ledge_x=80.0)


def row(frame: int, name: str, value, *, side: str = "global", status: str | None = None, confidence: float = 0.9) -> Observation:
    status = status or ("ok" if value else "unknown")
    return Observation(frame, frame / 60, None, side, name, value, confidence if value else None, status, "", "fake")


def seen_at(frame: int, left, right, *, stage: bool = True, sure: float = 0.9) -> list[Observation]:
    """Tracker rows of one picture: the stage from 240 to 1040 at height 500, and each fighter, or `None`."""
    ledges = {"left_ledge": [240.0, 500.0], "right_ledge": [240.0 + WIDTH, 500.0], "deck_y": 500.0, "stage_width_px": WIDTH}
    out = [row(frame, "stage_ledges", ledges if stage else None, confidence=sure)]
    for side, at in (("left", left), ("right", right)):
        out.append(row(frame, "fighter_pos", at and {"x": at[0], "y": at[1], "offscreen": len(at) > 2}, side=side))
    return out


class ScriptedReader:
    """Stands in for the tracker: it must look at every sampled picture, and answers from a list."""

    geometry = ScreenGeometry.full()

    def __init__(self, script):
        self.script, self.frames = script, []

    def observe(self, frames, *, source_id=None):
        for frame, _, picture in frames:
            assert picture.shape == (720, 1280, 3)
            self.frames.append(frame)
            yield from self.script(frame)


class SpyModel:
    """Remembers what it is fed. Its answer is `up` with a jump, always."""

    def __init__(self, mode: str = "offline_vod"):
        self.crops, self.context = [], []
        self.model = idm.ProposalModel(self.run, mode, version="spy")

    def run(self, crops, context):
        self.crops += list(crops)
        self.context += list(context)
        raw = np.zeros((len(crops), idm.OUTPUTS))
        idm.split_outputs(raw)["stick_9"][:, idm.STICK_9.index("up")] = 9
        idm.split_outputs(raw)["buttons"][:, 0] = 9
        return raw


@pytest.fixture(scope="module")
def flat_video(tmp_path_factory) -> pathlib.Path:
    """100 frames; the brightness of frame v is 2 v. Lossless."""
    path = tmp_path_factory.mktemp("video") / "flat.avi"
    video = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"), 60, (1280, 720))
    for v in range(100):
        video.write(np.full((720, 1280, 3), 2 * v, np.uint8))
    video.release()
    return path


def test_tracker_rows_place_the_crop_and_give_the_place():
    (k,) = idm.tracked_frames(seen_at(8, (640, 420), (740, 400)), PLACE)
    left, right = (idm.place_crop([k], 8, seat, "offline_vod", PLACE) for seat in (0, 1))
    # 420 is 80 pixels, so 16 units, above the deck: the feet stand on it. The crop's middle is 8 units above them.
    assert left.px_per_unit == 5 and left.centre.tolist() == [640, 460] and right.centre.tolist() == [740, 440]
    assert left.context * 100 == pytest.approx([0, 0, 80, 80, 20, 4, 100, 50], abs=1e-4)
    assert right.context * 100 == pytest.approx([20, 4, 100, 60, -20, -4, 100, 50], abs=1e-4)
    # The same numbers as from telemetry through `context_vector`: one meaning of the context in training and use.
    assert np.array_equal(left.context, idm.context_vector(np.array([0.0, 0.0]), np.array([20.0, 4.0]), 80.0, 5.0))


def test_a_frame_between_two_pictures_lies_between_them_unless_that_is_the_future():
    tracked = idm.tracked_frames(seen_at(8, (600, 400), None) + seen_at(12, (640, 440), None), PLACE)
    assert idm.place_crop(tracked, 9, 0, "offline_vod", PLACE).centre.tolist() == [610, 450]
    assert idm.place_crop(tracked, 10, 0, "causal", PLACE).centre.tolist() == [600, 440]  # frame 12 is not known yet
    assert idm.place_crop(tracked, 12, 0, "causal", PLACE).centre.tolist() == [600, 440]
    assert idm.place_crop(tracked, 13, 0, "causal", PLACE).centre.tolist() == [640, 480]
    assert idm.place_crop(tracked, 13, 0, "offline_vod", PLACE) == "no tracked picture"
    assert idm.place_crop(tracked, 7, 0, "offline_vod", PLACE) == "no tracked picture"
    assert idm.place_crop(tracked, 20, 0, "causal", PLACE) == "no tracked picture"
    far = idm.tracked_frames(seen_at(8, (600, 400), None) + seen_at(15, (640, 440), None), PLACE)
    assert idm.place_crop(far, 10, 0, "offline_vod", PLACE) == "no tracked picture"


def test_what_the_tracker_does_not_know_is_not_guessed():
    def why(rows, frame=8, seat=0):
        return idm.place_crop(idm.tracked_frames(rows, PLACE), frame, seat, "offline_vod", PLACE)

    here = (640, 420)
    assert why(seen_at(8, None, here)) == "fighter unknown"
    assert why(seen_at(8, here, here, stage=False)) == "stage unknown"
    assert why(seen_at(8, here, here, sure=0.1)) == "stage width only assumed"
    assert why(seen_at(8, (*here, True), here)) == "fighter off screen"
    assert why(seen_at(8, (640, 719), here)) == "fighter outside the picture"
    # Known before and after is needed: a fighter who is lost in between is not there half-way.
    assert why(seen_at(8, here, here) + seen_at(12, None, here), 10) == "fighter unknown"
    assert why(seen_at(8, here, here, stage=False) + seen_at(12, here, here), 10) == "stage unknown"
    # A lost opponent is no reason to be silent. The context says that nobody was seen, not where.
    alone = why(seen_at(8, here, None))
    assert alone.context[idm.CONTEXT.index("opponent_seen")] == 0 and not alone.context[4:6].any()
    # A value under a status that calls it unknown is not used.
    rows = seen_at(8, here, here)
    rows[1].status = "unknown"
    assert why(rows) == "fighter unknown"


def test_a_single_missed_picture_is_bridged_but_not_two_and_not_the_future():
    a, b = (600, 400), (640, 440)

    def placed(rows, frame=12, mode="offline_vod"):
        return idm.place_crop(idm.tracked_frames(rows, PLACE), frame, 0, mode, PLACE)

    fighter_lost = seen_at(8, a, None) + seen_at(12, None, None) + seen_at(16, b, None)
    assert placed(fighter_lost).centre.tolist() == [620, 460]
    assert placed(fighter_lost, 10).centre.tolist() == [610, 450]  # between two pictures, one of them blank
    assert placed(fighter_lost, 13, "causal") == "fighter unknown"  # frame 16 is not known yet
    for bad in ({"stage": False}, {"sure": 0.1}):
        stage_lost = seen_at(8, a, None) + seen_at(12, a, None, **bad) + seen_at(16, b, None)
        assert placed(stage_lost).px_per_unit == 5
    twice = seen_at(8, a, None) + seen_at(12, None, None) + seen_at(16, None, None) + seen_at(20, b, None)
    assert placed(twice) == "fighter unknown"
    assert placed(seen_at(8, a, None) + seen_at(12, None, None)) == "fighter unknown"
    # Off the screen is an answer, not a miss.
    away = seen_at(8, a, None) + seen_at(12, (*a, True), None) + seen_at(16, b, None)
    assert placed(away) == "fighter off screen"


def test_a_flow_carried_stage_gives_proposals_until_it_is_too_unsure(flat_video):
    """Neither ledge is in view from frame 8 on. The stage is as good as its confidence, whatever is visible."""

    def script(frame):
        rows = seen_at(frame, (640, 420), (740, 400), sure=0.9 if frame < 8 else 0.5 * 0.985 ** (frame - 8))
        if frame >= 8:
            rows[0].value["visible"], rows[0].why = {"left": False, "right": False}, "flow-carried stage"
        return rows

    spy = SpyModel()
    out = idm.propose_from_video(flat_video, ScriptedReader(script), spy.model, source_id="m")
    asked = {a.frame for a in out.abstentions if "window" not in a.abstained}
    assert {p.frame for p in out.proposals} >= set(range(8, 68, 4)) and asked == set(range(72, 92, 4))
    assert {a.abstained for a in out.abstentions if a.frame in asked} == {"stage width only assumed"}
    assert all(c[idm.CONTEXT.index("x")] == pytest.approx(0, abs=1e-6) for c in spy.context[::2])


def test_a_video_gives_a_proposal_or_an_abstention_for_every_fighter_and_frame(flat_video, tmp_path):
    def script(frame):
        return seen_at(frame, None if 40 <= frame < 60 else (500 + frame, 420), (700, 420), stage=frame < 80)

    reader, spy = ScriptedReader(script), SpyModel()
    found = idm.propose_from_video(flat_video, reader, spy.model, source_id="v-1", placement=PLACE)
    assert reader.frames == list(range(0, 100, 4))
    asked = {(f, seat) for f in reader.frames for seat in (0, 1)}
    given = [(p.frame, p.seat) for p in found.proposals]
    silent = {(a.frame, a.seat): a.abstained for a in found.abstentions}
    assert set(given) | set(silent) == asked and len(given) + len(silent) == len(asked)
    assert {f for f, seat in given if seat == 1} == set(range(4, 80, 4))
    assert {f for f, seat in given if seat == 0} == set(range(4, 80, 4)) - set(range(40, 60, 4))
    assert silent[0, 0] == silent[92, 1] == "window leaves the video" and silent[44, 0] == "fighter unknown"
    assert silent[84, 0] == "fighter unknown" or silent[84, 0] == "stage unknown"
    assert found.coverage == len(given) / 50 and sum(found.summary()["abstained"].values()) == len(silent)
    # The very pictures: f - 2, f, f + 2, f + 4, f + 6, f + 8.
    seen = np.rint(np.array(spy.crops).mean(axis=(2, 3)) / 2).astype(int)
    assert np.array_equal(seen, np.array([f for f, _ in given])[:, None] + (-2, 0, 2, 4, 6, 8))
    for (f, seat), context in zip(given, spy.context):
        assert context[0] * 100 == pytest.approx(((500 + f if seat == 0 else 700) - 640) / 5, abs=1e-4)
    p = found.proposals[0]
    assert (p.source_id, p.window_mode, p.state_frame, p.model_version) == ("v-1", "offline_vod", p.frame, "spy")
    assert p.top_k_actions[0].stick == "up" and "jump" in p.top_k_actions[0].buttons and p.t == pytest.approx(p.frame / 60, abs=1e-3)
    found.write(tmp_path / "p.jsonl")
    assert idm.VideoProposals.read(tmp_path / "p.jsonl") == idm.VideoProposals(found.proposals, sorted(found.abstentions, key=lambda a: (a.frame, a.seat)))


def test_a_video_can_be_asked_for_frames_that_were_not_tracked(flat_video):
    spy = SpyModel("causal")
    found = idm.propose_from_video(
        flat_video, ScriptedReader(lambda f: seen_at(f, (500 + f, 420), None)), spy.model, source_id="v", action_frames=[30, 31, 200], placement=PLACE
    )  # fmt: skip
    assert [(p.frame, p.seat) for p in found.proposals] == [(30, 0), (31, 0)]
    assert np.rint(np.array(spy.crops).mean(axis=(2, 3)) / 2).astype(int).tolist() == [[25, 26, 27, 28, 29], [26, 27, 28, 29, 30]]
    assert [c[0] * 500 + 640 for c in spy.context] == pytest.approx([528, 528], abs=1e-2)  # the last picture before the action
    assert {(a.frame, a.abstained) for a in found.abstentions} >= {(200, "window leaves the video"), (30, "fighter unknown")}


def test_nothing_tracked_gives_only_abstentions(flat_video):
    spy = SpyModel()
    found = idm.propose_from_video(flat_video, ScriptedReader(lambda f: seen_at(f, None, None, stage=False)), spy.model, source_id="v")
    assert found.proposals == [] and len(found.abstentions) == 50 and found.coverage == 0 and spy.crops == []
    assert idm.propose_from_observations(flat_video, [], spy.model, source_id="v").summary()["asked"] == 0


def test_a_video_at_another_speed_is_refused(tmp_path):
    video = cv2.VideoWriter(str(tmp_path / "slow.avi"), cv2.VideoWriter_fourcc(*"FFV1"), 30, (64, 36))
    for _ in range(20):
        video.write(np.zeros((36, 64, 3), np.uint8))
    video.release()
    with pytest.raises(ValueError, match="pictures per second"):
        idm.propose_from_observations(tmp_path / "slow.avi", [], SpyModel().model, source_id="v")


def test_rows_without_an_answer_count_as_wrong_and_not_as_grounded():
    data = dataset(200)
    data["state"][:] = 0  # `grounded`, which is also where the zeros of an empty row have their maximum
    p = idm.Calibration().apply(outputs(200))
    p["state"][:] = np.eye(len(idm.STATES))[0]
    rows = idm.propose(outputs(200), data, "causal")
    half = [r for r in rows if r.frame % 2]
    q, covered = idm.align_proposals(half, data["frame"], data["seat"])
    assert covered.sum() == 100 and not q["stick_9"][~covered].any()
    assert q["buttons"][covered] == pytest.approx(p["buttons"][covered])
    q["state"] = p["state"]
    s = idm.score(q, data, covered=covered)
    assert s["state"]["accuracy"] == 0.5 and s["state"]["ece"] is None and s["stick"]["mae"] is None
    only = idm.score({k: v[covered] for k, v in q.items()}, {k: v[covered] for k, v in data.items()})
    stored = data["stored"]
    share = (stored & covered).sum() / stored.sum()
    assert s["stick"]["accuracy_9"] == pytest.approx(only["stick"]["accuracy_9"] * share)
    assert s["whole_input"]["top_20"] == pytest.approx(only["whole_input"]["top_20"] * share)
    assert idm.score(p, data) == idm.score(p, data, covered=np.ones(200, bool))
    # Presses in rows without an answer are misses, even at a threshold of 0.
    nothing = idm.score(q, data, (0.0,) * 5, covered=np.zeros(200, bool))
    assert nothing["buttons"]["jump"]["f1"] == 0 and nothing["buttons"]["jump"]["positives"] == s["buttons"]["jump"]["positives"]


def test_the_way_from_video_has_no_door_for_telemetry():
    for function in (idm.propose_from_video, idm.propose_from_observations, idm.place_crop, idm.tracked_frames):
        source = inspect.getsource(function)
        for word in ("StageMap", "load_truth", "read_timing", "np.load", "PairedMatch", ".locate("):
            assert word not in source, (function.__name__, word)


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


def test_integer_floor_damage_tolerance_and_backward_compatibility():
    # Exact helper residuals under integer_floor=True vs default integer_floor=False.
    assert idm.damage_residual(134.0, 134.83, integer_floor=True) == 0.0
    assert idm.damage_residual(134.0, 134.0, integer_floor=True) == 0.0
    assert idm.damage_residual(134.0, 133.95, integer_floor=True) == pytest.approx(0.05)
    assert idm.damage_residual(134.0, 135.25, integer_floor=True) == pytest.approx(0.25)
    assert idm.damage_residual(134.0, 133.80, integer_floor=True) == pytest.approx(0.20)
    assert math.isnan(idm.damage_residual(134.0, math.nan, integer_floor=True))
    assert idm.damage_residual(134.0, 134.83, integer_floor=False) == pytest.approx(0.83)
    assert idm.damage_residual(134.0, 134.83) == pytest.approx(0.83)

    # Tolerance(damage=0.15, damage_integer_floor=True) in verify().
    floor_tol = idm.Tolerance(damage=0.15, damage_integer_floor=True)
    assert idm.Tolerance().damage_integer_floor is False
    seen = trace(damage={f: 134.0 for f in range(1, 61)})
    assert check(seen, trace(damage={f: 134.83 for f in range(1, 61)}), tolerance=floor_tol).reproduced
    assert check(seen, trace(damage={f: 133.95 for f in range(1, 61)}), tolerance=floor_tol).reproduced

    bad_hi = check(seen, trace(damage={f: 134.83 if f != 20 else 135.25 for f in range(1, 61)}), tolerance=floor_tol)
    assert not bad_hi.reproduced and bad_hi.first_divergence == 20 and bad_hi.windows[0].reasons == ("damage",)

    bad_lo = check(seen, trace(damage={f: 134.83 if f != 25 else 133.80 for f in range(1, 61)}), tolerance=floor_tol)
    assert not bad_lo.reproduced and bad_lo.first_divergence == 25 and bad_lo.windows[0].reasons == ("damage",)

    bad_nan = check([idm.TracePoint(5, damage=134.0)], [idm.TracePoint(5, damage=math.nan)], tolerance=floor_tol)
    assert not bad_nan.reproduced and bad_nan.windows[0].reasons == ("damage",)

    # Default damage_integer_floor=False keeps original strict behavior.
    strict = check(seen, trace(damage={f: 134.83 for f in range(1, 61)}))
    assert not strict.reproduced and strict.first_divergence == 1 and strict.windows[0].reasons == ("damage",)


def test_local_status_and_screen_constants_match_canonical_sources():
    from smash_vl.eval import paired_ingest
    from smash_vl.m3 import eval_m3
    from smash_vl.readers import tracking

    assert idm.GUARD_STATUS == paired_ingest.GUARD_STATUS
    assert idm.STANDBY == paired_ingest.STANDBY
    assert idm.DEAD_STATUS == eval_m3.DEAD_STATUS
    assert idm.SCREEN == tracking.SCREEN
    assert idm.SIDES == tracking.SIDES
    assert idm.HUD_BOXES == tracking.HUD_BOXES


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


def test_shifted_crops_move_as_one_window_and_nothing_else_moves():
    data = dataset(3)
    out = idm.shift_crops(data, np.array([[0, 0], [2, 0], [-1, 3]]))
    crops, moved = data["crops"], out["crops"]
    assert np.array_equal(moved[0], crops[0]) and moved.dtype == np.uint8
    assert np.array_equal(moved[1, :, :, :-2], crops[1, :, :, 2:]) and np.array_equal(moved[1, :, :, -1], crops[1, :, :, -1])
    assert np.array_equal(moved[2, :, :-3, 1:], crops[2, :, 3:, :-1])
    assert all(out[k] is data[k] for k in data if k != "crops")


def test_hiding_the_opponent_changes_only_its_own_context():
    data = dataset(10)
    hide = np.arange(10) < 4
    out = idm.hide_opponent(data, hide)
    who = [idm.CONTEXT.index(k) for k in ("opponent_dx", "opponent_dy", "opponent_seen")]
    rest = [k for k in range(len(idm.CONTEXT)) if k not in who]
    assert not out["context"][:4, who].any() and np.array_equal(out["context"][:, rest], data["context"][:, rest])
    assert np.array_equal(out["context"][4:], data["context"][4:]) and data["context"][:4, who].all()


# ------------------------------------------------------------------------- the borders


def test_the_command_line_has_usable_defaults(monkeypatch, tmp_path, capsys):
    """A default read from a class with slots is no number. It must come from an instance."""
    got = {}
    monkeypatch.setattr(idm, "check_ignored", lambda path: None)
    monkeypatch.setattr(idm, "load_dataset", lambda paths, mode: {})
    result = {"best_epoch": 0, "opencv_check": {}, "test": {"model": {}, "prior": {}}}
    monkeypatch.setattr(idm, "train", lambda data, out, mode, config: got.update(mode=mode, config=config) or result)
    assert idm.main(["train", "--data", "x", "--window-mode", "offline_vod", "--out", str(tmp_path)]) == 0
    assert got == {"mode": "offline_vod", "config": idm.TrainConfig()}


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
    x = torch.tensor(raw, requires_grad=True)
    idm.torch_loss(x, idm._tensors(garbage_where_unstored(data, 1.0, 3, 1)), 3.0).backward()
    assert (x.grad.numpy()[~data["stored"], len(idm.STATES) :] == 0).all()  # a weight is no way around the mask
    assert (grads[0][~data["stored"], len(idm.STATES) :] == 0).all() and (grads[0][data["stored"]] != 0).any()


def test_a_heavier_press_still_has_the_true_odds_at_the_least_loss():
    torch = pytest.importorskip("torch")
    data = {**dataset(1000), "stored": np.ones(1000, bool)}
    for k in ("stick_xy", "stick_9"):
        data[k] = np.zeros_like(data[k])
    data["buttons"] = (np.arange(1000)[:, None] < 100).astype(np.int8).repeat(5, 1)  # one in ten is pressed
    raw = np.zeros((1000, idm.OUTPUTS))
    idm.split_outputs(raw)["buttons"][:] = math.log(0.1 / 0.9)
    x = torch.tensor(raw, requires_grad=True)
    idm.torch_loss(x, idm._tensors(data), 4.0).backward()
    assert np.abs(x.grad.numpy()[:, -5:].sum(axis=0)).max() < 1e-6


def test_the_wide_model_goes_from_training_to_a_video(tmp_path, flat_video):
    pytest.importorskip("torch")
    splits = {s: dataset(40, i, f"m-{i + 1}", "offline_vod") for i, s in enumerate(("train", "val", "test"))}
    config = idm.TrainConfig(epochs=1, batch=16, threads=1, motion="steps_and_first", positive_weight=2.0, hide_opponent=0.3, shift=2)
    info = idm.train(splits, tmp_path, "offline_vod", config)
    assert info["window"] == [-2, 0, 2, 4, 6, 8] and info["anchor"] == 0 and info["window_mode"] == "offline_vod"
    assert (info["motion"], info["channels"], info["inputs"]["crops"]) == ("steps_and_first", 15, [1, 6, 64, 64])
    assert info["opencv_check"]["max_abs_error"] < 1e-3
    model = idm.ProposalModel.from_onnx(tmp_path / "offline_vod.onnx")
    found = idm.propose_from_video(flat_video, ScriptedReader(lambda f: seen_at(f, (640, 420), None)), model, source_id="v")
    assert len(found.proposals) == 22 and found.proposals[0].model_version.endswith(info["onnx_sha256"][:12])
    meta = tmp_path / "offline_vod_meta.json"
    for change, why in (
        ({"window": [-2, 0, 2, 4, 6, 7]}, "trained on the frames"),
        ({"window_mode": "offline_bidir"}, "trained on the frames"),
        ({"onnx_sha256": "0" * 64}, "another model"),
        ({"inputs": {}}, "other inputs"),
        ({"format": "v0"}, "format"),
    ):
        meta.write_text(json.dumps({**json.loads(json.dumps(info)), **change}))
        with pytest.raises(ValueError, match=why):
            idm.ProposalModel.from_onnx(tmp_path / "offline_vod.onnx")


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


def test_button_onset_metrics_respects_consecutive_stored_masking_and_1f_tolerance():
    # Sequence of frames for one fighter:
    # f=10 (stored, 0) -> f=11 (stored, 1: TRUE ONSET) -> f=12 (stored, 1: HELD, excluded!)
    # -> f=13 (stored, 0: non-onset cand) -> f=15 (gap! excluded!) -> f=16 (unstored, excluded!)
    # -> f=17 (stored, 1: prev unstored -> excluded!) -> f=18 (stored, 0: held prev -> excluded!) -> f=19 (stored, 1: TRUE ONSET)
    frames = np.array([10, 11, 12, 13, 15, 16, 17, 18, 19], dtype=np.int64)
    stored = np.array([True, True, True, True, True, False, True, True, True], dtype=bool)
    jump = np.array([0, 1, 1, 0, 1, 0, 1, 0, 1], dtype=np.int8)
    buttons = np.zeros((len(frames), len(idm.BUTTONS)), dtype=np.int8)
    buttons[:, 0] = jump
    data = {
        "frame": frames,
        "seat": np.zeros(len(frames), dtype=np.int64),
        "match_id": np.array(["m-1"] * len(frames)),
        "stored": stored,
        "state": np.zeros(len(frames), dtype=np.int64),
        "stick_9": np.zeros(len(frames), dtype=np.int64),
        "stick_xy": np.zeros((len(frames), 2), dtype=np.float32),
        "buttons": buttons,
    }
    # Valid non-held candidates for jump:
    # f=11 (prev f=10 stored & 0 -> onset=1), f=19 (prev f=18 stored & 0 -> onset=1)
    # Note: f=12 prev is 1 (held), f=13 prev is 1 (held), f=15 gap, f=17 prev unstored, f=18 prev is 1.
    # Add one clean 0->0 candidate at f=20 -> wait: f=19 is 1, so add f=21 (stored, 0) & f=22 (stored, 0).
    frames = np.append(frames, [20, 21])
    stored = np.append(stored, [True, True])
    buttons = np.vstack([buttons, np.zeros((2, len(idm.BUTTONS)), dtype=np.int8)])
    data.update(
        frame=frames,
        seat=np.zeros(len(frames), dtype=np.int64),
        match_id=np.array(["m-1"] * len(frames)),
        stored=stored,
        state=np.zeros(len(frames), dtype=np.int64),
        stick_9=np.zeros(len(frames), dtype=np.int64),
        stick_xy=np.zeros((len(frames), 2), dtype=np.float32),
        buttons=buttons,
    )
    # Predict exact hit on f=11 (0.9), 1-frame-early hit on f=18 (0.8, f=19 has 0.2), and low on f=21 (0.1).
    p_btn = np.full((len(frames), len(idm.BUTTONS)), 0.05, dtype=float)
    p_btn[1, 0] = 0.9   # f=11 exact onset
    p_btn[7, 0] = 0.8   # f=18 (1 frame before f=19 onset)
    p_btn[8, 0] = 0.2   # f=19 onset missed at exact frame, caught within ±1f!
    p_btn[10, 0] = 0.1  # f=21 true negative candidate (prev f=20 is 0)
    p = {
        "state": np.tile([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], (len(frames), 1)),
        "stick_9": np.tile([1.0] + [0.0] * 8, (len(frames), 1)),
        "stick_xy": np.zeros((len(frames), 2)),
        "buttons": p_btn,
    }
    onsets = idm.button_onset_metrics(p, data)
    assert onsets["jump"]["candidates"] == 3  # f=11 (1), f=19 (1), f=21 (0)
    assert onsets["jump"]["onsets"] == 2
    assert onsets["jump"]["pr_auc"] == pytest.approx(1.0)
    assert onsets["jump"]["within_1f_recall"] == pytest.approx(1.0)  # f=11 exact, f=19 via f=18!
    assert onsets["attack"]["onsets"] == 0 and onsets["attack"]["pr_auc"] is None
    scored = idm.score(p, data)
    assert scored["button_onsets"]["jump"] == onsets["jump"]


def test_propose_from_observations_opt_in_prior_fallback(flat_video, tmp_path):
    data = dataset(60)
    prior = idm.Prior.fit(data)
    model = idm.ProposalModel(lambda crops, ctx: np.zeros((len(crops), idm.OUTPUTS)), "offline_vod")

    # Default (fallback_prior=None): all frames with empty tracker rows abstain with 0 proposals.
    none_out = idm.propose_from_observations(flat_video, [], model, source_id="v", action_frames=[10, 12])
    assert len(none_out.proposals) == 0 and len(none_out.abstentions) == 4
    assert none_out.coverage == 0.0 and "prior_fallbacks" not in none_out.summary()

    # With fallback_prior=prior: abstentions stay recorded AND explicitly marked prior_fallback proposals are emitted.
    fb_out = idm.propose_from_observations(flat_video, [], model, source_id="v", action_frames=[10, 12], fallback_prior=prior)
    assert len(fb_out.abstentions) == 4
    assert len(fb_out.proposals) == 4
    assert all(p.provenance == "prior_fallback" and p.model_version.endswith("+prior_fallback") for p in fb_out.proposals)
    assert fb_out.coverage == 0.0  # honest visual coverage is NOT inflated by prior fallbacks!
    assert fb_out.summary()["prior_fallbacks"] == 4

    # JSONL round-trip preserves provenance and both abstentions + fallback proposals.
    out_path = tmp_path / "props.jsonl"
    fb_out.write(out_path)
    loaded = idm.VideoProposals.read(out_path)
    assert len(loaded.proposals) == 4 and len(loaded.abstentions) == 4
    assert all(p.provenance == "prior_fallback" for p in loaded.proposals)


def test_photometric_jitter_crops_deterministic_and_leaves_targets_intact():
    data = dataset(8)
    j1 = idm.photometric_jitter_crops(data, np.random.default_rng(5))
    j2 = idm.photometric_jitter_crops(data, np.random.default_rng(5))
    assert np.array_equal(j1["crops"], j2["crops"])
    assert j1["crops"].dtype == np.uint8 and j1["crops"].shape == data["crops"].shape
    assert not np.array_equal(j1["crops"], data["crops"])
    assert all(j1[k] is data[k] for k in data if k != "crops")


def test_res_conv_backbone_onnx_contract_and_invalid_backbone(tmp_path):
    with pytest.raises(ValueError, match="backbone"):
        idm.build_network("offline_vod", "steps_and_first", backbone="bogus")
    torch = pytest.importorskip("torch")
    net = idm.build_network("offline_vod", "steps_and_first", backbone="res_conv")
    data = dataset(4, mode="offline_vod")
    out = idm.predict_torch(net, data)
    assert out.shape == (4, idm.OUTPUTS) and np.isfinite(out).all()
    onnx_path = tmp_path / "res_conv.onnx"
    info = idm.export(net, onnx_path, data["crops"], data["context"])
    assert info["opencv_check"]["max_abs_error"] < 1e-3
