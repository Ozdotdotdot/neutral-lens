"""Synthetic checks of the capture preflight. Every picture and number here is made up."""

from __future__ import annotations

import ast
import csv
import json
import math
import pathlib
import subprocess
import sys
from dataclasses import replace

import cv2
import numpy as np
import pytest

from smash_vl.eval import capture_preflight as cp
from smash_vl.eval.stage_camera import StageCamera, StageMap
from smash_vl.geometry import ScreenGeometry
from smash_vl.readers.localize import LocalizationResult
from smash_vl.schema import Observation

READERS = pathlib.Path(cp.__file__).resolve().parents[1] / "readers"
WORLD = {"left": (-80.0, 0.0), "right": (80.0, 0.0)}
SEATS = {1: "left", 2: "right"}
F = cp.FRAME_S


# ------------------------------------------------------------------- made-up material


def write_video(path, pictures, fps=60.0, size=(320, 180)):
    video = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    assert video.isOpened()
    for picture in pictures:
        video.write(picture)
    video.release()
    return path


def noise(k, size=(320, 180)):
    coarse = np.random.default_rng(k).integers(0, 256, (9, 16, 3), np.uint8)
    picture = cv2.resize(coarse, size, interpolation=cv2.INTER_NEAREST)
    picture[:20, :40], picture[-20:, -40:] = 0, 255
    return picture


HITS = {1: [(100, 7), (260, 19), (420, 31), (700, 44), (905, 58)], 2: [(180, 12), (333, 25), (610, 41), (820, 63), (1010, 80)]}


def states(frames=1200, hits=HITS, status=None, clock=None):
    """Two fighters who run back and forth at different speeds."""
    rows = []
    for f in range(1, frames + 1):
        for seat, (speed, reach) in {1: (0.031, 70), 2: (0.047, 60)}.items():
            damage = max([d for at, d in hits[seat] if at <= f], default=0) + 0.4
            x = reach * math.sin(speed * f + seat)
            y = 20 * abs(math.sin(0.05 * f * seat))
            code = 0 if status is None else status(f, seat)
            rows.append(cp.StateRow(f, f / 60, seat, x, y, code, damage, 3, None if clock is None else clock(f)))
    return rows


def obs(field, side, frame, t, value, status="ok", **meta):
    return Observation(frame, t, None, side, field, value, 1.0, status, "made up", "test", meta=meta)


def damage_rows(rows, offset, seats=SEATS, start=0.0, end=None, late=0, wrong=()):
    """What a perfect damage reader says about a video that shows `rows` with this offset."""
    state = {(r.frame, seats[r.seat]): r for r in rows}
    end = end if end is not None else rows[-1].t + offset
    out = []
    for n in range(round(start * 60), round(end * 60)):
        for side in cp.SIDES:
            row = state.get((n - round(offset * 60) - late, side))
            if row is not None:
                value = 3 if (n, side) in wrong else int(row.damage)
                out.append(obs("damage_pct", side, n, n / 60, value))
    return out


CAMERAS = {
    n: StageCamera(20 * math.sin(n / 90), 45 + 5 * math.cos(n / 70), 260 + 60 * math.sin(n / 50), 0.06 * math.sin(n / 80), 0.09, 0.0, 1300.0)
    for n in range(0, 1300)
}
HEIGHT = {"left": 17.0, "right": 14.0}


def tag_rows(rows, offset, cameras=CAMERAS, seats=SEATS, every=2, shift=lambda r: (0.0, 0.0), hide=lambda r: False, height=HEIGHT):
    out = []
    for r in rows:
        n, side = r.frame + round(offset * 60), seats[r.seat]
        if n % every or n not in cameras:
            continue
        x, y = cameras[n].project(np.array([(r.x, r.y + height[side])]))[0]
        dx, dy = shift(r)
        if hide(r):
            out.append(obs("fighter_pos", side, n, n / 60, None, "unknown"))
        else:
            out.append(obs("fighter_pos", side, n, n / 60, {"x": x + dx, "y": y + dy, "offscreen": False}))
    return out


def project(rows, tags, offset=0.5, seats=SEATS, cameras=CAMERAS, **more):
    return cp.validate_camera_projection(tags, rows, world_ledges=WORLD, offset_s=offset, seat_to_side=seats, cameras=cameras, **more)


# --------------------------------------------------------------------------- cadence


def test_cadence_of_a_healthy_capture(tmp_path):
    audit = cp.audit_video_cadence(write_video(tmp_path / "a.avi", [noise(k) for k in range(90)]))
    assert audit.ok, audit.issues
    assert (audit.frames, audit.unique_pictures, audit.width, audit.height) == (90, 90, 320, 180)
    assert audit.unique_fps == pytest.approx(60, abs=0.5)
    assert audit.duplicate_share == 0 and audit.gaps == 0


def test_cadence_finds_ten_pictures_per_second_in_a_faster_file(tmp_path):
    audit = cp.audit_video_cadence(write_video(tmp_path / "a.avi", [noise(k // 6) for k in range(120)]))
    assert not audit.ok
    assert audit.delivered_fps == pytest.approx(60, abs=0.5)
    assert audit.unique_fps == pytest.approx(10, abs=0.6)  # the encoder settles during the first picture
    assert audit.duplicate_share == pytest.approx(5 / 6, abs=0.02)


def test_cadence_finds_a_stall_that_the_average_hides(tmp_path):
    order = [min(k, 100) if k < 112 else k for k in range(400)]
    audit = cp.audit_video_cadence(write_video(tmp_path / "a.avi", [noise(k) for k in order]))
    assert audit.unique_fps > 57
    assert audit.longest_freeze_s == pytest.approx(11 / 60, abs=0.01)
    assert any("one picture stays" in issue for issue in audit.issues)


def test_cadence_uses_the_timestamps_and_not_the_frame_count(tmp_path):
    path = write_video(tmp_path / "a.avi", [noise(0)])
    times = [k / 60 + (0.4 if k >= 30 else 0) for k in range(60)]
    audit = cp.audit_video_cadence(path, frames=((k, t, noise(k)) for k, t in enumerate(times)))
    assert audit.frames == 60 and audit.gaps == 1
    assert audit.longest_gap_s == pytest.approx(0.4 + 1 / 60)
    assert not audit.ok


def test_cadence_reports_black_washed_out_and_wrong_aspect(tmp_path):
    path = write_video(tmp_path / "a.avi", [noise(0)])

    def audit(make):
        return cp.audit_video_cadence(path, frames=((k, k / 60, make(k)) for k in range(60)))

    assert audit(lambda k: noise(k) * (k >= 6)).black_share == pytest.approx(0.1)
    limited = audit(lambda k: (16 + noise(k).astype(float) * 219 / 255).astype(np.uint8))
    assert any("limited range" in issue for issue in limited.issues)
    assert any("16:9" in issue for issue in audit(lambda k: noise(k, (240, 180))).issues)


def test_cadence_streams(tmp_path):
    """No picture may stay alive after the next two came: masters hold gigabytes."""
    import weakref

    path, alive = write_video(tmp_path / "a.avi", [noise(0)]), []

    def frames():
        for k in range(40):
            picture = noise(k)
            alive.append(weakref.ref(picture))
            yield k, k / 60, picture
            del picture
            assert sum(ref() is not None for ref in alive) <= 2

    cp.audit_video_cadence(path, frames=frames())


# ------------------------------------------------------------------------------- HUD


def located(mode, **meta):
    geometry = {"full": ScreenGeometry.full(), "crop": ScreenGeometry.from_crop("10,5,300,169")}.get(mode)
    return LocalizationResult(mode, geometry, None if geometry is None else (10, 5, 300, 169), 1.0, 0.9, 40, 30, "made up", meta=meta)


class FakeDamage:
    layout = cp.DamageReader.__init__.__defaults__[0]
    model_version = "fake"

    def read(self, crop):
        return {"percent": 42, "guess": None, "status": "ok", "why": "ok", "score": 1.0, "margin": 1.0, "contrast": 1.0}


@pytest.mark.parametrize(
    ("mode", "meta", "word"), [("full", {}, None), ("crop", {}, "cropped"), ("crop", {"stretch": 0.98}, "stretched"), ("unknown", {}, "not found")]
)
def test_hud_wants_the_whole_picture(mode, meta, word):
    frames = [(k, k / 60, noise(k, (1280, 720))) for k in range(8)]
    audit = cp.audit_hud_readiness("none.avi", damage_model=FakeDamage(), localize=lambda _: located(mode, **meta), frames=iter(frames))
    assert audit.ok == (word is None), audit.issues
    if word:
        assert word in audit.issues[0]
    if mode != "unknown":
        assert audit.damage_coverage["left"] >= 0.8 and audit.frames == 8
        assert len(audit.observations) == 16
    json.dumps(audit.to_dict())


def test_hud_without_any_reading_cannot_be_ready():
    audit = cp.audit_hud_readiness("none.avi", localize=lambda _: located("full"))
    assert not audit.ok and "timing cannot be checked" in audit.issues[0]


# ---------------------------------------------------------------------------- timing


def test_damage_gives_offset_and_seats():
    rows = states()
    found = cp.verify_alignment_from_damage(damage_rows(rows, 0.5), rows)
    assert found.ok, found.issues
    assert found.offset_s == pytest.approx(0.5, abs=1.5 * F)
    assert found.offset_range_s[0] - F <= 0.5 <= found.offset_range_s[1] + F
    assert found.seat_to_side == SEATS
    assert (found.anchors, found.matched, found.rival) == (10, 10, 0)
    assert found.held_out == 5 and found.held_out_error_s <= F and found.agreement > 0.98


def test_damage_finds_swapped_seats():
    rows = states()
    swapped = {1: "right", 2: "left"}
    found = cp.verify_alignment_from_damage(damage_rows(rows, -3.0, swapped), rows)
    assert found.ok and found.seat_to_side == swapped
    assert found.offset_s == pytest.approx(-3.0, abs=1.5 * F)


def test_damage_that_is_the_same_on_both_sides_leaves_the_seats_open():
    rows = states(hits={1: HITS[1], 2: HITS[1]})
    found = cp.verify_alignment_from_damage(damage_rows(rows, 0.5), rows)
    assert not found.ok and any("seats are not certain" in issue for issue in found.issues)


def test_damage_survives_misread_digits_and_unreadable_hits():
    rows = states()
    wrong = {(n, "left") for n in range(500, 512)} | {(n, "right") for n in range(900, 908)}
    seen = [r for r in damage_rows(rows, 0.5, wrong=wrong) if not 638 <= r.frame < 646]
    found = cp.verify_alignment_from_damage(seen, rows)
    assert found.ok, found.issues
    assert found.offset_s == pytest.approx(0.5, abs=2.5 * F)


def test_a_lost_stretch_of_video_is_drift():
    rows = states()
    early = damage_rows(rows, 0.5, end=10.0)
    late = damage_rows(rows, 0.1, start=10.0)
    found = cp.verify_alignment_from_damage(early + late, rows, max_drift_s=0.15)
    assert not found.ok


def test_a_wrong_match_is_refused():
    rows = states()
    other = states(hits={1: [(90, 5), (300, 14), (500, 22)], 2: [(150, 9), (400, 18), (800, 33)]})
    assert not cp.verify_alignment_from_damage(damage_rows(other, 0.5), rows).ok


def test_telemetry_without_damage_says_so():
    rows = [replace(r, damage=None) for r in states(200)]
    with pytest.raises(ValueError, match="align it by the timer"):
        cp.verify_alignment_from_damage([], rows)


def timer_rows(rows, offset, stuck=False, slow=1.0):
    clock = {r.frame: r.timer_s for r in rows}
    out = []
    for n in range(1300):
        frame = round((n / 60 - offset) / slow * 60)
        if frame in clock:
            out.append(obs("timer", "global", n, n / 60, 5999 if stuck else math.floor(clock[frame] + 1e-6)))
    return out


def test_timer_gives_the_offset_but_no_seats():
    rows = states(clock=lambda f: 420 - f / 60)
    found = cp.verify_alignment_from_timer(timer_rows(rows, 0.75), rows)
    assert found.ok, found.issues
    assert found.offset_s == pytest.approx(0.75, abs=1.5 * F) and found.seat_to_side is None


def test_a_pinned_clock_proves_nothing():
    rows = states(clock=lambda f: 420 - f / 60)
    found = cp.verify_alignment_from_timer(timer_rows(rows, 0.75, stuck=True), rows)
    assert not found.ok and "pinned" in found.issues[0]


def test_a_clock_at_the_wrong_rate_is_drift():
    rows = states(clock=lambda f: 420 - f / 60)
    assert not cp.verify_alignment_from_timer(timer_rows(rows, 0.0, slow=1.05), rows).ok


def test_a_spliced_video_falls_into_its_stretches():
    rows = states()
    first = damage_rows(rows, -1.0, start=0.0, end=6.0)
    second = damage_rows(rows, -9.0 + 6.0, start=6.0, end=14.0)
    found = cp.find_segments(first + second, rows, cuts=[2.0, 6.0])
    assert [(s.start_s, round(s.end_s, 1)) for s in found] == [(0.0, 6.0), (6.0, 14.0)]
    assert [s.offset_s for s in found] == [pytest.approx(-1.0, abs=2 * F), pytest.approx(-3.0, abs=2 * F)]
    assert all(s.seat_to_side == SEATS for s in found)
    assert not cp.verify_alignment_from_damage(first + second, rows).ok


def test_motion_finds_the_frame_that_damage_leaves_open():
    rows = states()
    late = cp.verify_alignment_from_damage(damage_rows(rows, 0.5, late=6), rows)
    assert late.ok and late.offset_s == pytest.approx(0.6, abs=2 * F)  # six frames off and within the limit
    motion = cp.verify_offset_from_motion(tag_rows(rows, 0.5), rows, CAMERAS, offset_s=late.offset_s, seat_to_side=SEATS)
    assert motion.ok, motion.issues
    assert motion.offset_s == pytest.approx(0.5, abs=0.6 * F) and motion.error_px < 3


def test_fighters_who_stand_still_prove_no_frame():
    rows = [replace(r, x=10.0 * r.seat, y=0.0) for r in states()]
    motion = cp.verify_offset_from_motion(tag_rows(rows, 0.5), rows, CAMERAS, offset_s=0.5, seat_to_side=SEATS)
    assert not motion.ok and any("single out" in issue for issue in motion.issues)


def test_a_few_running_fighters_among_standing_ones_prove_the_frame():
    # Both stand for three quarters of the time: the median tag then fits at every offset.
    rows = [r if (r.t % 4) < 1 else replace(r, x=10.0 * r.seat, y=0.0) for r in states()]
    motion = cp.verify_offset_from_motion(tag_rows(rows, 0.5), rows, CAMERAS, offset_s=0.55, seat_to_side=SEATS)
    assert motion.ok, motion.issues
    assert motion.offset_s == pytest.approx(0.5, abs=0.6 * F)


def test_a_half_frame_offset_is_put_on_the_beat_of_the_telemetry():
    rows = states()
    motion = cp.verify_offset_from_motion(tag_rows(rows, 0.5), rows, CAMERAS, offset_s=0.5 + 3.5 * F, seat_to_side=SEATS)
    assert motion.ok and motion.offset_s == pytest.approx(0.5, abs=1e-6)
    assert motion.shift_s == pytest.approx(-3.5 * F, abs=1e-6)


def test_an_offset_that_moves_inside_the_stretch_fails_the_motion_check():
    rows = states()
    tags = [r for r in tag_rows(rows, 0.5) if r.t < 10] + [r for r in tag_rows(rows, 0.4) if r.t >= 10]
    motion = cp.verify_offset_from_motion(tags, rows, CAMERAS, offset_s=0.5, seat_to_side=SEATS)
    assert not motion.ok and any("halves" in issue for issue in motion.issues)


# ------------------------------------------------------------------------ projection


def test_projection_takes_the_height_of_the_tag_off_and_keeps_the_rest():
    rows = states()
    bob = np.random.default_rng(1).normal(0, 6, 3000)
    audit = project(rows, tag_rows(rows, 0.5, shift=lambda r: (0.0, float(bob[r.frame]))))
    assert audit.ok, audit.issues
    assert audit.tag_height == {"left": pytest.approx(17, abs=0.4), "right": pytest.approx(14, abs=0.4)}
    assert audit.overall["dx_median_px"] < 0.1
    assert audit.overall["dy_residual_median_px"] == pytest.approx(0.6745 * 6, abs=0.8)


def test_the_height_of_another_match_can_be_used():
    rows = states()
    audit = project(rows, tag_rows(rows, 0.5), tag_height={"left": 27.0, "right": 24.0})
    assert not audit.ok and audit.overall["dy_residual_median_px"] > 30
    assert audit.tag_height["left"] == pytest.approx(17, abs=0.1)


def test_a_bad_camera_is_refused():
    rows = states()
    audit = project(rows, tag_rows(rows, 0.5, shift=lambda r: (0.4 * r.x, 0.0)))
    assert not audit.ok and any("dx_" in issue for issue in audit.issues)


def test_an_error_at_the_edge_only_blocks_the_ledge_labels():
    rows = states()
    off = lambda r: (40.0 if r.x >= 68.5 else 0.0, 0.0)  # a few percent of all tags, so the whole still passes
    audit = project(rows, tag_rows(rows, 0.5, shift=off))
    assert audit.ok and not audit.ledge_ok
    assert audit.slices["ledge"]["dx_p95_px"] == pytest.approx(40, abs=1)
    assert audit.slices["centre"]["dx_p95_px"] < 0.1


def test_the_ledge_slice_holds_the_edge_the_air_beside_and_the_hang():
    def at(x, y, status=0):
        rows = [cp.StateRow(f, f / 60, s, *((x, y) if s == 1 else (0.0, 0.0)), status if s == 1 else 0) for f in range(1, 9) for s in (1, 2)]
        cams = {n: replace(CAMERAS[0], x=0.0) for n in range(20)}
        audit = project(rows, tag_rows(rows, 0.0, cams, every=1), 0.0, cameras=cams)
        return {name: audit.slices[name]["tags"] for name in ("ledge", "hold", "offstage")}

    assert at(30, 0) == {"ledge": 0, "hold": 0, "offstage": 0}
    assert at(70, 0) == {"ledge": 8, "hold": 0, "offstage": 0}
    assert at(95, 10) == {"ledge": 8, "hold": 0, "offstage": 8}
    assert at(60, -20) == {"ledge": 8, "hold": 0, "offstage": 8}
    assert at(-79, -15, 0x76) == {"ledge": 8, "hold": 8, "offstage": 8}


def test_a_grab_without_tags_shows_as_a_slice_without_proof():
    rows = states(status=lambda f, seat: 0x42 if seat == 1 and 300 <= f < 400 else 0)
    given = evidence()
    audit = project(rows, tag_rows(rows, 0.5, hide=lambda r: r.status == 0x42))
    assert audit.slices["grabbed"]["tags"] == 0 and audit.recovered["grabbed"]["no_tag_at_all"] == 50
    labels = cp.accepted_labels(cp.judge(**given | {"projection": audit}), audit)
    assert sum(r["status"] == 0x42 for r in labels) == 50


def test_no_tag_at_the_edge_is_no_proof_there():
    rows = states()
    audit = project(rows, tag_rows(rows, 0.5, hide=lambda r: abs(r.x) >= 68))
    assert audit.ok and not audit.ledge_ok
    assert audit.slices["ledge"]["tags"] == 0 and audit.slices["ledge"]["dx_median_px"] is None


def test_yield_counts_pictures_that_the_reader_gave_up():
    rows = states()
    truth = tag_rows(rows, 0.5, hide=lambda r: 300 <= r.frame < 400)
    reader = tag_rows(rows, 0.5, hide=lambda r: 200 <= r.frame < 400)
    audit = project(rows, truth, reader_rows=reader)
    assert audit.recovered["all"]["reader_unknown"] == 200  # two fighters, every other picture
    assert audit.recovered["all"]["no_tag_at_all"] == 100
    ledge = audit.recovered["ledge"]
    assert 0 < ledge["no_tag_at_all"] < ledge["reader_unknown"] < ledge["projected"]


def test_followed_bodies_and_dead_fighters_are_no_evidence():
    rows = states(status=lambda f, seat: 0xB5 if seat == 1 else 0)
    tags = [replace(r, status="weak") if r.screen_side == "right" else r for r in tag_rows(rows, 0.5)]
    audit = project(rows, tags)
    assert audit.overall["tags"] == 0 and not audit.ok and not audit.rows


def test_ledges_alone_give_a_similarity():
    rows = states()
    camera = cp.LedgeCamera((240.0, 500.0), (1040.0, 500.0), WORLD)
    assert camera.project(np.array([(0.0, 0.0), (80.0, 20.0)])) == pytest.approx(np.array([(640.0, 500.0), (1040.0, 400.0)]))
    cams = {n: camera for n in range(1300)}
    stage = [obs("stage_ledges", "global", n, n / 60, {"left_ledge": [240.0, 500.0], "right_ledge": [1040.0, 500.0]}) for n in cams]
    audit = cp.validate_camera_projection(tag_rows(rows, 0.5, cams) + stage, rows, world_ledges=WORLD, offset_s=0.5, seat_to_side=SEATS)
    assert audit.ok, audit.issues
    assert audit.overall["dx_p95_px"] < 1e-6


def test_a_similarity_misses_the_perspective_of_a_turned_camera():
    rows = states()
    camera = replace(CAMERAS[0], yaw=0.12, x=-30.0)
    left, right = camera.project(np.array([WORLD["left"], WORLD["right"]]))
    flat = {n: cp.LedgeCamera(left, right, WORLD) for n in range(1300)}
    tags = tag_rows(rows, 0.5, {n: camera for n in range(1300)})
    assert project(rows, tags, cameras={n: camera for n in range(1300)}).overall["dx_p95_px"] < 0.1
    assert project(rows, tags, cameras=flat).overall["dx_p95_px"] > 10


# --------------------------------------------------------------------- camera and tags


def test_the_stage_map_finds_the_camera_among_wrong_matches():
    rng = np.random.default_rng(3)
    points = np.c_[rng.uniform(-90, 90, 200), rng.uniform(-20, 60, 200), rng.uniform(-50, 40, 200)]
    stage = StageMap(points, np.eye(200, 128), np.arange(200), 1300.0, 0.09)
    true = StageCamera(25.0, 60.0, 240.0, 0.07, 0.09, 0.0, 1300.0)
    seen = true.project(points) + rng.normal(0, 0.5, (200, 2))
    wrong = rng.random(200) < 0.4
    seen[wrong] = rng.uniform((0, 0), (1280, 720), (int(wrong.sum()), 2))
    found = stage.solve(seen, points)
    grid = np.array([(-80.0, 0.0), (80.0, 0.0), (0.0, 50.0), (120.0, -30.0)])
    assert np.abs(found.project(grid) - true.project(grid)).max() < 1.0
    assert found.inliers >= 100 and found.rms_px < 1.0
    assert stage.solve(rng.uniform(0, 700, (200, 2)), points) is None
    assert StageCamera.from_dict(json.loads(json.dumps(found.to_dict()))) == found


def test_stage_map_round_trip(tmp_path):
    stage = StageMap(np.ones((4, 3)), np.full((5, 128), 7), [0, 1, 2, 3, 3], 1300.0, 0.1, 0.01)
    stage.save(tmp_path / "map.npz")
    again = StageMap.load(tmp_path / "map.npz")
    assert again.point_of.tolist() == [0, 1, 2, 3, 3] and (again.focal, again.pitch, again.roll) == (1300.0, 0.1, 0.01)
    assert again.locate(np.zeros((720, 1280, 3), np.uint8)) is None


def test_port_tags_need_letters_and_triangle():
    red, blue = (47, 47, 255), (252, 136, 41)
    picture = np.full((720, 1280, 3), 120, np.uint8)

    def draw(x, tip, colour, letters=True):
        cv2.fillPoly(picture, [np.array([(x - 8, tip - 9), (x + 8, tip - 9), (x, tip)])], colour)
        if letters:
            for left in (x - 17, x + 2):
                cv2.rectangle(picture, (left, tip - 36), (left + 14, tip - 15), colour, -1)
                cv2.rectangle(picture, (left + 5, tip - 30), (left + 9, tip - 26), (0, 0, 60), -1)

    draw(300, 200, red)
    draw(800, 400, blue)
    draw(500, 300, red, letters=False)
    draw(340, 650, red)  # inside the damage display
    found = sorted(cp.port_tags(picture))
    assert [side for side, *_ in found] == ["left", "right"]
    assert found[0][1:] == pytest.approx((300.5, 201), abs=1.5) and found[1][1:] == pytest.approx((800.5, 401), abs=1.5)


# ----------------------------------------------------------------------------- gates


def evidence(offset=0.5, **changes):
    rows = states()
    tags = tag_rows(rows, 0.5, hide=lambda r: 300 <= r.frame < 360)
    timing = cp.verify_alignment_from_damage(damage_rows(rows, offset), rows)
    cadence = cp.CadenceAudit(600, 600, 60, 10, 60, 600, 60, 0, 0, 0, F, 0, 1920, 1080, 16 / 9, 0, 0, (0, 255), True, ())
    hud = cp.HudAudit("full", None, None, 0.9, 600, None, None, {"left": 1.0, "right": 1.0}, None, True, ())
    motion = cp.verify_offset_from_motion(tags, rows, CAMERAS, offset_s=timing.offset_s, seat_to_side=SEATS, search_s=0.2)
    out = {"cadence": cadence, "hud": hud, "timing": timing, "projection": project(rows, tags, offset), "motion": motion}
    return out | changes


def test_everything_right_is_accepted_and_labels_flow():
    given = evidence()
    verdict = cp.judge(**given)
    assert verdict.accepted and verdict.ledge_accepted, verdict.reasons
    labels = list(cp.accepted_labels(verdict, given["projection"]))
    assert {r["evidence"] for r in labels} == {"tag", "projected"} and any(r["ledge"] for r in labels)
    json.dumps(labels)
    json.dumps(verdict.to_dict())


def test_bad_timing_and_bad_projection_give_no_label():
    late = evidence(offset=2.0)
    verdict = cp.judge(**late)
    assert not verdict.accepted and not verdict.gates["timing_ok"] and not verdict.gates["projection_ok"]
    with pytest.raises(ValueError, match="timing_ok, projection_ok"):
        list(cp.accepted_labels(verdict, late["projection"]))


@pytest.mark.parametrize("name", ["cadence", "hud", "timing", "projection"])
def test_a_check_that_was_not_run_fails(name):
    verdict = cp.judge(**evidence(**{name: None}))
    assert not verdict.accepted and not verdict.gates[f"{name}_ok"]
    assert f"{name}: not checked" in verdict.reasons


def test_few_hits_need_the_motion_and_motion_can_veto():
    given = evidence()
    few = replace(given["timing"], ok=False, matched=1, anchors=1, held_out_error_s=None, issues=("only 1 matches",))
    assert cp.judge(**given | {"timing": few}).accepted
    assert not cp.judge(**given | {"timing": few, "motion": None}).accepted
    assert not cp.judge(**given | {"timing": replace(few, matched=0)}).accepted
    veto = replace(given["motion"], ok=False)
    assert not cp.judge(**given | {"motion": veto}).accepted


def test_unproven_ledges_keep_their_labels_back():
    given = evidence()
    given["projection"] = replace(given["projection"], ledge_ok=False)
    verdict = cp.judge(**given)
    assert verdict.accepted and not verdict.ledge_accepted
    assert not any(r["ledge"] for r in cp.accepted_labels(verdict, given["projection"]))


# ------------------------------------------------------------------- telemetry and CLI


def test_the_three_telemetry_formats(tmp_path):
    wide = tmp_path / "states.csv"
    with open(wide, "w", newline="") as fh:
        out = csv.writer(fh)
        out.writerow(["frame", *(f"{k}{s}" for s in (1, 2) for k in ("x", "y", "damage", "status", "stocks"))])
        out.writerow([60, 1.5, 0, 7.25, 3, 3, -4, 2, 0, 181, 2])
    one, two = cp.load_state_rows(wide)
    assert (one.t, one.x, one.damage, one.in_play) == (1.0, 1.5, 7.25, True)
    assert (two.seat, two.status, two.stocks, two.in_play) == (2, 0xB5, 2, False)
    np.savez(
        tmp_path / "state.npz", frame=[1, 2], console_s=[0.0, 0.1], time_left=[25200, 25199],
        x=[[1, 2], [3, 4.0]], y=np.zeros((2, 2)), status=np.zeros((2, 2), int), damage=[[0, 5], [0, 6.0]],
    )  # fmt: skip
    rows = cp.load_state_rows(tmp_path / "state.npz")
    assert [(r.seat, r.t, r.x, r.damage) for r in rows[2:]] == [(0, 0.1, 3.0, 0.0), (1, 0.1, 4.0, 6.0)]
    assert rows[0].timer_s == 420.0
    truth = tmp_path / "m3_truth.csv"
    truth.write_text("frame,video_s,seat,x,y,status\n5,0.25,0,1,2,0x75\n5,0.25,1,3,4,0x0\n")
    assert [(r.seat, r.status, r.damage) for r in cp.load_state_rows(truth)] == [(0, 0x75, None), (1, 0, None)]
    (tmp_path / "odd.csv").write_text("a,b\n1,2\n")
    with pytest.raises(ValueError, match="unknown telemetry"):
        cp.load_state_rows(tmp_path / "odd.csv")


def test_a_whole_video_passes_as_one_stretch_and_its_report_is_json():
    rows, given = states(), evidence()
    [stretch] = cp.check_stretches(
        given["cadence"], given["hud"], damage_rows(rows, 0.5, late=6), tag_rows(rows, 0.5), rows,
        world_ledges=WORLD, cameras=CAMERAS,
    )  # fmt: skip
    assert stretch.verdict.accepted, stretch.verdict.reasons
    assert stretch.verdict.offset_s == pytest.approx(0.5, abs=1e-6)  # of the motion, not the late HUD
    report = json.loads(json.dumps(cp._plain(stretch.to_dict()), allow_nan=False))
    assert report["start_s"] is None and report["end_s"] is None and report["verdict"]["accepted"]
    assert cp._plain({1: (float("inf"), np.float64(2.0))}) == {"1": [None, 2.0]}


def test_a_replay_capture_needs_the_frame_clock(tmp_path):
    """The live match stalled for two seconds, its replay did not: only `frame / 60` fits the capture."""
    rows = states()
    frames = sorted({r.frame for r in rows})
    seats = [[r for r in rows if r.seat == seat] for seat in (1, 2)]
    pair = {k: np.array([[getattr(r, k) for r in seat] for seat in seats]).T for k in ("x", "y", "status", "damage")}
    live = np.array(frames) * F + 2.0 * (np.array(frames) > len(frames) // 2)
    np.savez(tmp_path / "state.npz", frame=frames, console_s=live, **pair)
    video = damage_rows(rows, 0.5)
    assert not cp.verify_alignment_from_damage(video, cp.load_state_rows(tmp_path / "state.npz")).ok
    found = cp.verify_alignment_from_damage(video, cp.load_state_rows(tmp_path / "state.npz", clock="frame"))
    assert found.ok and found.offset_s == pytest.approx(0.5, abs=1.5 * F)
    with pytest.raises(ValueError, match="unknown clock"):
        cp.load_state_rows(tmp_path / "state.npz", clock="wall")


def test_names_are_read_only_where_port_tags_are_too_few():
    rows = states()
    port, few = tag_rows(rows, 0.5), tag_rows(rows, 0.5)[:20]
    camera = {"frame": 1, "t": 0.0, "screen_side": "global", "field": "camera", "status": "unknown", "value": None}

    def never():
        raise AssertionError("the slow reader must not run")

    assert cp.choose_tags([*port, camera], never) == ("port", [*port, camera])
    assert cp.choose_tags(few, never, "port") == ("port", few)
    assert cp.choose_tags([*few, camera], lambda: port) == ("name", [camera, *port])
    assert cp.choose_tags(few, lambda: few[:5]) == ("port", few)
    assert cp.choose_tags(port, lambda: few, "name") == ("name", few)
    with pytest.raises(ValueError, match="tag source"):
        cp.choose_tags(port, never, "guess")


def test_a_reader_that_takes_scenery_for_names_is_refused():
    rows = states()
    wrong = [replace(r, x=r.x + 60) if r.frame % 3 == 0 else r for r in rows]
    audit = project(rows, tag_rows(wrong, 0.5))
    assert not audit.ok and any("dx_p95" in issue for issue in audit.issues)


def test_the_command_says_no_go_and_names_no_file(tmp_path, capsys):
    video = write_video(tmp_path / "SecretName.avi", [noise(k // 6) for k in range(60)])
    assert cp.main([str(video), "--render-id", "test-1", "--report", str(tmp_path / "r.json")]) == 1
    text = (tmp_path / "r.json").read_text() + capsys.readouterr().out
    assert "NO-GO" in text and "SecretName" not in text and str(tmp_path) not in text
    report = json.loads((tmp_path / "r.json").read_text())
    assert report["cadence"]["unique_pictures"] <= 11 and not report["stretches"]


# ----------------------------------------------------- timing table, colours, provenance


def timing_csv(path, frames=1200, leading=3, missing=3, first=1, edit=lambda n, f: f):
    """Video frame `n` shows fight frame `n - leading + 1`; the last `missing` fight frames are on no picture."""
    with open(path, "w", newline="") as fh:
        out = csv.writer(fh)
        out.writerow(["video_frame", "video_s", "fight_frame", "clock_checked"])
        for n in range(leading + frames - missing):
            shown = "" if n < leading else edit(n, n - leading + first)
            out.writerow([n, f"{n / 60:.6f}", shown, int(n % 10 != 0)])
    return path


def pictures(n):
    return {k: k / 60 for k in range(n)}


def test_the_timing_table_keeps_empty_pictures_empty(tmp_path):
    table = cp.load_timing_csv(timing_csv(tmp_path / "t.csv"))
    assert (table.video_frames, table.leading, table.holes, table.uneven) == (1200, 3, 0, 0)
    assert min(table.fight_frame) == 3 and table.fight_frame[3] == 1 and max(table.fight_frame.values()) == 1197
    holes = cp.load_timing_csv(timing_csv(tmp_path / "h.csv", edit=lambda n, f: "" if n == 50 else f))
    assert holes.holes == 1 and holes.uneven == 1 and 50 not in holes.fight_frame


def test_a_broken_timing_table_is_refused(tmp_path):
    bad = tmp_path / "t.csv"
    for text, word in (("a,b\n1,2\n", "unknown timing"), ("video_frame,fight_frame\n1,1\n", "needs its line"), ("video_frame,fight_frame\n0,\n", "no fight frame")):
        bad.write_text(text)
        with pytest.raises(ValueError, match=word):
            cp.load_timing_csv(bad)
    bad.write_text("video_frame,fight_frame\n0,\n1,1\n")
    assert cp.load_timing_csv(bad).clock_checked is None


def test_the_right_offset_agrees_on_every_picture(tmp_path):
    table = cp.load_timing_csv(timing_csv(tmp_path / "t.csv"))
    check = cp.check_timing_csv(table, states(), pictures(1200), 2 * F)
    assert check.ok, check.issues
    assert (check.compared, check.exact, check.difference_counts) == (1197, 1197, {"0": 1197})
    assert check.offset_frames == pytest.approx(2) and check.csv_offset_frames == pytest.approx(2)
    assert check.absent_leading_video_frames == 3 and check.leading_given_a_state == 0
    assert check.absent_trailing_fight_frames == (1198, 1199, 1200) and check.absent_trailing_used == 0
    assert check.clock_checked_share == pytest.approx(0.9, abs=0.01)
    json.dumps(check.to_dict(), allow_nan=False)


@pytest.mark.parametrize(("frames", "early", "late"), [(1, 1, 0), (3, 0, 0), (0, 2, 2)])
def test_one_frame_off_fails_and_shows_what_it_would_mislabel(tmp_path, frames, early, late):
    table = cp.load_timing_csv(timing_csv(tmp_path / "t.csv", missing=3))
    check = cp.check_timing_csv(table, states(), pictures(1200), frames * F)
    assert not check.ok and check.exact == 0
    assert (check.leading_given_a_state, check.absent_trailing_used) == (early, max(late, 2 - frames))


def test_a_table_of_another_video_fails(tmp_path):
    table = cp.load_timing_csv(timing_csv(tmp_path / "t.csv"))
    assert any("pictures and the table" in i for i in cp.check_timing_csv(table, states(), pictures(1100), 2 * F).issues)
    assert any("not in the telemetry" in i for i in cp.check_timing_csv(table, states(900), pictures(1200), 2 * F).issues)


def test_the_clock_alone_finds_the_frame_and_not_half_of_it():
    rows = states(clock=lambda f: 420 - f / 60)
    for offset in (0.75, 0.75 + 0.2 * F):
        found = cp.verify_alignment_from_timer(timer_rows(rows, offset), rows)
        assert found.ok and found.offset_s == pytest.approx(0.75, abs=1e-6)  # the video itself has whole frames
        assert found.frame_votes[0] == 19 and found.frame_votes[1] == 0


def test_a_clock_with_unread_pictures_at_every_tick_leaves_the_frame_open():
    rows = states(clock=lambda f: 420 - f / 60)
    seen = [r for r in timer_rows(rows, 0.75) if (r.frame - 45) % 60 not in (58, 59, 0, 1, 2)]
    found = cp.verify_alignment_from_timer(seen, rows)
    assert found.ok and abs(found.offset_s - 0.75) <= 4 * F


def panel(left, right):
    picture = np.full((720, 1280, 3), 120, np.uint8)
    for side, colour in (("left", left), ("right", right)):
        x, y, w, h = cp.HUD_LINE[side]
        cv2.rectangle(picture, (x - 5, y - 1), (x + w + 5, y + h), colour, -1)
    return picture


RED, BLUE, YELLOW = (40, 40, 240), (245, 130, 45), (40, 210, 240)


def test_the_hud_line_tells_whose_panel_it_is():
    assert cp.hud_colours(panel(RED, BLUE)) == {"left": "red", "right": "blue"}
    assert cp.hud_colours(panel(BLUE, RED)) == {"left": "blue", "right": "red"}
    assert cp.hud_colours(panel(YELLOW, (120, 120, 120))) == {"left": None, "right": None}


def colour_rows(left, right, n=20):
    return [
        {"frame": k, "t": k / 60, "screen_side": side, "field": "hud_colour", "status": "ok", "value": value}
        for k in range(n) for side, value in (("left", left), ("right", right))
    ]  # fmt: skip


def test_the_order_of_the_colours_needs_both_panels():
    assert cp.tag_sides(colour_rows("red", "blue")).side_of == {"red": "left", "blue": "right"}
    swapped = cp.tag_sides(colour_rows("blue", "red"))
    assert swapped.side_of == {"red": "right", "blue": "left"} and swapped.source == "hud"
    for rows in ([], colour_rows("red", None), colour_rows("red", "red"), colour_rows("blue", "red", 3), colour_rows("red", "blue") + colour_rows("blue", "red")):
        assert cp.tag_sides(rows).source == "assumed"


def swapped_render(tmp_path):
    """Seat 1 is P1 red, but its panel is on the right, as in three of five human renders."""
    rows = states()
    seats = {1: "right", 2: "left"}
    by_colour = tag_rows(rows, 2 * F, seats=SEATS)  # red tag of seat 1 is called `left`
    # A real reader has a row for every picture, also before the fight.
    blank = [obs("damage_pct", side, n, n / 60, None, "unknown") for n in range(3) for side in cp.SIDES]
    damage = blank + damage_rows(rows, 2 * F, seats, end=1200 / 60)
    return rows, damage, by_colour, cp.load_timing_csv(timing_csv(tmp_path / "t.csv"))


def test_a_red_tag_goes_with_a_red_panel_on_the_right(tmp_path):
    rows, damage, tags, table = swapped_render(tmp_path)
    given = evidence()
    common = {"world_ledges": WORLD, "cameras": CAMERAS, "table": table, "red_seat": 1}
    sides = cp.tag_sides(colour_rows("blue", "red"))
    [good] = cp.check_stretches(given["cadence"], given["hud"], damage, tags, rows, sides=sides, **common)
    assert good.verdict.accepted, good.verdict.reasons
    assert good.seat_colours == {1: "red", 2: "blue"} and good.timing.seat_to_side == {1: "right", 2: "left"}
    assert good.projection.tag_height == {"right": pytest.approx(17, abs=0.1), "left": pytest.approx(14, abs=0.1)}
    # Taking red for left measures each fighter against the other one: refused, and no label.
    [bad] = cp.check_stretches(given["cadence"], given["hud"], damage, tags, rows, sides=cp.tag_sides([]), **common)
    assert not bad.verdict.accepted and not bad.verdict.gates["projection_ok"] and not bad.verdict.gates["seat_colour_ok"]


def test_the_table_can_refuse_but_never_moves_the_offset(tmp_path):
    rows, damage, tags, _ = swapped_render(tmp_path)
    given = evidence()
    wrong = cp.load_timing_csv(timing_csv(tmp_path / "w.csv", first=2, missing=3))
    sides = cp.tag_sides(colour_rows("blue", "red"))
    [got] = cp.check_stretches(
        given["cadence"], given["hud"], damage, tags, rows, world_ledges=WORLD, cameras=CAMERAS, sides=sides, table=wrong, red_seat=1
    )  # fmt: skip
    assert got.verdict.offset_s == pytest.approx(2 * F, abs=1e-6)
    assert not got.verdict.accepted and not got.verdict.gates["timing_csv_ok"]
    assert got.timing_csv.difference_counts == {"-1": 1197}
    with pytest.raises(ValueError, match="timing_csv_ok"):
        list(cp.accepted_labels(got.verdict, got.projection))


def test_labels_say_what_video_they_come_from_and_follow_the_table(tmp_path):
    rows, damage, tags, table = swapped_render(tmp_path)
    given = evidence()
    [good] = cp.check_stretches(
        given["cadence"], given["hud"], damage, tags, rows, world_ledges=WORLD, cameras=CAMERAS,
        sides=cp.tag_sides(colour_rows("blue", "red")), table=table, red_seat=1,
    )  # fmt: skip
    source = cp.Provenance("card-1_render", "recompiled_render", "generic_p1_p2", "dev_locked")
    labels = list(cp.accepted_labels(good.verdict, good.projection, source, table))
    assert labels and all(r["video_source"] == "recompiled_render" and r["tag_style"] == "generic_p1_p2" for r in labels)
    assert all(r["split"] == "dev_locked" and r["state_frame"] == table.fight_frame[r["frame"]] <= 1197 for r in labels)
    gone = replace(table, fight_frame={n: f for n, f in table.fight_frame.items() if n != labels[0]["frame"]})
    assert labels[0]["frame"] not in {r["frame"] for r in cp.accepted_labels(good.verdict, good.projection, source, gone)}
    off = replace(table, fight_frame={n: f + 1 for n, f in table.fight_frame.items()})
    with pytest.raises(ValueError, match="table says"):
        list(cp.accepted_labels(good.verdict, good.projection, source, off))


def test_the_tag_height_of_the_first_half_is_tried_on_the_second():
    rows = states()
    same = project(rows, tag_rows(rows, 0.5)).held_out_dy
    assert same["tags"] > 100 and same["dy_p95_px"] < 1.5
    taller = project(rows, tag_rows(rows, 0.5, shift=lambda r: (0.0, -30.0 * (r.t > 10)))).held_out_dy
    assert taller["dy_median_px"] == pytest.approx(30, abs=1)


def test_provenance_knows_its_words():
    for bad in ({"video_source": "hdmi"}, {"tag_style": "names"}, {"split": "train"}):
        with pytest.raises(ValueError, match="must be one of"):
            cp.Provenance(**{"render_id": "a", "video_source": "webcam", "tag_style": "auto"} | bad)


def test_a_dev_card_is_found_in_any_part_of_a_path():
    assert cp.locked_card("x", pathlib.Path("/a/card-000253/video.mp4")) == 253
    assert cp.locked_card("card-253_render") == 253 and cp.locked_card("/b/pair-253/a.csv") == 253
    assert cp.locked_card("card-000425", "/a/1253/b", "card-000429-430-431", "human_20261228") is None


@pytest.mark.parametrize(
    ("more", "word"),
    [
        (["--labels", "l.jsonl"], "needs --video-source"),
        (["--timing-csv", "t.csv", "--video-source", "hdmi_capture"], "belongs to a recompiled_render"),
        (["--timing-csv", "t.csv", "--video-source", "recompiled_render", "--spliced"], "does not go with"),
        (["--render-id", "card-000253_render", "--split", "val"], "DEV for good"),
        (["--tag-style", "player_name", "--tags", "port"], "contradicts"),
    ],
)
def test_the_command_refuses_a_mixed_up_origin(more, word, capsys):
    with pytest.raises(SystemExit):
        cp.main(["none.avi", *more])
    assert word in capsys.readouterr().err


def test_a_render_never_counts_as_hdmi(tmp_path):
    video = write_video(tmp_path / "a.avi", [noise(k) for k in range(60)])
    args = [str(video), "--video-source", "recompiled_render", "--tag-style", "generic_p1_p2", "--report", str(tmp_path / "r.json")]
    assert cp.main(args) == 1
    report = json.loads((tmp_path / "r.json").read_text())
    assert (report["video_source"], report["tag_style"], report["validates_hdmi_capture"]) == ("recompiled_render", "generic_p1_p2", False)


# -------------------------------------------------------------------------- isolation


def test_readers_never_import_the_preflight():
    for path in READERS.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [f"{node.module or ''}.{a.name}" for a in node.names]
            elif isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.startswith("smash_vl."):
                names = [node.value]
            assert not [n for n in names if "capture_preflight" in n or "stage_camera" in n or "eval" in n.split(".")], path


def test_loading_the_readers_does_not_load_the_preflight():
    code = (
        "import importlib, pathlib, sys\n"
        f"[importlib.import_module('smash_vl.readers.' + f.stem) for f in pathlib.Path({str(READERS)!r}).glob('*.py') if f.stem != '__init__']\n"
        "print([m for m in sys.modules if 'preflight' in m or 'stage_camera' in m or m.startswith('smash_vl.eval')])\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "[]"
