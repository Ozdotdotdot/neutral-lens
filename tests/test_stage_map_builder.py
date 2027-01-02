"""Synthetic checks of the stage map builder. Stage, cameras, and features here are all made up."""

from __future__ import annotations

import pathlib
import subprocess
import sys

import cv2
import numpy as np
import pytest

from smash_vl.eval import stage_map_builder as sb
from smash_vl.eval.stage_camera import StageCamera, StageMap

FOCAL, PITCH = 1375.0, 0.1
HEIGHTS = {"a": 18.0, "b": 13.0}


def make_cameras(rng, n):
    """Cameras as in the game: they pan, zoom, and turn a little, and always look slightly down."""
    x = rng.uniform(-45, 45, n)
    return np.c_[rng.uniform(-0.09, 0.09, n), x, rng.uniform(20, 70, n), rng.uniform(130, 300, n), np.full(n, PITCH), np.zeros(n)]


def make_stage(rng, n):
    """A flat deck with things below, behind, and on it."""
    deck = np.c_[rng.uniform(-78, 78, n // 2), np.zeros(n // 2), rng.uniform(-35, 25, n // 2)]
    rest = np.c_[rng.uniform(-85, 85, n - n // 2), rng.uniform(-50, 60, n - n // 2), rng.uniform(-90, 20, n - n // 2)]
    return np.r_[deck, rest]


def make_frames(rng, cameras, points, *, drifting=0, noise=0.3, clutter=60):
    """Keyframes of two matches. `drifting` features hang on a far wall that slides along with time."""
    looks = rng.uniform(0, 160, (len(points) + drifting, 128))
    wall = np.c_[rng.uniform(-120, 120, drifting), rng.uniform(-40, 80, drifting), np.full(drifting, -100.0)]
    frames = []
    for i, camera in enumerate(cameras):
        t = 4.0 * i
        there = np.r_[points, wall + (0.6 * t, 0, 0)]
        pixels = sb.project(np.repeat(camera[None], len(there), axis=0), there, FOCAL) + rng.normal(0, noise, (len(there), 2))
        seen = np.flatnonzero(((pixels > 0) & (pixels < (1280, 720))).all(axis=1) & (rng.random(len(there)) < 0.8))
        look = np.r_[looks[seen] + rng.normal(0, 6, (len(seen), 128)), rng.uniform(0, 160, (clutter, 128))]
        at = np.r_[pixels[seen], rng.uniform((0, 0), (1280, 720), (clutter, 2))]
        tags = []
        for name, x in (("a", rng.uniform(-75, -20)), ("b", rng.uniform(20, 75))):
            y = rng.choice([0.0, rng.uniform(0, 40)])
            u, v = sb.project(camera[None], np.array([[x, y + HEIGHTS[name], 0.0]]), FOCAL)[0]
            tags.append(sb.TagFix(name, x, y, u + rng.normal(0, 2), v + rng.normal(0, 5)))
        order = rng.permutation(len(at))
        frames.append(sb.Keyframe(at[order], np.clip(look[order], 0, 255).astype(np.uint8), tuple(tags), f"m{i % 2}", t))
    return frames, looks


@pytest.fixture(scope="module")
def built():
    rng = np.random.default_rng(5)
    points, cameras = make_stage(rng, 420), make_cameras(rng, 36)
    frames, looks = make_frames(rng, cameras, points, drifting=80)
    stage, report = sb.build_stage_map(frames, sb.BuildConfig(neighbours=8))
    return stage, report, points, looks


def rows_of(camera, n):
    return np.repeat(np.asarray(camera)[None], n, axis=0)


# ------------------------------------------------------------------------- geometry


def test_many_cameras_project_as_one_stage_camera_does():
    rng = np.random.default_rng(0)
    points = make_stage(rng, 30)
    yaw, x, y, z, pitch, roll = row = np.array([0.08, 12.0, 40.0, 210.0, 0.11, -0.02])
    one = StageCamera(x, y, z, yaw, pitch, roll, FOCAL)
    assert np.allclose(sb.project(rows_of(row, 30), points, FOCAL), one.project(points))
    away = points - (x, y, z)
    assert np.allclose(sb.rays(rows_of(row, 30), one.project(points), FOCAL), away / np.linalg.norm(away, axis=1, keepdims=True))
    assert np.allclose(sb._angles(sb.rotations(row)[0]), (yaw, pitch, roll))


def test_two_tags_give_the_camera_when_it_looks_straight():
    config = sb.BuildConfig(focal=FOCAL, pitch=PITCH)
    camera = np.array([0.0, 14.0, 45.0, 190.0, PITCH, 0.0])
    world = np.array([[-30.0, 5.0, 0], [42.0, 0.0, 0]])
    seen = sb.project(rows_of(camera, 2), world + [[0, HEIGHTS["a"], 0], [0, HEIGHTS["b"], 0]], FOCAL)
    tags = [sb.TagFix(n, *w[:2], *p) for n, w, p in zip("ab", world, seen)]
    assert np.allclose(sb.camera_from_tags(tags, config, HEIGHTS), camera)
    assert sb.camera_from_tags(tags[:1], config) is None
    assert sb.camera_from_tags([tags[0], tags[0]._replace(x=-20.0)], config) is None  # too close together


def test_triangulation_finds_the_points_and_survives_wrong_sightings():
    rng = np.random.default_rng(1)
    points, cameras = make_stage(rng, 60), make_cameras(rng, 10)
    frame, point = (g.ravel() for g in np.meshgrid(np.arange(10), np.arange(60), indexing="ij"))
    pixels = sb.project(cameras[frame], points[point], FOCAL)
    tracks = sb.Tracks(frame, point, point, pixels, 60)
    assert np.abs(sb.triangulate(cameras, FOCAL, tracks) - points).max() < 1e-6
    tracks.pixels = pixels + rng.normal(0, 0.3, pixels.shape)
    wrong = (point % 3 == 0) & (frame == point % 10)
    tracks.pixels[wrong] += 45
    found = sb.triangulate_robust(cameras, FOCAL, tracks, 2.5)
    assert np.median(np.linalg.norm(found - points, axis=1)) < 0.25
    assert (sb.errors(cameras, found, FOCAL, tracks)[wrong] > 10).all()


def test_one_ray_or_parallel_rays_give_no_point():
    camera = np.array([0.0, 0, 40, 200, PITCH, 0])
    tracks = sb.Tracks(np.array([0, 0, 1]), np.array([0, 1, 1]), np.arange(3), np.full((3, 2), 300.0), 2)
    assert np.isnan(sb.triangulate(np.array([camera, camera]), FOCAL, tracks)).all()


def test_epipolar_distance_knows_true_from_false_partners():
    rng = np.random.default_rng(2)
    points = make_stage(rng, 50)
    a, b = make_cameras(rng, 2)
    pa, pb = (sb.project(rows_of(c, 50), points, FOCAL) for c in (a, b))
    assert sb.epipolar_px(a, b, pa, pb, FOCAL).max() < 1e-6
    assert np.median(sb.epipolar_px(a, b, pa, pb[::-1], FOCAL)) > 5


# --------------------------------------------------------------------------- tracks


def test_a_track_never_shows_one_point_twice_in_a_picture():
    frames = [sb.Keyframe(np.arange(8.0).reshape(4, 2), np.zeros((4, 128))) for _ in range(3)]
    matches = {(0, 1): np.array([[0, 0], [1, 1]]), (1, 2): np.array([[0, 0], [1, 1]]), (0, 2): np.array([[1, 0]])}
    tracks = sb.link_tracks(frames, matches)
    assert tracks.count == 2
    assert len({(f, p) for f, p in zip(tracks.frame, tracks.point)}) == len(tracks.frame) == 6
    assert sb.link_tracks(frames, {}).count == 0


def test_matches_are_mutual_and_clear():
    a = np.eye(4, 128, dtype=np.float32)
    assert sb.match_features(a, a[[2, 0, 1]], 0.75).tolist() == [[0, 1], [1, 2], [2, 0]]
    assert len(sb.match_features(a, np.r_[a, a], 0.75)) == 0  # two equal candidates


# ---------------------------------------------------------------- adjustment and axes


def test_bundle_adjustment_repairs_disturbed_cameras_and_focal_length():
    rng = np.random.default_rng(3)
    points, cameras = make_stage(rng, 150), make_cameras(rng, 12)
    frames, _ = make_frames(rng, cameras, points)
    frame, point = (g.ravel() for g in np.meshgrid(np.arange(12), np.arange(150), indexing="ij"))
    tracks = sb.Tracks(frame, point, point, sb.project(cameras[frame], points[point], FOCAL) + rng.normal(0, 0.3, (1800, 2)), 150)
    off = cameras + rng.normal(0, 1, cameras.shape) * (0.02, 1.5, 1.5, 4, 0, 0)
    start = sb.Solution(off, sb.triangulate(off, 1340.0, tracks), 1340.0, {"a": 16.0, "b": 16.0})
    before = np.median(sb.errors(start.cameras, start.points, start.focal, tracks))
    done = sb.bundle_adjust(start, frames, tracks, rounds=60)
    assert before > 2 and np.median(sb.errors(done.cameras, done.points, done.focal, tracks)) < 0.5
    assert abs(done.focal - FOCAL) < 15


def test_the_world_can_move_without_moving_a_pixel():
    rng = np.random.default_rng(4)
    points, cameras = make_stage(rng, 40), make_cameras(rng, 40)
    turn = cv2.Rodrigues(np.array([0.05, -0.08, 0.03]))[0]
    moved = sb.move_world(sb.Solution(cameras, points, FOCAL, {}), 1.3, turn, np.array([3.0, -7, 2]))
    assert np.abs(moved.points - points).max() > 5
    assert np.allclose(sb.project(moved.cameras, moved.points, FOCAL), sb.project(cameras, points, FOCAL))


def test_deck_and_tags_restore_the_world_axes():
    rng = np.random.default_rng(6)
    points, cameras = make_stage(rng, 300), make_cameras(rng, 25)
    frames, _ = make_frames(rng, cameras, points)
    true = sb.Solution(cameras, points, FOCAL, dict(HEIGHTS))
    crooked = sb.move_world(true, 1.05, cv2.Rodrigues(np.array([0.04, 0.05, -0.02]))[0], np.array([2.0, 6.0, -5.0]))
    again, deck = sb.align_world(crooked, frames)
    assert np.abs(again.points - points).max() < 2.0 and deck.points > 100
    assert all(abs(again.heights[k] - HEIGHTS[k]) < 1.0 for k in HEIGHTS)


def test_no_deck_is_an_error_not_a_guess():
    rng = np.random.default_rng(7)
    with pytest.raises(ValueError, match="no flat deck"):
        sb.find_deck(rng.uniform((-80, 30, -40), (80, 90, 40), (300, 3)))


def test_find_deck_handles_flat_two_dimensional_stage():
    """A flat 2D stage has near-zero z spread; fitting slope_z must not blow up the tilt."""
    rng = np.random.default_rng(12)
    deck = np.c_[rng.uniform(-70, 70, 120), rng.normal(2.5, 0.12, 120), rng.normal(0.5, 0.08, 120)]
    rest = np.c_[rng.uniform(-70, 70, 80), rng.uniform(15, 40, 80), rng.normal(0.5, 0.08, 80)]
    found = sb.find_deck(np.r_[deck, rest])
    assert abs(found.height - 2.5) < 0.2 and found.slope_z == 0.0 and abs(found.slope_x) < 0.02 and found.points >= 100


def test_bundle_adjustment_respects_fix_focal_and_focal_bounds():
    rng = np.random.default_rng(13)
    points, cameras = make_stage(rng, 120), make_cameras(rng, 10)
    frames, _ = make_frames(rng, cameras, points)
    frame, point = (g.ravel() for g in np.meshgrid(np.arange(10), np.arange(120), indexing="ij"))
    tracks = sb.Tracks(frame, point, point, sb.project(cameras[frame], points[point], FOCAL) + rng.normal(0, 0.3, (1200, 2)), 120)
    off = cameras + rng.normal(0, 1, cameras.shape) * (0.01, 1.0, 1.0, 3, 0, 0)
    start = sb.Solution(off, sb.triangulate(off, 1300.0, tracks), 1300.0, {"a": 16.0, "b": 16.0})
    fixed = sb.bundle_adjust(start, frames, tracks, fix_focal=True, rounds=15)
    assert fixed.focal == 1300.0
    bounded = sb.bundle_adjust(start, frames, tracks, focal_bounds=(1250.0, 1320.0), rounds=15)
    assert 1250.0 <= bounded.focal <= 1320.0


def test_build_survives_dominant_moving_far_background():
    """A large distant background that oscillates vertically must not hijack pass-1 matching or BA."""
    rng = np.random.default_rng(14)
    points, cameras = make_stage(rng, 180), make_cameras(rng, 28)
    n_bg = 400
    looks = rng.uniform(0, 160, (len(points) + n_bg, 128))
    wall = np.c_[rng.uniform(-400, 400, n_bg), rng.uniform(-100, 250, n_bg), np.full(n_bg, -600.0)]
    frames = []
    for i, camera in enumerate(cameras):
        t = 4.0 * i
        # Far background oscillates vertically while the stage stays rigid.
        dy_bg = 80.0 * np.sin(0.5 * i)
        there = np.r_[points, wall + (0.0, dy_bg, 0.0)]
        pixels = sb.project(np.repeat(camera[None], len(there), axis=0), there, FOCAL) + rng.normal(0, 0.3, (len(there), 2))
        seen = np.flatnonzero(((pixels > 0) & (pixels < (1280, 720))).all(axis=1) & (rng.random(len(there)) < 0.85))
        look = looks[seen] + rng.normal(0, 5, (len(seen), 128))
        tags = []
        for name, x in (("a", rng.uniform(-75, -20)), ("b", rng.uniform(20, 75))):
            y = rng.choice([0.0, rng.uniform(0, 40)])
            u, v = sb.project(camera[None], np.array([[x, y + HEIGHTS[name], 0.0]]), FOCAL)[0]
            tags.append(sb.TagFix(name, x, y, u + rng.normal(0, 1.5), v + rng.normal(0, 3)))
        frames.append(sb.Keyframe(pixels[seen], np.clip(look, 0, 255).astype(np.uint8), tuple(tags), f"m{i % 2}", t))
    stage, report = sb.build_stage_map(frames, sb.BuildConfig(neighbours=8))
    assert report.deck is not None and report.points >= 80 and report.tag_dx_median_px < 4.0
    unit = sb._unit(stage.descriptors)
    bg_hits = (unit @ sb._unit(looks[len(points) :]).T).max(axis=1) > 0.95
    assert bg_hits.mean() < 0.02


# --------------------------------------------------------------------------- the map


def test_the_whole_build_recovers_stage_and_camera(built):
    stage, report, points, looks = built
    assert report.deck is not None and abs(report.focal - FOCAL) < 40 and abs(np.radians(report.pitch_deg) - PITCH) < 0.01
    assert report.points > 200 and report.registered >= 30
    away = np.linalg.norm(stage.points[:, None] - points[None], axis=2).min(axis=1)
    assert np.median(away) < 1.0 and np.quantile(away, 0.95) < 3.0

    # Cameras and pictures that the build never saw.
    rng = np.random.default_rng(99)
    grid = np.array([(-80.0, 0.0), (80.0, 0.0), (0.0, 0.0), (-40.0, 24.0), (40.0, 24.0), (0.0, 47.0)])
    miss = []
    for camera in make_cameras(rng, 12):
        pixels = sb.project(rows_of(camera, len(points)), points, FOCAL) + rng.normal(0, 0.3, (len(points), 2))
        seen = ((pixels > 0) & (pixels < (1280, 720))).all(axis=1)
        frame = sb.Keyframe(pixels[seen], np.clip(looks[: len(points)][seen] + rng.normal(0, 6, (seen.sum(), 128)), 0, 255))
        found = sb.register(stage, frame)
        assert found is not None
        miss.append(np.abs(found.project(grid) - sb.project(rows_of(camera, 6), np.c_[grid, np.zeros(6)], FOCAL)).max())
    assert np.median(miss) < 4 and max(miss) < 10


def test_what_drifts_is_not_in_the_map(built):
    stage, _, points, looks = built
    unit = sb._unit(stage.descriptors)
    drifting = (unit @ sb._unit(looks[len(points) :]).T).max(axis=1) > 0.95
    fixed = (unit @ sb._unit(looks[: len(points)]).T).max(axis=1) > 0.95
    assert fixed.mean() > 0.95 and drifting.mean() < 0.02


def test_only_confirmed_looks_enter_the_map():
    """One picture shows a fighter in front of the point: right place, wrong look."""
    rng = np.random.default_rng(9)
    cameras, point = make_cameras(rng, 8), np.array([[5.0, 0.0, 0.0]])
    day, night, fighter = rng.uniform(0, 160, (3, 128))
    looks = [day, day, day, night, night, night, night, fighter]
    pixels = sb.project(cameras, np.repeat(point, 8, axis=0), FOCAL)
    frames = [sb.Keyframe(p[None], look[None].astype(np.uint8), (), f"m{i % 2}", 9.0 * i) for i, (p, look) in enumerate(zip(pixels, looks))]
    tracks = sb.Tracks(np.arange(8), np.zeros(8, int), np.zeros(8, int), pixels, 1)
    stage = sb.assemble_map(sb.Solution(cameras, point, FOCAL, {}), frames, tracks)
    alike = sb._unit(stage.descriptors) @ sb._unit(np.array([day, night, fighter])).T
    assert (alike.max(axis=0) > 0.99).tolist() == [True, True, False]


def test_attach_takes_the_missed_sighting_and_not_a_mere_neighbour():
    rng = np.random.default_rng(10)
    cameras, point = make_cameras(rng, 3), np.array([[5.0, 0.0, 0.0]])
    look, other = rng.uniform(0, 160, (2, 128))
    at = sb.project(cameras, np.repeat(point, 3, axis=0), FOCAL)
    frames = [
        sb.Keyframe(at[:1], look[None]),
        sb.Keyframe(np.array([at[1] + 0.5, at[1] + 300]), np.array([look, other])),  # it is there, unmatched
        sb.Keyframe(np.array([at[2] + 0.5, at[2] + 300]), np.array([other, look])),  # its look is elsewhere
    ]
    known = sb.Tracks(np.array([0]), np.array([0]), np.array([0]), at[:1], 1)
    more = sb.attach(sb.Solution(cameras, point, FOCAL, {}), frames, known, np.array([True]))
    assert list(zip(more.frame.tolist(), more.key.tolist())) == [(0, 0), (1, 0)]


def test_the_check_scores_a_map_on_tags_it_never_saw(tmp_path):
    """A right camera passes with small errors, one that is 5 units off to the side does not."""
    camera = np.array([0.0, 0, 45, 220, PITCH, 0])
    n = 240
    x, y = np.c_[np.linspace(-85, 40, n), np.linspace(70, -30, n)], np.zeros((n, 2))
    np.savez(tmp_path / "state.npz", frame=np.arange(1, n + 1), x=x, y=y, status=np.zeros((n, 2), int))
    (tmp_path / "timing.csv").write_text("video_frame,fight_frame\n" + "".join(f"{i},{i - 1 if 2 <= i else ''}\n" for i in range(n)))

    def audit(shift):
        seen = StageCamera(shift, 45, 220, 0.0, PITCH, 0.0, FOCAL).to_dict()
        rows = []
        for i in range(2, n):
            world = np.c_[x[i - 2], y[i - 2] + (18, 13), np.zeros(2)]
            for side, (u, v) in zip(("left", "right"), sb.project(rows_of(camera, 2), world, FOCAL)):
                rows.append({"frame": i, "t": i / 60, "screen_side": side, "field": "fighter_pos", "status": "ok",
                             "value": {"x": u, "y": v, "offscreen": False}})  # fmt: skip
            value = seen if i % 4 else None
            rows.append({"frame": i, "t": i / 60, "screen_side": "global", "field": "camera", "status": "ok", "value": value})
        return sb.check_map(rows, tmp_path / "timing.csv", tmp_path / "state.npz")

    good = audit(0.0)
    assert good.ok and good.overall["dx_p95_px"] < 0.1 and good.camera_frames / good.video_frames == pytest.approx(0.75, abs=0.01)
    # The preflight measures heights with the scale at the feet, so perspective adds a little.
    assert good.tag_height == pytest.approx({"left": 18.0, "right": 13.0}, abs=0.3)
    assert not audit(5.0).ok


def test_a_point_needs_time_matches_and_an_angle():
    rng = np.random.default_rng(8)
    cameras = make_cameras(rng, 6)
    point = np.array([[10.0, 0.0, -5.0]])
    tracks = sb.Tracks(np.arange(6), np.zeros(6, int), np.zeros(6, int), sb.project(cameras, np.repeat(point, 6, axis=0), FOCAL), 1)
    solution = sb.Solution(cameras, point, FOCAL, {})

    def rigid(match=lambda i: f"m{i % 2}", t=lambda i: 5.0 * i, solution=solution):
        frames = [sb.Keyframe(np.zeros((1, 2)), np.zeros((1, 128)), (), match(i), t(i)) for i in range(6)]
        return bool(sb.rigid_points(solution, frames, tracks)[0])

    assert rigid()
    assert not rigid(t=lambda i: 0.1 * i)  # one moment
    assert not rigid(match=lambda i: "m0" if i else "m1", t=lambda i: 0.0 if i else 90.0)
    assert not rigid(solution=sb.Solution(cameras, point + (0, 0, -400), FOCAL, {}))  # far away, and off by pixels


def test_real_pixels_make_the_round_trip(tmp_path):
    """Painted pictures of a textured deck and wall, through SIFT, the file, and `StageMap.locate`."""
    rng = np.random.default_rng(11)
    texture = cv2.resize(rng.integers(0, 256, (27, 48, 3), np.uint8), (1280, 720), interpolation=cv2.INTER_CUBIC)
    # Two planes, each as four corners in the world: the deck, and a wall behind it.
    planes = [np.array([(-110.0, -45, -60), (110, -45, -60), (110, 75, -60), (-110, 75, -60)]),
              np.array([(-80.0, 0, -40), (80, 0, -40), (80, 0, 30), (-80, 0, 30)])]  # fmt: skip
    corners = np.float32([(0, 0), (1280, 0), (1280, 720), (0, 720)])

    def paint(camera):
        picture = np.full((720, 1280, 3), 90, np.uint8)
        for k, plane in enumerate(planes):
            matrix = cv2.getPerspectiveTransform(corners, np.float32(sb.project(rows_of(camera, 4), plane, FOCAL)))
            look = texture[:, ::-1] if k else texture
            inside = cv2.warpPerspective(np.full((720, 1280), 255, np.uint8), matrix, (1280, 720)) > 0
            picture[inside] = cv2.warpPerspective(look, matrix, (1280, 720), flags=cv2.INTER_AREA)[inside]
        return picture

    frames = []
    for i, camera in enumerate(make_cameras(rng, 18)):
        tags = []
        for name, x in (("a", rng.uniform(-70, -20)), ("b", rng.uniform(20, 70))):
            u, v = sb.project(camera[None], np.array([[x, HEIGHTS[name], 0.0]]), FOCAL)[0]
            tags.append(sb.TagFix(name, x, 0.0, u + rng.normal(0, 1.5), v + rng.normal(0, 3)))
        frames.append(sb.Keyframe(*sb.features_of(paint(camera)), tuple(tags), f"m{i % 2}", 5.0 * i))
    stage, report = sb.build_stage_map(frames, sb.BuildConfig(neighbours=6, adjust_points=500))
    stage.save(tmp_path / "map.npz")
    stage = StageMap.load(tmp_path / "map.npz")
    grid = np.array([(-80.0, 0.0), (80.0, 0.0), (0.0, 0.0), (0.0, 40.0)])
    miss = []
    for camera in make_cameras(rng, 6):
        found = stage.locate(paint(camera))
        assert found is not None
        miss.append(np.abs(found.project(grid) - sb.project(rows_of(camera, 4), np.c_[grid, np.zeros(4)], FOCAL)).max())
    assert np.median(miss) < 4 and report.points > 100


def test_too_little_to_build_from_is_refused():
    frames = [sb.Keyframe(np.zeros((0, 2)), np.zeros((0, 128)))] * 20
    with pytest.raises(ValueError, match="need 8"):
        sb.build_stage_map(frames)


def test_a_camera_that_contradicts_the_tags_is_refused(built):
    stage, _, points, looks = built
    camera = np.array([0.0, 0, 45, 220, PITCH, 0])
    pixels = sb.project(rows_of(camera, len(points)), points, FOCAL)
    u = sb.project(camera[None], np.array([[20.0, 15, 0]]), FOCAL)[0, 0]
    frame = sb.Keyframe(pixels, looks[: len(points)], (sb.TagFix("a", 20.0, 0.0, u, 300.0),))
    assert sb.register(stage, frame) is not None
    frame.tags = (sb.TagFix("a", 20.0, 0.0, u + 200, 300.0),)
    assert sb.register(stage, frame) is None


def test_no_reader_imports_the_builder():
    readers = pathlib.Path(sb.__file__).resolve().parents[1] / "readers"
    assert not [p for p in readers.rglob("*.py") if "stage_map_builder" in p.read_text(encoding="utf-8")]
    code = "import sys, smash_vl.readers.tracking, smash_vl.readers.damage\nassert not [m for m in sys.modules if m.startswith('smash_vl.eval')]"
    subprocess.run([sys.executable, "-c", code], check=True, cwd=readers.parents[1])


def test_z0_camera_solver_and_symmetric_edge_inference():
    from smash_vl.eval.stage_camera import infer_symmetric_edge_x, solve_z0_camera

    # Symmetric stage snapped to standard 79.99 edge
    rng = np.random.default_rng(0)
    xs = rng.uniform(-79.8, 79.8, size=(300, 2))
    ys = np.zeros_like(xs)
    assert infer_symmetric_edge_x(xs, ys) == pytest.approx(79.99, abs=1e-6)
    # Asymmetric walk-off stage must be refused cleanly
    xs_asym = rng.uniform(-40.0, 95.0, size=(300, 2))
    assert infer_symmetric_edge_x(xs_asym, ys) is None

    # Exact synthetic Z=0 projection recovery
    true_scale, true_cx, true_deck_y = 6.0, 640.0, 480.0
    w0, w1 = (-42.0, 10.0), (38.0, 0.0)
    p0 = (true_cx + true_scale * w0[0], true_deck_y - true_scale * (w0[1] + 16.0))
    p1 = (true_cx + true_scale * w1[0], true_deck_y - true_scale * (w1[1] + 16.0))
    cam = solve_z0_camera(p1, p0, w0, w1)  # intentionally swapped pixel order
    assert cam is not None
    assert cam.scale == pytest.approx(true_scale, abs=1e-6)
    assert cam.cx == pytest.approx(true_cx, abs=1e-6)
    assert cam.deck_y == pytest.approx(true_deck_y, abs=1e-6)
    ll, rl = cam.ledges(79.99)
    assert ll == pytest.approx((true_cx - true_scale * 79.99, true_deck_y), abs=1e-4)
    assert rl == pytest.approx((true_cx + true_scale * 79.99, true_deck_y), abs=1e-4)

    # Vertical disagreement outlier must be rejected
    bad_p1 = (p1[0], p1[1] + 40.0)
    assert solve_z0_camera(p0, bad_p1, w0, w1) is None
