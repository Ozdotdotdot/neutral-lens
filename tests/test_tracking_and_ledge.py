"""Synthetic tests for stage and fighter tracking, ledge departures, and review sheets."""

import ast
import json
import pathlib

import cv2
import numpy as np
import pytest

from smash_vl.eval import review_clips
from smash_vl.geometry import ScreenGeometry
from smash_vl.readers import ledge, tracking
from smash_vl.readers.ledge import (
    OPTIONS,
    OUTCOMES,
    LedgeDepartureDetector,
    LedgeDepartureEvent,
    merge_ledge_streams,
)
from smash_vl.readers.tracking import (
    FighterTracker,
    MarkerDetection,
    StageGeometry,
    assign_pair,
    detect_bubbles,
    detect_tags,
    observe_tracking,
)
from smash_vl.schema import Observation, StockLossEvent, read_jsonl, write_jsonl

FPS = 30.0
RED, BLUE = (40, 20, 225), (235, 140, 40)  # BGR, as on broadcast tags
LEFT, RIGHT, DECK = 240.0, 1040.0, 430.0  # stage at zoom 1, canonical pixels


# --------------------------------------------------------------------------- drawing


def _world() -> np.ndarray:
    """A big static scene: soft noise behind, and a textured deck with sharp ends."""
    rng = np.random.default_rng(3)
    noise = cv2.resize(rng.integers(60, 100, (45, 80, 3), dtype=np.uint8), (2560, 1440), interpolation=cv2.INTER_CUBIC)
    x0, x1, y = int(LEFT) + 640, int(RIGHT) + 640, int(DECK) + 360
    noise[y : y + 16, x0:x1] = (90, 190, 230)
    noise[y + 16 : y + 90, x0:x1] = (30, 35, 70)
    for _ in range(170):
        cx, cy = int(rng.integers(x0 + 8, x1 - 8)), int(rng.integers(y + 26, y + 80))
        cv2.circle(noise, (cx, cy), int(rng.integers(2, 6)), [int(rng.integers(80, 230))] * 3, -1)
    return noise


WORLD = _world()


class Camera:
    """Zoom about the picture centre, then shift."""

    def __init__(self, zoom=1.0, dx=0.0, dy=0.0):
        self.zoom, self.dx, self.dy = zoom, dx, dy

    def __call__(self, x, y):
        return 640 + self.zoom * (x - 640) + self.dx, 360 + self.zoom * (y - 360) + self.dy

    def view(self):
        a, b = 640 - self.zoom * 1280 + self.dx, 360 - self.zoom * 720 + self.dy
        matrix = np.float32([[self.zoom, 0, a], [0, self.zoom, b]])
        return cv2.warpAffine(WORLD, matrix, (1280, 720), flags=cv2.INTER_AREA)


def draw_tag(img, x, y, colour, name="P1"):
    """A dark name bar with white letters, and the triangle whose tip is at `(x, y)`."""
    x, y = int(round(x)), int(round(y))
    x0, x1, y0, y1 = max(0, x - 40), min(1280, x + 40), max(0, y - 42), max(0, y - 14)
    img[y0:y1, x0:x1] = (0.45 * img[y0:y1, x0:x1]).astype(np.uint8)
    (w, _), _ = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.putText(img, name, (x - w // 2, y - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.fillPoly(img, [np.int32([[x - 7, y - 8], [x + 7, y - 8], [x, y]])], colour)


def draw_bubble(img, x, y, colour, radius=45):
    cv2.circle(img, (x, y), radius, (150, 150, 150), -1)
    cv2.circle(img, (x, y), radius, colour, 3)


def draw_logo(img, x, y, colour, radius=47):
    """Round artwork of a broadcast: a ring in a player's colour around a drawing that never changes."""
    cv2.circle(img, (x, y), radius, (160, 170, 60), -1)
    cv2.ellipse(img, (x, y), (26, 18), 20, 0, 360, (40, 170, 240), -1)
    cv2.circle(img, (x - 9, y - 4), 5, (30, 30, 30), -1)
    cv2.circle(img, (x, y), radius, colour, 3)


def draw_living_bubble(img, x, y, colour, n, radius=47):
    """The magnifying bubble: the scenery behind the fighter, and the fighter, who never stands still."""
    draw_bubble(img, x, y, colour, radius)
    inside = np.zeros(img.shape[:2], np.uint8)
    cv2.circle(inside, (x, y), radius - 3, 255, -1)
    fighter = img.copy()
    draw_body(fighter, Camera(0.7, x - 192, y - 108), (0.0, -50.0), LOOKS["left"], n)  # its middle is at (x, y)
    img[inside > 0] = fighter[inside > 0]


def scene(camera, p1=None, p2=None):
    """`p1`, `p2` are world positions of the triangle tips; the first drawn may be covered."""
    img = camera.view()
    for world, colour, name in ((p1, RED, "Ana"), (p2, BLUE, "Bo7")):
        if world is not None:
            draw_tag(img, *camera(*world), colour, name)
    return img


def draw_body(img, camera, tip, look, n):
    """An invented figure below the tag: head, coat, belt, and limbs that never stand still."""
    skin, coat, trousers = look
    swing = 14 * np.sin(0.9 * n)

    def at(dx, dy):
        x, y = camera(tip[0] + dx, tip[1] + dy)
        return int(round(x)), int(round(y))

    thick = max(1, int(round(16 * camera.zoom)))
    for sign in (-1, 1):
        cv2.line(img, at(sign * 9, 74), at(sign * (14 + swing), 100), trousers, thick, cv2.LINE_AA)
        cv2.line(img, at(sign * 18, 40), at(sign * 34, 58 + sign * swing), coat, thick, cv2.LINE_AA)
    cv2.rectangle(img, at(-23, 28), at(23, 80), coat, -1)
    for k in range(4):  # folds that move with the pose, light and dark
        x = -23 + (11 * k + 7 * n) % 40
        shade = [min(255, int(c * (1.7 if k % 2 else 0.35))) for c in coat]
        cv2.rectangle(img, at(x, 28), at(x + 6, 80), shade, -1)
    cv2.rectangle(img, at(-23, 60), at(23, 66), (30, 200, 240), -1)
    cv2.circle(img, at(0, 20), int(round(17 * camera.zoom)), skin, -1, cv2.LINE_AA)


LOOKS = {
    "left": ((150, 190, 240), (60, 150, 40), (40, 80, 30)),
    "right": ((200, 215, 235), (150, 40, 130), (90, 20, 70)),
}


def body_scene(n, camera, p1, p2, tags):
    """Fighters with bodies. `tags` false: hidden, as the game does when the camera is close."""
    img = camera.view()
    for side, tip in (("right", p2), ("left", p1)):
        if tip is not None:
            draw_body(img, camera, tip, LOOKS[side], n)
    for tip, colour, name in ((p1, RED, "Ana"), (p2, BLUE, "Bo7")):
        if tags and tip is not None:
            draw_tag(img, *camera(*tip), colour, name)
    return img


def track(pictures, **options):
    frames = ((n, n / FPS, picture) for n, picture in enumerate(pictures))
    rows = list(observe_tracking(frames, ScreenGeometry.full(), **options))
    assert [r.field for r in rows[:3]] == ["stage_ledges", "fighter_pos", "fighter_pos"]
    return {"stage": rows[0::3], "left": rows[1::3], "right": rows[2::3]}


def check_side(rows, truth, *, coverage, tol=6.0):
    """Every answer must be right; `truth[n]` is the tip on screen, or None when not drawn."""
    drawn = answered = 0
    for row, want in zip(rows, truth, strict=True):
        drawn += want is not None
        if row.value is None:
            assert row.status in ("unknown", "starting") and row.confidence is None
            continue
        assert want is not None, f"answer at {row.t} without a marker"
        assert np.hypot(row.value["x"] - want[0], row.value["y"] - want[1]) <= tol, (row.t, row.value, want)
        answered += 1
    assert answered >= coverage * drawn, (answered, drawn)


# ------------------------------------------------------------------------- detection


def test_tags_are_told_from_look_alikes():
    img = Camera().view()
    draw_tag(img, 400, 300, RED)
    draw_tag(img, 700, 250, BLUE)
    cv2.circle(img, (200, 200), 8, RED, -1)  # an apple
    cv2.fillPoly(img, [np.int32([[900, 210], [914, 210], [907, 202]])], RED)  # points up
    img[560:575, 100:500] = BLUE  # a river
    found = [d for d in detect_tags(img) if d.label >= 0.35]
    found.sort(key=lambda d: d.x)
    assert [d.side for d in found] == ["left", "right"]
    for d, (x, y) in zip(found, [(400, 300), (700, 250)]):
        assert abs(d.x - x) <= 2 and abs(d.y - y) <= 2


def test_blue_scenery_and_coloured_glow_are_rejected_as_tags():
    """Pale cyan crystals, clustered blue scenery, vertical slivers, and orange glows must not pass as blue tags."""
    img = Camera().view()
    # Real isolated royal-blue tag with white letters, sitting above a same-colour blue fighter body (must be kept).
    draw_tag(img, 300, 300, BLUE, "Bo7")
    cv2.rectangle(img, (280, 306), (320, 398), BLUE, -1)
    # 1. Pale cyan crystal (H~103, S~145) with white specks above it.
    cyan = (205, 175, 90)
    draw_tag(img, 500, 300, cyan, "Bo7")
    # 2. Royal-blue triangle flanked by a surrounding blue scenery cluster.
    draw_tag(img, 700, 300, BLUE, "Bo7")
    cv2.rectangle(img, (682, 292), (690, 300), BLUE, -1)
    cv2.rectangle(img, (710, 292), (718, 300), BLUE, -1)
    # 3. Royal-blue triangle below bright orange/yellow glowing bars (high chroma, not white letters).
    x, y = 900, 300
    cv2.fillPoly(img, [np.int32([[x - 7, y - 8], [x + 7, y - 8], [x, y]])], BLUE)
    cv2.rectangle(img, (x - 24, y - 35), (x + 24, y - 16), (30, 30, 30), -1)
    for lx in range(x - 18, x + 18, 6):
        cv2.rectangle(img, (lx, y - 30), (lx + 3, y - 22), (100, 200, 255), -1)
    # 4. Tall vertical royal-blue sliver (aspect < 1.0) with white text above.
    cv2.rectangle(img, (1080 - 40, 300 - 42), (1080 + 40, 300 - 14), (40, 40, 40), -1)
    cv2.putText(img, "Bo7", (1065, 280), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.fillPoly(img, [np.int32([[1076, 286], [1084, 286], [1080, 300]])], BLUE)

    found = [d for d in detect_tags(img) if d.side == "right" and d.label >= 0.35]
    assert len(found) == 1
    assert abs(found[0].x - 300) <= 2 and abs(found[0].y - 300) <= 2

    # 5. A single-frame distant tag (160 px from a reported body) must not bypass `need` via bridging.
    tracker = FighterTracker(follow_bodies=False)
    tracker.note_body(0.0, "left", 600.0, 300.0, 1400.0)
    far_tag = MarkerDetection(440.0, 300.0, "left", "tag", 0.9, 0.9, 14.0)
    out = tracker.update(1 / 15, [far_tag])
    assert out["left"][0] is None


def test_tags_at_the_picture_border():
    for x, y in ((60, 9), (60, 40), (3, 300), (1277, 300), (100, 719)):
        img = Camera().view()
        draw_tag(img, x, y, RED)
        assert all(0.0 <= d.label <= 1.0 for d in detect_tags(img))


def test_bare_triangle_never_starts_a_track():
    img = Camera().view()
    cv2.fillPoly(img, [np.int32([[393, 292], [407, 292], [400, 300]])], RED)
    # White sparks around it, but not where a name would be.
    for x, y in ((385, 262), (398, 283), (408, 281), (415, 255), (391, 258)):
        cv2.circle(img, (x, y), 2, (250, 250, 250), -1)
    assert all(r.value is None for r in track([np.roll(img, n, axis=1) for n in range(8)])["left"])


@pytest.mark.parametrize(("colour", "side"), [(RED, "left"), (BLUE, "right")])
def test_offscreen_bubble(colour, side):
    img = Camera().view()
    draw_bubble(img, 600, 650, colour)
    found = detect_bubbles(img)
    assert [d.side for d in found] == [side]
    assert abs(found[0].x - 600) <= 5 and abs(found[0].y - 650) <= 5
    solid = Camera().view()
    cv2.circle(solid, (600, 650), 45, colour, -1)
    assert detect_bubbles(solid) == []


def busy(n):
    """A camera that never rests, and the fighter with the other colour, whose tag is in view."""
    return Camera(1.0 + 0.1 * np.sin(n / 9), 30 * np.sin(n / 7)), (640 + 200 * np.sin(n / 11), 300.0)


def play(length, draw, colour=RED):
    """Pictures in which one fighter is seen by the tag, and `draw(img, n)` adds the rest."""
    pictures = []
    for n in range(length):
        camera, other = busy(n)
        img = scene(camera, **{"p2" if colour == RED else "p1": other})
        draw(img, n)
        pictures.append(img)
    return pictures


def watch(pictures):
    """What the fighter tracker alone says of each picture."""
    tracker = FighterTracker(follow_bodies=False)
    return [tracker.push(n / FPS, picture) for n, picture in enumerate(pictures)]


@pytest.mark.parametrize(
    ("place", "colour", "side"), [((640, 74), RED, "left"), ((1215, 90), BLUE, "right"), ((70, 640), RED, "left")]
)
def test_a_round_logo_is_no_bubble_from_the_first_picture_on(place, colour, side):
    def logo(img, n):
        draw_logo(img, *place, colour)
        if n % 20 >= 10:  # a keyframe of the encoder redraws everything a little
            box = np.s_[place[1] - 50 : place[1] + 50, place[0] - 50 : place[0] + 50]
            img[box] = np.clip(img[box].astype(int) + 9, 0, 255)

    pictures = play(100, logo, colour)
    assert [d.side for d in detect_bubbles(pictures[0], sides=(side,))] == [side]  # it does look like one
    tracker = FighterTracker()
    out = track(pictures, fighter_tracker=tracker)
    assert all(r.value is None for r in out[side])
    other = out["right" if side == "left" else "left"]
    assert sum(r.status == "ok" and not r.value["offscreen"] for r in other if r.value) >= 95
    ((x, y, radius),) = tracker._overlays.overlays  # learned once, for the rest of the video
    assert np.hypot(x - place[0], y - place[1]) <= 6 and radius >= 47


@pytest.mark.parametrize(("colour", "side", "speed"), [(RED, "left", 0), (BLUE, "right", 3)])
def test_a_living_bubble_is_seen_at_once_even_if_it_hovers(colour, side, speed):
    def bubble(img, n):
        if 20 <= n < 65:  # 1.5 s
            draw_living_bubble(img, 1215, 200 + speed * (n - 20), colour, n)

    tracker = FighterTracker()
    rows = track(play(75, bubble, colour), fighter_tracker=tracker)[side]
    assert all(r.value is None for r in rows[:20] + rows[65:])
    for n, row in enumerate(rows[23:65], 23):  # the fourth picture confirms it, as without the guard
        assert row.status == "ok" and row.value["offscreen"] is True
        assert abs(row.value["x"] - 1215) <= 6 and abs(row.value["y"] - 200 - speed * (n - 20)) <= 8
    assert not tracker._overlays.overlays


def test_a_logo_does_not_hide_a_bubble_of_its_colour():
    def both(img, n):
        draw_logo(img, 640, 74, RED)
        if 15 <= n < 40 or n >= 120:  # before the logo is learned, and after
            draw_living_bubble(img, 60, 250 + 2 * (n % 40), RED, n)

    seen = [out["left"][0] for out in watch(play(140, both))]
    assert seen[:15] + seen[40:120] == [None] * 95
    assert all(s and s.offscreen and abs(s.x - 60) <= 6 for s in seen[18:40] + seen[123:])


def test_a_ring_that_never_moves_is_an_overlay_whatever_it_shows():
    def webcam(img, n):
        if not 120 <= n < 150:  # hidden for a second by the tag of its colour
            draw_living_bubble(img, 1215, 90, RED, n)
        else:
            draw_tag(img, 300 + n, 300, RED, "Ana")

    seen = [n for n, out in enumerate(watch(play(180, webcam))) if out["left"][0] and out["left"][0].offscreen]
    assert seen and seen[-1] <= 2.5 * FPS + 1


def test_stillness_means_nothing_while_the_whole_picture_stands_still():
    picture = play(1, lambda img, n: draw_living_bubble(img, 1215, 200, RED, 3))[0]
    before = play(8, lambda img, n: None)
    guard, said = tracking.OverlayGuard(), []
    for n, img in enumerate(before + [picture] * 8):
        said.append(bool(guard.find(n / 15, img, cv2.cvtColor(img, cv2.COLOR_BGR2HSV), ("left",))))
    assert said == [False] * 8 + [True] * 8 and not guard.overlays  # hitlag: a bubble that was alive goes on
    guard = tracking.OverlayGuard()
    for n in range(8):  # but nothing starts from a still picture
        assert not guard.find(n / 15, picture, cv2.cvtColor(picture, cv2.COLOR_BGR2HSV), ("left",))


def test_assignment_is_the_joint_optimum():
    # Greedy would give track 0 its best detection and leave track 1 the terrible one.
    assert assign_pair(np.array([[1.0, 2.0], [1.5, 50.0]]), skip=20.0) == [1, 0]
    assert assign_pair(np.array([[1.0], [2.0]]), skip=20.0) == [0, None]
    assert assign_pair(np.full((2, 2), np.inf), skip=20.0) == [None, None]
    assert assign_pair(np.empty((2, 0)), skip=20.0) == [None, None]


# -------------------------------------------------------------------------- tracking


def test_identities_survive_crossings():
    camera, pictures, truth = Camera(), [], {"left": [], "right": []}
    for n in range(80):
        # Two crossings, the second within a few pixels of height.
        swing = 260 * np.cos(2 * np.pi * n / 80)
        p1, p2 = (640 - swing, 330.0), (640 + swing, 318.0 + 0.1 * n)
        pictures.append(scene(camera, p1, p2))
        truth["left"].append(None if np.hypot(p1[0] - p2[0], p1[1] - p2[1]) < 45 else camera(*p1))
        truth["right"].append(camera(*p2))
    out = track(pictures)
    check_side(out["right"], truth["right"], coverage=0.9)
    for row, want, n in zip(out["left"], truth["left"], range(80)):
        true_x = 640 - 260 * np.cos(2 * np.pi * n / 80)
        if row.value is not None:  # Even while covered, an answer must be P1 and not P2.
            assert abs(row.value["x"] - true_x) <= 7 and abs(row.value["y"] - 330) <= 7
        elif want is not None:
            assert n < 3 or abs(n - 20) < 12 or abs(n - 60) < 12
    assert {r.meta["segment"] for r in out["left"] if r.value} == {1}
    assert {r.meta["segment"] for r in out["right"] if r.value} == {1}


def test_camera_zoom_keeps_fighters_and_ledges():
    zooms = np.interp(np.arange(90), [0, 10, 40, 85, 90], [1.0, 1.0, 1.4, 0.85, 0.85])
    pictures, truth, ledges = [], {"left": [], "right": []}, []
    for n, zoom in enumerate(zooms):
        camera = Camera(float(zoom))
        p1, p2 = (480 + 1.5 * n, 350.0), (820 - 1.2 * n, 340.0)
        pictures.append(scene(camera, p1, p2))
        truth["left"].append(camera(*p1))
        truth["right"].append(camera(*p2))
        ledges.append((camera(LEFT, DECK), camera(RIGHT, DECK)))
    out = track(pictures)
    for side in ("left", "right"):
        check_side(out[side], truth[side], coverage=0.95)
        assert {r.meta["segment"] for r in out[side] if r.value} == {1}
    good = [(r.value, want) for r, want in zip(out["stage"], ledges) if r.value]
    assert len(good) >= 85
    for value, (want_left, want_right) in good:
        assert abs(value["left_ledge"][0] - want_left[0]) <= 10 and abs(value["right_ledge"][0] - want_right[0]) <= 10
        assert abs(value["deck_y"] - want_left[1]) <= 24  # any edge of the 16 px front strip
    # The place on the stage does not depend on the zoom.
    for n in (8, 40, 80):
        assert out["left"][n].value["stage_rel_x"] == pytest.approx((480 + 1.5 * n - 640) / 400, abs=0.03)


def test_ko_and_respawn_start_a_new_segment_for_that_side_only():
    camera, pictures, truth = Camera(), [], {"left": [], "right": []}
    for n in range(100):
        p1 = (500 + n, 340.0)
        if n < 30:
            p2 = (700 + 14.0 * n, 330.0 - 4 * n)
        else:
            p2 = None if n < 70 else (640.0, 180.0 + (n - 70))
        pictures.append(scene(camera, p1, p2))
        truth["left"].append(camera(*p1))
        truth["right"].append(None if p2 is None else camera(*p2))
    out = track(pictures)
    check_side(out["left"], truth["left"], coverage=0.95)
    check_side(out["right"], truth["right"], coverage=0.9)
    assert [out["right"][n].meta["segment"] for n in (20, 99)] == [1, 2]
    assert {r.meta["segment"] for r in out["left"] if r.value} == {1}
    lost = out["right"][34]
    assert lost.value is None and lost.status == "unknown" and "predicted" in lost.meta


def test_fighter_leaving_the_screen_is_marked_offscreen():
    pictures = []
    for n in range(36):
        img = scene(Camera(), (500, 340), (1100 + 9 * n, 300) if n < 15 else None)
        if n >= 17:
            draw_bubble(img, 1222, 300 + n, BLUE)
        pictures.append(img)
    out = track(pictures)["right"]
    assert out[10].value["offscreen"] is False
    last = out[-1].value
    assert last["offscreen"] is True and last["near_ledge"] is None and last["stage_rel_x"] is None
    assert abs(last["x"] - 1222) <= 6


def test_ledge_out_of_view_is_extrapolated_and_said_so():
    pictures, wants = [], []
    for n in range(70):
        dx = n % 2 - 420 * np.sin(np.pi * np.clip(n - 8, 0, 60) / 60)
        camera = Camera(1.0, float(dx))
        pictures.append(camera.view())
        wants.append((camera(LEFT, DECK), camera(RIGHT, DECK)))
    rows = track(pictures)["stage"]
    away = [(r, w) for r, w in zip(rows, wants) if r.value and w[0][0] < -20]
    assert len(away) > 25
    for row, want in away:
        assert row.value["visible"] == {"left": False, "right": True}
        assert abs(row.value["left_ledge"][0] - want[0][0]) <= 24
        assert row.confidence < rows[7].confidence
    assert rows[-1].value["visible"] == {"left": True, "right": True}
    assert abs(rows[-1].value["left_ledge"][0] - wants[-1][0][0]) <= 8


def test_stage_is_unknown_without_a_stage_and_after_a_cut():
    rng = np.random.default_rng(0)
    menu = cv2.resize(rng.integers(150, 250, (9, 16, 3), dtype=np.uint8), (1280, 720), interpolation=cv2.INTER_CUBIC)
    rows = track([np.roll(menu, 5 * n, axis=1) for n in range(3)] + [scene(Camera())])["stage"]
    assert all(r.value is None and r.status == "unknown" for r in rows)
    game = [Camera(1.0, float(n % 3)).view() for n in range(12)]
    shots = [np.roll(menu, 5 * n, axis=1) for n in range(6)]
    rows = track(game + shots)["stage"]
    assert rows[11].value is not None
    assert all(r.value is None for r in rows[12:])
    nothing = StageGeometry.unknown()
    assert nothing.status == "unknown" and nothing.confidence == 0.0 and nothing.to_value() is None


def test_one_ledge_is_enough_to_find_a_known_stage_again():
    """Both ledges, then a picture-filling effect, then a close view of the right ledge only."""
    close = [Camera(1.3, dx=-350 - 2 * n) for n in range(30)]  # panning, so that no picture is a repeat
    pictures = [scene(Camera(1.0 + 0.3 * n / 30, dx=-350 * n / 30)) for n in range(30)]
    pictures += [np.full((720, 1280, 3), 235, np.uint8)] * 4 + [scene(c) for c in close]
    stage = track(pictures)["stage"]
    assert all(r.value is None for r in stage[31:34])
    again = [(r, c(RIGHT, DECK)) for r, c in zip(stage[34:], close) if r.value]
    assert len(again) >= 15
    for row, want in again:
        assert row.value["visible"] == {"left": False, "right": True} and row.confidence < 0.8
        assert abs(row.value["right_ledge"][0] - want[0]) <= 10
        assert row.value["stage_width_px"] == pytest.approx(800 * 1.3, rel=0.06)
    # Without ever having seen the stage, one ledge says nothing.
    assert all(r.value is None for r in track([scene(c) for c in close])["stage"])


def test_tracking_is_causal_and_ignores_repeated_pictures():
    pictures = [scene(Camera(), (450 + 6 * n, 330), (800 - 6 * n, 300)) for n in range(24)]
    full, part = track(pictures), track(pictures[:14])
    for name, rows in part.items():
        assert [r.to_dict() for r in rows] == [r.to_dict() for r in full[name][:14]]
    # The same picture ten times is one piece of evidence: nothing may be confirmed by it.
    rows = track([pictures[0]] * 10)
    assert all(r.value is None for name in rows for r in rows[name])
    assert {r.picture_id for r in rows["left"]} == {0} and rows["left"][5].meta["duplicate_frame"]


def test_crop_geometry_gives_canonical_coordinates():
    wide = []
    for n in range(8):
        frame = np.zeros((1080, 1920, 3), np.uint8)
        frame[100:820, 300:1580] = scene(Camera(), (500 + 3 * n, 340), (800, 300 + n))
        wide.append((n, n / FPS, frame))
    rows = list(observe_tracking(wide, ScreenGeometry.from_crop("300,100,1280,720"), source_id="s"))
    left = rows[-2]
    assert left.screen_side == "left" and left.source_id == "s" and left.geometry_id == "crop"
    assert abs(left.value["x"] - 521) <= 3 and abs(left.value["y"] - 340) <= 3


def test_colour_decides_between_fighters_at_the_same_place():
    tracker = FighterTracker()
    for n in range(5):
        found = [
            MarkerDetection(600, 300, "left", "tag", 0.9, 0.9, 14),
            MarkerDetection(602, 300, "right", "tag", 0.9, 0.9, 14),
        ]
        out = tracker.update(n / FPS, found)
    assert out["left"][0].x == 600 and out["right"][0].x == 602
    out = tracker.update(5 / FPS, found[1:])
    assert out["left"][0] is None and out["right"][0].x == 602


# ------------------------------------------------------------------- ledge departures

GRAB, LEAVE = 1.0, 1.5
HANG = (0.012, -0.045)  # beyond the corner, below the deck; as measured on real hangs


def obs(t, side, field, value, *, status="ok", confidence=0.9, meta=None):
    return Observation(
        frame=round(t * FPS), t=round(t, 4), seen_since=None, screen_side=side, field=field, value=value,
        confidence=confidence, status=status, why="synthetic", model_version="test", source_id="syn", meta=meta or {},
    )  # fmt: skip


def position(t, side, place, ledge_side="right", confidence=0.9):
    if place is None:
        return obs(t, side, "fighter_pos", None, status="unknown", confidence=None)
    out, y = place
    rel_x = (1 if ledge_side == "right" else -1) * (1 + 2 * out)
    value = {"x": 0.0, "y": 0.0, "vx": 0.0, "vy": 0.0, "offscreen": False, "near_ledge": None}
    return obs(t, side, "fighter_pos", value | {"stage_rel_x": rel_x, "stage_rel_y": y}, confidence=confidence)


def ramp(end_out, end_y, seconds):
    """Straight from the hang to a place, then rest there."""

    def path(dt):
        share = min(1.0, dt / seconds)
        return HANG[0] + share * (end_out - HANG[0]), HANG[1] + share * (end_y - HANG[1])

    return path


PATHS = {
    "normal_getup": ramp(-0.07, -0.12, 0.4),
    "roll": ramp(-0.21, -0.10, 0.5),
    "jump": ramp(-0.03, -0.36, 0.35),
    "drop_double_jump": lambda dt: (0.03 + 0.05 * dt, -0.045 + 0.5 * dt if dt < 0.3 else 0.105 - 1.2 * (dt - 0.3)),
    "getup_attack": ramp(-0.05, -0.11, 0.4),
    "drop_aerial_or_regrab": lambda dt: (0.03 + 0.05 * dt, -0.045 + 0.5 * dt if dt < 0.3 else 0.105 - 0.35 * (dt - 0.3)),
    "hit_on_ledge": ramp(0.5, -0.4, 0.3),
    "unknown": lambda dt: None,
}


def ledge_rows(path, *, side="left", ledge_side="right", end=6.0, taken=(), dealt=(), blank=None, confidence=0.9):
    """All rows of a scene: arrive, hang, leave along `path`. Hits are `(t, amount)`."""
    rows, other = [], "right" if side == "left" else "left"
    for n in range(int(end * FPS) + 1):
        t = n / FPS
        if t < GRAB:
            place = (0.012 + 0.6 * (GRAB - t), -0.045 - 0.3 * (GRAB - t))
        else:
            place = HANG if t < LEAVE else path(t - LEAVE)
        rows.append(obs(t, "global", "stage_ledges", {"deck_y": 430.0}))
        rows.append(position(t, side, place, ledge_side, confidence))
        rows.append(position(t, other, (-0.4, -0.12)))
        for who, hits, start in ((side, taken, 40.0), (other, dealt, 60.0)):
            if blank and who == side and blank[0] <= t < blank[1]:
                rows.append(obs(t, who, "damage_pct", None, status="blank"))
                continue
            value = start + sum(a for at, a in hits if at <= t)
            if blank and who == side and t >= blank[1]:
                value = 0.0
            rows.append(obs(t, who, "damage_pct", value))
    return rows


def stock_loss(t, side, decided_t):
    return StockLossEvent(
        t=t, seen_since=None, screen_side=side, stocks_before=3, stocks_after=2, confidence=0.9,
        model_version="test", decided_t=decided_t,
    )  # fmt: skip


def decide(rows, *others):
    events = list(LedgeDepartureDetector().process_stream(merge_ledge_streams(rows, *others)))
    for e in events:
        assert e.t_grab <= e.t_depart <= e.decided_t
        assert e.observed_option in OPTIONS and e.outcome_2s in OUTCOMES
    return events


@pytest.mark.parametrize("option", OPTIONS)
@pytest.mark.parametrize(("side", "ledge_side"), [("left", "right"), ("right", "left"), ("left", "left")])
def test_every_option(option, side, ledge_side):
    hits = {"getup_attack": {"dealt": [(LEAVE + 0.3, 9.0)]}, "hit_on_ledge": {"taken": [(LEAVE, 14.0)]}}
    (e,) = decide(ledge_rows(PATHS[option], side=side, ledge_side=ledge_side, **hits.get(option, {})))
    assert (e.observed_option, e.screen_side, e.ledge_side) == (option, side, ledge_side)
    assert e.t_grab == pytest.approx(GRAB, abs=0.12)
    assert e.t_depart == pytest.approx(LEAVE, abs=0.12)
    assert e.hang_duration_s == pytest.approx(e.t_depart - e.t_grab, abs=2e-3)
    assert e.decided_t >= e.t_depart + 2.0
    assert e.outcome_2s == {"getup_attack": "hit_dealt", "hit_on_ledge": "hit_taken"}.get(option, "escaped_no_hit")
    assert e.source_id == "syn" and (e.confidence <= 0.2) == (option == "unknown")


def test_a_low_hop_that_comes_down_is_a_jump_but_standing_up_tall_is_not():
    hop = ramp(-0.05, -0.18, 0.25)
    (e,) = decide(ledge_rows(lambda dt: hop(dt) if dt < 0.4 else (-0.06, min(-0.09, -0.18 + 0.5 * (dt - 0.4)))))
    assert e.observed_option == "jump"
    (e,) = decide(ledge_rows(ramp(-0.05, -0.20, 0.4)))
    assert e.observed_option == "normal_getup"


def test_every_outcome():
    getup = PATHS["normal_getup"]
    late = LEAVE + 1.2
    (e,) = decide(ledge_rows(getup, taken=[(late, 11.0)], dealt=[(late + 0.3, 5.0)]))
    assert (e.outcome_2s, e.damage_taken_2s, e.damage_dealt_2s) == ("hit_taken", 11.0, 5.0)
    (e,) = decide(ledge_rows(getup, taken=[(late + 0.3, 11.0)], dealt=[(late, 5.0), (late + 0.1, 4.0)]))
    assert (e.outcome_2s, e.damage_taken_2s, e.damage_dealt_2s) == ("hit_dealt", 11.0, 9.0)
    (e,) = decide(ledge_rows(getup, taken=[(LEAVE + 2.6, 11.0)]))
    assert (e.outcome_2s, e.damage_taken_2s, e.damage_dealt_2s) == ("escaped_no_hit", 0.0, 0.0)
    (e,) = decide(ledge_rows(getup, end=LEAVE + 1.3, dealt=[(late, 5.0)]))
    assert e.outcome_2s == "interrupted_clip" and e.decided_t == pytest.approx(LEAVE + 1.3, abs=0.05)
    assert e.damage_dealt_2s == 5.0 and e.observed_option == "normal_getup"


def test_ko_is_waited_for_and_needs_no_reported_stock_loss():
    fall = PATHS["drop_aerial_or_regrab"]
    rows = ledge_rows(fall, end=9.0, blank=(LEAVE + 1.5, LEAVE + 5.0))
    (e,) = decide(rows, [stock_loss(LEAVE + 1.5, "left", LEAVE + 3.0)])
    # The loss was only known a second after the window closed: so was this event.
    assert e.outcome_2s == "ko" and e.decided_t == pytest.approx(LEAVE + 3.0, abs=0.05)
    assert e.meta["ko_evidence"] == "stock_loss"
    (e,) = decide(rows)
    assert e.outcome_2s == "ko" and e.meta["ko_evidence"] == "damage_reset"
    assert e.decided_t == pytest.approx(LEAVE + 5.0, abs=0.05)
    (e,) = decide(ledge_rows(PATHS["roll"]), [stock_loss(LEAVE + 1.0, "right", LEAVE + 1.4)])
    assert e.outcome_2s == "escaped_no_hit" and e.meta["opponent_ko_t"] == LEAVE + 1.0


def test_unreadable_damage_is_not_an_escape():
    rows = [r for r in ledge_rows(PATHS["roll"]) if r.field != "damage_pct"]
    (e,) = decide(rows)
    assert e.outcome_2s == "interrupted_clip" and e.damage_taken_2s is None and e.damage_dealt_2s is None
    assert e.meta["interrupted"] == "damage not readable" and e.observed_option == "roll"


def test_a_gap_in_the_footage_closes_the_window():
    rows = [r for r in ledge_rows(PATHS["roll"], end=9.0) if not LEAVE + 1.0 < r.t < LEAVE + 4.0]
    (e,) = decide(rows)
    assert e.outcome_2s == "interrupted_clip" and e.observed_option == "roll"


def test_no_event_without_a_hang():
    assert decide(ledge_rows(lambda dt: HANG)) == []  # Never leaves.
    run = [position(n / FPS, "left", (0.3 - 0.02 * n, -0.05)) for n in range(40)]  # Flies through the zone.
    stand = [position(n / FPS, "left", (-0.03, -0.12)) for n in range(40)]  # Stands at the edge.
    assert decide(run) == [] and decide(stand) == []


def test_uncertain_marker_gives_unknown():
    (e,) = decide(ledge_rows(PATHS["roll"], confidence=0.2))
    assert e.observed_option == "unknown"
    # Tag hidden for most of the way: a roll and a getup would look the same.
    (e,) = decide(ledge_rows(lambda dt: PATHS["roll"](dt) if dt < 0.1 or dt > 0.5 else None))
    assert e.observed_option == "unknown" and e.meta["departure_seen"]
    (e,) = decide(ledge_rows(PATHS["unknown"]))
    assert not e.meta["departure_seen"]


def test_short_hole_in_a_hang_is_one_hang_and_regrab_is_recorded():
    rows = [r for r in ledge_rows(PATHS["jump"]) if r.field != "fighter_pos" or not 1.2 < r.t < 1.35]
    (e,) = decide(rows)
    assert e.t_grab == pytest.approx(GRAB, abs=0.12)

    def regrab(dt):
        return PATHS["drop_aerial_or_regrab"](dt) if dt < 0.42 else (HANG if dt < 1.0 else PATHS["roll"](dt - 1.0))

    first, second = decide(ledge_rows(regrab, end=8.0))
    assert first.observed_option == "drop_aerial_or_regrab" and first.meta["regrab_t"] == second.t_grab
    assert second.observed_option == "roll"


def test_a_wobble_of_the_estimate_does_not_split_a_hang():
    rows = ledge_rows(PATHS["jump"])
    wobbly = [
        position(r.t, "left", (HANG[0] + 0.05, HANG[1])) if r.field == "fighter_pos" and r.screen_side == "left"
        and 1.28 < r.t < 1.32 else r
        for r in rows
    ]  # fmt: skip
    assert wobbly != rows
    (e,) = decide(wobbly)
    assert (e.t_grab, e.t_depart, e.observed_option) == ((whole := decide(rows)[0]).t_grab, whole.t_depart, "jump")


def test_a_chip_does_not_knock_anyone_off_the_ledge():
    getup, late = PATHS["normal_getup"], LEAVE + 1.2
    for amount, option in ((1.0, "normal_getup"), (2.0, "normal_getup"), (4.0, "hit_on_ledge")):
        (e,) = decide(ledge_rows(getup, taken=[(LEAVE, amount)]))
        # The tick came while still hanging, so it is no part of the two seconds after.
        assert (e.observed_option, e.outcome_2s) == (option, "hit_taken" if amount == 4.0 else "escaped_no_hit")
    # A launch shows that even a small hit was no mere tick.
    (e,) = decide(ledge_rows(PATHS["hit_on_ledge"], taken=[(LEAVE, 2.0)]))
    assert e.observed_option == "hit_on_ledge"
    # And a jump under fire stays a jump.
    (e,) = decide(ledge_rows(PATHS["jump"], taken=[(LEAVE + 0.1, 1.0)], dealt=[(late, 8.0)]))
    assert (e.observed_option, e.outcome_2s, e.damage_taken_2s, e.damage_dealt_2s) == ("jump", "hit_dealt", 1.0, 8.0)


@pytest.mark.parametrize(
    ("taken", "dealt", "outcome"),
    [
        ([(0.4, 2.0)], [(1.2, 10.0)], "hit_dealt"),
        ([(0.4, 1.0), (0.9, 2.0), (1.5, 2.0)], [(1.2, 8.0)], "hit_dealt"),
        ([(1.2, 10.0)], [(0.4, 2.0)], "hit_taken"),  # the same for the other side
        ([(0.4, 2.0)], [(1.2, 4.0)], "hit_taken"),  # neither is a real hit: the first one counts
        ([(0.4, 3.0)], [(1.2, 10.0)], "hit_taken"),  # no mere chip
        ([(0.4, 2.0), (0.8, 9.0)], [(1.2, 10.0)], "hit_taken"),  # the first real hit counts
        ([(0.4, 1.0)], [], "hit_taken"),
    ],
)
def test_a_chip_does_not_outweigh_a_real_hit(taken, dealt, outcome):
    late = [[(LEAVE + t, amount) for t, amount in hits] for hits in (taken, dealt)]
    (e,) = decide(ledge_rows(PATHS["normal_getup"], taken=late[0], dealt=late[1]))
    assert e.outcome_2s == outcome
    # The totals still hold every point.
    assert (e.damage_taken_2s, e.damage_dealt_2s) == tuple(sum(a for _, a in hits) for hits in (taken, dealt))
    assert ("chip_ignored" in e.meta) == (outcome == "hit_dealt" or taken == [(1.2, 10.0)])


def test_a_jump_after_the_getup_is_not_a_ledge_jump():
    def then_jump(path, start):
        return lambda dt: path(dt) if dt < start else (path(start)[0], path(start)[1] - 1.8 * (dt - start))

    for name, stand in (("normal_getup", (-0.05, -0.13)), ("roll", (-0.2, -0.13))):
        (e,) = decide(ledge_rows(then_jump(ramp(*stand, 0.25), 0.5)))
        assert e.observed_option == name and e.meta["why"].endswith("then jumped")
    # Straight from the ledge it is one, however far in it drifts, and so is a late rise without a stand.
    (e,) = decide(ledge_rows(ramp(-0.12, -0.40, 0.4)))
    assert e.observed_option == "jump"
    (e,) = decide(ledge_rows(ramp(-0.08, -0.30, 0.65)))
    assert e.observed_option == "jump"


def test_a_marker_lost_and_found_at_the_same_ledge_is_one_hang():
    def vanish(gone, back, where=HANG):
        """Hidden for a while, then hanging for half a second more, then a roll."""
        return lambda dt: None if gone <= dt < back else where if dt < back + 0.5 else PATHS["roll"](dt - back - 0.5)

    (e,) = decide(ledge_rows(vanish(0.0, 0.8), end=8.0))
    assert e.observed_option == "roll" and e.t_grab == pytest.approx(GRAB, abs=0.12)
    assert e.t_depart == pytest.approx(LEAVE + 1.3, abs=0.12)
    # After a longer time nobody knows: two events, as before.
    assert [e.observed_option for e in decide(ledge_rows(vanish(0.0, 1.3), end=8.0))] == ["unknown", "roll"]

    def seen_away(dt):
        return (0.2, 0.1) if 0.65 < dt < 0.75 else vanish(0.0, 0.8)(dt)

    assert len(decide(ledge_rows(seen_away, end=8.0))) == 2


def test_passing_below_the_ledge_on_the_way_up_is_not_a_hang():
    def recovery(dt):  # spins low below the ledge, swings out, then grabs it and rolls
        if dt < 0.3:
            return 0.02, 0.11
        if dt < 0.7:
            return 0.15, 0.10
        return HANG if dt < 1.1 else PATHS["roll"](dt - 1.1)

    rows = ledge_rows(lambda dt: recovery(dt + 0.5), end=8.0)
    rows = [
        position(r.t, "left", recovery(r.t - GRAB)) if r.field == "fighter_pos" and r.screen_side == "left" and r.t >= GRAB
        else r
        for r in rows
    ]  # fmt: skip
    (e,) = decide(rows)
    assert e.observed_option == "roll" and e.t_grab == pytest.approx(GRAB + 0.7, abs=0.05)


def corner(place, seconds, *, before=(0.3, -0.25), after=(-0.25, -0.12)):
    """All rows of a fighter who is at one `place` for a while, seen elsewhere before and after."""
    rows = []
    for r in ledge_rows(lambda dt: None):
        if r.field == "fighter_pos" and r.screen_side == "left":
            r = position(r.t, "left", before if r.t < 1.0 else place if r.t < 1.0 + seconds - 1e-6 else after)
        rows.append(r)
    return rows


@pytest.mark.parametrize("place", [(0.0, -0.075), (-0.005, -0.09), (0.004, -0.12), (-0.036, -0.045)])
def test_standing_at_the_corner_is_not_a_hang(place):
    """The tag of a standing fighter is a head above the deck; crouching, it is lower but over the stage."""
    assert decide(corner(place, 1.5, before=(-0.25, -0.12))) == []
    assert len(decide(corner(HANG, 1.5, before=(-0.25, -0.12)))) == 1


def test_a_brief_rest_at_the_ledge_is_a_pass_unless_part_of_it_was_unseen():
    assert decide(corner(HANG, 0.15)) == []
    assert len(decide(corner(HANG, 0.3))) == 1
    # First seen when it already hung there, it may have hung for longer than that.
    assert len(decide(corner(HANG, 0.15, before=None))) == 1
    assert len(decide(corner(HANG, 0.15, after=None))) == 1


def test_small_first_steps_do_not_make_a_hang_brief():
    """The departure is dated to the first small step, but the fighter was still at the ledge then."""
    for n in (1, 3, 5):  # steps of 0.03, less than `moved`, that began soon after the grab
        step = (HANG[0], HANG[1] + 0.03)
        rows = [
            position(r.t, "left", step) if r.field == "fighter_pos" and r.screen_side == "left"
            and 1.3 - n / FPS - 1e-6 < r.t < 1.3 - 1e-6 else r
            for r in corner(HANG, 0.3)
        ]  # fmt: skip
        assert len(decide(rows)) == 1


def test_a_pass_just_before_the_grab_adds_no_event():
    def path(dt):  # stops for a moment at the ledge, dips away, then really grabs it
        if dt < 0.15:
            return 0.005, -0.01
        if dt < 0.45:
            return -0.06, 0.09
        return HANG if dt < 0.95 else PATHS["roll"](dt - 0.95)

    rows = [
        position(r.t, "left", (0.12, 0.2) if r.t < 1.0 else path(r.t - 1.0))
        if r.field == "fighter_pos" and r.screen_side == "left" else r
        for r in ledge_rows(PATHS["roll"])
    ]  # fmt: skip
    (e,) = decide(rows)
    assert e.t_grab == pytest.approx(1.45, abs=0.05) and e.observed_option == "roll"


def test_a_slide_along_the_ledge_does_not_split_a_hang():
    """The grab pulls the fighter in. Only one that has left the ledge can grab it again."""

    def slide(dt):
        return (0.055, -0.045) if dt < 0.3 else HANG if dt < 0.7 else PATHS["roll"](dt - 0.7)

    def jitter(dt):  # for longer than a wobble
        swing = (0.055, 0.0) if round(dt * FPS) % 2 else (0.0, 0.03)
        return swing if 0.3 <= dt < 0.55 else HANG if dt < 0.9 else PATHS["roll"](dt - 0.9)

    for path, leaves in ((slide, 0.7), (jitter, 0.9)):
        (e,) = decide(ledge_rows(path, end=8.0))
        assert e.t_grab == pytest.approx(GRAB, abs=0.05) and e.t_depart == pytest.approx(LEAVE + leaves, abs=0.1)
        assert e.observed_option == "roll"


def test_two_sightings_far_apart_do_not_show_a_hang():
    rows = corner(None, 1.0, before=(-0.25, -0.12))
    for shown, count in (((1.2, 1.6), 0), ((1.2, 1.3, 1.4, 1.5, 1.6), 1)):
        seen = [
            position(r.t, "left", HANG) if r.field == "fighter_pos" and r.screen_side == "left"
            and any(abs(r.t - t) < 0.5 / FPS for t in shown) else r
            for r in rows
        ]  # fmt: skip
        assert len(decide(seen)) == count


def test_a_regrab_with_an_unseen_departure_is_kept():
    """`unknown` says that the departure was not seen well, not that there was no hang."""

    def regrab(dt):
        return PATHS["drop_aerial_or_regrab"](dt) if dt < 0.42 else (HANG if dt < 1.0 else None)

    first, second = decide(ledge_rows(regrab, end=8.0))
    assert (first.observed_option, second.observed_option) == ("drop_aerial_or_regrab", "unknown")
    assert first.meta["regrab_t"] == second.t_grab


def test_ledge_detector_is_causal():
    rows = ledge_rows(PATHS["getup_attack"], dealt=[(LEAVE + 0.3, 9.0)])
    detector, seen = LedgeDepartureDetector(), []
    for row in rows:
        for e in detector.push(row):
            assert e.decided_t == pytest.approx(row.t, abs=1e-3)
            seen.append(e)
    assert len(seen) == 1 and detector.flush() == []
    # What comes after the decision cannot have changed it.
    known = [r for r in rows if r.t <= seen[0].decided_t + 1e-3]
    again = LedgeDepartureDetector()
    assert [e for r in known for e in again.push(r)] == seen
    with pytest.raises(ValueError, match="merge_ledge_streams"):
        detector.push(rows[0])


def test_event_jsonl_round_trip(tmp_path):
    events = decide(ledge_rows(PATHS["getup_attack"], dealt=[(LEAVE + 0.3, 9.0)]))
    assert write_jsonl(tmp_path / "e.jsonl", events) == 1
    assert [LedgeDepartureEvent.from_dict(r) for r in read_jsonl(tmp_path / "e.jsonl")] == events
    with pytest.raises(ValueError, match="unknown option"):
        LedgeDepartureEvent.from_dict({**events[0].to_dict(), "observed_option": "pressed_shield"})


def test_from_pictures_to_a_ledge_event():
    """The whole way: drawn frames, tracking, then the ledge detector."""

    def tip(t):
        out, y = (0.012 + 0.5 * max(0.0, 0.4 - t), -0.04) if t < 0.9 else PATHS["roll"](t - 0.9)
        return RIGHT + 800 * out, DECK + 800 * y

    pictures = [scene(Camera(1.0 + 0.002 * n), tip(n / FPS), (600.0, 330.0)) for n in range(95)]
    out = track(pictures)
    assert out["left"][20].value["near_ledge"] == "right" and out["right"][20].value["near_ledge"] is None
    rows = [r for n in range(95) for r in (out["stage"][n], out["left"][n], out["right"][n])]
    damage = [obs(n / FPS, side, "damage_pct", 30.0) for n in range(95) for side in ("left", "right")]
    (e,) = decide(rows, damage)
    assert (e.screen_side, e.ledge_side, e.observed_option, e.outcome_2s) == ("left", "right", "roll", "escaped_no_hit")
    assert e.t_depart == pytest.approx(0.9, abs=0.12)


# ------------------------------------------------------------ bodies behind hidden tags


def is_body(row):
    return row.value is not None and row.meta.get("source") == "body_track"


def off_by(row, want, camera):
    """Error in stage widths."""
    return np.hypot(row.value["x"] - want[0], row.value["y"] - want[1]) / (800 * camera.zoom)


def test_close_zoom_hands_over_to_the_body_and_back():
    zooms = np.interp(np.arange(110), [0, 30, 45, 85, 100, 110], [1.0, 1.0, 1.45, 1.45, 1.0, 1.0])
    hidden = range(42, 88)
    pictures, truth, cameras = [], {"left": [], "right": []}, []
    for n, zoom in enumerate(zooms):
        camera = Camera(float(zoom))
        tips = (520 + 90 * np.sin(n / 5), 322.0), (790 + 80 * np.cos(n / 4.5), 296 + 24 * np.sin(n / 3))
        pictures.append(body_scene(n, camera, *tips, tags=n not in hidden))
        cameras.append(camera)
        for side, tip in zip(("left", "right"), tips):
            truth[side].append(camera(*tip))
    out = track(pictures)
    without = track(pictures, fighter_tracker=FighterTracker(follow_bodies=False))
    for side in ("left", "right"):
        rows = out[side]
        followed = [n for n in hidden if rows[n].value is not None]
        assert len(followed) >= 0.8 * len(hidden)
        for n in followed:
            row = rows[n]
            assert is_body(row) and row.status == "weak" and "tag" in row.why
            assert 0.85 <= row.confidence <= 1.0 and row.meta["unseen_tag_s"] > 0
            assert off_by(row, truth[side][n], cameras[n]) <= 0.06, (side, n)
        # The tag takes over in the very picture in which it is back, on the same segment.
        back = rows[hidden.stop]
        assert back.status == "ok" and not is_body(back)
        assert off_by(back, truth[side][hidden.stop], cameras[hidden.stop]) <= 0.01
        assert {r.meta["segment"] for r in rows if r.value} == {1}
        # Tag rows are what they were without bodies, and nothing else fills the hole.
        assert all(without[side][n].value is None for n in hidden)
        assert all(rows[n].value == without[side][n].value for n in range(hidden.start))


def test_fighters_crossing_behind_hidden_tags_keep_their_names():
    camera, pictures, truth = Camera(1.3), [], {"left": [], "right": []}
    hidden = range(30, 62)
    for n in range(75):
        along = float(np.interp(n, [0, 33, 55, 75], [-170, -150, 150, 170]))
        tips = (640 + along, 325.0), (640 - along, 318.0)
        pictures.append(body_scene(n, camera, *tips, tags=n not in hidden))
        for side, tip in zip(("left", "right"), tips):
            truth[side].append(camera(*tip))
    out = track(pictures)
    for side, other in (("left", "right"), ("right", "left")):
        rows = [out[side][n] for n in hidden]
        assert sum(is_body(r) for r in rows) >= 0.4 * len(hidden)  # one of them is covered for a while
        for n in hidden:
            row, apart = out[side][n], np.hypot(*np.subtract(truth[side][n], truth[other][n])) / (800 * camera.zoom)
            if row.value is not None:
                assert off_by(row, truth[side][n], camera) <= 0.08, (side, n)
                if apart > 0.16:  # nearer to its own fighter than to the other one
                    assert off_by(row, truth[side][n], camera) < off_by(row, truth[other][n], camera)
        assert out[side][hidden.stop].status == "ok"
        assert off_by(out[side][hidden.stop], truth[side][hidden.stop], camera) <= 0.01
    assert any(is_body(out[side][n]) for side in ("left", "right") for n in range(52, 62)), "none past the crossing"


def test_a_hidden_tag_is_unknown_again_after_the_coast_limit():
    camera, gone, limit = Camera(1.2), 30, 1.0
    pictures = [
        body_scene(n, camera, (500 + 90 * np.sin(n / 5), 322.0), (800 + 80 * np.cos(n / 4.5), 318.0), tags=n < gone)
        for n in range(90)
    ]
    assert FighterTracker().max_body_s == 3.0  # the default; shorter here to keep the test quick
    out = track(pictures, fighter_tracker=FighterTracker(max_body_s=limit))
    last_tag = (gone - 1) / FPS
    for side in ("left", "right"):
        times = [r.t for r in out[side] if is_body(r)]
        assert last_tag + 0.8 * limit <= max(times) <= last_tag + limit + 0.002
        for row in out[side][gone + int(limit * FPS) + 1 :]:
            assert row.value is None and row.status == "unknown" and row.confidence is None


def test_no_body_is_made_up_once_the_fighter_is_gone():
    """The tag and the fighter vanish together, as at a KO: scenery must not be followed."""
    camera, gone = Camera(1.2), 30
    pictures = [
        body_scene(n, camera, (560 + 60 * np.sin(n / 8), 322.0) if n < gone else None, (780.0, 318.0), tags=n < gone)
        for n in range(80)
    ]
    out = track(pictures)
    assert out["left"][gone - 1].status == "ok"
    assert not [r.t for r in out["left"][gone + 3 :] if r.value is not None]


def test_ledge_hang_at_close_zoom_is_found_by_the_body():
    """Both tags go before the hang and return after the roll; only the body shows the departure."""
    grab, leave = 1.2, 1.5

    def tip(t):
        if t < leave:
            return RIGHT + 800 * (0.012 + 0.45 * max(0.0, grab - t)), DECK + 800 * (-0.045 - 0.1 * max(0.0, grab - t))
        out, y = PATHS["roll"](t - leave)
        return RIGHT + 800 * out, DECK + 800 * y

    pictures, count = [], 125
    for n in range(count):
        t = n / FPS
        zoom = float(np.interp(t, [0, 0.6, 1.0, 2.1, 2.5], [1.0, 1.0, 1.35, 1.35, 1.0]))
        camera = Camera(zoom, dx=-300 * (zoom - 1.0) / 0.35)
        pictures.append(body_scene(n, camera, tip(t), (820 + 40 * np.sin(n / 8), 318.0), tags=not 1.1 <= t < 2.1))
    damage = [obs(n / FPS, side, "damage_pct", 30.0) for n in range(count) for side in ("left", "right")]

    def events(**options):
        out = track(pictures, fighter_tracker=FighterTracker(**options))
        rows = [r for n in range(count) for r in (out["stage"][n], out["left"][n], out["right"][n])]
        return out, decide(rows, damage)

    out, (e,) = events()
    hang = [r for r in out["left"] if grab <= r.t < leave]
    assert sum(is_body(r) for r in hang) >= 0.7 * len(hang)
    assert (e.screen_side, e.ledge_side, e.observed_option) == ("left", "right", "roll")
    assert e.t_depart == pytest.approx(leave, abs=0.15)
    assert events(follow_bodies=False)[1] == []


# ---------------------------------------------------------------------------- review


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "set.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 20.0, (320, 180))
    assert writer.isOpened()
    for n in range(100):  # Five seconds; brightness tells the time.
        writer.write(np.full((180, 320, 3), 20 + 2 * n, np.uint8))
    writer.release()
    return path


def _event(t, **changes):
    base = dict(
        t_grab=t - 0.5, t_depart=t, decided_t=t + 2, screen_side="left", ledge_side="right", hang_duration_s=0.5,
        observed_option="roll", outcome_2s="escaped_no_hit", damage_taken_2s=0.0, damage_dealt_2s=0.0,
        confidence=0.8, model_version="v", source_id="<b>x</b>",
    )  # fmt: skip
    return LedgeDepartureEvent(**{**base, **changes})


def test_review_export(video, tmp_path):
    events = [_event(4.0, screen_side="right"), stock_loss(1.5, "left", 2.0), _event(2.0)]
    out = tmp_path / "review"
    done = review_clips.export_review(video, events, out, clips=False, title="A & <B>")
    assert done["events"] == 3 and len(done["strips"]) == 3 and done["clips"] == []

    strip = cv2.imread(str(done["strips"][1]))  # the event at 2.0 s
    w, h = review_clips.TILE
    assert strip.shape == (h + review_clips.CAPTION_H, 5 * w, 3)
    for n, t in enumerate((1.5, 2.0, 2.3, 2.8, 3.8)):
        assert float(strip[h // 2, n * w + w // 2].mean()) == pytest.approx(20 + 2 * 20 * t, abs=5)
    assert strip[h // 2 - 40 : h // 2 - 30, 4 * w + 5 : 5 * w - 5].min() > 100
    past_end = cv2.imread(str(done["strips"][2]))  # 4.0 + 1.8 s lies after the end
    assert past_end[20:60, 4 * w + 5 : 5 * w - 5].max() == 0

    rows = read_jsonl(done["annotations"])
    assert [r["event_type"] for r in rows] == ["stock_loss", "ledge_departure", "ledge_departure"]
    for row in rows:
        assert row["clip_valid"] is None and row["observed_option"] is None and row["outcome_2s"] is None
    assert rows[1]["predicted"] == {"observed_option": "roll", "outcome_2s": "escaped_no_hit", "confidence": 0.8}
    assert len({r["event_id"] for r in rows}) == 3

    page = done["html"].read_text(encoding="utf-8")
    assert page.count("<article") == 3 and page.count("data:image/jpeg;base64,") == 3
    assert "http://" not in page and "https://" not in page and "<b>x</b>" not in page and "A &amp; &lt;B&gt;" in page
    for name in ("clip_valid", "observed_option", "outcome_2s"):
        assert f'data-field="{name}"' in page
    assert all(f'value="{x}"' in page for x in (*OPTIONS, *OUTCOMES))
    embedded = page.split('id="rows">')[1].split("</script>")[0]
    assert json.loads(embedded) == rows


@pytest.mark.skipif(review_clips.shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_review_clip_covers_the_event(video, tmp_path):
    done = review_clips.export_review(video, [_event(2.0)], tmp_path / "r")
    (clip,) = done["clips"]
    reader = cv2.VideoCapture(str(clip))
    seconds = reader.get(cv2.CAP_PROP_FRAME_COUNT) / reader.get(cv2.CAP_PROP_FPS)
    ok, first = reader.read()
    reader.release()
    assert ok and seconds == pytest.approx(4.0, abs=0.15)
    assert float(first.mean()) == pytest.approx(20 + 2 * 20 * 0.5, abs=6)
    assert f"clips/{clip.name}" in done["html"].read_text(encoding="utf-8")


def test_review_works_without_ffmpeg_and_from_the_command_line(video, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(review_clips.shutil, "which", lambda name: None)
    write_jsonl(tmp_path / "events.jsonl", [_event(2.0), stock_loss(3.0, "right", 3.5)])
    args = ["--video", str(video), "--events", str(tmp_path / "events.jsonl"), "--out", str(tmp_path / "r")]
    assert review_clips.main(args) == 0
    assert "2 events, 0 clips" in capsys.readouterr().out
    assert "<video" not in (tmp_path / "r" / "review.html").read_text(encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        review_clips.export_review(tmp_path / "missing.mp4", [], tmp_path / "r")


def test_review_uses_game_clock_from_timer_observations(video, tmp_path):
    timer_rows = [
        obs(1.5, "global", "timer", 391),
        obs(2.0, "global", "timer", 390),
        obs(2.5, "global", "timer", 390),
        obs(3.0, "global", "timer", 389),
    ]
    out = tmp_path / "review_clock"
    done = review_clips.export_review(video, [_event(2.0)], out, clips=False, observations=timer_rows)
    page = done["html"].read_text(encoding="utf-8")
    rows = read_jsonl(done["annotations"])
    assert rows[0]["game_clock"] == "6:30" and rows[0]["game_clock_grab"] == "6:31"
    assert "Ledge departure at 6:30 " in page
    assert "grabbed right ledge at 6:31, departed at 6:30" in page
    assert "at 2.00 s" not in page


def test_review_server_serves_media_and_autosaves_annotations(video, tmp_path):
    import threading
    import urllib.request

    out = tmp_path / "review_srv"
    done = review_clips.export_review(video, [_event(2.0)], out, clips=False)
    rows = read_jsonl(done["annotations"])
    server = review_clips.make_review_server(out, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        html_text = urllib.request.urlopen(f"{base}/").read().decode("utf-8")
        assert "Save annotations.jsonl" in html_text
        # Range request on a strip image works cleanly (same path used for MP4 clips).
        strip_name = done["strips"][0].name
        req = urllib.request.Request(f"{base}/strips/{strip_name}", headers={"Range": "bytes=0-15"})
        with urllib.request.urlopen(req) as resp:
            assert resp.status == 206 and len(resp.read()) == 16
        # POST saves to annotations.jsonl and GET reads it back.
        updated = [{**rows[0], "clip_valid": True, "observed_option": "drop_double_jump", "outcome_2s": "hit_dealt", "notes": "spiked"}]
        post = urllib.request.Request(
            f"{base}/api/annotations",
            data=json.dumps({"reviewer": "reviewer1", "rows": updated}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(post) as resp:
            assert json.loads(resp.read())["saved"] == 1
        saved = read_jsonl(out / "annotations.jsonl")
        assert saved[0]["observed_option"] == "drop_double_jump" and saved[0]["notes"] == "spiked"
        loaded = json.loads(urllib.request.urlopen(f"{base}/api/annotations").read())
        assert loaded["answers"][rows[0]["event_id"]]["observed_option"] == "drop_double_jump"
    finally:
        server.shutdown()
        server.server_close()


# ------------------------------------------------------------------------- isolation


def test_m3_readers_import_no_telemetry():
    for module in (tracking, ledge):
        tree = ast.parse(pathlib.Path(module.__file__).read_text(encoding="utf-8"))
        names = [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
        names += [f"{n.module}.{a.name}" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names]
        assert not {p for name in names for p in name.split(".")} & {"eval", "truth", "card", "fight"}
