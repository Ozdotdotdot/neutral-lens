"""One ledge in view, one network run per picture, P1/P2 tags, and swapped HUD panels. All pictures are drawn."""

import math

import cv2
import numpy as np
import pytest
from test_tracking_and_ledge import BLUE, RED, Camera, draw_tag, obs, scene, track

from smash_vl.geometry import ScreenGeometry
from smash_vl.readers.learned_tracking import (
    Detection,
    HybridFighterTracker,
    HybridStageTracker,
    HybridTrackingReader,
    LearnedDetector,
    ModelMeta,
    stage_from_ledges,
)
from smash_vl.readers.ledge import LedgeDepartureDetector, merge_ledge_streams
from smash_vl.readers.tracking import (
    HUD_LINE,
    PORT_TAG,
    FighterTracker,
    MarkerDetection,
    StageGeometry,
    detect_tags,
    hud_colours,
    port_tags,
)
from smash_vl.schema import Observation

PICTURE = np.zeros((720, 1280, 3), np.uint8)
DT = 1 / 15


# ------------------------------------------------------------------------ one ledge


class Deck:
    """A classical stage tracker that knows only the camera, unless told otherwise."""

    def __init__(self):
        self.motion, self.width_px, self.answer = None, None, StageGeometry.unknown()

    def push(self, t, picture):
        return self.answer


class Stage:
    """`HybridStageTracker` fed with ledges by hand."""

    def __init__(self, **options):
        self.deck, self.found, self.t = Deck(), [], 0.0
        self.tracker = HybridStageTracker(lambda picture: self.found, self.deck, **options)

    def see(self, left=None, right=None, *, score=0.8, zoom=None, dt=DT):
        self.t += dt
        self.deck.motion = None if zoom is None else np.array([[zoom, 0.0, 0.0], [0.0, zoom, 0.0]])
        places = (("ledge_left", left), ("ledge_right", right))
        self.found = [Detection(name, score, *at, 80.0, 80.0) for name, at in places if at is not None]
        return self.tracker.push(self.t, PICTURE)


@pytest.mark.parametrize("side", ["left", "right"])
def test_one_ledge_goes_on_with_the_remembered_width(side):
    stage = Stage()
    both = stage.see((240, 430), (1040, 432))
    assert both.visible == (True, True) and both.why == "both ledges detected" and both.extrapolated_s == 0
    at = (501.5, 377.0)
    for n in range(1, 11):
        one = stage.see(**{side: at})
    assert one.status == "ok" and one.why == "single ledge + carried width"
    assert one.visible == (side == "left", side == "right")
    here, there = (one.left_ledge, one.right_ledge) if side == "left" else (one.right_ledge, one.left_ledge)
    assert here == at  # exactly where it was detected
    assert there == (at[0] + (800 if side == "left" else -800), at[1])
    assert one.stage_width_px == stage.tracker.width_px == 800 and one.deck_y == at[1]
    assert one.extrapolated_s == pytest.approx(10 * DT, abs=1e-3)
    assert 0 < one.confidence < 0.8 * 0.8  # less sure than the detector, and than both ledges
    assert one.relative(*at) == pytest.approx((-1.0 if side == "left" else 1.0, 0.0))
    # Both again: measured, not remembered.
    assert stage.see((200, 430), (1000, 430)).extrapolated_s == 0


def test_the_remembered_width_zooms_with_the_camera():
    stage = Stage()
    stage.see((240, 430), (1040, 430))
    for _ in range(5):
        one = stage.see(left=(100, 430), zoom=1.05)
    assert one.stage_width_px == pytest.approx(800 * 1.05**5)
    # Without a ledge there is no answer, but the zoom still counts.
    assert stage.see(zoom=1.1).status == "unknown"
    assert stage.see(left=(100, 430)).stage_width_px == pytest.approx(800 * 1.05**5 * 1.1)


def test_the_remembered_width_stays_in_bounds():
    stage = Stage()
    stage.see((240, 430), (1040, 430))
    for _ in range(40):
        wide = stage.see(right=(900, 430), zoom=1.1)
    assert wide.stage_width_px == 1600
    for _ in range(12):
        narrow = stage.see(right=(200, 430), zoom=0.7)
    assert narrow.stage_width_px == 300


def test_a_hidden_ledge_is_not_placed_inside_the_picture_for_long():
    stage = Stage()
    stage.see((240, 430), (1040, 430))
    assert stage.see(left=(100, 430)).right_ledge[0] == 900  # a fighter may cover it for a moment
    for _ in range(20):
        later = stage.see(left=(100, 430))
    assert later.right_ledge[0] == 1280 and later.visible == (True, False)


def test_the_width_is_forgotten_after_a_while():
    stage = Stage(carry_s=2.0, usual_width=900.0)
    never = stage.see(left=(500, 430))
    assert never.status == "ok" and never.why == "single ledge + usual width" and never.stage_width_px == 900
    stage.see((40, 430), (1240, 430))
    near = stage.see(left=(500, 430))
    assert near.stage_width_px == 1200 and near.confidence > 3 * never.confidence
    stage.see(dt=1.5)
    assert stage.see(left=(500, 430)).why == "single ledge + carried width"
    late = stage.see(left=(500, 430), dt=1.0)
    assert late.why == "single ledge + usual width" and late.stage_width_px == 900
    assert late.extrapolated_s == pytest.approx(2.5 + 3 * DT, abs=0.1) and late.confidence < near.confidence


def test_a_weak_ledge_alone_is_no_stage():
    stage = Stage()
    stage.see((240, 430), (1040, 430))
    assert stage.see(left=(240, 430), score=0.34).status == "unknown"
    assert stage.see(left=(240, 430), score=0.36).status == "ok"
    unfit = stage.see((900, 430), (300, 430))  # two ledges the wrong way round: neither is believed
    assert unfit.status == "unknown" and "do not fit" in unfit.why


def test_the_classical_width_is_remembered_too():
    stage = Stage()
    stage.deck.answer = StageGeometry((100, 430), (1100, 430), 430, 1000.0, 0.9, "ok", extrapolated_s=0.0)
    assert stage.see() is stage.deck.answer
    stage.deck.answer = StageGeometry.unknown()
    assert stage.see(right=(700, 430)).left_ledge == (-300, 430)


def test_the_old_stage_api_still_works():
    left, right = (Detection(f"ledge_{s}", 0.9, x, 430.0, 80.0, 80.0) for s, x in (("left", 240.0), ("right", 1040.0)))
    for found, why in (([left], "only one ledge detected"), ([right], "only one ledge detected"), ([], "no ledge detected")):
        stage = stage_from_ledges(found)
        assert stage.status == "unknown" and stage.why == why and math.isnan(stage.stage_width_px)
    assert stage_from_ledges([left, right], min_width=900.0).status == "unknown"
    # A detector that answers with a finished geometry never gets a remembered width.
    answers = [stage_from_ledges([left, right]), stage_from_ledges([left])]
    tracker = HybridStageTracker(lambda picture: answers.pop(0), Deck())
    assert tracker.push(0.0, PICTURE).stage_width_px == 800
    assert tracker.push(DT, PICTURE).status == "unknown"


def test_a_hang_at_the_only_ledge_in_view_is_an_event():
    """The ledge detector needs no change: places near the visible ledge do not depend on the hidden one."""
    for width in (800.0, 1000.0):  # the second: 25% wrong
        stage, rows = Stage(), []
        for n in range(45):
            t = n * DT
            ledges = {"right": (700.0, 430.0)} if n else {"left": (700.0 - width, 430.0), "right": (700.0, 430.0)}
            if n == 0:
                ledges = {"left": (300.0, 430.0), "right": (300.0 + width, 430.0)}
            geometry = stage.see(**ledges)
            hangs = 0.8 <= t < 1.6
            x, y = (712.0, 400.0) if hangs else (560.0, 330.0) if t >= 1.6 else (712 + 300 * (0.8 - t), 330.0)
            rel_x, rel_y = geometry.relative(x, y)
            common = {"frame": n, "t": t, "seen_since": None, "why": "", "model_version": "x", "source_id": "clip"}
            rows.append(
                Observation(
                    screen_side="global", field="stage_ledges", value=geometry.to_value(), confidence=0.5, status="ok", **common
                )
            )
            rows.append(
                Observation(
                    screen_side="left", field="fighter_pos", confidence=0.9, status="ok",
                    value={"x": x, "y": y, "offscreen": False, "stage_rel_x": rel_x, "stage_rel_y": rel_y}, **common,
                )
            )  # fmt: skip
        damage = [obs(n * DT, side, "damage_pct", 30.0) for n in range(45) for side in ("left", "right")]
        events = list(LedgeDepartureDetector().process_stream(merge_ledge_streams(rows, damage)))
        assert [(e.screen_side, e.ledge_side) for e in events] == [("left", "right")]
        assert events[0].t_grab == pytest.approx(0.8, abs=0.1) and events[0].t_depart == pytest.approx(1.6, abs=0.1)


# ------------------------------------------------------------ one run per picture


META = ModelMeta((640, 384), 8, ("fighter", "ledge_left", "ledge_right"), (0.0,) * 3, (1.0,) * 3)


class Network:
    def __init__(self):
        self.calls = 0

    def __call__(self, blob):
        self.calls += 1
        return np.zeros((1, 7, 48, 80), np.float32)


def no_stage(n):
    """Soft blobs without a deck. No two pictures are alike."""
    noise = np.random.default_rng(n).integers(60, 100, (9, 16, 3), dtype=np.uint8)
    return cv2.resize(noise, (1280, 720), interpolation=cv2.INTER_CUBIC)


def test_a_shared_detector_runs_once_per_picture():
    pictures = [no_stage(n) for n in range(16)]
    for picture in pictures[:8]:  # then the tags are gone, and both trackers need the network
        draw_tag(picture, 500, 300, RED)
        draw_tag(picture, 800, 300, BLUE)

    def read(fighters, stage):
        reader = HybridTrackingReader(ScreenGeometry.full(), fighters=fighters, stage=stage)
        rows = list(reader.observe((n, n * DT, p) for n, p in enumerate(pictures)))
        return [r.to_dict() for r in rows]

    shared, one, other = Network(), Network(), Network()
    joint = LearnedDetector(shared, META)
    together = read(joint, joint)
    apart = read(LearnedDetector(one, META), LearnedDetector(other, META))
    assert together == apart
    assert shared.calls == other.calls == len(pictures)  # the stage is asked in every picture here
    assert one.calls >= 8


def test_only_the_same_picture_is_remembered():
    network = Network()
    detector = LearnedDetector(network, META)
    a = no_stage(1)
    detector.detect(a).append("not mine")
    assert detector.detect(a) == detector.fighters(a) == [] and detector.stage(a).status == "unknown"
    assert network.calls == 1
    detector.detect(no_stage(2))
    detector.detect(a)
    assert network.calls == 3
    a[:] = no_stage(3)  # a caller that reuses its buffer
    detector.detect(a)
    assert network.calls == 4


# --------------------------------------------------------------- tags without a name


def draw_port(img, x, y, colour):
    """Two fat letters in the player's colour, as in `P1`, and the triangle whose tip is at `(x, y)`."""
    x, y = int(x), int(y)
    for left in (x - 17, x + 2):
        cv2.rectangle(img, (left, y - 36), (left + 14, y - 15), colour, -1)
        cv2.rectangle(img, (left + 5, y - 30), (left + 9, y - 26), (60, 60, 60), -1)
    cv2.fillPoly(img, [np.int32([[x - 8, y - 9], [x + 8, y - 9], [x, y]])], colour)


def test_a_port_tag_is_as_good_as_a_name():
    img = Camera().view()
    draw_port(img, 420, 300, RED)
    draw_port(img, 800, 280, BLUE)
    draw_tag(img, 600, 200, BLUE, "Bo7")
    assert {side for side, _, _ in port_tags(img)} == {"left", "right"}
    found = {(d.side, d.source): d for d in detect_tags(img) if d.label >= 0.35}
    assert set(found) == {("left", PORT_TAG), ("right", PORT_TAG), ("right", "marker")}
    assert found["left", PORT_TAG].label == 1.0
    assert (found["left", PORT_TAG].x, found["left", PORT_TAG].y) == pytest.approx((420, 300), abs=2)


def test_white_letters_count_no_more_once_a_colour_shows_its_port():
    """Blue scenery with white specks passes for a name. It must not take over when the port tag goes."""

    def pictures(real):
        out = []
        for n in range(40):
            img = Camera(1.0, float(n % 3)).view()
            draw_tag(img, 1000, 250, BLUE, "Bo7")  # the look-alike never leaves
            if real and n < 20:
                draw_port(img, 420 + 3 * n, 300, BLUE)
            draw_tag(img, 600 + 2 * n, 330, RED, "Ana")  # the other player has a name
            out.append(img)
        return out

    rows = track(pictures(True), fighter_tracker=FighterTracker(follow_bodies=False))
    assert all(abs(r.value["x"] - (420 + 3 * n)) <= 4 for n, r in enumerate(rows["right"][8:20], 8))
    assert all(r.value is None for r in rows["right"][20:])
    assert all(r.status == "ok" for r in rows["left"][5:])
    rows = track(pictures(False), fighter_tracker=FighterTracker(follow_bodies=False))
    assert all(r.status == "ok" for r in rows["right"][5:])  # it is a name, as far as anyone knows


# ----------------------------------------------------------------- swapped HUD panels


def with_hud(img, left, right):
    for side, colour in (("left", left), ("right", right)):
        x, y, w, h = HUD_LINE[side]
        cv2.rectangle(img, (x - 5, y - 1), (x + w + 5, y + h), colour, -1)
    return img


def game(hud, count=30):
    """Red walks on the left, blue on the right. `hud(n)` gives the colours of the two panels, or None."""
    out = []
    for n in range(count):
        img = scene(Camera(1.0, float(n % 2)), (450 + 2 * n, 320), (850 - n, 300))
        out.append(with_hud(img, *hud(n)) if hud(n) else img)
    return out


def is_at(row, x):
    return row.value is not None and abs(row.value["x"] - x) <= 6


@pytest.mark.parametrize("follow_bodies", [True, False])
def test_blue_on_the_left_panel_is_learned(follow_bodies):
    assert hud_colours(game(lambda n: (BLUE, RED), 1)[0]) == {"left": "blue", "right": "red"}
    tracker = FighterTracker(follow_bodies=follow_bodies)
    rows = track(game(lambda n: (BLUE, RED)), fighter_tracker=tracker)
    assert tracker.swapped
    for n in range(7):  # no evidence from later pictures: until it is clear, red is left
        assert rows["left"][n].value is None or is_at(rows["left"][n], 450 + 2 * n)
    assert all(is_at(rows["left"][n], 850 - n) and is_at(rows["right"][n], 450 + 2 * n) for n in range(11, 30))
    before, after = (rows["left"][n].meta["segment"] for n in (6, 12))
    assert after > before  # not the same fighter any more


GREY = (120, 120, 120)


@pytest.mark.parametrize(
    "hud",
    [
        lambda n: None,  # a drawn scene without a HUD
        lambda n: (RED, BLUE),
        lambda n: (GREY, GREY),
        lambda n: (BLUE, GREY),  # one panel proves nothing
        lambda n: (GREY, RED),
        lambda n: (RED, RED),
        lambda n: (BLUE, RED) if n % 6 else (RED, BLUE),  # never without a contradiction for long
        lambda n: (BLUE, RED) if n < 7 else None,  # clear, but too short
    ],
)
def test_without_clear_and_steady_evidence_red_stays_left(hud):
    pictures = game(hud)
    tracker = FighterTracker()
    rows = track(pictures, fighter_tracker=tracker)
    assert not tracker.swapped
    assert all(is_at(rows["left"][n], 450 + 2 * n) and is_at(rows["right"][n], 850 - n) for n in range(5, 30))
    plain = track(pictures, fighter_tracker=FighterTracker(read_hud_sides=False))
    assert [r.to_dict() for r in rows["left"]] == [r.to_dict() for r in plain["left"]]


def test_red_digits_do_not_make_a_red_panel():
    """High damage is red in either panel. Only the line below it says who the player is."""
    img = with_hud(Camera().view(), BLUE, RED)
    for x in (300, 790):
        cv2.rectangle(img, (x, 605), (x + 150, 660), RED, -1)
    assert hud_colours(img) == {"left": "blue", "right": "red"}


def test_the_sides_can_change_back_in_the_next_game():
    tracker = FighterTracker()
    rows = track(game(lambda n: (BLUE, RED) if n < 25 else (RED, BLUE), 50), fighter_tracker=tracker)
    assert not tracker.swapped
    assert is_at(rows["left"][20], 830) and is_at(rows["left"][45], 540)


def test_given_markers_keep_their_side_and_the_swap_can_be_off():
    pictures = game(lambda n: (BLUE, RED))
    assert not (off := FighterTracker(read_hud_sides=False)).swapped
    assert is_at(track(pictures, fighter_tracker=off)["left"][20], 490)
    tracker = FighterTracker(follow_bodies=False)
    for n, picture in enumerate(pictures):
        out = tracker.push(n * DT, picture, found=[MarkerDetection(300.0, 200.0, "left", "tag", 1.0, 1.0, 14.0)])
    assert out["left"][0].x == 300 and out["right"][0] is None


def test_the_hybrid_tracker_forgets_what_it_learned_under_the_wrong_names():
    tracker = HybridFighterTracker(lambda picture: [])
    looks = []
    for n, picture in enumerate(game(lambda n: (BLUE, RED), 20)):
        out = tracker.push(n * DT, picture, width_px=800.0)
        looks.append({side: who.lessons for side, who in tracker._who.items()})
    assert looks[6]["left"] > 0 and looks[7] == {"left": 0, "right": 0} and looks[-1]["left"] > 0
    assert abs(out["left"][0].x - (850 - 19)) <= 6


# ------------------------------------------------------- a body that hangs from a ledge


LEDGES = StageGeometry((300.0, 430.0), (1100.0, 430.0), 430.0, 800.0, 0.9, "ok")
AT_LEDGE = (1112.0, 410.0)  # 0.015 stage widths outside the corner, its tip just above the deck


def body(at, quality, size=100.0):
    return MarkerDetection(*at, None, "body", quality, size=size, source="learned_body")


def tag(at, side):
    return MarkerDetection(*at, side, "tag", 0.9, 0.9, 14.0)


def after_the_tag(bodies, *, other=(600.0, 330.0), stage=LEDGES, pictures=4, **options):
    """Both tags are seen, then the one of `left` is gone for a second, then `bodies` are detected."""
    now = []
    tracker = HybridFighterTracker(lambda picture: list(now), **options)
    for n in range(8):
        out = tracker.push(n * DT, PICTURE, stage, found=[tag((900.0, 300.0), "left"), tag((600.0, 330.0), "right")])
    assert out["left"][0] and out["right"][0]
    found = [] if other is None else [tag(other, "right")]
    for n in range(8, 23):
        out = tracker.push(n * DT, PICTURE, stage, found=found)
    assert out["left"][0] is None and (out["right"][0] is None) == (other is None)
    now[:] = bodies
    return [tracker.push(n * DT, PICTURE, stage, found=found)["left"] for n in range(23, 23 + pictures)]


def test_a_weak_body_at_the_ledge_is_the_fighter_who_is_missing():
    for seen, meta in after_the_tag([body(AT_LEDGE, 0.12)]):
        assert (seen.x, seen.y) == AT_LEDGE and seen.near_ledge == "right"
        assert meta["source"] == "learned_body" and seen.confidence == 0.12  # its confidence hides nothing


@pytest.mark.parametrize(
    ("bodies", "options"),
    [
        ([body(AT_LEDGE, 0.05)], {}),  # too weak even there
        ([body((900.0, 300.0), 0.2)], {}),  # a weak body anywhere else is nothing
        ([body((1095.0, 350.0), 0.2)], {}),  # standing at the corner is not hanging
        ([body(AT_LEDGE, 0.2)], {"other": None}),  # it could be either of the two
        ([body(AT_LEDGE, 0.2)], {"other": (1090.0, 380.0)}),  # it is the other one, seen twice
        ([body(AT_LEDGE, 0.2)], {"stage": StageGeometry.unknown()}),  # no ledge to hang from
        ([body(AT_LEDGE, 0.2)], {"max_hidden_s": 0.5}),
    ],
)
def test_a_weak_body_is_not_named_without_good_reason(bodies, options):
    assert all(seen is None for seen, _ in after_the_tag(bodies, **options))


def test_colours_can_veto_the_elimination(monkeypatch):
    for favour, named in ((-0.5, False), (-0.05, True), (None, True)):
        monkeypatch.setattr(HybridFighterTracker, "_favours", lambda self, side, look, favour=favour: favour)
        assert [seen is not None for seen, _ in after_the_tag([body(AT_LEDGE, 0.2)])] == [named] * 4


def test_weak_detections_are_given_only_to_who_asks():
    maps = np.zeros((1, 7, 48, 80), np.float32)
    maps[0, 0, 20, 30], maps[0, 0, 20, 60], maps[0, 0, 5, 5], maps[0, 1, 30, 10] = 0.8, 0.15, 0.05, 0.2
    detector = LearnedDetector(lambda blob: maps, META)
    picture = no_stage(1)
    assert [round(d.score, 2) for d in detector.detect(picture)] == [0.8]
    assert [round(d.quality, 2) for d in detector.fighters(picture)] == [0.8]
    assert [round(d.quality, 2) for d in detector.fighters(picture, min_score=0.1)] == [0.8, 0.15]
    reader = HybridTrackingReader(ScreenGeometry.full(), fighters=detector)
    assert [round(d.quality, 2) for d in reader.fighter_tracker.detect(picture)] == [0.8, 0.15]
    assert reader.fighter_tracker.min_score == detector.min_score
