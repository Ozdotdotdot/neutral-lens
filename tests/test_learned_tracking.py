"""One ledge in view, one network run per picture, P1/P2 tags, and swapped HUD panels. All pictures are drawn."""

import ast
import math
import pathlib

import cv2
import numpy as np
import pytest
from test_tracking_and_ledge import BLUE, LOOKS, RED, Camera, draw_body, draw_logo, draw_tag, obs, scene, track

from smash_vl.geometry import ScreenGeometry
from smash_vl.readers import learned_tracking, tracking
from smash_vl.readers.learned_tracking import (
    Detection,
    HybridFighterTracker,
    HybridStageTracker,
    HybridTrackingReader,
    LearnedDetector,
    ModelMeta,
    NameFilter,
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
    assert wide.stage_width_px == HybridStageTracker.WIDTHS[1]
    for _ in range(16):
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


# -------------------------------------------------------------- no ledge in view


class Flow:
    """What `_CameraFlow` leaves behind: points before and now, and the zoom."""

    def __init__(self, tracks, scale):
        self.tracks, self.scale = tracks, scale


class Blind(Stage):
    """A stage behind a camera that is known exactly. World units are pixels at zoom 1."""

    LEFT, RIGHT, DECK = -400.0, 400.0, 0.0

    def __init__(self, **options):
        super().__init__(**options)
        self.zoom, self.x, self.y = 1.0, 0.0, 0.0
        self.deck.flow, self.deck.cut = Flow(None, None), False
        rng = np.random.default_rng(0)
        self.scenery = np.column_stack([rng.uniform(-300, 300, 60), rng.uniform(-20, 100, 60)])

    def at(self, points):
        return (np.asarray(points, float) - (self.x, self.y)) * self.zoom + (640, 430)

    def look(self, *, zoom=1.0, x=0.0, y=0.0, bodies=(), wild=0, blind=False, cut=False, texture=True, dt=DT):
        """The next picture. `wild` points move with a fighter; `blind` hides the ledges from the detector."""
        before, old = self.at(self.scenery), self.zoom
        self.zoom, self.x, self.y = zoom, x, y
        now = self.at(self.scenery)
        now[:wild] += 60
        self.deck.flow = Flow((before, now) if texture else None, zoom / old if texture else None)
        self.deck.cut, self.t = cut, self.t + dt
        self.found = []
        for name, world in (("ledge_left", self.LEFT), ("ledge_right", self.RIGHT)):
            u, v = self.at((world, self.DECK))
            if 0 <= u < 1280 and not blind:
                self.found.append(Detection(name, 0.8, u, v, 36.0, 36.0))
        width = (self.RIGHT - self.LEFT) * zoom
        size = [k * width * (width / 1250) ** (learned_tracking.BodyRuler.SHRINK - 1) for k in learned_tracking.BodyRuler.SHARE]
        self.found += [Detection("fighter", 0.7, *self.at(world), *size) for world in bodies]
        return self.tracker.push(self.t, PICTURE)

    def error(self, stage):
        """The farthest ledge from its true place, in stage widths."""
        true = self.at([(self.LEFT, self.DECK), (self.RIGHT, self.DECK)])
        return np.abs(np.array([stage.left_ledge, stage.right_ledge]) - true).max() / (true[1, 0] - true[0, 0])


def test_the_stage_is_carried_while_both_ledges_are_out_of_view():
    stage = Blind()
    assert stage.look().why == "both ledges detected"
    last = 1.0
    for n in range(1, 25):  # zoom in to mid-stage, then pan
        got = stage.look(zoom=min(2.0, 1.0 + 0.1 * n), x=max(0, n - 10) * 3.0, y=-1.0 * n, wild=15)
        if got.visible == (False, False):
            assert got.status == "ok" and got.why == "flow-carried stage"
            assert stage.error(got) < 0.01
            assert 0 < got.confidence < min(last, 0.51)  # ever less sure, and less than with a ledge in view
            last = got.confidence
    assert got.visible == (False, False) and got.stage_width_px == pytest.approx(1600, rel=0.01)
    assert got.left_ledge[0] < 0 and got.right_ledge[0] > 1280
    assert got.extrapolated_s == pytest.approx(sum(1 for n in range(1, 25) if 1 + 0.1 * n > 1.6) * DT, abs=DT + 1e-3)
    assert stage.tracker.width_px == got.stage_width_px


def test_a_carried_stage_ends_after_a_while():
    stage = Blind(max_blind_s=1.0)
    stage.look()
    answers = [stage.look(blind=True).status for _ in range(20)]
    assert answers == ["ok"] * 15 + ["unknown"] * 5
    assert stage.look().why == "both ledges detected"  # and comes back as if nothing had been
    assert stage.look(blind=True).status == "ok"


@pytest.mark.parametrize("trouble", [{"cut": True}, {"texture": False}])
def test_a_cut_or_a_picture_without_texture_ends_a_carried_stage(trouble):
    stage = Blind()
    stage.look()
    assert stage.look(blind=True).status == "ok"
    assert stage.look(blind=True, **trouble).status == "unknown"
    assert stage.look(blind=True).status == "unknown"  # where the stage is now, nobody knows any more
    assert stage.look().status == "ok"


def test_a_stage_never_seen_is_not_carried():
    stage = Blind()
    assert stage.look(blind=True, bodies=[(0, -80)]).status == "unknown"


def test_the_size_of_the_bodies_corrects_a_wrong_zoom():
    """Zoom errors add up from picture to picture. Bodies tell the zoom anew each time."""
    ends = []
    for bodies in ([], [(-60, -90), (50, -120)]):
        stage = Blind()
        stage.look(bodies=bodies)
        for n in range(1, 24):
            stage.zoom /= 1.02  # the flow believes in 2% more than there was, every time
            got = stage.look(zoom=1.0 + 0.04 * min(n, 20), blind=True, bodies=bodies)
        ends.append(got.stage_width_px / (800 * stage.zoom))
    assert ends[0] > 1.4 and ends[1] == pytest.approx(1.0, abs=0.08)


def test_a_body_gives_the_width_that_no_full_view_has_given():
    stage = Blind()
    one = stage.look(zoom=1.8, x=-200, bodies=[(-150, -90)])
    assert one.visible == (True, False) and one.stage_width_px == pytest.approx(1440, rel=0.02)
    assert one.confidence > 0.5  # nothing is only assumed here
    assert Blind().look(zoom=1.8, x=-200).confidence < 0.2


def test_the_ruler_learns_the_boxes_of_another_detector():
    ruler, big = learned_tracking.BodyRuler(), [Detection("fighter", 0.9, 600, 300, 160.0, 210.0)]
    assert ruler.stage_width(big) > 1800
    for _ in range(400):
        ruler.learn(big, 1000.0)
    assert ruler.stage_width(big) == pytest.approx(1000, rel=0.05)
    assert ruler.stage_width([]) is None


def test_the_classical_tracker_is_not_believed_against_the_detector():
    wrong = StageGeometry((300, 300), (700, 300), 300, 400.0, 0.9, "ok")  # a platform
    stage = Blind()
    stage.deck.answer = wrong
    assert stage.look(blind=True) is wrong  # nothing speaks against it
    assert stage.look(bodies=[(0, -80)]).left_ledge == (240, 430)  # ledges elsewhere
    assert stage.look(blind=True, bodies=[(0, -80)]).why == "flow-carried stage"  # bodies too large for it


@pytest.mark.parametrize("unseen_s, events", [(0.2, 1), (1.0, 0)])
def test_nobody_hangs_from_a_ledge_that_is_long_out_of_view(unseen_s, events):
    """Out of view for a moment, as behind the fighter's own body, a ledge is still where it was."""
    rows = []
    for n in range(60):
        t = n * DT
        hangs = 1.0 <= t < 1.8
        visible = {"left": False, "right": False}
        value = {"left_ledge": [-300, 430], "right_ledge": [1300, 430], "deck_y": 430, "stage_width_px": 1600, "visible": visible}
        rows.append(obs(t, "global", "stage_ledges", value, meta={"extrapolated_s": unseen_s}))
        out, y = (0.015, -0.02) if hangs else (-0.2, -0.15)
        place = {"x": 0.0, "y": 0.0, "offscreen": False, "stage_rel_x": 1 + 2 * out, "stage_rel_y": y}
        rows.append(obs(t, "left", "fighter_pos", place))
    assert len(list(LedgeDepartureDetector().process_stream(rows))) == events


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
    for score, wait in ((0.12, 1), (0.2, 1), (0.5, 0)):  # so little needs a second picture
        out = after_the_tag([body(AT_LEDGE, score)])
        assert [seen is not None for seen, _ in out] == [n >= wait for n in range(4)]
        for seen, meta in out[wait:]:
            assert (seen.x, seen.y) == AT_LEDGE and seen.near_ledge == "right"
            assert meta["source"] == "learned_body" and 0.9 <= meta["name_chance"] <= 1
            assert seen.confidence == score  # its confidence hides nothing


@pytest.mark.parametrize(
    ("bodies", "options"),
    [
        ([body(AT_LEDGE, 0.05)], {}),  # too weak even there
        ([body(AT_LEDGE, 0.2)], {"other": None}),  # it could be either of the two
        ([body(AT_LEDGE, 0.2)], {"other": (1090.0, 380.0)}),  # it is the other one, seen twice
        ([body(AT_LEDGE, 0.2)], {"max_hidden_s": 0.5}),
        ([body((900.0, 300.0), 0.9)], {"max_hidden_s": 0.5}),
        ([body((610.0, 335.0), 0.9)], {}),  # the body of the fighter with the tag
    ],
)
def test_a_weak_body_is_not_named_without_good_reason(bodies, options):
    assert all(seen is None for seen, _ in after_the_tag(bodies, **options))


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
    # Weak peaks stay visible to the names even if the ledges must be clearer.
    strict = LearnedDetector(lambda blob: maps, META, min_score=0.6)
    reader = HybridTrackingReader(ScreenGeometry.full(), fighters=strict)
    assert [round(d.quality, 2) for d in reader.fighter_tracker.detect(picture)] == [0.8, 0.15]


# -------------------------------------------------------------- which body is whose


ALIKE = dict.fromkeys(("left", "right"), LOOKS["left"])
CLOSE = Camera(1.3)


class Film:
    """Drawn bodies, with tags and detections given by hand. Places are stage units, as in `Camera`."""

    def __init__(self, looks=LOOKS, **options):
        self.looks, self.now, self.n, self.rows = looks, [], 0, []
        self.tracker = HybridFighterTracker(lambda picture: list(self.now), **options)

    def see(self, left=None, right=None, *, tags="", score=0.8, extra=(), missed="", stage=LEDGES, port=None):
        """One picture. `tags` and `missed` name sides by their first letter."""
        picture, places = CLOSE.view(), {"left": left, "right": right}
        for side in ("right", "left"):
            if places[side] is not None:
                draw_body(picture, CLOSE, places[side], self.looks[side], self.n)
        at = {side: CLOSE(*place) for side, place in places.items() if place is not None}
        self.now[:] = [body(p, score, 130.0) for side, p in at.items() if side[0] not in missed] + list(extra)
        found = [tag(p, side) for side, p in at.items() if side[0] in tags]
        if port:  # letters that the tag reader is not sure of yet
            found.append(MarkerDetection(*at[port], port, "tag", 0.1, 0.1, 14.0, source=PORT_TAG))
        out = self.tracker.push(self.n * DT, picture, stage, found=found)
        self.n += 1
        self.rows.append({side: (seen, meta, at.get(side)) for side, (seen, meta) in out.items()})
        return self.rows[-1]

    def start(self, left=(500.0, 320.0), right=(800.0, 320.0), pictures=10):
        for _ in range(pictures):
            out = self.see(left, right, tags="lr")
        assert out["left"][0] and out["right"][0]
        return self

    def named(self, since=0):
        return {side: [row[side][0] is not None for row in self.rows[since:]] for side in ("left", "right")}

    def swaps(self):
        """Named rows that lie nearer to the other fighter than to their own."""
        bad = []
        for n, row in enumerate(self.rows):
            for side, other in (("left", "right"), ("right", "left")):
                seen, _, own = row[side]
                theirs = row[other][2]
                if seen and theirs and (own is None or math.dist((seen.x, seen.y), own) > math.dist((seen.x, seen.y), theirs)):
                    bad.append((n, side))
        return bad


@pytest.mark.parametrize("looks", [LOOKS, ALIKE])
def test_the_only_body_left_is_the_other_fighter(looks):
    """Away from any ledge, and even in a mirror match: the tag of the one says where the other is."""
    film = Film(looks).start()
    for _ in range(20):
        film.see((500.0, 320.0), (800.0, 320.0), tags="r", missed="l")
    assert not any(film.named(10)["left"])
    for n in range(10):  # found again elsewhere
        film.see((420.0 + 5 * n, 250.0), (800.0, 320.0), tags="r")
    assert all(film.named(32)["left"]) and not film.swaps()


def test_colours_can_veto_the_elimination():
    film = Film().start()
    for _ in range(15):
        film.see(None, (800.0, 320.0), tags="r")
    film.looks = {"left": LOOKS["right"], "right": LOOKS["right"]}  # whoever this is, it is not `left`
    for _ in range(10):
        film.see((420.0, 250.0), (800.0, 320.0), tags="r")
    assert not any(film.named(25)["left"])
    assert "colours of the other fighter" in film.rows[-1]["left"][1]["why"]
    # Alike looks say nothing, however the last few points of likeness fall.
    film = Film(ALIKE).start()
    _, colour = film.tracker._evidence([body((600.0, 300.0), 0.8)], [film.tracker._who["left"].look], LEDGES)
    assert not colour.any()


def test_a_weak_body_on_the_path_is_followed():
    film = Film().start()
    for n in range(12):
        film.see((500.0 + 4 * n, 320.0), (800.0 - 4 * n, 320.0), score=0.15)
    assert all(film.named(10)["left"]) and all(film.named(10)["right"]) and not film.swaps()
    assert film.rows[-1]["left"][0].confidence == 0.15


def test_garbage_next_to_a_followed_body_changes_nothing():
    film = Film().start()
    for n in range(12):
        film.see((500.0, 320.0), (800.0, 320.0), extra=[body((200.0, 150.0), 0.2, 130.0), body((1100.0, 600.0), 0.25, 130.0)])
    assert all(film.named(10)["left"]) and all(film.named(10)["right"])
    for row in film.rows[10:]:
        for side in ("left", "right"):
            assert math.dist((row[side][0].x, row[side][0].y), row[side][2]) < 1


def test_scenery_does_not_become_the_missing_fighter():
    """The tag of `right` is there, and `left` is away. What the network half sees is no fighter's colour."""
    film = Film().start()
    for n in range(30):
        film.see(None, (800.0, 320.0), tags="r", extra=[body((250.0, 200.0), 0.15, 130.0)] if n > 3 else [])
    assert not any(film.named(10)["left"])


def test_a_missed_picture_is_not_filled_in():
    film = Film().start()
    for n in range(12):
        film.see((500.0 + 4 * n, 320.0), (800.0, 320.0), missed="l" if n in (4, 5) else "")
    assert film.named(10)["left"] == [n not in (4, 5) for n in range(12)]  # and back at once
    assert "no body found" in film.rows[14]["left"][1]["why"]


@pytest.mark.parametrize("looks", [LOOKS, ALIKE])
@pytest.mark.parametrize("together", [0, 6])
@pytest.mark.parametrize("through", [True, False])
@pytest.mark.parametrize("back", ["", "r"])
def test_a_contact_never_leaves_with_the_wrong_names(looks, together, through, back):
    """They run into each other without tags, seem one body for a while, and part or run through."""
    film = Film(looks).start()
    for n in range(45):
        gap = float(np.interp(n, [0, 14, 14 + together, 30 + together], [150, 5, -5 if through else 5, -170 if through else 170]))
        shown = back if n >= 35 else ""
        film.see((650.0 - gap, 322.0), (650.0 + gap, 314.0), tags=shown, missed="r" if abs(gap) < 25 else "")
    apart = [(n, side) for n, side in film.swaps() if not 20 <= n - 2 <= 28 + together]
    assert not apart
    if looks is LOOKS or back:
        assert all(film.named(48)["left"]) and all(film.named(48)["right"])


def test_names_that_were_exchanged_are_withheld_and_put_right_by_colours():
    film = Film().start()
    for _ in range(6):
        film.see((500.0, 320.0), (800.0, 320.0))
    g = film.tracker.names.guesses  # as if they had left a contact with each other's names
    for name in ("pos", "vel", "size", "seen_t", "sighting", "at"):
        setattr(g, name, getattr(g, name)[:, ::-1].copy())
    g.logp = g.logp - 0.2
    wrong = film.tracker.names
    wrong.guesses = type(g)(*(np.concatenate([getattr(g, f), getattr(g, f)[:, ::-1] if getattr(g, f).ndim > 1 else getattr(g, f) - 1.5])
                              for f in g.__slots__))  # fmt: skip
    for _ in range(20):
        film.see((500.0, 320.0), (800.0, 320.0))
    assert not film.swaps()
    assert all(film.named(26)["left"]) and all(film.named(26)["right"])


def test_a_fighter_who_is_gone_leaves_no_ghost_on_the_other():
    film = Film().start()
    for n in range(10):  # both without tags, then `left` is knocked out
        film.see((500.0 + 25 * n, 320.0), (800.0, 320.0), tags="r")
    for _ in range(25):
        film.see(None, (800.0, 320.0), tags="r")
    assert not any(film.named(20)["left"]) and all(film.named(20)["right"])


def test_letters_that_are_not_accepted_yet_are_a_hint():
    def after_a_break(port):
        film = Film(ALIKE).start()
        for _ in range(20):
            film.see(None, None)
        for _ in range(4):  # both are back at places that say nothing
            film.see((560.0, 200.0), (740.0, 200.0), port=port)
        return film

    assert not any(sum(after_a_break(None).named(30).values(), []))
    film = after_a_break("right")
    assert film.named()["right"][-1] and film.named()["left"][-1] and not film.swaps()


def test_no_body_is_named_while_the_hud_disagrees():
    film = Film().start()
    film.tracker.tags.hud_disagrees = True
    row = film.see((500.0, 320.0), (800.0, 320.0), tags="r")
    assert row["left"][0] is None and "HUD" in row["left"][1]["why"] and row["right"][0] is not None
    film.tracker.tags.hud_disagrees = False
    assert film.see((500.0, 320.0), (800.0, 320.0), tags="r")["left"][0] is not None


def test_the_hud_disagrees_until_the_sides_are_changed():
    tracker, said = FighterTracker(follow_bodies=False), []
    for n, picture in enumerate(game(lambda n: (GREY, GREY) if n < 4 else (BLUE, RED), 20)):
        tracker.push(n * DT, picture)
        said.append((tracker.hud_disagrees, tracker.swapped))
    assert said[3] == (False, False) and said[4] == (True, False) and said[-1] == (False, True)
    assert not any(wrong and swapped for wrong, swapped in said)


def test_a_fighter_off_the_screen_has_no_body():
    film = Film().start()
    bubble = MarkerDetection(30.0, 300.0, "left", "bubble", 0.9, 0.9, 40.0)
    for _ in range(12):
        picture = CLOSE.view()
        film.now[:] = [body((640.0, 330.0), 0.6, 130.0)]
        out = film.tracker.push(film.n * DT, picture, LEDGES, found=[bubble, tag((900.0, 300.0), "right")])
        film.n += 1
    assert out["left"][0].offscreen and film.tracker.names.guesses.sighting[0, 0] == -1


def test_a_logo_does_not_take_the_body_of_a_hidden_fighter():
    """A logo read as a bubble said that `left` is off the screen, and its body went to `right`."""

    def pictures(n):
        camera = Camera(1.0, 25 * math.sin(n / 5))
        img = camera.view()
        places = {"left": camera(500.0 + 3 * n, 320.0), "right": camera(800.0, 320.0)}
        for side, x in (("left", 500.0 + 3 * n), ("right", 800.0)):
            draw_body(img, camera, (x, 320.0), LOOKS[side], n)
        if n < 12:
            draw_tag(img, *places["left"], RED, "Ana")
            draw_tag(img, *places["right"], BLUE, "Bo7")
        draw_logo(img, 640, 74, RED)
        return img, places

    now = []
    tracker = HybridFighterTracker(lambda picture: list(now))
    for n in range(40):
        img, places = pictures(n)
        now[:] = [body(at, 0.8) for at in places.values()]
        out = tracker.push(n * DT, img, LEDGES)
        for side, (seen, _) in out.items():
            assert n < 3 or seen is not None and not seen.offscreen and math.dist((seen.x, seen.y), places[side]) < 8


# ------------------------------------------------------------------- the filter alone


def feed(names, pictures, *, dt=DT, colour=None, tagged=0):
    """`pictures` hold the places of all bodies. In the first `tagged` ones, both have a tag there."""
    out = []
    for n, places in enumerate(pictures):
        places = np.array([(*p, 100.0) for p in places], float).reshape(-1, 3)
        some = np.zeros((2, 0 if n < tagged else len(places)))
        said = some if colour is None or n < tagged else np.array(colour, float)
        out.append(names.push(n * dt, places, some + 3.0, said, (0, 1) if n < tagged else (None, None)))
    return out


def test_chances_add_up_to_one_fighter_each():
    rng = np.random.default_rng(3)
    walk = [[(300 + 9 * n, 300), (700 - 9 * n, 310), *rng.uniform((0, 0), (1280, 720), (n % 3, 2))] for n in range(60)]
    for chance in feed(NameFilter(), walk, tagged=5):
        assert chance.shape[0] == 2 and (chance >= 0).all() and (chance.sum(axis=1) <= 1 + 1e-9).all()


def test_a_contact_leaves_the_names_open_until_something_tells():
    meet = [[(400 + 10 * n, 300), (640 - 10 * n, 300)] for n in range(12)] + [[(515, 300)]] * 4
    part = [[(515 - 10 * n, 300), (515 + 10 * n, 300)] for n in range(4, 24)]
    open_ = feed(NameFilter(), meet + part, tagged=3)
    assert open_[7].max(axis=1).min() > 0.95  # known before
    assert open_[-1].max() < 0.9  # and not after
    names = NameFilter()
    feed(names, meet + part, tagged=3)
    told = names.push((len(meet + part)) * DT, np.array([(275, 300, 100), (755, 300, 100), (755, 300, 100)], float),
                      np.full((2, 2), 3.0), np.zeros((2, 2)), (2, None))  # fmt: skip
    assert told[0, 2] == pytest.approx(1) and told[1, 0] > 0.95  # one tag names both


def test_colours_count_by_time_and_not_by_picture():
    """Twice the pictures of the same half second are no more evidence."""
    got = []
    for rate in (15, 30, 60):
        names = NameFilter()
        still = [[(400.0, 300.0), (480.0, 300.0)]] * (rate // 2)  # close enough to be exchanged
        got.append(feed(names, still, dt=1 / rate, tagged=1, colour=[[1.0, -1.0], [-1.0, 1.0]]) and float(names.guesses.colour[0]))
    assert max(got) - min(got) < 0.35 * max(got) and max(got) <= 2.0 + 1e-9


def test_the_filter_keeps_few_guesses():
    names = NameFilter(keep=16)
    rng = np.random.default_rng(0)
    feed(names, [rng.uniform((400, 250), (700, 400), (6, 2)) for _ in range(40)])
    g = names.guesses
    assert len(g.logp) <= 16 and np.exp(g.logp).sum() == pytest.approx(1)
    assert len({tuple(s) for s in g.sighting.tolist()}) == len(g.logp)  # each says something else


@pytest.mark.parametrize("module", [learned_tracking, tracking])
def test_the_readers_import_no_truth_and_no_training_code(module):
    tree = ast.parse(pathlib.Path(module.__file__).read_text(encoding="utf-8"))
    names = [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    names += [f"{n.module}.{a.name}" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names]
    assert not {part for name in names for part in name.split(".")} & {"eval", "telemetry", "torch", "ultralytics", "m3"}
