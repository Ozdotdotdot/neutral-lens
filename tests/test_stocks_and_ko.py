"""Synthetic OpenCV tests for self-templated stock icons and causal stock-loss events.

Every icon, splash, and banner below is drawn here from simple shapes: no game assets.
"""

from __future__ import annotations

import ast
import json
import pathlib

import cv2
import numpy as np
import pytest

from smash_vl.eval.metrics import match_stock_losses
from smash_vl.geometry import ScreenGeometry
from smash_vl.readers import stock_loss, stocks
from smash_vl.readers.stock_loss import (
    GameEndDetector,
    SplashSignalDetector,
    StockLossDetector,
    format_stock_loss_report,
    merge_observations,
    observe_stock_signals,
)
from smash_vl.readers.stocks import DEFAULT_STOCK_LAYOUT, StockReader, StockTracker, observe_stocks
from smash_vl.schema import Observation, StockLossEvent

CORNERS = np.float32([[225, 315], [792, -3], [127, 692], [851, 495]])
CROP = (160, 40, 1600, 900)
GEOMETRIES = {
    "full": ScreenGeometry.full(),
    "crop": ScreenGeometry.from_crop(",".join(map(str, CROP))),
    "corners": ScreenGeometry.from_corners(CORNERS),
}


# ------------------------------------------------------------------------- drawing


def make_icon(kind: int) -> np.ndarray:
    """A made-up 16x16 icon with a dark rim, drawn large and shrunk for smooth edges."""
    big = np.full((128, 128, 3), 25, np.uint8)
    if kind == 0:
        cv2.circle(big, (52, 60), 38, (60, 90, 235), -1)
        cv2.rectangle(big, (70, 16), (112, 60), (240, 240, 240), -1)
        cv2.circle(big, (44, 66), 12, (20, 20, 20), -1)
    elif kind == 1:
        cv2.fillPoly(big, [np.int32([[14, 112], [64, 12], [114, 112]])], (230, 190, 60))
        cv2.rectangle(big, (50, 64), (78, 112), (30, 30, 60), -1)
    else:
        cv2.line(big, (16, 16), (112, 112), (90, 240, 120), 26)
        cv2.circle(big, (94, 34), 22, (240, 240, 250), -1)
    return cv2.resize(big, (16, 16), interpolation=cv2.INTER_AREA)


ICONS = [make_icon(k) for k in range(3)]
_RNG = np.random.default_rng(7)
# Coarse shapes plus detail at about the size of an icon, so empty slots are never flat.
SCENERY = cv2.addWeighted(
    cv2.resize(_RNG.integers(40, 190, (18, 40, 3), np.uint8), (1600, 720), interpolation=cv2.INTER_CUBIC), 0.6,
    cv2.resize(_RNG.integers(0, 256, (120, 267, 3), np.uint8), (1600, 720), interpolation=cv2.INTER_LINEAR), 0.4, 0,
)


def background(i: int) -> np.ndarray:
    """Moving scenery behind the HUD."""
    x = (i * 7) % 300
    return SCENERY[:, x : x + 1280].copy()


def draw_icons(out: np.ndarray, left: int, right: int, kinds=(0, 1)) -> np.ndarray:
    for side, n, kind in (("left", left, kinds[0]), ("right", right, kinds[1])):
        x0, y0 = DEFAULT_STOCK_LAYOUT[side]
        for k in range(n):
            x = x0 + k * DEFAULT_STOCK_LAYOUT["pitch"]
            out[y0 : y0 + 16, x : x + 16] = ICONS[kind]
    return out


def draw_splash(out: np.ndarray, left: int, right: int, gain: float = 1.0) -> np.ndarray:
    out[225:388, 265:1015] = (out[225:388, 265:1015] * 0.2).astype(np.uint8)
    cv2.rectangle(out, (604, 297), (676, 326), (245, 245, 245), -1)
    for n, x in ((left, 370), (right, 790)):
        cv2.putText(out, str(n), (x, 368), cv2.FONT_HERSHEY_SIMPLEX, 5.5, (245, 245, 245), 22, cv2.LINE_AA)
    return np.clip(out * gain, 0, 255).astype(np.uint8)


def draw_game_end(out: np.ndarray, gain: float = 1.0) -> np.ndarray:
    cv2.rectangle(out, (280, 225), (1000, 372), (250, 250, 250), -1)
    cv2.rectangle(out, (290, 235), (990, 360), (12, 12, 12), -1)
    cv2.putText(out, "GAME!", (310, 335), cv2.FONT_HERSHEY_SIMPLEX, 3.9, (60, 220, 90), 16, cv2.LINE_AA)
    return np.clip(out * gain, 0, 255).astype(np.uint8)


def show(picture: np.ndarray, mode: str) -> np.ndarray:
    """Present the canonical game picture as the given source would."""
    if mode == "crop":
        x, y, w, h = CROP
        canvas = np.full((1080, 1920, 3), (30, 25, 45), np.uint8)
        canvas[y : y + h, x : x + w] = cv2.resize(picture, (w, h), interpolation=cv2.INTER_LINEAR)
        return canvas
    if mode == "corners":
        m = cv2.getPerspectiveTransform(np.float32([[0, 0], [1280, 0], [0, 720], [1280, 720]]), CORNERS)
        return cv2.warpPerspective(picture, m, (1280, 720), flags=cv2.INTER_AREA)
    return picture


def stock_frames(counts, mode="full", dt=0.1, copies=1, kinds=(0, 1)):
    """`counts` items: `(left, right)`, or a grey level for a full-screen flash."""
    n = 0
    for i, c in enumerate(counts):
        if isinstance(c, int):
            picture = np.full((720, 1280, 3), c, np.uint8)
        else:
            picture = draw_icons(background(i), *c, kinds=kinds)
        picture = show(picture, mode)
        for _ in range(copies):
            yield n, n * dt / copies, picture
            n += 1


def values(rows, side):
    return [r.value for r in rows if r.screen_side == side]


def steps(seq):
    out = []
    for v in seq:
        if v is not None and (not out or out[-1] != v):
            out.append(v)
    return out


# --------------------------------------------------------------------- stock reader


@pytest.mark.parametrize("mode", list(GEOMETRIES))
def test_stocks_count_down_on_every_source(mode):
    truth = [(3, 3)] * 15 + [(2, 3)] * 12 + [(2, 2)] * 12 + [(1, 2)] * 12 + [(0, 2)] * 12
    rows = list(observe_stocks(stock_frames(truth, mode), GEOMETRIES[mode], source_id="v"))
    assert len(rows) == 2 * len(truth)
    assert [r.screen_side for r in rows[:2]] == ["left", "right"]
    assert steps(values(rows, "left")) == [3, 2, 1, 0]
    assert steps(values(rows, "right")) == [3, 2]
    for r in rows:
        want = truth[r.frame][0 if r.screen_side == "left" else 1]
        assert r.value in (None, want)
        assert r.field == "stocks" and r.model_version == stocks.MODEL_VERSION
        assert r.source_id == "v" and r.geometry_id == mode
    answered = np.mean([r.value is not None for r in rows if r.frame >= 10])
    assert answered > 0.85
    drop = next(r for r in rows if r.screen_side == "left" and r.value == 2)
    assert drop.meta["since_t"] == 1.5 and drop.meta["before_since_t"] == 1.4 and drop.t <= 1.8


@pytest.mark.parametrize("mode", list(GEOMETRIES))
def test_flash_is_unknown_and_never_a_stock_loss(mode):
    truth = [(3, 2)] * 15 + [255] + [(3, 2)] * 5 + [250] * 12 + [0] * 12 + [(3, 2)] * 5
    rows = list(observe_stocks(stock_frames(truth, mode), GEOMETRIES[mode]))
    assert steps(values(rows, "left")) == [3] and steps(values(rows, "right")) == [2]
    for r in rows:
        if isinstance(truth[r.frame], int):
            assert r.value is None and r.status == "unknown"
    assert all(r.value is not None for r in rows[-10:])


def test_hidden_hud_on_last_stock_is_not_zero():
    truth = [(2, 2)] * 12 + [(1, 1)] * 10 + [(0, 0)] * 20
    rows = list(observe_stocks(stock_frames(truth), GEOMETRIES["full"]))
    assert 0 not in values(rows, "left") + values(rows, "right")
    assert rows[-1].why == "no icons visible"


def test_hidden_slot_out_of_order_is_unknown():
    reader = StockReader(GEOMETRIES["full"])
    for n, t, p in stock_frames([(3, 3)] * 12):
        rows = reader.push(n, t, p)
    assert rows[0].value == 3
    covered = draw_icons(background(3), 3, 3)
    covered[685:712, 316:335] = 200
    left, right = reader.push(99, 5.0, covered)
    assert left.value is None and left.status == "unknown" and right.value == 3


def test_bright_scenery_around_an_icon_is_not_a_stock_loss():
    """Real icons are not rectangles: with a white stage in the corners of the box, whole-box
    matching lost most of the score and reported stock losses that never happened."""
    y, x = np.mgrid[:16, :16]
    shape = ((x - 7.5) ** 2 + (y - 7.5) ** 2 <= 49)[..., None]

    def picture(i, stocks, level=None):
        out = background(i) if level is None else np.full((720, 1280, 3), level, np.uint8)
        for side, kind in (("left", 0), ("right", 1)):
            x0, y0 = DEFAULT_STOCK_LAYOUT[side]
            for k in range(stocks):
                at = (slice(y0, y0 + 16), slice(x0 + 17 * k, x0 + 17 * k + 16))
                out[at] = np.where(shape, ICONS[kind], out[at])
        out[400:600, 40 * (i % 30) : 40 * (i % 30) + 40] = 128  # keeps every picture distinct
        return out

    plan = [(3, None)] * 40 + [(3, 250)] * 10 + [(3, 5)] * 10 + [(3, (40, 120, 230))] * 10 + [(2, 250)] * 10
    frames = [(i, i * 0.1, picture(i, *p)) for i, p in enumerate(plan)]
    rows = list(observe_stocks(frames, GEOMETRIES["full"]))
    for side in ("left", "right"):
        assert steps(values(rows, side)) == [3, 2]
        assert set(values(rows, side)[45:70]) == {3}, "bright, dark or orange scenery hid the icons"
    drop = next(r for r in rows if r.value == 2)
    assert drop.meta["since_t"] == 7.0


def test_icon_colours_are_compared_channel_by_channel():
    """Orange scenery is not an orange icon."""
    icon = np.zeros((64, 3), np.float32) + (30, 120, 220)
    icon[::2] *= 0.6
    scenery = np.zeros((64, 3), np.float32) + (30, 120, 220)
    scenery[:32] *= 0.9
    template = stocks.IconTemplate([icon])
    assert template.score(icon[None]) > 0.99
    assert abs(template.score(scenery[None])) < 0.1


def test_white_glare_over_the_whole_row_is_unknown_not_zero():
    reader = StockReader(GEOMETRIES["full"])
    assert reader.count([0.1, 0.0, 0.0, 0.0, 0.0], glare=True) is None
    assert reader.count([0.1, 0.0, 0.0, 0.0, 0.0]) == 0
    assert reader.count([0.9, 0.1, 0.0, 0.0, 0.0], glare=True) == 1


def test_scenery_alone_is_never_learned_as_an_icon():
    rows = list(observe_stocks(stock_frames([(0, 0)] * 30), GEOMETRIES["full"]))
    assert all(r.value is None and r.status == "starting" for r in rows)
    striped = background(0)
    striped[694:700] = 255  # an edge running behind every slot looks "repeated"
    frames = [(i, i * 0.1, cv2.add(striped, np.full_like(striped, i % 5))) for i in range(20)]
    assert all(r.value is None for r in observe_stocks(frames, GEOMETRIES["full"]))


def test_duplicate_container_frames_cannot_confirm_a_drop():
    truth = [(3, 3)] * 12 + [(2, 3)]
    rows = list(observe_stocks(stock_frames(truth, copies=6, dt=0.6), GEOMETRIES["full"]))
    assert steps(values(rows, "left")) == [3]
    left = rows[-2]
    assert left.status == "contradicts" and left.picture_id == 12 and left.meta["duplicate_frame"]


def test_new_match_resets_and_relearns_a_new_fighter():
    truth = [(3, 3)] * 12 + [(2, 3)] * 10 + [(1, 3)] * 10 + [0] * 10 + [(3, 3)] * 25
    rows = list(observe_stocks(stock_frames(truth), GEOMETRIES["full"]))
    assert steps(values(rows, "left")) == [3, 2, 1, 3]

    reader = StockReader(GEOMETRIES["full"])
    rows = []
    for n, t, p in stock_frames([(3, 3)] * 12 + [(2, 3)] * 10):
        rows += reader.push(n, t, p)
    for n, t, p in stock_frames([(3, 3)] * 30 + [(2, 3)] * 10, kinds=(2, 1)):
        rows += reader.push(100 + n, 10 + t, p)
    assert steps(values(rows, "left")) == [3, 2, 3, 2]


def test_tracker_rules():
    trk = StockTracker()
    assert [trk.push(i * 0.1, 3)[0] for i in range(3)] == [None, None, 3]
    assert trk.push(0.3, 2) == (None, "contradicts")
    assert trk.push(0.4, None) == (None, "unreadable")
    assert trk.push(0.5, 3)[0] == 3  # one low picture never sticks
    assert [trk.push(0.6 + i * 0.1, 2)[0] for i in range(3)] == [None, None, 2]
    assert (trk.since, trk.before_since) == (0.6, 0.5)
    # Many pictures in a very short time are not enough either.
    assert all(trk.push(1.0 + i * 0.01, 1)[0] is None for i in range(10))
    assert trk.push(1.2, 1)[0] == 1
    rise = [trk.push(2 + i * 0.1, 3)[0] for i in range(12)]
    assert rise[:10] == [None] * 10 and rise[-1] == 3 and trk.initial_stocks == 3


def test_ambiguous_last_icon_is_unknown_and_restarts_the_zero_run():
    """Seen on a real broadcast: a faint icon over busy scenery scored 0.2 to 0.6 in turns."""
    reader = StockReader(GEOMETRIES["full"])
    assert reader.count([0.5, 0.1, 0.0, 0.0, 0.0]) is None
    assert reader.count([0.9, 0.5, 0.0, 0.0, 0.0]) == 1  # later slots keep the looser limit
    trk = StockTracker()
    for i in range(3):
        trk.push(i * 0.1, 1)
    for i in range(3, 40):  # three empty pictures, then one that might hold the icon
        value, why = trk.push(i * 0.1, *((None, None, True) if i % 4 == 2 else (0, None, False)))
        assert value is None and why in ("contradicts", "unreadable")
    assert trk.value == 1


@pytest.mark.parametrize("dt", [0.1, 1 / 15])
def test_unsteady_last_icon_needs_longer_and_a_steady_one_does_not(dt):
    def first_zero(plan):
        trk, now = StockTracker(), 0.0
        for count, seconds in plan:
            for _ in range(int(round(seconds / dt))):
                value, _ = trk.push(round(now, 3), count)
                if value == 0:
                    return round(now - trk.since, 2)
                now += dt
        return None

    assert first_zero([(1, 2), (0, 3)]) <= 0.55
    flicker = [(1, 2), (0, 0.4), (1, 1), (0, 0.4), (1, 1)]
    assert first_zero([*flicker, (0, 0.9), (1, 1)]) is None
    assert 1.2 <= first_zero([*flicker, (0, 3)]) <= 1.3
    assert first_zero([*flicker, (1, 12), (0, 3)]) <= 0.55  # long steady again


def test_faint_icon_over_busy_scenery_never_reads_zero_but_a_real_loss_does():
    """The last icon fades in and out of the scenery, as in a real 118-picture failure."""

    def picture(i, alpha):
        out = background(34 + 4 * (i % 5))  # busy behind the icon in all five places
        x0, y0 = DEFAULT_STOCK_LAYOUT["left"]
        at = (slice(y0, y0 + 16), slice(x0, x0 + 16))
        out[at] = (alpha * ICONS[0] + (1 - alpha) * out[at]).astype(np.uint8)
        x0, y0 = DEFAULT_STOCK_LAYOUT["right"]
        out[y0 : y0 + 16, x0 : x0 + 16] = ICONS[1]
        return out

    start = [draw_icons(background(i), 2, 2) for i in range(15)] + [draw_icons(background(i), 1, 1) for i in range(15, 30)]
    cycle = [0.95] * 3 + [0.18] * 7  # clear, then a faint trace over the scenery
    fade = [picture(i, cycle[i % 10]) for i in range(30, 110)]
    gone = [draw_icons(background(i), 0, 1) for i in range(110, 130)]
    rows = list(observe_stocks([(i, i * 0.1, p) for i, p in enumerate(start + fade + gone)], GEOMETRIES["full"]))
    left = [r for r in rows if r.screen_side == "left"]
    assert steps([r.value for r in left]) == [2, 1, 0]
    assert next(r for r in left if r.value == 0).meta["since_t"] >= 10.9
    assert "unknown" in {r.status for r in left[30:110]}


# ------------------------------------------------------------------ central signals


@pytest.mark.parametrize("mode", list(GEOMETRIES))
@pytest.mark.parametrize("gain", [0.6, 1.0, 1.3])
def test_splash_and_banner_signals(mode, gain):
    plain = [background(i) for i in range(4)]
    splash = [draw_splash(background(i), 2, 3, gain) for i in range(4, 8)]
    banner = [draw_game_end(background(i), gain) for i in range(8, 13)]
    frames = [(i, i * 0.1, show(p, mode)) for i, p in enumerate(plain + splash + banner)]
    rows = list(observe_stock_signals(frames, GEOMETRIES[mode]))
    by = {f: [r for r in rows if r.field == f] for f in ("stock_splash", "game_end")}
    assert [r.value for r in by["stock_splash"]] == [False] * 4 + [None] + [True] * 3 + [False] * 5
    assert [r.value for r in by["game_end"]] == [False] * 8 + [None] + [True] * 4
    assert by["stock_splash"][5].meta["onset_t"] == 0.4 and by["game_end"][-1].meta["onset_t"] == 0.8
    assert all(r.screen_side == "global" for r in rows)


def test_signals_ignore_lookalikes():
    white = np.full((720, 1280, 3), 255, np.uint8)
    edge = background(0)
    edge[340:352] = 10
    edge[352:362] = 250  # full-width platform edge
    dash_only = background(1)
    dash_only[225:388, 265:1015] = 20
    dash_only[297:326, 604:676] = 245
    for picture in (white, np.zeros_like(white), edge, dash_only):
        noisy = [(i, i * 0.1, np.roll(picture, i, axis=1)) for i in range(5)]
        for detector in (SplashSignalDetector(GEOMETRIES["full"]), GameEndDetector(GEOMETRIES["full"])):
            assert not any(r.value for r in detector.observe(noisy))


def draw_real_splash(out: np.ndarray, left: int, right: int) -> np.ndarray:
    """As broadcast: only a thin dark outline separates digits and dash from the stage."""
    cv2.rectangle(out, (598, 290), (681, 331), (45, 45, 45), -1)
    cv2.rectangle(out, (602, 294), (677, 327), (252, 252, 252), -1)
    for n, x in ((left, 312), (right, 862)):
        for colour, thick in (((40, 40, 40), 40), ((252, 252, 252), 30)):
            cv2.putText(out, str(n), (x, 380), cv2.FONT_HERSHEY_SIMPLEX, 6, colour, thick, cv2.LINE_AA)
    return out


def draw_word(out, text, y, inks, x=262, width=750):
    """One banner line in the real place: white edge, black backing, two-tone letters."""
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 4, 20)
    ink = np.zeros((h + 30, w + 20), np.uint8)
    cv2.putText(ink, text, (10, h + 15), cv2.FONT_HERSHEY_DUPLEX, 4, 255, 20, cv2.LINE_AA)
    ink = cv2.resize(ink, (width, 155)) > 127
    edge, back = (cv2.dilate(ink.astype(np.uint8), np.ones((n, n))) > 0 for n in (47, 33))
    area = out[y : y + 155, x : x + width]
    area[edge], area[back] = 252, 8
    area[:78][ink[:78]], area[78:][ink[78:]] = inks
    return out


YELLOW, GREEN, RED = (40, 235, 245), (60, 215, 70), (30, 60, 240)


def stages():
    """Bright, dark, and busy backgrounds behind the central signals."""
    return [np.full((720, 1280, 3), 245, np.uint8), np.full((720, 1280, 3), 12, np.uint8), background(5)]


def test_splash_is_seen_over_any_stage():
    detector = SplashSignalDetector(GEOMETRIES["full"])
    for i, stage in enumerate(stages()):
        assert detector.push(2 * i, i, stage.copy()).meta["score"] < 0.1
        assert detector.push(2 * i + 1, i + 0.5, draw_real_splash(stage, 3, 2)).meta["score"] > 0.6


def test_banner_family_is_told_apart():
    """`GAME!` and the two-line `GAME SET` count. The countdown's yellow-red `GO!` does not."""
    detector = GameEndDetector(GEOMETRIES["full"])
    for i, stage in enumerate(stages()):
        game = draw_word(stage.copy(), "GAME!", 205, (YELLOW, GREEN))
        game_set = draw_word(stage.copy(), "GAME", 128, (YELLOW, GREEN), 290, 690)
        go = draw_word(stage.copy(), "GO!", 205, (YELLOW, RED))
        scores = [detector.push(4 * i + k, i + k / 4, p).meta["score"] for k, p in enumerate((game, game_set, go, stage))]
        assert min(scores[:2]) > 0.6 and max(scores[2:]) < 0.1


@pytest.mark.parametrize("fps", [10, 15])
def test_two_clear_banner_pictures_before_a_cut_are_enough(fps):
    """`GAME SET` stayed 0.15 s before a real broadcast cut away: two pictures, need=3."""
    word = draw_word(background(5), "GAME", 128, (YELLOW, GREEN), 290, 690)
    players = np.full((720, 1280, 3), (40, 50, 60), np.uint8)
    pictures = [background(4), word, np.roll(word, 1, axis=0), players, players]
    rows = list(GameEndDetector(GEOMETRIES["full"], need=3).observe((i, i / fps, p) for i, p in enumerate(pictures)))
    assert [r.value for r in rows] == [False, None, True, False, False]
    # The same picture twice is still one picture, and one is not enough.
    twice = [background(4), word, word, players]
    rows = list(GameEndDetector(GEOMETRIES["full"], need=3).observe((i, i / fps, p) for i, p in enumerate(twice)))
    assert not any(r.value for r in rows)


def test_two_unclear_banner_pictures_are_not_enough():
    class Middling(GameEndDetector):
        def measure(self, roi, grey):
            return 0.6

    rows = list(Middling(GEOMETRIES["full"], need=3).observe((i, i * 0.1, background(i)) for i in range(4)))
    assert [r.value for r in rows] == [None, None, True, True]


def test_go_never_counts_however_long_it_stays():
    go = [draw_word(background(i), "GO!", 205, (YELLOW, RED)) for i in range(8)]
    rows = GameEndDetector(GEOMETRIES["full"], need=3).observe((i, i * 0.1, p) for i, p in enumerate(go))
    assert not any(r.value for r in rows)


def test_bright_platforms_and_beams_are_no_banner():
    """Version 1 fired on long bright edges with a dark band and busy shapes above them."""
    pictures = []
    for i in range(6):
        out = background(i)
        out[250:352, 200:1100] = (20, 15, 15)
        out[352:366, 240:1040] = 250  # platform edge as long as the banner
        for x in range(260, 1040, 70):
            cv2.line(out, (x, 330), (x + 50, 240), (240, 250, 250), 9)
        pictures.append((i, i * 0.1, out))
    assert not any(r.value for r in GameEndDetector(GEOMETRIES["full"]).observe(pictures))


# ------------------------------------------------------------------------- fusion


def obs(field, t, side="global", value=None, status="ok", **kw):
    meta = kw.pop("meta", {})
    return Observation(
        frame=int(round(t * 10)), t=round(t, 3), seen_since=round(t - 0.1, 3) if t else None, screen_side=side,
        field=field, value=value, confidence=kw.pop("confidence", None), status=status, why=status,
        model_version="test", picture_id=int(round(t * 10)), decided_t=round(t, 3), meta=meta, **kw,
    )


def series(field, side, plan, end, dt=0.1):
    """Rows from `[(start_t, value-or-status)]` steps; strings are statuses."""
    rows = []
    for i in range(int(round(end / dt))):
        t = i * dt
        v = [x for s, x in plan if s <= t + 1e-9][-1]
        rows.append(obs(field, t, side, None, v) if isinstance(v, str) else obs(field, t, side, v))
    return rows


def damage(side, plan, end):
    return series("damage_pct", side, plan, end)


def icons(side, plan, end):
    return series("stocks", side, plan, end)


def shown(field, start, end):
    return [obs(field, start + i * 0.1, value=True) for i in range(int(round((end - start) * 10)))]


def run(*streams, **options):
    det = StockLossDetector(**options)
    events = list(det.process_stream(merge_observations(*streams)))
    for e in events:
        assert e.t <= e.decided_t
    return events, det


def test_blank_and_icon_drop_confirm_at_once():
    events, _ = run(
        damage("left", [(0, 96), (5, "blank"), (7.5, 0)], 20),
        damage("right", [(0, 40)], 20),
        icons("left", [(0, 3), (5.3, 2)], 20),
        icons("right", [(0, 3)], 20),
        shown("stock_splash", 7.3, 8.5),
    )
    assert len(events) == 1
    e = events[0]
    assert (e.screen_side, e.t, e.decided_t, e.seen_since) == ("left", 5.0, 5.3, 4.9)
    assert (e.stocks_before, e.stocks_after, e.meta["strength"]) == (3, 2, "ok")
    assert e.evidence == ["damage_blank", "icon_drop"]
    assert StockLossEvent.from_dict(e.to_dict()) == e


@pytest.mark.parametrize("before", [0, 1, 12, 49])
def test_early_ko_and_zero_percent_sd(before):
    events, _ = run(
        damage("right", [(0, before), (6, "blank"), (8.4, 0)], 20), damage("left", [(0, 0)], 20)
    )
    assert [(e.screen_side, e.t, e.decided_t) for e in events] == [("right", 6.0, 8.4)]
    assert events[0].evidence == ["damage_blank", "respawn_zero"] and events[0].meta["strength"] == "ok"


def test_final_stock_from_blank_and_game_banner():
    events, _ = run(
        damage("left", [(0, 130), (9, "blank")], 30),
        damage("right", [(0, 88), (11.5, "blank")], 30),  # winner's HUD is taken down later
        icons("left", [(0, 1), (9, "unknown")], 30),
        icons("right", [(0, 2), (11.5, "unknown")], 30),
        shown("game_end", 9.6, 11.5),
    )
    assert [(e.screen_side, e.t, e.stocks_before, e.stocks_after) for e in events] == [("left", 9.0, 1, 0)]
    assert events[0].evidence == ["damage_blank", "game_end"] and events[0].meta["strength"] == "ok"


def cut_streams(left, right, stocks, cut, back=None, end=20, dt=0.1):
    """Rows around a broadcast cut at `cut`: no part of the HUD is read until `back`."""

    def hidden(plan, status):
        out = [x for x in plan if x[0] < cut] + [(cut, status)]
        return out + ([(back, [v for s, v in plan if s <= back][-1])] if back else [])

    return [
        series("damage_pct", "left", hidden(left, "blank"), end, dt),
        series("damage_pct", "right", hidden(right, "blank"), end, dt),
        series("stocks", "left", hidden(stocks[0], "unknown"), end, dt),
        series("stocks", "right", hidden(stocks[1], "unknown"), end, dt),
        series("timer", "global", hidden([(0, 200)], "unknown"), end, dt),
    ]


GONE = [(0, 1), (9.0, "unknown")]  # icons of a side that loses its last stock at 9 s


@pytest.mark.parametrize("dt", [0.1, 0.0667])
@pytest.mark.parametrize("winner_stocks", [1, 2])
def test_cut_to_the_players_confirms_the_last_stock(dt, winner_stocks):
    """No banner was seen at all: blank at 9.0 s, everything gone from 9.7 s on."""
    streams = cut_streams([(0, 148)], [(0, 130), (9.0, "blank")], ([(0, winner_stocks)], GONE), 9.7, dt=dt)
    events, _ = run(*streams)
    assert [(e.screen_side, e.stocks_before, e.stocks_after) for e in events] == [("right", 1, 0)]
    assert events[0].t == pytest.approx(9.0, abs=dt) and events[0].decided_t < 13.1
    assert events[0].evidence == ["damage_blank", "hud_cut_after_last_stock"]
    assert events[0].meta["strength"] == "ok"
    # The video may also end soon after the cut.
    events, _ = run(*[[r for r in rows if r.t < 10.4] for rows in streams])
    assert [e.evidence for e in events] == [["damage_blank", "hud_cut_after_last_stock"]]
    assert events[0].meta["truncated"]


def test_ordinary_cutaways_are_never_a_last_stock_loss():
    lone = [(0, 130), (9.0, "blank")]
    one = [(0, 1)]
    cases = {
        "both readouts vanish together": cut_streams([(0, 148)], [(0, 130)], (one, one), 9.7),
        "stocks are left": cut_streams([(0, 148)], lone, (one, [(0, 2), (9.0, "unknown")]), 9.7),
        "count unknown": cut_streams([(0, 148)], lone, (one, [(0, "unknown")]), 9.7),
        "the icon was still there": cut_streams([(0, 148)], lone, (one, one), 9.7),
        "a blip just before the cut": cut_streams([(0, 148)], [(0, 130), (9.5, "blank")], (one, GONE), 9.7),
        "cut long after the blank": cut_streams([(0, 148)], lone, (one, GONE), 10.8),
        "the HUD is soon back": cut_streams([(0, 148)], [*lone, (9.8, 130)], (one, [*GONE, (9.8, 1)]), 9.7, back=11.5),
        "winner's number hidden, counts equal": cut_streams([(0, 148), (9.05, "unknown")], lone, (one, GONE), 9.7),
    }
    for name, streams in cases.items():
        events, _ = run(*streams)
        assert "hud_cut_after_last_stock" not in [x for e in events for x in e.evidence], name


def test_winner_covered_by_ko_effects_does_not_hide_the_final_loss():
    """At 10 fps both numbers went within 0.1 s on a real final KO; the winner's came back."""
    events, _ = run(
        damage("left", [(0, 126), (9, "blank")], 12), damage("right", [(0, 122), (9.1, "blank"), (9.3, 122)], 12),
        icons("left", GONE, 12), icons("right", [(0, 1), (9, "unknown")], 12), shown("game_end", 9.5, 9.7),
    )
    assert [(e.screen_side, e.t, e.evidence) for e in events] == [("left", 9.0, ["damage_blank", "game_end"])]


def test_final_stock_when_both_readouts_vanish_together():
    both = [damage(s, [(0, 90), (9, "blank")], 20) for s in ("left", "right")]
    banner = shown("game_end", 9.5, 11)
    events, _ = run(*both, icons("left", [(0, 2), (9, "unknown")], 20), icons("right", [(0, 1), (9, "unknown")], 20), banner)
    assert [(e.screen_side, e.t) for e in events] == [("right", 9.0)]
    # Without stock counts nobody can say who lost, so nothing is claimed.
    events, det = run(*both, banner)
    assert events == [] and det.rejected


def test_hidden_hud_is_not_a_stock_loss():
    events, _ = run(*[damage(s, [(0, 60), (5, "blank"), (8, 60)], 20) for s in ("left", "right")])
    assert events == []
    events, _ = run(*[damage(s, [(0, 1), (5, "blank"), (8, 1)], 20) for s in ("left", "right")])
    assert events == []


def test_simultaneous_double_ko_reports_both_sides():
    events, _ = run(*[damage(s, [(0, 80), (5, "blank"), (7.5, 0)], 20) for s in ("left", "right")])
    assert sorted((e.screen_side, e.t) for e in events) == [("left", 5.0), ("right", 5.0)]


def test_single_sustained_signals_are_weak_at_window_end():
    events, _ = run(damage("left", [(0, 70), (5, "blank")], 20), damage("right", [(0, 10)], 20))
    assert [(e.t, e.evidence, e.meta["strength"]) for e in events] == [(5.0, ["damage_blank"], "weak")]
    assert events[0].decided_t == pytest.approx(9.1)

    events, _ = run(icons("left", [(0, 3), (5, 2)], 20), damage("left", [(0, "unknown")], 20))
    assert [(e.t, e.evidence, e.meta["strength"]) for e in events] == [(5.0, ["icon_drop"], "weak")]
    assert (events[0].stocks_before, events[0].stocks_after) == (3, 2)
    assert events[0].confidence <= 0.5


def test_single_signals_that_do_not_hold_up_are_rejected():
    other = damage("right", [(0, 10)], 20)
    events, det = run(damage("left", [(0, 70), (5, "blank"), (5.6, 70)], 20), other)
    assert events == [] and det.rejected[0]["why"] == "damage came back"
    events, det = run(damage("left", [(0, 70), (5, "blank")], 20), other, icons("left", [(0, 3)], 20))
    assert events == [] and det.rejected[0]["why"] == "icons show no loss"
    events, det = run(damage("left", [(0, 70)], 20), other, icons("left", [(0, 3), (5, 2)], 20))
    assert events == [] and det.rejected[0]["why"] == "damage went on without a break"
    events, det = run(icons("left", [(0, 3), (5, 2), (7, 3)], 20))
    assert events == [] and det.rejected[0]["why"] == "stock count went up"


def test_raw_blank_status_and_icon_onset_anchor_the_event():
    rows = damage("left", [(0, 50), (5, "unknown"), (5.4, "blank"), (7.5, 0)], 12)
    for r in rows:
        if 5 <= r.t < 5.4:
            r.meta["raw_status"] = "blank"
    drop = icons("left", [(0, 3), (5.6, 2)], 12)
    for r in drop:
        r.meta.update(since_t=5.3 if r.value == 2 else 0.0, before_since_t=5.2)
    assert [e.t for e in run(rows, drop)[0]] == [5.0]
    alone = run(drop)[0]
    assert [(e.t, e.seen_since) for e in alone] == [(5.3, 5.2)]


def test_hit_glow_before_the_ko_does_not_date_it_early():
    """Seen on a real broadcast: the digits glow (reads as blank), show once more, then go."""
    number_again = damage("right", [(0, 125), (5.0, "blank"), (5.4, 140), (5.5, "blank"), (7.0, 0)], 20)
    streams = damage("left", [(0, 40)], 20), icons("right", [(0, 3), (5.6, 2)], 20), icons("left", [(0, 3)], 20)
    events, _ = run(number_again, *streams)
    assert [(e.screen_side, e.t, e.seen_since) for e in events] == [("right", 5.5, 5.4)]
    # A stray number after the icon went lies inside the real blank and changes nothing.
    stray = damage("right", [(0, 125), (5.0, "blank"), (5.8, 140), (5.9, "blank"), (7.0, 0)], 20)
    events, _ = run(stray, *streams)
    assert [(e.screen_side, e.t) for e in events] == [("right", 5.0)]


# A number that comes back unchanged. The patterns are from real false losses.
FALSE_LOSSES = {
    "a menu hides number and last icon": ([(0, 62), (5, "blank"), (5.5, 62)], [(0, 1), (5.1, 0), (6.5, 1)], None),
    "the number is higher afterwards": ([(0, 62), (5, "blank"), (5.9, 74)], [(0, 1), (5.2, 0), (7, 1)], None),
    "the icon went long before the blank": ([(0, 33), (5.9, "blank"), (6.3, 44)], [(0, 1), (5, 0), (8, 1)], None),
    "the icon never comes back": ([(0, 73), (6.9, "blank"), (7.3, 90)], [(0, 1), (5, 0)], None),
    "62 was misread as 2 first": ([(0, 62), (5.1, 2), (5.3, "blank"), (5.8, 74)], [(0, 1), (5, 0), (7, 1)], None),
    "a splash while the icons still show three": ([(0, 52), (5, "blank"), (6.4, 52)], [(0, 3)], (5.9, 7.3)),
    "a splash and no icons to be read": ([(0, 52), (5, "blank"), (5.8, 52)], [(0, "unknown")], (5.4, 7)),
}


@pytest.mark.parametrize("dt", [0.1, 1 / 15])
@pytest.mark.parametrize("name", FALSE_LOSSES)
def test_a_number_that_comes_back_unchanged_was_no_loss(name, dt):
    number, count, splash = FALSE_LOSSES[name]
    events, det = run(
        series("damage_pct", "left", number, 20, dt), series("damage_pct", "right", [(0, 40)], 20, dt),
        series("stocks", "left", count, 20, dt), series("stocks", "right", [(0, 2)], 20, dt),
        shown("stock_splash", *splash) if splash else [],
    )
    assert events == []
    assert {r["why"] for r in det.rejected} & {"damage came back", "damage went on without a break"}


@pytest.mark.parametrize("count", [[(0, 1), (5.2, 0)], [(0, 3), (5.2, 2)], [(0, 3), (4.8, 2)]])
def test_a_number_that_comes_back_at_zero_was_a_loss(count):
    number = [(0, 62), (5, "blank"), (6.1, 0)]
    events, _ = run(damage("left", number, 20), damage("right", [(0, 40)], 20), icons("left", count, 20))
    assert [(e.screen_side, e.t, e.meta["strength"]) for e in events] == [("left", min(5.0, count[1][0]), "ok")]
    assert events[0].decided_t <= 6.1  # the zero answers the question at once


def test_last_stock_waits_for_the_number_but_keeps_its_time():
    right, gone = damage("right", [(0, 40)], 20), damage("left", [(0, 62), (5, "blank")], 20)
    last = icons("left", [(0, 1), (5.2, 0)], 20)
    (event,), _ = run(gone, right, last)
    assert (event.t, event.decided_t, event.meta["strength"]) == (5.0, 6.5, "ok")
    assert (event.stocks_before, event.stocks_after) == (1, 0)
    # `GAME!` settles it at once.
    (event,), _ = run(gone, right, last, shown("game_end", 5.6, 7))
    assert (event.t, event.decided_t) == (5.0, 5.6) and "game_end" in event.evidence
    # One stray number inside the blank is no return.
    stray = damage("left", [(0, 62), (5, "blank"), (5.6, 62), (5.7, "blank")], 20)
    (event,), _ = run(stray, right, last)
    assert (event.t, event.meta["strength"]) == (5.0, "ok")
    # The video may end while it waits.
    (event,), _ = run(*[[r for r in rows if r.t < 5.9] for rows in (gone, right, last)])
    assert (event.t, event.meta["strength"], event.meta["truncated"]) == (5.0, "ok", True)


@pytest.mark.parametrize("before", [0, 2, 7])
def test_a_low_number_does_not_wait(before):
    """A self-destruct at 0% comes back at 0%, so an unchanged number says nothing there."""
    number = damage("left", [(0, before), (5, "blank"), (6.3, 0)], 20)
    events, _ = run(number, damage("right", [(0, 40)], 20), icons("left", [(0, 1), (5.2, 0)], 20))
    assert [(e.t, e.decided_t) for e in events] == [(5.0, 5.2)]


def test_hit_flash_before_the_blank_dates_the_loss_at_the_real_blank():
    """The number glows, comes back for good, and only then does the fighter lose the stock."""
    number = damage("right", [(0, 124), (5, "blank"), (5.2, 127), (5.6, "blank"), (6.9, 0)], 20)
    for count in ([(0, 3), (5.7, 2)], [(0, 1), (5.7, 0)]):
        events, _ = run(number, damage("left", [(0, 40)], 20), icons("right", count, 20), shown("stock_splash", 6.2, 7))
        assert [(e.screen_side, e.t) for e in events] == [("right", 5.6)]


def test_real_last_loss_is_found_after_a_disproved_one():
    """The faint icon stays unread to the end, so only the number and `GAME!` show the loss."""
    number = damage("left", [(0, 40), (5, "blank"), (5.5, 40), (12, "blank")], 20)
    events, _ = run(
        number, damage("right", [(0, 40)], 20), icons("left", [(0, 1), (5.1, 0)], 20), icons("right", [(0, 2)], 20),
        shown("game_end", 12.6, 14),
    )
    assert [(e.t, e.stocks_before, e.stocks_after, e.evidence) for e in events] == [
        (12.0, 1, 0, ["damage_blank", "game_end"])
    ]


def test_blank_before_the_first_number_still_bounds_the_event():
    events, _ = run(damage("left", [(0, "unknown"), (5, "blank")], 12), icons("left", [(0, 3), (5.4, 2)], 12))
    assert [(e.t, e.seen_since, e.evidence) for e in events] == [(5.0, 4.9, ["damage_blank", "icon_drop"])]


def test_cooldown_and_late_icons_never_repeat_a_ko():
    # The readout flickers during the KO, and the icon is only readable long afterwards.
    left = damage("left", [(0, 90), (5, "blank"), (6.2, 90), (6.5, "blank"), (7.7, 0)], 30)
    events, det = run(
        shown("stock_splash", 5.5, 6), left, damage("right", [(0, 5)], 30),
        icons("left", [(0, 3), (4.9, "unknown"), (14, 2)], 30),
    )
    assert [(e.t, e.stocks_before, e.stocks_after) for e in events] == [(5.0, 3, 2)]
    assert any(r["why"] == "cooldown" for r in det.rejected)
    # A later real loss still counts.
    events, _ = run(
        damage("left", [(0, 90), (5, "blank"), (7.5, 0), (9, 30), (12, "blank"), (14.5, 0)], 30),
        icons("left", [(0, 3), (5.3, 2), (12.3, 1)], 30),
    )
    assert [(e.t, e.stocks_before, e.stocks_after) for e in events] == [(5.0, 3, 2), (12.0, 2, 1)]


def test_central_signals_never_pick_the_wrong_side():
    splash = shown("stock_splash", 5.5, 6.5)
    # No side evidence: a splash or banner alone is not an event.
    assert run(splash, shown("game_end", 8, 9), damage("left", [(0, 9)], 20), damage("right", [(0, 9)], 20))[0] == []
    # Left was reported; its splash must not promote a flicker on the right.
    events, _ = run(
        splash, damage("left", [(0, 90), (4, "blank"), (6.6, 0)], 20), icons("left", [(0, 3), (4.3, 2)], 20),
        damage("right", [(0, 33), (5.2, "blank"), (5.9, 33)], 20),
    )
    assert [e.screen_side for e in events] == ["left"]
    # While both sides are open the splash is ambiguous and supports neither.
    events, _ = run(
        splash, damage("left", [(0, 90), (4.5, "blank"), (6.8, 0)], 20),
        damage("right", [(0, 33), (5.2, "blank"), (5.9, 33)], 20),
    )
    assert [(e.screen_side, e.evidence) for e in events] == [("left", ["damage_blank", "stock_splash"])]
    assert events[0].decided_t == 6.0  # only once the flicker on the right had been ruled out
    # The loser's readout was unreadable: the winner's vanishing HUD is not the loss.
    events, _ = run(
        damage("left", [(0, 90), (4, "unknown")], 20), damage("right", [(0, 33), (9, "blank")], 9.9),
        shown("game_end", 8.8, 9.9),
    )
    assert "game_end" not in [x for e in events for x in e.evidence]


def test_out_of_order_rows_are_refused():
    det = StockLossDetector()
    det.push(obs("damage_pct", 2.0, "left", 5))
    with pytest.raises(ValueError, match="time order"):
        det.push(obs("damage_pct", 1.0, "left", 5))


# ---------------------------------------------------------------------- whole match


TRUTH = [("right", 6.0), ("left", 13.0), ("right", 21.0), ("left", 29.0), ("right", 38.0)]
END = 46.0


def match_pictures(mode, dt=0.2):
    """A 3-stock match: the left player wins 1-0. Icons fall 0.2 s after each KO."""
    for i in range(int(round(END / dt))):
        t = i * dt
        left, right = (3 - sum(s == side and t >= k + 0.2 - 1e-9 for s, k in TRUTH) for side in ("left", "right"))
        picture = background(i)
        if t < 41:  # then the HUD is taken down
            draw_icons(picture, left, right)
        if any(k + 2.4 <= t < k + 3.4 for _, k in TRUTH[:-1]):
            picture = draw_splash(picture, left, right)
        if 38.6 <= t < 41:
            picture = draw_game_end(picture)
        if any(abs(t - k) < 0.01 for _, k in TRUTH):  # KO flash
            picture[:] = 250
        yield i, t, show(picture, mode)


def match_damage():
    """Scripted damage rows: the second KO is a 0% self-destruct, the third an early KO."""
    right = [(0, 0), (2, 85), (6, "blank"), (8.4, 0), (15, 22), (21, "blank"), (23.4, 0), (30, 110), (38, "blank")]
    left = [(0, 0), (13, "blank"), (15.4, 0), (18, 64), (29, "blank"), (31.4, 0), (34, 41), (41, "blank")]
    return damage("left", left, END), damage("right", right, END)


def match_observations(mode, with_damage=True):
    icon_rows, signal_rows = [], []
    reader = StockReader(GEOMETRIES[mode])
    signals = [SplashSignalDetector(GEOMETRIES[mode]), GameEndDetector(GEOMETRIES[mode], need=3)]
    for n, t, p in match_pictures(mode):
        icon_rows += reader.push(n, t, p)
        signal_rows += [d.push(n, t, p) for d in signals]
    return list(merge_observations(*(match_damage() if with_damage else ()), icon_rows, signal_rows))


@pytest.fixture(scope="module", params=list(GEOMETRIES))
def match_rows(request):
    return match_observations(request.param)


def test_full_match_scores_perfectly_at_half_a_second(match_rows):
    events = list(StockLossDetector().process_stream(match_rows))
    got = match_stock_losses([(e.screen_side, e.t) for e in events], TRUTH, tolerances_s=(0.5, 1.0, 5.0))
    for tol in ("0.5s", "1s", "5s"):
        assert got[tol]["f1"] == 1.0 and got[tol]["wrong_side_count"] == 0
    assert [(e.stocks_before, e.stocks_after) for e in events] == [(3, 2), (3, 2), (2, 1), (2, 1), (1, 0)]
    assert all(e.meta["strength"] == "ok" and e.t <= e.decided_t for e in events)


def test_full_match_without_any_damage_reader(match_rows):
    rows = [r for r in match_rows if r.field != "damage_pct"]
    events = list(StockLossDetector().process_stream(rows))
    got = match_stock_losses([(e.screen_side, e.t) for e in events], TRUTH, tolerances_s=(0.5,))["0.5s"]
    assert got["f1"] == 1.0 and got["wrong_side_count"] == 0


def test_detector_is_strictly_causal(match_rows):
    """Cutting the stream anywhere never changes what was already said."""

    def said(rows):
        det = StockLossDetector()
        return [e.to_dict() for r in rows for e in det.push(r)]

    whole = said(match_rows)
    for cut in range(0, len(match_rows), 151):
        end = match_rows[cut - 1].t if cut else -1.0
        head = said(match_rows[:cut])
        assert head == whole[: len(head)]
        assert all(e["decided_t"] >= end for e in whole[len(head) :])


def test_picture_readers_are_strictly_causal():
    truth = [(3, 3)] * 9 + [250] + [(2, 3)] * 5
    frames = list(stock_frames(truth))
    for observe in (observe_stocks, observe_stock_signals):
        whole = [o.to_dict() for o in observe(iter(frames), GEOMETRIES["full"])]
        for n in (1, 6, 10, 12):
            assert [o.to_dict() for o in observe(iter(frames[:n]), GEOMETRIES["full"])] == whole[: 2 * n]


# ------------------------------------------------------------------ report, imports


def test_report_is_readable_and_machine_readable():
    events, _ = run(
        damage("left", [(0, 96), (2, "blank"), (4.5, 0), (59.96, 0)], 70),
        icons("left", [(0, 3), (2.2, 2), (63, 1)], 70),
        damage("right", [(0, 5)], 70),
    )
    text = format_stock_loss_report(events)
    assert "| 1 | left | 3 -> 2 | 0:02.0 | [0:00.0, 0:04.0] | ok | damage_blank, icon_drop |" in text
    rows = json.loads(format_stock_loss_report(events, clip_pre_s=1.0, clip_post_s=1.0, fmt="json"))
    assert rows[0]["clip"] == [1.0, 3.0] and rows[0]["stocks"] == "3 -> 2"
    assert stock_loss._clock_text(59.96) == "1:00.0" and stock_loss._clock_text(125.34) == "2:05.3"
    assert "No stock losses" in format_stock_loss_report([])
    with pytest.raises(ValueError, match="fmt"):
        format_stock_loss_report([], fmt="html")  # type: ignore[arg-type]


def test_new_readers_import_no_telemetry():
    for module in (stocks, stock_loss):
        tree = ast.parse(pathlib.Path(module.__file__).read_text(encoding="utf-8"))
        names = [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
        names += [
            f"{n.module}.{a.name}" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names
        ]
        parts = {p for name in names for p in name.split(".")}
        assert not parts & {"eval", "truth", "card", "fight"}
