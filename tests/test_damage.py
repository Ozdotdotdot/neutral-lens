"""Synthetic OpenCV tests for the causal damage reader, its tracker, and its metrics.

Digits are drawn with OpenCV's own font: no game assets or private footage are needed.
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys

import cv2
import numpy as np
import pytest

from smash_vl.eval.damage_metrics import BLANK, OUTSIDE, DamageTruth, report_damage
from smash_vl.geometry import ScreenGeometry
from smash_vl.readers import damage
from smash_vl.schema import Observation, read_jsonl, write_jsonl

LAYOUT = damage.DEFAULT_DAMAGE_LAYOUT
CORNERS = np.float32([[225, 315], [792, -3], [127, 692], [851, 495]])
WHITE, YELLOW, ORANGE = (250, 250, 250), (70, 220, 250), (40, 130, 240)
RED, DARK_RED = (30, 30, 190), (15, 10, 125)  # BGR
STAGES = [(120, 90, 60), (60, 60, 60), (150, 170, 90), (40, 90, 40)]
CALIBRATION_STAGES = [(120, 90, 60), (60, 60, 60), (200, 190, 175)]  # STAGES[2:] stay unseen
FULL = ScreenGeometry.full()
CAM = ScreenGeometry.from_corners(CORNERS)


def colour_of(percent: float):
    for limit, colour in ((40, WHITE), (90, YELLOW), (150, ORANGE), (250, RED)):
        if percent < limit:
            return colour
    return DARK_RED


def stamp(out: np.ndarray, text: str, box, colour) -> None:
    """Draw outlined text stretched to fill `box` (x, y, w, h)."""
    x, y, w, h = (int(round(v)) for v in box)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 3, 9)
    layers = []
    for thick in (26, 9):
        m = np.zeros((th + 30, tw + 30), np.uint8)
        cv2.putText(m, text, (15, th + 15), cv2.FONT_HERSHEY_DUPLEX, 3, 255, thick, cv2.LINE_AA)
        layers.append(cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA)[..., None] / 255.0)
    area = out[y : y + h, x : x + w].astype(np.float64)
    for alpha, ink in zip(layers, ((15, 15, 15), colour)):
        area = area * (1 - alpha) + np.array(ink) * alpha
    out[y : y + h, x : x + w] = area.astype(np.uint8)


def draw_screen(left=None, right=None, back=STAGES[0], noise=0.0, seed=0, shake=(0, 0), colour=None):
    """A 1280x720 game picture showing e.g. `138.5%`; None leaves that side blank."""
    out = np.full((720, 1280, 3), back, np.uint8)
    s = LAYOUT["scale"]
    for side, percent in (("left", left), ("right", right)):
        if percent is None:
            continue
        x0, y0 = LAYOUT[side][0] + shake[0], LAYOUT[side][1] + shake[1]
        ink = colour or colour_of(percent)
        whole, tenth = f"{percent:.1f}".split(".")
        for char, slot in zip(reversed(whole), reversed(damage.SLOTS)):
            x, y, w, h = LAYOUT["cells"][slot]
            stamp(out, char, (x0 + x / s + 1, y0 + y / s + 2, w / s - 2, h / s - 4), ink)
        x, y, w, h = LAYOUT["cells"]["ones"]
        stamp(out, f".{tenth}%", (x0 + (x + w) / s + 1, y0 + (y + h) / s - 20, 38, 18), ink)
    if noise:
        hud = out[570:]  # noise elsewhere would only cost time
        grain = np.random.default_rng(seed).standard_normal(hud.shape, np.float32) * noise
        out[570:] = np.clip(hud + grain, 0, 255).astype(np.uint8)
    return out


def simulate_camera(picture: np.ndarray) -> np.ndarray:
    m = cv2.getPerspectiveTransform(np.float32([[0, 0], [1280, 0], [0, 720], [1280, 720]]), CORNERS)
    return cv2.warpPerspective(picture, m, (1280, 720), flags=cv2.INTER_AREA)


def simulate_overlay_stream(picture: np.ndarray, box=(160, 40, 1600, 900)) -> np.ndarray:
    x, y, w, h = box
    canvas = np.full((1080, 1920, 3), (30, 25, 45), np.uint8)
    canvas[y : y + h, x : x + w] = cv2.resize(picture, (w, h), interpolation=cv2.INTER_LINEAR)
    return canvas


def crop(picture: np.ndarray, side="left", geometry=FULL) -> np.ndarray:
    layout = damage.side_layout(LAYOUT, side)
    return damage.crop_side(picture, geometry.roi_matrix(layout, picture.shape), layout)


def make_reader(geometry=FULL, view=lambda p: p) -> damage.DamageReader:
    """Calibrate on a few numbers that show every digit, in every colour band."""
    shown = [0, 7, 18, 29, 36, 45, 52, 63, 74, 81, 90, 107, 123, 146, 158, 189, 214, 235, 267, 308]
    crops, labels = [], []
    for i, n in enumerate(shown):
        for back in CALIBRATION_STAGES:
            picture = view(draw_screen(n, n, back=back))
            crops.append(crop(picture, damage.SIDES[i % 2], geometry))
            labels.append(n)
    crops.append(crop(view(draw_screen()), "left", geometry))
    labels.append(None)
    return damage.DamageReader(*damage.examples(crops, labels, LAYOUT), LAYOUT)


@pytest.fixture(scope="module")
def reader() -> damage.DamageReader:
    return make_reader()


@pytest.fixture(scope="module")
def cam_reader() -> damage.DamageReader:
    return make_reader(CAM, simulate_camera)


def observe(reader, shown, geometry=FULL, view=lambda p: p, dt=0.1, **kwargs):
    """`shown` holds (left, right) pairs or ready pictures. Noise keeps pictures distinct."""
    frames = [
        (i, i * dt, view(s if isinstance(s, np.ndarray) else draw_screen(*s, noise=4, seed=i)))
        for i, s in enumerate(shown)
    ]
    return list(damage.observe_damage(iter(frames), reader, geometry, **kwargs))


def side_of(obs, side="left"):
    return [o for o in obs if o.screen_side == side]


# --- Reading single pictures ---------------------------------------------------------


@pytest.mark.parametrize("back", STAGES)
@pytest.mark.parametrize("percent", [0, 9, 60, 88, 110, 138, 180, 256, 350, 999])
def test_reads_every_colour_band_on_other_backgrounds(reader, percent, back):
    picture = draw_screen(percent, 999 - percent, back=back, noise=5, seed=percent)
    assert reader.read(crop(picture, "left"))["percent"] == percent
    assert reader.read(crop(picture, "right"))["percent"] == 999 - percent


@pytest.mark.parametrize("colour", [WHITE, YELLOW, ORANGE, RED, DARK_RED])
def test_white_calibration_alone_reads_every_colour(colour):
    shown = [10, 23, 45, 67, 89]
    crops = [crop(draw_screen(n, colour=WHITE)) for n in shown]
    white = damage.DamageReader(*damage.examples(crops, shown, LAYOUT), LAYOUT)
    for percent in (4, 71, 158, 306):
        assert white.read(crop(draw_screen(percent, colour=colour, noise=3)))["percent"] == percent


@pytest.mark.parametrize("shown,whole", [(41.4, 41), (138.5, 138), (0.9, 0), (9.9, 9), (99.9, 99), (100.1, 100)])
def test_decimal_and_percent_sign_are_ignored(reader, shown, whole):
    assert reader.read(crop(draw_screen(shown)))["percent"] == whole


@pytest.mark.parametrize("back", STAGES)
def test_blank_is_its_own_answer(reader, back):
    got = reader.read(crop(draw_screen(back=back, noise=5)))
    assert (got["status"], got["why"], got["percent"], got["guess"]) == ("blank", "blank_hud", None, None)


def test_noise_occlusion_and_flash_are_unknown_not_blank_or_zero(reader):
    noisy = draw_screen(noise=60)
    occluded = draw_screen(57)
    cv2.line(occluded, (326, 600), (480, 664), (255, 255, 255), 14)
    cv2.line(occluded, (326, 664), (480, 600), (0, 0, 0), 14)
    flash = np.full((720, 1280, 3), 255, np.uint8)
    for picture in (noisy, occluded, flash):
        got = reader.read(crop(picture))
        assert (got["status"], got["percent"], got["guess"]) == ("unknown", None, None)


def test_calibrated_blank_pattern_is_blank_despite_its_contrast():
    """HUD furniture left behind after a KO has contrast, but is known to be no digit."""
    def furniture(**kwargs):
        out = draw_screen(**kwargs)
        for x in range(330, 480, 14):
            cv2.line(out, (x, 600), (x + 20, 666), (210, 210, 210), 3)
        return out

    shown = [10, 23, 45, 67, 89]
    crops = [crop(draw_screen(n)) for n in shown]
    without = damage.DamageReader(*damage.examples(crops, shown, LAYOUT), LAYOUT)
    knows = damage.DamageReader(*damage.examples([*crops, crop(furniture())], [*shown, None], LAYOUT), LAYOUT)
    test = crop(furniture(noise=4, seed=3))
    assert without.read(test)["status"] == "unknown"
    assert knows.read(test)["status"] == "blank"
    assert knows.read(crop(draw_screen(71)))["percent"] == 71


@pytest.mark.parametrize("shake", [(-6, 0), (6, 3), (0, -5), (3, 5), (-4, -4)])
def test_shaken_digits_are_found_by_the_shift_search(reader, shake):
    for percent in (8, 47, 126):
        assert reader.read(crop(draw_screen(percent, shake=shake)))["percent"] == percent


def test_missing_ones_digit_is_malformed_not_a_smaller_number(reader):
    picture = draw_screen(47)
    x, y, w, h = LAYOUT["cells"]["ones"]
    x0, y0 = LAYOUT["left"][:2]
    picture[y0 : y0 + 63, x0 + x // 2 : x0 + 154] = STAGES[0]
    got = reader.read(crop(picture))
    assert got["percent"] is None and got["guess"] is None and got["status"] == "unknown"


def test_close_runner_up_is_only_a_weak_guess(reader):
    strict = damage.DamageReader(reader.digits, reader.names, reader.blanks, reader.blank_slots, margin=2.0)
    got = strict.read(crop(draw_screen(63)))
    assert (got["status"], got["percent"], got["guess"]) == ("weak", None, 63)


def test_calibration_must_show_every_digit():
    with pytest.raises(ValueError, match="never shows"):
        damage.DamageReader(*damage.examples([crop(draw_screen(123))], [123], LAYOUT))
    with pytest.raises(ValueError, match="0-999"):
        damage.split_percent(1000)


def test_model_file_round_trip(reader, tmp_path):
    path = tmp_path / "damage.npz"
    custom = damage.DamageReader(
        reader.digits, reader.names, reader.blanks, reader.blank_slots,
        LAYOUT, 0.61, 0.04, 0.86, 9.0, 0.3, model_version="damage-test",
    )
    custom.save(path)
    loaded = damage.DamageReader.load(path)
    assert [getattr(loaded, k) for k in loaded.LIMITS] == [0.61, 0.04, 0.86, 9.0, 0.3]
    assert loaded.model_version == "damage-test" and loaded.layout == LAYOUT
    assert len(loaded.blanks) == len(reader.blanks) and (loaded.blank_slots == reader.blank_slots).all()
    for percent in (None, 5, 72, 194):
        a, b = custom.read(crop(draw_screen(percent))), loaded.read(crop(draw_screen(percent)))
        assert (a["percent"], a["status"]) == (b["percent"], b["status"])
        assert a["percent"] == percent
    assert reader.model_version == damage.MODEL_VERSION == "damage-nn-causal-v1"


# --- Sources ---------------------------------------------------------------------------


def test_clean_1080p_full_frame(reader):
    obs = observe(reader, [(41.4, 138.5)] * 3, view=lambda p: cv2.resize(p, (1920, 1080)))
    assert [(o.screen_side, o.value, o.status) for o in obs[-2:]] == [("left", 41, "ok"), ("right", 138, "ok")]
    assert all(o.field == "damage_pct" and o.geometry_id == "full" for o in obs)


def test_tournament_overlay_crop(reader):
    geometry = ScreenGeometry.from_crop("160,40,1600,900")
    obs = observe(reader, [(63, 204)] * 3, geometry, simulate_overlay_stream, source_id="set-1")
    assert [(o.value, o.geometry_id, o.source_id) for o in obs[-2:]] == [(63, "crop", "set-1"), (204, "crop", "set-1")]


def test_oblique_webcam_corners(cam_reader):
    shown = [(57, 171)] * 3 + [(None, 171)] * 3 + [(0, 312)] * 3
    obs = observe(cam_reader, shown, CAM, simulate_camera)
    assert [side_of(obs)[i].value for i in (2, 5, 8)] == [57, None, 0]
    assert side_of(obs)[5].status == "blank"
    assert [side_of(obs, "right")[i].value for i in (2, 5, 8)] == [171, 171, 312]


# --- Tracking --------------------------------------------------------------------------


def run_tracker(values, dt=0.1, ids=None, **kwargs):
    """Values: number, None (unreadable), "blank", or ("guess", number)."""
    tracker = damage.DamageTracker(**kwargs)
    out = []
    for i, v in enumerate(values):
        guess = v[1] if isinstance(v, tuple) else None
        out.append(
            tracker.push(
                round(i * dt, 3),
                v if isinstance(v, int) else None,
                guess,
                blank=v == "blank",
                picture_id=i if ids is None else ids[i],
            )
        )
    return out


def test_tracker_confirms_changes_and_drops_single_picture_glitches():
    got = run_tracker([40, 40, 47, 40, 52, 52])
    assert [s.value for s in got] == [None, 40, None, 40, None, 52]
    assert [s.why for s in got] == ["starting", "ok", "unconfirmed_change", "ok", "unconfirmed_change", "ok"]
    assert got[2].status == "unknown"
    assert got[5].since == 0.4  # decided at 0.5 s, first seen at 0.4 s


def test_tracker_never_fills_holes():
    assert [s.value for s in run_tracker([40, 40, None, None, 40])] == [None, 40, None, None, 40]
    got = run_tracker([40, 40, None, 55, None, 55])
    assert [s.value for s in got] == [None, 40, None, None, None, 55]
    # Evidence that is too old does not add up.
    assert run_tracker([40, 40, 55] + [None] * 15 + [55])[-1].value is None


def test_tracker_asks_more_of_impossible_jumps():
    got = run_tracker([40, 40, 140, 140, 40])
    assert [s.value for s in got] == [None, 40, None, None, 40]
    assert (got[2].status, got[2].why) == ("contradicts", "impossible_jump")
    assert run_tracker([40, 40, 140, 140, 140])[-1].value == 140
    assert run_tracker([138, 138, 38, 38])[-1].why == "impossible_jump"  # a lost hundreds digit
    assert run_tracker([138, 138, 0, 0])[-1].value == 0  # a respawn whose blank was missed
    assert run_tracker([40, 40] + [None] * 12 + [140, 140])[-1].value == 140  # time enough for a combo


def test_tracker_ignores_duplicate_container_frames():
    assert [s.value for s in run_tracker([40] * 5, ids=[0] * 5)] == [None] * 5
    got = run_tracker([40, 40, 62, 62, 62, 40], ids=[0, 1, 2, 2, 2, 3])
    assert [s.value for s in got] == [None, 40, None, None, None, 40]
    got = run_tracker([40, 40, "blank", "blank", "blank"], ids=[0, 1, 2, 2, 3])
    assert [s.why for s in got[2:]] == ["blank_single", "blank_single", "blank_hud"]


def test_tracker_reports_the_first_blank_at_once():
    got = run_tracker([120, 120, "blank", None, "blank", "blank", 0, 0])
    assert [(s.status, s.why) for s in got[2:6]] == [
        ("weak", "blank_single"), ("unknown", "unreadable"), ("blank", "blank_hud"), ("blank", "blank_hud"),
    ]
    assert [s.since for s in (got[2], got[4], got[5])] == [0.2, 0.2, 0.2]
    assert [s.value for s in got[2:]] == [None] * 5 + [0]
    # One stray blank does not end the number.
    assert run_tracker([50, 50, "blank", 50])[-1].value == 50


def test_weak_guess_counts_only_when_it_repeats_the_confirmed_number():
    got = run_tracker([50, 50, ("guess", 50), ("guess", 58), ("guess", 58)])
    assert [(s.value, s.status) for s in got[2:]] == [(50, "weak"), (None, "unknown"), (None, "unknown")]
    assert run_tracker([("guess", 50)] * 4)[-1].value is None
    assert run_tracker([50, 50] + [None] * 101 + [("guess", 50)])[-1].value is None


def test_observe_damage_blank_timing_and_duplicates(reader):
    ko = draw_screen(None, 30, noise=4, seed=50)
    shown = [(120, 30)] * 3 + [ko, ko.copy()] + [(None, 30)] * 2 + [(0, 30)] * 2
    left = side_of(observe(reader, shown))
    assert [o.picture_id for o in left] == [0, 1, 2, 3, 3, 4, 5, 6, 7]
    assert [o.meta["duplicate_frame"] for o in left[3:5]] == [False, True]
    assert [o.why for o in left[3:7]] == ["blank_single", "blank_single", "blank_hud", "blank_hud"]
    assert all(o.meta["raw_status"] == "blank" and o.meta["since"] == 0.3 for o in left[3:7])
    assert left[5].decided_t == 0.5
    assert [o.value for o in left] == [None, 120, 120] + [None] * 5 + [0]


def test_a_repeated_picture_never_confirms_itself(reader):
    picture = draw_screen(77, 12)
    assert all(o.value is None for o in observe(reader, [picture] * 6))


def test_fade_to_black_is_not_a_ko(reader):
    obs = observe(reader, [(50, 60)] * 2 + [np.zeros((720, 1280, 3), np.uint8)])
    assert {(o.status, o.why) for o in obs[-2:]} == {("unknown", "black_picture")}


def test_strict_causality_and_schema_round_trip(reader, tmp_path):
    shown = [(40, 5), (40, 5), (55, 5), (40, 5), (None, 5), (None, 18), (0, 18), (0, 118), (0, 118)]
    whole = [o.to_dict() for o in observe(reader, shown)]
    for n in range(1, len(shown)):
        assert [o.to_dict() for o in observe(reader, shown[:n])] == whole[: 2 * n]
    assert [r["screen_side"] for r in whole[:4]] == ["left", "right"] * 2
    assert whole[0]["seen_since"] is None and whole[2]["seen_since"] == 0.0
    assert all(r["decided_t"] == r["t"] for r in whole)
    path = tmp_path / "rows.jsonl"
    write_jsonl(path, whole)
    assert [Observation.from_dict(r).to_dict() for r in read_jsonl(path)] == whole


# --- Backends and imports --------------------------------------------------------------


class FakeOcr:
    def __init__(self, *found):
        self.found, self.shapes = found, []

    def predict(self, picture):
        self.shapes.append(picture.shape)
        return [{"rec_texts": [t for t, _ in self.found], "rec_scores": [s for _, s in self.found]}]


def test_ocr_text_parsing():
    parse = damage.parse_percent_text
    texts = ["41.4%", "138.5", "414%", "1385%", "41", "0.0%", "41 .4%"]
    assert [parse(t) for t in texts] == [41, 138, 41, 138, 41, 0, 41]
    assert [parse(t) for t in ("", "%", "4%", "1385", "O.0%", "P1", "4.14%", "-3")] == [None] * 8


def test_optional_ocr_backend_with_a_stand_in_engine():
    engine = FakeOcr(("41", 0.97))
    backend = damage.PaddleOcrDamageBackend(engine=engine)
    left = side_of(observe(backend, [(41.4, None)] * 2))
    assert left[-1].value == 41 and left[-1].model_version == damage.OCR_MODEL_VERSION
    full_width = crop(draw_screen(41.4)).shape[1]
    assert all(shape[1] < full_width for shape in engine.shapes)  # the decimal is cut off
    assert len(engine.shapes) == 2  # a blank side is never sent to the OCR

    picture = crop(draw_screen(41.4))
    assert damage.PaddleOcrDamageBackend(engine=FakeOcr(("41", 0.5))).read(picture)["guess"] == 41
    for found in ((), (("4", 0.9), ("1", 0.9)), (("P1", 0.9),)):
        assert damage.PaddleOcrDamageBackend(engine=FakeOcr(*found)).read(picture)["status"] == "unknown"


def test_ocr_engine_is_imported_lazily_without_mkldnn(monkeypatch):
    asked = {}

    class PaddleOCR(FakeOcr):
        def __init__(self, **kwargs):
            asked.update(kwargs)
            super().__init__(("41", 0.9))

    monkeypatch.setitem(sys.modules, "paddleocr", type("Module", (), {"PaddleOCR": PaddleOCR}))
    backend = damage.PaddleOcrDamageBackend()
    assert not asked
    assert backend.read(crop(draw_screen(41)))["percent"] == 41
    assert asked["enable_mkldnn"] is False
    monkeypatch.setitem(sys.modules, "paddleocr", None)
    with pytest.raises(ImportError, match="optional"):
        damage.PaddleOcrDamageBackend().read(crop(draw_screen(41)))


def test_reader_never_loads_telemetry_eval_or_ocr():
    text = pathlib.Path(damage.__file__).read_text(encoding="utf-8")
    for word in ("smash_vl.eval", "import truth", "import card", "import fight"):
        assert word not in text
    code = (
        "import sys, smash_vl.readers.damage; "
        "bad = {'eval', 'truth', 'card', 'fight', 'paddleocr'}; "
        "print([m for m in sys.modules if bad & set(m.split('.'))])"
    )
    source = str(pathlib.Path(damage.__file__).resolve().parents[2])
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, env={"PYTHONPATH": source}
    )
    assert done.stdout.strip() == "[]"


# --- Metrics ---------------------------------------------------------------------------


def write_truth(tmp_path, text, **kwargs) -> DamageTruth:
    path = tmp_path / "truth.csv"
    path.write_text(text, encoding="utf-8")
    return DamageTruth(path, **kwargs)


def row(t, side, value, status="ok", why="ok"):
    return {
        "t": t, "field": "damage_pct", "screen_side": side, "value": value,
        "status": status, "why": why, "meta": {"raw": value},
    }


def test_truth_formats_floor_and_blank(tmp_path):
    truth = write_truth(tmp_path, "console_s,left_damage,right_damage\n0,41.9,0\n1,,138.5\n2,-1,138.5\n3,0.0,140\n")
    assert truth.at("left", [-0.1, 0.5, 1.5, 2.5, 3.0, 3.1]).tolist() == [OUTSIDE, 41, BLANK, BLANK, 0, OUTSIDE]
    assert truth.at("right", 11.5, offset=10.0).tolist() == 138
    assert truth.hits("left").tolist() == [] and truth.hits("right", 10.0).tolist() == [11.0, 13.0]

    truth = write_truth(
        tmp_path, "video_s,screen_side,damage_pct\n5,left,60\n0,left,12\n0,right,\n5,Right,3\n"
    )
    assert truth.at("left", [0, 4.9, 5]).tolist() == [12, 12, 60]
    assert truth.at("right", [0, 5]).tolist() == [BLANK, 3]

    for bad in ("a,b\n1,2\n", "console_s,left_damage,right_damage\n", "video_s,screen_side,damage_pct\n0,p1,3\n"):
        with pytest.raises(ValueError):
            write_truth(tmp_path, bad)


def test_spot_check_truth_scores_only_near_labels(tmp_path):
    text = "video_s,screen_side,damage_pct\n0,left,12\n5,left,60\n"
    truth = write_truth(tmp_path, text, hold_s=0.2)
    assert truth.at("left", [0.1, 2.5, 5.1, 5.3]).tolist() == [12, OUTSIDE, 60, OUTSIDE]
    got = report_damage([row(0.1, "left", 12), row(2.5, "left", 31), row(5.1, "left", 60)], truth, 0.0, 0, 10)
    assert got["unlabelled"] == 1 and got["overall"]["exact_on_answered"] == 1.0
    assert got["after_hit"]["known_hits"] is False and got["changes"]["in_truth"] == 0


def test_report_damage_breakdowns(tmp_path):
    # Left: 50 -> 110 at 2 s, KO'd at 4 s, back at 6 s with 0. Right: always 20.
    truth = write_truth(
        tmp_path, "console_s,left_damage,right_damage\n0,50.9,20\n2,110.2,20\n4,,20\n6,0,20\n8,0,20\n"
    )
    left = []
    for i in range(16):
        t = i * 0.5
        if t < 2:
            left.append(row(t, "left", 50))
        elif t < 2.5:
            left.append(row(t, "left", None, "unknown", "unconfirmed_change"))
        elif t < 3:
            left.append(row(t, "left", 11))
        elif t < 4:
            left.append(row(t, "left", 110))
        elif t < 4.5:
            left.append(row(t, "left", 110))
        elif t < 6:
            left.append(row(t, "left", None, "blank", "blank_hud"))
        else:
            left.append(row(t, "left", 0))
    right = [row(i * 0.5, "right", 20) for i in range(16)]
    right[3] = row(1.5, "right", None, "weak", "blank_single")
    noise = [{"t": 1.0, "field": "timer", "screen_side": "global", "value": 7}]
    got = report_damage([*left, *right, *noise], truth, 0.0, 0.0, 8.0)
    json.dumps(got)

    assert got["samples"] == 32 and got["whole_number_rule"] == "floor"
    # 28 samples display a number; two are silent and one is wrong.
    assert (got["overall"]["samples"], got["overall"]["read"], got["overall"]["exact"]) == (28, 26, 25)
    assert got["overall"]["coverage"] == round(26 / 28, 4)
    assert got["overall"]["exact_on_answered"] == round(25 / 26, 4)
    assert got["per_side"]["right"]["exact_on_answered"] == 1.0
    assert got["per_side"]["right"]["coverage"] == round(15 / 16, 4)
    assert got["wrong_at"] == [["left", 2.5, 11, 110]]
    assert got["silent_at"] == [["right", 1.5], ["left", 2.0]]

    high, low = got["by_damage"][">=100%"], got["by_damage"]["<100%"]
    assert (high["samples"], high["read"], high["exact"]) == (4, 3, 2)
    assert (low["samples"], low["wrong"]) == (24, 0)

    inside, outside = got["after_hit"]["inside"], got["after_hit"]["outside"]
    assert (inside["samples"], inside["read"], inside["exact"]) == (2, 1, 0)
    assert outside["samples"] == 26 and outside["wrong"] == 0

    blank = got["blank_display"]
    assert (blank["samples"], blank["false_reads"], blank["false_read_rate"]) == (4, 1, 0.25)
    assert blank["false_reads_at"] == [["left", 4.0, 110]] and blank["false_reads_only_at_a_change"] == 1
    assert (blank["said_blank"], blank["blank_while_displayed"]) == (3, 1)
    assert blank["blank_while_displayed_at"] == [["right", 1.5, 20]]
    assert blank["repeat_last_false_read_rate"] == 1.0

    assert got["changes"]["in_truth"] == 2 and got["changes"]["new_number_read"] == 2
    assert got["changes"]["first_read_late_s"]["max"] == 1.0


def test_repeat_last_baseline_exposes_flat_stretches(tmp_path):
    """50 flat samples flatter both; only the changes tell a reader from its last number."""
    truth = write_truth(
        tmp_path, "video_s,screen_side,damage_pct\n0,left,10\n5,left,20\n5.1,left,30\n5.2,left,40\n5.3,left,40\n"
    )
    rows = [row(round(i * 0.1, 3), "left", int(truth.at("left", round(i * 0.1, 3)))) for i in range(53)]
    got = report_damage(rows, truth, 0.0, 0.0, 6.0, edge=0.0)
    assert got["overall"]["exact_on_all"] == 1.0
    assert got["overall"]["repeat_last"]["exact_on_all"] == round(49 / 53, 4)
    assert got["after_hit"]["inside"]["exact_on_all"] == 1.0
    assert got["after_hit"]["inside"]["repeat_last"]["exact_on_all"] == 0.0


def test_report_damage_without_rows(tmp_path):
    truth = write_truth(tmp_path, "console_s,left_damage,right_damage\n0,1,2\n9,1,2\n")
    got = report_damage([], truth, 0.0, 0.0, 9.0)
    assert got["samples"] == 0 and got["overall"]["coverage"] is None


def test_reader_and_metrics_end_to_end(reader, tmp_path):
    shown = [(12.7, 0)] * 4 + [(41.4, 0)] * 6 + [(None, 0)] * 5 + [(0, 138.5)] * 6
    lines = [f"{i * 0.1:.1f},{'' if a is None else a},{b}" for i, (a, b) in enumerate(shown)]
    truth = write_truth(tmp_path, "console_s,left_damage,right_damage\n" + "\n".join(lines) + "\n")
    got = report_damage(observe(reader, shown), truth, 0.0, 0.0, 3.0)
    assert got["overall"]["wrong"] == 0 and got["overall"]["exact_on_answered"] == 1.0
    assert got["raw_before_tracking"]["exact_on_all"] == 1.0
    assert got["blank_display"]["false_reads"] == 0 and got["blank_display"]["said_blank_rate"] == 1.0
    assert got["changes"]["read_rate"] == 1.0


# --- Glyph reader: what real broadcasts showed ----------------------------------------

CLEAN = damage.CLEAN_DAMAGE_LAYOUT
_RNG = np.random.default_rng(11)
SCENERY = [
    cv2.resize(_RNG.integers(0, 256, (24, 43, 3), np.uint8), (1280, 720), interpolation=cv2.INTER_CUBIC)
    for _ in range(8)
]


def stamp_outlined(out, text, box, colour) -> None:
    """Like `stamp`, but with the 3 px dark outline of the real digits, whatever the font."""
    x, y, w, h = box
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 3, 9)
    m = np.zeros((th + 30, tw + 30), np.uint8)
    cv2.putText(m, text, (15, th + 15), cv2.FONT_HERSHEY_DUPLEX, 3, 255, 9, cv2.LINE_AA)
    at = cv2.boundingRect((m > 60).astype(np.uint8))
    m = m[at[1] : at[1] + at[3], at[0] : at[0] + at[2]]
    fill = cv2.copyMakeBorder(cv2.resize(m, (w - 6, h - 6), interpolation=cv2.INTER_AREA), *(3,) * 4, cv2.BORDER_CONSTANT)
    rim = cv2.dilate(fill, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    area = out[y : y + h, x : x + w].astype(np.float64)
    for alpha, ink in ((rim, (12, 12, 12)), (fill, colour)):
        area += (np.array(ink) - area) * (alpha[..., None] / 255.0)
    out[y : y + h, x : x + w] = area.astype(np.uint8)


def draw_clean(left=None, right=None, scene=0, portrait=True, colour=None, glow=False):
    """Digits 33 px apart over scenery, with a contrasty portrait in the hundreds slot."""
    out = np.roll(SCENERY[scene % len(SCENERY)], 97 * scene, axis=1)
    for side, percent in (("left", left), ("right", right)):
        x0, y0 = CLEAN[side][:2]
        if portrait:
            cv2.rectangle(out, (x0 - 30, y0 - 20), (x0 + 24, y0 + 60), (40, 60, 200), -1)
            cv2.circle(out, (x0 + 10, y0 + 22), 13, (190, 220, 250), -1)
            cv2.line(out, (x0 + 4, y0), (x0 + 26, y0 + 47), (15, 15, 15), 4)
        if percent is None:
            continue
        whole, tenth = f"{percent:.1f}".split(".")
        for char, slot in zip(reversed(whole), reversed(damage.SLOTS)):
            x, y, w, h = CLEAN["cells"][slot]
            if glow:  # just hit: a blurred light blob without any outline, scattered
                centre = (x0 + x + w // 2 + 8, y0 + y + h // 2 + 9)
                cv2.ellipse(out, centre, (15, 20), 0, 0, 360, (215, 210, 250), -1)
            else:
                narrow = 7 if char == "1" else 0
                box = (x0 + x + 1 + narrow, y0 + y + 1, w - 2 - 2 * narrow, h - 2)
                stamp_outlined(out, char, box, colour or colour_of(percent))
        if not glow:
            cv2.circle(out, (x0 + 97, y0 + 41), 3, colour or colour_of(percent), -1)
            stamp_outlined(out, f"{tenth}%", (x0 + 102, y0 + 28, 34, 18), colour or colour_of(percent))
    return out


def clean_crop(picture, side="left"):
    box = damage.side_layout(CLEAN, side)
    return damage.crop_side(picture, FULL.roi_matrix(box, picture.shape), box)


@pytest.fixture(scope="module")
def glyph_reader() -> damage.GlyphDamageReader:
    shown = [n for n in (0, 7, 18, 29, 36, 45, 52, 63, 74, 81, 90, 107, 123, 146, 158) for _ in range(5)]
    crops = [clean_crop(draw_clean(n, scene=i, portrait=n < 100)) for i, n in enumerate(shown)]
    return damage.GlyphDamageReader(*damage.glyph_templates(crops, shown))


def test_clean_layout_uses_the_measured_33_px_pitch():
    cells = CLEAN["cells"]
    assert cells["tens"][0] - cells["hundreds"][0] == cells["ones"][0] - cells["tens"][0] == 33
    for side, ones_ink in (("left", (402, 432)), ("right", (895, 925))):  # docs/HUD-LAYOUTS.md
        start = CLEAN[side][0] + cells["ones"][0]
        assert start < ones_ink[0] and ones_ink[1] < start + cells["ones"][2]


@pytest.mark.parametrize("percent", [0, 6, 14, 58, 99, 100, 129, 187, 206])
def test_portrait_behind_the_hundreds_slot_is_no_digit(glyph_reader, percent):
    for scene in range(len(SCENERY)):
        picture = draw_clean(percent, percent, scene=scene)
        for side in damage.SIDES:
            assert glyph_reader.read(clean_crop(picture, side))["percent"] == percent


def test_moving_scenery_on_an_empty_display_is_blank(glyph_reader):
    for scene in range(len(SCENERY)):
        for portrait in (True, False):
            got = glyph_reader.read(clean_crop(draw_clean(scene=scene, portrait=portrait)))
            assert (got["status"], got["percent"], got["guess"]) == ("blank", None, None)


def test_a_hidden_hundreds_digit_never_shortens_the_number(glyph_reader):
    picture = draw_clean(129, portrait=False)
    x, y = CLEAN["left"][:2]
    picture[y + 30 : y + 48, x : x + 34] = (210, 210, 210)  # a spark over half of the digit
    assert glyph_reader.read(clean_crop(picture))["percent"] in (None, 129)
    halves = [draw_clean(129, portrait=False), draw_clean(29, portrait=False)]
    for share in np.linspace(0, 1, 11):  # and a fade never passes through a sure 29 too early
        mixed = cv2.addWeighted(halves[0], 1 - share, halves[1], share, 0)
        got = glyph_reader.read(clean_crop(mixed))["percent"]
        assert got in (None, 129) or share >= 0.5


def test_hit_glow_is_never_a_confirmed_blank(glyph_reader):
    """Glowing digits have no outline and read as blank for up to 0.25 s; a KO lasts longer."""
    plan = [draw_clean(41, 12, scene=i) for i in range(4)]
    plan += [draw_clean(55, 12, scene=i, glow=True) for i in range(4)]
    plan += [draw_clean(55, 12, scene=i) for i in range(4)]
    plan += [draw_clean(None, 12, scene=i) for i in range(12)]
    rows = side_of(damage.observe_damage(((i, i / 15, p) for i, p in enumerate(plan)), glyph_reader, FULL))
    assert "blank" not in [r.status for r in rows[:12]]
    assert [r.value for r in rows[9:12]] == [55] * 3 and rows[2].value == 41
    ko = next(r for r in rows if r.status == "blank")
    assert ko.meta["since"] == round(12 / 15, 3) and rows[12].meta["raw_status"] == "blank"
    assert all(r.value is None for r in rows[12:])


def test_glyph_model_loads_through_the_common_loader(glyph_reader, tmp_path):
    glyph_reader.save(tmp_path / "m.npz")
    for cls in (damage.DamageReader, damage.GlyphDamageReader):
        again = cls.load(tmp_path / "m.npz")
        assert isinstance(again, damage.GlyphDamageReader) and again.layout == CLEAN
        assert again.read(clean_crop(draw_clean(138)))["percent"] == 138
    with pytest.raises(ValueError, match=r"never shows \[3, 4, 5, 6, 7, 8, 9\]"):
        damage.glyph_templates([clean_crop(draw_clean(120))], [120])
