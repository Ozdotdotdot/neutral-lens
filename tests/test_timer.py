"""Synthetic OpenCV tests for dual-source geometry, causal timer reading, and CLI.

Zero game assets or private footage are needed or stored in Git.
"""

from __future__ import annotations

import pathlib

import cv2
import numpy as np
import pytest

from smash_vl import cli
from smash_vl.eval.metrics import report_timer
from smash_vl.eval.truth import TimerTruth, about_offset, fit_offset
from smash_vl.geometry import ScreenGeometry, load_corners, parse_crop
from smash_vl.readers import timer
from smash_vl.schema import Observation, read_jsonl

LAYOUT = timer.load_layout()
CORNERS = np.float32([[225, 315], [792, -3], [127, 692], [851, 495]])
GEOM_CAM = ScreenGeometry.from_corners(CORNERS)


def draw_screen(seconds: int | None, back=(120, 90, 60), noise: float = 0, seed: int = 0) -> np.ndarray:
    """Draw a synthetic 1280x720 game frame with a timer at the layout coordinates."""
    x0, y0, _, _ = LAYOUT["roi"]
    s = LAYOUT["scale"]
    out = np.full((720, 1280, 3), back, np.uint8)
    if seconds is not None:
        for cell, text in zip(
            ("minutes", "colon", "tens", "ones"),
            (seconds // 60, ":", seconds % 60 // 10, seconds % 10),
        ):
            x, y, _, h = LAYOUT["cells"][cell]
            at = (x0 + x // s + 3, y0 + (y + h) // s - 5)
            for colour, thick in (((20, 20, 20), 7), ((250, 250, 250), 3)):
                cv2.putText(out, str(text), at, cv2.FONT_HERSHEY_SIMPLEX, 1.05, colour, thick, cv2.LINE_AA)
    if noise:
        out = np.clip(out + np.random.default_rng(seed).normal(0, noise, out.shape), 0, 255).astype(np.uint8)
    return out


def simulate_camera(picture: np.ndarray) -> np.ndarray:
    """Warp a canonical 1280x720 screen into an oblique webcam view."""
    m = cv2.getPerspectiveTransform(np.float32([[0, 0], [1280, 0], [0, 720], [1280, 720]]), CORNERS)
    return cv2.warpPerspective(picture, m, (1280, 720), flags=cv2.INTER_AREA)


def simulate_overlay_stream(picture: np.ndarray, box=(160, 40, 1600, 900)) -> np.ndarray:
    """Embed a 1280x720 game frame inside a 1920x1080 tournament overlay canvas."""
    x, y, w, h = box
    canvas = np.full((1080, 1920, 3), (30, 25, 45), np.uint8)
    canvas[y : y + h, x : x + w] = cv2.resize(picture, (w, h), interpolation=cv2.INTER_LINEAR)
    return canvas


MATRIX_CAM = GEOM_CAM.roi_matrix(LAYOUT)


def cam_region(*args, **kwargs) -> np.ndarray:
    return timer.region(simulate_camera(draw_screen(*args, **kwargs)), MATRIX_CAM, LAYOUT)


@pytest.fixture(scope="module")
def cam_reader() -> timer.TimerReader:
    shown = [83, 125, 194, 260, 307, 359, 478, 536]
    return timer.TimerReader(*timer.examples([cam_region(s) for s in shown], shown, LAYOUT), LAYOUT, 0.6, 0.02, 0.6)


def test_reads_other_times_on_other_backgrounds(cam_reader):
    for i, s in enumerate((0, 7, 59, 60, 312, 414, 599)):
        assert cam_reader.read(cam_region(s, back=(200, 40 * i % 256, 90), noise=4, seed=i))["seconds"] == s


def test_says_nothing_without_a_timer(cam_reader):
    for pic in (cam_region(None), cam_region(None, noise=25)):
        got = cam_reader.read(pic)
        assert got["seconds"] is None and got["guess"] is None


def test_weak_reading_is_not_called_sure(cam_reader):
    strict = timer.TimerReader(cam_reader.digits, cam_reader.names, cam_reader.colons, LAYOUT, 0.6, 2.0, 0.6)
    got = strict.read(cam_region(414))
    assert got["seconds"] is None and got["guess"] == 414


def test_reader_requires_every_digit():
    with pytest.raises(ValueError, match="never shows"):
        timer.TimerReader(*timer.examples([cam_region(123)], [123], LAYOUT), LAYOUT)


def test_model_file_round_trip(cam_reader, tmp_path):
    model_path = tmp_path / "m.npz"
    cam_reader.save(model_path)
    loaded = timer.TimerReader.load(model_path)
    a, b = cam_reader.read(cam_region(245)), loaded.read(cam_region(245))
    assert a["seconds"] == b["seconds"] == 245 and abs(a["score"] - b["score"]) < 0.01
    assert loaded.model_version == timer.MODEL_VERSION


def test_corners_and_crop_parsers(tmp_path):
    cpath = tmp_path / "c.txt"
    cpath.write_text("x0=225:y0=315:x1=792:y1=-3:x2=127:y2=692:x3=851:y3=495\n")
    assert (load_corners(cpath) == CORNERS).all()
    crop = parse_crop("160,40,1600,900")
    assert crop.tolist() == [[160.0, 40.0], [1760.0, 40.0], [160.0, 940.0], [1760.0, 940.0]]


def test_dual_source_full_and_crop_overlay_modes():
    """Verify the same reader design works on clean 16:9 direct capture AND tournament overlay crops."""
    shown = [83, 125, 194, 260, 307, 359, 478, 536]
    geom_full = ScreenGeometry.full()
    m_full = geom_full.roi_matrix(LAYOUT, (720, 1280, 3))
    clean_reader = timer.TimerReader(
        *timer.examples([timer.region(draw_screen(s), m_full, LAYOUT) for s in shown], shown, LAYOUT),
        LAYOUT,
        0.6,
        0.02,
        0.6,
    )

    # 1. Clean 1080p direct capture (full mode auto-scales to canonical 1280x720)
    frames_1080p = [
        (i, i * 0.2, cv2.resize(draw_screen(300 - (i // 5), back=(120 + i, 90, 60)), (1920, 1080)))
        for i in range(6)
    ]
    obs_full = list(timer.observe_timer(frames_1080p, clean_reader, ScreenGeometry.full()))
    assert obs_full[-1].value == 299
    assert obs_full[-1].status == "ok"
    assert obs_full[-1].field == "timer" and obs_full[-1].screen_side == "global"

    # 2. Tournament overlay 1080p stream with gameplay inside (160, 40, 1600, 900)
    geom_crop = ScreenGeometry.from_crop("160,40,1600,900")
    frames_overlay = [
        (i, i * 0.2, simulate_overlay_stream(draw_screen(240 - (i // 5), back=(120 + i, 90, 60))))
        for i in range(6)
    ]
    obs_crop = list(timer.observe_timer(frames_overlay, clean_reader, geom_crop))
    assert obs_crop[-1].value == 239
    assert obs_crop[-1].status == "ok"


def _run_tracker(values, dt=0.1, **kwargs):
    t = timer.TimerTracker(**kwargs)
    return [t.push(i * dt, *(v if isinstance(v, tuple) else (v,)))[0] for i, v in enumerate(values)]


def test_tracker_drops_single_wrong_reading_and_backward_clock():
    assert _run_tracker([100] * 5 + [180, 100, 101, 99]) == [None, None] + [100] * 3 + [None, 100, None, 99]


def test_tracker_allows_pause_and_new_match():
    assert _run_tracker([100] * 50)[-1] == 100
    assert _run_tracker([100] * 4 + [None] + [420] * 4) == [None, None, 100, 100, None, None, None, 420, 420]


def test_tracker_requires_distinct_pictures_not_duplicate_container_frames():
    trk = timer.TimerTracker(need=3)
    # 5 duplicate container frames of picture_id=0 must NOT confirm a track!
    out = [trk.push(i * 0.04, 100, picture_id=0)[0] for i in range(5)]
    assert out == [None, None, None, None, None]
    # Two more distinct pictures confirm the track.
    assert trk.push(0.24, 100, picture_id=1)[0] is None
    assert trk.push(0.36, 100, picture_id=2)[0] == 100


def test_observe_timer_flags_duplicate_frames(cam_reader):
    pic = simulate_camera(draw_screen(100))
    frames = [(i, i * 0.04, pic.copy()) for i in range(4)]
    obs = list(timer.observe_timer(frames, cam_reader, GEOM_CAM))
    assert [o.picture_id for o in obs] == [0, 0, 0, 0]
    assert [o.meta["duplicate_frame"] for o in obs] == [False, True, True, True]
    assert all(o.value is None for o in obs)


def test_weak_readings_only_accepted_within_clock_window():
    sure = [100] * 4 + [99] * 2
    assert _run_tracker(sure + [(None, 99), (None, 98), (None, 89)])[-3:] == [99, None, None]
    assert _run_tracker([(None, 99)] * 9) == [None] * 9
    trk = timer.TimerTracker(memory=1.0)
    for i in range(3):
        trk.push(i * 0.1, 100)
    assert trk.push(5.0, None, 95)[0] is None


def test_strict_causality_and_schema_round_trip(cam_reader):
    shown = [100, 100, 100, 99, None, 98, 300, 98, 97, 97]
    frames = [(i, i * 0.5, simulate_camera(draw_screen(s))) for i, s in enumerate(shown)]
    whole = [o.to_dict() for o in timer.observe_timer(iter(frames), cam_reader, GEOM_CAM)]
    for n in range(1, len(frames)):
        prefix = [o.to_dict() for o in timer.observe_timer(iter(frames[:n]), cam_reader, GEOM_CAM)]
        assert prefix == whole[:n]
    assert whole[0]["seen_since"] is None and whole[3]["seen_since"] == 1.0
    assert whole[4]["value"] is None and whole[4]["status"] == "unknown"
    assert Observation.from_dict(whole[3]).to_dict() == whole[3]


def test_readers_never_import_telemetry_or_eval():
    readers_dir = pathlib.Path(timer.__file__).resolve().parent
    for py_file in readers_dir.glob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        assert "smash_vl.eval" not in text
        assert "import truth" not in text
        assert "import card" not in text
        assert "import fight" not in text


def test_end_to_end_cli_on_synthetic_video(tmp_path):
    path, start = tmp_path / "v.avi", 599 * 60 + 59
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 5, (1280, 720))
    if not writer.isOpened():
        pytest.skip("OpenCV cannot write MJPEG in this environment")
    grain = np.random.default_rng(0).integers(0, 12, (720, 1280, 3), np.uint8)
    for i in range(165):
        writer.write(cv2.add(simulate_camera(draw_screen((start - i * 12) // 60)), np.roll(grain, 37 * i, 1)))
    writer.release()

    csv_path = tmp_path / "truth.csv"
    corners_path = tmp_path / "corners.txt"
    model_path = tmp_path / "model.npz"
    rows_path = tmp_path / "obs.jsonl"

    csv_path.write_text(
        "console_s,time_left\n" + "".join(f"{i / 60:.6f},{start - i}\n" for i in range(1980)),
        encoding="utf-8",
    )
    corners_path.write_text(
        ":".join(f"x{i}={x}:y{i}={y}" for i, (x, y) in enumerate(CORNERS.tolist())),
        encoding="utf-8",
    )

    cli.main(["calibrate-timer", str(model_path), "--corners", str(corners_path), "--slice", str(path), str(csv_path), "0", "9:59", "24"])
    cli.main(["read-timer", str(path), str(model_path), str(rows_path), "--corners", str(corners_path)])

    got = report_timer(read_jsonl(rows_path), TimerTruth(csv_path), 0.0, 25.0, 33.0)["timer"]
    assert got["wrong"] == 0 and got["coverage"] > 0.9
