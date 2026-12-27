"""Synthetic tests for tournament-overlay HUD localization.

The HUD, stages, facecams and scoreboards are drawn here from simple shapes: no game
assets. The `%` and timer are drawn independently of the templates in `localize.py`.
"""

from __future__ import annotations

import ast
import functools
import pathlib
import subprocess
import sys

import cv2
import numpy as np
import pytest

from smash_vl.geometry import ScreenGeometry
from smash_vl.layouts import load_layout
from smash_vl.readers import localize
from smash_vl.readers.localize import LocalizationResult, localize_frames, localize_video

FONT = cv2.FONT_HERSHEY_DUPLEX
COLOURS = [(255, 255, 255), (60, 190, 250), (30, 90, 250), (30, 30, 200)]  # BGR, by damage
UP = 2  # the game picture is drawn at 2560x1440 and shrunk

# ------------------------------------------------------------------------- drawing


def _outlined(draw, image: np.ndarray, colour: tuple, thick: int, outline: int) -> None:
    draw(image, (12, 12, 12), thick + 2 * outline)
    draw(image, colour, thick)


def draw_percent(image: np.ndarray, x: float, y: float, colour: tuple) -> None:
    """A slanted percent sign whose 13x12 ink starts at canonical `(x, y)`."""

    def p(dx: float, dy: float) -> tuple[int, int]:
        return round((x + dx) * UP), round((y + dy) * UP)

    def shape(img, col, thick):
        cv2.ellipse(img, p(3.4, 3.3), (4, 5), 12, 0, 360, col, thick, cv2.LINE_AA)
        cv2.ellipse(img, p(9.6, 8.9), (4, 5), 12, 0, 360, col, thick, cv2.LINE_AA)
        cv2.line(img, p(2.4, 11.4), p(10.6, 0.8), col, thick, cv2.LINE_AA)

    _outlined(shape, image, colour, 3, 5)


def draw_text(image: np.ndarray, text: str, x: float, y: float, size: float, colour: tuple) -> None:
    at = (round(x * UP), round(y * UP))
    _outlined(lambda i, c, t: cv2.putText(i, text, at, FONT, size * UP, c, t, cv2.LINE_AA), image, colour, 7, 5)


def game_picture(k: int, percents: tuple[float, ...] = (450.5, 943.8), timer: bool = True) -> np.ndarray:
    """One canonical 1280x720 match picture; `k` changes stage, damage and clock."""
    rng = np.random.default_rng(100 + k)
    image = cv2.resize(rng.integers(30, 200, (9, 16, 3), np.uint8), (1280 * UP, 720 * UP), interpolation=cv2.INTER_CUBIC)
    for _ in range(12):
        a, b = rng.integers(0, 1280 * UP, 2), rng.integers(0, 720 * UP, 2)
        cv2.line(image, (int(a[0]), int(b[0])), (int(a[1]), int(b[1])), rng.integers(0, 255, 3).tolist(), 6)
    for n, x in enumerate(percents):
        damage = int(rng.integers(0, 160))
        colour = COLOURS[min(damage // 40, 3)]
        draw_text(image, str(damage % 100), x - 82, 656, 1.35, colour)
        draw_text(image, str(k % 10), x - 15, 657, 0.45, colour)
        draw_percent(image, x, 646, colour)
    if timer:
        white = (255, 255, 255)
        draw_text(image, str(6 - k // 10), 1108, 64, 1.3, white)
        draw_text(image, f"{(59 - 3 * k) % 60:02d}", 1149, 64, 1.1, white)
        for grow, colour in ((5, (12, 12, 12)), (0, white)):
            for top in (44, 56):
                a = (1137 * UP - grow, top * UP - grow)
                cv2.rectangle(image, a, (1143 * UP + grow - 1, (top + 6) * UP + grow - 1), colour, -1)
    return cv2.resize(image, (1280, 720), interpolation=cv2.INTER_AREA)


@functools.lru_cache(maxsize=None)
def match(count: int = 10) -> tuple[np.ndarray, ...]:
    return tuple(game_picture(k) for k in range(count))


def facecam(width: int, height: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    cam = np.full((height, width, 3), rng.integers(40, 120, 3).tolist(), np.uint8)
    cv2.ellipse(cam, (width // 2, height), (width // 3, height // 2), 0, 180, 360, (90, 60, 50), -1)
    cv2.circle(cam, (width // 2, height // 3), height // 6, (120, 160, 210), -1)
    return cam


def overlay(game: np.ndarray, frame_size: tuple[int, int], box: tuple[int, int, int, int], k: int = 0) -> np.ndarray:
    """A stream frame: sidebar facecams, a scoreboard with `%` text, and the game in `box`."""
    width, height = frame_size
    x, y, w, h = box
    frame = np.full((height, width, 3), (70, 30, 45), np.uint8)
    for n in range(0, width, 40):
        cv2.line(frame, (n, 0), (n - 200, height), (95, 45, 60), 6)
    side = width - (x + w)
    if side > 80:
        for n in range(2):
            top = 60 + n * (height // 3)
            cam = facecam(side - 24, height // 4, 5 * n + k % 3)
            frame[top : top + cam.shape[0], x + w + 12 : x + w + 12 + cam.shape[1]] = cam
    cv2.rectangle(frame, (0, height - 50), (width, height), (240, 240, 240), -1)
    cv2.putText(frame, "PLAYER A 2  50% OFF : 20% OFF  1 PLAYER B", (30, height - 15), FONT, 0.8, (20, 20, 160), 2)
    frame[y : y + h, x : x + w] = cv2.resize(game, (w, h), interpolation=cv2.INTER_AREA)
    return frame


def worst_edge(result: LocalizationResult, box: tuple[int, int, int, int]) -> float:
    corners = result.geometry.resolve_corners((720, 1280))
    x, y, w, h = box
    want = np.float32([[x, y], [x + w, y], [x, y + h], [x + w, y + h]])
    return float(np.abs(corners - want).max())


# ---------------------------------------------------------------------- full frame


@pytest.mark.parametrize("size", [(1280, 720), (1920, 1080)])
def test_full_frame(size):
    result = localize_frames(cv2.resize(f, size, interpolation=cv2.INTER_CUBIC) for f in match())
    assert result.mode == "full", result.why
    assert result.geometry.mode == "full"
    assert result.crop_box == (0, 0, *size)
    assert result.scale == 1.0
    assert result.frames_sampled == 10
    assert result.frames_agreed >= 6
    assert result.confidence > 0.5
    assert result.model_version == "hud-localize-v1"
    assert result.meta["searched"] is False  # the slow search was not needed


def test_full_frame_survives_cutaways_to_the_players():
    cuts = [facecam(1280, 720, s) for s in range(6)]
    result = localize_frames([*match()[:7], *cuts])
    assert result.mode == "full", result.why
    assert result.frames_agreed <= 7


# ------------------------------------------------------------------------- overlays


@pytest.mark.parametrize(
    ("size", "box"),
    [
        ((1280, 720), (24, 40, 832, 468)),  # scale 0.65
        ((1280, 720), (0, 60, 998, 561)),  # scale 0.78, touching the left edge
        ((1280, 720), (150, 8, 1088, 612)),  # scale 0.85
        ((1920, 1080), (60, 90, 1498, 843)),  # scale 0.78 at 1080p
    ],
)
def test_shrunk_overlay(size, box):
    result = localize_frames(overlay(f, size, box, k) for k, f in enumerate(match()))
    assert result.mode == "crop", result.why
    assert result.geometry.mode == "crop"
    assert worst_edge(result, box) <= 3.0
    assert np.abs(np.subtract(result.crop_box, box)).max() <= 4
    assert result.scale == pytest.approx(box[2] / size[0], abs=0.004)
    assert result.frames_agreed >= 6


def test_almost_full_frame_is_a_crop_not_full():
    box = (26, 14, 1228, 691)
    result = localize_frames(overlay(f, (1280, 720), box, k) for k, f in enumerate(match()))
    assert result.mode == "crop", result.why
    assert worst_edge(result, box) <= 3.0


# --------------------------------------------------------------- stretched pictures


def stretched(k: int, stretch: float, scale: float = 1.0, x: float = 0.0, y: float = 0.0) -> np.ndarray:
    """Match picture `k` in a 1280x720 stream, `stretch` times wider than 16:9."""
    a = scale * stretch
    move = np.float32([[a, 0, x + a / 2 - 0.5], [0, scale, y + scale / 2 - 0.5]])
    flags = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    return cv2.warpAffine(match()[k], move, (1280, 720), flags=flags, borderValue=(70, 30, 45))


@functools.lru_cache(maxsize=None)
def drawn_box() -> tuple[float, ...]:
    """The box of the unstretched drawing: its marks are not exactly where real ones are."""
    return tuple(localize_frames(match()).meta["box"])


@pytest.mark.parametrize(
    ("stretch", "scale", "x", "y"),
    [
        (1.01, 1.0, 0, 0),  # a real broadcast: 1292.8 x 720, its right edge cut off
        (0.985, 1.0, 0, 0),  # here the 16:9 search mistakes one colon dot for the other
        (1.008, 1.0, 0, 0),
        (1.02, 1.0, -12.8, 0),  # both sides cut off
        (1.012, 0.7, 30, 50),  # shrunk inside an overlay as well
        (0.985, 0.8, 100, 20),
    ],
)
def test_slightly_stretched_picture(stretch, scale, x, y):
    result = localize_frames(stretched(k, stretch, scale, x, y) for k in range(10))
    assert result.mode == "crop", result.why
    assert result.meta["stretch"] == pytest.approx(stretch, abs=0.0015)
    assert result.scale == pytest.approx(scale, abs=0.002)
    bx, by, bw, bh = drawn_box()
    a = scale * stretch
    want = (x + a * bx, y + scale * by, a * bw, scale * bh)
    assert worst_edge(result, want) < 1.0
    assert np.abs(np.subtract(result.crop_box, want)).max() <= 1.5  # the same, rounded


@pytest.mark.parametrize("stretch", [0.955, 0.965, 1.04, 1.06])
def test_more_stretch_than_allowed_is_unknown(stretch):
    assert_unknown(localize_frames(stretched(k, stretch) for k in range(8)))


def test_unstretched_pictures_keep_a_16_by_9_box():
    for frames in (match(), [overlay(f, (1280, 720), (24, 40, 832, 468), k) for k, f in enumerate(match())]):
        result = localize_frames(frames)
        assert result.meta["stretch"] == 1.0 and "searched_stretched" not in result.meta


@pytest.mark.parametrize("stretch", [0.985, 1.01, 1.02])
def test_stretched_four_player_menu_and_split_screen_are_unknown(stretch):
    def widen(frame: np.ndarray) -> np.ndarray:
        return cv2.warpAffine(frame, np.float32([[stretch, 0, 0], [0, 1, 0]]), (1280, 720))

    def split(k: int) -> np.ndarray:
        frame = np.full((720, 1280, 3), 50, np.uint8)
        for n in range(2):
            half = cv2.resize(match()[(k + 5 * n) % 10], (round(620 * stretch), 349), interpolation=cv2.INTER_AREA)
            frame[180:529, 640 * n : 640 * n + 635] = half[:, :635] if half.shape[1] >= 635 else np.pad(
                half, ((0, 0), (0, 635 - half.shape[1]), (0, 0))
            )
        return frame

    for spacing in (244, 250, 256):
        four = [450.5 + (n - 1.5) * spacing + 246.6 for n in range(4)]
        assert_unknown(localize_frames(widen(game_picture(k, four)) for k in range(4)))
    menu = np.full((720, 1280, 3), 60, np.uint8)
    assert_unknown(localize_frames(widen(overlay(menu, (1280, 720), (24, 40, 832, 468), k)) for k in range(4)))
    result = localize_frames(split(k) for k in range(6))
    assert_unknown(result)
    assert len(result.meta["candidates"]) == 2


# -------------------------------------------------------------------------- unknown


def assert_unknown(result: LocalizationResult) -> None:
    assert result.mode == "unknown", (result.why, result.meta)
    assert result.geometry is None
    assert result.crop_box is None
    assert result.scale is None
    assert result.confidence == 0.0
    assert result.why


def test_no_frames():
    result = localize_frames([])
    assert_unknown(result)
    assert result.frames_sampled == 0


@pytest.mark.parametrize("level", [0, 128, 255])
def test_blank_frames(level):
    assert_unknown(localize_frames([np.full((720, 1280, 3), level, np.uint8)] * 8))


def test_noise_and_facecams():
    rng = np.random.default_rng(3)
    assert_unknown(localize_frames(rng.integers(0, 255, (720, 1280, 3), np.uint8) for _ in range(5)))
    assert_unknown(localize_frames(facecam(1280, 720, s) for s in range(8)))


def test_overlay_text_without_a_game():
    empty = np.full((720, 1280, 3), 60, np.uint8)
    assert_unknown(localize_frames(overlay(empty, (1280, 720), (24, 40, 832, 468), k) for k in range(8)))


def test_four_player_hud():
    percents = (324.0, 580.0, 836.0, 1092.0)
    assert_unknown(localize_frames(game_picture(k, percents) for k in range(6)))


def test_two_percent_signs_without_a_timer():
    assert_unknown(localize_frames(game_picture(k, timer=False) for k in range(6)))


def test_too_few_agreeing_frames():
    result = localize_frames([*match()[:2], *(facecam(1280, 720, s) for s in range(8))])
    assert_unknown(result)


def test_two_games_on_screen_are_a_conflict():
    def split(k: int) -> np.ndarray:
        frame = overlay(match()[k], (1280, 720), (10, 100, 624, 351))
        frame[100:451, 646:1270] = cv2.resize(match()[(k + 5) % 10], (624, 351), interpolation=cv2.INTER_AREA)
        return frame

    result = localize_frames(split(k) for k in range(8))
    assert_unknown(result)
    assert len(result.meta["candidates"]) == 2


def test_layout_change_is_a_conflict():
    small = [overlay(f, (1280, 720), (24, 40, 832, 468), k) for k, f in enumerate(match()[5:])]
    result = localize_frames([*match()[:5], *small])
    assert_unknown(result)
    assert "two different game boxes" in result.why


# ---------------------------------------------------------------------- input, video


def test_bad_input():
    with pytest.raises(ValueError, match="BGR"):
        localize_frames([np.zeros((720, 1280), np.uint8)])
    with pytest.raises(ValueError, match="differ in size"):
        localize_frames([match()[0], np.zeros((1080, 1920, 3), np.uint8)])
    with pytest.raises(ValueError, match="min_scale"):
        localize_frames([], min_scale=0)


def test_localize_video(tmp_path):
    path = tmp_path / "clip.avi"
    box = (24, 40, 832, 468)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (1280, 720))
    assert writer.isOpened()
    for k, f in enumerate(match()):
        for _ in range(3):
            writer.write(overlay(f, (1280, 720), box, k))
    writer.release()
    result = localize_video(path, samples=10)
    assert result.mode == "crop", result.why
    assert result.frames_sampled == 10
    assert worst_edge(result, box) <= 3.0
    with pytest.raises(FileNotFoundError):
        localize_video(tmp_path / "missing.mp4")


# ----------------------------------------------------------------- layout, separation


def test_anchors_match_the_verified_layout():
    layout = load_layout("clean-1v1")
    percent = layout["damage"]["percent_anchor"]
    timer = layout["timer"]
    cx, cy, cw, ch = (v / timer["scale"] for v in timer["cells"]["colon"])
    colon = [timer["roi"][0] + cx, timer["roi"][1] + cy, cw, ch]
    for anchor, (x, y, w, h) in zip(localize.ANCHORS, (percent["left"], percent["right"], colon)):
        assert np.abs(anchor - (x + w / 2, y + h / 2)).max() <= 1.0
    assert localize.SEPARATION == pytest.approx(494, abs=1.0)


def test_geometry_is_usable_by_the_readers():
    box = (24, 40, 832, 468)
    result = localize_frames(overlay(f, (1280, 720), box, k) for k, f in enumerate(match()))
    layout = load_layout("clean-1v1")
    roi = {"screen": layout["screen"], "roi": layout["timer"]["roi"], "scale": 1}
    got = result.geometry.roi_matrix(roi, (720, 1280, 3))
    want = ScreenGeometry.from_crop(",".join(map(str, box))).roi_matrix(roi)
    point = np.array([700.0, 80.0, 1.0])
    a, b = got @ point, want @ point
    assert np.abs(a[:2] / a[2] - b[:2] / b[2]).max() < 4.0


def test_no_telemetry_imports():
    """The localizer must stay blind to truth data, directly and through its imports."""
    source = pathlib.Path(localize.__file__).read_text(encoding="utf-8")
    names = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            names.add(node.module or "")
            names.update(f"{node.module}.{alias.name}" for alias in node.names)
    banned = {"eval", "truth", "card", "fight"}
    assert not [n for n in names if banned & set(n.split("."))]
    code = (
        "import sys; import smash_vl.readers.localize; "
        "bad = [m for m in sys.modules if m.startswith('smash_vl') and "
        "set(m.split('.')) & {'eval', 'truth', 'card', 'fight'}]; assert not bad, bad"
    )
    subprocess.run([sys.executable, "-c", code], check=True, env={"PYTHONPATH": ":".join(sys.path)})
