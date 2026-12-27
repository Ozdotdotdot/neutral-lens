"""Synthetic tests for the versioned HUD layout registry. No game assets needed."""

from __future__ import annotations

import json
from itertools import combinations

import cv2
import numpy as np
import pytest

from smash_vl.geometry import ScreenGeometry
from smash_vl.layouts import LAYOUTS, load_layout, load_timer_layout
from smash_vl.readers import timer

CELLS = ("minutes", "colon", "tens", "ones")
SIDES = ("left", "right")


def inside(box, width, height) -> bool:
    x, y, w, h = box
    return x >= 0 and y >= 0 and w > 0 and h > 0 and x + w <= width and y + h <= height


def overlap(a, b) -> bool:
    return a[0] < b[0] + b[2] and b[0] < a[0] + a[2] and a[1] < b[1] + b[3] and b[1] < a[1] + a[3]


def contains(outer, inner) -> bool:
    return inside((inner[0] - outer[0], inner[1] - outer[1], *inner[2:]), *outer[2:])


@pytest.fixture(scope="module")
def clean() -> dict:
    return load_layout("clean-1v1")


@pytest.mark.parametrize("name", sorted(LAYOUTS))
def test_registered_timer_layouts_are_usable(name):
    layout = load_timer_layout(name)
    assert layout["screen"] == [1280, 720]
    assert inside(layout["roi"], 1280, 720)
    assert set(layout["cells"]) == set(CELLS)
    _, _, w, h = layout["roi"]
    boxes = [layout["cells"][c] for c in CELLS]
    assert all(inside(b, w * layout["scale"], h * layout["scale"]) for b in boxes)
    # The preserved webcam cells for tens and ones share 2 enlarged pixels (1 screen pixel).
    clashes = [(a[0] + a[2] - b[0]) for a, b in combinations(boxes, 2) if overlap(a, b)]
    assert clashes == ([] if layout.get("source_kind") == "clean" else [2])
    assert [b[0] for b in boxes] == sorted(b[0] for b in boxes)
    # The digit cells share one set of templates, so they must be the same size.
    assert len({tuple(layout["cells"][c][2:]) for c in timer.DIGITS}) == 1


def test_versions_and_source_kinds():
    for alias, version, kind in (
        ("clean-1v1", "ssbu_1v1_clean_v1", "clean"),
        ("webcam-timer", "ssbu_timer_webcam_v1", "webcam"),
    ):
        assert LAYOUTS[alias] == LAYOUTS[version]
        assert LAYOUTS[version].stem == version
        for layout in (load_layout(alias), load_timer_layout(alias)):
            assert (layout["version"], layout["source_kind"]) == (version, kind)


def test_webcam_layout_keeps_the_original_coordinates():
    original = json.loads(timer.DEFAULT_LAYOUT_PATH.read_text(encoding="utf-8"))
    webcam = load_timer_layout("webcam-timer")
    assert {k: webcam[k] for k in original} == original
    assert set(webcam) - set(original) == {"version", "source_kind"}
    assert load_timer_layout("ssbu_timer") == original == timer.load_layout()


def test_timer_section_is_unwrapped_without_other_sections(clean):
    got = load_timer_layout("clean-1v1")
    assert got == {
        "version": clean["version"],
        "source_kind": "clean",
        "screen": [1280, 720],
        **clean["timer"],
    }


def test_clean_boxes_stay_on_screen_and_apart(clean):
    damage, stocks = clean["damage"], clean["stocks"]
    boxes = {"timer": clean["timer"]["roi"]}
    for side in SIDES:
        boxes[f"damage {side}"] = damage[side]
        boxes[f"percent {side}"] = damage["percent_anchor"][side]
        x, y = stocks[side]
        w, h = stocks["icon_size"]
        boxes[f"stocks {side}"] = [x, y, stocks["pitch"] * (stocks["max_stocks"] - 1) + w, h]
        assert contains(damage[side], damage["decimal_point"][side])
        assert damage["percent_anchor"][side][0] > damage[side][0] + damage[side][2]
    for name in ("splash", "game_banner"):
        boxes[name] = clean[name]["roi"]
    for name, box in boxes.items():
        assert inside(box, 1280, 720), name
    boxes.pop("game_banner")  # shares the middle of the screen with the splash
    for (a, box_a), (b, box_b) in combinations(boxes.items(), 2):
        assert not overlap(box_a, box_b), (a, b)
    assert stocks["pitch"] >= stocks["icon_size"][0]
    assert stocks["max_stocks"] == 5


def test_splash_dash_is_centred_and_game_set_fits(clean):
    x, _, w, _ = clean["splash"]["dash"]
    assert x + w / 2 == 640
    assert contains(clean["splash"]["roi"], clean["splash"]["dash"])
    assert inside(clean["game_banner"]["roi_game_set"], 1280, 720)


def test_load_from_path_and_errors(tmp_path):
    path = tmp_path / "custom.json"
    path.write_text(json.dumps(load_layout("clean-1v1")), encoding="utf-8")
    assert load_timer_layout(path) == load_timer_layout(str(path)) == load_timer_layout("clean-1v1")
    path.write_text(json.dumps({"screen": [1280, 720], "damage": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="no usable timer"):
        load_timer_layout(path)
    with pytest.raises(ValueError, match="unknown layout"):
        load_layout("no-such-layout")


def draw_clean_timer(seconds: int, back=(120, 90, 60)) -> np.ndarray:
    """Draw outlined characters where clean broadcasts show them (ink about y 34..65)."""
    out = np.full((720, 1280, 3), back, np.uint8)
    for x, y, text in (
        (1108, 63, seconds // 60),
        (1134, 60, ":"),
        (1149, 63, seconds % 60 // 10),
        (1175, 63, seconds % 10),
    ):
        for colour, thick in (((20, 20, 20), 7), ((250, 250, 250), 3)):
            cv2.putText(out, str(text), (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1.1, colour, thick, cv2.LINE_AA)
    return out


@pytest.mark.parametrize("size", [(1280, 720), (1920, 1080)])
def test_timer_reader_accepts_the_clean_layout(size):
    layout = load_timer_layout("clean-1v1")

    def roi(seconds, **kwargs):
        picture = cv2.resize(draw_clean_timer(seconds, **kwargs), size)
        return timer.region(picture, ScreenGeometry.full().roi_matrix(layout, picture.shape), layout)

    shown = [83, 125, 194, 260, 307, 359, 478, 536]
    reader = timer.TimerReader(*timer.examples([roi(s) for s in shown], shown, layout), layout, 0.6, 0.02, 0.6)
    for seconds in (0, 59, 312, 414, 599):
        assert reader.read(roi(seconds, back=(200, 60, 90)))["seconds"] == seconds
