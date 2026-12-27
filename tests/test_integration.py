"""End-to-end integration tests bridging versioned layouts, damage, stocks, KO detection, and CLI."""

from __future__ import annotations

import json
import weakref

import cv2
import numpy as np
import pytest

from smash_vl import cli
from smash_vl.eval import tournament_bench
from smash_vl.eval.metrics import match_stock_losses
from smash_vl.geometry import ScreenGeometry
from smash_vl.layouts import load_stock_layout, load_timer_layout
from smash_vl.readers import damage, stock_loss, stocks, timer
from smash_vl.schema import Observation, read_jsonl, write_jsonl


def _draw_icon(img: np.ndarray, x: int, y: int, w: int, h: int, shape: str) -> None:
    cx, cy = x + w // 2, y + h // 2
    cv2.rectangle(img, (x, y), (x + w - 1, y + h - 1), (25, 25, 30), -1)
    if shape == "circle":
        cv2.circle(img, (cx, cy), min(w, h) // 2 - 2, (230, 190, 60), -1)
        cv2.circle(img, (cx, cy), 3, (40, 20, 10), -1)
    else:
        pts = np.array([[cx, y + 2], [x + w - 2, cy], [cx, y + h - 2], [x + 2, cy]], np.int32)
        cv2.fillPoly(img, [pts], (90, 210, 240))
        cv2.line(img, (x + 3, cy), (x + w - 4, cy), (20, 20, 20), 2)


def _draw_damage_side(img: np.ndarray, layout: dict, side: str, pct: int | None) -> None:
    if pct is None:
        return
    bx, by, _, _ = layout[side]
    s = layout["scale"]
    hundreds, tens, ones = damage.split_percent(pct)
    colour = (245, 245, 245) if pct < 60 else ((90, 200, 250) if pct < 110 else (60, 70, 240))
    for slot, digit in zip(damage.SLOTS, (hundreds, tens, ones)):
        if digit is None:
            continue
        cx, cy, _, ch = layout["cells"][slot]
        at = (bx + cx // s + 3, by + (cy + ch) // s - 6)
        for col, thick in (((15, 15, 15), 6), (colour, 3)):
            cv2.putText(img, str(digit), at, cv2.FONT_HERSHEY_SIMPLEX, 1.15, col, thick, cv2.LINE_AA)


def _draw_match_frame(
    idx: int,
    stock_layout: dict,
    dmg_layout: dict,
    left_stocks: int,
    right_stocks: int,
    left_dmg: int | None,
    right_dmg: int | None,
) -> np.ndarray:
    img = np.full((720, 1280, 3), (75 + (idx % 7) * 2, 85, 95), np.uint8)
    w, h = stock_layout["icon"]
    pitch = float(stock_layout["pitch"])
    for side, count, shape in (("left", left_stocks, "circle"), ("right", right_stocks, "diamond")):
        x0, y0 = stock_layout[side]
        for k in range(count):
            _draw_icon(img, int(round(x0 + k * pitch)), int(y0), w, h, shape)
    _draw_damage_side(img, dmg_layout, "left", left_dmg)
    _draw_damage_side(img, dmg_layout, "right", right_dmg)
    return img


def test_clean_1v1_layout_bridges_timer_and_float_pitch_stocks():
    t_layout = load_timer_layout("clean-1v1")
    assert t_layout["screen"] == [1280, 720]
    assert t_layout["roi"] == [1090, 20, 130, 60]

    s_layout = load_stock_layout("clean-1v1")
    assert s_layout["pitch"] == 17.333
    assert s_layout["icon"] == [16, 17]

    geom = ScreenGeometry.full()
    reader = stocks.StockReader(geom, layout=s_layout)
    last = None
    for i in range(10):
        frame = _draw_match_frame(i, s_layout, damage.DEFAULT_DAMAGE_LAYOUT, 3, 2, 0, 0)
        last = reader.push(i, i * 0.2, frame)
    assert last is not None
    assert {o.screen_side: o.value for o in last} == {"left": 3, "right": 2}


def test_damage_and_stocks_fuse_end_to_end_via_cli(tmp_path):
    """Calibrate DamageReader, stream synthetic match with a 0% SD + high-% KO, fuse via CLI detect-kos & eval-kos."""
    s_layout = load_stock_layout("clean-1v1")
    d_layout = damage.DEFAULT_DAMAGE_LAYOUT
    geom = ScreenGeometry.full()

    # Build a synthetic DamageReader calibrated across all digits 0-9 + blank
    cal_crops, cal_labels = [], []
    side_l = damage.side_layout(d_layout, "left")
    mat_l = geom.roi_matrix(side_l, (720, 1280, 3))
    for i, pct in enumerate([0, 12, 34, 56, 78, 90, 123, 145, 167, 189, None, None]):
        f = _draw_match_frame(i, s_layout, d_layout, 3, 3, pct, 0)
        cal_crops.append(damage.crop_side(f, mat_l, side_l))
        cal_labels.append(pct)
    dmg_reader = damage.DamageReader(*damage.examples(cal_crops, cal_labels, d_layout), d_layout, score=0.55, margin=0.05)

    # Synthetic 16 s match at 5 fps (80 frames):
    # - t=4.0s (frame 20): LEFT 0% self-destruct (blank t=4.0..5.6, icon 3->2 at t=4.4, respawn 0% at t=5.8)
    # - t=10.0s (frame 50): RIGHT KO from 145% (blank t=10.0..11.6, icon 3->2 at t=10.4, respawn 0% at t=11.8)
    frames = []
    for i in range(80):
        t = round(i * 0.2, 3)
        ls = 3 if t < 4.4 else 2
        rs = 3 if t < 10.4 else 2
        ld = None if 4.0 <= t <= 5.6 else 0
        rd = 145 if t < 10.0 else (None if t <= 11.6 else 0)
        frames.append((i, t, _draw_match_frame(i, s_layout, d_layout, ls, rs, ld, rd)))

    dmg_obs = list(damage.observe_damage(iter(frames), dmg_reader, geom))
    stk_obs = list(stocks.observe_stocks(iter(frames), geom, layout=s_layout))

    dmg_path = tmp_path / "dmg.jsonl"
    stk_path = tmp_path / "stk.jsonl"
    ko_path = tmp_path / "kos.jsonl"
    report_path = tmp_path / "kos.md"
    truth_path = tmp_path / "truth_kos.csv"

    write_jsonl(dmg_path, dmg_obs)
    write_jsonl(stk_path, stk_obs)
    truth_path.write_text("screen_side,t\nleft,4.0\nright,10.0\n", encoding="utf-8")

    cli.main(
        [
            "detect-kos",
            "--obs",
            str(dmg_path),
            str(stk_path),
            "--out",
            str(ko_path),
            "--report",
            str(report_path),
        ]
    )

    events = read_jsonl(ko_path)
    assert len(events) == 2
    assert [(e["screen_side"], e["meta"]["strength"]) for e in events] == [("left", "ok"), ("right", "ok")]
    assert "3 -> 2" in report_path.read_text(encoding="utf-8")

    scores = match_stock_losses(
        [(e["screen_side"], float(e["t"])) for e in events],
        [("left", 4.0), ("right", 10.0)],
        tolerances_s=(0.5, 1.0, 5.0),
    )
    assert scores["0.5s"]["f1"] == 1.0
    assert scores["0.5s"]["wrong_side_count"] == 0


def test_clock_truth_from_sparse_labels(tmp_path):
    path = tmp_path / "timer.csv"
    path.write_text("video_s,clock_s\n10.0,419.85\n15.0,414.85\n", encoding="utf-8")
    ref = tournament_bench.ClockTruth(path)
    assert ref.at([9.9, 10.0, 10.84, 10.86, 14.9, 15.0, 15.1]).tolist() == [-1, 419, 419, 418, 414, 414, -1]


def test_bench_pipeline_streams_one_frame_at_a_time_and_finds_the_ko(tmp_path):
    """All readers share one pass; the only frame alive is the current one."""
    s_layout, clean = load_stock_layout("clean-1v1"), damage.CLEAN_DAMAGE_LAYOUT
    drawn = {**clean, "left": [clean["left"][0], clean["left"][1], 0, 0], "scale": 1}
    alive: list[weakref.ref] = []
    most_alive = 0

    def frames():
        nonlocal most_alive
        for i in range(105):
            t = i / 15
            blank = 3.0 <= t < 4.2
            img = _draw_match_frame(i, s_layout, drawn, 3 if t < 3.0 else 2, 3, None if blank else (87 if t < 3 else 0), 41)
            alive.append(weakref.ref(img))
            most_alive = max(most_alive, sum(r() is not None for r in alive))
            yield i, t, img
            del img

    box = damage.side_layout(clean, "left")
    matrix = ScreenGeometry.full().roi_matrix(box, (720, 1280, 3))
    shown = [0, 12, 34, 56, 78, 90, 41, 87, 123]
    crops = [damage.crop_side(_draw_match_frame(i, s_layout, drawn, 3, 3, n, 0), matrix, box) for i, n in enumerate(shown)]
    percent = damage.GlyphDamageReader(*damage.glyph_templates(crops, shown))

    layout = load_timer_layout("clean-1v1")
    size = len(timer.patch(np.zeros((120, 260), np.float32), layout["cells"]["ones"]))
    colon = len(timer.patch(np.zeros((120, 260), np.float32), layout["cells"]["colon"]))
    noise = np.random.default_rng(0).standard_normal((10, size)).astype(np.float32)
    noise /= np.linalg.norm(noise, axis=1, keepdims=True)
    clock = timer.TimerReader(noise, np.arange(10), np.ones((1, colon), np.float32) / colon**0.5, layout, score=0.9)

    rows, events, _ = tournament_bench.run_pipeline(frames(), clock, percent, "synthetic")
    assert most_alive <= 2
    assert len(rows) == 105 * 7 and {r.source_id for r in rows} == {"synthetic"}
    assert [r.t for r in rows] == sorted(r.t for r in rows)
    assert [(e.screen_side, e.t, e.stocks_before, e.stocks_after) for e in events] == [("left", 3.0, 3, 2)]
    assert events[0].meta["strength"] == "ok"


def test_frozen_models_refuse_changes(tmp_path, monkeypatch):
    models, clips = tmp_path / "models", tmp_path / "clips"
    models.mkdir()
    clips.mkdir()
    for name in (tournament_bench.TIMER_MODEL, tournament_bench.DAMAGE_MODEL):
        (models / name).write_bytes(b"model")
    frozen = {"sha256": tournament_bench._hashes(models)}
    (models / tournament_bench.FROZEN).write_text(json.dumps(frozen), encoding="utf-8")
    (clips / "clips.json").write_text("[]", encoding="utf-8")
    args = ["score", "--clips", str(clips), "--models", str(models), "--out", str(tmp_path), "--once"]
    tournament_bench.main(args)
    with pytest.raises(SystemExit, match="scored once"):
        tournament_bench.main(args)
    (models / tournament_bench.DAMAGE_MODEL).write_bytes(b"tuned")
    with pytest.raises(SystemExit, match="changed since they were frozen"):
        tournament_bench.main(args[:-1])
