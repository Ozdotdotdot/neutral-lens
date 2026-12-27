"""Synthetic tests for the game segmenter and the resumable dataset builder.

The set video is drawn here from simple shapes: no game assets, footage or network.
"""

from __future__ import annotations

import ast
import functools
import gzip
import json
import pathlib
import shutil
import subprocess
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from smash_vl import dataset
from smash_vl.dataset import DatasetConfig, GameSegment, VodEntry, builder, segment_games
from smash_vl.geometry import ScreenGeometry, iter_frames
from smash_vl.layouts import load_stock_layout, load_timer_layout
from smash_vl.readers import damage, timer
from smash_vl.schema import Observation, StockLossEvent, read_jsonl

# ------------------------------------------------------------------ rows for segmenting


def obs(field, t, value, side="global", status="ok", **meta):
    return Observation(
        frame=round(t * 10), t=round(t, 3), seen_since=None, screen_side=side, field=field, value=value,
        confidence=1.0, status=status, why=status, model_version="test", source_id="set", meta=meta,
    )  # fmt: skip


def ko(t, side, before=3):
    return StockLossEvent(t, None, side, before, before - 1, 0.9, "test", meta={"strength": "ok"})


def play(start, end, clock=None, stocks=((0, 3, 3),), percent=True, dt=0.1):
    """Gameplay rows; `stocks` holds `(from_t, left, right)`, `clock` is the first reading."""
    rows = []
    for i in range(round((end - start) / dt)):
        t = start + i * dt
        if clock is not None:
            rows.append(obs("timer", t, int(clock - (t - start))))
        if percent:
            rows += [obs("damage_pct", t, 10, side) for side in ("left", "right")]
        if stocks:
            _, left, right = [s for s in stocks if s[0] <= t + 1e-9][-1]
            rows += [obs("stocks", t, left, "left"), obs("stocks", t, right, "right")]
    return rows


def menu(start, end, dt=0.1):
    rows = []
    for i in range(round((end - start) / dt)):
        t = start + i * dt
        rows.append(obs("timer", t, None, status="unknown"))
        for side in ("left", "right"):
            rows.append(obs("damage_pct", t, None, side, "blank"))
            rows.append(obs("stocks", t, None, side, "unknown"))
    return rows


def banner(start, end):
    return [obs("game_end", start + i * 0.1, True, onset_t=round(start - 0.2, 3)) for i in range(round((end - start) * 10))]


def merge(*parts):
    return sorted((r for p in parts for r in p), key=lambda r: r.t)


def spans(games):
    return [(g.start_t, g.end_t, g.end_reason) for g in games]


def test_segments_two_games_and_discards_the_handwarmer():
    rows = merge(
        menu(0, 2),
        play(2, 6, clock=420),
        menu(6, 15),
        play(15, 45, clock=420, stocks=((0, 3, 3), (20, 2, 3), (30, 1, 3))),
        banner(45.2, 46),
        menu(45, 55),
        play(55, 80, clock=420, stocks=((0, 3, 3), (60, 3, 2))),
        menu(80, 90),
    )
    events = [ko(4, "left"), ko(20, "left"), ko(30, "left", 2), ko(45.3, "left", 1), ko(60, "right"), ko(50, "right")]
    games = segment_games(rows, events)
    assert [g.game_index for g in games] == [1, 2]
    assert spans(games)[0] == (15.0, 45.3, "game_end")  # stretched to its last stock loss
    assert games[1].start_t == 55.0 and games[1].end_t == pytest.approx(79.9) and games[1].end_reason == "gap"
    assert [e.t for e in games[0].ko_events_left] == [20, 30, 45.3] and games[0].ko_events_right == []
    assert [e.t for e in games[1].ko_events_right] == [60] and games[1].ko_count == 1
    assert (games[0].timer_start_s, games[1].timer_start_s, games[1].timer_end_s) == (420, 420, 395)
    assert games[0].timer_coverage > 0.98 and games[1].stocks_coverage_left == 1.0
    assert games[0].source_id == "set"
    # Nothing is lost: the blip with its stock loss, and the loss in the menu, are on record.
    (blip,) = games.meta["discarded"]
    assert (blip["start_t"], blip["ko_count"]) == (2.0, 1) and blip["duration_s"] < 5
    assert games[0].meta["discarded"] == [blip] and games[1].meta["discarded"] == []
    assert [e["t"] for e in games.meta["unassigned_kos"]] == [50]
    assert GameSegment.from_dict(json.loads(json.dumps(games[0].to_dict()))) == games[0]


def test_clock_jump_without_a_break_starts_a_new_game():
    second = play(30, 60, clock=420, stocks=None, percent=False)
    for r in second[:2]:  # the tracker first refuses the jump
        r.value, r.status = None, "contradicts"
    games = segment_games(merge(play(0, 30, clock=200, stocks=None, percent=False), second))
    assert [g.end_reason for g in games] == ["clock_reset", "eof"]
    assert games[0].end_t < 30.0 <= games[1].start_t <= 30.2
    assert games[0].timer_end_s == 170 and games[1].timer_start_s in (419, 420)
    assert games[0].damage_coverage_left is None and games[0].stocks_coverage_right is None  # not 0


def test_short_clock_misreadings_do_not_split_a_game():
    rows = play(0, 60, clock=300, stocks=None)
    for r in rows:
        if r.field == "timer" and (20 <= r.t < 20.6 or 40 <= r.t < 40.6):
            r.value += 60 if r.t < 30 else -60
    assert spans(segment_games(rows)) == [(0.0, 59.9, "eof")]
    # A longer misreading downwards comes back to the old clock, which is no new match.
    for r in rows:
        if r.field == "timer" and 45 <= r.t < 50:
            r.value -= 120
    assert len(segment_games(rows)) == 1


def test_stock_counts_going_back_up_start_a_new_game():
    stocks = ((0, 3, 3), (10, 2, 3), (20, 1, 3), (30, 3, 3))
    games = segment_games(play(0, 60, stocks=stocks))
    assert [g.end_reason for g in games] == ["clock_reset", "eof"]
    assert games[0].meta["end_signal"] == "stocks" and games[1].start_t == 30.0
    # One icon misread for a while is not a new match, nor is anything under a running clock.
    assert len(segment_games(play(0, 60, stocks=((0, 3, 3), (10, 2, 3), (20, 3, 3))))) == 1
    assert len(segment_games(play(0, 60, clock=400, stocks=stocks))) == 1


def test_false_banner_is_ignored_and_recorded():
    rows = merge(play(0, 60, clock=300), banner(20.2, 21))
    games = segment_games(rows)
    assert spans(games) == [(0.0, 59.9, "eof")] and games.meta["ignored_banners"] == [20.0]


def test_gap_length_and_lone_damage():
    rows = merge(play(0, 20, stocks=None), menu(20, 25), play(25, 45, stocks=None))
    assert len(segment_games(rows)) == 1
    assert [g.end_reason for g in segment_games(rows, gap_s=4)] == ["gap", "eof"]
    # One readable side is not a game.
    assert len(segment_games([r for r in rows if r.screen_side == "left"])) == 0


def test_cutaway_inside_one_game_is_split_but_marked():
    games = segment_games(merge(play(0, 20, clock=400), menu(20, 30), play(30, 60, clock=370)))
    assert len(games) == 2 and games[1].meta["clock_continues_previous"] is True
    games = segment_games(merge(play(0, 20, clock=400), menu(20, 30), play(30, 60, clock=420)))
    assert "clock_continues_previous" not in games[1].meta


def slow(start, end, clock, speed=0.25, stocks=((0, 1, 1),)):
    """An instant replay: the full HUD, with the clock running at `speed`."""
    rows = play(start, end, clock=clock, stocks=stocks)
    for r in rows:
        if r.field == "timer":
            r.value = int(clock - speed * (r.t - start))
    return rows


FIRST = [play(0, 130, clock=420), banner(130.2, 131), menu(130, 140)]  # ends at 290


def test_slow_motion_replay_is_not_a_game():
    rows = merge(*FIRST, slow(140, 165, 297), menu(165, 200), play(200, 300, clock=420), menu(300, 310))
    games = segment_games(rows, [ko(129, "left", 1), ko(162, "left", 1), ko(250, "right")])
    assert [(g.game_index, g.start_t, g.timer_start_s, g.ko_count) for g in games] == [(1, 0, 420, 1), (2, 200, 420, 1)]
    (replay,) = games.meta["replays"]
    assert (replay["reason"], replay["start_t"], replay["ko_count"]) == ("instant_replay", 140, 1)
    assert (replay["timer_start_s"], replay["timer_end_s"]) == (297, 290) and "game 1" in replay["why"]
    assert games.meta["discarded"] == [replay] == games[1].meta["discarded"]  # it survives in games.jsonl


def test_replays_in_a_row_and_a_replay_cut_straight_into_the_next_game():
    """297 is within 10 s of a 5:00 clock, but this set plays 7:00."""
    rows = merge(
        *FIRST, slow(140, 160, 297), menu(160, 170), slow(170, 178, 296), menu(178, 188), slow(188, 210, 299),
        play(210, 300, clock=420),
    )  # fmt: skip
    games = segment_games(rows)
    assert [(g.start_t, g.timer_start_s) for g in games] == [(0, 420), (210, 420)]
    assert [r["start_t"] for r in games.meta["replays"]] == [140, 170, 188]


def test_normal_best_of_three_has_no_replays():
    parts = []
    for n, length in enumerate((130, 100, 150)):
        start = 170 * n + (n > 1) * 10
        parts += [play(start, start + length, clock=420), banner(start + length + 0.2, start + length + 1)]
    games = segment_games(merge(*parts))
    assert len(games) == 3 and games.meta["replays"] == [] and {g.timer_start_s for g in games} == {420}


def test_broadcast_joined_late_is_still_game_one():
    for length in (40, 100):  # also when it is as short as a replay
        rows = merge(play(0, length, clock=345), menu(length, 170), play(170, 230, clock=420))
        games = segment_games(rows)
        assert [g.timer_start_s for g in games] == [345, 420] and games.meta["replays"] == []


def test_what_only_resembles_a_replay_stays_a_game():
    # The game goes on after a cutaway.
    assert len(segment_games(merge(play(0, 100, clock=420), menu(100, 110), play(110, 140, clock=310)))) == 2
    late = merge(*FIRST, menu(140, 180), play(180, 220, clock=345))  # game 2, joined late after a normal break
    assert len(segment_games(late)) == 2
    full_length = merge(*FIRST, play(140, 230, clock=345))
    assert len(segment_games(full_length)) == 2
    # The clock runs past the point where the last game stopped.
    past = merge(*FIRST, play(140, 180, clock=300))
    assert len(segment_games(past)) == 2


def test_a_stopped_clock_is_not_gameplay():
    assert segment_games([obs("timer", i * 0.1, 420) for i in range(400)]) == []


def test_empty_and_unordered_rows():
    games = segment_games([])
    assert games == [] and games.meta["discarded"] == []
    with pytest.raises(ValueError, match="time order"):
        segment_games([obs("timer", 2, 5), obs("timer", 1, 6)])


# --------------------------------------------------------------------- the drawn video

FPS = 10
BOX = (24, 40, 1024, 576)  # the game picture inside the 1280x720 stream
D_LAYOUT = damage.DEFAULT_DAMAGE_LAYOUT
T_LAYOUT = load_timer_layout("clean-1v1")
S_LAYOUT = load_stock_layout("clean-1v1")
HANDWARMER = (2, 6)
# Start, `GAME!` banner, HUD taken down, stock losses.
GAMES = [
    (14.0, 31.0, 32.4, [("right", 17.0), ("left", 20.5), ("right", 24.0), ("right", 30.4)]),
    (42.4, 59.4, 60.8, [("left", 45.4), ("left", 50.4), ("right", 54.0), ("left", 58.8)]),
]
END = 64


@functools.lru_cache(maxsize=None)
def glyph(text: str, w: int, h: int, colour: tuple) -> tuple[np.ndarray, np.ndarray]:
    """Outlined ink stretched to `w` x `h`, with its opacity."""
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 3, 9)
    layers = []
    for thick in (26, 9):
        m = np.zeros((th + 30, tw + 30), np.uint8)
        cv2.putText(m, text, (15, th + 15), cv2.FONT_HERSHEY_DUPLEX, 3, 255, thick, cv2.LINE_AA)
        layers.append(cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA)[..., None] / 255.0)
    return layers[1] * np.array(colour) + (1 - layers[1]) * 12.0, np.maximum(*layers)


@functools.lru_cache(maxsize=None)
def percent_and_colon() -> tuple:
    up = 8
    out = []
    for size, draw in (((21, 21), "%"), ((14, 26), ":")):
        ink = np.zeros((size[1] * up, size[0] * up), np.uint8)
        if draw == "%":
            for x, y in ((7.4, 7.6), (13.6, 13.2)):
                cv2.ellipse(ink, (round(x * up), round(y * up)), (17, 21), 12, 0, 360, 255, 14)
            cv2.line(ink, (round(6.3 * up), round(15.8 * up)), (round(14.6 * up), round(5.0 * up)), 255, 14)
        else:
            for y in (4.0, 16.0):
                cv2.rectangle(ink, (4 * up, round(y * up)), (10 * up - 1, round((y + 6) * up) - 1), 255, -1)
        rim = cv2.dilate(ink, np.ones((5 * up // 2, 5 * up // 2), np.uint8))
        small = [cv2.resize(m, size, interpolation=cv2.INTER_AREA)[..., None] / 255.0 for m in (ink, rim)]
        out.append((small[0] * 250.0 + (1 - small[0]) * 12.0, np.maximum(*small)))
    return tuple(out)


def paste(picture: np.ndarray, patch: tuple[np.ndarray, np.ndarray], x: int, y: int) -> None:
    ink, alpha = patch
    h, w = ink.shape[:2]
    area = picture[y : y + h, x : x + w]
    area[:] = (area * (1 - alpha) + ink * alpha).astype(np.uint8)


def icon(kind: int) -> np.ndarray:
    big = np.full((136, 128, 3), 25, np.uint8)
    if kind == 0:
        cv2.circle(big, (52, 60), 38, (60, 90, 235), -1)
        cv2.rectangle(big, (70, 16), (112, 60), (240, 240, 240), -1)
    else:
        cv2.fillPoly(big, [np.int32([[14, 116], [64, 12], [114, 116]])], (230, 190, 60))
        cv2.rectangle(big, (50, 64), (78, 116), (30, 30, 60), -1)
    return cv2.resize(big, tuple(S_LAYOUT["icon"]), interpolation=cv2.INTER_AREA)


ICONS = {"left": icon(0), "right": icon(1)}
_RNG = np.random.default_rng(7)
SCENERY = cv2.resize(_RNG.integers(40, 170, (18, 40, 3), np.uint8), (1600, 720), interpolation=cv2.INTER_CUBIC)


def game_picture(i: int, clock: int, percents: dict, stocks: dict, ended: bool = False) -> np.ndarray:
    picture = SCENERY[:, (i * 7) % 300 :][:, :1280].copy()
    percent, colon = percent_and_colon()
    for side, x in (("left", 446), ("right", 939)):
        if percents[side] is not None:
            s = D_LAYOUT["scale"]
            for slot, digit in zip(damage.SLOTS, damage.split_percent(percents[side])):
                if digit is not None:
                    cx, cy, cw, ch = (v // s for v in D_LAYOUT["cells"][slot])
                    colour = (250, 250, 250) if percents[side] < 60 else (60, 130, 245)
                    at = (D_LAYOUT[side][0] + cx + 1, D_LAYOUT[side][1] + cy + 2)
                    paste(picture, glyph(str(digit), cw - 2, ch - 4, colour), *at)
            paste(picture, percent, x, 642)
        x0, y0 = S_LAYOUT[side]
        w, h = S_LAYOUT["icon"]
        for k in range(stocks[side]):
            x = round(x0 + k * S_LAYOUT["pitch"])
            picture[y0 : y0 + h, x : x + w] = ICONS[side]
    s = T_LAYOUT["scale"]
    for cell, digit in (("minutes", clock // 60), ("tens", clock % 60 // 10), ("ones", clock % 10)):
        cx, cy, cw, ch = (v // s for v in T_LAYOUT["cells"][cell])
        at = (T_LAYOUT["roi"][0] + cx + 1, T_LAYOUT["roi"][1] + cy + 1)
        paste(picture, glyph(str(digit), cw - 2, ch - 2, (250, 250, 250)), *at)
    paste(picture, colon, 1133, 40)
    if ended:
        cv2.rectangle(picture, (280, 225), (1000, 372), (250, 250, 250), -1)
        cv2.rectangle(picture, (290, 235), (990, 360), (12, 12, 12), -1)
        cv2.putText(picture, "GAME!", (310, 335), cv2.FONT_HERSHEY_SIMPLEX, 3.9, (60, 220, 90), 16, cv2.LINE_AA)
    return picture


def stream_picture(game: np.ndarray | None, i: int) -> np.ndarray:
    """The broadcast: an overlay with the game picture, or player cameras in its place."""
    frame = np.full((720, 1280, 3), (70, 30, 45), np.uint8)
    cv2.putText(frame, "PLAYER A 1 : 1 PLAYER B  50% OFF", (30, 690), cv2.FONT_HERSHEY_DUPLEX, 1, (240, 240, 240), 2)
    x, y, w, h = BOX
    if game is None:
        frame[y : y + h, x : x + w] = (90, 70, 60)
        cv2.circle(frame, (x + w // 2 + i % 9, y + h // 2), 120, (120, 160, 210), -1)
    else:
        frame[y : y + h, x : x + w] = cv2.resize(game, (w, h), interpolation=cv2.INTER_AREA)
    return frame


def set_picture(i: int) -> np.ndarray:
    """Frame `i` of the best-of-three: handwarmer, menu, game 1, menu, game 2, cameras."""
    t = i / FPS
    if HANDWARMER[0] <= t < HANDWARMER[1]:
        return stream_picture(game_picture(i, int(420 - (t - HANDWARMER[0])), dict.fromkeys(ICONS, 0), dict.fromkeys(ICONS, 3)), i)
    for start, ended, gone, kos in GAMES:
        if not start <= t < gone:
            continue
        percents, stocks = {}, {}
        for side in ICONS:
            mine = [k for s, k in kos if s == side]
            stocks[side] = 3 - sum(t >= k + 0.2 - 1e-6 for k in mine)
            fallen = [k for k in mine if k <= t + 1e-6]
            back = fallen[-1] + 2.2 if fallen else start
            percents[side] = None if t < back - 1e-6 else 12 * int(t - back)  # one hit a second
        return stream_picture(game_picture(i, int(420 - (min(t, ended) - start)), percents, stocks, t >= ended), i)
    return stream_picture(None, i)


def write_video(path: pathlib.Path, frames, fps: float = FPS, size=(1280, 720)) -> pathlib.Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    assert writer.isOpened()
    for frame in frames:
        writer.write(frame)
    writer.release()
    return path


def make_models(folder: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    """Calibrate both readers on pictures shown through the same overlay."""
    geometry = ScreenGeometry.from_crop(",".join(map(str, BOX)))
    side = damage.side_layout(D_LAYOUT, "left")
    rois, crops = [], []
    clocks = [83, 125, 194, 260, 307, 359, 478, 536]
    percents = [0, 7, 18, 29, 36, 45, 52, 63, 74, 81, 90, 107, 123, None]
    for i, percent in enumerate(percents):
        shown = {"left": percent, "right": percent}
        picture = stream_picture(game_picture(40 * i, clocks[i % 8], shown, dict.fromkeys(ICONS, 3)), i)
        rois.append(timer.region(picture, geometry.roi_matrix(T_LAYOUT, picture.shape), T_LAYOUT))
        crops.append(damage.crop_side(picture, geometry.roi_matrix(side, picture.shape), side))
    paths = folder / "timer.npz", folder / "damage.npz"
    labels = [clocks[i % 8] for i in range(len(rois))]
    timer.TimerReader(*timer.examples(rois, labels, T_LAYOUT), T_LAYOUT, 0.6, 0.02, 0.6).save(paths[0])
    damage.DamageReader(*damage.examples(crops, percents, D_LAYOUT), D_LAYOUT).save(paths[1])
    return paths


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """One dataset build over a good set and three videos that cannot be used."""
    folder = tmp_path_factory.mktemp("dataset")
    timer_model, damage_model = make_models(folder)
    good = write_video(folder / "Alice vs Bobby.avi", (set_picture(i) for i in range(END * FPS)))
    blank = write_video(folder / "blank.avi", [np.zeros((720, 1280, 3), np.uint8)] * 20)
    broken = folder / "Carol vs Daniel.mp4"
    broken.write_bytes(b"this is not a video" * 50)
    entries = [
        {"vod_id": "set-1", "path_or_url": str(good), "split": "train"},
        {"vod_id": "missing", "path_or_url": str(folder / "Erin vs Frank.mp4")},
        {"vod_id": "broken", "path_or_url": str(broken)},
        {"vod_id": "blank", "path_or_url": str(blank)},
    ]
    listing = folder / "vods.jsonl"
    listing.write_text("".join(json.dumps(e) + "\n" for e in entries), encoding="utf-8")
    config = DatasetConfig(timer_model=timer_model, damage_model=damage_model)
    out = folder / "out"
    manifest = dataset.build_dataset(listing, out, config)
    yield SimpleNamespace(folder=folder, listing=listing, config=config, out=out, manifest=manifest, good=good)
    shutil.rmtree(folder)  # the drawn video is large


def test_set_video_becomes_two_games(built):
    vod = built.out / "vods" / "set-1"
    assert sorted(p.name for p in vod.iterdir()) == [
        "games.jsonl", "observations.jsonl.gz", "report.md", "stock_losses.jsonl", "vod_meta.json",
    ]  # fmt: skip
    games = [GameSegment.from_dict(r) for r in read_jsonl(vod / "games.jsonl")]
    assert len(games) == 2
    for game, (start, ended, _, kos) in zip(games, GAMES):
        assert game.start_t == pytest.approx(start, abs=0.6)
        assert game.end_t == pytest.approx(ended, abs=0.3)
        assert game.end_reason == "game_end"
        assert [e.screen_side for e in game.ko_events] == [side for side, _ in kos]
        assert [e.t for e in game.ko_events] == pytest.approx([t for _, t in kos], abs=0.3)
        assert game.timer_start_s in (419, 420) and game.timer_end_s == pytest.approx(420 - (ended - start), abs=1)
        for name in ("timer_coverage", "damage_coverage_left", "damage_coverage_right"):
            assert getattr(game, name) > 0.85, name
        assert min(game.stocks_coverage_left, game.stocks_coverage_right) > 0.7
        assert game.source_id == "set-1"
    (blip,) = games[0].meta["discarded"]
    assert blip["start_t"] == pytest.approx(HANDWARMER[0], abs=0.6) and blip["duration_s"] <= 4.0
    assert len(read_jsonl(vod / "stock_losses.jsonl")) == 8


def test_rows_metadata_and_report(built):
    vod = built.out / "vods" / "set-1"
    meta = json.loads((vod / "vod_meta.json").read_text())
    rows = list(dataset.read_observations(vod / "observations.jsonl.gz"))
    assert len(rows) == meta["observations"] == 7 * END * FPS
    assert {r.field for r in rows} == {"timer", "damage_pct", "stocks", "stock_splash", "game_end"}
    assert {r.source_id for r in rows} == {"set-1"}
    assert all(a.t <= b.t for a, b in zip(rows, rows[1:]))
    # The stored rows are enough to cut the games again.
    again = segment_games(rows, [StockLossEvent.from_dict(e) for e in read_jsonl(vod / "stock_losses.jsonl")])
    assert [g.to_dict() for g in again] == read_jsonl(vod / "games.jsonl")

    assert meta["status"] == "ok" and meta["error"] is None
    assert meta["localization"]["origin"] == "localize_video" and meta["localization"]["mode"] == "crop"
    assert np.abs(np.subtract(meta["localization"]["crop_box"], BOX)).max() <= 3
    assert meta["localization"]["confidence"] > 0.5
    assert meta["models"]["timer"]["sha256"] == builder.hashlib.sha256(built.config.timer_model.read_bytes()).hexdigest()
    assert meta["models"]["damage"]["model_version"] == damage.MODEL_VERSION
    assert meta["video"]["frames_used"] == END * FPS and meta["runtime_s"] > 0

    report = (vod / "report.md").read_text()
    assert "## Game 1" in report and "## Game 2" in report and "## Left out" in report
    assert "| 1 | right | 3 -> 2 | 0:17.0 | [0:13.0, 0:19.0] | ok |" in report


def test_unusable_videos_are_counted(built):
    m = json.loads((built.out / "manifest.json").read_text())
    assert m == built.manifest
    assert (m["total_vods"], m["succeeded"], m["failed"], m["skipped_unlocalized"], m["pending"]) == (4, 1, 2, 1, 0)
    assert (m["total_games"], m["total_kos"]) == (2, 8)
    assert m["total_gameplay_hours"] == pytest.approx(34 / 3600, abs=0.001)
    assert m["vods_per_split"] == {"train": 1, "unassigned": 3}
    assert {(e["vod_id"], e["status"]) for e in m["errors"]} == {
        ("missing", "failed"), ("broken", "failed"), ("blank", "skipped_unlocalized"),
    }  # fmt: skip
    assert all(e["error"] for e in m["errors"])
    for vod_id in ("missing", "broken", "blank"):
        assert [p.name for p in (built.out / "vods" / vod_id).iterdir()] == ["vod_meta.json"]
    assert not list((built.out / "vods").glob(".*"))


def test_no_file_name_reaches_the_outputs(built):
    names = [b"Alice", b"Bobby", b"Carol", b"Daniel", b"Erin", b"Frank", str(built.folder).encode()]
    for path in built.out.rglob("*"):
        if path.is_file():
            data = path.read_bytes()
            data = gzip.decompress(data) if path.suffix == ".gz" else data
            assert not [n for n in names if n in data], path


def test_second_run_skips_finished_vods(built, monkeypatch):
    before = (built.out / "vods" / "set-1" / "vod_meta.json").read_bytes()
    seen = []
    monkeypatch.setattr(builder, "process_vod", lambda entry, *a, **k: seen.append(entry.vod_id))
    m = dataset.build_dataset(built.listing, built.out, built.config)
    assert seen == ["missing", "broken", "blank"]  # only these are tried again
    assert m["last_run"] == {"processed": seen, "already_done": ["set-1"]}
    assert (m["total_vods"], m["succeeded"], m["total_games"], m["outdated_settings"]) == (4, 1, 2, [])
    assert (built.out / "vods" / "set-1" / "vod_meta.json").read_bytes() == before
    # Other settings do not redo the work, but the manifest says so.
    other = DatasetConfig(built.config.timer_model, built.config.damage_model, target_fps=5)
    m = dataset.build_dataset([VodEntry("set-1", str(built.good))], built.out, other)
    assert m["outdated_settings"] == ["set-1"]
    assert m["total_vods"] == 4 and m["failed"] == 2  # a shorter list does not hide earlier failures
    seen.clear()
    dataset.build_dataset(built.listing, built.out, built.config, overwrite=True)
    assert seen == ["set-1", "missing", "broken", "blank"]


# ------------------------------------------------------------------------ small pieces


@pytest.mark.parametrize(("fps", "target", "count"), [(30, 10, 20), (25, 10, 20), (12, 10, 20), (10, 10, 20), (5, 10, 10), (30, None, 60)])
def test_sampling_thins_by_timestamp(tmp_path, fps, target, count):
    path = write_video(tmp_path / "v.avi", (np.full((36, 64, 3), 4 * i % 256, np.uint8) for i in range(2 * fps)), fps, (64, 36))
    every = {n: (t, f) for n, t, f in iter_frames(path)}
    stats = builder.FrameStats()
    got = list(builder.iter_sampled_frames(path, target, stats))
    assert len(got) == pytest.approx(count, abs=1)
    assert all(t == every[n][0] and (f == every[n][1]).all() for n, t, f in got)
    assert (stats.frames_scanned, stats.frames_used) == (2 * fps, len(got))
    if target and fps > target:
        assert np.diff([t for _, t, _ in got]).max() <= 1 / target + 1 / fps + 1e-6


def test_truncated_video_fails_and_leaves_no_partial_rows(tmp_path):
    path = write_video(tmp_path / "v.avi", (SCENERY[:, i : i + 640] for i in range(60)), 10, (640, 720))
    path.write_bytes(path.read_bytes()[: path.stat().st_size // 2])
    meta = dataset.process_vod(VodEntry("cut", str(path), crop="0,0,640,360"), tmp_path / "out")
    assert meta["status"] == "failed" and "truncated" in meta["error"]
    assert [p.name for p in (tmp_path / "out" / "vods" / "cut").iterdir()] == ["vod_meta.json"]


def test_given_geometry_skips_localization(tmp_path, monkeypatch):
    monkeypatch.setattr(builder, "localize_video", lambda *a, **k: pytest.fail("must not localize"))
    path = write_video(tmp_path / "v.avi", (SCENERY[:, i : i + 640] for i in range(10)), 10, (640, 720))
    for extra in ({"crop": [0, 0, 640, 360]}, {"corners": [[0, 0], [640, 0], [0, 360], [640, 360]]}):
        m = dataset.build_dataset([VodEntry("v", str(path), **extra)], tmp_path / "out", overwrite=True)
        assert (m["succeeded"], m["total_games"], m["succeeded_without_games"]) == (1, 0, ["v"])


def test_bad_manifest_entries(tmp_path):
    for bad in ("../up", ".hidden", "a/b", "a b", ""):
        with pytest.raises(ValueError, match="vod_id"):
            VodEntry(bad, "x.mp4")
    VodEntry("-_4xLvBcX7k", "https://example.com/v")  # YouTube ids look like this
    with pytest.raises(ValueError, match="at most one"):
        VodEntry("a", "x.mp4", crop="0,0,2,2", corners="c.txt")
    with pytest.raises(ValueError, match="crop"):
        VodEntry("a", "x.mp4", crop="0,0,2")
    listing = tmp_path / "vods.json"
    listing.write_text(json.dumps({"vods": [{"vod_id": "a", "path_or_url": "x.mp4", "player": "P"}]}))
    with pytest.raises(ValueError, match="unknown manifest keys"):
        dataset.load_vod_manifest(listing)
    with pytest.raises(ValueError, match="more than once"):
        dataset.build_dataset([VodEntry("a", "x.mp4")] * 2, tmp_path / "out")
    with pytest.raises(ValueError, match="nothing to read"):
        DatasetConfig(use_stocks=False)


# ---------------------------------------------------------------------------- download


def fake_download(monkeypatch, free_gb: float, returncode: int = 0, stderr: str = ""):
    calls = []

    def run(command, **_):
        calls.append(command)
        if returncode == 0:
            pathlib.Path(command[command.index("--output") + 1].replace("%(ext)s", "mp4")).write_bytes(b"video")
        return SimpleNamespace(returncode=returncode, stderr=stderr)

    monkeypatch.setattr(builder.shutil, "disk_usage", lambda _: SimpleNamespace(free=free_gb * 1e9))
    monkeypatch.setattr(builder.shutil, "which", lambda tool: f"/bin/{tool}")
    monkeypatch.setattr(builder.subprocess, "run", run)
    return calls


def test_disk_guard_refuses_download(tmp_path, monkeypatch):
    calls = fake_download(monkeypatch, free_gb=9.9)
    with pytest.raises(RuntimeError, match="not enough disk space: 9.9 GB free, need at least 10 GB"):
        dataset.download_vod("https://example.com/v", tmp_path, "v", min_free_gb=10.0)
    m = dataset.build_dataset([VodEntry("v", "https://example.com/v")], tmp_path / "out")
    assert m["failed"] == 1 and "not enough disk space" in m["errors"][0]["error"]
    assert calls == []


def test_download_command_and_reuse(tmp_path, monkeypatch):
    calls = fake_download(monkeypatch, free_gb=12)
    path = dataset.download_vod("https://example.com/v", tmp_path, "v")
    assert path == tmp_path / "v.mp4" and path.is_file()
    (command,) = calls
    assert command[:2] == ["uvx", "yt-dlp"] and command[-2:] == ["--", "https://example.com/v"]
    assert "height<=720" in command[command.index("--format") + 1]
    assert command[command.index("--max-filesize") + 1] == str(int(2e9))
    assert "--sleep-requests" in command and "--limit-rate" in command
    dataset.download_vod("https://example.com/v", tmp_path, "v")
    assert len(calls) == 1
    with pytest.raises(ValueError, match="http"):
        dataset.download_vod("--exec=x", tmp_path, "w")


def test_failed_download_is_counted_without_the_url(tmp_path, monkeypatch):
    fake_download(monkeypatch, 50, returncode=1, stderr="WARNING: x\nERROR: https://example.com/a-vs-b is private\n")
    m = dataset.build_dataset([VodEntry("v", "https://example.com/a-vs-b")], tmp_path / "out")
    assert m["failed"] == 1 and "is private" in m["errors"][0]["error"]
    assert "a-vs-b" not in (tmp_path / "out" / "manifest.json").read_text()


def test_only_own_downloads_are_deleted(tmp_path, monkeypatch):
    fake_download(monkeypatch, 50)
    mine = tmp_path / "mine"
    mine.mkdir()
    (mine / "old.mp4").write_bytes(b"the user's own file")
    (mine / "local.mp4").write_bytes(b"also the user's")
    config = DatasetConfig(download_dir=mine, delete_video_after=True)
    entries = [
        VodEntry("new", "https://example.com/new"),
        VodEntry("old", "https://example.com/old"),
        VodEntry("local", str(mine / "local.mp4")),
    ]
    dataset.build_dataset(entries, tmp_path / "out", config)
    assert sorted(p.name for p in mine.iterdir()) == ["local.mp4", "old.mp4"]
    dataset.build_dataset(entries[:1], tmp_path / "out2", DatasetConfig())
    assert (tmp_path / "out2" / "downloads" / "new.mp4").is_file()


# -------------------------------------------------------------------------- separation


def test_dataset_never_imports_evaluation_or_telemetry():
    banned = {"eval", "truth", "card", "fight", "mgc", "cli"}
    for source in pathlib.Path(dataset.__file__).parent.glob("*.py"):
        names = set()
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                names.update(f"{node.module}.{alias.name}" for alias in node.names)
        assert not [n for n in names if banned & set(n.split("."))], source.name
    code = (
        "import sys; import smash_vl.dataset; "
        "bad = [m for m in sys.modules if m.startswith('smash_vl') and "
        f"set(m.split('.')) & {banned!r}]; assert not bad, bad"
    )
    subprocess.run([sys.executable, "-c", code], check=True, env={"PYTHONPATH": ":".join(sys.path)})
