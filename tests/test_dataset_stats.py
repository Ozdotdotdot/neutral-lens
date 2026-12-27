"""Tests for `scripts/dataset_stats.py` on small hand-written dataset folders."""

from __future__ import annotations

import importlib.util
import json
import pathlib

import pytest

SCRIPT = pathlib.Path(__file__).parents[1] / "scripts" / "dataset_stats.py"
spec = importlib.util.spec_from_file_location("dataset_stats", SCRIPT)
stats = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stats)


def loss(t, side):
    return {"t": t, "screen_side": side, "evidence": ["damage_blank", "icon_drop"]}


def game(index=1, left=1, right=3, start=0.0, length=180.0, **changes):
    data = {
        "game_index": index,
        "start_t": start,
        "end_t": start + length,
        "duration_s": length,
        "timer_start_s": 420,
        "timer_end_s": 240,
        "ko_count": left + right,
        "ko_events_left": [loss(start + i, "left") for i in range(left)],
        "ko_events_right": [loss(start + i, "right") for i in range(right)],
        "timer_coverage": 0.99,
        "damage_coverage_left": 0.9,
        "damage_coverage_right": 0.9,
        "stocks_coverage_left": 0.9,
        "stocks_coverage_right": 0.9,
        "end_reason": "game_end",
        "meta": {},
    }
    return {**data, **changes}


def write_vod(root, vod_id, games=(), status="ok", mode="full", scale=1.0, discarded=(), unassigned=(), **meta):
    folder = root / "vods" / vod_id
    folder.mkdir(parents=True)
    data = {"vod_id": vod_id, "status": status, "error": None}
    if status != "failed":
        data["localization"] = {"mode": mode, "scale": scale, "frames_sampled": 40, "frames_agreed": 30}
    if status == "ok":
        data |= {
            "games": len(games),
            "video": {"last_t": 600.0},
            "runtime_s": 60.0,
            "segmentation": {"discarded": list(discarded), "unassigned_kos": list(unassigned), "ignored_banners": []},
        }
        losses = [e for g in games for e in g["ko_events_left"] + g["ko_events_right"]]
        losses += [loss(1.0, "left") for d in discarded for _ in range(d["ko_count"])] + list(unassigned)
        for name, rows in (("games", games), ("stock_losses", losses)):
            (folder / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (folder / "vod_meta.json").write_text(json.dumps(data | meta))


def write_manifest(root, *vod_ids, **totals):
    root.mkdir(exist_ok=True)
    (root / "manifest.json").write_text(json.dumps({"vods": [{"vod_id": v} for v in vod_ids], **totals}))


@pytest.fixture
def root(tmp_path):
    out = tmp_path / "out"
    write_vod(out, "vgbc_01", [game(1), game(2, 3, 2, 200.0)])
    write_vod(out, "egs_01", [game(1), game(2, 2, 2, 200.0)], discarded=[{"duration_s": 9.0, "ko_count": 1}])
    write_vod(out, "overlay_01", [game(1), game(2, start=200.0)], mode="crop", scale=0.88)
    write_vod(out, "overlay_02", [game(1), game(2, start=200.0)], mode="crop", scale=0.96)
    write_vod(out, "overlay_03", status="skipped_unlocalized", mode="unknown", scale=None, error="HUD not found: x")
    write_vod(out, "bts_01", status="failed", error="RuntimeError: yt-dlp failed")
    ids = ("vgbc_01", "egs_01", "overlay_01", "overlay_02", "overlay_03", "bts_01", "vgbc_02")
    write_manifest(out, *ids, total_games=8)
    return out


def test_totals_count_failures_and_leave_pending_out_of_the_rate(root):
    t = stats.summarize(root)["totals"]
    assert (t["vods"], t["attempted"], t["ok"], t["failed"], t["skipped_unlocalized"], t["pending"]) == (7, 6, 4, 1, 1, 1)
    assert t["success_rate"] == pytest.approx(4 / 6, abs=1e-4)
    assert (t["games"], t["kos"], t["games_passing_three_stock_check"]) == (8, 33, 7)
    assert t["gameplay_hours"] == 0.4 and t["video_hours"] == pytest.approx(4 * 600 / 3600, abs=1e-3)


def test_groups_localization_and_distributions(root):
    s = stats.summarize(root)
    assert set(s["groups"]) == {"vgbc", "jp_major", "na_major", "overlay_local"}
    assert s["groups"]["overlay_local"]["vods"] == 3 and s["groups"]["overlay_local"]["ok"] == 2
    assert s["groups"]["vgbc"]["pending"] == 1
    assert s["localization"]["crop"] == {"vods": 2, "scale_min": 0.88, "scale_max": 0.96}
    assert s["localization"]["unknown"] == {"vods": 1, "scale_min": None, "scale_max": None}
    assert s["games_per_set"] == {2: 4}
    assert s["kos_per_game"] == {4: 7, 5: 1}
    assert s["stocks_lost_loser_winner"] == {"3-2": 1, "3-1": 6, "2-2": 1}
    assert s["discarded"] == {"stretches": 1, "vods": 1, "seconds": 9.0, "kos": 1}
    assert [v["vod_id"] for v in s["not_ok"]] == ["overlay_03", "bts_01", "vgbc_02"]


@pytest.mark.parametrize(
    ("vod_id", "groups", "expected"),
    [
        ("vgbc_12", None, "vgbc"),
        ("jp-3", None, "jp_major"),
        ("ubc_01", None, "ubc"),
        ("ubc_01", {"ubc": "overlay_local"}, "overlay_local"),
        ("0123", None, "other"),
    ],
)
def test_group_of(vod_id, groups, expected):
    assert stats.group_of(vod_id, groups) == expected


@pytest.mark.parametrize(
    ("changes", "flag"),
    [
        ({"left": 0, "right": 0}, "no_kos"),
        ({"left": 2, "right": 2}, "no_side_lost_3 2-2"),
        ({"left": 4, "right": 1}, "impossible_stock_count 4-1"),
        ({"left": 3, "right": 3}, "impossible_stock_count 3-3"),
        ({"timer_coverage": 0.5}, "low_timer 50%"),
        ({"damage_coverage_right": 0.6}, "low_damage_right 60%"),
        ({"stocks_coverage_left": 0.1}, "low_stocks_left 10%"),
        ({"length": 20.0}, "short 20s"),
        ({"timer_start_s": 315}, "starts_at_clock 5:15"),
        ({"timer_start_s": None}, "no_start_clock"),
        ({"meta": {"clock_continues_previous": True}}, "clock_continues_previous"),
    ],
)
def test_each_anomaly_is_flagged_alone(changes, flag):
    assert stats.game_flags(game(**changes)) == [flag]


@pytest.mark.parametrize("changes", [{}, {"left": 3, "right": 0}, {"timer_start_s": 418}, {"timer_start_s": 480}])
def test_normal_games_are_not_flagged(changes):
    assert stats.game_flags(game(**changes)) == []


@pytest.mark.parametrize(
    ("start_clock", "replay"),
    [(248, True), (239, False), (420, False), (480, False), (None, False)],  # the game before ends at 240
)
def test_a_replay_starts_above_where_the_game_before_stopped(start_clock, replay):
    assert stats.is_likely_replay(game(timer_start_s=start_clock), game()) is replay
    assert not stats.is_likely_replay(game(timer_start_s=start_clock), None)


def test_replays_are_counted_apart(tmp_path):
    replay = dict(length=25.0, left=1, right=1, timer_start_s=248, timer_end_s=242)
    second = dict(replay, timer_start_s=245, timer_end_s=241)
    write_vod(tmp_path / "out", "vgbc_01", [game(1), game(2, start=190.0, **replay), game(3, start=220.0, **second), game(4, start=300.0)])
    write_manifest(tmp_path / "out", "vgbc_01")
    s = stats.summarize(tmp_path / "out")
    t = s["totals"]
    assert (t["games"], t["likely_replays"], t["kos_in_likely_replays"], t["games_passing_three_stock_check"]) == (4, 2, 4, 2)
    assert [g["flags"][0] for g in s["flagged_games"]] == ["likely_replay"] * 2
    assert "| Three-stock check passed, without replays | 2 of 2 |" in stats.format_markdown(s)


@pytest.mark.parametrize(("t", "flags"), [(100.0, ["goes_on_after_last_stock 1x"]), (178.0, [])])
def test_a_game_cannot_go_on_after_the_last_stock(t, flags):
    data = game()
    data["ko_events_right"][-1] |= {"t": t, "stocks_after": 0}
    assert stats.game_flags(data) == flags


def test_a_reader_that_was_off_is_not_flagged_or_counted():
    off = dict.fromkeys(stats.COVERAGES)
    assert stats.game_flags(game(timer_start_s=None, **off)) == []
    assert stats.quantiles([None, None]) is None
    assert stats.quantiles([None, 0.5]) == dict.fromkeys(stats.QUANTILE_NAMES, 0.5)


def test_set_flags(tmp_path):
    out = tmp_path / "out"
    write_vod(
        out, "vgbc_01", [game()], discarded=[{"duration_s": 5.0, "ko_count": 2}], unassigned=[loss(900.0, "left")],
        localization={"mode": "full", "scale": 1.0, "frames_sampled": 40, "frames_agreed": 12},
    )  # fmt: skip
    write_manifest(out, "vgbc_01")
    s = stats.summarize(out)
    assert s["sets"][0]["flags"] == [
        "1 games, expected 2 to 5",
        "2 stock losses in discarded stretches",
        "1 stock losses outside every game",
        "only 12 of 40 localization frames agree",
    ]
    assert s["unassigned_kos"] == 1 and s["integrity_problems"] == []


def test_contradicting_files_are_reported(root, capsys):
    assert stats.summarize(root)["integrity_problems"] == []
    path = root / "vods" / "vgbc_01" / "stock_losses.jsonl"
    path.write_text("".join(path.read_text().splitlines(keepends=True)[1:]))
    write_manifest(root, "vgbc_01", total_games=99)
    problems = stats.summarize(root)["integrity_problems"]
    assert any(p.startswith("vgbc_01: 8 rows") for p in problems)
    assert any("total_games is 99, files say 8" in p for p in problems)
    assert stats.main([str(root)]) == 1
    assert "contradict each other" in capsys.readouterr().out


def test_folders_missing_from_the_manifest_still_count(root):
    write_manifest(root, "vgbc_01")
    assert stats.summarize(root)["totals"]["vods"] == 6


def test_cli_writes_both_files_and_leaves_the_dataset_alone(root, tmp_path, capsys):
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    md, js = tmp_path / "s.md", tmp_path / "s.json"
    assert stats.main([str(root), "--markdown", str(md), "--json", str(js), "--group", "bts=summit"]) == 0
    assert capsys.readouterr().out == ""
    assert json.loads(js.read_text())["groups"]["summit"]["failed"] == 1
    text = md.read_text()
    assert "| Succeeded | 4 (67%) |" in text
    assert "| crop | 2 | 0.880 to 0.960 |" in text
    assert "| egs_01 | 2 | 3:20 to 6:20 | game_end | no_side_lost_3 2-2 |" in text
    assert "HUD not found: x" in text
    assert before == {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_empty_dataset_and_wrong_folder(tmp_path, capsys):
    write_manifest(tmp_path / "out")
    assert stats.main([str(tmp_path / "out")]) == 0
    assert "| Succeeded | 0 (-) |" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        stats.main([str(tmp_path)])
    assert "no manifest.json" in capsys.readouterr().err
