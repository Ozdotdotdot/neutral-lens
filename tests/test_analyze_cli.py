"""Unit and end-to-end synthetic tests for `neutral-lens` CLI (`analyze`, `coach --fmt html`, `build-dataset --m3-model`).

All videos, models, and observations are synthetic: no footage, game assets, or network.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import pathlib

import cv2
import numpy as np
import pytest
from test_dataset import D_LAYOUT, ICONS, T_LAYOUT, game_picture, write_video
from test_dataset_builder import BLUE, META, RED, _draw_tag, _encode_maps
from test_stage_control_coaching import CENTER, CORNER, OFF, Match, hang

from smash_vl import cli
from smash_vl.dataset.builder import _VOD_ID
from smash_vl.geometry import ScreenGeometry
from smash_vl.readers import damage, timer
from smash_vl.readers.learned_tracking import LearnedDetector
from smash_vl.schema import write_jsonl


def _make_full_models(folder: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    """Calibrate tiny timer & damage template readers on full-frame 1280x720 synthetic HUD pictures."""
    geometry = ScreenGeometry.full()
    side = damage.side_layout(D_LAYOUT, "left")
    rois, crops = [], []
    clocks = [83, 125, 194, 260, 307, 359, 478, 536]
    percents = [0, 7, 18, 29, 36, 45, 52, 63, 74, 81, 90, 107, 123, None]
    for i, percent in enumerate(percents):
        shown = {"left": percent, "right": percent}
        picture = game_picture(40 * i, clocks[i % 8], shown, dict.fromkeys(ICONS, 3))
        rois.append(timer.region(picture, geometry.roi_matrix(T_LAYOUT, picture.shape), T_LAYOUT))
        crops.append(damage.crop_side(picture, geometry.roi_matrix(side, picture.shape), side))
    t_path, d_path = folder / "timer.npz", folder / "damage.npz"
    labels = [clocks[i % 8] for i in range(len(rois))]
    timer.TimerReader(*timer.examples(rois, labels, T_LAYOUT), T_LAYOUT, 0.6, 0.02, 0.6).save(t_path)
    damage.DamageReader(*damage.examples(crops, percents, D_LAYOUT), D_LAYOUT).save(d_path)
    return t_path, d_path


def _make_one_game_video(path: pathlib.Path, *, with_tags: bool = False, fps: int = 10) -> pathlib.Path:
    """Synthetic 20 s full-frame 720p single-game match with 4 stock losses and GAME! banner."""
    kos = [("right", 4.0), ("left", 8.0), ("right", 12.0), ("right", 17.5)]
    ended = 18.2
    frames = []
    for i in range(20 * fps):
        t = i / fps
        percents, stocks = {}, {}
        for side in ICONS:
            mine = [k for s, k in kos if s == side]
            stocks[side] = 3 - sum(t >= k + 0.2 - 1e-6 for k in mine)
            fallen = [k for k in mine if k <= t + 1e-6]
            back = fallen[-1] + 2.0 if fallen else 0.0
            percents[side] = None if t < back - 1e-6 else 14 * int(t - back)
        pic = game_picture(i, int(420 - min(t, ended)), percents, stocks, ended=t >= ended)
        if with_tags:
            # Left hangs at left ledge for t in [0.5, 2.0), jumps up [2.0, 2.7), then controls center.
            if 0.5 <= t < 2.0:
                lx, ly = 220.0, 480.0
            elif 2.0 <= t < 2.7:
                frac = (t - 2.0) / 0.7
                lx, ly = 220.0 + 180.0 * frac, 480.0 - 240.0 * frac
            else:
                lx, ly = 640.0, 420.0
            # Right is mostly in the right corner / offstage before its KOs.
            if 10.0 <= t < 12.0 or 15.5 <= t < 17.5:
                rx, ry = 1090.0, 490.0  # offstage right
            else:
                rx, ry = 940.0, 420.0  # right corner
            _draw_tag(pic, lx, ly, RED, "Ana")
            _draw_tag(pic, rx, ry, BLUE, "Bo7")
        frames.append(pic)
    return write_video(path, frames, fps=fps, size=(1280, 720))


# ------------------------------------------------------------------ parser & helpers


def test_parser_prog_and_subcommands():
    parser = cli.build_parser()
    assert parser.prog == "neutral-lens"

    ds_args = parser.parse_args(["build-dataset", "vods.json", "out", "--m3-model", "m.onnx", "--m3-min-score", "0.42"])
    assert (ds_args.cmd, ds_args.m3_model, ds_args.m3_min_score) == ("build-dataset", "m.onnx", pytest.approx(0.42))

    ds_default = parser.parse_args(["build-dataset", "vods.json", "out"])
    assert ds_default.m3_model is None and ds_default.m3_min_score == pytest.approx(0.30)

    coach_args = parser.parse_args(["coach", "vod_dir", "--fmt", "html"])
    assert (coach_args.cmd, coach_args.fmt) == ("coach", "html")

    an_args = parser.parse_args(["analyze", "clip.mp4", "-o", "out_dir", "--m3-model", "j.onnx", "--ask", "early KOs"])
    assert (an_args.cmd, an_args.video, an_args.out_dir, an_args.m3_model, an_args.fmt, an_args.ask) == (
        "analyze",
        "clip.mp4",
        "out_dir",
        "j.onnx",
        "all",
        "early KOs",
    )
    assert an_args.m3_min_score == pytest.approx(0.30)
    assert an_args.target_fps == pytest.approx(15.0)
    assert an_args.localize_samples == 40
    assert an_args.layout == "clean-1v1"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("game_01", "game_01"),
        ("My Match (Game 1)!", "My_Match_Game_1"),
        (".hidden", "hidden"),
        ("...", "match"),
        ("___", "match"),
        ("-_4xLvBcX7k", "-_4xLvBcX7k"),
        ("a" * 200, "a" * 128),
    ],
)
def test_sanitize_vod_id(raw, expected):
    got = cli._sanitize_vod_id(raw)
    assert got == expected
    assert _VOD_ID.fullmatch(got)


def test_build_dataset_cli_wires_m3_flags(monkeypatch, capsys):
    captured = {}

    def fake_build(manifest, out_dir, cfg, *, overwrite=False):
        captured["manifest"] = manifest
        captured["out_dir"] = out_dir
        captured["cfg"] = cfg
        captured["overwrite"] = overwrite
        return {"total_vods": 1, "succeeded": 1, "failed": 0, "skipped_unlocalized": 0, "total_games": 1, "total_kos": 3, "total_gameplay_hours": 0.05, "errors": []}

    monkeypatch.setattr(cli, "build_dataset", fake_build)
    cli.main(["build-dataset", "m.json", "out", "--m3-model", "joint.onnx", "--m3-min-score", "0.37", "--overwrite"])
    assert captured["cfg"].m3_model == "joint.onnx"
    assert captured["cfg"].m3_min_score == pytest.approx(0.37)
    assert captured["overwrite"] is True
    payload = json.loads(capsys.readouterr().out)
    assert payload["succeeded"] == 1


# ------------------------------------------------------------------ coach --fmt html


def test_coach_fmt_html_includes_stage_control_and_spatial_sections(tmp_path, capsys):
    folder = tmp_path / "set_spatial"
    folder.mkdir()
    left = [(0, CENTER), (8, CORNER), (12, CENTER), (18, OFF), (20.1, None), (22, CENTER)]
    right = [(0, CORNER), (6, CENTER), (26, CORNER), (30.1, CENTER)]
    match = Match(left, right, damage={"left": [(9, 20), (19, 60)], "right": [(27, 90)]}, losses=[(20, "left"), (30, "right")])
    rows = sorted([*match.hud(), *match.tracking()], key=lambda r: r.t)
    with gzip.open(folder / "observations.jsonl.gz", "wt", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r.to_dict()) + "\n" for r in rows)
    write_jsonl(folder / "stock_losses.jsonl", match.events)
    write_jsonl(folder / "games.jsonl", [match.segment()])
    write_jsonl(folder / "ledge_departures.jsonl", [hang(3, 4)])

    out_html = tmp_path / "brief.html"
    cli.main(["coach", str(folder), "--fmt", "html", "--out", str(out_html)])
    page = out_html.read_text(encoding="utf-8")
    assert page.startswith("<!doctype html>")
    assert "<h2>Stage control</h2>" in page
    assert "<th>Closer to center</th>" in page
    assert "Where each stock was lost:" in page
    assert "<h2>Ledge departures</h2>" in page
    assert "<script" not in page

    # Stdout HTML mode matches file output.
    cli.main(["coach", str(folder), "--fmt", "html"])
    assert capsys.readouterr().out == page

    # --ask works in json, html, and markdown modes.
    cli.main(["coach", str(folder), "--ask", "Who had better stage control?", "--fmt", "json"])
    ans_json = json.loads(capsys.readouterr().out)
    assert ans_json["intent"] == "stage_control" and ans_json["answered"] is True and ans_json["statements"]

    cli.main(["coach", str(folder), "--ask", "Where did left lose stocks?", "--fmt", "html"])
    ans_html = capsys.readouterr().out
    assert "<!doctype html>" in ans_html and "offstage" in ans_html


# ------------------------------------------------------------------ analyze end-to-end


def test_analyze_end_to_end_without_m3(tmp_path, capsys):
    timer_model, damage_model = _make_full_models(tmp_path)
    video = _make_one_game_video(tmp_path / "Secret Player Match!.avi", with_tags=False, fps=10)
    out_dir = tmp_path / "out_no_m3"

    cli.main(
        [
            "analyze",
            str(video),
            "--out-dir",
            str(out_dir),
            "--vod-id",
            "clean_match_1",
            "--timer-model",
            str(timer_model),
            "--damage-model",
            str(damage_model),
            "--crop",
            "0,0,1280,720",
            "--target-fps",
            "10",
        ]
    )
    stdout = capsys.readouterr().out
    vod_dir = out_dir / "vods" / "clean_match_1"
    for name in ("coaching.md", "coaching.html", "coaching.json"):
        assert (vod_dir / name).is_file()
        assert str(vod_dir / name) in stdout
    assert "Analyzed `clean_match_1`: 1 game(s)" in stdout

    md_text = (vod_dir / "coaching.md").read_text(encoding="utf-8")
    html_text = (vod_dir / "coaching.html").read_text(encoding="utf-8")
    json_data = json.loads((vod_dir / "coaching.json").read_text(encoding="utf-8"))
    meta = json.loads((vod_dir / "vod_meta.json").read_text(encoding="utf-8"))

    assert "# Coaching brief: `clean_match_1`" in md_text
    assert "<!doctype html>" in html_text and "<h2>Stock losses</h2>" in html_text
    assert json_data["vod_id"] == "clean_match_1" and len(json_data["games"]) == 1
    assert "stage_control" not in json_data
    assert "m3_model_sha256" not in meta

    # Privacy: source video path and filename never leak into vod_meta or coaching outputs.
    for blob in (md_text, html_text, json.dumps(json_data), json.dumps(meta)):
        assert "Secret Player" not in blob
        assert str(tmp_path) not in blob

    # Single-format stdout & --out & --ask reuse existing processed VOD cleanly.
    custom_html = tmp_path / "single.html"
    cli.main(
        [
            "analyze",
            str(video),
            "--out-dir",
            str(out_dir),
            "--vod-id",
            "clean_match_1",
            "--timer-model",
            str(timer_model),
            "--damage-model",
            str(damage_model),
            "--crop",
            "0,0,1280,720",
            "--target-fps",
            "10",
            "--fmt",
            "html",
            "--out",
            str(custom_html),
        ]
    )
    assert custom_html.read_text(encoding="utf-8") == html_text

    cli.main(
        [
            "analyze",
            str(video),
            "--out-dir",
            str(out_dir),
            "--vod-id",
            "clean_match_1",
            "--timer-model",
            str(timer_model),
            "--damage-model",
            str(damage_model),
            "--crop",
            "0,0,1280,720",
            "--target-fps",
            "10",
            "--fmt",
            "json",
            "--ask",
            "stock_losses",
        ]
    )
    asked = json.loads(capsys.readouterr().out)
    assert asked["intent"] == "stock_losses" and asked["answered"] is True and asked["statements"]


def test_analyze_end_to_end_with_mocked_m3(tmp_path, monkeypatch, capsys):
    timer_model, damage_model = _make_full_models(tmp_path)
    video = _make_one_game_video(tmp_path / "Private Set Clip.avi", with_tags=True, fps=10)
    model_dir = tmp_path / "private_m3_weights"
    model_dir.mkdir()
    m3_path = model_dir / "joint_5stage.onnx"
    m3_bytes = b"mock-m3-onnx-bytes-for-cli-test"
    m3_path.write_bytes(m3_bytes)
    expected_sha = hashlib.sha256(m3_bytes).hexdigest()

    maps = _encode_maps(
        META,
        [
            ("ledge_left", 0.93, 240.0, 480.0, 48.0, 48.0),
            ("ledge_right", 0.92, 1040.0, 480.0, 48.0, 48.0),
            ("fighter", 0.87, 640.0, 420.0, 72.0, 96.0),
            ("fighter", 0.84, 940.0, 420.0, 72.0, 96.0),
        ],
    )

    def fake_from_onnx(cls, path, *args, min_score=0.3, **kwargs):
        return LearnedDetector(lambda blob: maps, META, min_score=min_score, version=f"learned-{expected_sha[:12]}")

    monkeypatch.setattr(LearnedDetector, "from_onnx", classmethod(fake_from_onnx))

    out_dir = tmp_path / "out_with_m3"
    cli.main(
        [
            "analyze",
            str(video),
            "--out-dir",
            str(out_dir),
            "--vod-id",
            "m3_match_1",
            "--timer-model",
            str(timer_model),
            "--damage-model",
            str(damage_model),
            "--m3-model",
            str(m3_path),
            "--crop",
            "0,0,1280,720",
            "--target-fps",
            "10",
            "--ask",
            "Who had better stage control?",
        ]
    )
    stdout = capsys.readouterr().out
    assert "Analyzed `m3_match_1`: 1 game(s)" in stdout
    assert "Stage control: tracked" in stdout
    assert "# stage_control: Who had better stage control?" in stdout
    assert "left had the better stage control" in stdout

    vod_dir = out_dir / "vods" / "m3_match_1"
    html_text = (vod_dir / "coaching.html").read_text(encoding="utf-8")
    md_text = (vod_dir / "coaching.md").read_text(encoding="utf-8")
    json_data = json.loads((vod_dir / "coaching.json").read_text(encoding="utf-8"))
    meta = json.loads((vod_dir / "vod_meta.json").read_text(encoding="utf-8"))

    assert "<!doctype html>" in html_text
    assert "<h2>Stage control</h2>" in html_text
    assert "Where each stock was lost:" in html_text
    assert "<h2>Ledge departures</h2>" in html_text
    assert "## Stage control" in md_text
    assert json_data["stage_control"]["available"] is True
    assert "stage_control" in json_data["facts"]
    assert meta["m3_model_sha256"] == expected_sha
    assert meta["ledge_departure_events"] >= 1

    # Strict privacy check across all written artifacts.
    for blob in (md_text, html_text, json.dumps(json_data), json.dumps(meta)):
        for secret in ("Private Set Clip", "private_m3_weights", "joint_5stage", ".onnx", str(tmp_path)):
            assert secret not in blob


def test_analyze_rejects_conflicting_flags(tmp_path):
    with pytest.raises(SystemExit, match="at most one"):
        cli.main(["analyze", "x.mp4", "--crop", "0,0,10,10", "--corners", "c.txt"])
    with pytest.raises(SystemExit, match="--out cannot be used"):
        cli.main(["analyze", "x.mp4", "--fmt", "all", "--out", str(tmp_path / "r.html")])


def test_propose_inputs_cli_wiring_and_broadcast_profile(tmp_path, monkeypatch, capsys):
    from smash_vl.m3 import inverse_dynamics as idm
    from smash_vl.readers.broadcast_profile import BroadcastProfile, ExclusionZone

    prof = BroadcastProfile(
        mode="crop",
        crop=(0.0, 0.0, 1280.0, 720.0),
        exclude_zones=(ExclusionZone(10.0, 10.0, 110.0, 110.0, kind="logo", label="evt"),),
    )
    prof_path = prof.save(tmp_path / "bp.json")
    fake_m3 = tmp_path / "m3.onnx"
    fake_prop = tmp_path / "prop.onnx"
    fake_m3.write_bytes(b"m3")
    fake_prop.write_bytes(b"prop")
    out_jsonl = tmp_path / "proposals.jsonl"

    captured = {}
    monkeypatch.setattr(LearnedDetector, "from_onnx", classmethod(lambda cls, p, min_score=0.3: "FAKE_DET"))
    monkeypatch.setattr(idm.ProposalModel, "from_onnx", classmethod(lambda cls, p: "FAKE_PROP"))

    class FakeReader:
        def __init__(self, geom, *, fighters, stage, exclude_zones=()):
            captured["geom_mode"] = geom.mode
            captured["exclude_zones"] = exclude_zones

    monkeypatch.setattr("smash_vl.readers.learned_tracking.HybridTrackingReader", FakeReader)

    def fake_propose(video, reader, model, *, source_id, sample_fps, placement, top_k):
        captured["source_id"] = source_id
        captured["ledge_x"] = placement.ledge_x
        captured["top_k"] = top_k
        return idm.VideoProposals(
            proposals=[],
            abstentions=[idm.Abstention(source_id=source_id, frame=0, t=0.0, seat=0, abstained="fighter_unknown", window_mode="offline_vod")],
        )

    monkeypatch.setattr(idm, "propose_from_video", fake_propose)

    cli.main(
        [
            "propose-inputs",
            str(tmp_path / "match.mp4"),
            "--m3-model",
            str(fake_m3),
            "--proposal-model",
            str(fake_prop),
            "--broadcast-profile",
            str(prof_path),
            "--ledge-x",
            "93.67",
            "--top-k",
            "7",
            "--out",
            str(out_jsonl),
        ]
    )
    summary = json.loads(capsys.readouterr().out)
    assert summary["asked"] == 1 and summary["written_rows"] == 1
    assert out_jsonl.is_file()
    assert captured["geom_mode"] == "crop"
    assert captured["exclude_zones"] == prof.exclude_zones
    assert captured["ledge_x"] == pytest.approx(93.67)
    assert captured["top_k"] == 7
