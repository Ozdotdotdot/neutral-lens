"""Tests for per-broadcast calibration profiles, static overlay detection, and tracker exclusion masking."""

from __future__ import annotations

import ast
import json
import pathlib

import cv2
import numpy as np
import pytest

from smash_vl import cli
from smash_vl.readers.broadcast_profile import (
    BROADCAST_PROFILE_FORMAT,
    BroadcastProfile,
    ExclusionZone,
    detect_static_overlay_zones,
    infer_broadcast_profile,
    mask_excluded_hsv,
    render_preview_sheet,
)
from smash_vl.readers.learned_tracking import HybridFighterTracker
from smash_vl.readers.tracking import FighterTracker, MarkerDetection, StageGeometry


def _moving_game_frames(n: int = 10, *, with_logo: bool = True) -> list[np.ndarray]:
    """Synthetic canonical 1280x720 frames where camera/stage shifts every frame, with an optional static corner logo."""
    rng = np.random.default_rng(7)
    frames: list[np.ndarray] = []
    for k in range(n):
        # Dynamic sky + shifting stage blocks so real scene pixels change across frames.
        pic = np.zeros((720, 1280, 3), dtype=np.uint8)
        pic[:, :, 0] = np.clip(60 + 18 * k, 0, 255)
        pic[:, :, 1] = np.clip(80 + 12 * ((k * 3) % 7), 0, 255)
        pic[:, :, 2] = np.clip(40 + 15 * ((k * 5) % 6), 0, 255)
        shift = k * 35
        cv2.rectangle(pic, (220 + (shift % 140), 420), (880 + (shift % 140), 520), (95, 130, 110), -1)
        noise = rng.integers(0, 24, size=(720, 1280, 3), dtype=np.uint8)
        pic = cv2.add(pic, noise)
        # Simulated HUD panel at bottom (must stay protected, never excluded).
        cv2.rectangle(pic, (340, 600), (540, 690), (30, 30, 210), -1)
        cv2.putText(pic, "42%", (380, 665), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)
        # Optional static round red event logo in top-left border (x=40..130, y=35..125).
        if with_logo:
            cv2.circle(pic, (85, 80), 40, (25, 25, 225), -1)
            cv2.circle(pic, (85, 80), 32, (240, 240, 240), 3)
            cv2.putText(pic, "EVT", (60, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        frames.append(pic)
    return frames


def test_detect_static_overlay_zones_finds_corner_logo_and_protects_hud():
    frames = _moving_game_frames(10, with_logo=True)
    zones, notes = detect_static_overlay_zones(frames)
    assert zones, notes
    # Must cover the corner logo center (85, 80).
    assert any(z.contains(85.0, 80.0) for z in zones), zones
    # Must NEVER cover the standard bottom HUD panel (440, 645) or center stage (640, 360).
    assert not any(z.contains(440.0, 645.0) for z in zones), zones
    assert not any(z.contains(640.0, 360.0) for z in zones), zones


def test_detect_static_overlay_zones_clean_on_plain_moving_gameplay_and_abstains_on_frozen():
    clean = _moving_game_frames(10, with_logo=False)
    zones, _ = detect_static_overlay_zones(clean)
    assert zones == ()

    # Identical frozen frames must be deduplicated -> abstains cleanly instead of masking the whole screen.
    frozen = [clean[0].copy() for _ in range(10)]
    zones_frozen, notes = detect_static_overlay_zones(frozen)
    assert zones_frozen == ()
    assert any("skipped" in n for n in notes)


def test_broadcast_profile_roundtrip_and_preview_sheet(tmp_path):
    profile = BroadcastProfile(
        mode="overlay",
        crop=(100.0, 40.0, 960.0, 540.0),
        scale=0.75,
        confidence=0.92,
        exclude_zones=(
            ExclusionZone(20.0, 20.0, 140.0, 140.0, kind="logo", label="corner_badge"),
            ExclusionZone(1020.0, 380.0, 1260.0, 620.0, kind="webcam", label="player_cam"),
        ),
        notes=("verified from 4-frame sheet",),
    )
    out_json = profile.save(tmp_path / "profile.json")
    loaded = BroadcastProfile.load(out_json)
    assert loaded == profile
    assert loaded.format == BROADCAST_PROFILE_FORMAT
    assert loaded.geometry().mode == "crop"
    assert loaded.is_excluded(80.0, 80.0)
    assert loaded.is_excluded(1100.0, 500.0)
    assert not loaded.is_excluded(640.0, 360.0)

    frames = _moving_game_frames(6, with_logo=True)
    sheet_path = render_preview_sheet([(k * 5.0, pic) for k, pic in enumerate(frames)], profile, tmp_path / "preview.png")
    sheet = cv2.imread(str(sheet_path))
    assert sheet is not None and sheet.shape == (720, 1280, 3)


def test_fighter_tracker_and_hybrid_tracker_respect_exclude_zones():
    # Build a frame with a bright red ring in the top-left corner (logo) AND a real red ring at top-right (real bubble).
    pic = np.full((720, 1280, 3), 40, dtype=np.uint8)
    # Logo ring at (80, 80) — thin radius-42 ring matching real bubble geometry
    cv2.circle(pic, (80, 80), 42, (30, 30, 235), 4)
    cv2.circle(pic, (80, 80), 30, (200, 180, 180), -1)
    # Real off-screen bubble at (1190, 220)
    cv2.circle(pic, (1190, 220), 42, (30, 30, 235), 4)
    cv2.circle(pic, (1190, 220), 30, (200, 180, 180), -1)

    zone = ExclusionZone(25.0, 25.0, 135.0, 135.0, kind="logo", label="red_logo")
    hsv = cv2.cvtColor(pic, cv2.COLOR_BGR2HSV)
    masked = mask_excluded_hsv(hsv, (zone,))
    assert int(masked[25:135, 25:135].sum()) == 0
    assert int(masked[175:265, 1145:1235].sum()) > 0

    tracker = FighterTracker(follow_bodies=False, exclude_zones=(zone,))
    # Single-frame detection (`t=None`): logo masked out, real bubble found.
    found_single = tracker.detect(pic)
    assert all(not zone.contains(d.x, d.y) for d in found_single)
    assert any(d.kind == "bubble" and abs(d.x - 1190.0) < 15.0 for d in found_single)
    # Temporal sequence (`OverlayGuard` active): bubble opens after a moving background frame.
    bg = np.full((720, 1280, 3), 90, dtype=np.uint8)
    cv2.circle(bg, (80, 80), 42, (30, 30, 235), 4)
    tracker.detect(bg, t=0.0)
    found = tracker.detect(pic, t=0.1)
    assert all(not zone.contains(d.x, d.y) for d in found)
    # Excluding the logo must NOT stop the real off-screen bubble elsewhere from being found.
    assert any(d.kind == "bubble" and abs(d.x - 1190.0) < 15.0 for d in found)

    # HybridFighterTracker must filter learned fighter peaks inside webcam/chat exclude_zones.
    cam_zone = ExclusionZone(1000.0, 350.0, 1270.0, 620.0, kind="webcam", label="webcam")
    fake_peaks = [
        MarkerDetection(1120.0, 480.0, None, "body", 0.95, 0.0, 80.0, "learned"),  # inside webcam -> ignored
        MarkerDetection(500.0, 380.0, None, "body", 0.90, 0.0, 80.0, "learned"),   # on stage -> kept
    ]
    hyb = HybridFighterTracker(lambda _pic: list(fake_peaks), exclude_zones=(cam_zone,))
    assert hyb.tags.exclude_zones == (cam_zone,)
    # Prime left tag once so hidden branch runs on next frame.
    stage = StageGeometry.unknown()
    for i in range(4):
        hyb.push(i / 15.0, pic, stage, found=[MarkerDetection(500.0, 340.0, "left", "tag", 0.9, 0.9, 14.0)])
    # Now hide tag: only the stage body at (500, 380) may be considered, never the webcam peak at (1120, 480).
    out = hyb.push(5 / 15.0, pic, stage, found=[])
    left_obs = out["left"][0]
    if left_obs is not None:
        assert not cam_zone.contains(left_obs.x, left_obs.y)


def test_profile_broadcast_cli_end_to_end(tmp_path, capsys):
    video_path = tmp_path / "sample.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (1280, 720))
    frames = _moving_game_frames(12, with_logo=True)
    for pic in frames:
        for _ in range(3):
            writer.write(pic)
    writer.release()

    out_json = tmp_path / "bp.json"
    out_png = tmp_path / "bp_preview.png"
    cli.main(
        [
            "profile-broadcast",
            str(video_path),
            "--crop",
            "0,0,1280,720",
            "--samples",
            "10",
            "--out",
            str(out_json),
            "--preview",
            str(out_png),
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["format"] == BROADCAST_PROFILE_FORMAT
    assert out_json.is_file() and out_png.is_file()
    loaded = BroadcastProfile.load(out_json)
    assert any(z.contains(85.0, 80.0) for z in loaded.exclude_zones)


def test_dataset_builder_broadcast_profile_provenance(tmp_path):
    from smash_vl.dataset.builder import DatasetConfig, Models, VodEntry, _locate, _without_names

    profile = BroadcastProfile(
        mode="overlay",
        crop=(120.0, 40.0, 960.0, 540.0),
        scale=0.75,
        confidence=0.95,
        exclude_zones=(ExclusionZone(10.0, 10.0, 120.0, 120.0, kind="logo", label="evt"),),
    )
    prof_path = profile.save(tmp_path / "secret_stream_profile.json")
    cfg = DatasetConfig(broadcast_profile=prof_path)
    models = Models.load(cfg)
    assert models.broadcast_profile == profile
    assert "broadcast_profile" in models.provenance
    assert "sha256" in models.provenance["broadcast_profile"]
    # Provenance must store format + sha256 only, never the local path.
    assert "secret_stream_profile" not in json.dumps(models.provenance)

    entry = VodEntry(vod_id="v01", path_or_url=str(tmp_path / "fake.mp4"))
    geom, loc_meta = _locate(entry, tmp_path / "fake.mp4", cfg, models.broadcast_profile)
    assert geom is not None and geom.mode == "crop"
    assert loc_meta["origin"] == "broadcast_profile"
    assert loc_meta["exclude_zones"] == 1

    redacted = _without_names(f"failed reading {prof_path}", entry, None, config=cfg)
    assert "secret_stream_profile" not in redacted


def test_broadcast_profile_reader_isolation():
    src = pathlib.Path("src/smash_vl/readers/broadcast_profile.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    forbidden = ("smash_vl.eval", "smash_vl.m3", "torch", "ultralytics", "mgpt_py")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not any(alias.name == f or alias.name.startswith(f + ".") for f in forbidden)
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not any(node.module == f or node.module.startswith(f + ".") for f in forbidden)
