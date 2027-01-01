"""Unit tests for M3 learned tracking wired into DatasetConfig / build_dataset.

All videos and detector outputs are synthetic: no footage, game assets, or network.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import pathlib

import cv2
import numpy as np
import pytest

from smash_vl import dataset
from smash_vl.dataset import DatasetConfig, VodEntry, builder
from smash_vl.readers.learned_tracking import LearnedDetector, ModelMeta
from smash_vl.schema import read_jsonl

RED = (40, 40, 235)
BLUE = (235, 110, 40)
META = ModelMeta((160, 96), 8, ("fighter", "ledge_left", "ledge_right"), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0))


def _draw_tag(img: np.ndarray, x: float, y: float, colour: tuple[int, int, int], name: str) -> None:
    ix, iy = int(round(x)), int(round(y))
    x0, x1, y0, y1 = max(0, ix - 40), min(1280, ix + 40), max(0, iy - 42), max(0, iy - 14)
    img[y0:y1, x0:x1] = (0.45 * img[y0:y1, x0:x1]).astype(np.uint8)
    (w, _), _ = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.putText(img, name, (ix - w // 2, iy - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.fillPoly(img, [np.int32([[ix - 7, iy - 8], [ix + 7, iy - 8], [ix, iy]])], colour)


def _encode_maps(meta: ModelMeta, detections: list[tuple[str, float, float, float, float, float]]) -> np.ndarray:
    """Build a `(1, C+4, H/s, W/s)` CenterNet-style map tensor that decodes to `detections`."""
    cols, rows = meta.grid
    sx, sy = 1280.0 / cols, 720.0 / rows
    out = np.zeros((1, len(meta.classes) + 4, rows, cols), np.float32)
    class_idx = {name: i for i, name in enumerate(meta.classes)}
    for name, score, x, y, w, h in detections:
        c = min(max(int(x / sx), 0), cols - 1)
        r = min(max(int(y / sy), 0), rows - 1)
        out[0, class_idx[name], r, c] = score
        out[0, -4, r, c] = math.log(max(w / sx, 0.1))
        out[0, -3, r, c] = math.log(max(h / sy, 0.1))
        out[0, -2, r, c] = min(max(x / sx - c, 0.0), 1.0)
        out[0, -1, r, c] = min(max(y / sy - r, 0.0), 1.0)
    return out


def _make_ledge_hang_video(path: pathlib.Path, fps: int = 10, seconds: int = 6) -> pathlib.Path:
    """Synthetic 720p video where left hangs at the left ledge, jumps up, then plays neutral."""
    rng = np.random.default_rng(11)
    bg = cv2.resize(rng.integers(50, 120, (18, 32, 3), np.uint8), (1280, 720), interpolation=cv2.INTER_CUBIC)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (1280, 720))
    assert writer.isOpened()
    total = fps * seconds
    for i in range(total):
        t = i / fps
        frame = bg.copy()
        # Subtle motion so no two frames are treated as duplicates.
        cv2.circle(frame, (80 + (i * 11) % 200, 90), 8, (180, 180, 180), -1)
        # Left ledge at x=240, right ledge at x=1040, deck_y=480 (width=800).
        if t < 1.5:
            # Hanging just outside left ledge: rel_x = -1.05 -> out = +0.025, rel_y = 0.0.
            lx, ly = 220.0, 480.0
        elif t < 2.2:
            # Jump high above deck from ledge.
            frac = (t - 1.5) / 0.7
            lx = 220.0 + 180.0 * frac
            ly = 480.0 - 240.0 * frac
        else:
            # Landed and standing near center stage.
            lx, ly = 560.0, 420.0
        rx, ry = 880.0, 420.0
        _draw_tag(frame, lx, ly, RED, "Ana")
        _draw_tag(frame, rx, ry, BLUE, "Bo7")
        writer.write(frame)
    writer.release()
    return path


def test_dataset_config_m3_validation():
    cfg = DatasetConfig()
    assert cfg.m3_model is None and cfg.m3_min_score == pytest.approx(0.30)
    m3_only = DatasetConfig(use_stocks=False, m3_model="detector.onnx", m3_min_score=0.45)
    assert m3_only.m3_model == "detector.onnx" and m3_only.m3_min_score == pytest.approx(0.45)
    for bad in (0.0, -0.1, 1.05):
        with pytest.raises(ValueError, match="m3_min_score"):
            DatasetConfig(m3_min_score=bad)


def test_m3_single_pass_streaming_and_hash_only_provenance(tmp_path, monkeypatch):
    video = _make_ledge_hang_video(tmp_path / "Private Player A vs B.avi", fps=10, seconds=6)
    model_dir = tmp_path / "private_models_dir"
    model_dir.mkdir()
    model_path = model_dir / "secret_joint_detector.onnx"
    model_bytes = b"synthetic-onnx-payload-for-sha256-test"
    model_path.write_bytes(model_bytes)
    expected_sha = hashlib.sha256(model_bytes).hexdigest()

    # Track both ONNX inference count and video decode count.
    backend_calls = 0
    decode_calls = 0
    maps = _encode_maps(
        META,
        [
            ("ledge_left", 0.92, 240.0, 480.0, 48.0, 48.0),
            ("ledge_right", 0.91, 1040.0, 480.0, 48.0, 48.0),
            ("fighter", 0.88, 560.0, 420.0, 72.0, 96.0),
            ("fighter", 0.85, 880.0, 420.0, 72.0, 96.0),
        ],
    )

    def fake_backend(blob: np.ndarray) -> np.ndarray:
        nonlocal backend_calls
        backend_calls += 1
        return maps

    loaded_paths: list[tuple[pathlib.Path, float]] = []

    def fake_from_onnx(cls, path, *args, min_score=0.3, **kwargs):
        loaded_paths.append((pathlib.Path(path), min_score))
        return LearnedDetector(fake_backend, META, min_score=min_score, version=f"learned-{expected_sha[:12]}")

    orig_iter = builder.iter_sampled_frames

    def counting_iter(*args, **kwargs):
        nonlocal decode_calls
        decode_calls += 1
        return orig_iter(*args, **kwargs)

    monkeypatch.setattr(LearnedDetector, "from_onnx", classmethod(fake_from_onnx))
    monkeypatch.setattr(builder, "iter_sampled_frames", counting_iter)

    out_dir = tmp_path / "dataset_out"
    entry = VodEntry("match_m3_01", str(video), crop="0,0,1280,720")
    cfg = DatasetConfig(m3_model=model_path, m3_min_score=0.35, target_fps=10.0)
    manifest = dataset.build_dataset([entry], out_dir, cfg)

    assert manifest["succeeded"] == 1 and manifest["failed"] == 0
    assert decode_calls == 1, "video must be decoded in a single pass"
    assert len(loaded_paths) == 1 and loaded_paths[0] == (model_path, pytest.approx(0.35))
    assert 1 <= backend_calls <= 60, "shared LearnedDetector should run at most once per distinct frame"

    vod_dir = out_dir / "vods" / "match_m3_01"
    meta = json.loads((vod_dir / "vod_meta.json").read_text(encoding="utf-8"))
    assert meta["status"] == "ok"
    assert meta["m3_model_sha256"] == expected_sha
    assert meta["models"]["m3"]["sha256"] == expected_sha
    assert meta["models"]["m3"]["model_version"] == f"learned-{expected_sha[:12]}"
    assert meta["ledge_departure_events"] >= 1
    assert "ledge_departures" in meta["model_versions"]

    # Check streamed observations in observations.jsonl.gz.
    rows = list(dataset.read_observations(vod_dir / "observations.jsonl.gz"))
    assert len(rows) == meta["observations"]
    assert all(a.t <= b.t for a, b in zip(rows, rows[1:])), "observations must remain time-ordered"
    fields_seen = {r.field for r in rows}
    assert {"stage_ledges", "fighter_pos", "ledge_departure"} <= fields_seen

    stage_ok = [r for r in rows if r.field == "stage_ledges" and r.status == "ok"]
    assert len(stage_ok) >= 50
    fighter_ok = [r for r in rows if r.field == "fighter_pos" and r.value and r.value.get("stage_rel_x") is not None]
    assert {r.screen_side for r in fighter_ok} == {"left", "right"}

    ledge_obs = [r for r in rows if r.field == "ledge_departure"]
    assert len(ledge_obs) >= 1
    assert ledge_obs[0].screen_side == "left"
    assert ledge_obs[0].value["observed_option"] == "jump"

    # Also persisted to ledge_departures.jsonl for coach analytics.
    ledge_rows = read_jsonl(vod_dir / "ledge_departures.jsonl")
    assert len(ledge_rows) == len(ledge_obs) == meta["ledge_departure_events"]
    assert ledge_rows[0]["observed_option"] == "jump"

    # Strict privacy: no video or model paths/filenames reach any output file.
    forbidden = [
        b"Private Player",
        b"private_models_dir",
        b"secret_joint_detector",
        b".onnx",
        str(tmp_path).encode(),
    ]
    for path in out_dir.rglob("*"):
        if path.is_file():
            raw = path.read_bytes()
            data = gzip.decompress(raw) if path.suffix == ".gz" else raw
            assert not [bad for bad in forbidden if bad in data], f"leaked private string in {path}"


def test_m3_none_is_backwards_compatible(tmp_path):
    video = _make_ledge_hang_video(tmp_path / "plain.avi", fps=10, seconds=2)
    out_dir = tmp_path / "plain_out"
    entry = VodEntry("plain_01", str(video), crop="0,0,1280,720")
    manifest = dataset.build_dataset([entry], out_dir, DatasetConfig(target_fps=10.0))
    assert manifest["succeeded"] == 1
    vod_dir = out_dir / "vods" / "plain_01"
    assert sorted(p.name for p in vod_dir.iterdir()) == [
        "games.jsonl",
        "observations.jsonl.gz",
        "report.md",
        "stock_losses.jsonl",
        "vod_meta.json",
    ]
    meta = json.loads((vod_dir / "vod_meta.json").read_text(encoding="utf-8"))
    assert "m3_model_sha256" not in meta
    assert "m3" not in meta["models"]
    assert "ledge_departure_events" not in meta
    rows = list(dataset.read_observations(vod_dir / "observations.jsonl.gz"))
    assert not ({"stage_ledges", "fighter_pos", "ledge_departure"} & {r.field for r in rows})
