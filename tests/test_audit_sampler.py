"""Tests for sampled event + non-event audit clip export and recall/FP scoring."""

from __future__ import annotations

import gzip
import json
import pathlib

import cv2
import numpy as np
import pytest

from smash_vl.dataset.segment import GameSegment
from smash_vl.eval.audit_sampler import (
    export_audit_sheet,
    sample_vod_audit,
    score_audit_annotations,
)
from smash_vl.schema import Observation, StockLossEvent, write_jsonl


def _make_synthetic_vod(tmp_path: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    vdir = tmp_path / "vods" / "test_set_001"
    vdir.mkdir(parents=True)
    # 40-second video at 5 fps (200 frames).
    vid_path = tmp_path / "test_set_001.avi"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"MJPG"), 5.0, (160, 90))
    assert writer.isOpened()
    for i in range(200):
        writer.write(np.full((90, 160, 3), min(255, 20 + i), np.uint8))
    writer.release()

    losses = [
        StockLossEvent(
            t=10.0,
            seen_since=9.9,
            decided_t=10.4,
            screen_side="left",
            stocks_before=3,
            stocks_after=2,
            confidence=0.88,
            model_version="stock-loss-v3",
            evidence=["damage_blank", "icon_drop"],
        )
    ]
    games = [
        GameSegment(
            game_index=1,
            source_id="test_set_001",
            start_t=2.0,
            end_t=36.0,
            duration_s=34.0,
            timer_start_s=420,
            timer_end_s=386,
            ko_count=1,
            ko_events_left=losses,
            ko_events_right=[],
            timer_coverage=0.98,
            damage_coverage_left=0.92,
            damage_coverage_right=0.95,
            stocks_coverage_left=0.94,
            stocks_coverage_right=0.96,
            end_reason="gap",
        )
    ]
    write_jsonl(vdir / "games.jsonl", [g.to_dict() for g in games])
    write_jsonl(vdir / "stock_losses.jsonl", [e.to_dict() for e in losses])

    obs_rows = []
    for i in range(180):
        t = 2.0 + i * 0.2
        rem = max(0, int(round(420 - (t - 2.0))))
        obs_rows.append(
            Observation(
                frame=i, t=round(t, 3), seen_since=None, screen_side="global", field="timer",
                value=rem, confidence=0.95, status="ok", why="ok", model_version="t",
            ).to_dict()
        )
        # Create a 1.2-second low-confidence stretch around t=20..21.2 (far from KO at t=10).
        bad = 20.0 <= t <= 21.2
        obs_rows.append(
            Observation(
                frame=i, t=round(t, 3), seen_since=None, screen_side="right", field="damage_pct",
                value=None if bad else 42, confidence=0.2 if bad else 0.95,
                status="unknown" if bad else "ok", why="blur" if bad else "ok", model_version="d",
            ).to_dict()
        )
    with gzip.open(vdir / "observations.jsonl.gz", "wt", encoding="utf-8") as fh:
        for r in obs_rows:
            fh.write(json.dumps(r) + "\n")
    return vdir, vid_path


def test_audit_sampler_covers_all_four_buckets_with_game_clock(tmp_path):
    vdir, vid = _make_synthetic_vod(tmp_path)
    samples, _, summary = sample_vod_audit(vdir, seed=7)
    buckets = {s.bucket for s in samples}
    assert buckets == {"detected_event", "low_confidence", "broadcast_cut", "negative_control"}
    assert all(s.game_clock is not None and ":" in s.game_clock for s in samples)
    assert summary["games_count"] == 1

    out = tmp_path / "audit_out"
    done = export_audit_sheet(vdir, vid, out, clips=False, seed=7)
    assert done["samples"] == len(samples)
    assert done["html"].is_file() and done["manifest"].is_file()
    page = done["html"].read_text(encoding="utf-8")
    assert "detected_event" in page and "low_confidence" in page and "broadcast_cut" in page and "negative_control" in page


def test_score_audit_annotations_reports_fp_and_missed_per_game(tmp_path):
    ann = tmp_path / "annotations.jsonl"
    write_jsonl(
        ann,
        [
            {"event_id": "1", "bucket": "detected_event", "verdict": "true_event"},
            {"event_id": "2", "bucket": "detected_event", "verdict": "false_positive"},
            {"event_id": "3", "bucket": "low_confidence", "verdict": "missed_event"},
            {"event_id": "4", "bucket": "broadcast_cut", "verdict": "missed_event"},
            {"event_id": "5", "bucket": "negative_control", "verdict": "clean_non_event"},
            {"event_id": "6", "bucket": "negative_control", "verdict": None},
        ],
    )
    score = score_audit_annotations(ann, total_games=4)
    assert score["detected_precision"] == pytest.approx(0.5)
    assert score["false_positives_per_game"] == pytest.approx(0.25)
    assert score["missed_events_found"] == 2
    assert score["missed_events_per_game"] == pytest.approx(0.5)
    assert score["missed_by_bucket"] == {"low_confidence": 1, "broadcast_cut": 1, "negative_control": 0}
    assert score["unreviewed"] == 1
