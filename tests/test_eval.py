"""Tests for source-agnostic truth CSV loading, offset fitting, and 1-to-1 event matching."""

from __future__ import annotations

import numpy as np
import pytest

from smash_vl.eval.metrics import match_events_1to1, report_timer
from smash_vl.eval.truth import TimerTruth, about_offset, fit_offset


@pytest.fixture
def ref(tmp_path) -> TimerTruth:
    path = tmp_path / "truth.csv"
    path.write_text(
        "console_s,time_left\n" + "".join(f"{i / 60:.6f},{3599 - i}\n" for i in range(1200)),
        encoding="utf-8",
    )
    return TimerTruth(path)


def test_offset_fit_and_match_bounds(ref):
    t = np.arange(0, 15, 0.1)
    offset, n, low, high = fit_offset(ref, t, ref.at(t, -2.34), -2.0)
    assert abs(offset + 2.34) < 0.06 and n == len(t) and low <= offset <= high
    assert ref.at([-3, 0, 30], -2.34).tolist() == [-1, 57, -1]
    assert abs(about_offset(ref, ("0", "0:57")) + 2.5) < 0.6


def test_hand_labeled_tournament_truth_csv(tmp_path):
    path = tmp_path / "tourney.csv"
    path.write_text("video_s,timer_s\n0.0,420\n1.0,419\n2.0,418\n", encoding="utf-8")
    truth = TimerTruth(path)
    assert truth.at([0.5, 1.5, 2.0, 2.5], 0.0).tolist() == [420, 419, 418, -1]


def test_report_counts_wrong_late_and_silent_apart(ref):
    rows = [
        {"t": round(i * 0.1, 3), "field": "timer", "value": int(ref.at(i * 0.1, 0.0)), "why": "ok", "meta": {"raw": None}}
        for i in range(150)
    ]
    clean = report_timer(rows, ref, 0.0, 0.0, 15.0)["timer"]
    assert (clean["wrong"], clean["exact"], clean["coverage"], clean["exact_on_answered"]) == (0, 150, 1.0, 1.0)
    rows[5]["value"] = 12
    rows[25]["value"] = None
    rows[11]["value"] = 58 if int(ref.at(1.1, 0.0)) != 58 else 59
    got = report_timer(rows, ref, 0.0, 0.0, 15.0)["timer"]
    assert got["wrong"] == 1 and got["wrong_at"][0][1] == 12
    assert got["read"] == 149 and got["off_only_at_a_change"] == 1


def test_match_events_1to1_within_half_second():
    res = match_events_1to1(
        pred_times=[12.15, 45.4, 90.0, 120.8],
        truth_times=[12.0, 45.1, 70.0, 120.0],
        tol_s=0.5,
    )
    assert res["tp"] == 2
    assert res["fn"] == 2
    assert res["fp"] == 2
    assert res["missed_truth_t"] == [70.0, 120.0]
    assert res["extra_pred_t"] == [90.0, 120.8]
    assert res["precision"] == 0.5
    assert res["recall"] == 0.5
    assert res["median_abs_err_s"] == 0.225
