"""Synthetic tests for the M3 evaluation harness and the training-set exporter."""

import csv
import json
import subprocess

import cv2
import numpy as np
import pytest

from smash_vl.eval import review_clips
from smash_vl.geometry import ScreenGeometry
from smash_vl.m3 import eval_m3, pseudo_label
from smash_vl.m3.eval_m3 import (
    LedgeTruth,
    TrueDeparture,
    evaluate_fighter_tracking,
    evaluate_ledge_departures,
    evaluate_stage_ledges,
    fighter_truth,
    load_m3_truth,
    load_review_annotations,
    match_in_time,
    stage_truth,
    world_to_screen,
)
from smash_vl.m3.pseudo_label import (
    ConsensusRules,
    Label,
    VodSource,
    ZoomConfig,
    assign_splits,
    check_splits,
    close_zoom,
    export_training_set,
    fighter_label,
    judge,
    ledge_label,
    mask_tags,
    read_gold_labels,
    yolo_lines,
)
from smash_vl.readers.ledge import OPTIONS, OUTCOMES, LedgeDepartureEvent
from smash_vl.readers.tracking import STAGE_VERSION, detect_tags
from smash_vl.schema import Observation, StockLossEvent, write_jsonl

FPS = 30.0


def fighter(t, side, at, *, offscreen=False, source_id=None):
    value = None if at is None else {"x": at[0], "y": at[1], "offscreen": offscreen}
    status = "ok" if at else "unknown"
    return Observation(0, t, None, side, "fighter_pos", value, 0.9, status, "", "any-tracker", source_id=source_id)


def stage(t, corners, source_id=None):
    value = None if corners is None else {"left_ledge": list(corners[0]), "right_ledge": list(corners[1])}
    return Observation(0, t, None, "global", "stage_ledges", value, 0.9, "ok", "", "any-tracker", source_id=source_id)


def times(n, fps=FPS):
    return [round(k / fps, 3) for k in range(n)]


# -------------------------------------------------------------------------- fighters


def test_fighter_coverage_and_pck_are_exact():
    truth = [fighter_truth(t, s, (x, 300)) for t in times(10) for s, x in (("left", 200), ("right", 900))]
    pred = []
    for k, t in enumerate(times(10)):
        # P1: six exact, one 15 px off, one 30 px off, one 100 px off, one unknown.
        off = [0, 0, 0, 0, 0, 0, 15, 30, 100, None][k]
        pred.append(fighter(t, "left", None if off is None else (200, 300 + off)))
        if k < 5:  # P2: rows are missing altogether for the second half.
            pred.append(fighter(t, "right", (900, 300)))
    got = evaluate_fighter_tracking(truth, pred)
    left, right = got["left"], got["right"]
    assert (left["frames"], left["answered"], left["coverage"]) == (10, 9, 0.9)
    assert left["pck_15_answered"] == pytest.approx(7 / 9) and left["pck_15_all"] == 0.7
    assert left["pck_30_answered"] == pytest.approx(8 / 9) and left["pck_30_all"] == 0.8
    assert left["median_px"] == 0.0
    assert right["coverage"] == 0.5 and right["pck_15_answered"] == 1.0 and right["pck_15_all"] == 0.5
    assert got["both"]["coverage"] == 0.7
    assert got["close_zoom"] is None  # nobody gave the true stage width
    nothing = evaluate_fighter_tracking(truth, [])["both"]
    assert nothing["coverage"] == 0.0 and nothing["pck_15_answered"] is None and nothing["median_px"] is None


def test_answers_for_absent_fighters_and_bubbles():
    truth = [fighter_truth(0.0, "left", None), fighter_truth(0.1, "left", None), fighter_truth(0.2, "left", (5, 5))]
    truth.append(fighter_truth(0.3, "left", None, status="unknown"))  # the labeller could not tell
    pred = [fighter(0.0, "left", (100, 100)), fighter(0.1, "left", (40, 40), offscreen=True)]
    pred += [fighter(0.2, "left", (5, 5), offscreen=True), fighter(0.3, "left", (1, 1))]
    got = evaluate_fighter_tracking(truth, pred)
    assert got["false_answers"] == 1 and got["offscreen_answers"] == 1
    assert got["left"]["frames"] == 1 and got["left"]["coverage"] == 0.0


def test_swaps_are_found_in_and_after_a_crossing():
    ts = times(61)
    p1 = [(400 + 8 * k, 300) for k in range(61)]
    p2 = [(880 - 8 * k, 300) for k in range(61)]
    truth = [fighter_truth(t, s, p[k]) for k, t in enumerate(ts) for s, p in (("left", p1), ("right", p2))]
    right = [fighter(t, s, p[k]) for k, t in enumerate(ts) for s, p in (("left", p1), ("right", p2))]
    good = evaluate_fighter_tracking(truth, right)
    assert good["both"]["swaps"] == 0 and good["crossing"]["windows"] == 1
    # |x1 - x2| = |16 k - 480| < 80 for k = 26..34, and at k = 30 both stand on one spot.
    assert good["crossing"]["frames"] == 18 and good["crossing"]["swap_checked"] == 16
    assert good["crossing"]["windows_with_swap"] == 0

    swapped = []
    for k, t in enumerate(ts):
        a, b = (p2, p1) if k >= 30 else (p1, p2)  # never recovers
        swapped += [fighter(t, "left", a[k]), fighter(t, "right", b[k])]
    bad = evaluate_fighter_tracking(truth, swapped)
    assert bad["crossing"]["swaps"] == 8 and bad["crossing"]["swap_rate"] == 0.5
    assert bad["crossing"]["windows_with_swap"] == 1
    assert bad["after_crossing"]["swap_rate"] == 1.0 and bad["after_crossing"]["frames"] == 30
    assert bad["both"]["swaps"] == 60  # k = 31..60, both sides
    # Lost, but not on the opponent: an error, not a swap.
    lost = [fighter(t, "left", (p1[k][0], 600)) for k, t in enumerate(ts)]
    assert evaluate_fighter_tracking(truth, lost)["left"]["swaps"] == 0


def test_close_zoom_uses_the_true_width():
    ts = times(20)
    truth = [fighter_truth(t, "left", (600, 300)) for t in ts]
    widths = [stage_truth(t, (100, 500), (1000, 500)) for t in ts[:10]]
    widths += [stage_truth(t, None, None, width=1500) for t in ts[10:18]]
    pred = [fighter(t, "left", (600, 300) if k < 10 else (620, 300) if k < 14 else None) for k, t in enumerate(ts)]
    got = evaluate_fighter_tracking(truth, pred, stage=widths)
    assert got["wide_view"]["coverage"] == 1.0 and got["wide_view"]["pck_15_all"] == 1.0
    assert got["close_zoom"]["frames"] == 8 and got["close_zoom"]["coverage"] == 0.5
    assert got["close_zoom"]["median_px"] == 20.0 and got["width_unknown"] == 2
    claimed = [stage(t, ((0, 500), (1200, 500))) for t in ts]
    for row in claimed:
        row.model_version = STAGE_VERSION
    with pytest.raises(ValueError, match="must not come from"):
        evaluate_fighter_tracking(truth, pred, stage=claimed)


def test_dense_truth_does_not_punish_a_slower_video():
    truth = [fighter_truth(t, "left", (10 * k, 0)) for k, t in enumerate(times(120, 60.0))]
    pred = [fighter(t, "left", (20 * k, 0)) for k, t in enumerate(times(60, 30.0))]
    got = evaluate_fighter_tracking(truth, pred)["left"]
    assert got["frames"] == 60 and got["coverage"] == 1.0 and got["median_px"] == 0.0
    # Skipping hard pictures is not a way out: their truth stays, unanswered.
    assert evaluate_fighter_tracking(truth, pred[:30])["left"]["coverage"] < 0.4


def test_videos_never_mix():
    truth = [fighter_truth(0.0, "left", (x, 0), source_id=s) for s, x in (("a", 100), ("b", 500))]
    pred = [fighter(0.0, "left", (x, 0), source_id=s) for s, x in (("b", 500), ("a", 100))]
    assert evaluate_fighter_tracking(truth, pred)["left"]["pck_15_all"] == 1.0
    with pytest.raises(ValueError, match="source_id"):
        evaluate_fighter_tracking(truth, [fighter(0.0, "left", (100, 0))])
    # Rows from JSONL are plain dicts.
    assert evaluate_fighter_tracking([r.to_dict() for r in truth], [r.to_dict() for r in pred])["videos"] == 2


# ----------------------------------------------------------------------------- stage


def test_stage_corner_error_and_longest_gap():
    ts = times(90)
    truth = [stage_truth(t, (200, 500), (1000, 500)) for t in ts]
    pred = [stage(t, None if 30 <= k < 45 or k == 60 else ((203, 504), (1000, 510))) for k, t in enumerate(ts)]
    got = evaluate_stage_ledges(truth, pred)
    assert got["coverage"] == pytest.approx(74 / 90)
    assert got["left_ledge"]["median_px"] == 5.0 and got["right_ledge"]["p95_px"] == 10.0
    assert got["both_ledges"]["answered"] == 148 and got["both_ledges"]["median_px"] == 7.5
    assert got["longest_gap_s"] == pytest.approx(0.5) and got["longest_gap_at"]["t"] == 1.0
    silent = evaluate_stage_ledges(truth, [])
    assert silent["coverage"] == 0.0 and silent["longest_gap_s"] == pytest.approx(3.0, abs=0.01)
    assert silent["both_ledges"]["median_px"] is None


def test_stage_labels_may_be_partial_or_absent():
    truth = [
        stage_truth(0.0, (200, 500), None),
        stage_truth(0.1, None, None),
        stage_truth(0.2, (-300, 500), (900, 500)),
    ]
    pred = [stage(t, ((200, 500), (1000, 500))) for t in (0.0, 0.1, 0.2)]
    got = evaluate_stage_ledges(truth, pred)
    assert got["frames"] == 2 and got["false_answers"] == 1
    assert got["left_ledge"]["labelled"] == 2 and got["left_ledge"]["median_px"] == 0.0
    assert got["left_ledge"]["out_of_view"] == {"answered": 1, "median_px": 500.0}
    assert got["right_ledge"]["median_px"] == 100.0


# ------------------------------------------------------------------------ departures


def departure(t, side="left", ledge="left", option="jump", outcome="escaped_no_hit", source_id=None):
    return LedgeDepartureEvent(
        t - 0.4, t, t + 2.1, side, ledge, 0.4, option, outcome, 0.0, 0.0, 0.9, "any-reader", source_id
    )


def test_matching_is_one_to_one_and_as_large_as_possible():
    assert match_in_time([1.0, 1.4], [1.3], 0.5) == [(1, 0)]
    # Taking the nearest pair first (1.4 with 1.3) would leave the others alone.
    assert match_in_time([1.0, 1.4], [1.3, 1.8], 0.5) == [(0, 0), (1, 1)]
    assert match_in_time([1.0], [1.5], 0.5) == [(0, 0)] and match_in_time([1.0], [1.51], 0.5) == []
    assert match_in_time([], [1.0], 0.5) == []


def test_departures_options_and_outcomes():
    truth = [
        TrueDeparture(10.0, "left", "left", "roll", "hit_taken"),
        TrueDeparture(20.0, "right", "right", "jump", "escaped_no_hit"),
        TrueDeparture(30.0, "left", "right", "normal_getup", "hit_dealt"),
        TrueDeparture(40.0, "right", "left", "unknown", None),
        TrueDeparture(50.0, "left", "left", "jump", "ko"),
        TrueDeparture(60.0, "left", "left", "jump", "ko"),
    ]
    pred = [
        departure(10.1, "left", "left", "roll", "hit_taken"),
        departure(20.8, "right", "right", "roll", "escaped_no_hit"),  # only within 1 s
        departure(29.8, "left", "right", "unknown", "interrupted_clip"),
        departure(40.0, "right", "left", "jump", "hit_taken"),
        departure(50.1, "right", "left", "jump", "ko"),  # the other fighter
        departure(60.2, "left", "right", "jump", "ko"),  # the other ledge
        departure(60.4, "right", "right", "jump", "ko"),
    ]
    got = evaluate_ledge_departures(truth, pred)
    near, far = got["at"]["0.5s"], got["at"]["1s"]
    assert (near["matched"], near["missed"], near["false"]) == (3, 3, 4)
    assert near["precision"] == pytest.approx(3 / 7) and near["recall"] == 0.5
    assert near["f1"] == pytest.approx(6 / 13)
    assert (near["wrong_side"], near["wrong_fighter"], near["wrong_ledge"]) == (2, 1, 1)
    assert near["median_abs_dt_s"] == pytest.approx(0.1) and near["median_dt_s"] == pytest.approx(0.0)
    assert (far["matched"], far["missed"], far["false"]) == (4, 2, 3)

    option = far["option"]
    assert set(option["confusion"]) == set(OPTIONS) == set(option["confusion"]["jump"])
    assert option["confusion"]["roll"]["roll"] == 1 and option["confusion"]["jump"]["roll"] == 1
    assert option["confusion"]["normal_getup"]["unknown"] == 1 and option["confusion"]["unknown"]["jump"] == 1
    assert (option["scored"], option["answered"], option["right"]) == (3, 2, 1)
    assert option["accuracy_all"] == pytest.approx(1 / 3) and option["accuracy_answered"] == 0.5
    outcome = far["outcome_2s"]
    assert set(outcome["confusion"]) == set(OUTCOMES)
    assert (outcome["scored"], outcome["answered"], outcome["right"]) == (3, 2, 2)
    assert outcome["accuracy_answered"] == 1.0
    assert far["missed_by_option"] == {"jump": 2}

    empty = evaluate_ledge_departures([], [])["at"]["0.5s"]
    assert empty["precision"] is None and empty["recall"] is None and empty["f1"] is None
    # Events of other videos never match, whatever their time.
    mine = [TrueDeparture(1.0, "left", "left", source_id="a"), TrueDeparture(1.0, "left", "left", source_id="b")]
    assert evaluate_ledge_departures(mine, [departure(1.0, source_id="b")])["at"]["0.5s"]["matched"] == 1


def test_review_annotations_give_precision_but_no_recall(tmp_path):
    """The rows come from `review_clips` itself, so a change of its format breaks this test."""
    events = [departure(5.0), departure(9.0, option="roll"), departure(14.0), departure(20.0)]
    ko = StockLossEvent(7.0, 6.9, "left", 3, 2, 0.9, "ko-reader")
    video = tmp_path / "v.mp4"
    rows = [review_clips._template_row(f"{k:03d}", e, video) for k, e in enumerate([*events, ko])]
    rows[0] |= {"clip_valid": True, "observed_option": "jump", "outcome_2s": "hit_taken"}
    rows[1] |= {"clip_valid": True, "observed_option": "normal_getup", "outcome_2s": "escaped_no_hit"}
    rows[2] |= {"clip_valid": False}
    rows[4] |= {"clip_valid": True, "outcome_2s": "ko"}
    path = tmp_path / "annotations.jsonl"
    write_jsonl(path, rows)
    truth = load_review_annotations(path)
    assert [len(x) for x in (truth.events, truth.rejected, truth.unreviewed)] == [2, 1, 1]

    newer = [*events, departure(33.0, option="jump")]  # a new reader also reports a fifth event
    got = evaluate_ledge_departures(truth, newer)["at"]["0.5s"]
    assert (got["matched"], got["false"], got["unjudged"]) == (2, 1, 2)
    assert got["precision"] == pytest.approx(2 / 3)
    assert got["recall"] is None and got["f1"] is None  # nobody listed the missed ones
    assert got["timed"] == 0 and got["median_abs_dt_s"] is None  # the times are the reader's own
    assert got["option"]["accuracy_all"] == 0.5 and got["outcome_2s"]["accuracy_all"] == 0.5

    # A person watched the whole video and added one that was missed.
    write_jsonl(path, [*rows, {"t_depart": 40.0, "screen_side": "right", "ledge_side": "left", "clip_valid": True}])
    got = evaluate_ledge_departures(load_review_annotations(path, complete=True), newer)["at"]["0.5s"]
    assert got["recall"] == pytest.approx(2 / 3) and (got["false"], got["unjudged"]) == (2, 1)

    slip = [departure(5.0, ledge="right"), departure(9.0, side="right")]
    got = evaluate_ledge_departures(truth, slip)["at"]["0.5s"]
    assert (got["wrong_ledge"], got["wrong_fighter"], got["false"], got["unjudged"]) == (1, 1, 1, 1)


HANG, CLIMB, JUMP, ROLL, FALL, ROBBED, HURT, DEAD, IDLE = 0x77, 0x79, 0x7B, 0x7A, 0x0F, 0x116, 0x48, 0xB5, 0x00


def telemetry(path, seats, *, end=30.0, columns=eval_m3.M3_TRUTH_COLUMNS, extra=None):
    """`seats[seat]` lists `(from second, status, changes)`; each state lasts until the next."""
    with open(path, "w", newline="") as fh:
        out = csv.DictWriter(fh, columns)
        out.writeheader()
        for n in range(round(end * 60)):
            t = n / 60
            for seat, states in seats.items():
                start, status, changes = [s for s in states if s[0] <= t + 1e-9][-1]
                row = dict.fromkeys(columns, "0") | {"frame": n, "video_s": f"{t:.4f}", "seat": seat, "in_play": 1}
                row |= {"x": 0.0, "y": 0.0, "status": hex(status), "ledge_x": "", "ledge_y": "", "ledge_event": ""}
                changes = dict(changes)
                event = changes.pop("event", None)
                if event and t < start + 1 / 60:
                    row["ledge_event"] = event
                out.writerow(row | changes | (extra or {}))
    return path


def test_m3_truth_csv(tmp_path):
    left, right = {"ledge_x": -80.0, "ledge_y": 0.0}, {"ledge_x": 80.0, "ledge_y": 0.0}
    seats = {
        0: [
            (0, IDLE, {}),
            (2, 0x75, left), (2.2, HANG, left), (3, CLIMB, {}), (3.5, IDLE, {}),
            (6, HANG, right), (7, JUMP, right), (7.5, IDLE, {}),  # the corner keeps its old value after release
            (8, HURT, {"hitlag": 5}), (8.2, IDLE, {}),
            (11, HANG, left), (12, FALL, {}), (13, DEAD, {}), (13.5, IDLE, {}),
            (16, HANG, left), (16.5, HURT, {"hitlag": 9, "event": "leave:hit"}), (17, IDLE, {}),
            (29, HANG, left),
        ],
        1: [(0, IDLE, {}), (20, HANG, right), (21, ROBBED, {}), (21.5, IDLE, {}), (28, HANG, right), (28.5, ROLL, {})],
    }  # fmt: skip
    path = telemetry(tmp_path / "m3_truth.csv", seats)
    truth = load_m3_truth(path, {0: "right", 1: "left"}, damage_status=[HURT])
    got = [(e.t_depart, e.screen_side, e.ledge_side, e.observed_option, e.outcome_2s) for e in truth.departures.events]
    assert got == [
        (3.0, "right", "left", "normal_getup", "escaped_no_hit"),
        (7.0, "right", "right", "jump", "hit_taken"),
        (12.0, "right", "left", "drop_aerial_or_regrab", "ko"),
        (16.5, "right", "left", "hit_on_ledge", "hit_taken"),
        (21.0, "left", "right", "unknown", "escaped_no_hit"),
        (28.5, "left", "right", "roll", "interrupted_clip"),
    ]
    assert truth.departures.complete and truth.departures.open_holds == 1
    assert truth.departures.events[4].raw_option == "trumped" and truth.departures.events[0].t_grab == 2.0
    assert truth.ledges == {"left": (-80.0, 0.0), "right": (80.0, 0.0)}

    # Without the codes for "being hit", contact leaves the outcome open instead of guessed.
    plain = load_m3_truth(path, {0: "right", 1: "left"}).departures.events
    assert [e.outcome_2s for e in plain][:4] == ["escaped_no_hit", None, "ko", "hit_taken"]
    pred = [departure(e.t_depart + 0.1, e.screen_side, e.ledge_side, "jump") for e in plain]
    score = evaluate_ledge_departures(truth.departures, pred)
    assert score["at"]["0.5s"]["recall"] == 1.0 and score["at"]["0.5s"]["median_dt_s"] == pytest.approx(0.1)
    assert score["raw_options"]["trumped"] == 1 and score["at"]["0.5s"]["option"]["scored"] == 5


def test_m3_truth_refuses_doubtful_files(tmp_path):
    hold = {"ledge_x": -80.0, "ledge_y": 0.0}
    good = {0: [(0, HANG, hold), (1, CLIMB, {})], 1: [(0, IDLE, {})]}
    sides = {0: "left", 1: "right"}
    wider = (*eval_m3.M3_TRUTH_COLUMNS, "console_clock")
    with pytest.raises(ValueError, match="console_clock"):
        load_m3_truth(telemetry(tmp_path / "a.csv", good, end=2, columns=wider), sides)
    with pytest.raises(ValueError, match="hitlag"):
        load_m3_truth(
            telemetry(tmp_path / "b.csv", good, end=2, columns=[c for c in wider[:-1] if c != "hitlag"], extra=None),
            sides,
        )
    with pytest.raises(ValueError, match="one left and one right"):
        load_m3_truth(telemetry(tmp_path / "c.csv", good, end=2), {0: "left", 1: "left"})
    clash = {0: [(0, HANG, hold), (1, CLIMB, {"event": "leave:jump"})], 1: [(0, IDLE, {})]}
    with pytest.raises(ValueError, match="the event says"):
        load_m3_truth(telemetry(tmp_path / "d.csv", clash, end=2), sides)


def test_telemetry_becomes_pixels_through_labelled_ledges(tmp_path):
    hold = {0: [(0, HANG, {"ledge_x": -80.0, "ledge_y": 0.0}), (0.5, IDLE, {"x": 40.0, "y": 10.0})]}
    hold[1] = [(0, HANG, {"ledge_x": 80.0, "ledge_y": 0.0}), (0.5, IDLE, {"x": 0.0, "y": 300.0})]
    truth = load_m3_truth(telemetry(tmp_path / "t.csv", hold, end=1), {0: "left", 1: "right"}, source_id="card")
    labels = [stage_truth(0.75, (240, 500), (1040, 500))]  # 5 px per unit
    rows = world_to_screen(truth, labels, marker_height={"left": 20.0, "right": 20.0}, max_dt=0.001)
    assert len(rows) == 2 and rows[0].source_id == "card"
    assert (rows[0].value["x"], rows[0].value["y"]) == pytest.approx((840, 350))
    assert rows[1].value is None and rows[1].status == "blank"  # far above the picture
    labels[0].model_version = STAGE_VERSION
    with pytest.raises(ValueError, match="against itself"):
        world_to_screen(truth, labels, marker_height={"left": 20.0, "right": 20.0})


def test_command_line(tmp_path, capsys):
    ts = times(5)
    write_jsonl(
        tmp_path / "truth.jsonl",
        [fighter_truth(t, "left", (100, 100)) for t in ts] + [stage_truth(t, (1, 1), (900, 1)) for t in ts],
    )
    write_jsonl(
        tmp_path / "rows.jsonl",
        [fighter(t, "left", (100, 100)) for t in ts] + [stage(t, ((1, 1), (900, 1))) for t in ts],
    )
    for what in ("fighters", "stage"):
        assert (
            eval_m3.main([what, "--truth", str(tmp_path / "truth.jsonl"), "--pred", str(tmp_path / "rows.jsonl")]) == 0
        )
        got = json.loads(capsys.readouterr().out)
        assert (got["left"] if what == "fighters" else got)["coverage"] == 1.0


# ------------------------------------------------------------------- exporter: labels

RED, BLUE = (40, 20, 225), (235, 140, 40)


def draw_tag(img, x, y, colour, name):
    cv2.rectangle(img, (x - 40, y - 42), (x + 40, y - 14), (40, 40, 40), -1)
    (w, _), _ = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.putText(img, name, (x - w // 2, y - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.fillPoly(img, [np.int32([[x - 7, y - 8], [x + 7, y - 8], [x, y]])], colour)


def scenery():
    rng = np.random.default_rng(3)
    img = cv2.resize(rng.integers(60, 100, (24, 42, 3), dtype=np.uint8), (1280, 720), interpolation=cv2.INTER_CUBIC)
    img[430:446, 240:1040] = (90, 190, 230)
    img[446:520, 240:1040] = (30, 35, 70)
    for _ in range(170):
        x, y = int(rng.integers(248, 1032)), int(rng.integers(456, 512))
        cv2.circle(img, (x, y), int(rng.integers(2, 6)), [int(rng.integers(80, 230))] * 3, -1)
    return img


def scene(p1=(500, 330), p2=(760, 330)):
    img = scenery()
    for (x, y), colour, name in ((p1, RED, "Ana"), (p2, BLUE, "Bo7")):
        cv2.rectangle(img, (x - 20, y + 6), (x + 20, y + 98), colour, -1)
        draw_tag(img, x, y, colour, name)
    return img


def scene_labels(p1=(500, 330), p2=(760, 330)):
    corners = {"left": (240.0, 431.0), "right": (1040.0, 431.0)}
    labels = [fighter_label(s, (float(p[0]), float(p[1])), 800.0) for s, p in (("left", p1), ("right", p2))]
    return labels + [ledge_label(s, c, 800.0) for s, c in corners.items()]


def named(img):
    return [d for d in detect_tags(img) if d.label >= 0.35]


def sure_rows(**stage_changes):
    value = {"left_ledge": [240, 431], "right_ledge": [1040, 431], "deck_y": 431, "stage_width_px": 800}
    value["visible"] = {"left": True, "right": True}
    meta = {"duplicate_frame": False, "extrapolated_s": stage_changes.pop("extrapolated_s", 0.0)}
    deck = Observation(0, 0.0, None, "global", "stage_ledges", value | stage_changes, 0.95, "ok", "", "m", meta=meta)
    fighters = {}
    for side, x in (("left", 500), ("right", 760)):
        fighters[side] = fighter(0.0, side, (x, 330))
        fighters[side].meta = {"kind": "tag", "label": 1.0}
    return deck, fighters


def test_only_consensus_gets_labels():
    labels, why = judge(*sure_rows())
    assert why == "ok" and [x.name for x in labels] == list(pseudo_label.CLASSES)
    assert labels[0].point == (500, 330) and labels[0].box == (450, 330, 550, 445)

    def spoil(change):
        deck, fighters = sure_rows()
        change(deck, fighters)
        return judge(deck, fighters)[0]

    def body(deck, fighters):
        fighters["right"].status = "weak"
        fighters["right"].meta = {"kind": "body", "source": "body_track", "label": 1.0}

    def bubble(deck, fighters):
        fighters["left"].value["offscreen"] = True
        fighters["left"].meta["kind"] = "bubble"

    assert spoil(body) is None and spoil(bubble) is None
    assert spoil(lambda d, f: f["left"].meta.update(label=0.4)) is None
    assert spoil(lambda d, f: setattr(f["right"], "confidence", 0.6)) is None
    assert spoil(lambda d, f: setattr(f["right"], "value", None)) is None
    assert spoil(lambda d, f: setattr(d, "value", None)) is None
    assert spoil(lambda d, f: setattr(d, "confidence", 0.8)) is None
    assert spoil(lambda d, f: f["left"].value.update(x=370, y=620)) is None  # behind the HUD


def test_one_ledge_is_enough_only_when_the_other_is_outside():
    half = {"visible": {"left": False, "right": True}}
    outside = sure_rows(**half, left_ledge=[-60, 431], stage_width_px=1100, extrapolated_s=1.0)
    labels, _ = judge(*outside)
    assert [x.name for x in labels] == ["p1_fighter", "p2_fighter", "right_ledge"]
    assert judge(*outside, ConsensusRules(min_visible_ledges=2))[0] is None
    # Inside the picture but covered: the picture would teach that there is no ledge there.
    assert judge(*sure_rows(**half))[0] is None
    assert judge(*sure_rows(**half, left_ledge=[-60, 431], extrapolated_s=5.0))[0] is None


def test_yolo_lines():
    labels = [fighter_label("right", (1270.0, 330.0), 800.0), Label("left_ledge", (-40, 400, 40, 480), None)]
    p2, ledge = (line.split() for line in yolo_lines(labels))
    assert p2[0] == "1" and ledge[0] == "2" and len(p2) == 8
    cx, cy, w, h, px, py = map(float, p2[1:7])
    assert (cx + w / 2, w * 1280) == pytest.approx((1.0, 60), abs=1e-3)  # clipped at the border
    assert (px * 1280, py * 720) == pytest.approx((1270, 330), abs=0.01) and p2[7] == "2"
    assert ledge[5:] == ["0.000000", "0.000000", "0"] and float(ledge[1]) * 1280 == pytest.approx(20)
    plain = [line.split() for line in yolo_lines(labels, pseudo_label.MERGED_CLASSES, pose=False)]
    assert [(p[0], len(p)) for p in plain] == [("0", 5), ("1", 5)]


# ------------------------------------------------------------- exporter: augmentation


def test_masking_hides_tags_and_keeps_bodies():
    img, labels = scene(), scene_labels()
    assert {d.side for d in named(img)} == {"left", "right"}
    for seed in range(12):
        masked = mask_tags(img, labels, np.random.default_rng(seed), decoys=3)
        assert masked is not None and named(masked) == []
        for x in (500, 760):
            assert np.array_equal(masked[340:428, x - 20 : x + 20], img[340:428, x - 20 : x + 20])
        # Decoys: something besides the two tags changed, or a patch would mean "fighter below".
        changed = (masked != img).any(axis=2)
        for x, y in ((500, 330), (760, 330)):
            changed[y - 60 : y + 16, x - 80 : x + 80] = False
        assert changed.sum() > 500
    assert named(img)  # the original is untouched
    # P1's tag lies on P2's body: hiding it would hide P2.
    on_top = scene_labels(p1=(500, 400), p2=(505, 330))
    assert mask_tags(scene((500, 400), (505, 330)), on_top, np.random.default_rng(0)) is None


def test_close_zoom_moves_labels_with_the_picture():
    img, labels = scene(), scene_labels()
    zooms = set()
    for seed in range(20):
        made = close_zoom(img, labels, np.random.default_rng(seed))
        assert made is not None
        view, kept = made
        assert view.shape == img.shape and named(view) == []
        by_name = {x.name: x for x in kept}
        p1, p2 = by_name["p1_fighter"], by_name["p2_fighter"]
        zoom = (p2.point[0] - p1.point[0]) / 260
        zooms.add(round(zoom, 2))
        assert 1.2 <= zoom <= 1.8
        for x, colour in ((p1, RED), (p2, BLUE)):  # the body really is where the label says
            at = view[int(x.point[1] + 50 * zoom), int(x.point[0])]
            assert np.abs(at.astype(int) - colour).max() < 25
        for x in kept:
            assert 0 <= x.box[0] < x.box[2] <= 1280 and 0 <= x.box[1] < x.box[3] <= 720
        for side, corner in (("left", 240), ("right", 1040)):
            ledge = by_name.get(f"{side}_ledge")
            where = p1.point[0] + (corner - 500) * zoom
            assert (ledge is not None) <= (0 <= where < 1280)
            if ledge is not None:
                assert ledge.point[0] == pytest.approx(where)
        x, y, w, h = pseudo_label.BOTTOM_HUD[0]  # the HUD keeps its place and size
        assert np.array_equal(view[y : y + h, x : x + w], img[y : y + h, x : x + w])
    assert len(zooms) > 10
    assert close_zoom(img, labels, np.random.default_rng(1), ZoomConfig(zoom=(1.0, 1.0)))[1] == labels


# -------------------------------------------------------------------- exporter: files


def test_splits_go_by_video_and_never_move():
    ids = [f"set_{k:02d}" for k in range(20)]
    first = assign_splits(ids)
    assert sum(s == "val" for s in first.values()) == 4 and first == assign_splits(ids[::-1])
    later = assign_splits([*ids, *(f"new_{k}" for k in range(20))], fixed=first)
    assert all(later[v] == s for v, s in first.items()) and sum(s == "val" for s in later.values()) == 8
    assert set(assign_splits(["a", "b"]).values()) == {"train", "val"}


@pytest.fixture
def videos(tmp_path):
    """Two short sets, as frame lists: fighters walk about on a still stage."""
    rng = np.random.default_rng(5)
    clips = {}
    for k, name in enumerate(("set_a", "set_b", "set__c")):
        path = tmp_path / f"{name}.avi"
        out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (1280, 720))
        out.set(cv2.VIDEOWRITER_PROP_QUALITY, 98)
        for n in range(36):
            img = scene((430 + 3 * n + 10 * k, 330), (820 - 3 * n, 330))
            out.write(cv2.add(img, rng.integers(0, 3, img.shape, dtype=np.uint8)))
        out.release()
        clips[name] = path
    return clips


def test_export_keeps_whole_videos_apart(tmp_path, videos):
    out = tmp_path / "m3_train"
    sources = [VodSource(name, path, ScreenGeometry.full()) for name, path in videos.items()]
    state = export_training_set(sources, out, rules=ConsensusRules(min_gap_s=0.3))
    split = {vod: info["split"] for vod, info in state["vods"].items()}
    assert sorted(split.values()) == ["train", "train", "val"]
    assert all(info["kept"] >= 2 and info["zoom_copies"] >= 1 for info in state["vods"].values()), state["vods"]

    seen = check_splits(out)
    assert seen["train"].isdisjoint(seen["val"]) and seen["train"] | seen["val"] == set(videos)
    for folder in pseudo_label.FOLDERS:
        for path in (out / "images" / folder).glob("*.jpg"):
            assert split[path.stem.rsplit("__t", 1)[0]] == folder.removesuffix("_zoom")
            assert ("__z" in path.stem) == (folder == "val_zoom") or folder == "train"
    label = sorted((out / "labels" / "val").glob("*.txt"))[0]
    lines = [line.split() for line in label.read_text().splitlines()]
    assert [line[0] for line in lines] == ["0", "1", "2", "3"] and all(len(line) == 8 for line in lines)
    assert float(lines[2][5]) * 1280 == pytest.approx(240, abs=8) and float(lines[3][5]) * 1280 == pytest.approx(
        1040, abs=8
    )

    yaml = (out / "dataset.yaml").read_text()
    assert "train: images/train" in yaml and "  3: right_ledge" in yaml and "kpt_shape: [1, 3]" in yaml
    assert "kpt_oks_sigmas: [0.07]" in yaml
    coco = json.loads((out / "coco" / "val.json").read_text())
    assert len(coco["annotations"]) == 4 * len(coco["images"])
    assert coco["annotations"][2]["keypoints"][0] == pytest.approx(240, abs=8)
    assert str(tmp_path) not in "".join(p.read_text() for p in out.rglob("*") if p.suffix in (".json", ".yaml", ".txt"))

    # A second run does nothing, and a video cannot be moved to the other side.
    before = {p: p.stat().st_mtime_ns for p in out.rglob("*.jpg")}
    export_training_set(sources, out, rules=ConsensusRules(min_gap_s=0.3))
    assert before == {p: p.stat().st_mtime_ns for p in out.rglob("*.jpg")}
    moved = VodSource(
        "set_a", videos["set_a"], ScreenGeometry.full(), split="val" if split["set_a"] == "train" else "train"
    )
    with pytest.raises(ValueError, match="cannot move"):
        export_training_set([moved], out, rules=ConsensusRules(min_gap_s=0.3))
    with pytest.raises(ValueError, match="other settings"):
        export_training_set(sources, out)

    # Exported labels read back as truth rows, once a person has checked them.
    gold = read_gold_labels(out / "labels" / "val")
    assert {r.field for r in gold} == {"fighter_pos", "stage_ledges"} and {r.source_id for r in gold} == seen["val"]
    assert (
        evaluate_fighter_tracking(gold, gold, stage=[r for r in gold if r.field == "stage_ledges"])["both"]["coverage"]
        == 1.0
    )

    # A leak made by hand is found.
    stray = next((out / "images" / "train").glob("*.jpg"))
    for kind, end in (("images", ".jpg"), ("labels", ".txt")):
        source = out / kind / "train" / (stray.stem + end)
        (out / kind / "val" / source.name).write_bytes(source.read_bytes())
    with pytest.raises(ValueError, match="both splits"):
        check_splits(out)


def test_windows_limit_the_export(videos):
    def kept(**options):
        frames = pseudo_label.iter_sampled_frames(videos["set_a"], None)
        rules = ConsensusRules(min_gap_s=0.1)
        return [x.t for x in pseudo_label.consensus_pictures(frames, ScreenGeometry.full(), rules, **options)]

    assert kept() and min(kept()) < 0.5
    inside = kept(windows=[(0.6, 1.1)])
    assert inside and all(0.6 <= t < 1.1 for t in inside)
    with pytest.raises(ValueError, match="overlap"):
        kept(windows=[(0.0, 0.3), (0.2, 0.5)])


def test_folders_that_git_tracks_are_refused(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / ".gitignore").write_text("data/\n*.jpg\n")
    pseudo_label.check_ignored(tmp_path / "data" / "m3_train")
    with pytest.raises(ValueError, match="tracked by Git"):
        pseudo_label.check_ignored(tmp_path / "m3_train")


def test_reserved_videos_cannot_be_trained_on(tmp_path):
    entry = {"vod_id": "held_x", "path_or_url": "v.mp4", "crop": "0,0,1280,720"}
    path = tmp_path / "vods.json"
    path.write_text(json.dumps([entry | {"split": "heldout"}]))
    with pytest.raises(ValueError, match="reserved for evaluation"):
        pseudo_label.sources_from_manifest(path)
    path.write_text(json.dumps([entry | {"split": "val"}]))
    assert pseudo_label.sources_from_manifest(path)[0].split == "val"


def test_incomplete_truth_is_not_the_default_for_plain_lists():
    got = evaluate_ledge_departures(
        LedgeTruth([TrueDeparture(1.0, "left", "left", "jump")]), [departure(1.0), departure(9.0)]
    )
    assert got["truth_complete"] is False and got["at"]["0.5s"]["unjudged"] == 1
