"""Paired telemetry: splits, timing, causal pairs, masks, and both event extractors."""

import ast
import csv
import json
import pathlib
import subprocess
import sys

import numpy as np
import pytest

from smash_vl.eval import paired_ingest
from smash_vl.eval.paired_ingest import (
    LABELS,
    SHIELD_EXITS,
    Hidden,
    PairedMatchSpec,
    TimingAudit,
    align_state_action,
    audit_render,
    export_paired_pilot,
    extract_ledge_options,
    extract_shield_exits,
    ingest_render,
    join_seat_labels,
    load_telemetry,
    validate_paired_splits,
    verify_match_timing,
)
from smash_vl.m3.eval_m3 import M3_TRUTH_COLUMNS, load_m3_truth
from smash_vl.readers.ledge import OPTIONS
from smash_vl.schema import read_jsonl

READERS = pathlib.Path(paired_ingest.__file__).parents[1] / "readers"
SIDES = {0: "right", 1: "left"}  # as in Pair 253: seat 1 is the left HUD
IDLE, DOUBLE_JUMP, MULTI_JUMP, FALL, AERIAL, HURT = 0x00, 0x0C, 0x0D, 0x0E, 0x36, 0x48
GUARD_ON, GUARD, GUARD_OFF, BLOCK = 0x1B, 0x1C, 0x1D, 0x1E
CATCH, HANG = 0x75, 0x77
SECOND = 60


def spec(render="webcam", split="dev", match="card-000300", **changes):
    values = {
        "match_id": match,
        "render_id": f"{match}_{render}",
        "source_kind": {"pc": "pc_replay"}.get(render, render),
        "video_path": f"/private/{match}-{render}.mkv",
        "telemetry_path": f"/private/{match}.npz",
        "seat_to_side": SIDES,
        "time_offset_s": -3.5,
        "split": split,
    }
    return PairedMatchSpec(**values | changes)


def script(*states):
    """`(status, frames, changes)` one after another, as one dict per frame."""
    out = []
    for status, count, *changes in states:
        out += [{"status": status, **(changes[0] if changes else {})} for _ in range(count)]
    return out


def both(first, second=None):
    second = second or script((IDLE, len(first)))
    return [first, second + second[-1:] * (len(first) - len(second))]


def save_npz(path, seats, *, long=False, drop=(), **extra):
    """Two seats in the documented layout. A key that a frame lacks is missing (NaN)."""
    names = ["status", "x", "y", "facing", "hitlag", "in_play", "ledge_x", "ledge_y", "command", "stick_x", "stick_y"]
    base = {"y": 0.0, "facing": 1, "hitlag": 0, "in_play": 1, "stick_x": 0.0, "stick_y": 0.0}
    count = len(seats[0])
    rows = [[{"x": float(f), "command": f} | base | seats[s][f] for s in (0, 1)] for f in range(count)]
    arrays = {n: np.array([[r.get(n, np.nan) for r in pair] for pair in rows]) for n in names if n not in drop}
    arrays["frame"] = np.arange(count)
    if long:
        arrays = {k: np.repeat(a, 2) if k == "frame" else a.reshape(-1) for k, a in arrays.items()}
        arrays["seat"] = np.tile([0, 1], count)
    np.savez(path, **arrays | extra)
    return path


def save_csv(path, seats):
    with open(path, "w", newline="") as fh:
        out = csv.DictWriter(fh, M3_TRUTH_COLUMNS)
        out.writeheader()
        for f in range(len(seats[0])):
            for seat in (0, 1):
                row = dict.fromkeys(M3_TRUTH_COLUMNS, "0") | {"ledge_x": "", "ledge_y": "", "ledge_event": ""}
                row |= {"frame": f, "video_s": f / 60, "seat": seat, "in_play": 1, "x": f, "y": 0}
                changes = {k: v for k, v in seats[seat][f].items() if k not in ("command", "stored")}
                out.writerow(row | changes | {"status": hex(changes["status"])})
    return path


def save_labels(path, seats, *, drop=(), **changes):
    """Commands without state, as in `labels-253.npz`. A frame with `stored: False` is written as zeros."""
    count = len(seats[0])
    arrays = {"frame": np.arange(count), "record": np.arange(count) + 214}
    for s in (0, 1):
        stored = np.array([r.get("stored", True) for r in seats[s]])
        arrays[f"seat{s}_stored"] = stored
        arrays[f"seat{s}_command"] = np.where(stored, [r.get("command", 100 * s + 1) for r in seats[s]], 0).astype(np.uint32)
        arrays[f"seat{s}_stick"] = np.where(stored[:, None], (-127, 5 + s), 0).astype(np.int8)
    np.savez(path, **{k: v for k, v in (arrays | changes).items() if k not in drop})
    return path


SAVE = {"npz": save_npz, "csv": save_csv}
LEFT, RIGHT = {"ledge_x": -80.0, "ledge_y": 0.0}, {"ledge_x": 80.0, "ledge_y": 0.0}


# ----------------------------------------------------------------------------- splits


def test_all_renders_of_a_fight_share_one_split():
    validate_paired_splits([spec("webcam"), spec("hdmi"), spec("pc"), spec(match="card-000301", split="test")])
    with pytest.raises(ValueError, match="two splits"):
        validate_paired_splits([spec("webcam"), spec("hdmi", "test")])
    # Another spelling of the id, or a new id for the same file, is still the same fight.
    with pytest.raises(ValueError, match="two splits"):
        validate_paired_splits([spec("webcam"), spec("hdmi", "test", match="card-300")])
    with pytest.raises(ValueError, match="share a file"):
        renamed = spec(match="card-000999", split="test", telemetry_path="/private/card-000300.npz")
        validate_paired_splits([spec(), renamed])
    with pytest.raises(ValueError, match="twice"):
        validate_paired_splits([spec(), spec()])
    with pytest.raises(ValueError, match="disagree on the seats"):
        validate_paired_splits([spec(), spec("hdmi", seat_to_side={0: "left", 1: "right"})])


@pytest.mark.parametrize("split", ["val", "test"])
@pytest.mark.parametrize("match", ["card-000253", "253", "pair-253", "Card_253"])
def test_pair_253_is_dev_only(match, split):
    validate_paired_splits([spec(match=match)])
    with pytest.raises(ValueError, match="DEV ONLY"):
        validate_paired_splits([spec(match=match, split=split)])


def test_pair_253_cannot_hide_behind_a_new_id():
    with pytest.raises(ValueError, match="DEV ONLY"):
        validate_paired_splits([spec("hdmi", "test", telemetry_path="/private/labels-253.npz")])
    with pytest.raises(ValueError, match="DEV ONLY"):
        validate_paired_splits([spec("hdmi", "val", labels_path="/private/labels-253.npz")])
    with pytest.raises(ValueError, match="share a file"):
        validate_paired_splits([spec(labels_path="/p/a.npz"), spec(match="card-000301", labels_path="/p/a.npz")])
    validate_paired_splits([spec(match="card-002530", split="test"), spec(match="card-001253", split="test")])


def test_spec_assumes_nothing():
    for changes, message in [
        ({"seat_to_side": {0: "left", 1: "left"}}, "one left and one right"),
        ({"seat_to_side": {0: "left"}}, "one left and one right"),
        ({"split": "train"}, "split"),
        ({"source_kind": "vod"}, "source_kind"),
        ({"match_id": "../secret/path"}, "plain id"),
        ({"time_offset_s": float("nan")}, "finite"),
    ]:
        with pytest.raises(ValueError, match=message):
            spec(**changes)


# -------------------------------------------------------------------- causal alignment


def test_action_is_paired_with_the_state_before_it():
    states, actions = [f"s{f}" for f in range(5)], [f"a{f}" for f in range(5)]
    pairs = align_state_action(states, actions)
    assert [(p.frame, p.state_frame, p.state, p.action) for p in pairs] == [
        (f, f - 1, f"s{f - 1}", f"a{f}") for f in range(1, 5)
    ]
    # Whatever happens from frame 3 on, the pair of the action in frame 3 stays the same.
    changed = align_state_action([*states[:3], "FUTURE", "FUTURE"], actions)
    assert changed[:3] == pairs[:3]


def test_a_missing_state_gives_no_pair_instead_of_a_stale_or_leaking_one():
    states = [{"frame": f, "x": f} for f in (0, 1, 4, 5)]
    pairs = align_state_action(states, {f: f for f in range(6)})
    assert [(p.frame, p.state["x"]) for p in pairs] == [(1, 0), (2, 1), (5, 4)]
    with pytest.raises(ValueError, match="equally long"):
        align_state_action([1, 2, 3], [1, 2])
    with pytest.raises(ValueError, match="two rows"):
        align_state_action([{"frame": 1}, {"frame": 1}], {1: 0})


def test_no_record_shows_its_own_or_a_later_frame_as_input(tmp_path):
    seat = script((IDLE, 10), (GUARD_ON, 5), (GUARD, 20), (0x21, 30))
    path = save_npz(tmp_path / "a.npz", both(seat))
    before = ingest_render(spec(telemetry_path=path))
    changed = [dict(r) for r in seat]
    for f in range(35, 65):  # the exit frame and everything after it
        changed[f] |= {"x": 9999.0, "y": 9999.0, "facing": -1, "hitlag": 77}
    after = ingest_render(spec(telemetry_path=save_npz(tmp_path / "b.npz", both(changed))))
    for a, b in zip(before.frames + before.events, after.frames + after.events, strict=True):
        assert a["state_frame"] == (a["frame"] - 1 if a["frame"] else None)
        if a["frame"] <= 35:
            assert a["state"] == b["state"]
        if a["state"]:
            assert a["state"]["x"] == b["state"]["x"] == a["frame"] - 1 or a["frame"] > 35
            assert not {"vx", "vy", "ledge_event", "action"} & set(a["state"])
    [event] = before.events
    assert (event["frame"], event["state"]["status"], event["labels"]["action"]["command"]) == (35, GUARD, 35)


# ------------------------------------------------------------------------------ timing


FRAMES = np.arange(0, 12000, 600)


def test_timing_accepts_a_clean_alignment():
    audit = verify_match_timing(FRAMES / 60 - 3.5, FRAMES, -3.5, position_checksum_matches=[True] * 11693)
    assert audit.ok and audit.checksum_rate == 1.0 and audit.issues == () and audit.anchors == len(FRAMES)
    assert audit.drift_s == pytest.approx(0, abs=1e-9)
    assert verify_match_timing(FRAMES / 60 - 3.4, FRAMES, -3.5).ok  # one webcam picture late
    # 30 pictures per second against 60 telemetry frames: only the ends can be compared.
    spans = verify_match_timing(np.arange(0, 1801) / 30, np.arange(0, 3601), 0.0)
    assert spans.ok and spans.anchors == 2 and spans.checksum_rate is None


def test_timing_rejects_drift_wrong_offsets_and_slips():
    drifting = verify_match_timing(FRAMES / 60 * 1.002 - 3.5, FRAMES, -3.5)
    assert not drifting.ok and drifting.drift_s == pytest.approx(0.38) and "last +0.380" in drifting.issues[0]
    assert verify_match_timing(FRAMES / 60 * 1.002 - 3.5, FRAMES, -3.5, max_drift_s=0.5).ok
    assert not verify_match_timing(FRAMES / 60, FRAMES, -3.5).ok
    slipped = FRAMES / 60 - 3.5
    slipped[10] += 0.4  # right at both ends
    assert not verify_match_timing(slipped, FRAMES, -3.5).ok
    assert not verify_match_timing(np.arange(0, 1801) / 29, np.arange(0, 3601), 0.0).ok


def test_timing_rejects_failed_checksums_and_disorder():
    good = FRAMES / 60
    for matches in ([True] * 99 + [False], [False] * 10, 0.98, [], float("nan")):
        audit = verify_match_timing(good, FRAMES, 0.0, position_checksum_matches=matches)
        assert not audit.ok and "checksum" in audit.issues[0]
    assert "do not rise" in verify_match_timing(good, FRAMES[[1, 0, *range(2, 20)]], 0.0).issues[0]
    assert "do not rise" in verify_match_timing([0, 0, 1], [0, 1, 60], 0.0).issues[0]
    assert "finite" in verify_match_timing([0, float("nan")], [0, 60], 0.0).issues[0]
    unverified = verify_match_timing([], [], 0.0, position_checksum_matches=1.0)
    assert not unverified.ok and unverified.drift_s is None  # checksums say nothing about the video


def test_audit_uses_the_clock_of_the_file(tmp_path):
    seats, clock = both(script((IDLE, 1933))), np.arange(1933) * 32.55 / 1933  # card 249: not quite 60 per second
    path = save_npz(tmp_path / "a.npz", seats, t=clock)
    s = spec(telemetry_path=path)
    anchors = [(clock[f] - 3.5, f) for f in range(0, 1933, 60)]
    assert audit_render(s, load_telemetry(path, SIDES), anchors).ok
    assert not audit_render(s, load_telemetry(save_npz(tmp_path / "b.npz", seats), SIDES), anchors).ok
    with pytest.raises(ValueError, match="without telemetry"):
        audit_render(s, load_telemetry(path, SIDES), [(0.0, 5000)])


# -------------------------------------------------------------------------- telemetry


def test_npz_layouts_and_names(tmp_path):
    seats = both(script((IDLE, 3)), script((GUARD, 3)))
    wide = load_telemetry(save_npz(tmp_path / "wide.npz", seats), SIDES)
    assert wide == load_telemetry(save_npz(tmp_path / "long.npz", seats, long=True), SIDES)
    assert [r.status for r in wide[1]] == [GUARD] * 3 and wide[1][0].side == "left"
    np.savez(tmp_path / "own.npz", f=np.arange(3), st=np.zeros((3, 2)), player=np.array(["A", "B"]))
    with pytest.raises(ValueError, match="pass `columns`"):
        load_telemetry(tmp_path / "own.npz", SIDES)
    own = load_telemetry(tmp_path / "own.npz", SIDES, columns={"frame": "f", "status": "st"})
    assert own[0][0].x is None and own[0][0].action is None and own[0][0].in_play is None


def test_telemetry_refuses_what_it_cannot_place(tmp_path):
    seats = both(script((IDLE, 3)))
    with pytest.raises(ValueError, match="seat 0"):
        load_telemetry(save_npz(tmp_path / "a.npz", seats), {1: "left", 2: "right"})
    with pytest.raises(ValueError, match="shape"):
        load_telemetry(save_npz(tmp_path / "b.npz", seats, x=np.zeros((3, 3))), SIDES)
    with pytest.raises(ValueError, match="must rise"):
        load_telemetry(save_npz(tmp_path / "c.npz", seats, frame=np.array([0, 1, 1])), SIDES)
    text = save_csv(tmp_path / "d.csv", seats).read_text().splitlines()
    (tmp_path / "d.csv").write_text("\n".join(f"{line},{'player' if i == 0 else 'x'}" for i, line in enumerate(text)))
    with pytest.raises(ValueError, match="player"):
        load_telemetry(tmp_path / "d.csv", SIDES)


# ------------------------------------------------------------------------------- masks


def test_missing_fields_are_masked_and_never_zero(tmp_path):
    seat = script((IDLE, 2), (IDLE, 1, {"x": np.nan}), (0xB5, 2), (IDLE, 1, {"command": np.nan}), (IDLE, 1))
    render = ingest_render(spec(telemetry_path=save_npz(tmp_path / "a.npz", both(seat))))
    mine = [r for r in render.frames if r["seat"] == 0]
    assert [r["label_mask"]["fighter_pos"] for r in mine] == [True, True, False, False, False, True, True]
    assert [r["label_mask"]["action"] for r in mine] == [False, True, True, True, True, False, True]
    for r in render.frames:
        assert tuple(r["labels"]) == tuple(r["label_mask"]) == LABELS
        assert all(type(v) is bool for v in r["label_mask"].values())
        assert all((r["labels"][n] is None) != r["label_mask"][n] for n in LABELS)
        assert not r["label_mask"]["ledge_option"] and not r["label_mask"]["stage_ledges"]

    bare = save_npz(tmp_path / "b.npz", both(seat), drop=("x", "y", "command", "stick_x", "stick_y", "hitlag"))
    for r in ingest_render(spec(telemetry_path=bare)).frames:
        assert not any(r["label_mask"].values()) and set(r["labels"].values()) == {None}
        assert r["state"] is None or (r["state"]["x"] is None and r["state"]["hitlag"] is None)


def test_an_action_without_its_state_is_masked(tmp_path):
    path = save_npz(tmp_path / "a.npz", both(script((GUARD, 3), (0x1F, 3))), frame=np.array([0, 1, 2, 4, 5, 6]))
    render = ingest_render(spec(telemetry_path=path))
    first = next(r for r in render.frames if r["frame"] == 4)
    assert first["state"] is None and not first["label_mask"]["action"]
    assert render.events[0]["state"] is None and render.events[0]["labels"]["shield_exit"] == "spotdodge"


def test_csv_has_no_actions_and_says_so(tmp_path):
    path = save_csv(tmp_path / "m3_truth.csv", both(script((GUARD, 5), (0x20, 5))))
    render = ingest_render(spec(telemetry_path=path))
    [event] = render.events
    assert event["label_mask"] == {
        "fighter_pos": True, "stage_ledges": False, "ledge_option": False, "shield_exit": True, "action": False,
    }  # fmt: skip


def test_what_one_video_hides_is_masked_in_that_video_only(tmp_path):
    seat = script((IDLE, 5), (HANG, 20, LEFT), (0x79, 20), (GUARD, 20), (0x1F, 20))
    path = save_npz(tmp_path / "a.npz", both(seat, script((IDLE, 5), (HANG, 20, RIGHT), (IDLE, 60))))
    cut = [Hidden("ledge_option", 25 / 60 - 3.6, 25 / 60 - 3.45, "right"), Hidden("stage_ledges", -9, 9)]
    webcam = ingest_render(spec("webcam", telemetry_path=path), hidden=cut)
    hdmi = ingest_render(spec("hdmi", telemetry_path=path))
    seen = {r["record"]: r for r in hdmi.events if r["seat"] == 0}
    lost = {r["record"]: r for r in webcam.events if r["seat"] == 0}
    assert seen["ledge_option"]["labels"]["ledge_option"] == "normal_getup"
    assert seen["ledge_option"]["labels"]["stage_ledges"] == {"left_ledge": [-80.0, 0.0], "right_ledge": [80.0, 0.0]}
    assert lost["ledge_option"]["labels"]["ledge_option"] == "unknown"
    assert not lost["ledge_option"]["label_mask"]["ledge_option"] and lost["ledge_option"]["raw"] == "hidden_in_video"
    assert lost["shield_exit"]["label_mask"]["shield_exit"]
    assert not any(r["label_mask"]["stage_ledges"] or r["label_mask"]["ledge_option"] for r in webcam.frames[:80])
    with pytest.raises(ValueError, match="label"):
        Hidden("damage", 0, 1)


# ----------------------------------------------- commands in a file of their own, pictures


def test_commands_from_a_file_of_their_own(tmp_path):
    seat = script((GUARD, 4), (0x1F, 2, {"command": 8}), (IDLE, 3, {"stored": False}), (IDLE, 2, {"command": 0}))
    state = save_csv(tmp_path / "m3_truth.csv", both(seat))
    labels = save_labels(tmp_path / "labels.npz", both(seat))
    render = ingest_render(spec(telemetry_path=state, labels_path=labels))
    mine = [r for r in render.frames if r["seat"] == 0]
    # Not stored is unknown, although the file writes zeros. A stored zero command is a real one.
    assert [r["label_mask"]["action"] for r in mine] == [False] + [True] * 5 + [False] * 3 + [True] * 2
    assert [r["action_stored"] for r in mine] == [True] * 6 + [False] * 3 + [True] * 2
    assert mine[7]["labels"]["action"] is None and mine[9]["labels"]["action"]["command"] == 0
    assert mine[4]["labels"]["action"] == {"command": 8, "stick_x": -127, "stick_y": 5}
    assert mine[4]["state_frame"] == 3 and mine[4]["state"]["status"] == GUARD
    assert {r["labels"]["action"]["command"] for r in render.frames if r["seat"] == 1 and r["frame"]} == {101}
    [event] = render.events
    assert event["labels"]["action"]["command"] == 8 and event["label_mask"]["shield_exit"]
    assert not any({"stored", "action_stored", "action"} & set(r["state"] or ()) for r in render.frames)
    # Without the file nothing is claimed about it.
    assert {r["action_stored"] for r in ingest_render(spec(telemetry_path=state)).frames} == {None}


def test_labels_that_do_not_fit_are_refused(tmp_path):
    seats = both(script((IDLE, 4), (IDLE, 2, {"stored": False})))
    state = save_csv(tmp_path / "m3_truth.csv", seats)
    for n, (message, options) in enumerate([
        ("lacks", {"drop": ("seat1_stored",)}),
        ("same frames", {"frame": np.arange(1, 7)}),
        ("shape", {"seat0_stick": np.zeros((6, 3), np.int8)}),
        ("type", {"seat0_stored": np.ones(6, np.uint8)}),
        ("type", {"seat0_command": np.ones(6)}),
        ("not stored has an input", {"seat0_command": np.full(6, 4, np.uint32)}),
    ]):  # fmt: skip
        labels = save_labels(tmp_path / f"{n}.npz", seats, **options)
        with pytest.raises(ValueError, match=message):
            join_seat_labels(load_telemetry(state, SIDES), labels)


def test_a_record_names_the_last_picture_before_its_action(tmp_path):
    path = save_npz(tmp_path / "a.npz", both(script((IDLE, 120))))
    pictures = [0.0, 0.12, 0.2, 0.32, 1.0]  # the camera starts 0.5 s late and then skips 0.68 s
    render = ingest_render(spec(telemetry_path=path, time_offset_s=-0.5), pictures=pictures)
    for r in render.frames:
        before = (r["frame"] - 1) / 60 - 0.5
        taken = [i for i, p in enumerate(pictures) if before - 0.2 <= p <= before + 1e-6] if r["frame"] else []
        assert (r["picture"] and r["picture"]["index"]) == (taken[-1] if taken else None)
        assert r["picture"] is None or -1e-4 <= r["picture"]["age_s"] <= 0.2
    assert "picture" not in ingest_render(spec(telemetry_path=path)).frames[0]
    with pytest.raises(ValueError, match="rise"):
        ingest_render(spec(telemetry_path=path), pictures=[0.0, 0.0])
    good = {"card-000300_webcam": TimingAudit(True, 0.0, None, (), 2)}
    with pytest.raises(ValueError, match="pictures names unknown"):
        export_paired_pilot([spec(telemetry_path=path)], good, tmp_path / "out", pictures={"other": pictures})
    late = spec(telemetry_path=path, time_offset_s=-0.5)
    export_paired_pilot([late], good, tmp_path / "out", pictures={"card-000300_webcam": pictures})
    [entry] = read_jsonl(tmp_path / "out" / "manifest.jsonl")
    assert 0 < entry["frames_with_picture"] < entry["frames"] == 240


@pytest.mark.parametrize("states", [((HANG, 20, LEFT), (FALL, 4), (DOUBLE_JUMP, 30)), ((GUARD, 24), (0x1F, 30))])
@pytest.mark.parametrize("at", [10, 20, 22, 24])
def test_a_frozen_console_loses_no_telemetry(tmp_path, states, at):
    """Pair 253 stood still for up to 0.62 s between two frames in a row. Only a missing frame number is a hole."""
    seats = both(script(*states, (IDLE, 60)))
    count = len(seats[0])
    clock = np.arange(count) / 60 + 0.3 * (np.arange(count) >= at)
    extract = extract_ledge_options if states[0][0] == HANG else extract_shield_exits
    frozen = load_telemetry(save_npz(tmp_path / "a.npz", seats, t=clock), SIDES)[0]
    [event], unfinished = extract(frozen)
    assert (event.option, unfinished) == ("drop_double_jump" if states[0][0] == HANG else "spotdodge", 0)
    if at == 10:
        lost = np.arange(count) + 5 * (np.arange(count) >= at)
        holed = load_telemetry(save_npz(tmp_path / "b.npz", seats, t=clock, frame=lost), SIDES)[0]
        assert extract(holed)[1] == 1


# ----------------------------------------------------------------- priority 1: ledge


LEDGE_CASES = [
    ([(0x79, 30)], "normal_getup", "climb"),
    ([(0x7A, 30)], "roll", "roll"),
    ([(0x7B, 5), (0x7C, 5), (0x7D, 20)], "jump", "jump"),
    ([(0x78, 30)], "getup_attack", "attack"),
    ([(FALL, 60)], "drop_aerial_or_regrab", "drop"),
    ([(0x0F, 6), (AERIAL, 30)], "drop_aerial_or_regrab", "drop"),
    ([(FALL, 20), (CATCH, 30, RIGHT)], "drop_aerial_or_regrab", "drop"),
    ([(FALL, 3), (DOUBLE_JUMP, 30)], "drop_double_jump", "drop_jump_aerial"),
    ([(FALL, 3), (DOUBLE_JUMP, 5), (AERIAL, 30)], "drop_double_jump", "drop_jump_aerial"),
    ([(FALL, 3), (MULTI_JUMP, 30)], "drop_double_jump", "drop_jump_aerial"),
    ([(FALL, 12), (AERIAL, 40), (MULTI_JUMP, 30)], "drop_aerial_or_regrab", "drop"),
    ([(FALL, 5), (AERIAL, 10), (DOUBLE_JUMP, 30)], "drop_aerial_or_regrab", "drop"),
    ([(FALL, 50), (DOUBLE_JUMP, 30)], "drop_aerial_or_regrab", "drop"),  # too late to be one move
    ([(HURT, 30)], "hit_on_ledge", "hit"),
    ([(0x116, 30)], "unknown", "trumped"),
    ([(0xF8, 30)], "unknown", "tether"),
    ([(0x1F4, 30)], "unknown", "status_0x1f4"),
]


@pytest.mark.parametrize("kind", ["npz", "csv"])
@pytest.mark.parametrize(("after", "option", "raw"), LEDGE_CASES)
def test_ledge_options(tmp_path, kind, after, option, raw):
    seat = script((IDLE, 10), (CATCH, 4, RIGHT), (0x76, 4, RIGHT), (HANG, 12, RIGHT), *after, (IDLE, 60))
    path = SAVE[kind](tmp_path / f"a.{kind}", both(seat))
    (event, *later), unfinished = extract_ledge_options(load_telemetry(path, SIDES)[0])
    assert (event.option, event.raw, unfinished) == (option, raw, 0)
    assert len(later) == (CATCH in [status for status, *_ in after])  # a regrab is a hold of its own
    assert event.option in OPTIONS and event.label_mask["ledge_option"] is (option != "unknown")
    assert (event.start_frame, event.exit_frame, event.side, event.meta["ledge_side"]) == (10, 30, "right", "right")
    assert event.state["status"] == HANG and event.decided_frame >= event.exit_frame
    assert event.label_mask["action"] is (kind == "npz")


def test_ledge_cases_cover_every_option_and_agree_with_eval_m3(tmp_path):
    assert {option for _, option, _ in LEDGE_CASES} == set(OPTIONS)
    seat = script((IDLE, 10))
    for after, _, _ in LEDGE_CASES:
        seat += script((HANG, 20, LEFT), *after, (IDLE, 60))
    path = save_csv(tmp_path / "m3_truth.csv", both(seat))
    mine, _ = extract_ledge_options(load_telemetry(path, SIDES)[0])
    truth = load_m3_truth(path, SIDES, damage_status=paired_ingest.DAMAGE_STATUS).departures.events
    assert [e.t_exit for e in mine] == [e.t_depart for e in truth]
    assert [e.option for e in mine] == [e.observed_option for e in truth]


def test_a_ledge_option_that_telemetry_does_not_show_is_unknown(tmp_path):
    hold = script((IDLE, 5), (HANG, 20, LEFT))
    for name, after, frames in [
        ("ends", script((FALL, 10)), None),
        ("gap", script((FALL, 60)), [*range(35), *range(65, 115)][:85]),
        ("lost", script((FALL, 5), (np.nan, 5), (DOUBLE_JUMP, 30)), None),
    ]:
        seats = both(hold + after)
        frames = {} if frames is None else {"frame": np.array(frames)}
        path = save_npz(tmp_path / f"{name}.npz", seats, **frames)
        [event], _ = extract_ledge_options(load_telemetry(path, SIDES)[0])
        assert event.option == "unknown" and not event.label_mask["ledge_option"]
    # Still hanging when the file ends: nobody departed, and that is counted.
    assert extract_ledge_options(load_telemetry(save_npz(tmp_path / "x.npz", both(hold)), SIDES)[0]) == ([], 1)


def test_ledge_event_names_a_hit_but_never_reaches_the_state(tmp_path):
    event = {"ledge_event": "leave:hit"}
    seat = script((HANG, 19, LEFT), (HANG, 1, LEFT | event), (0x1F5, 30))
    render = ingest_render(spec(telemetry_path=save_csv(tmp_path / "a.csv", both(seat))))
    assert render.events[0]["labels"]["ledge_option"] == "hit_on_ledge"
    assert "leave" not in json.dumps([r["state"] for r in render.events + render.frames])


# --------------------------------------------------------------- priority 2: shield


SHIELD_CASES = [
    ([(GUARD_OFF, 11), (IDLE, 30)], "shield_drop", "guard_off"),
    ([(0x20, 30)], "roll_forward", "escape_f"),
    ([(0x21, 30)], "roll_back", "escape_b"),
    ([(0x1F, 25)], "spotdodge", "escape"),
    ([(0x0A, 3), (0x0B, 30)], "jump_oos", "jump_squat"),
    ([(0x33, 30)], "attack_oos", "attack"),  # up smash
    ([(0x1DE, 30)], "attack_oos", "special"),  # up special
    ([(0x37, 30)], "grab_oos", "catch"),
    ([(0x5C, 20), (0x5D, 30), (0x60, 60)], "shield_break", "shield_break"),
    ([(HURT, 30)], "hit_in_shield", "damage"),
    ([(0x41, 30)], "unknown", "grabbed"),
    ([(0x74, 30)], "unknown", "platform_pass"),
    ([(0x11, 5), (0x0A, 3)], "unknown", "crouch"),
    ([(0x1F4, 30)], "unknown", "status_0x1f4"),
]


@pytest.mark.parametrize("kind", ["npz", "csv"])
@pytest.mark.parametrize(("after", "option", "raw"), SHIELD_CASES)
def test_shield_exits(tmp_path, kind, after, option, raw):
    seat = script((IDLE, 10), (GUARD_ON, 5), (GUARD, 10), (BLOCK, 8), (GUARD, 7), *after, (IDLE, 30))
    path = SAVE[kind](tmp_path / f"a.{kind}", both(seat))
    [event], unfinished = extract_shield_exits(load_telemetry(path, SIDES)[0])
    assert (event.option, event.raw, unfinished) == (option, raw, 0)
    assert event.option in SHIELD_EXITS and event.label_mask["shield_exit"] is (option != "unknown")
    assert (event.start_frame, event.exit_frame) == (10, 40)
    assert event.state["status"] == GUARD and event.state["x"] == 39  # frame 39: still in the shield
    assert event.action == ({"command": 40, "stick_x": 0.0, "stick_y": 0.0} if kind == "npz" else None)
    assert event.meta["blocked"] and not event.meta["parried"]


def test_shield_cases_cover_every_exit():
    assert {option for _, option, _ in SHIELD_CASES} == set(SHIELD_EXITS)


def test_the_first_exit_counts_and_the_next_move_is_only_noted(tmp_path):
    def exits(name, *states):
        path = save_npz(tmp_path / f"{name}.npz", both(script((IDLE, 5), (GUARD, 20), *states)))
        return extract_shield_exits(load_telemetry(path, SIDES)[0])

    [quick], _ = exits("quick", (GUARD_OFF, 11), (0x37, 30))
    [slow], _ = exits("slow", (GUARD_OFF, 11), (IDLE, 30), (0x37, 30))
    assert (quick.option, quick.meta["follow_up"]) == ("shield_drop", "catch")
    assert (slow.option, slow.meta["follow_up"]) == ("shield_drop", None)
    [parry], _ = exits("parry", (GUARD_OFF, 3), (BLOCK, 12), (IDLE, 30))
    assert parry.option == "shield_drop" and parry.meta["parried"] and not parry.meta["blocked"]
    # A parry with the button still held raises a new shield, which has an exit of its own.
    first, second = exits("again", (GUARD_OFF, 3), (BLOCK, 8), (GUARD, 9), (0x1F, 20))[0]
    assert (first.meta["parried"], second.option, second.meta["parried"]) == (True, "spotdodge", False)
    assert exits("held") == ([], 1)
    assert exits("lost", (np.nan, 3), (0x1F, 20)) == ([], 1)  # what came first is not known


# ------------------------------------------------------------------------------ export


def test_export(tmp_path):
    seat = script((IDLE, 5), (HANG, 20, LEFT), (FALL, 4), (DOUBLE_JUMP, 40), (GUARD, 20), (0x37, 30))
    other = script((IDLE, 5), (HANG, 20, RIGHT), (0x79, 30), (IDLE, 1))
    path = tmp_path / "SecretPlayer-labels-253.npz"
    save_npz(path, both(seat, other), player=np.array(["SecretPlayer"] * 2))
    renders = [
        spec(r, match="card-000253", telemetry_path=path, video_path=tmp_path / f"SecretPlayer-{r}.mkv", time_offset_s=o)
        for r, o in (("webcam", -3.537), ("hdmi", 0.25), ("pc", 0.0))
    ]
    good, bad = TimingAudit(True, 0.01, 1.0, (), 20), verify_match_timing(FRAMES / 60 * 1.01, FRAMES, 0.0)
    audits = {"card-000253_webcam": good, "card-000253_hdmi": good, "card-000253_pc": bad}
    report = export_paired_pilot(renders, audits, tmp_path / "out")
    rows, manifest = (read_jsonl(tmp_path / "out" / f"{name}.jsonl") for name in ("records", "manifest"))
    assert report == json.loads((tmp_path / "out" / "timing_audit.json").read_text())
    assert report["records"] == len(rows) and report["excluded"] == ["card-000253_pc"]
    assert {r["render_id"] for r in rows} == {"card-000253_webcam", "card-000253_hdmi"}
    assert {(m["match_id"], m["split"]) for m in manifest} == {("card-000253", "dev")}
    assert [m["timing_ok"] for m in manifest] == [True, True, False] and "frames" not in manifest[2]
    assert manifest[0]["ledge_option"] == {"drop_double_jump": 1, "normal_getup": 1}
    assert manifest[0]["shield_exit"] == {"grab_oos": 1}
    assert manifest[0]["seat_to_side"] == {"0": "right", "1": "left"}
    drops = [r for r in rows if r["labels"]["ledge_option"] == "drop_double_jump" and r["record"] == "ledge_option"]
    assert drops[1]["video_t"] - drops[0]["video_t"] == pytest.approx(3.787) and drops[0]["screen_side"] == "right"
    for file in (tmp_path / "out").iterdir():
        text = file.read_text()
        assert "NaN" not in text
        assert not any(word in text for word in ("SecretPlayer", str(tmp_path), ".npz", ".mkv", "/"))


def test_export_needs_an_audit_and_clean_splits(tmp_path):
    good = TimingAudit(True, 0.0, None, (), 2)
    with pytest.raises(ValueError, match="one timing audit per render"):
        export_paired_pilot([spec()], {}, tmp_path / "out")
    with pytest.raises(ValueError, match="DEV ONLY"):
        export_paired_pilot([spec(match="253", split="test")], {"253_webcam": good}, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_unstored_as_neutral_is_opt_in_preserves_provenance_and_keeps_state_events_independent(tmp_path):
    # Seat 0 shields and does shield_drop (0x1D) on a frame where stored=False (controller released).
    seat0 = script((IDLE, 5), (GUARD, 15), (0x1D, 15), (IDLE, 10))
    seat1 = script((IDLE, 45))
    state_path = save_csv(tmp_path / "state.csv", both(seat0, seat1))
    n = len(seat0)
    frames = np.arange(0, n, dtype=np.int64)
    s0_stored = np.ones(n, dtype=bool)
    s0_stored[20:] = False  # shield_drop at index 20 (frame 21) has stored=False
    s0_cmd = np.where(s0_stored, 1, 0).astype(np.uint32)
    s0_stick = np.zeros((n, 2), dtype=np.int8)
    s1_stored = np.ones(n, dtype=bool)
    s1_cmd = np.ones(n, dtype=np.uint32)
    s1_stick = np.zeros((n, 2), dtype=np.int8)
    labels_path = tmp_path / "labels.npz"
    np.savez(
        labels_path,
        frame=frames,
        seat0_command=s0_cmd,
        seat0_stick=s0_stick,
        seat0_stored=s0_stored,
        seat1_command=s1_cmd,
        seat1_stick=s1_stick,
        seat1_stored=s1_stored,
    )
    sp = spec("webcam", telemetry_path=state_path, labels_path=labels_path)

    # Default: missing inputs stay masked, yet shield_drop stays eligible for state-only labels!
    strict = ingest_render(sp)
    drop_strict = [e for e in strict.events if e["record"] == "shield_exit" and e["labels"]["shield_exit"] == "shield_drop"][0]
    assert drop_strict["label_mask"]["shield_exit"] is True
    assert drop_strict["label_mask"]["action"] is False
    assert drop_strict["labels"]["action"] is None
    assert drop_strict["action_stored"] is False
    assert drop_strict["action_provenance"] == "missing"

    s_strict = paired_ingest.sensitivity_summary(strict)
    assert s_strict["shield_exit"]["by_class"]["shield_drop"] == {
        "total": 1,
        "state_only_usable": 1,
        "with_stored_action": 0,
        "with_inferred_neutral": 0,
    }

    # Opt-in sensitivity mode: fills neutral with explicit inferred_neutral provenance and keeps raw action_stored=False.
    sens = ingest_render(sp, unstored_as_neutral=True)
    drop_sens = [e for e in sens.events if e["record"] == "shield_exit" and e["labels"]["shield_exit"] == "shield_drop"][0]
    assert drop_sens["label_mask"]["shield_exit"] is True
    assert drop_sens["label_mask"]["action"] is True
    assert drop_sens["labels"]["action"] == {"command": 0, "stick_x": 0, "stick_y": 0}
    assert drop_sens["action_stored"] is False
    assert drop_sens["action_provenance"] == "inferred_neutral"

    s_sens = paired_ingest.sensitivity_summary(sens)
    assert s_sens["shield_exit"]["by_class"]["shield_drop"] == {
        "total": 1,
        "state_only_usable": 1,
        "with_stored_action": 0,
        "with_inferred_neutral": 1,
    }
    assert s_sens["frames"]["action_provenance"]["inferred_neutral"] > 0


def test_group_stitched_cards_and_bot_exclusion(tmp_path):
    # Stitched Ganondorf fight (cards 429-430-431) cannot cross splits with any constituent card.
    s_all = PairedMatchSpec(
        match_id="card-000429-430-431",
        render_id="ganon_full",
        source_kind="hdmi",
        video_path=tmp_path / "a.mp4",
        telemetry_path=tmp_path / "a.csv",
        seat_to_side={0: "left", 1: "right"},
        time_offset_s=0.0,
        split="dev",
        group="ganon-429-431",
    )
    s_part = PairedMatchSpec(
        match_id="card-000430",
        render_id="ganon_mid",
        source_kind="webcam",
        video_path=tmp_path / "b.mp4",
        telemetry_path=tmp_path / "b.csv",
        seat_to_side={0: "left", 1: "right"},
        time_offset_s=0.0,
        split="val",
    )
    with pytest.raises(ValueError, match="card 430 is in two splits"):
        validate_paired_splits([s_all, s_part])

    # Explicit group also prevents cross-split leakage across distinct match_ids.
    s_g2 = PairedMatchSpec(
        match_id="card-000432",
        render_id="other_in_group",
        source_kind="hdmi",
        video_path=tmp_path / "c.mp4",
        telemetry_path=tmp_path / "c.csv",
        seat_to_side={0: "left", 1: "right"},
        time_offset_s=0.0,
        split="val",
        group="ganon-429-431",
    )
    with pytest.raises(ValueError, match="group 'ganon-429-431' is in two splits"):
        validate_paired_splits([s_all, s_g2])

    # Bot check match 258 is refused when human_only=True.
    bot = PairedMatchSpec(
        match_id="card-000258",
        render_id="bot_258",
        source_kind="pc_replay",
        video_path=tmp_path / "bot.mp4",
        telemetry_path=tmp_path / "bot.csv",
        seat_to_side={0: "left", 1: "right"},
        time_offset_s=0.0,
        split="dev",
        is_human=False,
    )
    validate_paired_splits([bot], human_only=False)
    with pytest.raises(ValueError, match="non-human/bot"):
        validate_paired_splits([bot], human_only=True)


# --------------------------------------------------------------------------- isolation


def evaluation_imports(source, package="smash_vl.readers"):
    """Every import of `smash_vl.eval` or `paired_ingest`, written in any way, at any depth."""
    found = []
    for node in ast.walk(ast.parse(source)):
        names = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = ".".join(package.split(".")[: len(package.split(".")) + 1 - node.level]) if node.level else ""
            module = ".".join(filter(None, (base, node.module)))
            names = [module, *(f"{module}.{a.name}" for a in node.names)]
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and " " not in node.value:
            names = [node.value]  # importlib.import_module("...")
        found += [n for n in names if n.startswith("smash_vl.eval") or "paired_ingest" in n]
    return found


def test_readers_never_import_the_evaluation_code():
    for bad in (
        "import smash_vl.eval.truth",
        "from smash_vl import eval",
        "from smash_vl.eval import paired_ingest",
        "def f():\n    from ..eval import metrics",
        "from .. import eval",
        "import importlib\nimportlib.import_module('smash_vl.eval.paired_ingest')",
    ):
        assert evaluation_imports(bad), bad
    files = sorted(READERS.rglob("*.py"))
    assert len(files) >= 8
    assert {f.name: evaluation_imports(f.read_text(encoding="utf-8")) for f in files} == {f.name: [] for f in files}


def test_loading_every_reader_loads_no_evaluation_code():
    code = (
        "import importlib, pathlib, sys\n"
        f"for f in pathlib.Path({str(READERS)!r}).glob('*.py'):\n"
        "    importlib.import_module('smash_vl.readers' if f.stem == '__init__' else f'smash_vl.readers.{f.stem}')\n"
        "print([m for m in sys.modules if m.startswith(('smash_vl.eval', 'smash_vl.m3'))])\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "[]"
