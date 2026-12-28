"""Score any fighter, stage, or ledge-departure reader against ground truth.

    python -m smash_vl.m3.eval_m3 fighters   --truth gold.jsonl --pred rows.jsonl
    python -m smash_vl.m3.eval_m3 stage      --truth gold.jsonl --pred rows.jsonl
    python -m smash_vl.m3.eval_m3 departures --truth annotations.jsonl --pred events.jsonl
    python -m smash_vl.m3.eval_m3 departures --truth m3_truth.csv --seats 0=left,1=right --pred events.jsonl

A reader is scored by its rows alone: `fighter_pos` and `stage_ledges` observations and
`LedgeDepartureEvent`s, whether they come from the classical M3 v2 or from a learned model.
Truth for positions uses the same row format, on the canonical 1280x720 picture:

- a value: this is where it is;
- no value and status `blank`: really not there (KO, cut), so any answer is false;
- no value and any other status: the labeller could not tell. Not scored.

The rules that keep the numbers honest:

- Truth sets the denominator. A frame without a row counts as unanswered, not as absent.
- Every error is given over answered frames and next to it over all frames.
- A share of nothing is `None`, never 0 or 1.
- A review sheet shows only what a detector found. It gives precision; recall stays `None`
  unless the caller says that a person listed every event (`complete=True`).
"""

from __future__ import annotations

import argparse
import bisect
import csv
import json
import math
import pathlib
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Collection, Iterable, Mapping, Sequence

from smash_vl.readers.ledge import OPTIONS, OUTCOMES, LedgeDepartureEvent
from smash_vl.readers.tracking import SCREEN, SIDES, STAGE_VERSION, Side
from smash_vl.schema import Observation, read_jsonl

HUMAN = "human"
Row = Observation | Mapping[str, Any]
Point = tuple[float, float]


# ------------------------------------------------------------------------- truth rows


def _truth_row(
    t: float, side: str, name: str, value: dict[str, Any] | None, source_id: str | None, frame: int, status: str | None
) -> Observation:
    status = status or ("ok" if value else "blank")
    return Observation(
        frame=frame, t=t, seen_since=None, screen_side=side, field=name, value=value, confidence=None,
        status=status, why="ground truth", model_version=HUMAN, source_id=source_id,
    )  # fmt: skip


def fighter_truth(
    t: float, side: Side, at: Point | None, *, source_id: str | None = None, frame: int = -1, status: str | None = None
) -> Observation:
    """One true fighter position, or `at=None` for a fighter that is not in play or not in the picture."""
    value = None if at is None else {"x": float(at[0]), "y": float(at[1]), "offscreen": False}
    return _truth_row(t, side, "fighter_pos", value, source_id, frame, status)


def stage_truth(
    t: float,
    left: Point | None,
    right: Point | None,
    *,
    source_id: str | None = None,
    frame: int = -1,
    width: float | None = None,
) -> Observation:
    """True ledge corners. Leave out a corner that cannot be labelled; no corner and no width means no stage."""
    value = {"left_ledge": left and list(left), "right_ledge": right and list(right), "stage_width_px": width}
    if left and right and width is None:
        value["stage_width_px"] = float(right[0] - left[0])
    known = any(v is not None for v in value.values())
    return _truth_row(t, "global", "stage_ledges", value if known else None, source_id, frame, None)


def _get(row: Any, name: str) -> Any:
    return row.get(name) if isinstance(row, Mapping) else getattr(row, name)


def _by_source(truth: Iterable[Any], pred: Iterable[Any]) -> dict[str | None, tuple[list[Any], list[Any]]]:
    """Rows of each video. Times of different videos overlap, so they must never meet.

    One side without any `source_id` is accepted only when the other names a single video.
    """
    truth, pred = list(truth), list(pred)
    names = [{_get(r, "source_id") for r in rows} for rows in (truth, pred)]
    if {None} in names and all(len(n) <= 1 for n in names):
        return {next(iter((names[0] | names[1]) - {None}), None): (truth, pred)}
    if None in names[0] | names[1]:
        raise ValueError("rows without source_id cannot be told apart from those of several videos")
    out: dict[str | None, tuple[list[Any], list[Any]]] = {name: ([], []) for name in sorted(names[0] | names[1])}
    for k, rows in enumerate((truth, pred)):
        for r in rows:
            out[_get(r, "source_id")][k].append(r)
    return out


def _series(rows: Iterable[Any], name: str, side: str) -> tuple[list[float], list[Any]]:
    mine = sorted(
        (r for r in rows if _get(r, "field") == name and _get(r, "screen_side") == side), key=lambda r: _get(r, "t")
    )
    times = [float(_get(r, "t")) for r in mine]
    if len(set(times)) != len(times):
        raise ValueError(f"two {name} rows for {side!r} at one time")
    return times, mine


def _nearest(times: Sequence[float], t: float, max_dt: float) -> int | None:
    k = bisect.bisect_left(times, t)
    near = [i for i in (k - 1, k) if 0 <= i < len(times)]
    best = min(near, key=lambda i: abs(times[i] - t), default=None)
    return best if best is not None and abs(times[best] - t) <= max_dt + 1e-6 else None


def _answers(truth_t: Sequence[float], pred_t: Sequence[float], max_dt: float) -> list[tuple[int, int | None]]:
    """`(truth index, prediction index or None)` for every truth sample that has to be answered.

    Truth may be denser than the video (60 per second against 30). Of several samples nearest
    to one row only the closest counts. A sample with no row near it stays, unanswered.
    """
    near = [_nearest(pred_t, t, max_dt) for t in truth_t]
    closest: dict[int, int] = {}
    for i, j in enumerate(near):
        if j is not None and (j not in closest or abs(truth_t[i] - pred_t[j]) < abs(truth_t[closest[j]] - pred_t[j])):
            closest[j] = i
    return [(i, j) for i, j in enumerate(near) if j is None or closest[j] == i]


def _share(part: float, whole: float) -> float | None:
    return part / whole if whole else None


def _quantile(values: Sequence[float], q: float) -> float | None:
    """Linear interpolation between order statistics."""
    if not values:
        return None
    ordered = sorted(values)
    at = q * (len(ordered) - 1)
    low = math.floor(at)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (at - low) * (ordered[high] - ordered[low])


# --------------------------------------------------------------------------- fighters


@dataclass(slots=True)
class _Shot:
    """One fighter that is really in the picture, and what the tracker said about it."""

    side: Side
    error: float | None  # None: not answered
    swapped: bool | None  # None: cannot be judged
    phase: str = "apart"  # crossing, after, apart
    width: float | None = None


def _position(row: Any) -> tuple[str, Point | None]:
    """`(ok | offscreen | blank | unknown, point)` of a fighter row."""
    value = None if row is None else _get(row, "value")
    if value is None:
        return ("blank" if row is not None and _get(row, "status") == "blank" else "unknown"), None
    return ("offscreen" if value.get("offscreen") else "ok"), (float(value["x"]), float(value["y"]))


def _fighter_block(shots: Sequence[_Shot], pck_px: Sequence[float]) -> dict[str, Any]:
    errors = [s.error for s in shots if s.error is not None]
    judged = [s for s in shots if s.swapped is not None]
    swaps = sum(bool(s.swapped) for s in judged)
    out: dict[str, Any] = {"frames": len(shots), "answered": len(errors), "coverage": _share(len(errors), len(shots))}
    for px in pck_px:
        right = sum(e <= px for e in errors)
        out[f"pck_{px:g}_answered"] = _share(right, len(errors))
        out[f"pck_{px:g}_all"] = _share(right, len(shots))
    out |= {"median_px": _quantile(errors, 0.5), "p95_px": _quantile(errors, 0.95)}
    return out | {"swap_checked": len(judged), "swaps": swaps, "swap_rate": _share(swaps, len(judged))}


def evaluate_fighter_tracking(
    truth: Iterable[Row],
    pred: Iterable[Row],
    *,
    stage: Iterable[Row] | None = None,
    pck_px: Sequence[float] = (15.0, 30.0),
    crossing_px: float = 80.0,
    after_s: float = 0.5,
    swap_px: float = 30.0,
    close_width_px: float = 1100.0,
    max_dt: float = 0.02,
) -> dict[str, Any]:
    """Coverage, pixel error, and identity of `fighter_pos` rows.

    An answer is swapped when it lies within `swap_px` of the opponent, closer to the opponent
    than to the right fighter, and further than the tightest PCK radius from the right one.
    Where the two fighters are closer together than that radius, nobody can tell, and the frame
    is left out of `swap_checked`.

    `crossing` holds the frames with `|x1 - x2| < crossing_px`, and `after_crossing` the
    `after_s` that follow: a swap made while the two overlap only becomes visible then.
    `close_zoom` needs the true stage width, so it is `None` without `stage` truth. The width a
    tracker claims is never used for this.
    """
    tight = min(pck_px)
    shots: list[_Shot] = []
    windows = swapped_windows = false_answers = offscreen_answers = 0
    pred = [r for r in pred if _get(r, "field") == "fighter_pos"]
    truth = [r for r in truth if _get(r, "field") == "fighter_pos"]
    sources = _by_source(truth, pred)
    widths = _true_widths(stage, sources) if stage is not None else None
    for source, (true_rows, pred_rows) in sources.items():
        series = {side: _series(true_rows, "fighter_pos", side) for side in SIDES}
        there = {
            side: {t: p for t, r in zip(*series[side]) for kind, p in [_position(r)] if kind == "ok"} for side in SIDES
        }
        both = sorted(there["left"].keys() & there["right"].keys())
        spans = _spans(both, [abs(there["left"][t][0] - there["right"][t][0]) < crossing_px for t in both])
        hit = [False] * len(spans)
        windows += len(spans)
        for side in SIDES:
            other = SIDES[side == "left"]
            times, rows = series[side]
            pred_t, answers = _series(pred_rows, "fighter_pos", side)
            for i, j in _answers(times, pred_t, max_dt):
                t = times[i]
                state, at = _position(rows[i])
                said, guess = _position(answers[j]) if j is not None else ("unknown", None)
                if state == "unknown":
                    continue
                if state != "ok":
                    # A bubble is the right answer for a fighter outside the picture.
                    false_answers += said == "ok"
                    continue
                shot = _Shot(side, None, None)
                if said == "offscreen":
                    offscreen_answers += 1
                elif guess is not None:
                    shot.error = math.dist(guess, at)
                    rival = there[other].get(t)
                    if rival is not None and math.dist(rival, at) > tight:
                        away = math.dist(guess, rival)
                        shot.swapped = away <= swap_px and away < shot.error and shot.error > tight
                for k, (start, end) in enumerate(spans):
                    if start <= t <= end:
                        shot.phase = "crossing"
                    elif end < t <= end + after_s and shot.phase == "apart":
                        shot.phase = "after"
                    else:
                        continue
                    hit[k] |= bool(shot.swapped)
                if widths is not None:
                    where = widths.get(source, ([], []))
                    k = _nearest(where[0], t, max_dt)
                    shot.width = None if k is None else where[1][k]
                shots.append(shot)
        swapped_windows += sum(hit)

    def block(keep: Iterable[_Shot]) -> dict[str, Any]:
        return _fighter_block(list(keep), pck_px)

    out: dict[str, Any] = {"both": block(shots)}
    out |= {side: block(s for s in shots if s.side == side) for side in SIDES}
    out["false_answers"], out["offscreen_answers"] = false_answers, offscreen_answers
    out["crossing"] = block(s for s in shots if s.phase == "crossing") | {
        "windows": windows,
        "windows_with_swap": swapped_windows,
    }
    out["after_crossing"] = block(s for s in shots if s.phase == "after")
    out["close_zoom"] = out["wide_view"] = None
    if widths is not None:
        out["close_zoom"] = block(s for s in shots if s.width is not None and s.width >= close_width_px)
        out["wide_view"] = block(s for s in shots if s.width is not None and s.width < close_width_px)
        out["width_unknown"] = sum(s.width is None for s in shots)
    return out | {"close_width_px": close_width_px, "crossing_px": crossing_px, "videos": len(sources)}


def _spans(times: Sequence[float], inside: Sequence[bool]) -> list[tuple[float, float]]:
    """First and last time of each unbroken run of `inside`; a long hole in the labels breaks it too."""
    out: list[tuple[float, float]] = []
    limit = _break_s(times)
    last: float | None = None
    for t, yes in zip(times, inside, strict=True):
        if yes:
            if last is not None and t - last <= limit:
                out[-1] = (out[-1][0], t)
            else:
                out.append((t, t))
        last = t if yes else None
    return out


def _break_s(times: Sequence[float]) -> float:
    """Labels further apart than this do not describe one unbroken stretch of video."""
    steps = [b - a for a, b in zip(times, times[1:])]
    return max(1.0, 3.0 * statistics.median(steps)) if steps else 1.0


def _true_widths(stage: Iterable[Row], sources: Mapping[str | None, Any]) -> dict[str | None, tuple[list, list]]:
    rows = [r for r in stage if _get(r, "field") == "stage_ledges" and _get(r, "value")]
    if any(_get(r, "model_version") == STAGE_VERSION for r in rows):
        raise ValueError("stage truth must not come from the stage tracker")
    names = {_get(r, "source_id") for r in rows}
    if names == {None} and len(sources) == 1:
        groups = {next(iter(sources)): rows}
    elif None in names or (None in sources and rows):
        raise ValueError("stage truth and fighter truth must name their videos in the same way")
    else:
        groups = {name: [r for r in rows if _get(r, "source_id") == name] for name in names}
    out = {}
    for name, mine in groups.items():
        times, mine = _series(mine, "stage_ledges", "global")
        wide = [(t, _width(_get(r, "value"))) for t, r in zip(times, mine)]
        wide = [(t, w) for t, w in wide if w is not None]
        out[name] = ([t for t, _ in wide], [w for _, w in wide])
    return out


def _width(value: Mapping[str, Any]) -> float | None:
    left, right = value.get("left_ledge"), value.get("right_ledge")
    if left and right:
        return float(right[0]) - float(left[0])
    return None if value.get("stage_width_px") is None else float(value["stage_width_px"])


# ------------------------------------------------------------------------------ stage


def evaluate_stage_ledges(truth: Iterable[Row], pred: Iterable[Row], *, max_dt: float = 0.02) -> dict[str, Any]:
    """Coverage, corner error, and longest unknown stretch of `stage_ledges` rows.

    A truth row with one labelled corner still asks for the stage, and scores that corner only.
    Corners outside the picture, where a label can only come from telemetry, are kept apart.
    The gap runs from the first unanswered label to the next answered one. Sparse labels
    therefore blur it: label every frame where the gap matters.
    """
    truth = [r for r in truth if _get(r, "field") == "stage_ledges"]
    pred = [r for r in pred if _get(r, "field") == "stage_ledges"]
    sources = _by_source(truth, pred)
    errors: dict[tuple[str, bool], list[float]] = defaultdict(list)
    labelled: Counter[str] = Counter()
    frames = answered = false_answers = 0
    gap, gap_at = 0.0, None
    for source, (true_rows, pred_rows) in sources.items():
        times, rows = _series(true_rows, "stage_ledges", "global")
        pred_t, answers = _series(pred_rows, "stage_ledges", "global")
        asked: list[tuple[float, bool]] = []
        for i, j in _answers(times, pred_t, max_dt):
            want = _get(rows[i], "value")
            got = _get(answers[j], "value") if j is not None else None
            if want is None:
                false_answers += got is not None and _get(rows[i], "status") == "blank"
                continue
            frames += 1
            answered += got is not None
            asked.append((times[i], got is not None))
            for corner in ("left_ledge", "right_ledge"):
                if want.get(corner):
                    labelled[corner] += 1
                    if got is not None:
                        x, y = want[corner]
                        inside = 0 <= x < SCREEN[0] and 0 <= y < SCREEN[1]
                        errors[corner, inside].append(math.dist(got[corner], (x, y)))
        long, at = _longest_gap(asked)
        if long > gap:
            gap, gap_at = long, {"source_id": source, "t": at}

    def corner(names: Sequence[str]) -> dict[str, Any]:
        inside, outside = ([e for n in names for e in errors[n, k]] for k in (True, False))
        return {
            "labelled": sum(labelled[n] for n in names),
            "answered": len(inside) + len(outside),
            "median_px": _quantile(inside, 0.5),
            "p95_px": _quantile(inside, 0.95),
            "out_of_view": {"answered": len(outside), "median_px": _quantile(outside, 0.5)},
        }

    return {
        "frames": frames,
        "answered": answered,
        "coverage": _share(answered, frames),
        "false_answers": false_answers,
        "left_ledge": corner(["left_ledge"]),
        "right_ledge": corner(["right_ledge"]),
        "both_ledges": corner(["left_ledge", "right_ledge"]),
        "longest_gap_s": gap if frames else None,
        "longest_gap_at": gap_at,
        "videos": len(sources),
    }


def _longest_gap(asked: Sequence[tuple[float, bool]]) -> tuple[float, float | None]:
    times = [t for t, _ in asked]
    limit = _break_s(times)
    step = statistics.median([b - a for a, b in zip(times, times[1:])]) if len(times) > 1 else 0.0
    best: tuple[float, float | None] = (0.0, None)
    start = last = None
    for t, ok in asked:
        if start is not None and (ok or t - last > limit):
            end = t if t - last <= limit else last + step
            best = max(best, (end - start, start), key=lambda g: g[0])
            start = None
        if not ok and start is None:
            start = t
        last = t
    if start is not None:
        best = max(best, (last + step - start, start), key=lambda g: g[0])
    return best


# ------------------------------------------------------------------ departures: truth


@dataclass(slots=True)
class TrueDeparture:
    """One departure that really happened. `None` for an answer that nobody gave."""

    t_depart: float
    screen_side: Side
    ledge_side: Side
    observed_option: str | None = None
    outcome_2s: str | None = None
    source_id: str | None = None
    t_grab: float | None = None
    raw_option: str | None = None  # the telemetry's own name for it
    timed_by_model: bool = False  # the time was copied from a prediction, so it proves nothing about timing

    def __post_init__(self) -> None:
        if self.screen_side not in SIDES or self.ledge_side not in SIDES:
            raise ValueError(f"sides must be left or right, got {self.screen_side!r}, {self.ledge_side!r}")
        if self.observed_option is not None and self.observed_option not in OPTIONS:
            raise ValueError(f"unknown option {self.observed_option!r}")
        if self.outcome_2s is not None and self.outcome_2s not in OUTCOMES:
            raise ValueError(f"unknown outcome {self.outcome_2s!r}")


@dataclass(slots=True)
class LedgeTruth:
    """Departures that happened, and what is known about the rest.

    `complete` says that a person or telemetry listed every departure. Only then is a
    prediction that matches nothing false, and only then does recall mean anything.
    """

    events: list[TrueDeparture]
    rejected: list[TrueDeparture] = field(default_factory=list)  # a reviewer saw no such event here
    unreviewed: list[TrueDeparture] = field(default_factory=list)  # nobody answered: never scored
    complete: bool = False
    open_holds: int = 0  # still hanging when the data ends


def load_review_annotations(path: str | pathlib.Path, *, complete: bool = False) -> LedgeTruth:
    """Read the `annotations.jsonl` saved from a `review_clips` page. Stock-loss rows are skipped.

    To measure recall, a person lists the departures the detector missed as extra rows with
    `clip_valid: true`, no `predicted` block, and their own `t_depart`, then passes `complete=True`.
    """
    truth = LedgeTruth([], complete=complete)
    for number, row in enumerate(read_jsonl(path), 1):
        if row.get("event_type", "ledge_departure") != "ledge_departure":
            continue
        valid = row.get("clip_valid")
        if valid not in (True, False, None):
            raise ValueError(f"row {number}: clip_valid must be true, false or null, got {valid!r}")
        event = TrueDeparture(
            t_depart=float(row["t_depart"]),
            screen_side=row["screen_side"],
            ledge_side=row["ledge_side"],
            observed_option=row.get("observed_option") if valid else None,
            outcome_2s=row.get("outcome_2s") if valid else None,
            source_id=row.get("source_id"),
            t_grab=None if row.get("t_grab") is None else float(row["t_grab"]),
            timed_by_model="predicted" in row,
        )
        {True: truth.events, False: truth.rejected, None: truth.unreviewed}[valid].append(event)
    return truth


M3_TRUTH_COLUMNS = (
    "frame", "video_s", "seat", "fighter_kind", "in_play", "x", "y", "vx", "vy", "facing",
    "situation", "status", "hitlag", "ledge_x", "ledge_y", "ledge_event",
)  # fmt: skip
HOLD_STATUS = frozenset((0x75, 0x76, 0x77))
FALL_STATUS = frozenset((0x0E, 0x0F))
JUMP_AERIAL_STATUS = frozenset((0x0C, 0x0D))  # Jigglypuff's five midair jumps are all 0x0D
DEAD_STATUS = 0xB5
# Ways off the ledge that are no option of ours (trumped, tether) stay `unknown`, with their raw name.
_STATUS_OPTION: dict[int, tuple[str, str]] = {
    0x78: ("attack", "getup_attack"),
    0x79: ("climb", "normal_getup"),
    0x7A: ("roll", "roll"),
    **{code: ("jump", "jump") for code in (0x7B, 0x7C, 0x7D)},
    **{code: ("drop", "drop_aerial_or_regrab") for code in (0x0E, 0x0F)},
    0x116: ("trumped", "unknown"),
    **{code: ("tether", "unknown") for code in range(0xF8, 0xFE)},
}
_EVENT_OPTION = {
    **{raw: option for raw, option in _STATUS_OPTION.values()},
    "hit": "hit_on_ledge",
    "damage": "hit_on_ledge",
    "getup": "normal_getup",
    "escape": "roll",
    "fall": "drop_aerial_or_regrab",
    "robbed": "unknown",
}


@dataclass(slots=True)
class TelemetryRow:
    """One seat in one frame, in world units with y up."""

    frame: int
    t: float
    side: Side
    in_play: bool
    x: float
    y: float
    status: int
    hitlag: float
    ledge: Point | None
    event: str


@dataclass(slots=True)
class M3Truth:
    rows: dict[Side, list[TelemetryRow]]
    departures: LedgeTruth
    ledges: dict[Side, Point]  # world corners, as far as somebody grabbed them
    source_id: str | None = None


def _int(text: str) -> int:
    text = text.strip()
    return int(text, 16) if text.lower().startswith("0x") else int(float(text))


def load_m3_truth(
    path: str | pathlib.Path,
    seat_sides: Mapping[int, Side],
    *,
    source_id: str | None = None,
    damage_status: Collection[int] = (),
) -> M3Truth:
    """Read a privacy-safe `m3_truth.csv` (docs/BENCHMARK-WEBCAM-V2-AND-M3-TRUTH.md).

    The header must hold exactly the agreed columns: an extra one may carry private telemetry.
    `seat_sides` has no default, because seat 0 is not always the left HUD.

    A departure is the first frame after an unbroken run of hold states. Its option comes from
    that frame's status, or from a `leave:<option>` event for what no status code names (hits).

    The table has no damage column. Who was hit is only known when `damage_status` lists the
    status codes of a fighter being hit. Without them, a window with any hitlag gets no outcome
    (`None`, not scored), while one without hitlag is certainly `escaped_no_hit`.
    """
    if sorted(seat_sides.values()) != ["left", "right"]:
        raise ValueError(f"seat_sides must name one left and one right seat, got {dict(seat_sides)}")
    rows: dict[Side, list[TelemetryRow]] = {side: [] for side in SIDES}
    with open(path, encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if set(reader.fieldnames or ()) != set(M3_TRUTH_COLUMNS):
            odd = sorted(set(reader.fieldnames or ()) ^ set(M3_TRUTH_COLUMNS))
            raise ValueError(f"not an m3_truth.csv: missing or extra columns {odd}")
        for r in reader:
            side = seat_sides[int(r["seat"])]
            flag = r["in_play"].strip().lower()
            if flag not in ("0", "1", "true", "false"):
                raise ValueError(f"in_play must be 0 or 1, got {flag!r}")
            status = _int(r["status"])
            held = status in HOLD_STATUS and r["ledge_x"].strip() and r["ledge_y"].strip()
            rows[side].append(
                TelemetryRow(
                    frame=int(r["frame"]),
                    t=float(r["video_s"]),
                    side=side,
                    in_play=flag in ("1", "true"),
                    x=float(r["x"]),
                    y=float(r["y"]),
                    status=status,
                    hitlag=float(r["hitlag"] or 0),
                    # The grabbed corner keeps its old value after the release: read it while holding only.
                    ledge=(float(r["ledge_x"]), float(r["ledge_y"])) if held else None,
                    event=r["ledge_event"].strip(),
                )
            )
    if not all(rows.values()):
        raise ValueError("m3_truth.csv must hold rows of both seats")
    for mine in rows.values():
        mine.sort(key=lambda r: r.t)
    corners = {s: [r.ledge for mine in rows.values() for r in mine if r.ledge and _ledge_side(r) == s] for s in SIDES}
    truth = M3Truth(rows, LedgeTruth([], complete=True), {}, source_id)
    for side, found in corners.items():
        if found:
            truth.ledges[side] = (statistics.median(p[0] for p in found), statistics.median(p[1] for p in found))
    for side in SIDES:
        _find_departures(truth, side, frozenset(damage_status))
    truth.departures.events.sort(key=lambda e: e.t_depart)
    return truth


def _ledge_side(row: TelemetryRow) -> Side:
    return "left" if row.ledge[0] < 0 else "right"


def _is_cut(before: Any, now: Any, cut_s: float) -> bool:
    """Whether telemetry between two rows was lost. A console that froze skips no frame number."""
    return now.t - before.t > cut_s and now.frame != before.frame + 1


def _find_departures(truth: M3Truth, side: Side, damage: frozenset[int], cut_s: float = 0.1) -> None:
    rows = truth.rows[side]
    start: int | None = None
    for k in range(len(rows) + 1):
        holding = k < len(rows) and rows[k].status in HOLD_STATUS and rows[k].in_play
        cut = k == len(rows) or (k > 0 and _is_cut(rows[k - 1], rows[k], cut_s))
        if start is not None and (cut or not holding):
            held = [r for r in rows[start:k] if r.ledge]
            if cut:
                truth.departures.open_holds += 1
            elif not held:
                raise ValueError(f"hold at {rows[start].t} s has no ledge position")
            else:
                option, raw = _option_of(rows[k], rows[k - 1], damage)
                if option == "drop_aerial_or_regrab" and rows[k].status in FALL_STATUS:
                    prev = rows[k]
                    for nxt in rows[k + 1 :]:
                        if _is_cut(prev, nxt, cut_s) or nxt.t - rows[k].t > 0.4 or not nxt.in_play:
                            break
                        prev = nxt
                        if nxt.status in JUMP_AERIAL_STATUS:
                            option, raw = "drop_double_jump", "drop_jump_aerial"
                            break
                        if nxt.status not in FALL_STATUS:
                            break
                truth.departures.events.append(
                    TrueDeparture(
                        t_depart=rows[k].t,
                        screen_side=side,
                        ledge_side=_ledge_side(held[-1]),
                        observed_option=option,
                        outcome_2s=_outcome_of(truth, side, k, option, damage, cut_s),
                        source_id=truth.source_id,
                        t_grab=rows[start].t,
                        raw_option=raw,
                    )
                )
            start = None
        if holding and start is None:
            start = k


def _option_of(row: TelemetryRow, before: TelemetryRow, damage: frozenset[int]) -> tuple[str, str]:
    raw, option = _STATUS_OPTION.get(row.status, (f"status_{row.status:#x}", None))
    if option is None and row.status in damage:
        raw, option = "hit", "hit_on_ledge"
    event = next((r.event for r in (row, before) if r.event.startswith("leave:")), None)
    if event is not None:
        name = event.removeprefix("leave:").strip().lower()
        said = _EVENT_OPTION.get(name)
        if option is None:
            raw, option = name, said
        elif said is not None and said != option:
            raise ValueError(f"at {row.t} s the status says {option} but the event says {event}")
    return option or "unknown", raw


def _outcome_of(
    truth: M3Truth, side: Side, k: int, option: str, damage: frozenset[int], cut_s: float, window_s: float = 2.0
) -> str | None:
    """Same order as the reader: a lost stock, then footage that ends, then the first hit."""
    t0 = truth.rows[side][k].t
    other: Side = SIDES[side == "left"]
    contact = False
    hits: list[tuple[float, str]] = [(t0, "hit_taken")] if option == "hit_on_ledge" else []
    gone: dict[Side, float] = {}
    seen: dict[Side, float] = {}
    for who in SIDES:
        rows = truth.rows[who]
        first = bisect.bisect_left([r.t for r in rows], t0)
        last = t0
        for n in range(first, len(rows)):
            r = rows[n]
            if r.t > t0 + window_s + 1e-6 or r.t - last > cut_s:
                break
            last = r.t
            if who not in gone and (r.status == DEAD_STATUS or not r.in_play):
                gone[who] = r.t
            contact |= r.hitlag > 0
            before = rows[n - 1] if n else None
            fresh = before is None or before.status not in damage or (r.hitlag > 0 and before.hitlag <= 0)
            if r.status in damage and fresh and r.t > t0:
                hits.append((r.t, "hit_taken" if who == side else "hit_dealt"))
        seen[who] = last
    died = {who: any(r.status == DEAD_STATUS and t0 <= r.t <= t0 + window_s for r in truth.rows[who]) for who in SIDES}
    # `in_play` drops for both when a match ends, so alone it says nothing about who was KO'd.
    if died[side] or (side in gone and other not in gone):
        return "ko"
    if min(seen.values()) < t0 + window_s - cut_s and not died[other]:
        return "interrupted_clip"
    if side in gone and not died[other]:
        return "interrupted_clip"
    if hits:
        return min(hits)[1]
    return "escaped_no_hit" if damage or not contact else None


def world_to_screen(
    truth: M3Truth,
    stage: Iterable[Row],
    *,
    marker_height: Mapping[Side, float],
    ledges: Mapping[Side, Point] | None = None,
    max_dt: float = 0.02,
) -> list[Observation]:
    """Fighter truth in pixels, from telemetry and hand-labelled ledge corners.

    Each picture gets the one similarity that maps the two world corners onto the two labelled
    ones. It never uses a fighter. `marker_height` is how far the name-tag triangle stands above
    each fighter's position, in world units; measure it on development clips. Frames whose
    two corners are not labelled give no row.
    """
    world = dict(ledges or truth.ledges)
    if set(world) != set(SIDES):
        raise ValueError("both ledges are needed: nobody grabbed one of them, so pass `ledges`")
    stage = list(stage)
    if any(_get(r, "model_version") == STAGE_VERSION for r in stage):
        raise ValueError("projecting truth through predicted ledges would test the tracker against itself")
    times, labels = _series(stage, "stage_ledges", "global")

    def flat(p: Point) -> complex:
        return complex(p[0], -p[1])

    out = []
    for side in SIDES:
        for r in truth.rows[side]:
            k = _nearest(times, r.t, max_dt)
            value = _get(labels[k], "value") if k is not None else None
            if not value or not value.get("left_ledge") or not value.get("right_ledge"):
                continue
            left, right = complex(*value["left_ledge"]), complex(*value["right_ledge"])
            scale = (right - left) / (flat(world["right"]) - flat(world["left"]))
            at = left + scale * (flat((r.x, r.y + marker_height[side])) - flat(world["left"]))
            inside = r.in_play and 0 <= at.real < SCREEN[0] and 0 <= at.imag < SCREEN[1]
            point = (at.real, at.imag) if inside else None
            out.append(fighter_truth(r.t, side, point, source_id=truth.source_id, frame=r.frame))
    return out


# ---------------------------------------------------------------- departures: scoring


def match_in_time(truth_t: Sequence[float], pred_t: Sequence[float], tol: float) -> list[tuple[int, int]]:
    """1-to-1 pairs within `tol`: as many as possible, and among those the closest in total.

    Both inputs must rise. On a line some best matching never crosses, so this is exact.
    """
    n, m = len(truth_t), len(pred_t)
    best = [[(0, 0.0)] * (m + 1) for _ in range(n + 1)]  # (pairs, minus total distance)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            best[i][j] = max(best[i - 1][j], best[i][j - 1])
            away = abs(truth_t[i - 1] - pred_t[j - 1])
            if away <= tol + 1e-9:
                pairs, total = best[i - 1][j - 1]
                best[i][j] = max(best[i][j], (pairs + 1, total - away))
    out = []
    i, j = n, m
    while i and j:
        if best[i][j] == best[i - 1][j]:
            i -= 1
        elif best[i][j] == best[i][j - 1]:
            j -= 1
        else:
            out.append((i - 1, j - 1))
            i, j = i - 1, j - 1
    return out[::-1]


def _match(truth: Sequence[Any], pred: Sequence[Any], tol: float, *, sides: bool = True) -> list[tuple[Any, Any]]:
    """Matched events of one video, by fighter and ledge or, with `sides=False`, by time alone."""

    def groups(events: Sequence[Any]) -> dict[Any, list[Any]]:
        out = defaultdict(list)
        for e in sorted(events, key=lambda e: e.t_depart):
            out[(e.screen_side, e.ledge_side) if sides else None].append(e)
        return out

    mine, theirs = groups(truth), groups(pred)
    pairs = []
    for key in mine.keys() & theirs.keys():
        found = match_in_time([e.t_depart for e in mine[key]], [e.t_depart for e in theirs[key]], tol)
        pairs += [(mine[key][i], theirs[key][j]) for i, j in found]
    return pairs


def _without(events: Sequence[Any], used: Iterable[Any]) -> list[Any]:
    gone = {id(e) for e in used}
    return [e for e in events if id(e) not in gone]


def _agreement(pairs: Sequence[tuple[Any, Any]], name: str, labels: Sequence[str], no_answer: str) -> dict[str, Any]:
    """Confusion `[truth][prediction]` and shares for one of the two answers of an event.

    Truth `None` was not labelled and is left out. For options, truth `unknown` means that the
    reviewer could not tell either: it is in the matrix but cannot be got right or wrong.
    """
    labelled = [(getattr(t, name), getattr(p, name)) for t, p in pairs if getattr(t, name) is not None]
    matrix = {a: {b: 0 for b in labels} for a in labels}
    for a, b in labelled:
        matrix[a][b] += 1
    scored = [(a, b) for a, b in labelled if a != "unknown"]
    answered = [(a, b) for a, b in scored if b != no_answer or a == no_answer]
    right = sum(a == b for a, b in scored)
    common = Counter(a for a, _ in scored).most_common(1)
    return {
        "scored": len(scored),
        "answered": len(answered),
        "right": right,
        "accuracy_all": _share(right, len(scored)),
        "accuracy_answered": _share(right, len(answered)),
        "always_most_common": _share(common[0][1], len(scored)) if common else None,
        "confusion": matrix,
    }


def evaluate_ledge_departures(
    truth: LedgeTruth | Iterable[TrueDeparture],
    pred: Iterable[LedgeDepartureEvent | Mapping[str, Any]],
    *,
    tolerances_s: Sequence[float] = (0.5, 1.0),
) -> dict[str, Any]:
    """Match departures 1-to-1 by fighter, ledge, and time, then compare option and outcome.

    A plain list of departures counts as complete; `load_review_annotations` says itself whether
    it is. With incomplete truth, a prediction that matches nothing reviewed is `unjudged`:
    neither right nor false.

    `wrong_side` counts unmatched events that sit on a missed one in time but name the other
    fighter or ledge. With complete truth they already count as one false and one missed event.
    """
    if not isinstance(truth, LedgeTruth):
        truth = LedgeTruth(list(truth), complete=True)
    events = [LedgeDepartureEvent.from_dict(dict(p)) if isinstance(p, Mapping) else p for p in pred]
    parts = (truth.events, truth.rejected, truth.unreviewed)
    part_of = {id(e): k for k, part in enumerate(parts) for e in part}
    groups = _by_source([e for part in parts for e in part], events)
    out = {}
    for tol in tolerances_s:
        pairs: list[tuple[Any, Any]] = []
        missed: list[Any] = []
        false: list[Any] = []
        unjudged = wrong_fighter = wrong_ledge = 0
        for mine, theirs in groups.values():
            true, rejected, skipped = ([e for e in mine if part_of[id(e)] == k] for k in range(3))
            found = _match(true, theirs, tol)
            pairs += found
            lost = _without(true, (t for t, _ in found))
            rest = _without(theirs, (p for _, p in found))
            ignored = [p for _, p in _match(skipped, rest, tol)]
            rest = _without(rest, ignored)
            refuted = [p for _, p in _match(rejected, rest, tol)]
            slips = _match(lost, _without(rest, refuted), tol, sides=False)
            wrong_fighter += sum(t.screen_side != p.screen_side for t, p in slips)
            wrong_ledge += sum(t.screen_side == p.screen_side for t, p in slips)
            # Nobody leaves both ledges at once, so a slip of the ledge is false even when the list
            # of departures is not complete. The other fighter might have left one unlisted.
            bad = rest if truth.complete else [*refuted, *(p for t, p in slips if t.screen_side == p.screen_side)]
            unjudged += len(ignored) + len(rest) - len(bad)
            missed += lost
            false += bad
        hits = len(pairs)
        precision = _share(hits, hits + len(false))
        recall = _share(hits, hits + len(missed)) if truth.complete else None
        offsets = [p.t_depart - t.t_depart for t, p in pairs if not t.timed_by_model]
        both = precision is not None and recall is not None
        out[f"{tol:g}s"] = {
            "matched": hits,
            "missed": len(missed),
            "false": len(false),
            "unjudged": unjudged,
            "precision": precision,
            "recall": recall,
            "f1": 2 * hits / (2 * hits + len(false) + len(missed)) if both else None,
            "timed": len(offsets),
            "median_abs_dt_s": _quantile([abs(d) for d in offsets], 0.5),
            "median_dt_s": _quantile(offsets, 0.5),  # above 0: reported late
            "wrong_side": wrong_fighter + wrong_ledge,
            "wrong_fighter": wrong_fighter,
            "wrong_ledge": wrong_ledge,
            "option": _agreement(pairs, "observed_option", OPTIONS, "unknown"),
            "outcome_2s": _agreement(pairs, "outcome_2s", OUTCOMES, "interrupted_clip"),
            "missed_by_option": dict(Counter(e.observed_option or "not labelled" for e in missed)),
            "false_by_option": dict(Counter(e.observed_option for e in false)),
        }
    return {
        "truth_events": len(truth.events),
        "truth_complete": truth.complete,
        "rejected": len(truth.rejected),
        "unreviewed": len(truth.unreviewed),
        "open_holds": truth.open_holds,
        "raw_options": dict(Counter(e.raw_option for e in truth.events if e.raw_option)),
        "predicted_events": len(events),
        "at": out,
    }


# -------------------------------------------------------------------------------- CLI


def _rounded(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 4)
    if isinstance(value, dict):
        return {k: _rounded(v) for k, v in value.items()}
    return value


def _parse_seats(text: str) -> dict[int, Side]:
    return {int(seat): side.strip() for seat, side in (item.split("=") for item in text.split(","))}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score M3 rows and events against ground truth.")
    parser.add_argument("what", choices=("fighters", "stage", "departures"))
    parser.add_argument("--truth", required=True, help="truth rows or annotations (.jsonl), or m3_truth.csv")
    parser.add_argument("--pred", required=True, help="JSONL of observations or ledge departures")
    parser.add_argument("--max-dt", type=float, default=0.02, help="rows this close in time are one frame (s)")
    parser.add_argument("--close-width", type=float, default=1100.0, help="stage width that counts as close zoom (px)")
    parser.add_argument("--seats", type=_parse_seats, help="for m3_truth.csv, e.g. 0=left,1=right")
    parser.add_argument("--damage-status", type=_int, nargs="*", default=[], help="status codes of a fighter being hit")
    parser.add_argument("--complete", action="store_true", help="the annotations list every departure in the video")
    args = parser.parse_args(argv)
    pred = read_jsonl(args.pred)
    if args.what == "departures":
        if args.truth.endswith(".csv"):
            if not args.seats:
                parser.error("m3_truth.csv needs --seats")
            truth = load_m3_truth(args.truth, args.seats, damage_status=args.damage_status).departures
        else:
            truth = load_review_annotations(args.truth, complete=args.complete)
        result = evaluate_ledge_departures(truth, pred)
    else:
        if args.truth.endswith(".csv"):
            parser.error("telemetry is in world units: turn it into pixel rows with world_to_screen first")
        rows = read_jsonl(args.truth)
        if args.what == "stage":
            result = evaluate_stage_ledges(rows, pred, max_dt=args.max_dt)
        else:
            stage = [r for r in rows if r["field"] == "stage_ledges"] or None
            result = evaluate_fighter_tracking(
                rows, pred, stage=stage, close_width_px=args.close_width, max_dt=args.max_dt
            )
    print(json.dumps(_rounded(result), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
