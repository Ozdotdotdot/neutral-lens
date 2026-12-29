"""Is this capture good enough to carry telemetry labels? Run it before trusting a single one.

    python -m smash_vl.eval.capture_preflight VIDEO --states STATE --damage-model M.npz --report out.json

Four questions, each with its own function and its own gate:

1. `audit_video_cadence`: are there as many different pictures as the file claims?
2. `audit_hud_readiness`: does the game picture fill the frame, and can its HUD be read?
3. `verify_alignment_from_damage` / `_from_timer`: is `video_t = telemetry_t + offset`, and which
   seat is on which side? A spliced video has several offsets: `find_segments` splits it first.
4. `validate_camera_projection`: do projected world positions land where the name tags are?

`judge` turns the four answers into accept or reject, and `accepted_labels` refuses to give any
label without an accept. Videos are streamed: no function keeps more than two pictures.

This is evaluation code. It reads telemetry, so nothing under `smash_vl.readers` may import it.
The runbook is docs/CAPTURE-CARD-PREFLIGHT.md.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import re
import statistics
from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Callable, Iterable, Iterator, Literal, Mapping, NamedTuple, Sequence

import cv2
import numpy as np

from smash_vl.geometry import ScreenGeometry, iter_frames
from smash_vl.m3.eval_m3 import DEAD_STATUS, HOLD_STATUS, _quantile
from smash_vl.eval.paired_ingest import DEV_ONLY_CARDS
from smash_vl.eval.stage_camera import StageCamera, StageMap, similarity_camera
from smash_vl.readers.damage import DamageReader, observe_damage
from smash_vl.readers.localize import LocalizationResult, localize_video
from smash_vl.readers.timer import TimerReader, observe_timer
from smash_vl.readers.tracking import MARKER_HSV, SCREEN, SIDES, Side, _colour_mask, _in_hud, observe_tracking

PREFLIGHT_VERSION = "capture-preflight-v2"
FPS = 60.0
FRAME_S = 1.0 / FPS
STANDBY = 0x1D6  # waiting to respawn, as in paired_ingest
GRABBED_STATUS = frozenset((0x41, 0x42, 0x43, 0x46))  # held by the other fighter, as in paired_ingest
Frames = Iterable[tuple[int, float, np.ndarray]]


# ------------------------------------------------------------------------- provenance

# Where the pictures come from. A GO for one of them says nothing about another: a render has no
# USB or HDMI chain, no console seats, and no player names. `paired_ingest` calls the first two
# `pc_replay` and `hdmi`.
VIDEO_SOURCES = ("recompiled_render", "hdmi_capture", "webcam", "broadcast", "unspecified")
TAG_STYLES = ("generic_p1_p2", "player_name", "auto")
SPLITS = ("unassigned", "dev", "val", "test", "dev_locked")


@dataclass(frozen=True, slots=True)
class Provenance:
    """What every report and every label says about its video. `tag_style` is what was really used."""

    render_id: str
    video_source: str
    tag_style: str
    split: str = "unassigned"

    def __post_init__(self) -> None:
        for name, value, known in (
            ("video_source", self.video_source, VIDEO_SOURCES), ("tag_style", self.tag_style, TAG_STYLES), ("split", self.split, SPLITS),
        ):  # fmt: skip
            if value not in known:
                raise ValueError(f"{name} must be one of {known}, got {value!r}")


def locked_card(*names: str | pathlib.Path) -> int | None:
    """The number of a DEV-only card that an id or any part of a path names, so a new id frees nothing."""
    for name in names:
        for part in pathlib.Path(name).parts:
            for number in re.findall(r"\d+", part):
                if int(number) in DEV_ONLY_CARDS and re.search(rf"(card|pair|match)[-_]?(\d+-)*0*{int(number)}(?!\d)", part, re.IGNORECASE):
                    return int(number)
    return None


# -------------------------------------------------------------------------- telemetry


@dataclass(slots=True)
class StateRow:
    """One seat at the end of one game frame. World units, y up. `None`: the file does not say."""

    frame: int
    t: float  # telemetry clock, seconds
    seat: int
    x: float
    y: float
    status: int
    damage: float | None = None
    stocks: int | None = None
    timer_s: float | None = None  # what the game clock shows, counting down

    @property
    def in_play(self) -> bool:
        return self.status not in (DEAD_STATUS, STANDBY)


def load_state_rows(path: str | pathlib.Path, *, clock: Literal["file", "frame"] = "file") -> list[StateRow]:
    """State of both seats, from one of three private formats:

    - wide CSV: `frame`, then `x1, y1, damage1, status1, ...` and the same with 2. Seats are 1 and 2.
      The clock is `frame / 60`, which only holds where every game frame gave one picture.
    - `m3_truth.csv`: seats 0 and 1, clock `video_s`. It has no damage.
    - `state.npz`: arrays `(frames, 2)`, seats 0 and 1, clock `console_s`, game timer `time_left`.

    The file's clock is that of the live match, which stood still whenever the connection stalled:
    it fits a video of the live match only. A replay plays without those stalls, so its capture
    needs `clock="frame"`, which is `frame / 60`. The wrong choice shows as drift.
    """
    if clock not in ("file", "frame"):
        raise ValueError(f"unknown clock {clock!r}")
    if clock == "frame":
        return [replace(r, t=r.frame / FPS) for r in load_state_rows(path)]
    path = pathlib.Path(path)
    out: list[StateRow] = []
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as z:
            got = {k: z[k] for k in ("frame", "console_s", "time_left", "x", "y", "status", "damage", "stocks") if k in z}
        absent = sorted({"frame", "x", "y", "status"} - set(got))
        if absent:
            raise ValueError(f"state npz lacks {absent}")
        for i, frame in enumerate(got["frame"].tolist()):
            for seat in (0, 1):
                out.append(
                    StateRow(
                        int(frame),
                        float(got["console_s"][i]) if "console_s" in got else frame / FPS,
                        seat,
                        *(float(got[k][i, seat]) for k in ("x", "y")),
                        int(got["status"][i, seat]),
                        float(got["damage"][i, seat]) if "damage" in got else None,
                        int(got["stocks"][i, seat]) if "stocks" in got else None,
                        float(got["time_left"][i]) / FPS if "time_left" in got else None,
                    )
                )
        return out
    if path.suffix != ".csv":
        raise ValueError(f"telemetry must be .npz or .csv, got {path.suffix!r}")
    with open(path, encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        names = set(reader.fieldnames or ())
        if {"frame", "x1", "y1", "status1", "x2", "y2", "status2"} <= names:
            for r in reader:
                for seat in (1, 2):
                    damage, stocks = r.get(f"damage{seat}"), r.get(f"stocks{seat}")
                    out.append(
                        StateRow(
                            int(r["frame"]), int(r["frame"]) / FPS, seat, float(r[f"x{seat}"]), float(r[f"y{seat}"]),
                            int(r[f"status{seat}"], 0), float(damage) if damage else None, int(stocks) if stocks else None,
                        )
                    )  # fmt: skip
        elif {"frame", "video_s", "seat", "x", "y", "status"} <= names:
            for r in reader:
                out.append(
                    StateRow(
                        int(r["frame"]), float(r["video_s"]), int(r["seat"]),
                        float(r["x"]), float(r["y"]), int(r["status"], 0),
                    )
                )  # fmt: skip
        else:
            raise ValueError(f"unknown telemetry columns {sorted(names)}")
    return out


def _seats(state_rows: Iterable[StateRow]) -> dict[int, list[StateRow]]:
    seats: dict[int, list[StateRow]] = {}
    for r in state_rows:
        seats.setdefault(r.seat, []).append(r)
    if len(seats) != 2:
        raise ValueError(f"telemetry must hold two seats, got {sorted(seats)}")
    for rows in seats.values():
        rows.sort(key=lambda r: r.t)
    return dict(sorted(seats.items()))


# ------------------------------------------------------------------------------- tags


def port_tags(picture: np.ndarray) -> list[tuple[Side, float, float]]:
    """`(side, x, y)` of the triangle tip under every coloured `P1` or `P2` on a canonical picture.

    A player without a name gets these coloured letters. The classical tag reader looks for the
    white letters of a name, so it takes such a tag for scenery. This check needs both the triangle
    and the letters in the player's colour, so it is strict: what it gives can serve as truth.
    """
    hsv = cv2.cvtColor(picture, cv2.COLOR_BGR2HSV)
    out: list[tuple[Side, float, float]] = []
    for side in SIDES:
        mask = _colour_mask(hsv, MARKER_HSV[side])
        for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            x, y, w, h = cv2.boundingRect(contour)
            middle, tip = x + w / 2, y + h
            if not (12 <= w <= 20 and 6 <= h <= 12) or tip < 40 or _in_hud(middle, tip - h / 2):
                continue
            blob = mask[y:tip, x : x + w] > 0
            yy, xx = np.mgrid[0:h, 0:w] + 0.5
            ideal = np.abs(xx - w / 2) <= w / 2 * (1 - yy / h) + 0.8
            if (blob & ideal).sum() < 0.6 * (blob | ideal).sum():
                continue
            left = max(0, round(middle) - 18)
            letters = mask[tip - 37 : tip - 14, left : round(middle) + 18] > 0
            around = mask[max(0, tip - 46) : tip - 11, max(0, left - 10) : round(middle) + 28] > 0
            if letters.mean() >= 0.35 and around.sum() - letters.sum() <= 0.25 * letters.sum():
                out.append((side, middle, float(tip)))
    return out


# The thin line under each fighter's percentage has the player's colour. Canonical `x, y, w, h`.
HUD_LINE: dict[Side, tuple[int, int, int, int]] = {"left": (395, 667, 75, 3), "right": (888, 667, 75, 3)}
# `port_tags` and the classical reader call red `left` and blue `right`, the usual order.
SIDE_OF_COLOUR: dict[str, Side] = {"red": "left", "blue": "right"}


def hud_colours(picture: np.ndarray) -> dict[Side, str | None]:
    """The player colour of each HUD panel on a canonical picture; `None` where it is not clearly red or blue."""
    out: dict[Side, str | None] = {}
    for side, (x, y, w, h) in HUD_LINE.items():
        hue, full, bright = np.moveaxis(cv2.cvtColor(picture[y : y + h, x : x + w], cv2.COLOR_BGR2HSV), 2, 0)
        strong = (full > 120) & (bright > 90)
        share = {
            "red": float((strong & ((hue >= 170) | (hue <= 6))).mean()),
            "blue": float((strong & (hue >= 99) & (hue <= 116)).mean()),
        }
        best = max(share, key=share.get)
        out[side] = best if share[best] >= 0.8 and sum(share.values()) - share[best] <= 0.1 else None
    return out


@dataclass(frozen=True, slots=True)
class TagSides:
    """On which side of the HUD the owner of each tag colour stands. The game may put P2 on the left."""

    side_of: dict[str, Side]  # tag colour -> HUD side
    source: Literal["hud", "assumed"]  # assumed: the panels were not clear, so red is taken for left
    votes: dict[str, dict[str, int]]  # HUD side -> colour -> pictures

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def tag_sides(track_rows: Iterable[Any], *, min_votes: int = 5, min_share: float = 0.9) -> TagSides:
    """Read the order from the `hud_colour` rows of the pictures alone: no telemetry, no pixel error."""
    votes: dict[str, Counter] = {side: Counter() for side in SIDES}
    for r in track_rows:
        if _get(r, "field") == "hud_colour" and _get(r, "value"):
            votes[_get(r, "screen_side")][_get(r, "value")] += 1
    plain = {side: dict(count) for side, count in votes.items()}
    top = {side: count.most_common(1)[0] for side, count in votes.items() if count}
    sure = all(side in top and top[side][1] >= max(min_votes, min_share * votes[side].total()) for side in SIDES)
    if sure and top["left"][0] != top["right"][0]:
        return TagSides({top[side][0]: side for side in SIDES}, "hud", plain)
    return TagSides(dict(SIDE_OF_COLOUR), "assumed", plain)


def on_hud_sides(rows: Iterable[Any], sides: TagSides) -> list[Any]:
    """Tag rows with the side of the HUD panel of their colour, so that they match the damage numbers.

    Every tag reader names a tag by its colour. When P2 has the left panel, its blue tag must go
    with the left number, or each fighter is measured against the other one.
    """
    moved = {SIDE_OF_COLOUR[colour]: side for colour, side in sides.side_of.items()}
    if all(a == b for a, b in moved.items()):
        return list(rows)

    def move(r: Any) -> Any:
        if _get(r, "field") != "fighter_pos":
            return r
        side = moved[_get(r, "screen_side")]
        return {**r, "screen_side": side} if isinstance(r, Mapping) else replace(r, screen_side=side)

    return [move(r) for r in rows]


# ---------------------------------------------------------------------------- timing


class Change(NamedTuple):
    """The HUD of one side still showed `before` at `t0` and first showed `after` at `t1`."""

    side: Side
    t0: float
    t1: float
    before: int
    after: int


def _get(row: Any, name: str) -> Any:
    return row.get(name) if isinstance(row, Mapping) else getattr(row, name)


def _readings(damage_obs: Iterable[Any]) -> dict[Side, list[tuple[float, int]]]:
    """Confirmed damage numbers of each side as `(t, percent)`; a changed number counts from its first sight."""
    out: dict[Side, list[tuple[float, int]]] = {side: [] for side in SIDES}
    for r in damage_obs:
        if _get(r, "field") != "damage_pct" or _get(r, "value") is None or _get(r, "status") != "ok":
            continue
        mine, value, t = out[_get(r, "screen_side")], int(_get(r, "value")), float(_get(r, "t"))
        since = (_get(r, "meta") or {}).get("since")
        if (not mine or mine[-1][1] != value) and since is not None and (not mine or since > mine[-1][0]):
            mine.append((float(since), value))
        if not mine or t > mine[-1][0]:
            mine.append((t, value))
    return {side: _without_glitches(mine) for side, mine in out.items()}


def _without_glitches(mine: list[tuple[float, int]], longest_s: float = 0.5) -> list[tuple[float, int]]:
    """Leave out a short fall to a number above 0 (`75, 5, 75`): a lost digit. A KO falls to 0."""
    runs: list[list[tuple[float, int]]] = []
    for r in mine:
        if runs and runs[-1][-1][1] == r[1]:
            runs[-1].append(r)
        else:
            runs.append([r])
    kept: list[list[tuple[float, int]]] = []
    for i, run in enumerate(runs):
        value = run[0][1]
        glitch = kept and 0 < value < kept[-1][0][1] and i + 1 < len(runs) and runs[i + 1][0][1] >= kept[-1][0][1]
        if not (glitch and run[-1][0] - run[0][0] <= longest_s):
            kept.append(run)
    return [r for run in kept for r in run]


def damage_changes(damage_obs: Iterable[Any]) -> list[Change]:
    """Every change of a shown damage number, with the two times that it must lie between."""
    found = []
    for side, mine in _readings(damage_obs).items():
        found += [Change(side, a[0], b[0], a[1], b[1]) for a, b in zip(mine, mine[1:]) if a[1] != b[1]]
    return sorted(found, key=lambda c: c.t1)


class _Damage:
    """The whole percent that one seat's HUD shows, over telemetry time."""

    def __init__(self, rows: Sequence[StateRow]):
        if any(r.damage is None for r in rows):
            raise ValueError("this telemetry has no damage: align it by the timer")
        self.t = np.array([r.t for r in rows])
        self.value = np.array([math.floor(r.damage + 1e-3) for r in rows])
        at = np.flatnonzero(np.diff(self.value)) + 1
        self.steps = [(float(self.t[k]), int(self.value[k - 1]), int(self.value[k])) for k in at]

    def at(self, t: np.ndarray) -> np.ndarray:
        """Value shown at each time, and -1 outside the telemetry."""
        k = np.searchsorted(self.t, t + 1e-6, side="right") - 1
        outside = (k < 0) | (t > self.t[-1] + 1.5 * FRAME_S)
        return np.where(outside, -1, self.value[np.clip(k, 0, None)])

    def offsets(self, change: Change, slack: float) -> Iterator[tuple[float, float]]:
        """`(lowest, highest)` offset at which this change is one of ours. Quick hits in a row may merge."""
        for i, (t_first, before, _) in enumerate(self.steps):
            if before != change.before:
                continue
            for t_last, _, after in self.steps[i : i + 6]:
                if t_last - t_first > change.t1 - change.t0 + slack:
                    break
                if after == change.after:
                    low, high = change.t0 - t_first, change.t1 - t_last
                    if low <= high + slack:
                        yield min(low, high), max(low, high)
                    break


def _seat_maps(seats: Iterable[int]) -> list[dict[int, Side]]:
    a, b = sorted(seats)
    return [{a: "left", b: "right"}, {a: "right", b: "left"}]


def _vote(spans: Sequence[tuple[float, float]], slack: float) -> tuple[float, float]:
    """`(lowest, highest)` offset of the stretch that lies inside the most spans."""
    if not spans:
        return 0.0, 0.0
    edges = sorted([(low - slack, -1) for low, _ in spans] + [(high + slack, 1) for _, high in spans])
    best, best_at, open_ = 0, (0.0, 0.0), 0
    for k, (at, kind) in enumerate(edges):
        open_ -= kind
        if open_ > best:
            best, best_at = open_, (at, edges[k + 1][0])
    return best_at


def _middle(span: tuple[float, float]) -> float:
    return (span[0] + span[1]) / 2


def _gap(a: tuple[float, float], b: tuple[float, float]) -> float:
    """How far `b` lies above (+) or below (-) `a`; 0 where they overlap."""
    return max(b[0] - a[1], 0.0) - max(a[0] - b[1], 0.0)


@dataclass(frozen=True, slots=True)
class Alignment:
    """`video_t = telemetry_t + offset_s`, and what speaks for it. `ok` is False unless proven."""

    ok: bool
    method: Literal["damage", "timer"]
    offset_s: float | None
    offset_range_s: tuple[float, float] | None  # every offset in it explains the changes equally well
    seat_to_side: dict[int, Side] | None
    anchors: int  # changes seen in the video
    matched: int  # of them, how many the telemetry has at this offset
    rival: int  # the most that any other seat order matches at any offset
    max_error_s: float | None  # largest miss of a matched change, 0 where it is inside its bracket
    held_out_error_s: float | None  # second half's changes against an offset fitted on the first half
    held_out: int  # how many changes that was
    drift_s: float | None  # gap between the offsets that each half allows, 0 where they overlap
    agreement: float | None  # share of all readings that equal the telemetry
    issues: tuple[str, ...]
    frame_votes: tuple[int, int] | None = None  # clock ticks that prove this very frame, and the most for any other

    def to_dict(self) -> dict[str, Any]:
        seats = None if self.seat_to_side is None else {str(k): v for k, v in self.seat_to_side.items()}
        return {**asdict(self), "seat_to_side": seats, "issues": list(self.issues), "frame_votes": self.frame_votes and list(self.frame_votes)}


def _miss(change: Change, damage: _Damage, offset: float, reach: float, slack: float) -> float | None:
    """How far this change lies from the telemetry's own, or `None` if there is none within `reach`."""
    best = None
    for low, high in damage.offsets(change, slack):
        away = max(low - offset, offset - high, 0.0)
        if away <= reach and (best is None or away < best):
            best = away
    return best


def verify_alignment_from_damage(
    damage_obs: Iterable[Any],
    state_rows: Iterable[StateRow],
    *,
    max_drift_s: float = 0.15,
    min_changes: int = 4,
    min_matched: float = 0.6,
    slack_s: float = 1.5 * FRAME_S,
) -> Alignment:
    """Offset and seat order from damage numbers alone: for a pinned clock, or none.

    Each change in the HUD allows only the offsets that put a telemetry change with the same two
    numbers between its last old and first new picture. The offset that most changes allow wins.
    A misread number matches nothing and costs only its vote.

    The first half's offset must then explain the second half, which it never saw, and each half's
    own offset must agree. Swapped seats must explain clearly fewer changes.
    """
    obs = list(damage_obs)
    seats = _seats(state_rows)
    damage = {seat: _Damage(rows) for seat, rows in seats.items()}
    changes = damage_changes(obs)
    fits = []
    for order in _seat_maps(seats):
        by_side = {side: damage[seat] for seat, side in order.items()}
        spans = [s for c in changes for s in by_side[c.side].offsets(c, slack_s)]
        span = _vote(spans, slack_s)
        offset = _middle(span)
        misses = [(c, _miss(c, by_side[c.side], offset, max_drift_s, slack_s)) for c in changes]
        fits.append((sum(m is not None for _, m in misses), offset, order, by_side, misses, span))
    fits.sort(key=lambda f: f[0], reverse=True)
    matched, offset, order, by_side, misses, span = fits[0]
    rival, issues = fits[1][0], []
    if matched < min_changes:
        issues.append(f"only {matched} damage changes match, need {min_changes}")
    if changes and matched < min_matched * len(changes):
        issues.append(f"only {matched} of {len(changes)} damage changes match")
    if matched <= 2 * rival:
        issues.append(f"the seats are not certain: {matched} changes match one order and {rival} the other")
    if not matched:
        return Alignment(False, "damage", None, None, None, len(changes), 0, rival, None, None, 0, None, None, tuple(issues))

    good = [c for c, m in misses if m is not None]
    largest = max(m for _, m in misses if m is not None)
    first, second = good[: len(good) // 2], good[len(good) // 2 :]

    def fit(part: Sequence[Change]) -> tuple[float, float]:
        near = [s for c in part for s in by_side[c.side].offsets(c, slack_s) if s[0] - 1 <= offset <= s[1] + 1]
        return _vote(near, slack_s)

    held_out = drift = None
    if first and len(second) >= 2:
        early = fit(first)
        # Every change of the second half counts here, also one that the whole fit did not match.
        late = [m for c in second for m in [_miss(c, by_side[c.side], _middle(early), 1.0, slack_s)] if m is not None]
        held_out, drift = max(late, default=math.inf), _gap(early, fit(second))
        if held_out > max_drift_s:
            issues.append(f"the first half's offset misses the second half by {held_out:.3f} s, limit {max_drift_s:g} s")
        if abs(drift) > max_drift_s:
            issues.append(f"the offset moves by {drift:+.3f} s between the halves, limit {max_drift_s:g} s")
    else:
        issues.append("too few changes to test one half against the other")
    checked = equal = 0
    for side, mine in _readings(obs).items():
        shown = by_side[side].at(np.array([t for t, _ in mine]) - offset)
        read = np.array([v for _, v in mine])
        checked += int((shown >= 0).sum())
        equal += int((shown == read).sum())
    return Alignment(
        not issues, "damage", offset, span, order, len(changes), matched, rival, largest, held_out, len(second), drift,
        equal / checked if checked else None, tuple(issues),
    )  # fmt: skip


def _first_frame(spans: Sequence[tuple[float, float]], span: tuple[float, float]) -> tuple[float, tuple[int, int]]:
    """The offset inside `span` that puts most ticks on the first picture that can show them.

    A tick lies after the last old picture and at the latest on the first new one, so a bracket is
    open below and closed above. Its middle is half a frame early where every picture was read, and
    then two telemetry rows are equally near. Where several frames explain as many ticks, the middle stays.
    """
    near = 0.25 * FRAME_S
    offers = sorted(high for _, high in spans if span[0] - near <= high <= span[1] + near)
    votes = [sum(low + near < at <= high + near for low, high in spans) for at in offers]
    if not votes:
        return _middle(span), (0, 0)
    top = [at for at, n in zip(offers, votes) if n == max(votes)]
    offset = statistics.median(top)
    other = max((n for at, n in zip(offers, votes) if abs(at - offset) > 0.5 * FRAME_S), default=0)
    return (_middle(span) if top[-1] - top[0] > 0.5 * FRAME_S else offset), (max(votes), other)


def verify_alignment_from_timer(
    timer_obs: Iterable[Any],
    state_rows: Iterable[StateRow],
    *,
    max_drift_s: float = 0.15,
    min_ticks: int = 8,
) -> Alignment:
    """Offset from the ticks of the game clock. Says nothing about the seats: a KO or damage must.

    A pinned clock (`99:59`) shows no tick and is refused, not taken for a perfect match.
    """
    rows = next(iter(_seats(state_rows).values()))
    if any(r.timer_s is None for r in rows):
        raise ValueError("this telemetry has no game clock: align it by damage")
    # The HUD drops the fraction: it shows s while s <= clock < s + 1.
    shown = [(math.floor(r.timer_s + 1e-6), r.t) for r in rows]
    ticks = {b[0]: b[1] for a, b in zip(shown, shown[1:]) if b[0] == a[0] - 1}
    seen: list[tuple[float, float, int]] = []
    last: tuple[float, int] | None = None
    for r in timer_obs:
        if _get(r, "field") != "timer" or _get(r, "value") is None or _get(r, "status") != "ok":
            continue
        t, value = float(_get(r, "t")), int(_get(r, "value"))
        if last and value == last[1] - 1:
            seen.append((last[0], t, value))
        last = (t, value)
    spans = [(t0 - ticks[v], t1 - ticks[v]) for t0, t1, v in seen if v in ticks]
    span = _vote(spans, FRAME_S)
    offset, frame_votes = _first_frame(spans, span)
    away = [max(low - offset, offset - high, 0.0) for low, high in spans]
    matched = sum(a <= max_drift_s for a in away)
    issues = []
    if len(spans) < min_ticks:
        issues.append(f"only {len(spans)} clock ticks were seen, need {min_ticks}: is the clock pinned?")
        if not spans:
            return Alignment(False, "timer", None, None, None, 0, 0, 0, None, None, 0, None, None, tuple(issues))
    if matched < 0.9 * len(spans):
        issues.append(f"only {matched} of {len(spans)} ticks match one offset")
    first, second = spans[: len(spans) // 2], spans[len(spans) // 2 :]
    held_out = drift = None
    if first and second:
        early = _vote(first, FRAME_S)
        # One misread digit must not decide: 95% of the held-out ticks have to fit.
        held_out = _quantile([max(low - _middle(early), _middle(early) - high, 0.0) for low, high in second], 0.95)
        drift = _gap(early, _vote(second, FRAME_S))
        if max(held_out, abs(drift)) > max_drift_s:
            issues.append(f"second half: ticks miss by {held_out:.3f} s, offset moves {drift:+.3f} s, limit {max_drift_s:g} s")
    return Alignment(
        not issues, "timer", offset, span, None, len(spans), matched, 0, _quantile(away, 1.0), held_out, len(second), drift,
        None, tuple(issues), frame_votes,
    )  # fmt: skip


@dataclass(frozen=True, slots=True)
class TimingTable:
    """What the maker of a render says each picture shows. It checks an alignment and never makes one."""

    fight_frame: dict[int, int]  # video frame -> fight frame; pictures without a fight frame are left out
    video_frames: int
    leading: int  # pictures before the first fight frame
    holes: int  # pictures without a fight frame after that
    uneven: int  # steps between pictures that are not one fight frame
    clock_checked: frozenset[int] | None  # video frames whose match clock the maker could read


def load_timing_csv(path: str | pathlib.Path) -> TimingTable:
    """Read `video_frame, fight_frame[, clock_checked]`, one line per picture.

    An empty `fight_frame` means that the picture shows no fight frame. Nothing is counted on from
    a neighbour, neither before the first number nor after the last.
    """
    shown: dict[int, int] = {}
    checked: set[int] = set()
    count = 0
    with open(path, encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        names = set(reader.fieldnames or ())
        if not {"video_frame", "fight_frame"} <= names:
            raise ValueError(f"unknown timing columns {sorted(names)}")
        for r in reader:
            if int(r["video_frame"]) != count:
                raise ValueError(f"timing line {count} is for video frame {r['video_frame']}: every picture needs its line")
            if (r["fight_frame"] or "").strip():
                shown[count] = int(r["fight_frame"])
            if (r.get("clock_checked") or "").strip() == "1":
                checked.add(count)
            count += 1
    if not shown:
        raise ValueError("the timing file names no fight frame")
    first, last = min(shown), max(shown)
    numbers = [shown[n] for n in sorted(shown)]
    return TimingTable(
        shown, count, first, count - first - len(shown), sum(b - a != 1 for a, b in zip(numbers, numbers[1:])),
        frozenset(checked) if "clock_checked" in names else None,
    )  # fmt: skip


@dataclass(frozen=True, slots=True)
class TimingCsvCheck:
    """A blind offset against the maker's table, picture by picture."""

    ok: bool
    offset_frames: float  # of the blind offset
    csv_offset_frames: float | None  # the one that the table has, for comparison only
    compared: int  # pictures with a fight frame
    exact: int  # of them, how many the blind offset gives the same fight frame
    difference_counts: dict[str, int]  # blind minus table, in frames; `none`: the offset gives no state
    absent_leading_video_frames: int
    leading_given_a_state: int  # of those, how many the blind offset would wrongly label
    absent_trailing_fight_frames: tuple[int, ...]  # in the telemetry, but on no picture
    absent_trailing_used: int  # pictures that the blind offset would give one of them
    clock_checked_share: float | None  # of the pictures with a fight frame
    clock_checked_exact: int | None  # exact ones among those with a checked clock
    issues: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self), "exact_share": self.exact / self.compared, "issues": list(self.issues),
            "absent_trailing_fight_frames": list(self.absent_trailing_fight_frames),
        }  # fmt: skip


def check_timing_csv(
    table: TimingTable, state_rows: Iterable[StateRow], video_frames: Mapping[int, float], offset_s: float
) -> TimingCsvCheck:
    """Compare a finished alignment with the table, by the same nearest-row rule that labels use.

    Every picture must agree: one frame off is a wrong label. `video_frames` holds every decoded
    picture, frame to seconds.
    """
    rows = list(state_rows)
    clock = _Clock(rows, _seat_maps({r.seat for r in rows})[0])
    seat_side = SIDES[0]
    found = {n: clock.at(seat_side, t - offset_s) for n, t in video_frames.items()}
    last = max(table.fight_frame.values())
    trailing = tuple(sorted({r.frame for r in rows if r.frame > last}))
    known = {r.frame for r in rows}
    counts: Counter = Counter()
    exact: set[int] = set()
    for n, frame in table.fight_frame.items():
        state = found.get(n)
        counts["none" if state is None else str(state.frame - frame)] += 1
        if state is not None and state.frame == frame:
            exact.add(n)
    early = sum(found.get(n) is not None for n in range(table.leading))
    used = sum(state is not None and state.frame > last for state in found.values())
    beat = [video_frames[n] - clock.rows[seat_side][0].t - (f - clock.rows[seat_side][0].frame) * FRAME_S
            for n, f in table.fight_frame.items() if n in video_frames]  # fmt: skip
    issues = []
    if len(video_frames) != table.video_frames:
        issues.append(f"the video has {len(video_frames)} pictures and the table {table.video_frames}")
    if table.holes or table.uneven:
        issues.append(f"the table has {table.holes} holes and {table.uneven} uneven steps")
    strange = sum(f not in known for f in table.fight_frame.values())
    if strange:
        issues.append(f"{strange} fight frames of the table are not in the telemetry")
    if len(exact) != len(table.fight_frame):
        issues.append(f"the blind offset gives {len(exact)} of {len(table.fight_frame)} pictures the fight frame of the table")
    if early:
        issues.append(f"the blind offset gives {early} pictures before the fight a state")
    if used:
        issues.append(f"the blind offset gives {used} pictures a fight frame that no picture shows")
    checked = table.clock_checked
    return TimingCsvCheck(
        not issues, offset_s * FPS, statistics.median(beat) * FPS if beat else None, len(table.fight_frame), len(exact),
        dict(sorted(counts.items())), table.leading, early, trailing, used,
        None if checked is None else len(checked & set(table.fight_frame)) / len(table.fight_frame),
        None if checked is None else len(checked & exact), tuple(issues),
    )  # fmt: skip


@dataclass(frozen=True, slots=True)
class Segment:
    """A stretch of video that shows telemetry without a cut. Times are video seconds, `end_s` is outside."""

    start_s: float
    end_s: float
    offset_s: float
    seat_to_side: dict[int, Side]


def find_segments(
    damage_obs: Iterable[Any],
    state_rows: Iterable[StateRow],
    *,
    cuts: Sequence[float] = (),
    switch_cost: float = 30.0,
    min_length_s: float = 0.5,
) -> list[Segment]:
    """Split a spliced video, for example a highlight master, into stretches of one offset each.

    Every damage change proposes offsets. The cheapest path through the readings then picks one per
    picture: a number that differs from the telemetry costs 1, a jump to another offset `switch_cost`.
    `cuts` are times of hard picture changes; a jump moves to the one that its readings allow.
    It only proposes: check each stretch with `verify_alignment_from_damage`.
    """
    obs = list(damage_obs)
    seats = _seats(state_rows)
    damage = {seat: _Damage(rows) for seat, rows in seats.items()}
    readings = _readings(obs)
    changes = damage_changes(obs)
    times = np.array(sorted({t for mine in readings.values() for t, _ in mine}))
    if not len(times):
        return []
    read = {}
    for side, mine in readings.items():
        read[side] = np.full(len(times), -1)
        read[side][np.searchsorted(times, [t for t, _ in mine])] = [v for _, v in mine]
    best: tuple[float, list[tuple[int, int, float]], dict[int, Side]] | None = None
    for order in _seat_maps(seats):
        by_side = {side: damage[seat] for seat, side in order.items()}
        spans = [(low + high) / 2 for c in changes for low, high in by_side[c.side].offsets(c, 1.5 * FRAME_S)]
        offers: list[float] = []
        for at in sorted(spans):
            if not offers or at - offers[-1] > FRAME_S:
                offers.append(at)
        if not offers:
            continue
        cost = np.zeros((len(offers), len(times)))
        for k, offset in enumerate(offers):
            for side in SIDES:
                # A number may be late by the frames in which the digits fly apart: compare with both.
                now, before = (by_side[side].at(times - offset - lag) for lag in (0.0, 2 * FRAME_S))
                cost[k] += (read[side] >= 0) & (read[side] != now) & (read[side] != before)
                cost[k] += (now < 0) * 0.5
        total, came = cost[:, 0].copy(), np.zeros(cost.shape, int)
        for n in range(1, len(times)):
            cheapest = int(np.argmin(total))
            jump = total[cheapest] + switch_cost < total
            came[:, n] = np.where(jump, cheapest, np.arange(len(offers)))
            total = np.where(jump, total[cheapest] + switch_cost, total) + cost[:, n]
        k = int(np.argmin(total))
        path = [k]
        for n in range(len(times) - 1, 0, -1):
            k = int(came[k, n])
            path.append(k)
        path.reverse()
        runs, start = [], 0
        for n in range(1, len(times) + 1):
            if n == len(times) or path[n] != path[start]:
                runs.append((start, n, offers[path[start]], cost[path[start]]))
                start = n
        if best is None or total.min() < best[0]:
            best = (float(total.min()), runs, order)
    if best is None:
        return []
    _, runs, order = best
    out: list[Segment] = []
    start = 0.0
    for i, (a, b, offset, mine) in enumerate(runs):
        end = float(times[-1]) + FRAME_S
        if i + 1 < len(runs):
            _, b2, _, theirs = runs[i + 1]
            # The jump may lie anywhere between this run's last proof and the next one's first.
            low = next((n for n in range(b - 1, a - 1, -1) if theirs[n] > 0), a)
            high = next((n for n in range(b, b2) if mine[n] > 0), b2 - 1)
            here = [c for c in cuts if times[low] < c <= times[high] + 1e-6]
            end = min(here, key=lambda c: abs(c - times[b])) if here else float(times[b])
        # A stretch in which no change fits has nothing to prove it, like the pictures after the last KO.
        by_side = {side: damage[seat] for seat, side in order.items()}
        proven = any(start < c.t1 <= end and _miss(c, by_side[c.side], offset, 0.1, FRAME_S) is not None for c in changes)
        if proven and end - start >= min_length_s:
            out.append(Segment(start, end, offset, order))
        start = end
    return out


# --------------------------------------------------------------------- video and HUD


@dataclass(frozen=True, slots=True)
class CadenceAudit:
    """What the decoder really gave. `unique_fps` is what a model or a label can use."""

    frames: int  # decoded, never the container's claim
    container_frames: int
    container_fps: float
    duration_s: float
    delivered_fps: float
    unique_pictures: int
    unique_fps: float
    duplicate_share: float
    longest_freeze_s: float  # one picture stayed this long
    gaps: int  # steps of more than 1.5 usual frame times
    longest_gap_s: float
    backward_steps: int  # timestamps that did not rise
    width: int
    height: int
    aspect: float
    black_share: float
    clipped_share: float  # frames with over a quarter of their pixels at full white
    luma_range: tuple[float, float]  # darkest and brightest usual luma; a healthy capture nears 0 and 255
    ok: bool
    issues: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "issues": list(self.issues), "luma_range": list(self.luma_range)}


def audit_video_cadence(
    video_path: str | pathlib.Path,
    *,
    min_unique_fps: float = 57.0,
    max_gap_s: float = 0.1,
    duplicate_tol: float = 0.15,
    frames: Frames | None = None,
) -> CadenceAudit:
    """Decode every frame once and count the pictures that differ.

    A stalled USB card or a 10 fps webcam in a 25 fps file repeats pictures or skips timestamps;
    the header shows neither. Two pictures count as one when their 320x180 copies differ by at most
    `duplicate_tol` grey levels on average and 16 at any point, which is within encoder noise.
    """
    video = cv2.VideoCapture(str(video_path))
    try:
        claimed, fps = int(video.get(cv2.CAP_PROP_FRAME_COUNT)), float(video.get(cv2.CAP_PROP_FPS))
    finally:
        video.release()
    before: np.ndarray | None = None
    shape = (0, 0)
    first = last = shown_since = 0.0
    steps: list[float] = []
    count = unique = black = clipped = backward = 0
    freeze = 0.0
    low, high = [], []
    for _, t, picture in iter_frames(video_path) if frames is None else frames:
        small = cv2.resize(cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY), (320, 180), interpolation=cv2.INTER_AREA)
        if not count:
            first = shown_since = t
            shape = picture.shape[:2]
        else:
            if picture.shape[:2] != shape:
                raise ValueError(f"the picture size changes at {t:.3f} s: a capture must keep one mode")
            steps.append(t - last)
            backward += t <= last
        same = False
        if before is not None:
            away = cv2.absdiff(small, before)
            same = float(away.mean()) <= duplicate_tol and int(away.max()) <= 16
        if not same:
            unique += 1
            shown_since = t
        freeze = max(freeze, t - shown_since)
        black += int(np.percentile(small, 99)) < 20
        clipped += float((small >= 253).mean()) > 0.25
        if count % 30 == 0:
            low.append(float(np.percentile(small, 0.5)))
            high.append(float(np.percentile(small, 99.5)))
        before, last = small, t
        count += 1
    if not count:
        raise ValueError("the video gives no picture")
    usual = statistics.median(steps) if steps else 0.0
    duration = last - first + usual
    gaps = [s for s in steps if s > 1.5 * usual]
    unique_fps = unique / duration if duration > 0 else 0.0
    luma = (float(np.percentile(low, 10)), float(np.percentile(high, 90)))
    aspect = shape[1] / shape[0]
    issues = []
    if unique_fps < min_unique_fps:
        issues.append(f"only {unique_fps:.1f} different pictures per second, need {min_unique_fps:g}")
    if backward:
        issues.append(f"{backward} timestamps do not rise")
    if gaps and max(gaps) > max_gap_s:
        issues.append(f"{len(gaps)} gaps, the longest {max(gaps):.3f} s, limit {max_gap_s:g} s")
    if freeze > max_gap_s:
        issues.append(f"one picture stays for {freeze:.3f} s, limit {max_gap_s:g} s")
    if abs(aspect - 16 / 9) > 0.01:
        issues.append(f"the picture is {aspect:.3f}:1, not 16:9")
    if black > 0.02 * count:
        issues.append(f"{black / count:.1%} of the frames are black")
    if luma[0] >= 12 and luma[1] <= 240:
        issues.append(f"luma spans only {luma[0]:.0f}-{luma[1]:.0f}: limited range was read as full range")
    return CadenceAudit(
        count, claimed, fps, duration, count / duration if duration else 0.0, unique, unique_fps, 1 - unique / count,
        freeze, len(gaps), max(steps, default=0.0), backward, shape[1], shape[0], aspect, black / count, clipped / count,
        luma, not issues, tuple(issues),
    )  # fmt: skip


@dataclass(slots=True)
class HudAudit:
    """Whether the game fills the picture and its numbers can be read. `None`: not measured."""

    mode: str
    crop_box: tuple[int, int, int, int] | None
    stretch: float | None
    confidence: float
    frames: int
    timer_coverage: float | None
    timer_ticks: bool | None  # False: the clock was read but never moved
    damage_coverage: dict[str, float] | None
    stock_coverage: dict[str, float] | None
    ok: bool
    issues: tuple[str, ...]
    geometry: ScreenGeometry | None = None
    observations: list[Any] = field(default_factory=list)  # rows of the readers, for the alignment

    def to_dict(self) -> dict[str, Any]:
        skip = ("geometry", "observations")
        out = {k: getattr(self, k) for k in self.__slots__ if k not in skip}
        return {**out, "issues": list(self.issues), "crop_box": self.crop_box and list(self.crop_box)}


def audit_hud_readiness(
    video_path: str | pathlib.Path,
    *,
    timer_model: str | pathlib.Path | TimerReader | None = None,
    damage_model: str | pathlib.Path | Any | None = None,
    geometry: ScreenGeometry | None = None,
    stocks: bool = False,
    min_coverage: float = 0.7,
    max_frames: int | None = None,
    localize: Callable[..., LocalizationResult] = localize_video,
    frames: Frames | None = None,
) -> HudAudit:
    """Locate the game picture, then read its HUD in one streaming pass.

    An HDMI capture must be `full`. A `crop` or a stretched picture from a capture card means
    overscan or a wrong mode at the TV or card: fix it there, do not correct for it here. Pass
    `geometry` for a known webcam or stream; then only the readings decide.
    """
    issues: list[str] = []
    mode, box, stretch, confidence = "given", None, None, 1.0
    if geometry is None:
        found = localize(video_path)
        mode, box, stretch = found.mode, found.crop_box, found.meta.get("stretch")
        confidence, geometry = found.confidence, found.geometry
        if mode == "crop":
            how = "stretched" if stretch is not None and abs(stretch - 1) > 1e-3 else "cropped or scaled"
            issues.append(f"the game picture is {how} (box {box}): turn off overscan and scaling")
        elif geometry is None:
            issues.append(f"the HUD was not found: {found.why}")
            return HudAudit(mode, box, stretch, confidence, 0, None, None, None, None, False, tuple(issues))
    timer = TimerReader.load(timer_model) if isinstance(timer_model, (str, pathlib.Path)) else timer_model
    damage = DamageReader.load(damage_model) if isinstance(damage_model, (str, pathlib.Path)) else damage_model
    rows: list[Any] = []
    count = 0
    if timer or damage or stocks:
        from smash_vl.readers.stocks import observe_stocks

        def feed(name: str, make: Callable[[Frames], Iterator[Any]]) -> tuple[list, Iterator[Any]]:
            slot: list = []

            def one() -> Frames:
                while slot:
                    yield slot.pop()

            return slot, make(one())

        # Each reader pulls from a slot that holds the current picture only, so nothing piles up.
        readers = []
        if timer:
            readers.append((*feed("timer", lambda f: observe_timer(f, timer, geometry)), 1))
        if damage:
            readers.append((*feed("damage", lambda f: observe_damage(f, damage, geometry)), 2))
        if stocks:
            readers.append((*feed("stocks", lambda f: observe_stocks(f, geometry)), 2))
        for item in iter_frames(video_path) if frames is None else frames:
            if max_frames is not None and count >= max_frames:
                break
            for slot, reader, rows_each in readers:
                slot.append(item)
                rows += [next(reader) for _ in range(rows_each)]
            count += 1

    def share(name: str, side: str) -> float:
        return sum(r.field == name and r.screen_side == side and r.value is not None for r in rows) / max(count, 1)

    timer_share = share("timer", "global") if timer else None
    ticks = None
    if timer:
        shown = {r.value for r in rows if r.field == "timer" and r.value is not None}
        ticks = len(shown) > 1 if shown else None
        if ticks and timer_share < min_coverage:
            issues.append(f"the timer is read in {timer_share:.0%} of the frames, need {min_coverage:.0%}")
    damage_share = {side: share("damage_pct", side) for side in SIDES} if damage else None
    if damage and min(damage_share.values()) < min_coverage:
        issues.append(f"damage is read in {min(damage_share.values()):.0%} of the frames, need {min_coverage:.0%}")
    if not ticks and not damage:
        issues.append("neither a running clock nor damage was read: timing cannot be checked")
    stock_share = {side: share("stocks", side) for side in SIDES} if stocks else None
    return HudAudit(
        mode, box, stretch, confidence, count, timer_share, ticks, damage_share, stock_share, not issues, tuple(issues),
        geometry, rows,
    )  # fmt: skip


# ------------------------------------------------------------------------ projection


class LedgeCamera:
    """The camera that two seen ledges give: shift, zoom, and roll, but no perspective."""

    def __init__(self, left: Sequence[float], right: Sequence[float], world: Mapping[str, Sequence[float]]):
        self.matrix = similarity_camera(left, right, world)
        self.px_per_unit = float(np.hypot(*self.matrix[:, 0]))

    def project(self, points: np.ndarray) -> np.ndarray:
        points = np.asarray(points, float)
        return np.c_[points[:, :2], np.ones(len(points))] @ self.matrix.T


Camera = LedgeCamera | StageCamera


def cameras_from_ledges(track_rows: Iterable[Any], world_ledges: Mapping[str, Sequence[float]]) -> dict[int, Camera]:
    """A camera for each frame whose `stage_ledges` row has both corners."""
    out: dict[int, Camera] = {}
    for r in track_rows:
        value = _get(r, "value")
        if _get(r, "field") == "stage_ledges" and value and value.get("left_ledge") and value.get("right_ledge"):
            out[int(_get(r, "frame"))] = LedgeCamera(value["left_ledge"], value["right_ledge"], world_ledges)
    return out


class _Tag(NamedTuple):
    frame: int
    t: float
    side: Side
    x: float
    y: float


def _tags(track_rows: Iterable[Any]) -> list[_Tag]:
    """Sure tags on screen. Bodies followed without a tag are estimates and prove nothing."""
    out = []
    for r in track_rows:
        value = _get(r, "value")
        if _get(r, "field") == "fighter_pos" and _get(r, "status") == "ok" and value and not value.get("offscreen"):
            out.append(_Tag(int(_get(r, "frame")), float(_get(r, "t")), _get(r, "screen_side"), value["x"], value["y"]))
    return out


class _Clock:
    """State rows of each side by telemetry time."""

    def __init__(self, state_rows: Iterable[StateRow], seat_to_side: Mapping[int, Side]):
        self.rows = {seat_to_side[seat]: rows for seat, rows in _seats(state_rows).items()}
        self.times = {side: np.array([r.t for r in rows]) for side, rows in self.rows.items()}

    def at(self, side: Side, t: float, reach: float = 0.75 * FRAME_S) -> StateRow | None:
        times = self.times[side]
        k = int(np.searchsorted(times, t))
        near = [i for i in (k - 1, k) if 0 <= i < len(times)]
        best = min(near, key=lambda i: abs(times[i] - t), default=None)
        return self.rows[side][best] if best is not None and abs(times[best] - t) <= reach else None


MOTION_CAP_PX = 40.0


@dataclass(frozen=True, slots=True)
class MotionCheck:
    """The offset at which projected fighters move together with their tags."""

    ok: bool
    offset_s: float | None
    shift_s: float | None  # against the offset it was given
    error_px: float | None  # mean horizontal error at the best offset, each tag capped at `MOTION_CAP_PX`
    rival_px: float | None  # the same at the best offset more than three frames away
    halves_s: tuple[float, float] | None  # offset of each half alone
    tags: int
    issues: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "issues": list(self.issues), "halves_s": self.halves_s and list(self.halves_s)}


def verify_offset_from_motion(
    track_rows: Iterable[Any],
    state_rows: Iterable[StateRow],
    cameras: Mapping[int, Camera],
    *,
    offset_s: float,
    seat_to_side: Mapping[int, Side],
    search_s: float = 0.6,
    min_tags: int = 40,
    max_halves_s: float = 1.5 * FRAME_S,
) -> MotionCheck:
    """Refine an offset to one frame by the horizontal way of the tags.

    The HUD changes some frames after the hit, and hides its digits while they shake, so damage
    alone leaves several frames open. A running fighter moves 10 px or more in each. Only x is used:
    the height of a tag changes with the pose. Both halves must agree, and the best offset must be
    clearly better than any other: fighters who stand still match everywhere and prove nothing.

    The score is a capped mean. A median would drown the running fighters, who carry the proof, in
    the standing ones, and a plain mean would follow one wrong tag.
    """
    clock = _Clock(state_rows, seat_to_side)
    tags = [tag for tag in _tags(track_rows) if tag.frame in cameras]
    issues: list[str] = []
    if len(tags) < min_tags:
        return MotionCheck(False, None, None, None, None, None, len(tags), (f"only {len(tags)} tags with a camera, need {min_tags}",))
    # Put the pictures on the beat of the telemetry first. Half a frame off, two state frames would
    # be equally near and rounding would choose another one from picture to picture.
    beat = clock.times[tags[0].side][0]
    turns = np.exp(2j * np.pi * FPS * (np.array([tag.t for tag in tags]) - offset_s - beat))
    given, offset_s = offset_s, offset_s + float(np.angle(turns.mean())) / (2 * np.pi * FPS)
    lags = np.arange(-round(search_s * FPS), round(search_s * FPS) + 1) * FRAME_S
    away = np.full((len(lags), len(tags)), np.nan)
    for j, tag in enumerate(tags):
        rows = [clock.at(tag.side, tag.t - offset_s - lag) for lag in lags]
        known = [i for i, r in enumerate(rows) if r is not None and r.in_play]
        if known:
            seen = cameras[tag.frame].project(np.array([(rows[i].x, rows[i].y) for i in known]))
            away[known, j] = np.abs(seen[:, 0] - tag.x)

    def best(part: np.ndarray) -> tuple[int, np.ndarray]:
        enough = np.isfinite(part).sum(axis=1) >= 0.5 * part.shape[1]
        score = np.array([np.nanmean(np.minimum(row, MOTION_CAP_PX)) if ok else np.inf for row, ok in zip(part, enough)])
        return int(np.argmin(score)), score

    k, score = best(away)
    if not np.isfinite(score[k]):
        return MotionCheck(False, None, None, None, None, None, len(tags), ("no telemetry at the times of the tags",))
    rival = float(np.min(score[np.abs(np.arange(len(lags)) - k) > 3]))
    half = len(tags) // 2
    halves = tuple(float(offset_s + lags[best(part)[0]]) for part in (away[:, :half], away[:, half:]))
    if k in (0, len(lags) - 1):
        issues.append("the best offset lies at the edge of the search")
    if rival < 2.0 * max(float(score[k]), 1.0):
        issues.append(f"the motion does not single out one offset: {score[k]:.1f} px here, {rival:.1f} px elsewhere")
    if abs(halves[0] - halves[1]) > max_halves_s:
        issues.append(f"the two halves want offsets {abs(halves[0] - halves[1]) * FPS:.0f} frames apart")
    return MotionCheck(
        not issues, float(offset_s + lags[k]), float(offset_s + lags[k] - given), float(score[k]), rival, halves, len(tags), tuple(issues)
    )


@dataclass(frozen=True, slots=True)
class ProjectionLimits:
    """Pixels are on the canonical 1280x720 picture, where a fighter is about 60 to 150 px tall."""

    min_tags: int = 100
    min_ledge_tags: int = 20
    min_camera_share: float = 0.5
    median_dx_px: float = 6.0
    p95_dx_px: float = 20.0
    median_dy_px: float = 15.0
    p95_dy_px: float = 45.0
    close_px_per_unit: float = 7.5  # the 160 units between the ledges then fill 1200 px


@dataclass(frozen=True, slots=True)
class ProjectedRow:
    """One fighter in one picture: where telemetry and camera put it."""

    frame: int
    t: float
    side: Side
    state_frame: int
    x: float  # the fighter's origin, between its feet
    y: float
    tag_x: float  # where its tag should point
    tag_y: float
    px_per_unit: float
    ledge: bool
    close: bool
    held: bool
    seen: bool  # a sure tag is in the picture
    reader: bool | None  # the reader under test gave a position
    status: int = 0  # of the fighter: in a grab or a lunge its body stands beside its origin


@dataclass(slots=True)
class ProjectionAudit:
    ok: bool
    ledge_ok: bool  # enough tags near and off the edge, and they fit as well
    camera_frames: int
    video_frames: int
    tag_height: dict[str, float]  # world units from fighter to tag: a fact about the fighter, no error
    overall: dict[str, Any]
    slices: dict[str, dict[str, Any]]
    recovered: dict[str, dict[str, int]]
    issues: tuple[str, ...]
    rows: list[ProjectedRow] = field(default_factory=list)
    held_out_dy: dict[str, float | None] = field(default_factory=dict)  # second half, with the tag height of the first

    def to_dict(self) -> dict[str, Any]:
        out = {k: getattr(self, k) for k in self.__slots__ if k != "rows"}
        return {**out, "issues": list(self.issues)}


def _errors(found: Sequence[tuple[float, float]]) -> dict[str, Any]:
    dx, dy = [e[0] for e in found], [e[1] for e in found]
    return {
        "tags": len(found),
        "dx_bias_px": _quantile(dx, 0.5),
        "dx_median_px": _quantile([abs(v) for v in dx], 0.5),
        "dx_p95_px": _quantile([abs(v) for v in dx], 0.95),
        "dy_residual_median_px": _quantile([abs(v) for v in dy], 0.5),
        "dy_residual_p95_px": _quantile([abs(v) for v in dy], 0.95),
    }


def validate_camera_projection(
    track_rows: Iterable[Any],
    state_rows: Iterable[StateRow],
    *,
    world_ledges: Mapping[str, Sequence[float]],
    offset_s: float,
    seat_to_side: Mapping[int, Side],
    cameras: Mapping[int, Camera] | None = None,
    reader_rows: Iterable[Any] | None = None,
    video_frames: Mapping[int, float] | None = None,
    tag_height: Mapping[Side, float] | None = None,
    limits: ProjectionLimits = ProjectionLimits(),
) -> ProjectionAudit:
    """Project every fighter through each picture's camera and measure it against the sure tags.

    `track_rows` hold the tags to measure against, and the `stage_ledges` that give the cameras when
    `cameras` is not passed. `reader_rows` belong to the reader whose gaps telemetry should fill;
    without them, `track_rows` play that part. `video_frames` maps frame to seconds for every
    picture; without it, only frames with a fighter row count.

    Telemetry gives the fighter's origin at its feet, and a tag hangs above the head. That height
    is a property of the fighter: it is measured per side in world units, reported apart, and taken
    off. What is left of dy is pose and error together. Pass `tag_height` from another match for a
    test in which even that was not fitted here.

    A tag hangs over the fighter's origin and says nothing about a body that an animation carries
    away from it. In a grab the tags are mostly hidden as well: see the `grabbed` slice.

    The ledge slice holds fighters that hang, are below the deck, or are in the outer 15% of the
    stage and beyond. No tag there means no proof there: `ledge_ok` is then False.
    """
    track = list(track_rows)
    clock = _Clock(state_rows, seat_to_side)
    if cameras is None:
        cameras = cameras_from_ledges(track, world_ledges)
    tags = {(tag.frame, tag.side): tag for tag in _tags(track)}
    reader = track if reader_rows is None else list(reader_rows)
    answered = {
        (int(_get(r, "frame")), _get(r, "screen_side")): _get(r, "value") is not None
        for r in reader
        if _get(r, "field") == "fighter_pos"
    }
    if video_frames is None:
        video_frames = {int(_get(r, "frame")): float(_get(r, "t")) for r in [*track, *reader] if _get(r, "field") == "fighter_pos"}
    half = (world_ledges["right"][0] - world_ledges["left"][0]) / 2
    middle = (world_ledges["right"][0] + world_ledges["left"][0]) / 2
    deck = (world_ledges["right"][1] + world_ledges["left"][1]) / 2

    placed: list[tuple[int, float, Side, StateRow, Camera, np.ndarray, float]] = []
    in_play = 0
    for frame, t in sorted(video_frames.items()):
        for side in SIDES:
            state = clock.at(side, t - offset_s)
            if state is None or not state.in_play:
                continue
            in_play += 1
            camera = cameras.get(frame)
            if camera is None:
                continue
            feet, above = camera.project(np.array([(state.x, state.y), (state.x, state.y + 1.0)]))
            if np.isfinite(feet).all() and np.isfinite(above).all():
                placed.append((frame, t, side, state, camera, feet, float(feet[1] - above[1])))
    heights: dict[Side, list[float]] = {side: [] for side in SIDES}
    for frame, _, side, _, _, feet, rise in placed:
        tag = tags.get((frame, side))
        if tag is not None:
            heights[side].append((feet[1] - tag.y) / rise)
    measured = {side: _quantile(found, 0.5) for side, found in heights.items()}
    height = {side: (tag_height or {}).get(side, measured[side]) for side in SIDES}
    late: list[float] = []
    cut = _quantile([row[1] for row in placed if (row[0], row[2]) in tags], 0.5)
    for side in SIDES:
        mine = [(t, (feet[1] - tags[n, s].y) / rise, rise) for n, t, s, _, _, feet, rise in placed if s == side and (n, s) in tags]
        early = _quantile([up for t, up, _ in mine if t < cut], 0.5) if mine else None
        late += [abs(up - early) * rise for t, up, rise in mine if t >= cut] if early is not None else []

    rows: list[ProjectedRow] = []
    errors: dict[str, list[tuple[float, float]]] = {"all": [], "ledge": [], "hold": [], "offstage": [], "centre": [], "close_zoom": [], "grabbed": [], "left": [], "right": []}
    for frame, t, side, state, camera, feet, rise in placed:
        if height[side] is None:
            continue
        top = camera.project(np.array([(state.x, state.y + height[side])]))[0]
        held = state.status in HOLD_STATUS
        offstage = abs(state.x - middle) > half or state.y < deck - 0.5
        ledge = held or offstage or abs(state.x - middle) >= 0.85 * half
        close = rise >= limits.close_px_per_unit
        tag = tags.get((frame, side))
        if tag is not None:
            miss = (float(top[0] - tag.x), float(top[1] - tag.y))
            errors["all"].append(miss)
            errors["ledge" if ledge else "centre"].append(miss)
            errors[side].append(miss)
            for name, yes in (("hold", held), ("offstage", offstage), ("close_zoom", close), ("grabbed", state.status in GRABBED_STATUS)):
                if yes:
                    errors[name].append(miss)
        rows.append(
            ProjectedRow(
                frame, t, side, state.frame, float(feet[0]), float(feet[1]), float(top[0]), float(top[1]), rise,
                ledge, close, held, tag is not None, answered.get((frame, side), False), state.status,
            )
        )  # fmt: skip
    overall = _errors(errors.pop("all"))
    slices = {name: _errors(found) for name, found in errors.items()}

    def on_screen(r: ProjectedRow) -> bool:
        body = (r.y + r.tag_y) / 2
        return 0 <= r.x < SCREEN[0] and 0 <= body < SCREEN[1]

    recovered = {}
    for name, keep in (
        ("all", lambda r: True), ("ledge", lambda r: r.ledge), ("hold", lambda r: r.held), ("close_zoom", lambda r: r.close),
        ("grabbed", lambda r: r.status in GRABBED_STATUS),
    ):  # fmt: skip
        mine = [r for r in rows if keep(r) and on_screen(r)]
        recovered[name] = {
            "projected": len(mine),
            "reader_unknown": sum(not r.reader for r in mine),
            "no_tag_at_all": sum(not r.reader and not r.seen for r in mine),
        }

    def fits(e: Mapping[str, Any]) -> list[str]:
        out = []
        for name, limit in (
            ("dx_median_px", limits.median_dx_px), ("dx_p95_px", limits.p95_dx_px),
            ("dy_residual_median_px", limits.median_dy_px), ("dy_residual_p95_px", limits.p95_dy_px),
        ):  # fmt: skip
            if e[name] is not None and e[name] > limit:
                out.append(f"{name} is {e[name]:.1f}, limit {limit:g}")
        return out

    issues = fits(overall)
    if overall["tags"] < limits.min_tags:
        issues.append(f"only {overall['tags']} tags to measure against, need {limits.min_tags}")
    share = len(placed) / in_play if in_play else 0.0
    if share < limits.min_camera_share:
        issues.append(f"a camera is known for {share:.0%} of the fighters in play, need {limits.min_camera_share:.0%}")
    ledge_ok = not issues and slices["ledge"]["tags"] >= limits.min_ledge_tags and not fits(slices["ledge"])
    return ProjectionAudit(
        not issues, ledge_ok, sum(f in cameras for f in video_frames), len(video_frames),
        {side: h for side, h in measured.items() if h is not None}, overall, slices, recovered, tuple(issues), rows,
        {"tags": len(late), "dy_median_px": _quantile(late, 0.5), "dy_p95_px": _quantile(late, 0.95)},
    )  # fmt: skip


# ----------------------------------------------------------------------------- gates


@dataclass(frozen=True, slots=True)
class Verdict:
    """All gates of one render. Labels may be used only when `accepted`."""

    accepted: bool
    ledge_accepted: bool
    offset_s: float | None
    gates: dict[str, bool]
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "reasons": list(self.reasons)}


def judge(
    cadence: CadenceAudit | None,
    hud: HudAudit | None,
    timing: Alignment | None,
    projection: ProjectionAudit | None,
    motion: MotionCheck | None = None,
    extra: Mapping[str, Sequence[str]] | None = None,
) -> Verdict:
    """Accept only what every check has proven. A check that was not run fails its gate.

    Timing passes on damage or clock alone when no motion was measured. A short stretch may hold too
    few hits for that: then one matching change names the place, and the motion must prove the frame.
    Motion that was measured and disagrees always fails. `extra` names further checks with their
    issues: each is one more gate, so it can refuse a render but never save one.
    """
    reasons = []
    for name, check in (("cadence", cadence), ("hud", hud), ("timing", timing), ("motion", motion), ("projection", projection)):
        if check is None:
            if name != "motion":
                reasons.append(f"{name}: not checked")
        else:
            reasons += [f"{name}: {issue}" for issue in check.issues]
    placed = timing is not None and timing.offset_s is not None and timing.matched >= 1 and timing.matched > 2 * timing.rival
    timing_ok = bool(timing and (timing.ok if motion is None else placed and motion.ok))
    if timing is not None and timing.held_out_error_s is not None and not timing.ok:
        timing_ok = False  # it had enough changes, and they disagree
    gates = {
        "cadence_ok": bool(cadence and cadence.ok),
        "hud_ok": bool(hud and hud.ok),
        "timing_ok": timing_ok,
        "projection_ok": bool(projection and projection.ok),
    }
    for name, issues in (extra or {}).items():
        gates[f"{name}_ok"] = not issues
        reasons += [f"{name}: {issue}" for issue in issues]
    accepted = all(gates.values())
    offset = motion.offset_s if motion is not None and motion.ok else timing.offset_s if timing else None
    return Verdict(accepted, accepted and projection.ledge_ok, offset, gates, tuple(reasons))


def accepted_labels(
    verdict: Verdict, projection: ProjectionAudit, provenance: Provenance | None = None, table: TimingTable | None = None
) -> Iterator[dict[str, Any]]:
    """Pixel labels of a render that passed every gate; raises for any other.

    Without `ledge_accepted`, rows near and off the edge are left out. `evidence` says what else
    knows about this very position: `tag` was measured against, `projected` rests on camera and
    telemetry alone. A hidden fighter keeps its label, so a user must decide whether to train on it.

    `provenance` goes into every label. With a `table`, a picture without a fight frame gets no label,
    and a label with another fight frame than the table's raises.
    """
    if not verdict.accepted:
        failed = [name for name, ok in verdict.gates.items() if not ok]
        raise ValueError(f"labels refused, failed gates: {', '.join(failed)}")
    for r in projection.rows:
        if (r.ledge and not verdict.ledge_accepted) or not (0 <= r.x < SCREEN[0] and 0 <= (r.y + r.tag_y) / 2 < SCREEN[1]):
            continue
        if table is not None:
            if r.frame not in table.fight_frame:
                continue
            if table.fight_frame[r.frame] != r.state_frame:
                raise ValueError(f"video frame {r.frame}: label of fight frame {r.state_frame}, table says {table.fight_frame[r.frame]}")
        yield {
            **(asdict(provenance) if provenance else {}),
            "frame": r.frame, "t": round(r.t, 4), "screen_side": r.side, "state_frame": r.state_frame,
            "feet": [round(r.x, 1), round(r.y, 1)], "tag": [round(r.tag_x, 1), round(r.tag_y, 1)],
            "px_per_unit": round(r.px_per_unit, 3), "ledge": r.ledge, "holding": r.held, "close_zoom": r.close,
            "evidence": "tag" if r.seen else "projected", "reader_answered": r.reader,
            "status": r.status,
        }  # fmt: skip


# ----------------------------------------------------------------------------- report


def tag_rows_of(frames: Frames, geometry: ScreenGeometry, stage: StageMap | None = None, *, every: int = 1) -> Iterator[dict[str, Any]]:
    """`fighter_pos` rows from `port_tags` by tag colour, two `hud_colour` rows, and with a stage map one `camera` row."""
    matrix: np.ndarray | None = None
    screen = {"screen": list(SCREEN), "roi": [0, 0, *SCREEN], "scale": 1}
    for n, t, image in frames:
        if n % every:
            continue
        if geometry.mode == "full":
            picture = image if image.shape[:2] == SCREEN[::-1] else cv2.resize(image, SCREEN, interpolation=cv2.INTER_AREA)
        else:
            matrix = geometry.roi_matrix(screen, image.shape) if matrix is None else matrix
            picture = cv2.warpPerspective(image, matrix, SCREEN, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        found: dict[str, list[tuple[float, float]]] = {side: [] for side in SIDES}
        for side, x, y in port_tags(picture):
            found[side].append((x, y))
        for side, at in found.items():
            sure = len(at) == 1  # two tags of one colour: one of them is scenery
            yield {
                "frame": n, "t": t, "screen_side": side, "field": "fighter_pos", "status": "ok" if sure else "unknown",
                "value": {"x": at[0][0], "y": at[0][1], "offscreen": False} if sure else None,
            }  # fmt: skip
        for side, colour in hud_colours(picture).items():
            yield {"frame": n, "t": t, "screen_side": side, "field": "hud_colour", "status": "ok" if colour else "unknown", "value": colour}
        if stage is not None:
            camera = stage.locate(picture)
            yield {
                "frame": n, "t": t, "screen_side": "global", "field": "camera",
                "status": "ok" if camera else "unknown", "value": camera and camera.to_dict(),
            }  # fmt: skip


def choose_tags(
    track: Sequence[Any], named: Callable[[], Iterable[Any]], how: str = "auto", *, enough: int = ProjectionLimits().min_tags
) -> tuple[str, list[Any]]:
    """The tags to measure against, `port` or `name`, and the rows with those tags and all cameras.

    `port_tags` knows only `P1` and `P2`. Players with a name need the classical reader, `named`. In
    a game without names a third of its sure tags were scenery, so it is no truth by itself: it only
    steps in when port tags are too few, and scenery then breaks the pixel limits, not the labels.
    """
    if how not in ("auto", "port", "name"):
        raise ValueError(f"unknown tag source {how!r}")
    here = [r for r in track if _get(r, "field") == "fighter_pos"]
    if how == "port" or (how == "auto" and len(_tags(here)) >= enough):
        return "port", list(track)
    rows = [r for r in named() if _get(r, "field") == "fighter_pos"]
    if how == "auto" and len(_tags(rows)) <= len(_tags(here)):
        return "port", list(track)
    return "name", [r for r in track if _get(r, "field") != "fighter_pos"] + rows


def cameras_from_rows(rows: Iterable[Any]) -> dict[int, Camera]:
    return {int(_get(r, "frame")): StageCamera.from_dict(_get(r, "value")) for r in rows if _get(r, "field") == "camera" and _get(r, "value")}


@dataclass(slots=True)
class Stretch:
    """One piece of video with one offset, and everything that was found out about it."""

    segment: Segment
    timing: Alignment
    motion: MotionCheck | None
    projection: ProjectionAudit | None
    verdict: Verdict
    timing_csv: TimingCsvCheck | None = None
    seat_colours: dict[int, str] | None = None  # colour of each seat, from its damage and its HUD panel

    def to_dict(self) -> dict[str, Any]:
        s = self.segment
        parts = {k: getattr(self, k) for k in ("timing", "motion", "projection", "verdict")}
        parts["timing_csv_check"] = self.timing_csv
        return {"seat_colours": self.seat_colours, "start_s": s.start_s, "end_s": s.end_s, **{k: v and v.to_dict() for k, v in parts.items()}}


def check_stretches(
    cadence: CadenceAudit | None,
    hud: HudAudit | None,
    observations: Sequence[Any],
    track_rows: Sequence[Any],
    state_rows: Sequence[StateRow],
    *,
    world_ledges: Mapping[str, Sequence[float]],
    cameras: Mapping[int, Camera] | None = None,
    reader_rows: Sequence[Any] | None = None,
    tag_height_of_seat: Mapping[int, float] | None = None,
    spliced: bool = False,
    limits: ProjectionLimits = ProjectionLimits(),
    sides: TagSides | None = None,
    table: TimingTable | None = None,
    red_seat: int | None = None,
) -> list[Stretch]:
    """Timing, motion, projection, and verdict for a whole video, or for each stretch of a spliced one.

    Give `sides` when the tag rows still go by colour: they are then moved to their HUD side. `table`
    is looked at only after the offset is final. `red_seat` is the seat that must be P1 red, where
    the maker of the video says so.
    """
    if table is not None and spliced:
        raise ValueError("a timing table belongs to one whole video, not to a spliced one")
    if sides is not None:
        track_rows = on_hud_sides(track_rows, sides)
        reader_rows = None if reader_rows is None else on_hud_sides(reader_rows, sides)
    if cameras is None:
        cameras = cameras_from_ledges(track_rows, world_ledges)

    def inside(rows: Sequence[Any] | None, s: Segment) -> list[Any] | None:
        return None if rows is None else [r for r in rows if s.start_s <= _get(r, "t") < s.end_s]

    whole = Segment(-math.inf, math.inf, 0.0, {})
    out = []
    for s in find_segments(observations, state_rows) if spliced else [whole]:
        seen, track = inside(observations, s), inside(track_rows, s)
        clocked = all(r.timer_s is not None for r in state_rows[:2])
        timing = None
        if all(r.damage is not None for r in state_rows[:2]):
            timing = verify_alignment_from_damage(seen, state_rows)
        if clocked:
            by_clock = verify_alignment_from_timer(seen, state_rows)
            if by_clock.ok and timing is not None and timing.seat_to_side:
                # The clock knows the time better, the damage knows the seats: they must agree.
                apart = abs(by_clock.offset_s - timing.offset_s)
                issues = timing.issues + ((f"clock and damage are {apart:.3f} s apart",) if apart > 0.15 else ())
                timing = replace(timing, issues=issues, ok=not issues, offset_s=by_clock.offset_s, frame_votes=by_clock.frame_votes)
            elif timing is None:
                timing = by_clock
        if timing is None:
            raise ValueError("this telemetry has neither damage nor a clock: nothing can prove the timing")
        motion = projection = None
        offset, seats = timing.offset_s, timing.seat_to_side
        if offset is not None and seats:
            reach = 0.3
            if timing.offset_range_s:
                reach += (timing.offset_range_s[1] - timing.offset_range_s[0]) / 2
            if any(tag.frame in cameras for tag in _tags(track)):
                motion = verify_offset_from_motion(
                    track, state_rows, cameras, offset_s=offset, seat_to_side=seats, search_s=min(reach, 1.5)
                )  # fmt: skip
                offset = motion.offset_s if motion.ok else offset
            projection = validate_camera_projection(
                track, state_rows, world_ledges=world_ledges, offset_s=offset, seat_to_side=seats, cameras=cameras,
                reader_rows=inside(reader_rows, s), limits=limits,
                tag_height={seats[k]: h for k, h in (tag_height_of_seat or {}).items()} or None,
            )  # fmt: skip
        extra: dict[str, Sequence[str]] = {}
        against = None
        if table is not None:
            if offset is None:
                extra["timing_csv"] = ("no blind offset to compare",)
            else:
                against = check_timing_csv(table, state_rows, {int(_get(r, "frame")): float(_get(r, "t")) for r in observations}, offset)
                extra["timing_csv"] = against.issues
        colours = None
        if sides is not None and sides.source == "hud" and seats:
            colour_at = {side: colour for colour, side in sides.side_of.items()}
            colours = {seat: colour_at[side] for seat, side in seats.items()}
        if red_seat is not None:
            right = colours is not None and colours.get(red_seat) == "red"
            extra["seat_colour"] = () if right else (f"seat {red_seat} must be P1 red, the HUD shows {(colours or {}).get(red_seat)}",)
        verdict = judge(cadence, hud, timing, projection, motion, extra)
        out.append(Stretch(s, timing, motion, projection, verdict, against, colours))
    return out


def _plain(value: Any) -> Any:
    """For JSON, which knows no infinity: `None`, as in the ends of a stretch that is the whole video."""
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, float):
        return float(value) if math.isfinite(value) else None
    return value


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m smash_vl.eval.capture_preflight", description="Go or no-go for one capture.")
    parser.add_argument("video", type=pathlib.Path)
    parser.add_argument("--states", type=pathlib.Path, help="telemetry with damage: state.npz or a wide CSV")
    parser.add_argument("--clock", choices=("file", "frame"), default="file", help="frame: capture of a replay; file: of the live match")
    parser.add_argument("--damage-model", type=pathlib.Path)
    parser.add_argument("--timer-model", type=pathlib.Path)
    parser.add_argument("--stage-map", type=pathlib.Path, help="private map of this very stage; without it no projection")
    parser.add_argument("--ledges", default="80,0", help="world x,y of the right ledge; the left one mirrors it")
    parser.add_argument("--corners", type=pathlib.Path, help="corners.txt of a webcam; HDMI needs none")
    parser.add_argument("--min-unique-fps", type=float, default=57.0)
    parser.add_argument("--every", type=int, default=2, help="look for the camera and tags in every n-th picture")
    parser.add_argument("--tags", choices=("auto", "port", "name"), default="auto", help="measure on P1/P2 tags or player names")
    parser.add_argument("--spliced", action="store_true", help="the video holds several cuts of one match")
    parser.add_argument("--render-id", default="capture", help="opaque id for the report; never a name")
    parser.add_argument("--video-source", choices=VIDEO_SOURCES, default="unspecified", help="goes into the report and every label")
    parser.add_argument("--tag-style", choices=TAG_STYLES, default="auto", help="the tags that the video is known to have")
    parser.add_argument("--split", choices=SPLITS, default="unassigned", help="dev_locked: DEV for good")
    parser.add_argument("--timing-csv", type=pathlib.Path, help="the renderer's own frame table: checks the blind offset, never sets it")
    parser.add_argument("--tracker", action="store_true", help="also run the classical tracker on every picture, to count what it misses")
    parser.add_argument("--report", type=pathlib.Path, help="JSON; keep it private")
    parser.add_argument("--labels", type=pathlib.Path, help="JSONL of accepted labels; private, and only after a GO")
    args = parser.parse_args(argv)
    if args.labels and args.video_source == "unspecified":
        parser.error("--labels needs --video-source: a label must say where its picture comes from")
    if args.timing_csv and args.video_source != "recompiled_render":
        parser.error("--timing-csv belongs to a recompiled_render: no other source knows its frames")
    if args.timing_csv and args.spliced:
        parser.error("--timing-csv does not go with --spliced")
    locked = locked_card(args.render_id, args.video, *([args.states] if args.states else []))
    if locked is not None and args.split != "dev_locked":
        parser.error(f"card {locked} is DEV for good: it needs --split dev_locked")
    style_tags = {"generic_p1_p2": "port", "player_name": "name", "auto": args.tags}[args.tag_style]
    if args.tags not in ("auto", style_tags):
        parser.error(f"--tags {args.tags} contradicts --tag-style {args.tag_style}")
    table = load_timing_csv(args.timing_csv) if args.timing_csv else None

    cadence = audit_video_cadence(args.video, min_unique_fps=args.min_unique_fps)
    geometry = ScreenGeometry.from_corners_file(args.corners) if args.corners else None
    hud = audit_hud_readiness(args.video, timer_model=args.timer_model, damage_model=args.damage_model, geometry=geometry)
    stretches: list[Stretch] = []
    source = sides = None
    if args.states and hud.geometry is not None and hud.observations:
        stage = StageMap.load(args.stage_map) if args.stage_map else None
        track = list(tag_rows_of(iter_frames(args.video), hud.geometry, stage, every=args.every))
        sides = tag_sides(track)

        def tracked() -> list[Any]:
            return [r for r in observe_tracking(iter_frames(args.video), hud.geometry) if r.frame % args.every == 0]

        reader = tracked() if args.tracker else None
        source, track = choose_tags(track, tracked if reader is None else lambda: reader, style_tags)
        x, y = (float(v) for v in args.ledges.split(","))
        stretches = check_stretches(
            cadence, hud, hud.observations, track, load_state_rows(args.states, clock=args.clock),
            world_ledges={"left": (-x, y), "right": (x, y)}, cameras=cameras_from_rows(track), spliced=args.spliced,
            reader_rows=reader, sides=sides, table=table,
            # The renderer puts the telemetry's first seat in place 1 and the second in place 2.
            red_seat=0 if args.video_source == "recompiled_render" else None,
        )  # fmt: skip
    go = bool(stretches) and all(s.verdict.accepted for s in stretches)
    used_style = {"port": "generic_p1_p2", "name": "player_name"}.get(source, args.tag_style)
    provenance = Provenance(args.render_id, args.video_source, used_style, args.split)
    report = {
        "preflight_version": PREFLIGHT_VERSION,
        **asdict(provenance),
        "tag_style_given": args.tag_style,
        "validates_hdmi_capture": go and args.video_source == "hdmi_capture",
        "verdict": "GO" if go else "NO-GO",
        "cadence": cadence.to_dict(),
        "hud": hud.to_dict(),
        "clock": args.clock,
        "tag_source": source,
        "tag_sides": sides and sides.to_dict(),
        "stretches": [s.to_dict() for s in stretches],
    }
    if args.report:
        args.report.write_text(json.dumps(_plain(report), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{args.render_id}: {report['verdict']} ({args.video_source}, {used_style}, {args.split})")
    print(f"  cadence {'ok' if cadence.ok else 'FAIL'}: {cadence.frames} frames, {cadence.unique_fps:.2f} different pictures/s")
    print(f"  hud     {'ok' if hud.ok else 'FAIL'}: {hud.mode}")
    if not stretches:
        print(f"  timing and projection were not checked: {'; '.join([*cadence.issues, *hud.issues]) or 'no telemetry given'}")
    for s in stretches:
        gates = ", ".join(f"{k}={'yes' if v else 'NO'}" for k, v in s.verdict.gates.items())
        where = f"{s.segment.start_s:.2f}-{s.segment.end_s:.2f} s" if math.isfinite(s.segment.end_s) else "whole video"
        print(f"  {where}: {gates}, ledge={'yes' if s.verdict.ledge_accepted else 'NO'}")
        for reason in s.verdict.reasons:
            print(f"    {reason}")
    if args.labels:
        with open(args.labels, "w", encoding="utf-8") as fh:
            for s in stretches:
                if s.verdict.accepted:
                    for row in accepted_labels(s.verdict, s.projection, provenance, table):
                        fh.write(json.dumps(row) + "\n")
    return 0 if go else 1


if __name__ == "__main__":
    raise SystemExit(main())
