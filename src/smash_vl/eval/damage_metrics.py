"""Ground truth and evaluation for `damage_pct` observations (never imported by readers).

Damage is compared as the whole number the HUD shows: truth is **floored** (`41.9` -> 41),
never rounded. Every sample is one row, on one screen side.
"""

from __future__ import annotations

import csv
import math
import pathlib
from typing import Any

import numpy as np

SIDES = ("left", "right")
BLANK = -1  # nothing displayed (KO'd)
OUTSIDE = -2  # no label at this time: never scored
SILENT = -1  # the reader gave no number


def _parse_damage(text: str | None) -> float:
    """Damage as a float; empty or negative means that no damage is displayed."""
    text = (text or "").strip()
    value = float(text) if text else -1.0
    if not math.isfinite(value):
        raise ValueError(f"damage must be a number, empty or -1, got {text!r}")
    return value if value >= 0 else -1.0


class DamageTruth:
    """Displayed damage per screen side over reference seconds.

    Reads `(console_s, left_damage, right_damage)` or `(video_s, screen_side, damage_pct)`;
    empty or `-1` means blank. `left` / `right` are HUD sides: whoever exports the CSV must
    map seats to sides, since seat 0 is not always on the left.

    A label holds until the next one on its side, which suits telemetry and change lists.
    For spot checks (say one label every 5 s) that would claim an old number between labels:
    pass a small `hold_s` so that only samples right after each label are scored.
    """

    def __init__(self, path: str | pathlib.Path, hold_s: float | None = None):
        with open(path, encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            fields = reader.fieldnames or []
            rows = list(reader)
        if not rows:
            raise ValueError(f"truth CSV is empty: {path}")

        labels: dict[str, list[tuple[float, float]]] = {side: [] for side in SIDES}
        if {"console_s", "left_damage", "right_damage"} <= set(fields):
            for r in rows:
                for side in SIDES:
                    labels[side].append((float(r["console_s"]), _parse_damage(r[f"{side}_damage"])))
        elif {"video_s", "screen_side", "damage_pct"} <= set(fields):
            for r in rows:
                side = r["screen_side"].strip().lower()
                if side not in labels:
                    raise ValueError(f"screen_side must be 'left' or 'right', got {side!r}")
                labels[side].append((float(r["video_s"]), _parse_damage(r["damage_pct"])))
        else:
            raise ValueError(
                f"unsupported damage truth CSV columns {fields!r}; expected "
                "('console_s','left_damage','right_damage') or ('video_s','screen_side','damage_pct')"
            )

        self.hold_s = hold_s
        self.t: dict[str, np.ndarray] = {}
        self.damage: dict[str, np.ndarray] = {}
        for side, pairs in labels.items():
            pairs.sort(key=lambda p: p[0])
            self.t[side] = np.array([p[0] for p in pairs], dtype=float)
            self.damage[side] = np.array([p[1] for p in pairs], dtype=float)

    def at(self, side: str, t: float | np.ndarray, offset: float = 0.0) -> np.ndarray:
        """Floored damage at video time `t` (truth t=0 is video time `offset`), BLANK or OUTSIDE."""
        arr = np.asarray(t, dtype=float) - offset
        times = self.t[side]
        if not len(times):
            return np.full(arr.shape, OUTSIDE)
        idx = np.searchsorted(times, arr, side="right") - 1
        at = np.clip(idx, 0, None)
        if self.hold_s is None:
            inside = (idx >= 0) & (arr <= times[-1])
        else:
            inside = (idx >= 0) & (arr - times[at] <= self.hold_s)
        return np.where(inside, np.floor(self.damage[side]).astype(int)[at], OUTSIDE)

    def hits(self, side: str, offset: float = 0.0) -> np.ndarray:
        """Video times at which displayed damage rises, even by less than one percent.

        Blank -> number is a respawn, not a hit. Spot checks cannot place hits in time.
        """
        if self.hold_s is not None:
            return np.zeros(0)
        d = self.damage[side]
        return self.t[side][1:][(d[:-1] >= 0) & (d[1:] > d[:-1])] + offset

    def changes(self, side: str, offset: float = 0.0) -> list[tuple[float, int, float]]:
        """`(video_time, new_number, next_change)` for each change of the displayed whole number."""
        if self.hold_s is not None or not len(self.t[side]):
            return []
        d = np.floor(self.damage[side]).astype(int)
        at = np.flatnonzero(np.diff(d)) + 1
        ends = np.append(self.t[side][at[1:]], self.t[side][-1])
        return [(float(self.t[side][i]) + offset, int(d[i]), float(e) + offset) for i, e in zip(at, ends)]


def _ratio(part: int, whole: int) -> float | None:
    return round(part / whole, 4) if whole else None


def _repeat_last(got: np.ndarray) -> np.ndarray:
    """Naive baseline: at each sample, the last number answered strictly before it."""
    out = np.full(len(got), SILENT)
    last = SILENT
    for i, value in enumerate(got):
        out[i] = last
        if value >= 0:
            last = value
    return out


def _agreement(s: dict[str, np.ndarray], got: np.ndarray, use: np.ndarray) -> dict[str, Any]:
    """Coverage and exact agreement over the samples in `use` that display a number."""
    live = use & (s["known"] >= 0)
    said = live & (got >= 0)
    exact = said & (got == s["known"])
    close = said & ((got == s["known"]) | (got == s["soon"]) | (got == s["late"]))
    return {
        "samples": int(live.sum()),
        "read": int(said.sum()),
        "coverage": _ratio(int(said.sum()), int(live.sum())),
        "exact": int(exact.sum()),
        "exact_on_answered": _ratio(int(exact.sum()), int(said.sum())),
        "exact_on_all": _ratio(int(exact.sum()), int(live.sum())),
        "off_only_at_a_change": int((close & ~exact).sum()),
        "wrong": int((said & ~close).sum()),
    }


def _section(s: dict[str, np.ndarray], use: np.ndarray) -> dict[str, Any]:
    """The reader over `use`, next to the repeat-last baseline over the very same samples."""
    out = _agreement(s, s["got"], use)
    base = _agreement(s, s["base"], use)
    same = _agreement(s, s["base"], use & (s["got"] >= 0))
    out["repeat_last"] = {
        "coverage": base["coverage"],
        "exact_on_answered": base["exact_on_answered"],
        "exact_on_all": base["exact_on_all"],
        # Where the reader answered; a silent baseline counts as not exact.
        "exact_where_reader_answered": same["exact_on_all"],
    }
    return out


def report_damage(
    rows: list[Any],
    truth: DamageTruth,
    offset: float,
    a: float,
    b: float,
    edge: float = 0.12,
    shake_s: float = 1.0,
    max_listed: int = 40,
) -> dict[str, Any]:
    """Evaluate `damage_pct` rows (dicts or `Observation`s) on video seconds `[a, b)`.

    `exact` is strict. A number that was or will be right within `edge` seconds is counted
    as `off_only_at_a_change`, and the rest as `wrong`. Samples without a label are left out.
    """
    parts: list[dict[str, np.ndarray]] = []
    lags: list[float] = []
    n_changes = 0
    dicts = [r if isinstance(r, dict) else r.to_dict() for r in rows]
    for side in SIDES:
        mine = sorted(
            (
                r
                for r in dicts
                if r.get("field") == "damage_pct" and r.get("screen_side") == side and a <= float(r["t"]) < b
            ),
            key=lambda r: float(r["t"]),
        )
        t = np.array([float(r["t"]) for r in mine], dtype=float)
        got = np.array([SILENT if r.get("value") is None else math.floor(r["value"]) for r in mine], dtype=int)
        raw = np.array(
            [SILENT if (r.get("meta") or {}).get("raw") is None else math.floor(r["meta"]["raw"]) for r in mine],
            dtype=int,
        )
        says_blank = np.array(
            [r.get("status") == "blank" or r.get("why") == "blank_single" for r in mine], dtype=bool
        )
        hits = truth.hits(side, offset)
        # A hit at the label time itself is inside the window; `shake_s` later it is over.
        latest = np.searchsorted(hits, t, side="right") - 1
        shaking = (latest >= 0) & (t - hits[np.clip(latest, 0, None)] < shake_s) if len(hits) else np.zeros(len(t), bool)
        parts.append(
            {
                "side": np.full(len(t), side),
                "t": t,
                "got": got,
                "raw": raw,
                "base": _repeat_last(got),
                "says_blank": says_blank,
                "shaking": shaking,
                "known": truth.at(side, t, offset),
                "soon": truth.at(side, t + edge, offset),
                "late": truth.at(side, t - edge, offset),
            }
        )
        for start, number, end in truth.changes(side, offset):
            if number < 0 or not a <= start < b:
                continue
            n_changes += 1
            seen = np.flatnonzero((t >= start) & (t < end) & (got == number))
            if len(seen):
                lags.append(float(t[seen[0]]) - start)

    s = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
    every = np.ones(len(s["t"]), dtype=bool)
    live, blank = s["known"] >= 0, s["known"] == BLANK

    def listed(where: np.ndarray, *keys: str) -> list[list[Any]]:
        order = np.flatnonzero(where)
        order = order[np.argsort(s["t"][order], kind="stable")][:max_listed]
        return [[s[key][i].item() for key in ("side", "t", *keys)] for i in order]

    def blanks(use: np.ndarray) -> dict[str, Any]:
        shown = use & blank
        false, base = shown & (s["got"] >= 0), shown & (s["base"] >= 0)
        near = false & ((s["got"] == s["soon"]) | (s["got"] == s["late"]))
        found = shown & s["says_blank"]
        denied = use & live & s["says_blank"]
        return {
            "samples": int(shown.sum()),
            "false_reads": int(false.sum()),
            "false_read_rate": _ratio(int(false.sum()), int(shown.sum())),
            "false_reads_only_at_a_change": int(near.sum()),
            "said_blank": int(found.sum()),
            "said_blank_rate": _ratio(int(found.sum()), int(shown.sum())),
            "blank_while_displayed": int(denied.sum()),
            "repeat_last_false_read_rate": _ratio(int(base.sum()), int(shown.sum())),
        }

    wrong = live & (s["got"] >= 0) & (s["got"] != s["known"]) & (s["got"] != s["soon"]) & (s["got"] != s["late"])
    return {
        "slice": [a, b],
        "whole_number_rule": "floor",
        "samples": int(len(every)),
        "unlabelled": int((s["known"] == OUTSIDE).sum()),
        "overall": _section(s, every),
        "per_side": {
            side: {**_section(s, s["side"] == side), "blank_display": blanks(s["side"] == side)} for side in SIDES
        },
        "by_damage": {
            "<100%": _section(s, s["known"] < 100),
            ">=100%": _section(s, s["known"] >= 100),
        },
        "after_hit": {
            "window_s": shake_s,
            "known_hits": truth.hold_s is None,
            "inside": _section(s, s["shaking"]),
            "outside": _section(s, ~s["shaking"]),
        },
        "blank_display": {
            **blanks(every),
            "false_reads_at": listed(blank & (s["got"] >= 0), "got"),
            "blank_while_displayed_at": listed(live & s["says_blank"], "known"),
        },
        "changes": {
            "in_truth": n_changes,
            "new_number_read": len(lags),
            "read_rate": _ratio(len(lags), n_changes),
            "first_read_late_s": dict(
                zip(("min", "median", "p95", "max"), np.round(np.quantile(lags, [0, 0.5, 0.95, 1]), 3).tolist())
            )
            if lags
            else None,
        },
        "raw_before_tracking": _agreement(s, s["raw"], every),
        "wrong_at": listed(wrong, "got", "known"),
        "silent_at": listed(live & (s["got"] < 0)),
    }
