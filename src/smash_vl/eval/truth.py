"""Source-agnostic ground-truth CSV loader for evaluation and calibration.

Never imports private Switch `.mgc` readers (`card.py` / `fight.py`): those remain in
`MarthGPT` and export plain CSV files (`console_s,time_left`). Clean tournament VODs
can supply the same format or hand-labeled `(video_s, timer_s)` CSVs.
"""

from __future__ import annotations

import csv
import pathlib

import numpy as np


def parse_clock(text: str) -> int:
    """Parse `M:SS` into integer seconds."""
    minutes, seconds = text.strip().split(":")
    return int(minutes) * 60 + int(seconds)


class TimerTruth:
    """Piecewise-constant ground-truth match clock indexed by reference seconds."""

    def __init__(self, path: str | pathlib.Path):
        with open(path, encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            fields = reader.fieldnames or []
            rows = list(reader)
        if not rows:
            raise ValueError(f"truth CSV is empty: {path}")

        if "console_s" in fields and "time_left" in fields:
            self.t = np.array([float(r["console_s"]) for r in rows], dtype=float)
            # SSBU truncates displayed seconds rather than rounding.
            self.seconds = np.array([int(float(r["time_left"])) // 60 for r in rows], dtype=int)
        elif "video_s" in fields and "timer_s" in fields:
            self.t = np.array([float(r["video_s"]) for r in rows], dtype=float)
            self.seconds = np.array([int(float(r["timer_s"])) for r in rows], dtype=int)
        else:
            raise ValueError(
                f"unsupported truth CSV columns {fields!r}; expected "
                "('console_s','time_left') or ('video_s','timer_s')"
            )

    def at(self, t: float | np.ndarray, offset: float = 0.0) -> np.ndarray:
        """Displayed seconds at video time `t` when truth t=0 maps to video time `offset`; -1 outside."""
        arr = np.asarray(t, dtype=float) - offset
        idx = np.searchsorted(self.t, arr, side="right") - 1
        inside = (idx >= 0) & (arr <= self.t[-1])
        return np.where(inside, self.seconds[np.clip(idx, 0, None)], -1)


def about_offset(ref: TimerTruth, shows: tuple[str | float, str]) -> float:
    """Coarse offset (~0.5 s) from a single human-read landmark `(video_second, 'M:SS')`."""
    target = parse_clock(shows[1])
    inside = ref.t[ref.seconds == target]
    if not len(inside):
        raise ValueError(f"truth never shows {shows[1]}")
    return float(shows[0]) - float(inside.mean())


def fit_offset(
    truth: TimerTruth,
    t: list[float] | np.ndarray,
    seconds: np.ndarray,
    around: float,
    reach: float = 1.5,
    step: float = 0.01,
) -> tuple[float, int, float, float]:
    """Grid-search a single scalar video-to-truth offset around `around`."""
    tries = around + np.arange(-reach, reach + step / 2, step)
    good = np.array([(truth.at(t, float(o)) == seconds).sum() for o in tries])
    best = np.flatnonzero(good == good.max())
    return float(tries[best].mean()), int(good.max()), float(tries[best[0]]), float(tries[best[-1]])
