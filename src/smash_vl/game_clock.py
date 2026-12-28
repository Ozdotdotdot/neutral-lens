"""The on-screen match clock at a moment of the video, looked up from `timer` observations."""

from __future__ import annotations

import bisect
import gzip
import json
import pathlib
from typing import Any, Iterable, Sequence


def format_game_clock(seconds: float) -> str:
    """Format remaining match clock seconds as `M:SS`, e.g. `390 -> '6:30'`."""
    whole = max(0, int(round(seconds)))
    return f"{whole // 60}:{whole % 60:02d}"


class GameClockIndex:
    """Maps video seconds to on-screen match clock strings (`M:SS`) using timer observations."""

    def __init__(self, samples: Sequence[tuple[float, float]]) -> None:
        ordered = sorted(samples, key=lambda pair: pair[0])
        self._times = [t for t, _ in ordered]
        self._clocks = [c for _, c in ordered]

    @classmethod
    def from_observations(cls, source: str | pathlib.Path | Iterable[Any]) -> GameClockIndex:
        rows: Iterable[Any]
        if isinstance(source, (str, pathlib.Path)):
            path = pathlib.Path(source)
            opener = gzip.open if path.suffix == ".gz" else open
            samples: list[tuple[float, float]] = []
            with opener(path, "rt", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    if row.get("field") == "timer" and row.get("status") == "ok" and row.get("value") is not None:
                        samples.append((float(row["t"]), float(row["value"])))
            return cls(samples)
        rows = source
        samples = []
        for item in rows:
            if isinstance(item, dict):
                field, status, value, t = item.get("field"), item.get("status"), item.get("value"), item.get("t")
            else:
                field, status, value, t = (
                    getattr(item, "field", None),
                    getattr(item, "status", None),
                    getattr(item, "value", None),
                    getattr(item, "t", None),
                )
            if field == "timer" and status == "ok" and value is not None and t is not None:
                samples.append((float(t), float(value)))
        return cls(samples)

    def between(self, start: float, end: float) -> GameClockIndex:
        """The readings of one game, so that a lookup never borrows the clock of the next one."""
        a, b = bisect.bisect_left(self._times, start), bisect.bisect_right(self._times, end)
        return GameClockIndex(list(zip(self._times[a:b], self._clocks[a:b])))

    def lookup(self, t: float, *, max_gap_s: float = 2.5) -> str | None:
        if not self._times:
            return None
        pos = bisect.bisect_right(self._times, t)
        prev_idx = pos - 1 if pos > 0 else None
        next_idx = pos if pos < len(self._times) else None
        if prev_idx is not None and t - self._times[prev_idx] <= 0.5:
            return format_game_clock(self._clocks[prev_idx])
        best_idx: int | None = None
        best_dt = max_gap_s + 1e-9
        for idx in (prev_idx, next_idx):
            if idx is None:
                continue
            dt = abs(t - self._times[idx])
            if dt <= best_dt and (best_idx is None or dt < best_dt):
                best_dt = dt
                best_idx = idx
        return None if best_idx is None else format_game_clock(self._clocks[best_idx])
