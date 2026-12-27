"""Unified observation and event schemas for video-only Smash Ultimate readers.

Every reader emits explicit `Observation` rows with video timestamps, screen side,
field name, value (`None` = explicit unknown), confidence, status, reason, and
model version.
"""

from __future__ import annotations

import json
import pathlib
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, Literal

ScreenSide = Literal["global", "left", "right", "p1", "p2"]
ObsStatus = Literal["ok", "weak", "unknown", "contradicts", "starting"]


@dataclass(slots=True)
class Observation:
    """One causal video-only observation at a single video frame."""

    frame: int
    t: float
    seen_since: float | None
    screen_side: ScreenSide
    field: str
    value: Any | None
    confidence: float | None
    status: ObsStatus
    why: str
    model_version: str
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Observation:
        return cls(
            frame=int(data["frame"]),
            t=float(data["t"]),
            seen_since=None if data.get("seen_since") is None else float(data["seen_since"]),
            screen_side=data["screen_side"],
            field=str(data["field"]),
            value=data.get("value"),
            confidence=None if data.get("confidence") is None else float(data["confidence"]),
            status=data["status"],
            why=str(data["why"]),
            model_version=str(data["model_version"]),
            meta=dict(data.get("meta") or {}),
        )


@dataclass(slots=True)
class StockLossEvent:
    """One observed stock loss on a screen side, anchored to video timestamps."""

    t: float
    seen_since: float | None
    screen_side: ScreenSide
    stocks_before: int
    stocks_after: int
    confidence: float | None
    model_version: str
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def write_jsonl(path: str | pathlib.Path, rows: Iterable[Observation | dict[str, Any]]) -> int:
    """Write observations or dicts to a JSONL file; returns row count."""
    count = 0
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            payload = row.to_dict() if isinstance(row, Observation) else row
            fh.write(json.dumps(payload) + "\n")
            count += 1
    return count


def read_jsonl(path: str | pathlib.Path) -> list[dict[str, Any]]:
    """Read JSONL rows from disk."""
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]
