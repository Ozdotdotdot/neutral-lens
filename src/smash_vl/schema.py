"""Unified observation and event schemas for video-only Smash Ultimate readers.

Every reader emits explicit `Observation` rows with video timestamps, distinct
`picture_id` (separate from container `frame` to handle duplicated webcam frames),
`screen_side` (`global`, `left`, or `right` — mapped to fighter identity separately),
field name, value (`None` = explicit unknown, never estimated), confidence, status,
reason, `decided_t` (when causal confirmation completed), and `model_version`.
"""

from __future__ import annotations

import json
import pathlib
from dataclasses import asdict, dataclass, field, is_dataclass
from typing import Any, Iterable, Literal

ScreenSide = Literal["global", "left", "right"]
ObsStatus = Literal["ok", "weak", "blank", "unknown", "contradicts", "starting"]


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
    picture_id: int | None = None
    decided_t: float | None = None
    source_id: str | None = None
    geometry_id: str | None = None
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
            picture_id=None if data.get("picture_id") is None else int(data["picture_id"]),
            decided_t=None if data.get("decided_t") is None else float(data["decided_t"]),
            source_id=data.get("source_id"),
            geometry_id=data.get("geometry_id"),
            meta=dict(data.get("meta") or {}),
        )


@dataclass(slots=True)
class StockLossEvent:
    """One observed stock loss on a screen side, anchored to video timestamps."""

    t: float
    seen_since: float | None
    screen_side: Literal["left", "right"]
    stocks_before: int | None
    stocks_after: int | None
    confidence: float | None
    model_version: str
    decided_t: float | None = None
    source_id: str | None = None
    geometry_id: str | None = None
    evidence: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StockLossEvent:
        return cls(
            t=float(data["t"]),
            seen_since=None if data.get("seen_since") is None else float(data["seen_since"]),
            screen_side=data["screen_side"],
            stocks_before=None if data.get("stocks_before") is None else int(data["stocks_before"]),
            stocks_after=None if data.get("stocks_after") is None else int(data["stocks_after"]),
            confidence=None if data.get("confidence") is None else float(data["confidence"]),
            model_version=str(data["model_version"]),
            decided_t=None if data.get("decided_t") is None else float(data["decided_t"]),
            source_id=data.get("source_id"),
            geometry_id=data.get("geometry_id"),
            evidence=list(data.get("evidence") or []),
            meta=dict(data.get("meta") or {}),
        )


def _serialize_row(row: Any) -> dict[str, Any]:
    if hasattr(row, "to_dict") and callable(row.to_dict):
        return row.to_dict()
    if is_dataclass(row) and not isinstance(row, type):
        return asdict(row)
    if isinstance(row, dict):
        return row
    raise TypeError(f"cannot serialize JSONL row of type {type(row).__name__}")


def write_jsonl(path: str | pathlib.Path, rows: Iterable[Any]) -> int:
    """Write observations, events, or dicts to a JSONL file; returns row count."""
    count = 0
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(_serialize_row(row)) + "\n")
            count += 1
    return count


def read_jsonl(path: str | pathlib.Path) -> list[dict[str, Any]]:
    """Read JSONL rows from disk."""
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]
