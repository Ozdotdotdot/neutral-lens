"""Versioned HUD layout registry.

Boxes are `[x, y, w, h]` on the canonical 1280x720 game plane, except timer `cells`,
which are relative to the timer `roi` after enlarging it by `scale`. See `docs/HUD-LAYOUTS.md`.
"""

from __future__ import annotations

import json
import pathlib

LAYOUT_DIR = pathlib.Path(__file__).resolve().parent

# Short names point at the current version for a source; versioned names never change meaning.
LAYOUTS: dict[str, pathlib.Path] = {
    "clean-1v1": LAYOUT_DIR / "ssbu_1v1_clean_v1.json",
    "webcam-timer": LAYOUT_DIR / "ssbu_timer_webcam_v1.json",
    "ssbu_1v1_clean_v1": LAYOUT_DIR / "ssbu_1v1_clean_v1.json",
    "ssbu_timer_webcam_v1": LAYOUT_DIR / "ssbu_timer_webcam_v1.json",
    "ssbu_timer": LAYOUT_DIR / "ssbu_timer.json",  # unversioned original of ssbu_timer_webcam_v1
}

_TIMER_KEYS = ("roi", "scale", "blur", "cells")
_SHARED_KEYS = ("version", "source_kind", "screen")


def load_layout(name_or_path: str | pathlib.Path) -> dict:
    """Load a layout by registered name, or from a JSON file path."""
    path = LAYOUTS.get(str(name_or_path), pathlib.Path(name_or_path))
    if not path.is_file():
        raise ValueError(f"unknown layout {str(name_or_path)!r}: not a file, nor one of {sorted(LAYOUTS)}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_timer_layout(name_or_path: str | pathlib.Path) -> dict:
    """Load the flat timer layout that `TimerReader` and `ScreenGeometry.roi_matrix` expect.

    Accepts a flat timer layout or a full HUD layout with a `"timer"` section; `screen`,
    `version` and `source_kind` are carried over from the full layout.
    """
    layout = load_layout(name_or_path)
    if "timer" in layout:
        layout = {**{k: layout[k] for k in _SHARED_KEYS if k in layout}, **layout["timer"]}
    missing = [k for k in ("screen", *_TIMER_KEYS) if k not in layout]
    if missing:
        raise ValueError(f"layout {str(name_or_path)!r} has no usable timer section: missing {missing}")
    return layout


def load_stock_layout(name_or_path: str | pathlib.Path) -> dict:
    """Load the stock-icon layout expected by `StockReader` from a full HUD layout or stock JSON."""
    layout = load_layout(name_or_path)
    section = layout["stocks"] if "stocks" in layout else layout
    icon = section.get("icon") or section.get("icon_size")
    if icon is None or "left" not in section or "right" not in section:
        raise ValueError(f"layout {str(name_or_path)!r} has no usable stocks section")
    return {
        "screen": layout.get("screen", [1280, 720]),
        "left": section["left"],
        "right": section["right"],
        "icon": list(icon),
        "pitch": section["pitch"],
        "max_stocks": section.get("max_stocks", 5),
        "scale": section.get("scale", 3),
        "pad": section.get("pad", 4),
        "blur": section.get("blur", 18),
    }
