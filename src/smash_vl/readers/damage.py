"""Causal video-only damage percent reader (whole numbers, 0-999, left and right HUD).

Pixels in, structured `Observation` rows out: this module never imports ground-truth
telemetry or game internals.

Per picture, one of four things is said about each side:
  - a whole number: the small `.X` and `%` right of the `ones` slot are never looked at,
    so `41.4%` is 41 and `138.5%` is 138 (truncated, not rounded);
  - `blank`: no digits are displayed (the fighter has been KO'd);
  - a weak guess: a number is there, but a runner-up digit is too close to be sure;
  - `unknown`: something is there (flash, shake, occlusion), but neither digits nor blank.

`DamageTracker` then demands agreement between distinct pictures before a change is
believed. It never looks ahead and never fills a hole with an older number.
"""

from __future__ import annotations

import json
import pathlib
import re
from dataclasses import dataclass
from typing import Any, Iterable, Iterator, Literal, Protocol, Sequence

import cv2
import numpy as np

from smash_vl.geometry import ScreenGeometry
from smash_vl.readers.timer import _is_duplicate_frame
from smash_vl.schema import ObsStatus, Observation

cv2.setNumThreads(1)

MODEL_VERSION = "damage-nn-causal-v1"
GLYPH_MODEL_VERSION = "damage-glyph-causal-v1"
OCR_MODEL_VERSION = "damage-paddleocr-causal-v1"
SIDES: tuple[Literal["left", "right"], ...] = ("left", "right")
SLOTS = ("hundreds", "tens", "ones")
BLANK = "blank"

# `left` / `right` are canonical 1280x720 boxes (x, y, w, h). Cells are (x, y, w, h) in
# scaled pixels inside such a box, like the timer layout. The digit size (~32x43 px) and
# pitch (~32 px) are estimated from the crop and template sizes published by ssbucv (MIT);
# check them against real pictures of every new source before calibrating.
DEFAULT_DAMAGE_LAYOUT: dict[str, Any] = {
    "screen": [1280, 720],
    "left": [326, 601, 154, 63],
    "right": [819, 601, 154, 63],
    "scale": 2,
    "blur": 14,
    "pad": 8,  # 720p pixels kept around the box, so that shaken digits stay visible
    "thin": 3,  # every n-th scaled pixel is compared
    "shift": {"reach": 12, "step": 3},  # shift search in scaled pixels
    "cells": {
        "hundreds": [18, 22, 68, 94],
        "tens": [82, 22, 68, 94],
        "ones": [146, 22, 68, 94],
    },
}

# For `GlyphDamageReader` on clean 1v1 video, from the digit places measured for layout
# `ssbu_1v1_clean_v1` (docs/HUD-LAYOUTS.md). The real digits are 33 px apart, not 32. The
# hundreds slot lies over the fighter portrait, which shows whenever damage is below 100%.
CLEAN_DAMAGE_LAYOUT: dict[str, Any] = {
    "version": "ssbu_1v1_clean_v1",
    "screen": [1280, 720],
    "left": [333, 613, 102, 48],
    "right": [826, 613, 102, 48],
    "scale": 1,
    "pad": 8,
    "shift": {"reach": 6, "step": 1},
    "outline": 3,  # width of the dark outline around a digit
    "decimal_point": [27, 37, 9, 9],  # inside a digit cell; drawn over the ones digit only
    "cells": {"hundreds": [0, 0, 36, 48], "tens": [33, 0, 36, 48], "ones": [66, 0, 36, 48]},
}


def load_layout(path: str | pathlib.Path) -> dict[str, Any]:
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))


def side_layout(layout: dict[str, Any], side: str) -> dict[str, Any]:
    """The layout of one side, with its padded box as the `roi` that `ScreenGeometry` expects."""
    x, y, w, h = layout[side]
    pad = layout["pad"]
    return {**layout, "roi": [x - pad, y - pad, w + 2 * pad, h + 2 * pad]}


def crop_side(picture: np.ndarray, matrix: np.ndarray, layout: dict[str, Any]) -> np.ndarray:
    """Warp one padded damage box to canonical size (BGR). `layout` comes from `side_layout`."""
    _, _, w, h = layout["roi"]
    s = layout["scale"]
    return cv2.warpPerspective(
        picture, matrix, (w * s, h * s), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )


def features(crop: np.ndarray, layout: dict[str, Any]) -> np.ndarray:
    """High-passed grey and red planes, shape (2, height, width).

    Red stays bright from 0% white to 150%+ dark red, where grey has little contrast left.
    Grey still separates the digits when the stage behind them is bright red.
    """
    planes = np.stack([cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), crop[:, :, 2]]).astype(np.float32)
    return np.stack([p - cv2.GaussianBlur(p, (0, 0), layout["blur"]) for p in planes])


def slot_views(
    feat: np.ndarray, slot: str, layout: dict[str, Any], reach: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """One slot at every shift: `(unit_vectors (2, pixels, shifts), contrast (shifts,))`.

    Contrast is the RMS of the stronger plane. The middle shift is no shift at all.
    """
    x, y, w, h = layout["cells"][slot]
    reach = layout["shift"]["reach"] if reach is None else reach
    step, thin, pad = layout["shift"]["step"], layout["thin"], layout["pad"] * layout["scale"]
    x0, y0 = x + pad - reach, y + pad - reach
    area = feat[:, max(y0, 0) : y0 + h + 2 * reach, max(x0, 0) : x0 + w + 2 * reach]
    if x0 < 0 or y0 < 0 or area.shape[1:] != (h + 2 * reach, w + 2 * reach):
        raise ValueError(f"slot {slot!r} with shift {reach} leaves the padded damage box")
    windows = np.lib.stride_tricks.sliding_window_view(area, (h, w), axis=(1, 2))
    v = windows[:, ::step, ::step, ::thin, ::thin].reshape(2, (2 * reach // step + 1) ** 2, -1)
    v = v - v.mean(axis=2, keepdims=True)
    norm = np.linalg.norm(v, axis=2, keepdims=True)
    unit = np.where(norm > 1e-3, v / np.maximum(norm, 1e-3), 0.0)
    return unit.transpose(0, 2, 1), norm[:, :, 0].max(axis=0) / np.sqrt(v.shape[2])


def split_percent(percent: int) -> tuple[int | None, int | None, int]:
    """`(hundreds, tens, ones)` as displayed; None where a leading slot stays empty."""
    if not 0 <= percent <= 999:
        raise ValueError(f"damage must be within 0-999, got {percent}")
    return (
        percent // 100 if percent >= 100 else None,
        percent // 10 % 10 if percent >= 10 else None,
        percent % 10,
    )


def examples(
    crops: Iterable[np.ndarray],
    percents: Iterable[int | None],
    layout: dict[str, Any],
    min_contrast: float = 4.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build `(digits, digit_names, blanks, blank_slots)` from labelled crops.

    `None` labels a display without digits. Empty leading slots also give blank examples.
    Blanks flatter than `min_contrast` carry no pattern; the contrast limit covers them.
    """
    digits, names, blanks, slots = [], [], [], []
    for crop, percent in zip(crops, percents):
        feat = features(crop, layout)
        shown = (None, None, None) if percent is None else split_percent(int(percent))
        for i, (slot, digit) in enumerate(zip(SLOTS, shown)):
            view, contrast = slot_views(feat, slot, layout, reach=0)
            if digit is not None:
                digits.append(view[:, :, 0])
                names.append(digit)
            elif contrast[0] >= min_contrast:
                blanks.append(view[:, :, 0])
                slots.append(i)
    _, _, w, h = layout["cells"]["ones"]
    empty = np.zeros((0, 2, len(range(0, h, layout["thin"])) * len(range(0, w, layout["thin"]))), np.float32)
    return (
        np.float32(digits) if digits else empty,
        np.array(names, dtype=int),
        np.float32(blanks) if blanks else empty,
        np.array(slots, dtype=int),
    )


def _reading(
    status: str,
    why: str,
    percent: int | None = None,
    guess: int | None = None,
    score: float | None = None,
    margin: float | None = None,
    contrast: float | None = None,
) -> dict[str, Any]:
    return {
        "percent": percent,
        "guess": guess,
        "status": status,
        "why": why,
        "score": None if score is None else round(float(score), 4),
        "margin": None if margin is None else round(float(margin), 4),
        "contrast": None if contrast is None else round(float(contrast), 2),
    }


def _washed_out(crop: np.ndarray) -> bool:
    """A white flash is as flat as an empty HUD, but hides digits instead of lacking them."""
    return float(crop.mean()) > 245.0


class DamageBackend(Protocol):
    """Anything that reads one BGR crop made by `crop_side`.

    `read` returns `percent` (sure whole number or None), `guess` (unsure number or None),
    `status` (`ok`, `weak`, `blank` or `unknown`), `why`, `score`, `margin` and `contrast`.
    """

    layout: dict[str, Any]
    model_version: str

    def read(self, crop: np.ndarray) -> dict[str, Any]: ...


class DamageReader:
    """Nearest-neighbor matcher over digits 0-9 plus blank examples for each slot.

    Limits:
      - `score`: least similarity for a slot to count as a digit
      - `margin`: least lead over the runner-up digit for a sure reading
      - `blank_score`: least similarity to a calibrated blank
      - `blank_contrast`: below this RMS a slot holds nothing at all
      - `lead_ratio`: a leading slot this much fainter than the ones digit is empty
    """

    LIMITS = ("score", "margin", "blank_score", "blank_contrast", "lead_ratio")

    def __init__(
        self,
        digits: np.ndarray,
        names: np.ndarray,
        blanks: np.ndarray,
        blank_slots: np.ndarray,
        layout: dict[str, Any] = DEFAULT_DAMAGE_LAYOUT,
        score: float = 0.6,
        margin: float = 0.08,
        blank_score: float = 0.85,
        blank_contrast: float = 10.0,
        lead_ratio: float = 0.35,
        model_version: str = MODEL_VERSION,
    ):
        counts = np.bincount(names, minlength=10)
        if (counts == 0).any():
            raise ValueError(f"the calibration never shows {np.flatnonzero(counts == 0).tolist()}")
        order = np.argsort(names, kind="stable")
        self.digits = digits[order]
        self.names = names[order]
        self.blanks = blanks
        self.blank_slots = blank_slots
        self.layout = layout
        self.score = score
        self.margin = margin
        self.blank_score = blank_score
        self.blank_contrast = blank_contrast
        self.lead_ratio = lead_ratio
        self.model_version = model_version
        self.starts = np.searchsorted(self.names, np.arange(10))

    def save(self, path: str | pathlib.Path) -> None:
        np.savez(
            path,
            digits=self.digits.astype(np.float16),
            names=self.names,
            blanks=self.blanks.astype(np.float16),
            blank_slots=self.blank_slots,
            layout=json.dumps(self.layout),
            limits=[getattr(self, name) for name in self.LIMITS],
            model_version=self.model_version,
        )

    @classmethod
    def load(cls, path: str | pathlib.Path) -> DamageReader | GlyphDamageReader:
        """Load any damage model file: the file decides which of the two readers it is."""
        with np.load(path, allow_pickle=False) as z:
            if "glyphs" in z:
                return GlyphDamageReader._from_file(z)
            return cls(
                z["digits"].astype(np.float32),
                z["names"],
                z["blanks"].astype(np.float32),
                z["blank_slots"],
                json.loads(str(z["layout"])),
                **dict(zip(cls.LIMITS, map(float, z["limits"]))),
                model_version=str(z["model_version"]),
            )

    def measure(self, crop: np.ndarray) -> list[dict[str, Any]]:
        """Per slot: best digit, its score, margin and shift, blank score, contrast per shift."""
        feat = features(crop, self.layout)
        views, contrasts = zip(*(slot_views(feat, slot, self.layout) for slot in SLOTS))
        # The better of the two planes counts: whichever still shows the digit.
        alike = np.maximum(*(self.digits[:, c] @ np.concatenate([v[c] for v in views], axis=1) for c in (0, 1)))
        by_digit = np.maximum.reduceat(alike, self.starts, axis=0).reshape(10, len(SLOTS), -1)
        out = []
        for i, contrast in enumerate(contrasts):
            best = by_digit[:, i].max(axis=1)
            order = np.argsort(best)
            digit = int(order[-1])
            known = self.blanks[self.blank_slots == i]
            still = contrast.size // 2
            out.append(
                {
                    "digit": digit,
                    "score": float(best[digit]),
                    "margin": float(best[digit] - best[order[-2]]),
                    "shift": int(by_digit[digit, i].argmax()),
                    "blank": float(max((known[:, c] @ views[i][c][:, still]).max() for c in (0, 1)))
                    if len(known)
                    else 0.0,
                    "contrast": contrast,
                }
            )
        return out

    def read(self, crop: np.ndarray) -> dict[str, Any]:
        """Classify one crop into a sure `percent`, a weak `guess`, `blank`, or `unknown`."""
        if _washed_out(crop):
            return _reading("unknown", "overexposed")
        slots = self.measure(crop)
        ones = slots[-1]
        still = ones["contrast"].size // 2
        ones_is_digit = ones["score"] >= self.score and ones["blank"] < max(self.blank_score, ones["score"])
        # Digits shake together, so an empty leading slot has to be empty where the ones moved.
        at = ones["shift"] if ones_is_digit else still
        faint = self.lead_ratio * float(ones["contrast"][at]) if ones_is_digit else 0.0

        shown: list[int | None] = []
        for slot in slots:
            contrast = float(slot["contrast"][at])
            if slot["blank"] >= self.blank_score and slot["blank"] > slot["score"]:
                shown.append(None)
            elif slot["score"] >= self.score and float(slot["contrast"][slot["shift"]]) >= faint:
                shown.append(slot["digit"])
            elif slot["score"] < self.score and contrast < max(self.blank_contrast, faint):
                shown.append(None)
            else:
                return _reading("unknown", "unreadable", score=slot["score"], contrast=contrast)

        contrast = float(ones["contrast"][at])
        if shown == [None, None, None]:
            return _reading("blank", "blank_hud", contrast=max(float(s["contrast"][still]) for s in slots))
        used = [slot for slot, digit in zip(slots, shown) if digit is not None]
        score, margin = min(s["score"] for s in used), min(s["margin"] for s in used)
        hundreds, tens, last = shown
        value = (hundreds or 0) * 100 + (tens or 0) * 10 + (last or 0)
        if last is None or tuple(shown) != split_percent(value):
            return _reading("unknown", "malformed", score=score, margin=margin, contrast=contrast)
        if margin < self.margin:
            return _reading("weak", "weak", guess=value, score=score, margin=margin, contrast=contrast)
        return _reading("ok", "ok", percent=value, score=score, margin=margin, contrast=contrast)


def glyph_templates(
    crops: Iterable[np.ndarray], percents: Iterable[int], layout: dict[str, Any] = CLEAN_DAMAGE_LAYOUT
) -> tuple[np.ndarray, np.ndarray]:
    """Average picture and mask of the digits 0-9, both (10, height, width), from steady crops.

    Uses the red plane: the fill stays bright in it from 0% white to 150%+ dark red, and the
    outline stays black. A mask covers the fill and that outline, nothing else.
    """
    pad, s = layout["pad"] * layout["scale"], layout["scale"]
    found: list[list[np.ndarray]] = [[] for _ in range(10)]
    for crop, percent in zip(crops, percents):
        for slot, digit in zip(SLOTS, split_percent(int(percent))):
            if digit is None:
                continue
            x, y, w, h = layout["cells"][slot]
            cell = crop[y + pad : y + pad + h, x + pad : x + pad + w, 2].astype(np.float32)
            low, high = float(cell.min()), float(np.percentile(cell, 95))
            found[digit].append((cell - low) / max(high - low, 1.0))
    missing = [digit for digit, cells in enumerate(found) if not cells]
    if missing:
        raise ValueError(f"the calibration never shows {missing}")

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * layout["outline"] * s + 1,) * 2)
    px, py, pw, ph = (v * s for v in layout["decimal_point"])
    glyphs, masks = [], []
    for cells in found:
        mean = np.median(np.stack(cells), axis=0)
        # Scenery can be as bright as the fill, but it does not stay the same.
        steady = np.abs(np.stack(cells) - mean).mean(axis=0) < 0.2
        _, parts, stats, _ = cv2.connectedComponentsWithStats(((mean > 0.55) & steady).astype(np.uint8))
        fill = (parts == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
        mask = cv2.dilate(fill, kernel)
        mask[py : py + ph, px : px + pw] = 0
        glyphs.append(np.where(fill, mean, np.minimum(mean, 0.5)))
        masks.append(mask)
    return np.float32(glyphs), np.float32(masks)


class GlyphDamageReader:
    """Matches only the pixels a digit itself paints: its fill and its dark outline.

    `DamageReader` compares whole cells, so real footage defeats it: behind the digits the
    stage moves, and left of a number below 100% is the fighter portrait. A digit looks the
    same in every game, and here everything outside its outline is ignored. The scenery on a
    blank display then simply fails to look like any digit.

    Limits:
      - `score`: least correlation for a slot to show a digit
      - `empty`: below this correlation with every digit, a leading slot shows none
      - `blank`: below this, the ones slot shows none; only then can the display be blank
      - `margin`: least lead over the runner-up digit for a sure reading
      - `contrast`: least RMS inside the mask, in grey levels
      - `shift_cost`: score lost per pixel of shift, so that steady digits win over chance
    """

    LIMITS = ("score", "empty", "blank", "margin", "contrast", "shift_cost")
    tracker_options = {"blank_hold_s": 0.35}

    def __init__(
        self,
        glyphs: np.ndarray,
        masks: np.ndarray,
        layout: dict[str, Any] = CLEAN_DAMAGE_LAYOUT,
        score: float = 0.68,
        empty: float = 0.6,
        blank: float = 0.5,
        margin: float = 0.06,
        contrast: float = 12.0,
        shift_cost: float = 0.004,
        model_version: str = GLYPH_MODEL_VERSION,
    ):
        self.glyphs = np.asarray(glyphs, np.float32)
        self.masks = np.asarray(masks, np.float32)
        self.layout = layout
        self.score = score
        self.empty = empty
        self.blank = blank
        self.margin = margin
        self.contrast = contrast
        self.shift_cost = shift_cost
        self.model_version = model_version

        weights = self.masks.reshape(10, -1)
        weights = weights / weights.sum(axis=1, keepdims=True)
        flat = self.glyphs.reshape(10, -1)
        flat = flat - (weights * flat).sum(axis=1, keepdims=True)
        flat = flat / np.sqrt((weights * flat * flat).sum(axis=1, keepdims=True))
        self._weights, self._weighted = weights, weights * flat
        reach, step = layout["shift"]["reach"], layout["shift"]["step"]
        moves = np.arange(-reach, reach + 1, step)
        self._cost = shift_cost / layout["scale"] * np.hypot(*np.meshgrid(moves, moves, indexing="ij")).ravel()

    def save(self, path: str | pathlib.Path) -> None:
        np.savez(
            path,
            glyphs=self.glyphs.astype(np.float16),
            masks=self.masks.astype(np.float16),
            layout=json.dumps(self.layout),
            limits=[getattr(self, name) for name in self.LIMITS],
            model_version=self.model_version,
        )

    @classmethod
    def _from_file(cls, z: Any) -> GlyphDamageReader:
        limits = dict(zip(cls.LIMITS, map(float, z["limits"])))
        layout = json.loads(str(z["layout"]))
        return cls(z["glyphs"], z["masks"], layout, **limits, model_version=str(z["model_version"]))

    @classmethod
    def load(cls, path: str | pathlib.Path) -> GlyphDamageReader:
        with np.load(path, allow_pickle=False) as z:
            return cls._from_file(z)

    def measure(self, crop: np.ndarray) -> list[dict[str, float]]:
        """Per slot: best digit, its score, its margin and the contrast where it was found."""
        red = crop[:, :, 2].astype(np.float32)
        pad, reach, step = self.layout["pad"] * self.layout["scale"], self.layout["shift"]["reach"], self.layout["shift"]["step"]
        out = []
        for slot in SLOTS:
            x, y, w, h = self.layout["cells"][slot]
            area = red[y + pad - reach : y + pad + h + reach, x + pad - reach : x + pad + w + reach]
            views = np.lib.stride_tricks.sliding_window_view(area, (h, w))[::step, ::step].reshape(-1, h * w).T
            spread = np.sqrt(np.maximum(self._weights @ (views * views) - (self._weights @ views) ** 2, 1e-6))
            alike = np.where(spread >= self.contrast, (self._weighted @ views) / spread, 0.0) - self._cost
            best = alike.max(axis=1)
            order = np.argsort(best)
            digit = int(order[-1])
            out.append(
                {
                    "digit": digit,
                    "score": float(best[digit]),
                    "margin": float(best[digit] - best[order[-2]]),
                    "contrast": float(spread[digit, int(alike[digit].argmax())]),
                }
            )
        return out

    def read(self, crop: np.ndarray) -> dict[str, Any]:
        """Classify one crop into a sure `percent`, a weak `guess`, `blank`, or `unknown`."""
        if _washed_out(crop):
            return _reading("unknown", "overexposed")
        slots = self.measure(crop)
        ones = slots[-1]
        if ones["score"] < self.blank and all(slot["score"] < self.empty for slot in slots):
            return _reading("blank", "blank_hud", score=max(ones["score"], 0.0), contrast=ones["contrast"])
        shown = [slot["digit"] if slot["score"] >= self.score else None for slot in slots]
        used = [slot for slot, digit in zip(slots, shown) if digit is not None]
        if ones["score"] < self.score or any(self.empty <= slot["score"] < self.score for slot in slots):
            # A leading slot in doubt matters as much as the ones: 129 must not read as 29.
            return _reading("unknown", "unreadable", score=ones["score"], contrast=ones["contrast"])
        score, margin = min(slot["score"] for slot in used), min(slot["margin"] for slot in used)
        value = sum((digit or 0) * unit for digit, unit in zip(shown, (100, 10, 1)))
        if tuple(shown) != split_percent(value):
            return _reading("unknown", "malformed", score=score, margin=margin, contrast=ones["contrast"])
        if margin < self.margin:
            return _reading("weak", "weak", guess=value, score=score, margin=margin, contrast=ones["contrast"])
        return _reading("ok", "ok", percent=value, score=score, margin=margin, contrast=ones["contrast"])


def parse_percent_text(text: str) -> int | None:
    """Whole-number damage in one piece of OCR text, or None when it is not clear-cut.

    The game always shows `N.N%`. With a separator the digits before it count. A `%` without
    one means the point was lost, so the last digit is the decimal: `414%` is 41.
    """
    token = text.strip().replace(" ", "")
    with_point = re.fullmatch(r"(\d{1,3})[.,:]\d?%?", token)
    if with_point:
        return int(with_point.group(1))
    glued = re.fullmatch(r"(\d{1,3})\d%", token)
    if glued:
        return int(glued.group(1))
    return int(token) if re.fullmatch(r"\d{1,3}", token) else None


class PaddleOcrDamageBackend:
    """Optional PaddleOCR backend. `paddleocr` is imported on the first read only.

    Needs no calibration, but is slower than `DamageReader`. Only the three whole-number
    slots are shown to the OCR, so the small decimal cannot be glued onto the number.
    """

    def __init__(
        self,
        layout: dict[str, Any] = DEFAULT_DAMAGE_LAYOUT,
        score: float = 0.8,
        blank_contrast: float = 10.0,
        engine: Any | None = None,
        model_version: str = OCR_MODEL_VERSION,
    ):
        self.layout = layout
        self.score = score
        self.blank_contrast = blank_contrast
        self.model_version = model_version
        self._engine = engine

    @property
    def engine(self) -> Any:
        if self._engine is None:
            try:
                from paddleocr import PaddleOCR
            except ImportError as err:
                raise ImportError(
                    "PaddleOcrDamageBackend needs the optional packages `paddleocr` and `paddlepaddle`"
                ) from err
            self._engine = PaddleOCR(
                lang="en",
                enable_mkldnn=False,  # oneDNN makes every call fail on Linux x86 (docs/PRIOR-ART.md)
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
            )
        return self._engine

    def read(self, crop: np.ndarray) -> dict[str, Any]:
        if _washed_out(crop):
            return _reading("unknown", "overexposed")
        feat = features(crop, self.layout)
        contrast = max(float(slot_views(feat, slot, self.layout, reach=0)[1][0]) for slot in SLOTS)
        if contrast < self.blank_contrast:
            return _reading("blank", "blank_hud", contrast=contrast)
        pad = self.layout["pad"] * self.layout["scale"]
        x, _, w, _ = self.layout["cells"]["ones"]
        found: list[tuple[int, float]] = []
        for result in self.engine.predict(np.ascontiguousarray(crop[:, : x + w + pad])):
            for text, score in zip(result["rec_texts"], result["rec_scores"]):
                value = parse_percent_text(text)
                if value is not None:
                    found.append((value, float(score)))
        if len(found) != 1:  # nothing, or a number torn into pieces: do not piece it together
            return _reading("unknown", "unreadable", contrast=contrast)
        value, score = found[0]
        if score < self.score:
            return _reading("weak", "weak", guess=value, score=score, contrast=contrast)
        return _reading("ok", "ok", percent=value, score=score, contrast=contrast)


@dataclass(slots=True)
class DamageStep:
    """What the tracker says at one frame. `since` is the first evidence for it."""

    value: int | None
    status: ObsStatus
    why: str
    since: float | None = None


@dataclass(slots=True)
class _Pending:
    reading: int | str
    since: float
    last: float
    picture_id: int | None
    pictures: int
    need: int
    jump: bool


class DamageTracker:
    """Strictly causal damage tracker for one side. Never repeats or invents a number.

    A changed reading (number or blank) must be seen in `confirm_pictures` **distinct**
    pictures. Until then a number is `unconfirmed_change` without a value, and a blank is
    `weak` / `blank_single`, so its first timestamp reaches stock-loss detection. Within
    `jump_window` seconds, a rise above `max_rise` or a drop above `max_drop` that does not
    look like a respawn (`respawn_below`) needs `jump_pictures` pictures. Unreadable pictures
    in between neither help nor hurt; any other readable picture starts the count again.

    A blank must also last `blank_hold_s`. After a hit the digits scatter and glow without
    their outline for up to about 0.25 s, which looks like no digits at all.
    """

    def __init__(
        self,
        confirm_pictures: int = 2,
        jump_pictures: int = 3,
        max_rise: int = 60,
        max_drop: int = 30,
        respawn_below: int = 30,
        jump_window: float = 1.0,
        pending_memory: float = 1.0,
        memory: float = 10.0,
        blank_hold_s: float = 0.0,
    ):
        self.blank_hold_s = blank_hold_s
        self.confirm_pictures = confirm_pictures
        self.jump_pictures = max(confirm_pictures, jump_pictures)
        self.max_rise = max_rise
        self.max_drop = max_drop
        self.respawn_below = respawn_below
        self.jump_window = jump_window
        self.pending_memory = pending_memory
        self.memory = memory
        self.held: int | str | None = None  # last confirmed number, or BLANK
        self.held_since = 0.0
        self.held_last = 0.0
        self.pending: _Pending | None = None

    def is_jump(self, t: float, reading: int | str) -> bool:
        if not isinstance(self.held, int) or not isinstance(reading, int):
            return False
        if t - self.held_last > self.jump_window:
            return False
        rise = reading - self.held
        return rise > self.max_rise or (-rise > self.max_drop and reading >= self.respawn_below)

    def _confirmed(self) -> DamageStep:
        if self.held == BLANK:
            return DamageStep(None, "blank", "blank_hud", self.held_since)
        return DamageStep(self.held, "ok", "ok", self.held_since)  # type: ignore[arg-type]

    def push(
        self,
        t: float,
        percent: int | None,
        guess: int | None = None,
        blank: bool = False,
        picture_id: int | None = None,
        why: str = "unreadable",
    ) -> DamageStep:
        if self.held is not None and t - self.held_last > self.memory:
            self.held = None
        if self.pending and t - self.pending.last > self.pending_memory:
            self.pending = None

        reading: int | str | None = BLANK if blank else percent
        if reading is None:
            if guess is not None and guess == self.held:
                return DamageStep(guess, "weak", "weak, as before", self.held_since)
            return DamageStep(None, "unknown", why)

        if reading == self.held:
            self.held_last = t
            self.pending = None
            return self._confirmed()

        if self.pending is None or self.pending.reading != reading:
            jump = self.is_jump(t, reading)
            need = self.jump_pictures if jump else self.confirm_pictures
            self.pending = _Pending(reading, t, t, picture_id, 1, need, jump)
        elif picture_id is None or picture_id != self.pending.picture_id:
            self.pending.pictures += 1
            self.pending.last = t
            self.pending.picture_id = picture_id

        now = self.pending
        held_long = reading != BLANK or t - now.since >= self.blank_hold_s - 1e-9
        if now.pictures >= now.need and held_long:
            self.held, self.held_since, self.held_last = reading, now.since, t
            self.pending = None
            return self._confirmed()
        if reading == BLANK:
            return DamageStep(None, "weak", "blank_single", now.since)
        if now.jump:
            return DamageStep(None, "contradicts", "impossible_jump", now.since)
        if self.held is None:
            return DamageStep(None, "starting", "starting", now.since)
        return DamageStep(None, "unknown", "unconfirmed_change", now.since)


def observe_damage(
    frames: Iterable[tuple[int, float, np.ndarray]],
    reader: DamageBackend,
    geometry: ScreenGeometry,
    trackers: dict[str, DamageTracker] | None = None,
    *,
    source_id: str | None = None,
    geometry_id: str | None = None,
    dup_tol: float = 0.15,
) -> Iterator[Observation]:
    """Stream two causal `Observation` rows (left, then right) per frame for `damage_pct`.

    `meta["raw_status"]` is what this picture alone says, before tracking. `meta["since"]`
    is the first evidence for the row's claim: on blank rows, the first blank picture.
    """
    trackers = trackers or {side: DamageTracker(**getattr(reader, "tracker_options", {})) for side in SIDES}
    layouts = {side: side_layout(reader.layout, side) for side in SIDES}
    matrices: dict[str, np.ndarray] = {}
    last_shape: tuple[int, ...] | None = None
    seen_since: float | None = None
    prev_thumb: np.ndarray | None = None
    prev_crops: dict[str, np.ndarray] = {}
    raws: dict[str, dict[str, Any]] = {}
    picture_id = -1

    for n, t, picture in frames:
        if picture.shape[:2] != last_shape:
            matrices = {side: geometry.roi_matrix(layouts[side], picture.shape) for side in SIDES}
            last_shape = picture.shape[:2]
        crops = {side: crop_side(picture, matrices[side], layouts[side]) for side in SIDES}
        thumb = cv2.resize(picture, (64, 36), interpolation=cv2.INTER_AREA)
        is_dup = all(
            _is_duplicate_frame(
                prev_thumb,
                thumb,
                prev_crops[side].astype(np.float32) if side in prev_crops else None,
                crops[side].astype(np.float32),
                dup_tol,
            )
            for side in SIDES
        )
        if not is_dup:
            picture_id += 1
            prev_thumb, prev_crops = thumb, crops
            # A fade to black shows no digits either, but says nothing about a KO.
            dark = int(thumb.max()) < 12
            raws = {
                side: _reading("unknown", "black_picture") if dark else reader.read(crops[side])
                for side in SIDES
            }

        t_round = round(float(t), 3)
        for side in SIDES:
            raw = raws[side]
            step = trackers[side].push(
                t_round,
                raw["percent"],
                raw["guess"],
                blank=raw["status"] == BLANK,
                picture_id=picture_id,
                why=raw["why"],
            )
            yield Observation(
                frame=n,
                t=t_round,
                seen_since=seen_since,
                screen_side=side,
                field="damage_pct",
                value=step.value,
                confidence=raw["score"],
                status=step.status,
                why=step.why,
                model_version=reader.model_version,
                picture_id=picture_id,
                decided_t=t_round,
                source_id=source_id,
                geometry_id=geometry_id or geometry.mode,
                meta={
                    "raw": raw["percent"],
                    "guess": raw["guess"],
                    "raw_status": raw["status"],
                    "raw_why": raw["why"],
                    "since": step.since,
                    "score": raw["score"],
                    "margin": raw["margin"],
                    "contrast": raw["contrast"],
                    "duplicate_frame": is_dup,
                },
            )
        seen_since = t_round
