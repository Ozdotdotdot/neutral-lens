"""Causal video-only match timer reader (M:SS).

Pixels in, structured `Observation` rows out: this module never imports ground-truth
telemetry or game internals.

Ported from the MarthGPT `tools/vod/timer.py` pilot (`a43bc4f`) and adapted to work
seamlessly across both clean 16:9 / tournament-overlay VODs and perspective-warped
Switch webcam footage via `smash_vl.geometry.ScreenGeometry`.
"""

from __future__ import annotations

import json
import pathlib
from typing import Iterable, Iterator

import cv2
import numpy as np

from smash_vl.geometry import ScreenGeometry
from smash_vl.schema import ObsStatus, Observation

cv2.setNumThreads(1)

MODEL_VERSION = "timer-nn-causal-v1"
DEFAULT_LAYOUT_PATH = pathlib.Path(__file__).resolve().parents[1] / "layouts" / "ssbu_timer.json"
SHIFTS = [(dx, dy) for dy in (-3, 0, 3) for dx in (-3, 0, 3)]
DIGITS = ("minutes", "tens", "ones")


def load_layout(path: str | pathlib.Path = DEFAULT_LAYOUT_PATH) -> dict:
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))


def region(picture: np.ndarray, matrix: np.ndarray, layout: dict) -> np.ndarray:
    """Warp the timer region to canonical size and high-pass filter slow brightness changes."""
    _, _, w, h = layout["roi"]
    s = layout["scale"]
    out = cv2.warpPerspective(
        picture,
        matrix,
        (w * s, h * s),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    grey = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return grey - cv2.GaussianBlur(grey, (0, 0), layout["blur"])


def patch(roi: np.ndarray, box: list[int], dx: int = 0, dy: int = 0) -> np.ndarray | None:
    """Extract one digit/colon cell as a zero-mean unit-norm vector, or None if out of bounds."""
    x, y, w, h = box
    x, y = x + dx, y + dy
    if x < 0 or y < 0 or x + w > roi.shape[1] or y + h > roi.shape[0]:
        return None
    v = roi[y : y + h : 2, x : x + w : 2].ravel()
    v = v - v.mean()
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-3 else np.zeros_like(v)


def examples(rois: Iterable[np.ndarray], labels: Iterable[int], layout: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build `(digit_vectors, digit_labels, colon_vectors)` from labelled timer ROIs."""
    digits, names, colons = [], [], []
    for roi, seconds in zip(rois, labels):
        for cell, digit in zip(DIGITS, (seconds // 60, seconds % 60 // 10, seconds % 10)):
            digits.append(patch(roi, layout["cells"][cell]))
            names.append(digit)
        colons.append(patch(roi, layout["cells"]["colon"]))
    return np.float32(digits), np.array(names), np.float32(colons)


class TimerReader:
    """Nearest-neighbor template reader over normalized digit cells with small shift search."""

    def __init__(
        self,
        digits: np.ndarray,
        names: np.ndarray,
        colons: np.ndarray,
        layout: dict,
        score: float = 0.0,
        margin: float = 0.0,
        colon_score: float = 0.0,
        model_version: str = MODEL_VERSION,
    ):
        order = np.argsort(names, kind="stable")
        self.digits = digits[order]
        self.names = names[order]
        self.colons = colons
        self.layout = layout
        self.score = score
        self.margin = margin
        self.colon_score = colon_score
        self.model_version = model_version
        self.starts = np.searchsorted(self.names, np.arange(10))
        if (np.bincount(self.names, minlength=10) == 0).any():
            missing = sorted(set(range(10)) - set(self.names.tolist()))
            raise ValueError(f"the calibration never shows {missing}")

    def save(self, path: str | pathlib.Path) -> None:
        np.savez(
            path,
            digits=self.digits.astype(np.float16),
            names=self.names,
            colons=self.colons.astype(np.float16),
            layout=json.dumps(self.layout),
            limits=[self.score, self.margin, self.colon_score],
            model_version=self.model_version,
        )

    @classmethod
    def load(cls, path: str | pathlib.Path) -> TimerReader:
        with np.load(path, allow_pickle=False) as z:
            version = str(z["model_version"]) if "model_version" in z else MODEL_VERSION
            return cls(
                z["digits"].astype(np.float32),
                z["names"],
                z["colons"].astype(np.float32),
                json.loads(str(z["layout"])),
                *map(float, z["limits"]),
                model_version=version,
            )

    def near(self, roi: np.ndarray, cell: str) -> np.ndarray:
        candidates = [patch(roi, self.layout["cells"][cell], *shift) for shift in SHIFTS]
        return np.stack([p for p in candidates if p is not None], axis=1)

    def measure(self, roi: np.ndarray) -> tuple[int, float, float, float, int]:
        """Return `(seconds, min_digit_score, min_digit_margin, colon_score, tens_digit)`."""
        views = [self.near(roi, cell) for cell in DIGITS]
        alike = self.digits @ np.concatenate(views, axis=1)
        got, scores, margins, at = [], [], [], 0
        for view in views:
            best = np.maximum.reduceat(alike[:, at : at + view.shape[1]].max(axis=1), self.starts)
            at += view.shape[1]
            order = np.argsort(best)
            got.append(int(order[-1]))
            scores.append(float(best[order[-1]]))
            margins.append(float(best[order[-1]] - best[order[-2]]))
        colon = float((self.colons @ self.near(roi, "colon")).max())
        return got[0] * 60 + got[1] * 10 + got[2], min(scores), min(margins), colon, got[1]

    def read(self, roi: np.ndarray) -> dict:
        """Classify one ROI into a sure `seconds`, weak `guess`, or neither (`None`)."""
        seconds, score, margin, colon, tens = self.measure(roi)
        is_timer = score >= self.score and colon >= self.colon_score and tens < 6
        is_sure = is_timer and margin >= self.margin
        return {
            "seconds": seconds if is_sure else None,
            "guess": seconds if is_timer and not is_sure else None,
            "score": round(score, 4),
            "margin": round(margin, 4),
            "colon": round(colon, 4),
        }


class TimerTracker:
    """Strictly causal countdown tracker. Never fills unreadable frames with interpolation.

    Requires `need` **distinct pictures** (tracked by `picture_id` when supplied) to start
    or replace a track, so duplicated container frames (e.g. a ~10 fps webcam inside a
    25 fps container) cannot confirm themselves.
    """

    def __init__(self, need: int = 3, slack: float = 0.3, memory: float = 10.0, jitter: float = 0.05):
        self.need = need
        self.slack = slack
        self.memory = memory
        self.jitter = jitter
        self.last: tuple[float, int] | None = None
        self.wait: list[tuple[float, int, int | None]] = []
        self.clock: tuple[float, float, float] | None = None

    def fits(self, before: tuple[float, int], now: tuple[float, int]) -> bool:
        down = before[1] - now[1]
        return 0 <= down < now[0] - before[0] + 1 + self.slack

    def accept(self, t: float, seconds: int, fresh: bool) -> tuple[int, str]:
        low, high = float(seconds), float(seconds) + 1.0
        if self.clock and not fresh:
            then, a, b = self.clock
            a = max(low, a - (t - then) - self.jitter)
            b = min(high, b - (t - then) + self.jitter)
            if a <= b:
                low, high = a, b
        self.last = (t, seconds)
        self.wait = []
        self.clock = (t, low, high)
        return seconds, "ok"

    def push(
        self,
        t: float,
        seconds: int | None,
        guess: int | None = None,
        picture_id: int | None = None,
    ) -> tuple[int | None, str]:
        if seconds is None:
            if guess is None:
                return None, "unreadable"
            if self.clock and t - self.clock[0] <= self.memory:
                then, low, high = self.clock
                lo_i = int(np.floor(low - (t - then) - self.jitter))
                hi_i = int(np.floor(high - (t - then) + self.jitter))
                if lo_i <= guess <= hi_i:
                    return guess, "weak, as the clock says"
            return None, "weak"
        now = (t, seconds)
        if self.last and self.fits(self.last, now):
            return self.accept(t, seconds, False)
        if self.wait and not self.fits((self.wait[-1][0], self.wait[-1][1]), now):
            self.wait = []
        if not self.wait or picture_id is None or self.wait[-1][2] != picture_id:
            self.wait.append((t, seconds, picture_id))
        if len(self.wait) >= self.need:
            return self.accept(t, seconds, True)
        return None, "contradicts" if self.last else "starting"


def _status_from_why(value: int | None, why: str) -> ObsStatus:
    if value is not None:
        return "weak" if why.startswith("weak,") else "ok"
    if why in ("contradicts", "starting"):
        return why  # type: ignore[return-value]
    return "unknown"


def _is_duplicate_frame(
    prev_thumb: np.ndarray | None,
    curr_thumb: np.ndarray,
    prev_roi: np.ndarray | None,
    curr_roi: np.ndarray,
    tol: float,
) -> bool:
    if prev_thumb is None or prev_roi is None or tol <= 0.0:
        return False
    full_diff = float(np.mean(np.abs(curr_thumb.astype(np.float32) - prev_thumb.astype(np.float32))))
    roi_diff = float(np.mean(np.abs(curr_roi - prev_roi)))
    return full_diff <= tol and roi_diff <= tol


def observe_timer(
    frames: Iterable[tuple[int, float, np.ndarray]],
    reader: TimerReader,
    geometry: ScreenGeometry,
    tracker: TimerTracker | None = None,
    *,
    source_id: str | None = None,
    geometry_id: str | None = None,
    dup_tol: float = 0.15,
) -> Iterator[Observation]:
    """Stream causal `Observation` rows for `field='timer'` from `(frame_idx, t, bgr)`."""
    tracker = tracker or TimerTracker()
    matrix: np.ndarray | None = None
    last_shape: tuple[int, ...] | None = None
    seen_since: float | None = None
    prev_thumb: np.ndarray | None = None
    prev_roi: np.ndarray | None = None
    picture_id = -1

    for n, t, picture in frames:
        if matrix is None or picture.shape[:2] != last_shape:
            matrix = geometry.roi_matrix(reader.layout, picture.shape)
            last_shape = picture.shape[:2]
        roi = region(picture, matrix, reader.layout)
        thumb = cv2.resize(picture, (64, 36), interpolation=cv2.INTER_AREA)
        is_dup = _is_duplicate_frame(prev_thumb, thumb, prev_roi, roi, dup_tol)
        if not is_dup:
            picture_id += 1
            prev_thumb = thumb
            prev_roi = roi

        raw_row = reader.read(roi)
        seconds, why = tracker.push(t, raw_row["seconds"], raw_row["guess"], picture_id=picture_id)
        t_round = round(float(t), 3)
        yield Observation(
            frame=n,
            t=t_round,
            seen_since=seen_since,
            screen_side="global",
            field="timer",
            value=seconds,
            confidence=raw_row["score"],
            status=_status_from_why(seconds, why),
            why=why,
            model_version=reader.model_version,
            picture_id=picture_id,
            decided_t=t_round,
            source_id=source_id,
            geometry_id=geometry_id or geometry.mode,
            meta={
                "raw": raw_row["seconds"],
                "guess": raw_row["guess"],
                "score": raw_row["score"],
                "margin": raw_row["margin"],
                "colon": raw_row["colon"],
                "duplicate_frame": is_dup,
            },
        )
        seen_since = t_round
