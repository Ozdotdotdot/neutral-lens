"""Dual-source screen geometry and video frame reader.

Normalizes any video source onto a canonical 16:9 game plane (e.g. 1280x720) in a
single perspective warp:
  - `full`: clean 16:9 direct capture (any resolution, e.g. 720p or 1080p)
  - `crop`: axis-aligned gameplay sub-rectangle inside a tournament stream overlay
  - `corners`: 4-point oblique perspective homography (e.g. Switch webcam capture)
"""

from __future__ import annotations

import pathlib
from dataclasses import dataclass
from typing import Iterator, Literal

import cv2
import numpy as np

cv2.setNumThreads(1)

GeometryMode = Literal["full", "crop", "corners"]


def load_corners(path: str | pathlib.Path) -> np.ndarray:
    """Parse 4 screen corners in ffmpeg `perspective` format:
    `x0=...:y0=...:x1=...:y1=...:x2=...:y2=...:x3=...:y3=...`
    ordered top-left, top-right, bottom-left, bottom-right.
    """
    text = pathlib.Path(path).read_text(encoding="utf-8").strip()
    values = dict(item.split("=", 1) for item in text.split(":") if item)
    return np.float32([[float(values[f"x{i}"]), float(values[f"y{i}"])] for i in range(4)])


def parse_crop(spec: str) -> np.ndarray:
    """Parse `x,y,w,h` gameplay bounding box inside a stream frame into 4 corners."""
    parts = [float(p.strip()) for p in spec.split(",")]
    if len(parts) != 4:
        raise ValueError(f"crop must be 'x,y,w,h', got {spec!r}")
    x, y, w, h = parts
    if w <= 0 or h <= 0:
        raise ValueError(f"crop width and height must be positive, got {spec!r}")
    return np.float32([[x, y], [x + w, y], [x, y + h], [x + w, y + h]])


def full_frame_corners(width: int, height: int) -> np.ndarray:
    """Return the 4 corners of a full source video frame."""
    return np.float32([[0.0, 0.0], [float(width), 0.0], [0.0, float(height)], [float(width), float(height)]])


def to_roi_matrix(corners: np.ndarray, layout: dict) -> np.ndarray:
    """3x3 homography from source video pixels directly into the scaled ROI."""
    screen_w, screen_h = layout["screen"]
    roi_x, roi_y, _, _ = layout["roi"]
    scale = layout["scale"]
    dst = np.float32([[0, 0], [screen_w, 0], [0, screen_h], [screen_w, screen_h]])
    screen = cv2.getPerspectiveTransform(np.float32(corners), dst)
    roi_shift = np.array([[scale, 0.0, -scale * roi_x], [0.0, scale, -scale * roi_y], [0.0, 0.0, 1.0]])
    return roi_shift @ screen


@dataclass(frozen=True)
class ScreenGeometry:
    """Source-agnostic mapping from video frames to canonical 16:9 game coordinates."""

    mode: GeometryMode = "full"
    corners: np.ndarray | None = None

    @classmethod
    def full(cls) -> ScreenGeometry:
        return cls(mode="full", corners=None)

    @classmethod
    def from_crop(cls, spec: str) -> ScreenGeometry:
        return cls(mode="crop", corners=parse_crop(spec))

    @classmethod
    def from_corners_file(cls, path: str | pathlib.Path) -> ScreenGeometry:
        return cls(mode="corners", corners=load_corners(path))

    @classmethod
    def from_corners(cls, corners: np.ndarray) -> ScreenGeometry:
        arr = np.float32(corners)
        if arr.shape != (4, 2):
            raise ValueError(f"corners must have shape (4, 2), got {arr.shape}")
        return cls(mode="corners", corners=arr)

    def resolve_corners(self, frame_shape: tuple[int, ...] | None = None) -> np.ndarray:
        if self.corners is not None:
            return self.corners
        if frame_shape is None:
            raise ValueError("frame_shape is required for 'full' geometry mode")
        height, width = frame_shape[:2]
        return full_frame_corners(width, height)

    def roi_matrix(self, layout: dict, frame_shape: tuple[int, ...] | None = None) -> np.ndarray:
        return to_roi_matrix(self.resolve_corners(frame_shape), layout)


def iter_frames(path: str | pathlib.Path) -> Iterator[tuple[int, float, np.ndarray]]:
    """Yield `(frame_index, timestamp_seconds, bgr_image)` from a video file."""
    video = cv2.VideoCapture(str(path))
    if not video.isOpened():
        raise FileNotFoundError(f"cannot open video: {path}")
    idx = 0
    try:
        while True:
            ok, frame = video.read()
            if not ok:
                return
            t_sec = video.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            yield idx, t_sec, frame
            idx += 1
    finally:
        video.release()
