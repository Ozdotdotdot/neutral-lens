"""Per-broadcast and per-stage calibration profile inferred from preview frames.

Inspired by the "inspect a few previews -> emit auditable scene-specific constants" workflow:
from ~8-16 evenly spaced frames of a tournament broadcast or stream recording, `infer_broadcast_profile`
locates the 1v1 gameplay plane, finds temporally static non-HUD overlay graphics (event logos,
sponsor badges, scorebugs, stream borders), and optionally renders a 4-frame annotated contact sheet
(`render_preview_sheet`) with canonical 1280x720 coordinate ticks so a person or coding agent can
verify or add moving exclusion boxes (such as player webcams or live chat panels) before running the
fast deterministic pipeline over the entire broadcast.

Video only: never imports evaluation, telemetry, PyTorch, or engine modules.
"""

from __future__ import annotations

import json
import math
import pathlib
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from smash_vl.geometry import ScreenGeometry
from smash_vl.readers.localize import localize_frames, localize_video

CANONICAL_WIDTH, CANONICAL_HEIGHT = 1280, 720
_CANONICAL_LAYOUT: dict[str, Any] = {
    "screen": [CANONICAL_WIDTH, CANONICAL_HEIGHT],
    "roi": [0, 0, CANONICAL_WIDTH, CANONICAL_HEIGHT],
    "scale": 1.0,
}
BROADCAST_PROFILE_FORMAT = "broadcast-profile-v1"
VALID_ZONE_KINDS = ("static_overlay", "logo", "webcam", "chat", "scenery", "other")

# Standard 1280x720 1v1 HUD bands (timer + two damage/stock panels) that are expected to stay
# anchored on screen and must never be flagged as broadcast overlay exclusions.
_PROTECTED_HUD_BOXES: tuple[tuple[int, int, int, int], ...] = (
    (1020, 20, 1265, 130),  # top-right match clock
    (240, 560, 625, 720),   # left player damage + stocks + character meters (e.g. Cloud Limit)
    (665, 560, 1045, 720),  # right player damage + stocks + character meters
)

# Interior combat band: auto-detection of static overlays restricts itself to the outer frame
# perimeter (outside this interior rectangle) so static background art on a stationary camera
# is never mistaken for a stream overlay. Explicit user/agent zones may still sit anywhere.
_INTERIOR_SAFE_BOX: tuple[int, int, int, int] = (240, 145, 1040, 575)


@dataclass(frozen=True, slots=True)
class ExclusionZone:
    """Canonical 1280x720 rectangle where fighter tags, bubbles, and body peaks are ignored."""

    x0: float
    y0: float
    x1: float
    y1: float
    kind: str = "static_overlay"
    label: str = ""

    def __post_init__(self) -> None:
        vals = (self.x0, self.y0, self.x1, self.y1)
        if not all(math.isfinite(v) for v in vals):
            raise ValueError(f"exclusion zone coordinates must be finite: {vals}")
        if not (0.0 <= self.x0 < self.x1 <= CANONICAL_WIDTH and 0.0 <= self.y0 < self.y1 <= CANONICAL_HEIGHT):
            raise ValueError(
                f"exclusion zone must lie within [0,{CANONICAL_WIDTH}]x[0,{CANONICAL_HEIGHT}] with x0<x1, y0<y1; got {vals}"
            )
        if self.kind not in VALID_ZONE_KINDS:
            raise ValueError(f"exclusion zone kind must be one of {VALID_ZONE_KINDS}, got {self.kind!r}")

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.y1 - self.y0

    @property
    def area(self) -> float:
        return self.width * self.height

    def contains(self, x: float, y: float, margin: float = 0.0) -> bool:
        return (self.x0 - margin) <= x <= (self.x1 + margin) and (self.y0 - margin) <= y <= (self.y1 + margin)

    def as_int_slice(self, h: int = CANONICAL_HEIGHT, w: int = CANONICAL_WIDTH) -> tuple[int, int, int, int]:
        ix0 = max(0, min(w, int(math.floor(self.x0))))
        iy0 = max(0, min(h, int(math.floor(self.y0))))
        ix1 = max(ix0, min(w, int(math.ceil(self.x1))))
        iy1 = max(iy0, min(h, int(math.ceil(self.y1))))
        return ix0, iy0, ix1, iy1

    def to_dict(self) -> dict[str, Any]:
        return {
            "x0": round(float(self.x0), 1),
            "y0": round(float(self.y0), 1),
            "x1": round(float(self.x1), 1),
            "y1": round(float(self.y1), 1),
            "kind": self.kind,
            "label": self.label,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ExclusionZone:
        return cls(
            x0=float(data["x0"]),
            y0=float(data["y0"]),
            x1=float(data["x1"]),
            y1=float(data["y1"]),
            kind=str(data.get("kind", "static_overlay")),
            label=str(data.get("label", "")),
        )


@dataclass(frozen=True, slots=True)
class BroadcastProfile:
    """Auditable, reusable per-broadcast calibration profile (geometry + overlay exclusion zones)."""

    mode: str = "full"
    crop: tuple[float, float, float, float] | None = None
    scale: float = 1.0
    confidence: float = 1.0
    exclude_zones: tuple[ExclusionZone, ...] = ()
    notes: tuple[str, ...] = ()
    format: str = BROADCAST_PROFILE_FORMAT

    def __post_init__(self) -> None:
        if self.format != BROADCAST_PROFILE_FORMAT:
            raise ValueError(f"unsupported broadcast profile format {self.format!r}, expected {BROADCAST_PROFILE_FORMAT!r}")
        if self.mode not in ("full", "crop", "overlay", "unknown"):
            raise ValueError(f"broadcast profile mode must be 'full', 'crop', 'overlay', or 'unknown', got {self.mode!r}")
        if self.crop is not None:
            if len(self.crop) != 4 or not all(math.isfinite(v) for v in self.crop) or self.crop[2] <= 0 or self.crop[3] <= 0:
                raise ValueError(f"invalid crop box {self.crop!r}")

    def geometry(self) -> ScreenGeometry:
        if self.mode in ("crop", "overlay") and self.crop is not None:
            return ScreenGeometry.from_crop(",".join(f"{v:g}" for v in self.crop))
        return ScreenGeometry.full()

    def is_excluded(self, x: float, y: float, margin: float = 0.0) -> bool:
        return any(z.contains(x, y, margin=margin) for z in self.exclude_zones)

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": self.format,
            "mode": self.mode,
            "crop": [round(float(v), 2) for v in self.crop] if self.crop is not None else None,
            "scale": round(float(self.scale), 4),
            "confidence": round(float(self.confidence), 4),
            "exclude_zones": [z.to_dict() for z in self.exclude_zones],
            "notes": list(self.notes),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BroadcastProfile:
        raw_crop = data.get("crop")
        crop = tuple(float(v) for v in raw_crop) if raw_crop is not None else None
        zones = tuple(ExclusionZone.from_dict(z) for z in data.get("exclude_zones", ()))
        notes = tuple(str(n) for n in data.get("notes", ()))
        return cls(
            format=str(data.get("format", BROADCAST_PROFILE_FORMAT)),
            mode=str(data.get("mode", "full")),
            crop=crop,  # type: ignore[arg-type]
            scale=float(data.get("scale", 1.0)),
            confidence=float(data.get("confidence", 1.0)),
            exclude_zones=zones,
            notes=notes,
        )

    def save(self, path: str | pathlib.Path) -> pathlib.Path:
        out = pathlib.Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | pathlib.Path) -> BroadcastProfile:
        return cls.from_dict(json.loads(pathlib.Path(path).read_text(encoding="utf-8")))


def mask_excluded_hsv(hsv: np.ndarray, exclude_zones: Sequence[ExclusionZone]) -> np.ndarray:
    """Zero out excluded rectangles on a copy of `hsv` so logos/webcams cannot hide real bubbles or fire tags."""
    if not exclude_zones:
        return hsv
    out = hsv.copy()
    h, w = out.shape[:2]
    for z in exclude_zones:
        x0, y0, x1, y1 = z.as_int_slice(h, w)
        out[y0:y1, x0:x1] = 0
    return out


def point_in_zones(x: float, y: float, exclude_zones: Sequence[ExclusionZone], margin: float = 0.0) -> bool:
    return any(z.contains(x, y, margin=margin) for z in exclude_zones)


def _select_active_frames(frames: Sequence[np.ndarray], *, min_pair_diff: float = 5.0) -> list[np.ndarray]:
    """Drop near-black/menu frames and deduplicate frozen frames so only distinct active frames remain."""
    kept: list[np.ndarray] = []
    for pic in frames:
        if pic.shape[:2] != (CANONICAL_HEIGHT, CANONICAL_WIDTH):
            pic = cv2.resize(pic, (CANONICAL_WIDTH, CANONICAL_HEIGHT), interpolation=cv2.INTER_AREA)
        # Skip near-black transition frames.
        if float(pic.mean()) < 12.0 or float(pic.std()) < 8.0:
            continue
        if kept:
            # Keep only frames that differ meaningfully from all previously selected frames
            # (prevents paused menus or replay freeze-frames from mimicking static overlays).
            gray = cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY)
            diffs = [float(np.abs(gray.astype(np.float32) - cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY).astype(np.float32)).mean()) for prev in kept]
            if min(diffs) < min_pair_diff:
                continue
        kept.append(pic)
    return kept


def _merge_boxes(boxes: Sequence[tuple[int, int, int, int]], gap: int = 12) -> list[tuple[int, int, int, int]]:
    """Merge nearby or overlapping (x0, y0, x1, y1) rectangles."""
    merged = [list(b) for b in boxes]
    changed = True
    while changed:
        changed = False
        out: list[list[int]] = []
        for box in merged:
            placed = False
            for cur in out:
                if (
                    box[0] <= cur[2] + gap
                    and box[2] >= cur[0] - gap
                    and box[1] <= cur[3] + gap
                    and box[3] >= cur[1] - gap
                ):
                    cur[0] = min(cur[0], box[0])
                    cur[1] = min(cur[1], box[1])
                    cur[2] = max(cur[2], box[2])
                    cur[3] = max(cur[3], box[3])
                    placed = True
                    changed = True
                    break
            if not placed:
                out.append(box)
        merged = out
    return [(int(b[0]), int(b[1]), int(b[2]), int(b[3])) for b in merged]


def detect_static_overlay_zones(
    canonical_frames: Sequence[np.ndarray],
    *,
    max_mad: float = 3.5,
    min_grad: float = 6.0,
    min_area: int = 250,
    max_area_share: float = 0.20,
    pad: int = 8,
    min_active_frames: int = 5,
    perimeter_only: bool = True,
) -> tuple[tuple[ExclusionZone, ...], tuple[str, ...]]:
    """Find temporally invariant non-HUD overlay graphics across distinct active gameplay frames.

    Across widely spaced Smash gameplay frames the camera continuously zooms and pans, so in-game
    stage art moves while stream overlays (corner logos, scorebugs, sponsor badges, chat borders)
    stay pixel-locked. This detector marks pixels that remain within `max_mad` across active frames
    and exhibit local graphic structure (`min_grad`), excluding standard 1v1 HUD bands and (by default)
    the interior combat region.
    """
    active = _select_active_frames(canonical_frames)
    if len(active) < min_active_frames:
        return (), (f"static overlay scan skipped: only {len(active)} distinct active frames (need {min_active_frames})",)

    stack = np.stack(active, axis=0).astype(np.float32)  # (N, H, W, 3)
    med = np.median(stack, axis=0)
    # Per-pixel temporal MAD across all channels (max over BGR catches subtle hue-locked logos too).
    mad = np.median(np.abs(stack - med[None, ...]), axis=0).max(axis=2)

    # Local spatial texture/contrast on the temporal median image so flat solid skies/bars don't fire.
    med_u8 = np.clip(med, 0, 255).astype(np.uint8)
    gray = cv2.cvtColor(med_u8, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.magnitude(gx, gy) / 4.0
    # Also allow solid high-chroma badge fills adjacent to edges via mild dilation of strong edges.
    hsv_med = cv2.cvtColor(med_u8, cv2.COLOR_BGR2HSV)
    textured = (grad >= min_grad) | ((hsv_med[:, :, 1] >= 110) & (hsv_med[:, :, 2] >= 70))

    static_mask = ((mad <= max_mad) & textured).astype(np.uint8)
    # Close tiny 1-2 px anti-aliasing seams inside a logo, then drop isolated speckles.
    static_mask = cv2.morphologyEx(static_mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    static_mask = cv2.morphologyEx(static_mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

    # Never mask standard 1v1 HUD bands.
    for hx0, hy0, hx1, hy1 in _PROTECTED_HUD_BOXES:
        static_mask[hy0:hy1, hx0:hx1] = 0
    if perimeter_only:
        ix0, iy0, ix1, iy1 = _INTERIOR_SAFE_BOX
        static_mask[iy0:iy1, ix0:ix1] = 0

    screen_area = float(CANONICAL_WIDTH * CANONICAL_HEIGHT)
    if float(static_mask.sum()) / screen_area > max_area_share:
        return (), ("static overlay scan abstained: static area exceeded 20% of frame (likely stationary camera/menu)",)

    n_labels, _labels, stats, _centroids = cv2.connectedComponentsWithStats(static_mask, connectivity=8)
    raw_boxes: list[tuple[int, int, int, int]] = []
    for lbl in range(1, n_labels):
        x, y, bw, bh, area = (int(stats[lbl, k]) for k in range(5))
        if area < min_area:
            continue
        if (bw * bh) / screen_area > max_area_share:
            continue
        raw_boxes.append((max(0, x - pad), max(0, y - pad), min(CANONICAL_WIDTH, x + bw + pad), min(CANONICAL_HEIGHT, y + bh + pad)))

    merged = _merge_boxes(raw_boxes, gap=12)
    zones: list[ExclusionZone] = []
    for idx, (x0, y0, x1, y1) in enumerate(merged, start=1):
        # Drop any merged box that accidentally swallowed a protected HUD region.
        if (x1 - x0) * (y1 - y0) / screen_area > max_area_share:
            continue
        zones.append(ExclusionZone(float(x0), float(y0), float(x1), float(y1), kind="static_overlay", label=f"auto_overlay_{idx}"))

    notes = (f"static overlay scan used {len(active)} active frames; found {len(zones)} zone(s)",)
    return tuple(zones), notes


def render_preview_sheet(
    frames: Sequence[tuple[float, np.ndarray]],
    profile: BroadcastProfile,
    out_path: str | pathlib.Path,
) -> pathlib.Path:
    """Render a 2x2 canonical 1280x720 annotated preview sheet for 4-frame human/agent inspection.

    Each tile is 640x360 (0.5x scale) with subtle 100 px canonical coordinate gridlines, faint gray
    standard HUD boxes, and bright orange `exclude_zones` rectangles with canonical coordinates.
    """
    if not frames:
        raise ValueError("need at least one frame to render a preview sheet")
    # Pick up to 4 evenly spaced frames.
    if len(frames) <= 4:
        chosen = list(frames)
    else:
        idxs = np.linspace(0, len(frames) - 1, 4, dtype=int)
        chosen = [frames[int(i)] for i in idxs]
    while len(chosen) < 4:
        chosen.append(chosen[-1])

    tile_w, tile_h = CANONICAL_WIDTH // 2, CANONICAL_HEIGHT // 2
    canvas = np.zeros((CANONICAL_HEIGHT, CANONICAL_WIDTH, 3), dtype=np.uint8)

    for slot, (ts, pic) in enumerate(chosen):
        if pic.shape[:2] != (CANONICAL_HEIGHT, CANONICAL_WIDTH):
            pic = cv2.resize(pic, (CANONICAL_WIDTH, CANONICAL_HEIGHT), interpolation=cv2.INTER_AREA)
        tile = cv2.resize(pic, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        # Subtle 100 px canonical coordinate grid for instant visual coordinate reading.
        for gx in range(100, CANONICAL_WIDTH, 100):
            tx = gx // 2
            cv2.line(tile, (tx, 0), (tx, tile_h), (70, 70, 70), 1)
            if gx % 200 == 0:
                cv2.putText(tile, str(gx), (tx + 2, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (210, 210, 210), 1, cv2.LINE_AA)
        for gy in range(100, CANONICAL_HEIGHT, 100):
            ty = gy // 2
            cv2.line(tile, (0, ty), (tile_w, ty), (70, 70, 70), 1)
            if gy % 200 == 0:
                cv2.putText(tile, str(gy), (3, ty - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (210, 210, 210), 1, cv2.LINE_AA)
        # Faint HUD reference boxes.
        for hx0, hy0, hx1, hy1 in _PROTECTED_HUD_BOXES:
            cv2.rectangle(tile, (hx0 // 2, hy0 // 2), (hx1 // 2, hy1 // 2), (140, 140, 140), 1)
        # Bright orange exclusion zones with canonical coordinate labels.
        for z in profile.exclude_zones:
            x0, y0, x1, y1 = (int(round(v / 2.0)) for v in (z.x0, z.y0, z.x1, z.y1))
            cv2.rectangle(tile, (x0, y0), (x1, y1), (0, 140, 255), 2)
            tag = f"{z.label or z.kind} [{int(z.x0)},{int(z.y0)},{int(z.x1)},{int(z.y1)}]"
            ty = max(14, y0 - 4) if y0 > 18 else min(tile_h - 6, y1 + 14)
            cv2.putText(tile, tag, (max(2, x0), ty), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 200, 255), 1, cv2.LINE_AA)
        # Timestamp badge.
        cv2.rectangle(tile, (2, tile_h - 18), (94, tile_h - 2), (20, 20, 20), -1)
        cv2.putText(tile, f"t={ts:.1f}s", (6, tile_h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (240, 240, 240), 1, cv2.LINE_AA)

        row, col = divmod(slot, 2)
        canvas[row * tile_h : (row + 1) * tile_h, col * tile_w : (col + 1) * tile_w] = tile

    out = pathlib.Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out), canvas):
        raise OSError(f"failed to write preview sheet to {out}")
    return out


def _canonical_frame(frame: np.ndarray, geometry: ScreenGeometry) -> np.ndarray:
    """Warp or resize a source frame onto the canonical 1280x720 gameplay plane."""
    if geometry.mode == "full" and geometry.corners is None:
        if frame.shape[:2] == (CANONICAL_HEIGHT, CANONICAL_WIDTH):
            return frame
        return cv2.resize(frame, (CANONICAL_WIDTH, CANONICAL_HEIGHT), interpolation=cv2.INTER_AREA)
    mat = geometry.roi_matrix(_CANONICAL_LAYOUT, frame.shape)
    return cv2.warpPerspective(frame, mat, (CANONICAL_WIDTH, CANONICAL_HEIGHT), flags=cv2.INTER_LINEAR)


def _sample_raw_frames(
    video: str | pathlib.Path,
    *,
    count: int = 40,
    start_s: float | None = None,
    end_s: float | None = None,
) -> list[np.ndarray]:
    """Read up to `count` evenly spaced raw BGR frames inside `[start_s, end_s]`."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise OSError(f"cannot open video: {video}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 60.0)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total <= 0:
            raise OSError(f"video reports no frames: {video}")
        f0 = max(0, int(round((start_s or 0.0) * fps)))
        f1 = min(total - 1, int(round(end_s * fps))) if end_s is not None else total - 1
        if f1 <= f0:
            f0, f1 = 0, total - 1
        idxs = np.unique(np.linspace(f0, f1, max(1, count), dtype=int))
        frames: list[np.ndarray] = []
        for idx in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if ok and frame is not None:
                frames.append(frame)
        return frames
    finally:
        cap.release()


def infer_broadcast_profile(
    video: str | pathlib.Path,
    *,
    samples: int = 12,
    geometry: ScreenGeometry | None = None,
    crop: str | Sequence[float] | None = None,
    localize_samples: int = 40,
    start_s: float | None = None,
    end_s: float | None = None,
    preview_out: str | pathlib.Path | None = None,
    max_mad: float = 3.5,
    perimeter_only: bool = True,
) -> BroadcastProfile:
    """Infer a reusable `BroadcastProfile` from evenly spaced preview frames of `video`."""
    if geometry is not None and crop is not None:
        raise ValueError("pass at most one of geometry and crop")
    notes: list[str] = []
    mode = "full"
    crop_box: tuple[float, float, float, float] | None = None
    scale = 1.0
    confidence = 1.0

    if crop is not None:
        if isinstance(crop, str):
            parts = [float(p.strip()) for p in crop.split(",")]
            if len(parts) != 4:
                raise ValueError(f"crop string must have 4 comma-separated numbers, got {crop!r}")
            box = tuple(parts)
        else:
            box = tuple(float(v) for v in crop)
            if len(box) != 4:
                raise ValueError(f"crop sequence must have 4 numbers, got {crop!r}")
        crop_box = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
        geometry = ScreenGeometry.from_crop(",".join(f"{v:g}" for v in crop_box))
        mode = "crop"
        notes.append("geometry supplied via explicit crop")
    elif geometry is None:
        if start_s is not None or end_s is not None:
            loc_frames = _sample_raw_frames(video, count=localize_samples, start_s=start_s, end_s=end_s)
            loc = localize_frames(loc_frames)
        else:
            loc = localize_video(video, samples=localize_samples)
        mode = loc.mode
        scale = float(loc.scale) if loc.scale is not None else 1.0
        confidence = float(loc.confidence)
        raw_box = loc.meta.get("box") or loc.crop_box
        if loc.mode == "crop" and raw_box is not None:
            crop_box = (float(raw_box[0]), float(raw_box[1]), float(raw_box[2]), float(raw_box[3]))
            geometry = loc.geometry or ScreenGeometry.from_crop(",".join(f"{v:g}" for v in crop_box))
        else:
            geometry = loc.geometry or ScreenGeometry.full()
        notes.append(f"localized: {loc.why}")
    else:
        notes.append("geometry supplied directly")

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise OSError(f"cannot open video: {video}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 60.0)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total <= 0:
            raise OSError(f"video reports no frames: {video}")
        f0 = max(0, int(round((start_s or 0.0) * fps)))
        f1 = min(total - 1, int(round(end_s * fps))) if end_s is not None else total - 1
        if f1 <= f0:
            f0, f1 = 0, total - 1
        # Stay slightly inside start/end to avoid black fades at clip edges.
        margin = max(0, int(0.05 * (f1 - f0)))
        lo, hi = f0 + margin, max(f0 + margin, f1 - margin)
        idxs = np.unique(np.linspace(lo, hi, max(4, samples), dtype=int))
        sampled: list[tuple[float, np.ndarray]] = []
        for idx in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            canonical = _canonical_frame(frame, geometry)
            sampled.append((float(idx) / max(fps, 1e-3), canonical))
    finally:
        cap.release()

    zones, scan_notes = detect_static_overlay_zones(
        [pic for _, pic in sampled],
        max_mad=max_mad,
        perimeter_only=perimeter_only,
    )
    notes.extend(scan_notes)
    profile = BroadcastProfile(
        mode=mode,
        crop=crop_box,
        scale=scale,
        confidence=confidence,
        exclude_zones=zones,
        notes=tuple(notes),
    )
    if preview_out is not None and sampled:
        render_preview_sheet(sampled, profile, preview_out)
    return profile
