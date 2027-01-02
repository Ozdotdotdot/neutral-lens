"""Resumable, streaming builder that turns set VODs into a dataset of games.

    entries = load_vod_manifest("vods.json")
    manifest = build_dataset(entries, "data/sets", DatasetConfig(timer_model="timer.npz"))

Every VOD is decoded once. Rows go straight to disk, so memory use does not grow with the
rows. Outputs are written to a temporary directory and moved into place when complete:

    <output_dir>/manifest.json                     totals, one line per VOD, error log
    <output_dir>/vods/<vod_id>/observations.jsonl.gz
    <output_dir>/vods/<vod_id>/stock_losses.jsonl
    <output_dir>/vods/<vod_id>/games.jsonl
    <output_dir>/vods/<vod_id>/report.md
    <output_dir>/vods/<vod_id>/vod_meta.json       provenance and status

A VOD that failed, or whose HUD was not found, still gets a `vod_meta.json` and counts in
the totals. Outputs name a video by its `vod_id` only: paths, file names and URLs can hold
player names, so they are not stored and are removed from error messages.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import math
import os
import pathlib
import re
import shutil
import subprocess
import time
from collections import Counter
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
from functools import partial
from typing import Any, Iterable, Iterator, Sequence

import cv2
import numpy as np

from smash_vl.dataset.segment import SEGMENT_VERSION, GameSegmenter, GameSegments
from smash_vl.geometry import ScreenGeometry, parse_crop
from smash_vl.layouts import load_stock_layout
from smash_vl.readers.broadcast_profile import BroadcastProfile
from smash_vl.readers.damage import DamageReader, observe_damage
from smash_vl.readers.learned_tracking import (
    FIGHTER_NAMES,
    LEDGE_NAMES,
    HybridFighterTracker,
    HybridStageTracker,
    LearnedDetector,
)
from smash_vl.readers.ledge import LedgeDepartureDetector, LedgeDepartureEvent
from smash_vl.readers.localize import localize_video
from smash_vl.readers.stock_loss import (
    GameEndDetector,
    SplashSignalDetector,
    StockLossDetector,
    format_stock_loss_report,
)
from smash_vl.readers.stocks import StockReader
from smash_vl.readers.timer import TimerReader, observe_timer
from smash_vl.readers.tracking import observe_tracking
from smash_vl.schema import Observation, StockLossEvent, write_jsonl

BUILDER_VERSION = "dataset-builder-v1"
STATUSES = ("ok", "failed", "skipped_unlocalized")
# YouTube ids may start with "-" or "_". No leading dot: those names are temporary files.
_VOD_ID = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9._-]{0,127}")


# ----------------------------------------------------------------------------- inputs


@dataclass(frozen=True)
class VodEntry:
    """One video to process. `vod_id` is the only name that reaches the outputs.

    `crop` is `"x,y,w,h"` or four numbers. `corners` is a corner file (see `load_corners`)
    or four `[x, y]` points. With neither, the HUD is located automatically. Videos of one set or
    broadcast can share a `group`; the M3 exporter then keeps them in one split.
    """

    vod_id: str
    path_or_url: str
    source_kind: str = "clean"
    crop: str | Sequence[float] | None = None
    corners: str | Sequence[Sequence[float]] | None = None
    layout: str = "clean-1v1"
    split: str = "unassigned"
    group: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.vod_id, str) or not _VOD_ID.fullmatch(self.vod_id):
            raise ValueError(f"vod_id must be letters, digits, '.', '_' or '-', got {self.vod_id!r}")
        if self.group is not None and not (isinstance(self.group, str) and _VOD_ID.fullmatch(self.group)):
            raise ValueError(f"{self.vod_id}: group must be letters, digits, '.', '_' or '-'")
        if not self.path_or_url:
            raise ValueError(f"{self.vod_id}: path_or_url is empty")
        if self.crop is not None and self.corners is not None:
            raise ValueError(f"{self.vod_id}: give at most one of crop and corners")
        if self.crop is not None:
            parse_crop(self.crop_spec)

    @property
    def crop_spec(self) -> str:
        return self.crop if isinstance(self.crop, str) else ",".join(map(str, self.crop or ()))

    @property
    def is_url(self) -> bool:
        return str(self.path_or_url).lower().startswith(("http://", "https://"))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VodEntry:
        unknown = sorted(set(data) - {f.name for f in fields(cls)})
        if unknown:  # a misspelled "crop" must not silently become automatic localization
            raise ValueError(f"unknown manifest keys {unknown} for vod_id {data.get('vod_id')!r}")
        return cls(**data)


def load_vod_manifest(path: str | pathlib.Path) -> list[VodEntry]:
    """Read entries from JSONL, a JSON list, or a JSON object with a `"vods"` list."""
    path = pathlib.Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        data = json.loads(text)
        rows = data["vods"] if isinstance(data, dict) else data
    return [VodEntry.from_dict(row) for row in rows]


@dataclass(frozen=True)
class DatasetConfig:
    """Settings shared by all VODs. Without a timer, damage, or M3 model that reader is off."""

    timer_model: str | pathlib.Path | None = None
    damage_model: str | pathlib.Path | None = None
    m3_model: str | pathlib.Path | None = None  # ONNX joint/stage/fighter detector for LearnedDetector
    m3_min_score: float = 0.30
    broadcast_profile: str | pathlib.Path | None = None  # optional BroadcastProfile JSON (crop + exclude_zones)
    target_fps: float | None = 15.0  # None reads every frame
    use_stocks: bool = True
    use_signals: bool = True  # central stock splash and GAME! banner
    gap_s: float = 6.0
    min_game_s: float = 15.0
    localize_samples: int = 40
    clip_pre_s: float = 4.0
    clip_post_s: float = 2.0
    download_dir: str | pathlib.Path | None = None  # default: <output_dir>/downloads
    min_free_gb: float = 10.0
    delete_video_after: bool = False  # only ever deletes videos this builder downloaded

    def __post_init__(self) -> None:
        if self.target_fps is not None and self.target_fps <= 0:
            raise ValueError(f"target_fps must be positive or None, got {self.target_fps}")
        if not (0.0 < self.m3_min_score <= 1.0):
            raise ValueError(f"m3_min_score must be in (0, 1], got {self.m3_min_score}")
        if not (self.timer_model or self.damage_model or self.use_stocks or self.m3_model):
            raise ValueError("nothing to read: enable stocks or give a timer, damage, or m3 model")


@dataclass(frozen=True)
class Models:
    """Loaded readers with the provenance of their files. They keep no state per video."""

    timer: TimerReader | None = None
    damage: DamageReader | None = None
    m3: LearnedDetector | None = None
    broadcast_profile: BroadcastProfile | None = None
    provenance: dict[str, dict[str, str]] = field(default_factory=dict)

    @classmethod
    def load(cls, config: DatasetConfig) -> Models:
        loaded: dict[str, Any] = {}
        provenance: dict[str, dict[str, str]] = {}
        for name, path, reader in (
            ("timer", config.timer_model, TimerReader),
            ("damage", config.damage_model, DamageReader),
        ):
            if path is not None:
                loaded[name] = reader.load(path)
                digest = hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()
                provenance[name] = {"model_version": loaded[name].model_version, "sha256": digest}
        if config.m3_model is not None:
            detector = LearnedDetector.from_onnx(config.m3_model, min_score=config.m3_min_score)
            digest = hashlib.sha256(pathlib.Path(config.m3_model).read_bytes()).hexdigest()
            loaded["m3"] = detector
            provenance["m3"] = {"model_version": detector.version, "sha256": digest}
        if config.broadcast_profile is not None:
            prof_path = pathlib.Path(config.broadcast_profile)
            profile = BroadcastProfile.load(prof_path)
            digest = hashlib.sha256(prof_path.read_bytes()).hexdigest()
            loaded["broadcast_profile"] = profile
            provenance["broadcast_profile"] = {"format": profile.format, "sha256": digest}
        return cls(**loaded, provenance=provenance)


# ----------------------------------------------------------------------------- frames


@dataclass(slots=True)
class FrameStats:
    source_fps: float = 0.0
    frames_reported: int = 0  # what the container claims
    frames_scanned: int = 0
    frames_used: int = 0
    last_t: float = 0.0
    frame_size: list[int] | None = None


def iter_sampled_frames(
    path: str | pathlib.Path, target_fps: float | None = 15.0, stats: FrameStats | None = None
) -> Iterator[tuple[int, float, np.ndarray]]:
    """`iter_frames`, thinned to at most about `target_fps` by timestamp.

    Yields the same frame numbers and timestamps as `iter_frames`. Skipped frames are never
    turned into images. Timestamps always rise. A video that ends well before its container
    says it should raises `ValueError`, so a truncated file is not mistaken for a short set.
    """
    stats = stats if stats is not None else FrameStats()
    video = cv2.VideoCapture(str(path))
    try:
        if not video.isOpened():
            raise ValueError("cannot open the video: corrupt or unsupported file")
        fps = float(video.get(cv2.CAP_PROP_FPS))
        stats.source_fps = fps if math.isfinite(fps) and fps > 0 else 0.0
        stats.frames_reported = max(0, int(video.get(cv2.CAP_PROP_FRAME_COUNT)))
        half = 0.5 / stats.source_fps if stats.source_fps else 0.0
        due, last = 0.0, -1.0
        while video.grab():
            n, t = stats.frames_scanned, video.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            stats.frames_scanned += 1
            stats.last_t = max(stats.last_t, t)
            if t <= last or t < due - half:
                continue
            ok, frame = video.retrieve()
            if not ok:
                continue
            last = t
            if target_fps is not None:
                due = (math.floor((t + half) * target_fps + 1e-6) + 1) / target_fps
            stats.frames_used += 1
            stats.frame_size = [frame.shape[1], frame.shape[0]]
            yield n, t, frame
    finally:
        video.release()
    if not stats.frames_used:
        raise ValueError("no frame could be decoded")
    if stats.source_fps and stats.frames_scanned < 0.9 * stats.frames_reported:
        # Variable frame rates make the count unreliable, so the time has to be short too.
        expected = stats.frames_reported / stats.source_fps
        if stats.last_t < 0.9 * expected - 1.0 / stats.source_fps:
            raise ValueError(f"the video ends at {stats.last_t:.1f} s of {expected:.1f} s: truncated or corrupt")


class _OneFrame:
    """Hands one frame at a time to the generator-style readers, so that all readers can
    share a single decode pass without buffering."""

    def __init__(self) -> None:
        self.item: tuple[int, float, np.ndarray] | None = None

    def __iter__(self) -> _OneFrame:
        return self

    def __next__(self) -> tuple[int, float, np.ndarray]:
        if self.item is None:
            raise RuntimeError("a reader asked for a frame that has not been decoded yet")
        item, self.item = self.item, None
        return item


def observe_all(
    frames: Iterable[tuple[int, float, np.ndarray]],
    geometry: ScreenGeometry,
    config: DatasetConfig,
    models: Models,
    *,
    layout: str = "clean-1v1",
    source_id: str | None = None,
) -> Iterator[Observation]:
    """Rows of every enabled reader, frame by frame, in one pass over `frames`."""
    pulled: list[tuple[_OneFrame, Iterator[Observation], int]] = []
    if models.timer is not None:
        slot = _OneFrame()
        pulled.append((slot, observe_timer(slot, models.timer, geometry, source_id=source_id), 1))
    if models.damage is not None:
        slot = _OneFrame()
        pulled.append((slot, observe_damage(slot, models.damage, geometry, source_id=source_id), 2))
    if models.m3 is not None:
        detector = models.m3
        detector._last = None
        classes = set(detector.meta.classes)
        has_fighters = bool(classes & set(FIGHTER_NAMES))
        has_stage = len({LEDGE_NAMES[c] for c in classes if c in LEDGE_NAMES}) >= 2
        if not has_fighters and not has_stage:
            raise ValueError("m3_model has neither fighter nor both ledge classes")
        exclude_zones = models.broadcast_profile.exclude_zones if models.broadcast_profile is not None else ()
        fighter_tracker = (
            HybridFighterTracker(
                partial(detector.fighters, min_score=min(detector.min_score, detector.WEAKEST)),
                version=detector.version,
                exclude_zones=exclude_zones,
            )
            if has_fighters
            else None
        )
        stage_tracker = HybridStageTracker(detector.detect, version=detector.version) if has_stage else None
        slot = _OneFrame()
        pulled.append(
            (
                slot,
                observe_tracking(
                    slot,
                    geometry,
                    source_id=source_id,
                    stage_tracker=stage_tracker,
                    fighter_tracker=fighter_tracker,
                ),
                3,
            )
        )
    stocks = None
    if config.use_stocks:
        stocks = StockReader(geometry, layout=load_stock_layout(layout), source_id=source_id)
    signals = []
    if config.use_signals:
        signals = [
            SplashSignalDetector(geometry, source_id=source_id),
            GameEndDetector(geometry, need=3, source_id=source_id),
        ]
    for n, t, picture in frames:
        for slot, rows, count in pulled:
            slot.item = (n, t, picture)
            for _ in range(count):
                yield next(rows)
        if stocks is not None:
            yield from stocks.push(n, t, picture)
        for detector in signals:
            yield detector.push(n, t, picture)


# --------------------------------------------------------------------------- download


def check_free_disk(directory: str | pathlib.Path, min_free_gb: float) -> float:
    """Free space in GB; raises `RuntimeError` when it is below `min_free_gb`."""
    free = shutil.disk_usage(directory).free / 1e9
    if free < min_free_gb:
        raise RuntimeError(f"not enough disk space: {free:.1f} GB free, need at least {min_free_gb:g} GB")
    return free


def download_vod(
    url: str,
    dest_dir: str | pathlib.Path,
    vod_id: str,
    *,
    min_free_gb: float = 10.0,
    max_height: int = 720,
) -> pathlib.Path:
    """Download one video to `<dest_dir>/<vod_id>.mp4` with `uvx yt-dlp`, and return it.

    A finished earlier download is reused. Requests are spaced out and rate limited. H.264
    is preferred because OpenCV builds often cannot decode AV1.
    """
    if not _VOD_ID.fullmatch(vod_id):
        raise ValueError(f"unsafe vod_id {vod_id!r}")
    if not url.lower().startswith(("http://", "https://")):
        raise ValueError("only http(s) URLs can be downloaded")
    dest = pathlib.Path(dest_dir)
    target = dest / f"{vod_id}.mp4"
    if target.is_file():
        return target
    dest.mkdir(parents=True, exist_ok=True)
    free = check_free_disk(dest, min_free_gb)
    for tool in ("uvx", "ffmpeg"):
        if shutil.which(tool) is None:
            raise RuntimeError(f"downloading needs {tool!r} on the PATH")
    h = f"[height<={max_height}]"
    command = [
        "uvx", "yt-dlp",
        "--no-playlist", "--no-progress", "--no-overwrites",
        "--format", f"bv*{h}[vcodec^=avc1]+ba[ext=m4a]/b{h}[ext=mp4]/bv*{h}+ba/b{h}",
        "--merge-output-format", "mp4", "--remux-video", "mp4",
        "--max-filesize", str(max(1, int((free - min_free_gb) * 1e9))),
        "--sleep-requests", "1", "--sleep-interval", "5", "--max-sleep-interval", "15",
        "--limit-rate", "8M", "--retries", "3",
        "--output", str(dest).replace("%", "%%") + f"/{vod_id}.%(ext)s",
        "--", url,
    ]  # fmt: skip
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    if done.returncode != 0 or not target.is_file():
        errors = [line for line in (done.stderr or "").splitlines() if line.startswith("ERROR")]
        reason = errors[-1] if errors else "no file was written (too large for the free disk space?)"
        raise RuntimeError(f"yt-dlp failed with exit code {done.returncode}: {reason}")
    return target


# ---------------------------------------------------------------------------- one VOD


def _write_text(path: pathlib.Path, text: str) -> None:
    """Replace a file in one step, so that readers never see half of it."""
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def _json(data: Any) -> str:
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


def _without_names(
    message: str, entry: VodEntry, video: pathlib.Path | None, config: DatasetConfig | None = None
) -> str:
    """Remove paths, file names and URLs of this entry from an error message."""
    private = {str(entry.path_or_url)}
    paths = [pathlib.Path(str(entry.path_or_url)), *([video] if video else [])]
    if isinstance(entry.corners, str):
        paths.append(pathlib.Path(entry.corners))
    if config is not None:
        for model_path in (config.timer_model, config.damage_model, config.m3_model, config.broadcast_profile):
            if model_path is not None:
                paths.append(pathlib.Path(str(model_path)))
    for path in paths:
        private |= {str(path), str(path.absolute()), path.name}
        if len(path.stem) >= 4 and path.stem != entry.vod_id:
            private.add(path.stem)
    for text in sorted(private - {"", "."}, key=len, reverse=True):
        message = message.replace(text, "<source>")
    return message


def _settings_id(entry: VodEntry, config: DatasetConfig, models: Models) -> str:
    """Changes whenever the same video could give different rows or games."""
    keep = ("target_fps", "use_stocks", "use_signals", "gap_s", "min_game_s", "localize_samples")
    cfg_parts: dict[str, Any] = {name: getattr(config, name) for name in keep}
    if "m3" in models.provenance:
        cfg_parts["m3_min_score"] = config.m3_min_score
    parts = {
        "builder": BUILDER_VERSION,
        "models": models.provenance,
        "config": cfg_parts,
        "entry": [entry.source_kind, entry.crop, entry.corners, entry.layout],
    }
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _locate(
    entry: VodEntry,
    video: pathlib.Path,
    config: DatasetConfig,
    broadcast_profile: BroadcastProfile | None = None,
) -> tuple[ScreenGeometry | None, dict]:
    """The game's place in the picture, and where that knowledge comes from."""
    if entry.crop is not None:
        x, y, w, h = map(float, entry.crop_spec.split(","))
        return ScreenGeometry.from_crop(entry.crop_spec), {"origin": "given", "mode": "crop", "box": [x, y, w, h]}
    if entry.corners is not None:
        if isinstance(entry.corners, str):
            geometry = ScreenGeometry.from_corners_file(entry.corners)
        else:
            geometry = ScreenGeometry.from_corners(np.float32(entry.corners))
        return geometry, {"origin": "given", "mode": "corners", "corners": geometry.resolve_corners().tolist()}
    if broadcast_profile is not None and broadcast_profile.mode in ("full", "crop", "overlay"):
        return broadcast_profile.geometry(), {
            "origin": "broadcast_profile",
            "mode": broadcast_profile.mode,
            "box": list(broadcast_profile.crop) if broadcast_profile.crop is not None else None,
            "scale": broadcast_profile.scale,
            "confidence": broadcast_profile.confidence,
            "exclude_zones": len(broadcast_profile.exclude_zones),
        }
    found = localize_video(video, samples=config.localize_samples)
    if not found.frames_sampled:
        raise ValueError("no frame could be decoded")
    return found.geometry, {
        "origin": "localize_video",
        "mode": found.mode,
        "crop_box": found.crop_box,
        "box": found.meta.get("box"),
        "scale": found.scale,
        "confidence": found.confidence,
        "frames_sampled": found.frames_sampled,
        "frames_agreed": found.frames_agreed,
        "why": found.why,
        "candidates": found.meta.get("candidates", []),
        "model_version": found.model_version,
    }


def _ledge_observation(event: LedgeDepartureEvent, frame: int, geometry_id: str) -> Observation:
    """Wrap one causally decided ledge departure as a streaming `Observation` row."""
    return Observation(
        frame=frame,
        t=round(event.decided_t, 3),
        seen_since=round(event.t_grab, 3),
        screen_side=event.screen_side,
        field="ledge_departure",
        value=event.to_dict(),
        confidence=event.confidence,
        status="unknown" if event.observed_option == "unknown" else "ok",
        why=str(event.meta.get("why") or event.observed_option),
        model_version=event.model_version,
        decided_t=round(event.decided_t, 3),
        source_id=event.source_id,
        geometry_id=geometry_id,
        meta={"t_grab": event.t_grab, "t_depart": event.t_depart, "ledge_side": event.ledge_side},
    )


def _extract(
    video: pathlib.Path, out: pathlib.Path, entry: VodEntry, geometry: ScreenGeometry, config: DatasetConfig, models: Models
) -> dict[str, Any]:
    """Decode once, write all row files to `out`, and return the matching metadata."""
    stats = FrameStats()
    detector = StockLossDetector()
    segmenter = GameSegmenter(gap_s=config.gap_s, min_game_s=config.min_game_s, source_id=entry.vod_id)
    ledge_detector = LedgeDepartureDetector() if models.m3 is not None else None
    events: list[StockLossEvent] = []
    ledge_events: list[LedgeDepartureEvent] = []
    versions: dict[str, str] = {}
    count = 0
    last_frame = 0
    frames = iter_sampled_frames(video, config.target_fps, stats)
    rows = observe_all(frames, geometry, config, models, layout=entry.layout, source_id=entry.vod_id)

    def _emit_ledge(new_ledge: list[LedgeDepartureEvent], fh: io.TextIOBase) -> None:
        nonlocal count
        for le in new_ledge:
            ledge_events.append(le)
            lobs = _ledge_observation(le, last_frame, geometry.mode)
            fh.write(json.dumps(lobs.to_dict()) + "\n")
            versions[lobs.field] = lobs.model_version
            count += 1

    # No file name or time in the gzip header: equal rows give equal files.
    with (
        open(out / "observations.jsonl.gz", "wb") as raw,
        gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as packed,
        io.TextIOWrapper(packed, encoding="utf-8") as text,
    ):
        for obs in rows:
            last_frame = obs.frame
            text.write(json.dumps(obs.to_dict()) + "\n")
            new_events = detector.push(obs)
            events += new_events
            segmenter.push(obs)
            versions[obs.field] = obs.model_version
            count += 1
            if ledge_detector is not None:
                if obs.field in ("stage_ledges", "fighter_pos", "damage_pct"):
                    _emit_ledge(ledge_detector.push(obs), text)
                for ev in new_events:
                    _emit_ledge(ledge_detector.push(ev), text)
        flushed_events = detector.flush()
        events += flushed_events
        if ledge_detector is not None:
            for ev in flushed_events:
                _emit_ledge(ledge_detector.push(ev), text)
            _emit_ledge(ledge_detector.flush(), text)
    events.sort(key=lambda e: (e.t, e.screen_side))
    for event in events:
        segmenter.push_event(event)
    games = segmenter.finish()
    write_jsonl(out / "stock_losses.jsonl", events)
    if ledge_detector is not None:
        ledge_events.sort(key=lambda e: (e.t_depart, e.screen_side))
        write_jsonl(out / "ledge_departures.jsonl", ledge_events)
    write_jsonl(out / "games.jsonl", games)
    (out / "report.md").write_text(format_set_report(entry.vod_id, games, config), encoding="utf-8")
    model_versions = {**versions, "stock_losses": detector.model_version, "games": SEGMENT_VERSION}
    if ledge_detector is not None:
        model_versions["ledge_departures"] = ledge_detector.model_version
    result: dict[str, Any] = {
        "video": {**asdict(stats), "last_t": round(stats.last_t, 3), "size_bytes": video.stat().st_size},
        "target_fps": config.target_fps,
        "observations": count,
        "model_versions": model_versions,
        "games": len(games),
        "kos": sum(g.ko_count for g in games),
        "gameplay_s": round(sum(g.duration_s for g in games), 3),
        "stock_loss_events": len(events),
        "stock_loss_candidates_rejected": dict(Counter(r["why"] for r in detector.rejected)),
        "segmentation": games.meta,
    }
    if ledge_detector is not None:
        result["ledge_departure_events"] = len(ledge_events)
    return result


def process_vod(
    entry: VodEntry,
    output_dir: str | pathlib.Path,
    config: DatasetConfig | None = None,
    *,
    models: Models | None = None,
) -> dict[str, Any]:
    """Process one VOD, replace its output directory, and return its `vod_meta`.

    A problem with this video is not raised but returned and stored as `status="failed"`;
    a HUD that cannot be found is `status="skipped_unlocalized"`. Neither leaves row files.
    """
    config = config or DatasetConfig()
    models = models if models is not None else Models.load(config)
    root = pathlib.Path(output_dir)
    final = root / "vods" / entry.vod_id
    work, old = (final.with_name(f".{entry.vod_id}.{end}") for end in ("tmp", "old"))
    for leftover in (work, old):  # from an interrupted run
        shutil.rmtree(leftover, ignore_errors=True)
    work.mkdir(parents=True)

    begin = time.monotonic()
    meta: dict[str, Any] = {
        "vod_id": entry.vod_id,
        "status": "failed",
        "error": None,
        "split": entry.split,
        "source_kind": entry.source_kind,
        "layout": entry.layout,
        "builder_version": BUILDER_VERSION,
        "settings_id": _settings_id(entry, config, models),
        "models": models.provenance,
    }
    if "m3" in models.provenance:
        meta["m3_model_sha256"] = models.provenance["m3"]["sha256"]
    if "broadcast_profile" in models.provenance:
        meta["broadcast_profile_sha256"] = models.provenance["broadcast_profile"]["sha256"]
    video: pathlib.Path | None = None
    ours = False  # downloaded here, so ours to delete
    try:
        try:
            if entry.is_url:
                downloads = pathlib.Path(config.download_dir) if config.download_dir else root / "downloads"
                # A file already waiting in a folder the user chose may be the user's own.
                ours = config.download_dir is None or not (downloads / f"{entry.vod_id}.mp4").exists()
                video = download_vod(entry.path_or_url, downloads, entry.vod_id, min_free_gb=config.min_free_gb)
            else:
                video = pathlib.Path(entry.path_or_url)
                if not video.is_file():
                    raise FileNotFoundError("the video file does not exist")
            geometry, meta["localization"] = _locate(entry, video, config, models.broadcast_profile)
            if geometry is None:
                meta["status"] = "skipped_unlocalized"
                meta["error"] = f"HUD not found: {meta['localization']['why']}"
            else:
                meta.update(_extract(video, work, entry, geometry, config, models))
                meta["status"] = "ok"
        except Exception as err:  # one bad video must not stop the others
            meta["error"] = _without_names(f"{type(err).__name__}: {err}", entry, video, config)
            shutil.rmtree(work)
            work.mkdir()
        meta["runtime_s"] = round(time.monotonic() - begin, 2)
        meta["finished_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        (work / "vod_meta.json").write_text(_json(meta), encoding="utf-8")
        if final.exists():
            os.replace(final, old)
        os.replace(work, final)
        shutil.rmtree(old, ignore_errors=True)
    finally:
        shutil.rmtree(work, ignore_errors=True)
        if ours and config.delete_video_after and video is not None:
            video.unlink(missing_ok=True)
    return meta


# ----------------------------------------------------------------------------- report


def _time(t: float) -> str:
    seconds = int(max(0.0, t))
    hours, rest = divmod(seconds, 3600)
    return f"{hours}:{rest // 60:02d}:{rest % 60:02d}" if hours else f"{rest // 60}:{rest % 60:02d}"


def _share(value: float | None) -> str:
    return "off" if value is None else f"{100 * value:.0f}%"


def _clock(value: int | None) -> str:
    return "?" if value is None else f"{value // 60}:{value % 60:02d}"


def format_set_report(vod_id: str, games: GameSegments, config: DatasetConfig | None = None) -> str:
    """Readable summary of one set. All times are positions in the video."""
    config = config or DatasetConfig()
    lines = [
        f"# Set `{vod_id}`",
        "",
        f"{len(games)} games, {sum(g.ko_count for g in games)} stock losses, "
        f"{_time(sum(g.duration_s for g in games))} of gameplay. \"Side\" is the player who lost the stock.",
    ]
    if games:
        lines += [
            "",
            "| Game | Video time | Length | Match clock | Stocks lost (left / right) | Ended by |",
            "|---|---|---|---|---|---|",
        ]
        lines += [
            f"| {g.game_index} | {_time(g.start_t)} to {_time(g.end_t)} | {_time(g.duration_s)} "
            f"| {_clock(g.timer_start_s)} to {_clock(g.timer_end_s)} "
            f"| {len(g.ko_events_left)} / {len(g.ko_events_right)} | {g.end_reason} |"
            for g in games
        ]
    for g in games:
        lines += [
            "",
            f"## Game {g.game_index}",
            "",
            f"Answered rows: timer {_share(g.timer_coverage)}, "
            f"damage {_share(g.damage_coverage_left)} / {_share(g.damage_coverage_right)}, "
            f"stocks {_share(g.stocks_coverage_left)} / {_share(g.stocks_coverage_right)}.",
            "",
        ]
        if g.meta.get("clock_continues_previous"):
            lines += ["The clock carries on from the game before, so this may be the same game after a cutaway.", ""]
        if not g.ko_count:
            lines.append("No stock losses detected.")
            continue
        rows = json.loads(format_stock_loss_report(g.ko_events, config.clip_pre_s, config.clip_post_s, fmt="json"))
        lines += ["| # | Side | Stocks | KO time | Clip | Strength | Evidence |", "|---|---|---|---|---|---|---|"]
        lines += [
            f"| {r['number']} | {r['screen_side']} | {r['stocks']} | {r['time']} | {r['clip_text']} "
            f"| {r['strength']} | {', '.join(r['evidence'])} |"
            for r in rows
        ]
    left_out = [
        f"- {_time(d['start_t'])} to {_time(d['end_t'])}: {d['duration_s']:.1f} s of gameplay, "
        f"{d['ko_count']} stock losses, {d['why']}"
        for d in games.meta.get("discarded", [])
    ]
    left_out += [
        f"- {_time(e['t'])}: stock loss on the {e['screen_side']} outside every game"
        for e in games.meta.get("unassigned_kos", [])
    ]
    if left_out:
        lines += ["", "## Left out", "", *left_out]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------- dataset


def _read_meta(directory: pathlib.Path) -> dict[str, Any] | None:
    try:
        meta = json.loads((directory / "vod_meta.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return meta if isinstance(meta, dict) and meta.get("status") in STATUSES else None


def _summarize(root: pathlib.Path, entries: list[VodEntry], settings: dict[str, str], run: dict) -> dict[str, Any]:
    """Totals over every VOD ever attempted here, including those not in `entries`."""
    metas = {d.name: _read_meta(d) for d in sorted((root / "vods").iterdir()) if not d.name.startswith(".")}
    splits = {e.vod_id: e.split for e in entries}
    vods = []
    for vod_id in [*splits, *(v for v in metas if v not in splits)]:
        meta = metas.get(vod_id) or {}
        vods.append(
            {
                "vod_id": vod_id,
                "status": meta.get("status", "pending"),
                "split": splits.get(vod_id, meta.get("split", "unassigned")),
                "source_kind": meta.get("source_kind"),
                "games": meta.get("games", 0),
                "kos": meta.get("kos", 0),
                "gameplay_s": meta.get("gameplay_s", 0.0),
                "error": meta.get("error"),
            }
        )
    status = Counter(v["status"] for v in vods)
    done = [v for v in vods if v["status"] == "ok"]
    return {
        "builder_version": BUILDER_VERSION,
        "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "total_vods": len(vods),
        "succeeded": status["ok"],
        "failed": status["failed"],
        "skipped_unlocalized": status["skipped_unlocalized"],
        "pending": status["pending"],
        "total_games": sum(v["games"] for v in done),
        "total_kos": sum(v["kos"] for v in done),
        "total_gameplay_hours": round(sum(v["gameplay_s"] for v in done) / 3600, 4),
        "vods_per_split": dict(Counter(v["split"] for v in vods)),
        "succeeded_without_games": [v["vod_id"] for v in done if not v["games"]],
        # Kept from an earlier run with other models or settings; overwrite to redo them.
        "outdated_settings": [
            v["vod_id"]
            for v in done
            if v["vod_id"] in settings and metas[v["vod_id"]].get("settings_id") != settings[v["vod_id"]]  # type: ignore[union-attr]
        ],
        "errors": [
            {"vod_id": v["vod_id"], "status": v["status"], "error": v["error"]}
            for v in vods
            if v["status"] in ("failed", "skipped_unlocalized")
        ],
        "last_run": run,
        "vods": vods,
    }


def build_dataset(
    vods: str | pathlib.Path | Iterable[VodEntry],
    output_dir: str | pathlib.Path,
    config: DatasetConfig | None = None,
    *,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Process every VOD that has no `ok` result yet; returns the dataset manifest.

    `vods` is a manifest file or a list of entries. `manifest.json` is updated after every
    VOD, so an interrupted run can simply be started again. Failed and unlocalized VODs are
    tried again. With `overwrite` everything is redone, and replaces what was there.
    """
    entries = load_vod_manifest(vods) if isinstance(vods, (str, pathlib.Path)) else list(vods)
    repeated = [k for k, n in Counter(e.vod_id for e in entries).items() if n > 1]
    if repeated:
        raise ValueError(f"vod_id used more than once: {repeated}")
    config = config or DatasetConfig()
    models = Models.load(config)
    root = pathlib.Path(output_dir)
    (root / "vods").mkdir(parents=True, exist_ok=True)
    settings = {e.vod_id: _settings_id(e, config, models) for e in entries}
    run: dict[str, list[str]] = {"processed": [], "already_done": []}

    def save() -> dict[str, Any]:
        manifest = _summarize(root, entries, settings, run)
        _write_text(root / "manifest.json", _json(manifest))
        return manifest

    manifest = save()
    for entry in entries:
        meta = _read_meta(root / "vods" / entry.vod_id)
        if meta and meta["status"] == "ok" and not overwrite:
            run["already_done"].append(entry.vod_id)
            continue
        process_vod(entry, root, config, models=models)
        run["processed"].append(entry.vod_id)
        manifest = save()
    return save() if run["already_done"] else manifest


def read_observations(path: str | pathlib.Path) -> Iterator[Observation]:
    """Stream the rows of an `observations.jsonl.gz` file."""
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            yield Observation.from_dict(json.loads(line))
