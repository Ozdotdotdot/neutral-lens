"""Training pictures for a learned M3 detector, labelled by M3 v2 where it is surest.

    python -m smash_vl.m3.pseudo_label --manifest vods.json --dataset data/tournament_dataset_v1/out \\
        --out data/m3_train

A picture is kept only when the name tags of both fighters are read clearly, the stage is locked,
and all of that held for a few pictures before and after. Bodies followed without a tag are never
used. Most pictures fail this, and that is the point: a missing picture costs little, a wrong
label is learned.

Those pictures are nearly all from a wide camera with tags, which is not where M3 v2 fails. So
each one also gives a `close_zoom` copy: the tags are painted over and the picture is enlarged.
The labels stay, so the detector has to find the body and the edge of the stage.

    <out>/dataset.yaml                  for YOLO; `test` is the close-zoom copy of `val`
    <out>/images/{train,val,val_zoom}/  <vod_id>__t<milliseconds>[__z<copy>].jpg
    <out>/labels/{train,val,val_zoom}/  one .txt per picture
    <out>/coco/{train,val,val_zoom}.json the same labels for tools that read COCO
    <out>/export.json                   settings, split and counts of every video

Whole videos go to one split and stay there in later runs. The output holds footage, so a folder
that Git would track is refused. Videos are named by `vod_id` only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import re
import subprocess
from collections import Counter, deque
from dataclasses import asdict, dataclass, replace
from typing import Any, Iterable, Iterator, Mapping, Sequence

import cv2
import numpy as np

from smash_vl.dataset.builder import iter_sampled_frames, load_vod_manifest
from smash_vl.geometry import ScreenGeometry, parse_crop
from smash_vl.m3.eval_m3 import fighter_truth, stage_truth
from smash_vl.readers.localize import localize_video
from smash_vl.readers.tracking import (
    FIGHTER_VERSION,
    HUD_BOXES,
    SCREEN,
    SIDES,
    STAGE_VERSION,
    detect_tags,
    observe_tracking,
)
from smash_vl.schema import Observation

cv2.setNumThreads(1)

CLASSES = ("p1_fighter", "p2_fighter", "left_ledge", "right_ledge")
MERGED_CLASSES = ("fighter", "left_ledge", "right_ledge")
SPLITS = ("train", "val")
FOLDERS = ("train", "val", "val_zoom")
FIGHTER_NAME = {"left": "p1_fighter", "right": "p2_fighter"}
# In stage widths, so the same at every zoom. The fighter box is the one M3 v2 follows bodies with.
FIGHTER_BOX = (40 / 320, 46 / 320)
LEDGE_BOX = 0.10
# Name plate and triangle around the tip, in canonical pixels: the game draws them at a fixed size.
TAG_REACH = (66, 46, 2)  # to each side, up, down
BOTTOM_HUD = HUD_BOXES[:3]
# Object keypoint similarity falls to 0.6 at about 15 px, for a fighter on a stage 800 px wide.
POINT_SIGMA = 0.07
_VOD_ID = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9._-]{0,127}")
_NAME = re.compile(r"(?P<vod>.+)__t(?P<ms>\d{9})(?:__z(?P<copy>\d+))?")

Box = tuple[float, float, float, float]  # x0, y0, x1, y1
Point = tuple[float, float]


@dataclass(frozen=True, slots=True)
class Label:
    """One object: its box, and the exact point that M3 reports.

    For a fighter the point is the tip of the name-tag triangle, or where it would be: just above
    the head. For a ledge it is the corner of the deck. `None` when it is outside the picture.
    """

    name: str
    box: Box
    point: Point | None


@dataclass(frozen=True, slots=True)
class ConsensusRules:
    """What makes a picture safe to learn from.

    With one ledge in view the other must lie clearly outside the picture. It then needs no
    label, and nothing in the picture is left unlabelled.
    """

    min_label: float = 0.6  # evidence for letters above the triangle
    min_tag_confidence: float = 0.75
    min_stage_confidence: float = 0.85  # both ledges in view
    min_one_ledge_confidence: float = 0.6  # M3 v2 gives at most 0.8 to such a stage
    min_visible_ledges: int = 1
    max_extrapolated_s: float = 2.0
    outside_px: float = 10.0
    hold: int = 1  # pictures of consensus needed before and after; the tracker itself confirms over 3
    min_inside: float = 0.6  # share of each fighter box in the picture and clear of the HUD
    still_s: float = 1.5  # a "tag" fixed to the stage this long is scenery (or somebody idle)
    still: float = 0.008  # in stage widths
    min_gap_s: float = 0.5

    def __post_init__(self) -> None:
        if self.min_visible_ledges not in (1, 2) or self.hold < 0:
            raise ValueError("min_visible_ledges must be 1 or 2, and hold at least 0")


@dataclass(frozen=True, slots=True)
class ZoomConfig:
    """Close-zoom copies. `zoom=(1, 1)` only hides the tags."""

    copies: int = 1
    zoom: tuple[float, float] = (1.2, 1.8)
    decoys: tuple[int, int] = (1, 4)  # painted patches where no tag was
    keep_hud: bool = True

    def __post_init__(self) -> None:
        if self.copies < 0 or not 1.0 <= self.zoom[0] <= self.zoom[1]:
            raise ValueError("copies must not be negative, and zoom must be a range from 1 up")


@dataclass(slots=True)
class LabelledPicture:
    t: float
    frame: int
    picture: np.ndarray  # canonical 1280x720
    labels: list[Label]


@dataclass(frozen=True, slots=True)
class VodSource:
    """One set. `windows` are the stretches with gameplay, in seconds; `None` takes all of it."""

    vod_id: str
    path: str | pathlib.Path
    geometry: ScreenGeometry
    windows: tuple[tuple[float, float], ...] | None = None
    split: str | None = None

    def __post_init__(self) -> None:
        if not _VOD_ID.fullmatch(self.vod_id):
            raise ValueError(f"vod_id must be letters, digits, '.', '_' or '-', got {self.vod_id!r}")
        if self.split is not None and self.split not in SPLITS:
            raise ValueError(f"{self.vod_id}: split must be one of {SPLITS}, got {self.split!r}")


# ------------------------------------------------------------------------- consensus


def _overlap(a: Box, b: Box) -> float:
    """Share of `a` that lies inside `b`."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    area = (a[2] - a[0]) * (a[3] - a[1])
    return max(0.0, w) * max(0.0, h) / area if area > 0 else 0.0


def _inside(p: Point) -> bool:
    return 0 <= p[0] < SCREEN[0] and 0 <= p[1] < SCREEN[1]


def _corners(box: Sequence[float]) -> Box:
    x, y, w, h = box
    return x, y, x + w, y + h


def fighter_label(side: str, tip: Point, width: float) -> Label:
    w, h = width * FIGHTER_BOX[0], width * FIGHTER_BOX[1]
    return Label(FIGHTER_NAME[side], (tip[0] - w / 2, tip[1], tip[0] + w / 2, tip[1] + h), tip)


def ledge_label(side: str, corner: Point, width: float) -> Label:
    r = width * LEDGE_BOX / 2
    return Label(f"{side}_ledge", (corner[0] - r, corner[1] - r, corner[0] + r, corner[1] + r), corner)


def judge(
    stage: Observation, fighters: Mapping[str, Observation], rules: ConsensusRules = ConsensusRules()
) -> tuple[list[Label] | None, str]:
    """Labels of one picture, or `None` and the first reason against it."""
    value = stage.value
    if value is None or stage.status != "ok":
        return None, "stage unknown"
    visible = value["visible"]
    seen = sum(visible.values())
    if seen < rules.min_visible_ledges:
        return None, "too few ledges in view"
    if stage.confidence < (rules.min_stage_confidence if seen == 2 else rules.min_one_ledge_confidence):
        return None, "stage not sure"
    if seen < 2 and stage.meta["extrapolated_s"] > rules.max_extrapolated_s:
        return None, "hidden ledge too long unseen"
    corners = {side: tuple(value[f"{side}_ledge"]) for side in SIDES}
    left_out = corners["left"][0] < -rules.outside_px
    right_out = corners["right"][0] > SCREEN[0] + rules.outside_px
    if not (visible["left"] or left_out) or not (visible["right"] or right_out):
        return None, "ledge covered inside the picture"
    width = value["stage_width_px"]
    labels = []
    for side in SIDES:
        row = fighters[side]
        if row.value is None:
            return None, "fighter not seen"
        if row.meta.get("source") == "body_track" or row.status != "ok":
            return None, "body without tag"
        if row.value["offscreen"] or row.meta.get("kind") != "tag":
            return None, "fighter off screen"
        if row.meta["label"] < rules.min_label or row.confidence < rules.min_tag_confidence:
            return None, "tag not sure"
        label = fighter_label(side, (row.value["x"], row.value["y"]), width)
        if _shown(label.box, True) < rules.min_inside:
            return None, "fighter cut off or behind the HUD"
        labels.append(label)
    return labels + [ledge_label(side, corners[side], width) for side in SIDES if visible[side]], "ok"


def _windows(
    frames: Iterator[tuple[int, float, np.ndarray]], windows: Sequence[tuple[float, float]] | None
) -> Iterator[Iterator[tuple[int, float, np.ndarray]]]:
    """The frames of each stretch in turn, from one decoding pass."""
    if windows is None:
        yield frames
        return
    end_before = -math.inf
    for start, end in sorted(windows):
        if start < end_before:
            raise ValueError("windows overlap")
        end_before = end

        def stretch(start: float = start, end: float = end) -> Iterator[tuple[int, float, np.ndarray]]:
            for item in frames:
                if item[1] >= end:
                    return
                if item[1] >= start:
                    yield item

        yield stretch()


def consensus_pictures(
    frames: Iterable[tuple[int, float, np.ndarray]],
    geometry: ScreenGeometry,
    rules: ConsensusRules = ConsensusRules(),
    *,
    windows: Sequence[tuple[float, float]] | None = None,
    counts: Counter[str] | None = None,
) -> Iterator[LabelledPicture]:
    """Pictures on which M3 v2 is sure of everything, at least `min_gap_s` apart.

    Reads ahead by `hold` pictures, so unlike the tracker this is not causal. `counts` collects
    why pictures were left out.
    """
    counts = counts if counts is not None else Counter()
    screen = {"screen": list(SCREEN), "roi": [0, 0, *SCREEN], "scale": 1}
    kept_t = -math.inf
    for stretch in _windows(iter(frames), windows):
        now: list[Any] = [None]

        def tapped(stretch: Iterator[Any] = stretch, now: list[Any] = now) -> Iterator[Any]:
            for item in stretch:
                now[0] = item
                yield item

        rows = observe_tracking(tapped(), geometry)
        trail: dict[str, deque[tuple[float, float, float]]] = {side: deque() for side in SIDES}
        run = 0
        waiting: tuple[int, LabelledPicture] | None = None
        # The tracker reads one frame, then gives its three rows: `now` is always their picture.
        for stage, left, right in zip(rows, rows, rows):
            if stage.meta["duplicate_frame"]:
                continue
            fighters = {"left": left, "right": right}
            labels, why = judge(stage, fighters, rules)
            still = [_stands_still(trail[side], fighters[side], rules) for side in SIDES]
            if labels is not None and any(still):
                labels, why = None, "tag fixed to the stage"
            counts[why] += 1
            if labels is None:
                run, waiting = 0, None
                continue
            run += 1
            if waiting is not None and run - waiting[0] >= rules.hold:
                kept_t = waiting[1].t
                yield waiting[1]
                waiting = None
            if waiting is None and run > rules.hold and stage.t - kept_t >= rules.min_gap_s:
                frame, _, image = now[0]
                matrix = geometry.roi_matrix(screen, image.shape)
                plain = geometry.mode == "full" and image.shape[:2] == SCREEN[::-1]
                picture = image.copy() if plain else cv2.warpPerspective(
                    image, matrix, SCREEN, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
                )  # fmt: skip
                waiting = (run, LabelledPicture(stage.t, frame, picture, labels))
                if rules.hold == 0:
                    kept_t = stage.t
                    yield waiting[1]
                    waiting = None


def _stands_still(trail: deque[tuple[float, float, float]], row: Observation, rules: ConsensusRules) -> bool:
    if row.value is None or row.value["stage_rel_x"] is None:
        return False
    trail.append((row.t, 0.5 * row.value["stage_rel_x"], row.value["stage_rel_y"]))
    while len(trail) > 1 and trail[1][0] <= row.t - rules.still_s:
        trail.popleft()
    if row.t - trail[0][0] < rules.still_s:
        return False
    spread = np.ptp(np.array(trail)[:, 1:], axis=0)
    return bool(spread.max() < rules.still)


# ---------------------------------------------------------------------- augmentation


def _paint_over(picture: np.ndarray, box: Box, rng: np.random.Generator) -> None:
    """Hide a rectangle in place, in one of four ways, so that no single kind of patch is a cue."""
    x0, y0 = max(0, round(box[0])), max(0, round(box[1]))
    x1, y1 = min(picture.shape[1], round(box[2])), min(picture.shape[0], round(box[3]))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return
    h, w = y1 - y0, x1 - x0
    way = rng.integers(4)
    spot = picture[y0:y1, x0:x1]
    if way == 0:  # filled in from the border
        m = 12
        ay, ax = max(0, y0 - m), max(0, x0 - m)
        around = picture[ay : y1 + m, ax : x1 + m]
        mask = np.zeros(around.shape[:2], np.uint8)
        mask[y0 - ay : y1 - ay, x0 - ax : x1 - ax] = 255
        around[:] = cv2.inpaint(around, mask, 5, cv2.INPAINT_TELEA)
    elif way == 1:  # scenery from beside it
        shift = w if x1 + w <= picture.shape[1] else -w
        if x0 + shift < 0:
            shift = 0
        spot[:] = cv2.GaussianBlur(picture[y0:y1, x0 + shift : x1 + shift], (0, 0), 6 if shift == 0 else 0.8)
    elif way == 2:  # blurred until no letter or triangle is left
        small = cv2.resize(spot, (max(1, w // 32), max(1, h // 24)), interpolation=cv2.INTER_AREA)
        spot[:] = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        colour = spot.reshape(-1, 3).mean(axis=0)
        spot[:] = np.clip(colour + rng.normal(0, 12, spot.shape), 0, 255).astype(np.uint8)


def tag_box(tip: Point) -> Box:
    side, up, down = TAG_REACH
    return tip[0] - side, tip[1] - up, tip[0] + side, tip[1] + down


def mask_tags(
    picture: np.ndarray, labels: Sequence[Label], rng: np.random.Generator, *, decoys: int = 0
) -> np.ndarray | None:
    """A copy without name tags, or `None` when hiding one would hide the other fighter too.

    A painted patch could itself come to mean "a fighter is below". Decoys, patches of the same
    kinds and size at places without a tag, take that meaning away.
    """
    out = picture.copy()
    fighters = [x for x in labels if x.name.endswith("fighter") and x.point is not None]
    boxes = [tag_box(f.point) for f in fighters]
    for f in fighters:
        if any(_overlap(f.box, b) > 0.35 for b, owner in zip(boxes, fighters) if owner is not f):
            return None
    for _ in range(decoys):
        for _ in range(20):
            box = tag_box((rng.uniform(0, SCREEN[0]), rng.uniform(100, SCREEN[1])))
            if all(_overlap(x.box, box) < 0.1 for x in labels) and all(_overlap(b, box) == 0 for b in boxes):
                _paint_over(out, box, rng)
                break
    for box in boxes:
        _paint_over(out, box, rng)
    # A patch copied from beside one tag may hold the other: leave such a picture out.
    for d in detect_tags(out):
        if d.label >= 0.35 and any(b[0] <= d.x <= b[2] and b[1] <= d.y <= b[3] + 1 for b in boxes):
            return None
    return out


def close_zoom(
    picture: np.ndarray, labels: Sequence[Label], rng: np.random.Generator, config: ZoomConfig = ZoomConfig()
) -> tuple[np.ndarray, list[Label]] | None:
    """The picture as it might look close up, without tags, and its labels. `None` if no crop fits.

    Labels follow the crop. What leaves the picture loses its label, and crops that would leave
    a fighter half visible are avoided, since neither answer would be right for it. The HUD keeps
    its place and size, as in the game.
    """
    if config.keep_hud and any(_overlap(x.box, _corners(h)) > 0.2 for x in labels for h in BOTTOM_HUD):
        return None  # Pasting the HUD back would paste a piece of the fighter with it.
    masked = mask_tags(picture, labels, rng, decoys=int(rng.integers(config.decoys[0], config.decoys[1] + 1)))
    if masked is None:
        return None
    width, height = SCREEN
    for attempt in range(40):
        zoom = float(rng.uniform(*config.zoom))
        # Cut above the old HUD where possible, or it would show twice: enlarged, and at its place.
        lowest = min(height, max(BOTTOM_HUD[0][1], height / zoom)) if config.keep_hud else height
        x0, y0 = rng.uniform(0, width - width / zoom), rng.uniform(0, max(0.0, lowest - height / zoom))
        moved = [_zoomed(x, x0, y0, zoom) for x in labels]
        shares = [_shown(x.box, config.keep_hud) for x in moved if x.name.endswith("fighter")]
        # The camera comes close when the fighters are, so a crop with both is the usual case.
        need = len(shares) if attempt < 25 else 1
        if any(0.1 < s < 0.6 for s in shares) or sum(s >= 0.6 for s in shares) < need:
            continue
        kept = [c for c in (_cropped(x, config.keep_hud) for x in moved) if c is not None]
        matrix = np.float32([[zoom, 0, -zoom * x0], [0, zoom, -zoom * y0]])
        view = cv2.warpAffine(masked, matrix, SCREEN, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        if config.keep_hud and zoom > 1.0:
            for bx, by, bw, bh in BOTTOM_HUD:
                view[by : by + bh, bx : bx + bw] = picture[by : by + bh, bx : bx + bw]
        return view, kept
    return None


def _zoomed(x: Label, x0: float, y0: float, zoom: float) -> Label:
    a, b, c, d = x.box
    box = ((a - x0) * zoom, (b - y0) * zoom, (c - x0) * zoom, (d - y0) * zoom)
    return Label(x.name, box, None if x.point is None else ((x.point[0] - x0) * zoom, (x.point[1] - y0) * zoom))


def _shown(box: Box, hud: bool) -> float:
    share = _overlap(box, (0, 0, *SCREEN))
    return share - sum(_overlap(box, _corners(h)) for h in BOTTOM_HUD) if hud else share


def _cropped(x: Label, hud: bool) -> Label | None:
    """What is left of a label inside the picture. A ledge counts only while its corner shows."""
    point = x.point
    if point is not None:
        dot = (*point, point[0] + 1, point[1] + 1)
        if not _inside(point) or (hud and any(_overlap(dot, _corners(h)) for h in BOTTOM_HUD)):
            point = None
    if (point is None and x.name.endswith("ledge")) or _shown(x.box, hud) <= 0.1:
        return None
    a, b, c, d = x.box
    return Label(x.name, (max(a, 0.0), max(b, 0.0), min(c, float(SCREEN[0])), min(d, float(SCREEN[1]))), point)


# ---------------------------------------------------------------------------- labels


def yolo_lines(labels: Sequence[Label], classes: Sequence[str] = CLASSES, *, pose: bool = True) -> list[str]:
    """`class cx cy w h [px py v]`, in shares of the picture. `v` is 2 when the point is visible."""
    width, height = SCREEN
    lines = []
    for x in labels:
        a, b, c, d = np.clip(x.box, 0, (width, height, width, height))
        numbers = [(a + c) / 2 / width, (b + d) / 2 / height, (c - a) / width, (d - b) / height]
        if pose:
            seen = x.point is not None and _inside(x.point)
            numbers += [x.point[0] / width, x.point[1] / height] if seen else [0.0, 0.0]
        name = "fighter" if "fighter" in classes and x.name.endswith("fighter") else x.name
        text = f"{classes.index(name)} " + " ".join(f"{v:.6f}" for v in numbers)
        lines.append(text + (f" {2 if seen else 0}" if pose else ""))
    return lines


def read_gold_labels(labels_dir: str | pathlib.Path) -> list[Observation]:
    """Truth rows for `eval_m3` from YOLO-pose files with the four `CLASSES`.

    **Only for pictures that a person has checked.** Labels as exported are M3 v2's own answers,
    and scoring with them would show M3 v2 to be perfect. File names must end in the time:
    `<vod_id>__t<milliseconds>.txt`. An object without a line is not in the picture.
    """
    rows = []
    for path in sorted(pathlib.Path(labels_dir).glob("*.txt")):
        name = _NAME.fullmatch(path.stem)
        if name is None or name["copy"]:
            raise ValueError(f"not a picture at a known time: {path.name}")
        points: dict[str, Point] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) != 8:
                raise ValueError(f"{path.name}: need YOLO-pose lines with one point")
            kind = CLASSES[int(parts[0])]
            if kind in points:
                raise ValueError(f"{path.name}: two objects of class {kind}")
            if float(parts[7]) > 0:
                points[kind] = (float(parts[5]) * SCREEN[0], float(parts[6]) * SCREEN[1])
        t, vod = int(name["ms"]) / 1000.0, name["vod"]
        rows.append(stage_truth(t, points.get("left_ledge"), points.get("right_ledge"), source_id=vod))
        rows += [fighter_truth(t, side, points.get(FIGHTER_NAME[side]), source_id=vod) for side in SIDES]
    return rows


# ---------------------------------------------------------------------------- export


def assign_splits(
    vod_ids: Iterable[str],
    *,
    val_fraction: float = 0.2,
    fixed: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """One split per video. `fixed` ones keep theirs, so a video never changes sides later.

    New videos are taken in the order of their hash, which no property of the video affects.
    """
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must lie between 0 and 1")
    out = dict(fixed or {})
    if bad := set(out.values()) - set(SPLITS):
        raise ValueError(f"unknown splits {sorted(bad)}")
    new = sorted(set(vod_ids) - set(out), key=lambda v: hashlib.sha256(v.encode()).hexdigest())
    total = len(out) + len(new)
    want = max(1, round(val_fraction * total)) if total > 1 else 0
    missing = max(0, want - sum(s == "val" for s in out.values()))
    for k, vod in enumerate(new):
        out[vod] = "val" if k < missing else "train"
    return out


def check_splits(out_dir: str | pathlib.Path) -> dict[str, set[str]]:
    """Videos per split, read from the files themselves. Raises if one is in both, or a label is missing."""
    root = pathlib.Path(out_dir)
    found: dict[str, set[str]] = {split: set() for split in SPLITS}
    for folder in FOLDERS:
        pictures = {p.stem for p in (root / "images" / folder).glob("*.jpg")}
        texts = {p.stem for p in (root / "labels" / folder).glob("*.txt")}
        if pictures != texts:
            raise ValueError(f"{folder}: pictures and labels do not match: {sorted(pictures ^ texts)[:5]}")
        for stem in pictures:
            name = _NAME.fullmatch(stem)
            if name is None:
                raise ValueError(f"{folder}: unexpected file {stem}")
            found[folder.removesuffix("_zoom")].add(name["vod"])
    if shared := found["train"] & found["val"]:
        raise ValueError(f"videos in both splits: {sorted(shared)}")
    return found


def check_ignored(out_dir: str | pathlib.Path) -> None:
    """Raise if Git would track what is written there."""
    root = pathlib.Path(out_dir).resolve()
    base = next(p for p in (root, *root.parents) if p.is_dir())
    try:
        # The YAML is asked for, because most ignore rules here name picture types only.
        done = subprocess.run(
            ["git", "-C", str(base), "check-ignore", "-q", str(root / "dataset.yaml")], capture_output=True, check=False
        )
    except FileNotFoundError:
        return
    if done.returncode == 1:
        raise ValueError(f"{out_dir} is tracked by Git, and the export holds footage: use a folder under data/")


def _write(path: pathlib.Path, text: str) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def _files_of(root: pathlib.Path, vod_id: str) -> list[pathlib.Path]:
    out = []
    for path in [*root.glob("images/*/*.jpg"), *root.glob("labels/*/*.txt")]:
        name = _NAME.fullmatch(path.stem)
        if name and name["vod"] == vod_id:
            out.append(path)
    return out


def _dataset_yaml(classes: Sequence[str], pose: bool) -> str:
    lines = [
        "# Written by smash_vl.m3.pseudo_label. Paths are relative to this file.",
        "# Train with fliplr=0: a mirrored left ledge is a right ledge, and YOLO does not rename it.",
        "train: images/train",
        "val: images/val",
        "test: images/val_zoom  # close-zoom copies of val, not a held-out test",
        "names:",
        *(f"  {k}: {name}" for k, name in enumerate(classes)),
    ]
    if pose:
        lines += [
            "kpt_shape: [1, 3]",
            "flip_idx: [0]",
            "# Without this YOLO uses 1.0 for a single point, and an error of 15 px costs next to nothing.",
            f"kpt_oks_sigmas: [{POINT_SIGMA}]",
        ]
    return "\n".join(lines) + "\n"


def write_coco(out_dir: str | pathlib.Path, classes: Sequence[str]) -> None:
    """COCO files with boxes and, for pose labels, one keypoint, made from the YOLO files."""
    root = pathlib.Path(out_dir)
    (root / "coco").mkdir(exist_ok=True)
    width, height = SCREEN
    categories = [
        {"id": k + 1, "name": name, "supercategory": "smash", "keypoints": ["anchor"], "skeleton": []}
        for k, name in enumerate(classes)
    ]
    for folder in FOLDERS:
        images, notes = [], []
        for number, path in enumerate(sorted((root / "labels" / folder).glob("*.txt")), 1):
            images.append({"id": number, "file_name": f"{path.stem}.jpg", "width": width, "height": height})
            for line in path.read_text(encoding="utf-8").splitlines():
                kind, cx, cy, w, h, *rest = (float(v) for v in line.split())
                bw, bh = w * width, h * height
                box = [round(v, 2) for v in (cx * width - bw / 2, cy * height - bh / 2, bw, bh)]
                note = {"id": len(notes) + 1, "image_id": number, "category_id": int(kind) + 1, "bbox": box}
                note |= {"area": round(bw * bh, 2), "iscrowd": 0}
                if rest:
                    note["keypoints"] = [round(rest[0] * width, 2), round(rest[1] * height, 2), int(rest[2])]
                    note["num_keypoints"] = int(rest[2] > 0)
                notes.append(note)
        _write(
            root / "coco" / f"{folder}.json",
            json.dumps({"images": images, "annotations": notes, "categories": categories}),
        )


def export_training_set(
    sources: Sequence[VodSource],
    out_dir: str | pathlib.Path,
    *,
    rules: ConsensusRules = ConsensusRules(),
    zoom: ZoomConfig | None = ZoomConfig(),
    merge_fighters: bool = False,
    pose: bool = True,
    val_fraction: float = 0.2,
    target_fps: float | None = 30.0,
    max_per_vod: int | None = 400,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Export every source, then write the dataset files. Returns the content of `export.json`.

    Finished videos are skipped unless `overwrite`, so an interrupted run can be repeated.
    `merge_fighters` writes one class `fighter`: with its tag hidden, P1 cannot be told from P2 by
    looks alone (docs/M3-LEARNED-PIPELINE.md). `max_per_vod` spreads over the whole video: it
    thins evenly afterwards instead of stopping early. Use one process per folder.
    """
    root = pathlib.Path(out_dir)
    check_ignored(root)
    ids = [s.vod_id for s in sources]
    if len(set(ids)) != len(ids):
        raise ValueError("a vod_id is listed twice")
    classes = MERGED_CLASSES if merge_fighters else CLASSES
    settings = {
        "classes": list(classes),
        "pose": pose,
        "rules": asdict(rules),
        "zoom": asdict(zoom) if zoom else None,
        "target_fps": target_fps,
        "max_per_vod": max_per_vod,
        "labelled_by": [STAGE_VERSION, FIGHTER_VERSION],
    }
    settings = json.loads(json.dumps(settings))
    state_path = root / "export.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file() else None
    if state is not None and state["settings"] != settings:
        raise ValueError(f"{out_dir} was made with other settings: use a new folder")
    state = state or {"settings": settings, "vods": {}}
    fixed = {vod: info["split"] for vod, info in state["vods"].items()}
    for s in sources:
        if s.split is not None and fixed.setdefault(s.vod_id, s.split) != s.split:
            raise ValueError(f"{s.vod_id} is already in {fixed[s.vod_id]!r} and cannot move to {s.split!r}")
    splits = assign_splits(ids, val_fraction=val_fraction, fixed=fixed)
    for kind in ("images", "labels"):
        for folder in FOLDERS:
            (root / kind / folder).mkdir(parents=True, exist_ok=True)
    # Written before the first picture: after a crash, no video can end up on the other side.
    for vod in ids:
        state["vods"].setdefault(vod, {"split": splits[vod], "done": False})
    _write(state_path, json.dumps(state, indent=1))
    for source in sources:
        info = state["vods"][source.vod_id]
        if info["done"] and not overwrite:
            continue
        for path in _files_of(root, source.vod_id):
            path.unlink()
        counts: Counter[str] = Counter()
        written = _export_vod(root, source, info["split"], classes, counts, rules, zoom, pose, target_fps, max_per_vod)
        info.update(done=True, **written, pictures=sum(counts.values()), reasons=dict(counts.most_common()))
        _write(state_path, json.dumps(state, indent=1))
    _write(root / "dataset.yaml", _dataset_yaml(classes, pose))
    check_splits(root)
    write_coco(root, classes)
    return state


def _export_vod(
    root: pathlib.Path,
    source: VodSource,
    split: str,
    classes: Sequence[str],
    counts: Counter[str],
    rules: ConsensusRules,
    zoom: ZoomConfig | None,
    pose: bool,
    target_fps: float | None,
    max_per_vod: int | None,
) -> dict[str, int]:
    def save(folder: str, stem: str, picture: np.ndarray, labels: Sequence[Label]) -> None:
        if not cv2.imwrite(str(root / "images" / folder / f"{stem}.jpg"), picture, [cv2.IMWRITE_JPEG_QUALITY, 92]):
            raise OSError(f"cannot write {stem}.jpg")
        (root / "labels" / folder / f"{stem}.txt").write_text(
            "".join(line + "\n" for line in yolo_lines(labels, classes, pose=pose)), encoding="utf-8"
        )

    frames = iter_sampled_frames(source.path, target_fps)
    kept: list[list[tuple[str, str]]] = []  # (folder, stem) of each picture and its copies
    for shot in consensus_pictures(frames, source.geometry, rules, windows=source.windows, counts=counts):
        stem = f"{source.vod_id}__t{round(1000 * shot.t):09d}"
        save(split, stem, shot.picture, shot.labels)
        group = [(split, stem)]
        for copy in range(zoom.copies if zoom else 0):
            seed = hashlib.sha256(f"{stem}/{copy}".encode()).digest()[:8]
            made = close_zoom(shot.picture, shot.labels, np.random.default_rng(int.from_bytes(seed, "big")), zoom)
            if made is not None:
                folder = "val_zoom" if split == "val" else split
                save(folder, f"{stem}__z{copy}", *made)
                group.append((folder, f"{stem}__z{copy}"))
        kept.append(group)
    if max_per_vod is not None and len(kept) > max_per_vod:
        chosen = set(np.linspace(0, len(kept) - 1, max_per_vod).round().astype(int).tolist())
        for k in set(range(len(kept))) - chosen:
            for folder, stem in kept[k]:
                (root / "images" / folder / f"{stem}.jpg").unlink()
                (root / "labels" / folder / f"{stem}.txt").unlink()
        kept = [kept[k] for k in sorted(chosen)]
    return {"kept": len(kept), "zoom_copies": sum(len(group) - 1 for group in kept)}


# -------------------------------------------------------------------------------- CLI


def sources_from_manifest(
    manifest: str | pathlib.Path, dataset_dir: str | pathlib.Path | None = None
) -> list[VodSource]:
    """Sources from a dataset manifest (`smash_vl.dataset`), whose entries must name local files.

    `split` may be `train` or `val`. Any name with `test`, `held` or `gold` in it stops the run:
    such a video must never be trained on. Others are assigned automatically. With the output
    folder of the dataset builder, only its games are used, with the crop it found.
    """
    out = []
    for entry in load_vod_manifest(manifest):
        if re.search("test|held|gold", entry.split, re.I):
            raise ValueError(f"{entry.vod_id} is reserved for evaluation ({entry.split!r})")
        if entry.is_url:
            raise ValueError(f"{entry.vod_id}: download it first, e.g. with smash_vl.dataset.builder.download_vod")
        folder = pathlib.Path(dataset_dir) / "vods" / entry.vod_id if dataset_dir else None
        windows = None
        geometry = None
        if entry.crop is not None:
            geometry = ScreenGeometry.from_corners(parse_crop(entry.crop_spec))
        elif isinstance(entry.corners, str):
            geometry = ScreenGeometry.from_corners_file(entry.corners)
        elif entry.corners is not None:
            geometry = ScreenGeometry.from_corners(np.float32(entry.corners))
        if folder is not None:
            meta = json.loads((folder / "vod_meta.json").read_text(encoding="utf-8"))
            if meta["status"] != "ok":
                raise ValueError(f"{entry.vod_id}: not in the dataset ({meta['status']})")
            games = (folder / "games.jsonl").read_text(encoding="utf-8").splitlines()
            windows = tuple((g["start_t"], g["end_t"]) for g in map(json.loads, filter(str.strip, games)))
            place = meta["localization"]
            if geometry is None and place["mode"] == "full":
                geometry = ScreenGeometry.full()
            elif geometry is None and place["mode"] == "crop":
                geometry = ScreenGeometry.from_crop(",".join(map(str, place["box"])))
        if geometry is None:
            geometry = localize_video(entry.path_or_url).geometry
            if geometry is None:
                raise ValueError(f"{entry.vod_id}: HUD not found, give a crop or corners")
        split = entry.split if entry.split in SPLITS else None
        out.append(VodSource(entry.vod_id, entry.path_or_url, geometry, windows, split))
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export a training set labelled by M3 v2.")
    parser.add_argument("--manifest", required=True, help="dataset manifest whose entries are local video files")
    parser.add_argument("--dataset", help="output folder of `smash-vl build-dataset`: limits the export to games")
    parser.add_argument("--out", required=True, help="gitignored output folder, e.g. data/m3_train")
    parser.add_argument("--detect", action="store_true", help="boxes only, without the exact point")
    parser.add_argument("--merge-fighters", action="store_true", help="one class `fighter` instead of P1 and P2")
    parser.add_argument("--both-ledges", action="store_true", help="only pictures with both ledges in view")
    parser.add_argument("--zoom-copies", type=int, default=1, help="close-zoom copies per picture (0: none)")
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--max-per-vod", type=int, default=400)
    parser.add_argument("--overwrite", action="store_true", help="redo finished videos")
    args = parser.parse_args(argv)
    state = export_training_set(
        sources_from_manifest(args.manifest, args.dataset),
        args.out,
        rules=replace(ConsensusRules(), min_visible_ledges=2 if args.both_ledges else 1),
        zoom=ZoomConfig(copies=args.zoom_copies) if args.zoom_copies else None,
        merge_fighters=args.merge_fighters,
        pose=not args.detect,
        val_fraction=args.val_fraction,
        max_per_vod=args.max_per_vod,
        overwrite=args.overwrite,
    )
    for vod, info in state["vods"].items():
        if info["done"]:
            print(
                f"{vod}: {info['split']}, {info['kept']} of {info['pictures']} pictures, {info['zoom_copies']} zoomed"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
