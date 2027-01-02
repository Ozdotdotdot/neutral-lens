"""Train the fighter or ledge detector with PyTorch and Torchvision alone, and export it to ONNX.

    python -m smash_vl.m3.train_detector --dataset data/m3_fighters --out data/runs/fighters \\
        --epochs 60 --export-onnx data/models/fighters.onnx

A CenterNet-style network: MobileNetV3-Small (or ResNet-18), upsampling steps with skip
connections, and one output with a score map per class, a box size, and an offset inside the cell.
The peak of a score map lies on the *point* that M3 reports, the tag tip or the ledge corner, and
not on the middle of the box. So a picture whose zoom is only guessed (`size_known: false`, from
`pseudo_label --mode fighters`) still teaches the exact place; only its box size is ignored.

The graph has standard operators only and no NMS. It is checked against PyTorch in OpenCV, which
is what runs it later (`smash_vl.readers.learned_tracking`).

PyTorch is imported inside the functions that need it: the rest works, and is tested, without.
Neither this module nor what it needs is AGPL. Torchvision's ImageNet weights are the default
start; `--weights none` avoids them (see docs/M3-LEARNED-PIPELINE.md, "Licence").

    <out>/best.pt, last.pt      checkpoints
    <out>/metrics.jsonl         one line per epoch
    <out>/model_meta.json       everything a reader must know, and where the model came from
    <model>.onnx, <model>_meta.json   with --export-onnx
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pathlib
import random
import re
import time
from dataclasses import asdict, dataclass, replace
from typing import Any, Sequence

import cv2
import numpy as np

from smash_vl.readers.learned_tracking import (
    LEDGE_NAMES,
    FORMAT,
    Detection,
    ModelMeta,
    decode_maps,
    meta_path_of,
    preprocess,
)
from smash_vl.readers.tracking import SCREEN

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # of ImageNet, as the pretrained weights expect
OPSET = 13
LICENSE = "MIT/BSD-3-Clause"
BACKBONES = ("mobilenet_v3_small", "resnet18")
PCK_PX = (15, 30)  # canonical pixels, as in eval_m3
_STEM = re.compile(r"(?P<vod>.+)__t\d{9}(?:__z\d+)?")
_MIRRORED = {
    "ledge_left": "ledge_right", "ledge_right": "ledge_left", "left_ledge": "right_ledge", "right_ledge": "left_ledge",
}  # fmt: skip


@dataclass(frozen=True, slots=True)
class TrainConfig:
    backbone: str = "mobilenet_v3_small"
    weights: str = "imagenet"  # or "none"
    input_size: tuple[int, int] = (640, 384)
    stride: int = 8  # 4 is finer, and takes about twice as long to run
    channels: int = 64
    epochs: int = 60
    batch: int = 16
    lr: float = 1e-3
    weight_decay: float = 1e-4
    workers: int = 4
    seed: int = 0
    device: str | None = None  # the GPU if there is one
    amp: bool = True  # on a GPU only
    augment: bool = True
    color_aug: bool = False  # stage-skin hue/saturation/grayscale/JPEG/cutout domain randomization (color-agnostic classes only)
    init_weights: str | None = None  # optional checkpoint (.pt) to warm-start from

    def __post_init__(self) -> None:
        if self.backbone not in BACKBONES or self.weights not in ("imagenet", "none"):
            raise ValueError(f"backbone must be one of {BACKBONES}, and weights 'imagenet' or 'none'")
        if self.stride not in (4, 8) or any(v % 32 for v in self.input_size):
            raise ValueError("stride must be 4 or 8, and both input sides multiples of 32")
        if min(self.epochs, self.batch, self.channels) < 1:
            raise ValueError("epochs, batch, and channels must be positive")


# ------------------------------------------------------------------------------ data


@dataclass(frozen=True, slots=True)
class Target:
    """One labelled object in canonical pixels. Without a point it can only be ignored."""

    kind: int
    box: tuple[float, float, float, float]  # x0, y0, x1, y1
    point: tuple[float, float] | None
    size_known: bool = True


@dataclass(frozen=True, slots=True)
class Sample:
    path: pathlib.Path
    targets: tuple[Target, ...]
    unit: str  # set or broadcast, which must stay in one split


@dataclass(frozen=True, slots=True)
class CocoSplit:
    samples: list[Sample]
    classes: tuple[str, ...]
    sha256: str  # of the annotation file


def load_split(dataset: str | pathlib.Path, folder: str) -> CocoSplit | None:
    """`coco/instances_<folder>.json` of an export, or the `coco/<folder>.json` of a joint one."""
    root = pathlib.Path(dataset)
    paths = [root / "coco" / f"instances_{folder}.json", root / "coco" / f"{folder}.json"]
    path = next((p for p in paths if p.is_file()), None)
    if path is None:
        return None
    data = path.read_bytes()
    coco = json.loads(data)
    categories = sorted(coco["categories"], key=lambda c: c["id"])
    classes = tuple(c["name"] for c in categories)
    kinds = {c["id"]: k for k, c in enumerate(categories)}
    notes: dict[int, list[Target]] = {image["id"]: [] for image in coco["images"]}
    for note in coco["annotations"]:
        if not note.get("iscrowd"):
            notes[note["image_id"]].append(_target(note, kinds[note["category_id"]], classes))
    samples = []
    for image in coco["images"]:
        if (image["width"], image["height"]) != SCREEN:
            raise ValueError(f"{path.name}: {image['file_name']} is not a canonical {SCREEN[0]}x{SCREEN[1]} picture")
        stem = pathlib.PurePath(image["file_name"]).stem
        name = _STEM.fullmatch(stem)
        unit = image.get("group") or image.get("vod_id") or (name["vod"] if name else stem)
        samples.append(Sample(root / "images" / folder / image["file_name"], tuple(notes[image["id"]]), unit))
    return CocoSplit(samples, classes, hashlib.sha256(data).hexdigest())


def _target(note: dict[str, Any], kind: int, classes: Sequence[str]) -> Target:
    x, y, w, h = note["bbox"]
    if "keypoints" in note:
        px, py, seen = note["keypoints"][:3]
        point = (float(px), float(py)) if seen else None
    elif classes[kind] in LEDGE_NAMES:
        point = (x + w / 2, y + h / 2)
    else:
        point = (x + w / 2, float(y))
    return Target(kind, (x, y, x + w, y + h), point, note.get("attributes", {}).get("size_known", True))


def check_apart(splits: dict[str, CocoSplit]) -> None:
    """Raise if pictures of one set are on two sides. Close-zoom copies belong to their split."""
    units: dict[str, set[str]] = {}
    for folder, split in splits.items():
        units.setdefault(folder.removesuffix("_zoom"), set()).update(s.unit for s in split.samples)
    names = sorted(units)
    for k, a in enumerate(names):
        for b in names[k + 1 :]:
            if shared := units[a] & units[b]:
                raise ValueError(f"sets in both {a} and {b}: {sorted(shared)}")
    if len({s.classes for s in splits.values()}) > 1:
        raise ValueError("the splits have different classes")


# ---------------------------------------------------------------------------- targets


def encode_targets(targets: Sequence[Target], meta: ModelMeta) -> dict[str, np.ndarray]:
    """What the network should answer: the inverse of `learned_tracking.decode_maps`.

    `heat` has a bump of 1 at the cell of every point. `boxes` holds log width, log height, and
    the offset there; `use` says which of the four count. Where `care` is 0, the score is not
    judged: an object is there, but its point is outside the picture.
    """
    columns, rows = meta.grid
    sx, sy = (SCREEN[k] / meta.input_size[k] * meta.stride for k in (0, 1))
    heat = np.zeros((len(meta.classes), rows, columns), np.float32)
    care = np.ones_like(heat)
    boxes, use = (np.zeros((4, rows, columns), np.float32) for _ in range(2))
    for t in targets:
        x0, x1 = t.box[0] / sx, t.box[2] / sx
        y0, y1 = t.box[1] / sy, t.box[3] / sy
        x, y = (t.point[0] / sx, t.point[1] / sy) if t.point else (-1.0, -1.0)
        if not (0 <= x < columns and 0 <= y < rows):
            r0, c0 = max(0, math.floor(y0)), max(0, math.floor(x0))
            care[t.kind, r0 : max(r0, math.ceil(y1)), c0 : max(c0, math.ceil(x1))] = 0
            continue
        c, r = int(x), int(y)
        radius = max(1, round(0.15 * min(x1 - x0, y1 - y0)))
        yy, xx = np.ogrid[-r : rows - r, -c : columns - c]
        bump = np.exp(-(xx**2 + yy**2) / (2 * ((2 * radius + 1) / 6) ** 2)).astype(np.float32)
        bump[(abs(xx) > radius) | (abs(yy) > radius)] = 0
        np.maximum(heat[t.kind], bump, out=heat[t.kind])
        boxes[:, r, c] = math.log(max(x1 - x0, 0.1)), math.log(max(y1 - y0, 0.1)), x - c, y - r
        use[:, r, c] = [t.size_known, t.size_known, 1, 1]
    care[heat == 1] = 1
    return {"heat": heat, "care": care, "boxes": boxes, "use": use}


_COLOR_KEYED_CLASSES = frozenset({"fighter_red", "fighter_blue"})


def _apply_color_domain_aug(
    picture: np.ndarray, targets: Sequence[Target], rng: np.random.Generator
) -> np.ndarray:
    """Stage-skin & capture-domain randomization for color-agnostic classes (fighter + ledges).

    Applies full 360-degree hue rotation, saturation/value jitter, grayscale drops, random channel
    permutations, JPEG/HDMI compression artifacts, and small off-target occlusion patches so the
    detector learns stage/fighter geometry instead of memorizing a handful of RGB stage palettes.
    """
    out = picture
    if rng.random() < 0.12:
        gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        out = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    else:
        if rng.random() < 0.20:
            perm = rng.permutation(3)
            out = out[:, :, perm].copy()
        if rng.random() < 0.75:
            hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
            hsv[:, :, 0] = (hsv[:, :, 0] + float(rng.integers(0, 180))) % 180.0
            hsv[:, :, 1] = np.clip(hsv[:, :, 1] * float(rng.uniform(0.25, 1.80)), 0.0, 255.0)
            hsv[:, :, 2] = np.clip(hsv[:, :, 2] * float(rng.uniform(0.65, 1.35)), 0.0, 255.0)
            out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    if rng.random() < 0.30:
        quality = int(rng.integers(55, 92))
        ok, buf = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if ok:
            decoded = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if decoded is not None:
                out = decoded
    if rng.random() < 0.25:
        h, w = out.shape[:2]
        n_patches = int(rng.integers(1, 3))
        for _ in range(n_patches):
            pw = int(rng.integers(32, 104))
            ph = int(rng.integers(32, 104))
            x0 = int(rng.integers(0, max(1, w - pw)))
            y0 = int(rng.integers(0, max(1, h - ph)))
            x1, y1 = x0 + pw, y0 + ph
            # Keep every target's immediate center uncovered so supervision stays honest.
            hits_target = any(
                t.point is not None and (x0 - 18) <= t.point[0] <= (x1 + 18) and (y0 - 18) <= t.point[1] <= (y1 + 18)
                for t in targets
            )
            if not hits_target:
                out[y0:y1, x0:x1] = [int(v) for v in rng.integers(0, 256, 3)]
    return out


def augment(
    picture: np.ndarray,
    targets: Sequence[Target],
    classes: Sequence[str],
    rng: np.random.Generator,
    *,
    color_aug: bool = False,
) -> tuple[np.ndarray, list[Target]]:
    """Mirror, shift, zoom, and light. With `color_aug=True`, also randomizes hue/domain for color-agnostic classes."""
    if color_aug and (set(classes) & _COLOR_KEYED_CLASSES):
        raise ValueError(f"color_aug=True cannot be used with color-keyed classes: {classes}")
    width, height = SCREEN
    zoom = float(rng.uniform(0.85, 1.25))
    matrix = np.array([[zoom, 0.0, 0.0], [0.0, zoom, 0.0]])
    matrix[:, 2] = [rng.uniform(*sorted((0.0, width * (1 - zoom)))), rng.uniform(*sorted((0.0, height * (1 - zoom))))]
    mirror = bool(rng.random() < 0.5)
    if mirror:
        matrix[0] = [-zoom, 0.0, width - matrix[0, 2]]
    border = [int(v) for v in rng.integers(0, 255, 3)]
    out = cv2.warpAffine(picture, np.float32(matrix), SCREEN, flags=cv2.INTER_LINEAR, borderValue=border)
    gain, shift, gamma = rng.uniform(0.75, 1.25), rng.uniform(-20, 20), rng.uniform(0.8, 1.25)
    table = 255.0 * (np.clip(gain * np.arange(256) + shift, 0, 255) / 255.0) ** gamma
    out = cv2.LUT(out, table.astype(np.uint8))
    if rng.random() < 0.2:
        out = cv2.GaussianBlur(out, (0, 0), float(rng.uniform(0.6, 1.8)))
    moved = []
    for t in targets:
        (ax, ay), (bx, by) = (matrix @ [x, y, 1.0] for x, y in (t.box[:2], t.box[2:]))
        box = min(ax, bx), ay, max(ax, bx), by
        point = tuple(float(v) for v in matrix @ [*t.point, 1.0]) if t.point else None
        name = classes[t.kind]
        kind = classes.index(_MIRRORED.get(name, name)) if mirror else t.kind
        moved.append(Target(kind, tuple(float(v) for v in box), point, t.size_known))
    if color_aug:
        out = _apply_color_domain_aug(out, moved, rng)
    return out, moved


class PictureSet:
    """Pictures with their targets, for a PyTorch `DataLoader`, which needs no base class.

    The changes to a picture depend on the seed, the epoch, and its number alone, so the number
    of workers does not matter.
    """

    def __init__(
        self,
        samples: Sequence[Sample],
        meta: ModelMeta,
        *,
        seed: int = 0,
        augmented: bool = False,
        color_aug: bool = False,
    ):
        self.samples, self.meta, self.seed, self.augmented, self.color_aug, self.epoch = (
            samples, meta, seed, augmented, color_aug, 0,
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, k: int) -> dict[str, np.ndarray]:
        sample = self.samples[k]
        picture = cv2.imread(str(sample.path))
        if picture is None or picture.shape[:2] != SCREEN[::-1]:
            raise ValueError(f"cannot read {sample.path.name} as a {SCREEN[0]}x{SCREEN[1]} picture")
        targets: Sequence[Target] = sample.targets
        if self.augmented:
            rng = np.random.default_rng([self.seed, self.epoch, k])
            picture, targets = augment(picture, targets, self.meta.classes, rng, color_aug=self.color_aug)
        return {"image": preprocess(picture, self.meta)[0], **encode_targets(targets, self.meta)}


# --------------------------------------------------------------------------- scoring


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    both = max(0.0, w) * max(0.0, h)
    whole = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both
    return both / whole if whole > 0 else 0.0


def _ap(hits: list[tuple[float, bool]], truths: int) -> float | None:
    """Area under the precision-recall curve, all points. `None` without anything to find."""
    if not truths:
        return None
    right = np.cumsum([hit for _, hit in sorted(hits, key=lambda h: -h[0])] or [0])
    precision = right / np.arange(1, len(right) + 1)
    best = np.maximum.accumulate(precision[::-1])[::-1]
    return float(np.sum(np.diff(right, prepend=0) * best) / truths)


def score_detections(
    found: Sequence[Sequence[Detection]], truth: Sequence[Sequence[Target]], classes: Sequence[str]
) -> dict[str, Any]:
    """Average precision and PCK, in canonical pixels, over pictures in the same order.

    - `ap_point`: a detection is right within 30 px of an unused point. The main number, since the
      place is what M3 reports and the only thing known in every picture.
    - `ap50`: the usual one by box overlap, over pictures in which every box size is known.
    - `pck_<px>`: share of true points with one of the best detections that near. As many of the best
      are taken as there are objects, whatever their score.

    Detections on an object whose point is outside the picture are not judged.
    """
    out: dict[str, Any] = {}
    for kind, name in enumerate(classes):
        by_point: list[tuple[float, bool]] = []
        by_box: list[tuple[float, bool]] = []
        points = boxes = 0
        near = dict.fromkeys(PCK_PX, 0)
        for detections, targets in zip(found, truth, strict=True):
            mine = sorted((d for d in detections if d.name == name), key=lambda d: -d.score)
            here = [t for t in targets if t.kind == kind and t.point is not None]
            hidden = [t.box for t in targets if t.kind == kind and t.point is None]
            points += len(here)
            for t in here:
                away = min((math.dist((d.x, d.y), t.point) for d in mine[: len(here)]), default=math.inf)
                for px in PCK_PX:
                    near[px] += away <= px
            sized = all(t.size_known for t in here)
            boxes += len(here) if sized else 0
            free_point, free_box = list(here), list(here)
            for d in mine:
                if any(b[0] <= d.x <= b[2] and b[1] <= d.y <= b[3] for b in hidden):
                    continue
                best = min(free_point, key=lambda t: math.dist((d.x, d.y), t.point), default=None)
                hit = best is not None and math.dist((d.x, d.y), best.point) <= 30
                by_point.append((d.score, hit))
                if hit:
                    free_point.remove(best)
                if sized:
                    box = _clipped(d.box)
                    best = max(free_box, key=lambda t: _iou(box, t.box), default=None)
                    hit = best is not None and _iou(box, best.box) >= 0.5
                    by_box.append((d.score, hit))
                    if hit:
                        free_box.remove(best)
        out[name] = {"objects": points, "ap_point": _ap(by_point, points), "ap50": _ap(by_box, boxes)}
        out[name] |= {f"pck_{px}": near[px] / points if points else None for px in PCK_PX}
    keys = ("ap_point", "ap50", *(f"pck_{px}" for px in PCK_PX))
    known = {k: [out[c][k] for c in classes if out[c][k] is not None] for k in keys}
    return {**{k: float(np.mean(v)) if v else None for k, v in known.items()}, "classes": out}


def _clipped(box: Sequence[float]) -> tuple[float, ...]:
    """Exported boxes end at the border of the picture."""
    return tuple(min(max(v, 0.0), float(SCREEN[k % 2])) for k, v in enumerate(box))


# --------------------------------------------------------------------------- network


def build_network(config: TrainConfig, classes: int, *, pretrained: bool | None = None) -> Any:
    """The PyTorch module. `pretrained=False` skips the download, for a checkpoint to fill."""
    import torch
    import torchvision
    from torch import nn
    from torch.nn import functional

    pretrained = config.weights == "imagenet" if pretrained is None else pretrained
    if config.backbone == "resnet18":
        net = torchvision.models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
        first = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1)
        stages, widths = [first, net.layer2, net.layer3, net.layer4], [64, 128, 256, 512]
    else:
        layers = torchvision.models.mobilenet_v3_small(weights="IMAGENET1K_V1" if pretrained else None).features
        stages, widths = [layers[:2], layers[2:4], layers[4:9], layers[9:12]], [16, 24, 48, 96]
    skip = 0 if config.stride == 4 else 1  # the finest level that is used
    ch = config.channels

    def head(outputs: int) -> Any:
        return nn.Sequential(nn.Conv2d(ch, ch, 3, padding=1), nn.ReLU(), nn.Conv2d(ch, outputs, 1))

    class Network(nn.Module):
        """Returns score logits and boxes when training, and one map with real scores otherwise."""

        def __init__(self) -> None:
            super().__init__()
            self.stages = nn.ModuleList(stages)
            self.lateral = nn.ModuleList(nn.Conv2d(w, ch, 1) for w in widths[skip:])
            self.smooth = nn.ModuleList(
                nn.Sequential(nn.Conv2d(ch, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch), nn.ReLU())
                for _ in widths[skip:-1]
            )
            self.heat, self.boxes = head(classes), head(4)
            nn.init.constant_(self.heat[-1].bias, -4.6)  # Start at a score of 0.01: nearly every cell is empty.

        def forward(self, x: Any) -> Any:
            levels = []
            for stage in self.stages:
                x = stage(x)
                levels.append(x)
            levels = [lateral(level) for lateral, level in zip(self.lateral, levels[skip:])]
            y = levels[-1]
            for level, smooth in zip(levels[-2::-1], self.smooth):
                y = smooth(functional.interpolate(y, scale_factor=2.0, mode="nearest") + level)
            heat, boxes = self.heat(y), self.boxes(y)
            return (heat, boxes) if self.training else torch.cat([torch.sigmoid(heat), boxes], 1)

    network = Network()
    # Torchvision's MobileNetV3 has 0.01 here. Our sets are small: after hundreds of steps the averages
    # used outside training would still be the old ones, and a network that has learned finds nothing.
    for layer in network.modules():
        if isinstance(layer, nn.BatchNorm2d):
            layer.momentum = 0.1
    return network


def detection_loss(heat: Any, boxes: Any, batch: dict[str, Any]) -> tuple[Any, dict[str, float]]:
    """Focal loss of CenterNet for the scores, and L1 at the points for sizes and offsets."""
    from torch.nn import functional

    truth, care = batch["heat"], batch["care"]
    peak = (truth == 1).float()
    p = heat.sigmoid()
    found = functional.logsigmoid(heat) * (1 - p) ** 2 * peak
    empty = functional.logsigmoid(-heat) * p**2 * (1 - truth) ** 4 * (1 - peak) * care
    score = -(found + empty).sum() / peak.sum().clamp(min=1)
    away = (boxes - batch["boxes"]).abs() * batch["use"]
    count = batch["use"].sum(dim=(0, 2, 3)).clamp(min=1)
    log_w, log_h, dx, dy = away.sum(dim=(0, 2, 3)) / count
    size, offset = log_w + log_h, dx + dy
    parts = {"score": score.item(), "size": size.item(), "offset": offset.item()}
    return score + 0.5 * size + offset, parts


# -------------------------------------------------------------------------- training


def seed_everything(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    import torch

    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def _predict(model: Any, split: CocoSplit, meta: ModelMeta, device: str, batch: int, workers: int) -> list[list[Detection]]:  # fmt: skip
    import torch
    from torch.utils.data import DataLoader

    model.eval()
    out: list[list[Detection]] = []
    with torch.inference_mode():
        for data in DataLoader(PictureSet(split.samples, meta), batch, num_workers=workers):
            for maps in model(data["image"].to(device)).float().cpu().numpy():
                out.append(decode_maps(maps, meta, min_score=0.01, top_k=20))
    return out


def _evaluate(model: Any, splits: dict[str, CocoSplit], meta: ModelMeta, device: str, config: TrainConfig) -> dict[str, Any]:  # fmt: skip
    return {
        folder: score_detections(
            _predict(model, split, meta, device, config.batch, config.workers),
            [s.targets for s in split.samples],
            split.classes,
        )
        for folder, split in splits.items()
        if split.samples
    }


def _state(model: Any) -> dict[str, Any]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def train(
    dataset: str | pathlib.Path,
    out_dir: str | pathlib.Path,
    config: TrainConfig = TrainConfig(),
    *,
    export_onnx: str | pathlib.Path | None = None,
) -> dict[str, Any]:
    """Train, keep the epoch with the best `ap_point` on `val` and its close-zoom copies, export it.

    `test` is scored once, with that epoch. Returns the content of `model_meta.json`.
    """
    folders = ("train", "val", "val_zoom", "test", "test_zoom")
    splits = {f: s for f in folders if (s := load_split(dataset, f)) is not None}
    if not splits.get("train") or not splits["train"].samples:
        raise ValueError(f"no training pictures in {dataset}")
    if not splits.get("val") or not any(t.point for s in splits["val"].samples for t in s.targets):
        raise ValueError("no labelled validation pictures: export more than one set")
    check_apart(splits)

    import torch
    import torchvision
    from torch.utils.data import DataLoader

    seed_everything(config.seed)
    root = pathlib.Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    device = config.device or ("cuda" if torch.cuda.is_available() else "cpu")
    amp = config.amp and device.startswith("cuda")
    meta = ModelMeta(config.input_size, config.stride, splits["train"].classes, MEAN, STD)
    if config.color_aug and (set(meta.classes) & _COLOR_KEYED_CLASSES):
        raise ValueError(f"color_aug=True cannot be used with color-keyed classes: {meta.classes}")
    model = build_network(config, len(meta.classes), pretrained=config.init_weights is None).to(device)
    if config.init_weights is not None:
        saved = torch.load(config.init_weights, map_location=device, weights_only=True)
        if tuple(saved["classes"]) != tuple(meta.classes):
            raise ValueError(f"init_weights classes {saved['classes']} != dataset classes {meta.classes}")
        model.load_state_dict(saved["state"])
    pictures = PictureSet(
        splits["train"].samples, meta, seed=config.seed, augmented=config.augment, color_aug=config.color_aug
    )
    # The last batch is dropped if it is small, unless it is the only one: BatchNorm needs company.
    drop_last = len(pictures) > config.batch
    steps = config.epochs * max(1, len(pictures) // config.batch if drop_last else 1)
    optimiser = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, config.lr, total_steps=steps + 1, pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    judges = {f: s for f, s in splits.items() if f.startswith("val")}
    best, best_epoch, best_state = -1.0, -1, _state(model)
    with open(root / "metrics.jsonl", "w", encoding="utf-8") as log:
        for epoch in range(config.epochs):
            start = time.monotonic()
            pictures.epoch = epoch
            order = torch.Generator().manual_seed(config.seed * 100_003 + epoch)
            loader = DataLoader(
                pictures, config.batch, shuffle=True, generator=order, num_workers=config.workers,
                drop_last=drop_last, pin_memory=device.startswith("cuda"),
            )  # fmt: skip
            model.train()
            losses: list[dict[str, float]] = []
            for data in loader:
                data = {k: v.to(device, non_blocking=True) for k, v in data.items()}
                with torch.autocast("cuda", enabled=amp):
                    heat, boxes = model(data.pop("image"))
                loss, parts = detection_loss(heat.float(), boxes.float(), data)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"the loss is {loss.item()} in epoch {epoch}: lower --lr")
                optimiser.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimiser)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                scaler.step(optimiser)
                scaler.update()
                schedule.step()
                losses.append(parts)
            scores = _evaluate(model, judges, meta, device, config)
            value = float(np.mean([s["ap_point"] for s in scores.values() if s["ap_point"] is not None]))
            row = {"epoch": epoch, "loss": {k: round(float(np.mean([p[k] for p in losses])), 5) for k in losses[0]}}
            row |= {"seconds": round(time.monotonic() - start, 1), "val_ap_point": value, "scores": scores}
            log.write(json.dumps(row) + "\n")
            log.flush()
            shown = {f: {k: s[k] for k in ("ap_point", "ap50", "pck_15", "pck_30")} for f, s in scores.items()}
            print(f"epoch {epoch}: {row['loss']} {json.dumps(shown)}", flush=True)
            if value > best:
                best, best_epoch, best_state = value, epoch, _state(model)
                _save(root / "best.pt", best_state, config, meta.classes)
    _save(root / "last.pt", _state(model), config, meta.classes)

    model.load_state_dict(best_state)
    judges |= {f: s for f, s in splits.items() if f.startswith("test")}
    settings = asdict(config) | {"device": device}
    info: dict[str, Any] = {
        "format": FORMAT,
        "license": LICENSE,
        "input_size": list(config.input_size),
        "resize": "stretch",
        "stride": config.stride,
        "classes": list(meta.classes),
        "normalization": {"channels": "RGB", "scale": "1/255", "mean": list(MEAN), "std": list(STD)},
        "outputs": [*(f"score:{c}" for c in meta.classes), "log_w_cells", "log_h_cells", "dx_cells", "dy_cells"],
        "box_from_point": {c: "centred" if c in LEDGE_NAMES else "hangs below" for c in meta.classes},
        "backbone": config.backbone,
        "pretrained": "torchvision IMAGENET1K_V1" if config.weights == "imagenet" else None,
        "splits": {
            f: {"pictures": len(s.samples), "sets": len({x.unit for x in s.samples}), "sha256": s.sha256}
            for f, s in splits.items()
        },
        "config": settings,
        "versions": {"torch": torch.__version__, "torchvision": torchvision.__version__},
        "best_epoch": best_epoch,
        "scores": _evaluate(model, judges, meta, device, config),
        "scores_against": "labels written by M3 v2, unless the dataset was corrected by hand",
    }
    if export_onnx is not None:
        info |= export(model, config, export_onnx)
        _write_json(meta_path_of(export_onnx), info)
    _write_json(root / "model_meta.json", info)
    return info


def _save(path: pathlib.Path, state: dict[str, Any], config: TrainConfig, classes: Sequence[str]) -> None:
    import torch

    torch.save({"state": state, "config": asdict(config), "classes": list(classes)}, path)


def _write_json(path: pathlib.Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------- export


def export(model: Any, config: TrainConfig, path: str | pathlib.Path) -> dict[str, Any]:
    """Write the ONNX file, run it in OpenCV, and raise unless it answers as PyTorch does."""
    import torch

    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model = model.to("cpu").eval()
    width, height = config.input_size
    example = torch.randn(1, 3, height, width, generator=torch.Generator().manual_seed(0))
    # The older exporter needs no further package to run, and writes the plain operators OpenCV knows.
    torch.onnx.export(
        model, (example,), str(path), opset_version=OPSET, input_names=["image"], output_names=["maps"], dynamo=False
    )
    with torch.inference_mode():
        want = model(example).numpy()
    data = path.read_bytes()
    net = cv2.dnn.readNetFromONNX(np.frombuffer(data, np.uint8))
    net.setInput(example.numpy())
    error = float(np.abs(net.forward() - want).max())
    if not error < 1e-3:
        raise RuntimeError(f"OpenCV {cv2.__version__} differs from PyTorch by {error:.3g} on {path.name}")
    return {
        "opset": OPSET,
        "onnx_sha256": hashlib.sha256(data).hexdigest(),
        "opencv_check": {"version": cv2.__version__, "max_abs_error": error},
    }


def export_checkpoint(checkpoint: str | pathlib.Path, onnx_path: str | pathlib.Path) -> dict[str, Any]:
    """ONNX file from a `best.pt`, described by the `model_meta.json` next to it."""
    import torch

    checkpoint = pathlib.Path(checkpoint)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = TrainConfig(**{**saved["config"], "input_size": tuple(saved["config"]["input_size"])})
    model = build_network(config, len(saved["classes"]), pretrained=False)
    model.load_state_dict(saved["state"])
    info = json.loads((checkpoint.parent / "model_meta.json").read_text(encoding="utf-8"))
    info |= export(model, config, onnx_path)
    _write_json(meta_path_of(onnx_path), info)
    return info


def _size(text: str) -> tuple[int, int]:
    width, height = map(int, text.lower().split("x"))
    return width, height


def main(argv: Sequence[str] | None = None) -> int:
    d = TrainConfig()
    parser = argparse.ArgumentParser(description="Train a fighter or ledge detector (PyTorch and Torchvision only).")
    parser.add_argument("--dataset", required=True, help="folder written by smash_vl.m3.pseudo_label")
    parser.add_argument("--out", required=True, help="folder for checkpoints and metrics, e.g. under data/")
    parser.add_argument("--export-onnx", help="write the best epoch here, e.g. data/models/fighters.onnx")
    parser.add_argument("--epochs", type=int, default=d.epochs)
    parser.add_argument("--batch", type=int, default=d.batch)
    parser.add_argument("--lr", type=float, default=d.lr)
    parser.add_argument("--backbone", choices=BACKBONES, default=d.backbone)
    parser.add_argument("--weights", choices=("imagenet", "none"), default=d.weights, help="what to start from")
    parser.add_argument("--input", type=_size, default=d.input_size, help="WIDTHxHEIGHT, multiples of 32")
    parser.add_argument("--stride", type=int, choices=(4, 8), default=d.stride)
    parser.add_argument("--channels", type=int, default=d.channels)
    parser.add_argument("--workers", type=int, default=d.workers)
    parser.add_argument("--seed", type=int, default=d.seed)
    parser.add_argument("--device", help="cuda, cpu, ... (default: the GPU if there is one)")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--color-aug", action="store_true", help="full hue/saturation/grayscale/JPEG/cutout domain aug")
    parser.add_argument("--init-weights", help="warm-start from an existing checkpoint (.pt)")
    args = parser.parse_args(argv)
    names = ("epochs", "batch", "lr", "backbone", "weights", "stride", "channels", "workers", "seed", "device")
    config = replace(
        d, **{n: getattr(args, n) for n in names}, input_size=args.input, amp=not args.no_amp,
        augment=not args.no_augment, color_aug=args.color_aug, init_weights=args.init_weights,
    )  # fmt: skip
    info = train(args.dataset, args.out, config, export_onnx=args.export_onnx)
    print(json.dumps({"best_epoch": info["best_epoch"], "scores": info["scores"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
