"""Turn paired Switch telemetry into masked labels for every video of the same fight.

One fight can be filmed by a webcam, captured over HDMI, and played back on a PC. All of those
renders share one telemetry file, so they share one `match_id` and must share one split.
Pair 253 is development data for good. The full rules are in docs/PAIRED-INGEST-PILOT.md.

Three promises that the rest of this file keeps:

- `action[f]` is paired with `state[f-1]`, the state that ended just before the action. `state`
  is the only model input in a record. Everything under `labels` is a target.
- A label that is missing, hidden, or not certain has `label_mask[name] == False`. Its value is
  then `None`, or `unknown` for an option name. It never turns into a zero or a negative.
- Exported rows hold no file path and no field that was not asked for.

Telemetry is ground truth: nothing under `smash_vl.readers` may import this module.
"""

from __future__ import annotations

import bisect
import csv
import json
import math
import pathlib
import re
import statistics
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, Iterator, Literal, Mapping, NamedTuple, Sequence, get_args

import numpy as np

from smash_vl.m3.eval_m3 import (
    DEAD_STATUS,
    HOLD_STATUS,
    JUMP_AERIAL_STATUS,
    M3_TRUTH_COLUMNS,
    _int,
    _is_cut,
    _option_of,
)
from smash_vl.readers.ledge import SIDES, LedgeThresholds, Side
from smash_vl.schema import write_jsonl

INGEST_VERSION = "paired-ingest-v2"
FPS = 60.0
CUT_S = 0.1  # a longer hole in the telemetry could hide a whole state (same limit as eval_m3)
DROP_WINDOW_S = LedgeThresholds().option_s  # the video reader looks this far for the jump after a drop
EXIT_WINDOW_S = 0.35
PICTURE_AGE_S = 0.2  # an older picture does not show the state any more: the camera missed it

SourceKind = Literal["webcam", "hdmi", "pc_replay"]
Split = Literal["dev", "val", "test"]
SOURCE_KINDS: tuple[str, ...] = get_args(SourceKind)
SPLITS: tuple[str, ...] = get_args(Split)

LABELS = ("fighter_pos", "stage_ledges", "ledge_option", "shield_exit", "action")
SHIELD_EXITS = (
    "shield_drop",
    "roll_forward",
    "roll_back",
    "spotdodge",
    "jump_oos",
    "attack_oos",
    "grab_oos",
    "shield_break",
    "hit_in_shield",
    "unknown",
)

# Status codes of the common fighter module, game version 13.0.5.
GUARD_ON, GUARD, GUARD_OFF, GUARD_DAMAGE = 0x1B, 0x1C, 0x1D, 0x1E
GUARD_STATUS = frozenset((GUARD_ON, GUARD, GUARD_DAMAGE))
FALL_STATUS = frozenset((0x0E, 0x0F))
DAMAGE_STATUS = frozenset(range(0x47, 0x4F))  # DAMAGE .. DAMAGE_FLY_REFLECT_D
STANDBY = 0x1D6
# status -> (raw name, exit). Exits that are none of ours stay `unknown` and keep their raw name.
_EXIT_STATUS: dict[int, tuple[str, str]] = {
    GUARD_OFF: ("guard_off", "shield_drop"),
    0x1F: ("escape", "spotdodge"),
    0x20: ("escape_f", "roll_forward"),
    0x21: ("escape_b", "roll_back"),
    0x0A: ("jump_squat", "jump_oos"),
    0x0B: ("jump", "jump_oos"),
    0x11: ("crouch", "unknown"),
    **{code: ("attack", "attack_oos") for code in range(0x27, 0x37)},
    **{code: ("special", "attack_oos") for code in range(0x1DC, 0x1E0)},
    **{code: ("catch", "grab_oos") for code in range(0x37, 0x3C)},
    **{code: ("shield_break", "shield_break") for code in range(0x5C, 0x62)},
    **{code: ("damage", "hit_in_shield") for code in DAMAGE_STATUS},
    **{code: ("grabbed", "unknown") for code in (*range(0x41, 0x44), 0x46)},
    0x74: ("platform_pass", "unknown"),
    **{code: ("fall", "unknown") for code in FALL_STATUS},
    DEAD_STATUS: ("dead", "unknown"),
}


# ----------------------------------------------------------------- manifest and splits


@dataclass(frozen=True, slots=True)
class PairedMatchSpec:
    """One video of one fight, and the telemetry it shares with the fight's other videos.

    `match_id` names the fight, `render_id` this video of it. Both are exported, so they must be
    plain ids and never a player's name. `video time = telemetry time + time_offset_s`, where
    telemetry time is the file's own clock (see `load_telemetry`).
    """

    match_id: str
    render_id: str
    source_kind: SourceKind
    video_path: pathlib.Path
    telemetry_path: pathlib.Path
    seat_to_side: Mapping[int, Side]  # no default: Pair 253 has seat 1 on the left
    time_offset_s: float
    split: Split
    labels_path: pathlib.Path | None = None  # commands per seat, where they have a file of their own
    group: str | None = None  # session/set group that must never cross splits (e.g. "ganon-429-431")
    is_human: bool = True  # False for local bot/random-pad checks (e.g. card-000258)

    def __post_init__(self) -> None:
        for name in ("match_id", "render_id"):
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", getattr(self, name)):
                raise ValueError(f"{name} must be a plain id of letters, digits, '.', '_' and '-'")
        if self.group is not None and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", self.group):
            raise ValueError("group must be a plain id of letters, digits, '.', '_' and '-'")
        if self.source_kind not in SOURCE_KINDS:
            raise ValueError(f"source_kind must be one of {SOURCE_KINDS}, got {self.source_kind!r}")
        if self.split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {self.split!r}")
        if sorted(self.seat_to_side.values()) != ["left", "right"]:
            raise ValueError(f"seat_to_side must name one left and one right seat, got {dict(self.seat_to_side)}")
        if not math.isfinite(self.time_offset_s):
            raise ValueError("time_offset_s must be a finite number")
        object.__setattr__(self, "video_path", pathlib.Path(self.video_path))
        object.__setattr__(self, "telemetry_path", pathlib.Path(self.telemetry_path))
        if self.labels_path is not None:
            object.__setattr__(self, "labels_path", pathlib.Path(self.labels_path))

    def files(self) -> tuple[pathlib.Path, ...]:
        return tuple(p for p in (self.video_path, self.telemetry_path, self.labels_path) if p is not None)


def _fight(match_id: str) -> str:
    """`card-253`, `Card-000253` and `card-000253` are one fight."""
    return re.sub(r"(?<!\d)0+(?=\d)", "", match_id.lower())


DEV_ONLY_CARDS = (249, 250, 253)
BOT_CHECK_CARDS = (258,)
_MULTI_CARD_RE = re.compile(r"(?:^|[^a-z0-9])card-0*(\d+(?:-0*\d+)*)(?:$|[^a-z0-9])", re.IGNORECASE)


def _card_numbers(spec: PairedMatchSpec) -> frozenset[int]:
    """Card numbers named by a spec (handles stitched fights like `card-000429-430-431`)."""
    found: set[int] = set()
    for name in (spec.match_id, spec.render_id, *(p.stem for p in spec.files())):
        for m in _MULTI_CARD_RE.finditer(name):
            for tok in m.group(1).split("-"):
                found.add(int(tok))
    return frozenset(found)


def is_pair_253(spec: PairedMatchSpec) -> bool:
    """Named by its ids or by its files, so that a new id does not free it."""
    names = (spec.match_id, spec.render_id, *(p.stem for p in spec.files()))
    return any(re.search(r"(?<!\d)0*253(?!\d)", name) for name in names)


def dev_only_card_number(spec: PairedMatchSpec) -> int | None:
    """Return the locked card number if `spec` is one of the spent/dev Switch cards (249, 250, 253)."""
    names = (spec.match_id, spec.render_id, *(p.stem for p in spec.files()))
    for card in DEV_ONLY_CARDS:
        pat = rf"(?<!\d)0*{card}(?!\d)"
        if any(re.search(pat, name) for name in names):
            return card
    return None


def is_bot_check_match(spec: PairedMatchSpec) -> bool:
    """True when the spec is a non-human/bot check recording (e.g. local pad match 258)."""
    if not spec.is_human:
        return True
    names = (spec.match_id, spec.render_id, *(p.stem for p in spec.files()))
    return any(re.search(rf"(?<!\d)0*{card}(?!\d)", name) for card in BOT_CHECK_CARDS for name in names)


def validate_paired_splits(specs: Iterable[PairedMatchSpec], *, human_only: bool = False) -> None:
    """Raise `ValueError` on split leakage (by fight, card number, or group), locked DEV cards, or bot matches."""
    fights: dict[str, PairedMatchSpec] = {}
    groups: dict[str, PairedMatchSpec] = {}
    cards: dict[int, PairedMatchSpec] = {}
    files: dict[pathlib.Path, PairedMatchSpec] = {}
    renders: set[str] = set()
    for spec in specs:
        if human_only and is_bot_check_match(spec):
            raise ValueError(f"{spec.render_id}: non-human/bot check match cannot enter a human-only dataset")
        locked = dev_only_card_number(spec)
        if locked is not None and spec.split != "dev":
            label = "Pair 253" if locked == 253 else f"Card {locked}"
            raise ValueError(f"{spec.render_id}: {label} is DEV ONLY and cannot be in {spec.split!r}")
        if spec.render_id in renders:
            raise ValueError(f"render_id {spec.render_id!r} is used twice")
        renders.add(spec.render_id)
        first = fights.setdefault(_fight(spec.match_id), spec)
        if first.split != spec.split:
            raise ValueError(
                f"match {spec.match_id!r} is in two splits: "
                f"{first.render_id} in {first.split!r}, {spec.render_id} in {spec.split!r}"
            )
        if first.seat_to_side != spec.seat_to_side:
            raise ValueError(f"match {spec.match_id!r}: {first.render_id} and {spec.render_id} disagree on the seats")
        for path in {p.resolve() for p in spec.files()}:
            other = files.setdefault(path, spec)
            if _fight(other.match_id) != _fight(spec.match_id):
                raise ValueError(f"{other.render_id} and {spec.render_id} share a file but not a match_id")
        if spec.group is not None:
            gfirst = groups.setdefault(spec.group, spec)
            if gfirst.split != spec.split:
                raise ValueError(
                    f"group {spec.group!r} is in two splits: "
                    f"{gfirst.render_id} in {gfirst.split!r}, {spec.render_id} in {spec.split!r}"
                )
        for card in sorted(_card_numbers(spec)):
            cfirst = cards.setdefault(card, spec)
            if cfirst.split != spec.split:
                raise ValueError(
                    f"card {card} is in two splits: "
                    f"{cfirst.render_id} in {cfirst.split!r}, {spec.render_id} in {spec.split!r}"
                )


# -------------------------------------------------------------------------- telemetry


@dataclass(slots=True)
class PairedRow:
    """One seat in one frame, in world units with y up. `None` means that the file does not say."""

    frame: int
    t: float  # telemetry clock
    seat: int
    side: Side
    status: int | None
    x: float | None = None
    y: float | None = None
    facing: float | None = None
    situation: int | None = None
    hitlag: float | None = None
    in_play: bool | None = None
    ledge: tuple[float, float] | None = None  # the grabbed corner, only while holding
    event: str = ""
    action: dict[str, Any] | None = None
    stored: bool | None = None  # whether the replay record held this seat; `None`: the file does not say

    def state(self) -> dict[str, Any]:
        """What a model may see. Only facts of this very frame.

        Left out on purpose: velocity (the source does not say whether it is a forward
        difference, which would leak the next frame) and `ledge_event` (it names the departure).
        """
        return {k: getattr(self, k) for k in ("status", "x", "y", "facing", "situation", "hitlag")}


NPZ_REQUIRED = ("frame", "status")
NPZ_OPTIONAL = (
    "seat", "t", "x", "y", "facing", "situation", "hitlag", "in_play", "ledge_x", "ledge_y",
    "command", "stick_x", "stick_y", "action_valid",
)  # fmt: skip


def load_telemetry(
    path: str | pathlib.Path, seat_to_side: Mapping[int, Side], *, columns: Mapping[str, str] | None = None
) -> dict[int, list[PairedRow]]:
    """Rows of each seat in frame order, from an `m3_truth.csv` or an `.npz`.

    The clock is `video_s` for the CSV, and for the NPZ its array `t`, or `frame / 60` without one.

    The NPZ holds the arrays `NPZ_REQUIRED` and any of `NPZ_OPTIONAL`, in one of two shapes:
    long, with one entry per seat and frame and a `seat` array; or wide, with `frame` (and `t`) of
    length F and everything else `(F, 2)`, seat 0 first. `columns` maps our names to the file's.
    Arrays it does not know are never read. NaN, or a negative `status` or `command`, is missing.
    `command` is the mapped command and `stick_*` the left stick, not raw controller input.
    """
    path = pathlib.Path(path)
    if path.suffix == ".csv":
        if columns:
            raise ValueError("m3_truth.csv has fixed columns")
        table = _read_csv(path)
    elif path.suffix == ".npz":
        table = _read_npz(path, columns or {})
    else:
        raise ValueError(f"telemetry must be .npz or .csv, got {path.suffix!r}")
    rows: dict[int, list[PairedRow]] = {seat: [] for seat in seat_to_side}
    for r in table:
        if r["seat"] not in rows:
            raise ValueError(f"telemetry has seat {r['seat']}, which seat_to_side does not name")
        held = r["status"] in HOLD_STATUS and r["ledge_x"] is not None and r["ledge_y"] is not None
        rows[r["seat"]].append(
            PairedRow(
                side=seat_to_side[r["seat"]],
                # The grabbed corner keeps its old value after the release: read it while holding only.
                ledge=(r["ledge_x"], r["ledge_y"]) if held else None,
                **{k: v for k, v in r.items() if k not in ("ledge_x", "ledge_y")},
            )
        )
    for seat, mine in rows.items():
        if not mine:
            raise ValueError(f"telemetry has no rows of seat {seat}")
        mine.sort(key=lambda r: r.frame)
        for a, b in zip(mine, mine[1:]):
            if b.frame == a.frame or b.t <= a.t:
                raise ValueError(f"seat {seat}: frames and times must rise, but not at frame {b.frame}")
    return rows


def _read_csv(path: pathlib.Path) -> Iterator[dict[str, Any]]:
    def number(text: str) -> float | None:
        value = float(text) if text.strip() else None
        return value if value is not None and math.isfinite(value) else None

    with open(path, encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        odd = sorted(set(reader.fieldnames or ()) ^ set(M3_TRUTH_COLUMNS))
        if odd:
            raise ValueError(f"not an m3_truth.csv: missing or extra columns {odd}")
        for r in reader:
            flag = r["in_play"].strip().lower()
            if flag not in ("", "0", "1", "true", "false"):
                raise ValueError(f"in_play must be 0 or 1, got {flag!r}")
            yield {
                "frame": int(r["frame"]),
                "t": float(r["video_s"]),
                "seat": int(r["seat"]),
                "status": _int(r["status"]) if r["status"].strip() else None,
                "situation": _int(r["situation"]) if r["situation"].strip() else None,
                "in_play": flag in ("1", "true") if flag else None,
                "event": r["ledge_event"].strip(),
                **{k: number(r[k]) for k in ("x", "y", "facing", "hitlag", "ledge_x", "ledge_y")},
            }


def _read_npz(path: pathlib.Path, columns: Mapping[str, str]) -> Iterator[dict[str, Any]]:
    known = (*NPZ_REQUIRED, *NPZ_OPTIONAL)
    if set(columns) - set(known):
        raise ValueError(f"columns names unknown fields {sorted(set(columns) - set(known))}")
    with np.load(path, allow_pickle=False) as data:
        absent = [columns[k] for k in columns if columns[k] not in data.files]
        absent += [k for k in NPZ_REQUIRED if columns.get(k, k) not in data.files]
        if absent:
            raise ValueError(f"npz lacks {sorted(set(absent))}; it has {sorted(data.files)}: pass `columns`")
        got = {k: np.asarray(data[columns.get(k, k)]) for k in known if columns.get(k, k) in data.files}
    count = len(got["frame"])
    if "seat" not in got:  # wide: make it long
        for k, a in got.items():
            if a.shape != ((count,) if k in ("frame", "t") else (count, 2)):
                raise ValueError(f"npz array {k!r} has shape {a.shape}; without `seat`, expected ({count}, 2)")
        got = {k: np.repeat(a, 2) if k in ("frame", "t") else a.reshape(-1) for k, a in got.items()}
        got["seat"] = np.tile([0, 1], count)
        count *= 2
    for k, a in got.items():
        if a.shape != (count,):
            raise ValueError(f"npz array {k!r} has shape {a.shape}, expected ({count},)")
        if not (np.issubdtype(a.dtype, np.number) or a.dtype == bool):
            raise ValueError(f"npz array {k!r} must hold numbers")
    if not np.all(np.isfinite(got["frame"])) or not np.all(np.isfinite(got.get("t", got["frame"]))):
        raise ValueError("npz arrays `frame` and `t` must be finite")

    def number(name: str, i: int) -> float | None:
        value = float(got[name][i]) if name in got else math.nan
        return value if math.isfinite(value) else None

    def code(name: str, i: int) -> int | None:
        value = number(name, i)
        return None if value is None or value < 0 else int(value)

    for i in range(count):
        frame = int(got["frame"][i])
        command, valid = code("command", i), number("action_valid", i)
        in_play = number("in_play", i)
        action = None
        if command is not None and valid != 0 and not ("action_valid" in got and valid is None):
            action = {"command": command, "stick_x": number("stick_x", i), "stick_y": number("stick_y", i)}
        yield {
            "frame": frame,
            "t": float(got["t"][i]) if "t" in got else frame / FPS,
            "seat": int(got["seat"][i]),
            "status": code("status", i),
            "situation": code("situation", i),
            "in_play": None if in_play is None else bool(in_play),
            "action": action,
            **{k: number(k, i) for k in ("x", "y", "facing", "hitlag", "ledge_x", "ledge_y")},
        }


def join_seat_labels(
    telemetry: Mapping[int, Sequence[PairedRow]], path: str | pathlib.Path
) -> Mapping[int, Sequence[PairedRow]]:
    """Fill in the actions from a `labels-*.npz`, which holds commands but no state.

    Its arrays are `frame` and, for each seat, `seat<N>_command`, `seat<N>_stick` (x, y as int8),
    and `seat<N>_stored`. A seat that the replay record left out is written there as command 0,
    stick 0. That is most likely a neutral pad, but nobody recorded it, so the action stays
    `None` with `stored=False`; it never becomes a zero input. Both files must hold the same frames.
    """
    with np.load(path, allow_pickle=False) as data:
        names = ["frame", *(f"seat{s}_{part}" for s in telemetry for part in ("command", "stick", "stored"))]
        absent = sorted(set(names) - set(data.files))
        if absent:
            raise ValueError(f"labels npz lacks {absent}; it has {sorted(data.files)}")
        got = {name: np.asarray(data[name]) for name in names}
    frames = got["frame"].tolist()
    for name, a in got.items():
        if a.shape != ((len(frames), 2) if name.endswith("_stick") else (len(frames),)):
            raise ValueError(f"labels array {name!r} has shape {a.shape} for {len(frames)} frames")
        if not np.issubdtype(a.dtype, np.bool_ if name.endswith("_stored") else np.integer):
            raise ValueError(f"labels array {name!r} has type {a.dtype}")
    for seat, rows in telemetry.items():
        if [r.frame for r in rows] != frames:
            raise ValueError(f"seat {seat}: the labels and the telemetry do not hold the same frames")
        command, stick, stored = (got[f"seat{seat}_{part}"] for part in ("command", "stick", "stored"))
        if np.any(command[~stored]) or np.any(stick[~stored]):
            raise ValueError(f"seat {seat}: a seat that was not stored has an input")
        for r, c, (x, y), there in zip(rows, command.tolist(), stick.tolist(), stored.tolist()):
            r.action = {"command": c, "stick_x": x, "stick_y": y} if there else None
            r.stored = there
    return telemetry


# ------------------------------------------------------------------- causal alignment


class StateAction(NamedTuple):
    """`action`, taken in `frame`, and the `state` that ended just before it."""

    frame: int
    state_frame: int
    state: Any
    action: Any


def _by_frame(rows: Mapping[int, Any] | Sequence[Any]) -> tuple[dict[int, Any], bool]:
    """Rows by frame, and whether the frames were given (else a row's place is its frame)."""
    if isinstance(rows, Mapping):
        return dict(rows), True
    frames = [r.get("frame") if isinstance(r, Mapping) else getattr(r, "frame", None) for r in rows]
    named = bool(frames) and all(f is not None for f in frames)
    if not named and any(f is not None for f in frames):
        raise ValueError("either every row has a frame, or none")
    out = dict(zip(frames if named else range(len(rows)), rows))
    if len(out) != len(rows):
        raise ValueError("two rows of one frame")
    return out, named


def align_state_action(
    states: Mapping[int, Any] | Sequence[Any], actions: Mapping[int, Any] | Sequence[Any]
) -> list[StateAction]:
    """Pair `action[f]` with `state[f-1]`, never with `state[f]`, which the action already changed.

    Rows carry their `frame` (as key, item, or attribute); without one, their place counts, and
    both inputs must be equally long. An action whose previous frame is missing gets no pair:
    an older state would be stale, and the state of its own frame would leak the answer.
    """
    before, named = _by_frame(states)
    taken, also = _by_frame(actions)
    if not (named and also) and len(before) != len(taken):
        raise ValueError("states and actions without frames must be equally long")
    return [StateAction(f, f - 1, before[f - 1], taken[f]) for f in sorted(taken) if f - 1 in before]


@dataclass(frozen=True, slots=True)
class TimingAudit:
    """Whether one video and its telemetry run together. `None` was not measured."""

    ok: bool
    drift_s: float | None  # largest distance between a video time and its telemetry time
    checksum_rate: float | None
    issues: tuple[str, ...]
    anchors: int  # how many pairs of times were compared

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "issues": list(self.issues)}


def verify_match_timing(
    video_timestamps: Sequence[float],
    telemetry_frames: Sequence[float],
    offset_s: float,
    *,
    position_checksum_matches: Sequence[bool] | float | None = None,
    max_drift_s: float = 0.15,
    min_checksum_rate: float = 1.0,
) -> TimingAudit:
    """Check `video time = telemetry frame / 60 + offset_s` against something measured in the video.

    Equally long inputs are pairs: the video showed `telemetry_frames[i]` at `video_timestamps[i]`.
    The best anchors are ticks of the game timer, well spread over the match and not used to fit
    the offset. Inputs of different lengths must cover the same stretch of the match. Then only
    their two ends are compared, which finds a wrong offset or rate but no slip in the middle.

    `position_checksum_matches` holds one bool per replayed frame, or the share that matched. A
    replay is deterministic, so by default a single mismatch means that it went out of step.
    """
    video = [float(v) for v in video_timestamps]
    frames = [float(f) for f in telemetry_frames]
    issues: list[str] = []
    drift: float | None = None
    anchors = 0
    for name, values in (("video timestamps", video), ("telemetry frames", frames)):
        if not all(map(math.isfinite, values)):
            issues.append(f"{name} are not all finite")
        elif any(b <= a for a, b in zip(values, values[1:])):
            issues.append(f"{name} do not rise")
    if min(len(video), len(frames)) < 2:
        issues.append("fewer than two anchors: timing is not verified")
    elif not math.isfinite(offset_s):
        issues.append("offset is not finite")
    elif not issues:
        pairs = list(zip(video, frames))
        if len(video) != len(frames):
            pairs = [(video[0], frames[0]), (video[-1], frames[-1])]
        off = [v - f / FPS - offset_s for v, f in pairs]
        anchors, drift = len(pairs), max(map(abs, off))
        if drift > max_drift_s + 1e-9:
            issues.append(
                f"off by up to {drift:.3f} s, limit {max_drift_s:g} s "
                f"(first anchor {off[0]:+.3f} s, last {off[-1]:+.3f} s)"
            )
    rate: float | None = None
    if position_checksum_matches is not None:
        if isinstance(position_checksum_matches, (int, float)):
            rate = float(position_checksum_matches)
        elif len(position_checksum_matches):
            rate = sum(map(bool, position_checksum_matches)) / len(position_checksum_matches)
        if rate is None or not 0.0 <= rate <= 1.0:
            rate = None
            issues.append("position checksums were given but give no rate between 0 and 1")
        elif rate < min_checksum_rate:
            issues.append(f"position checksums match on {rate:.4%} of frames, need {min_checksum_rate:.4%}")
    return TimingAudit(not issues, drift, rate, tuple(issues), anchors)


def audit_render(
    spec: PairedMatchSpec,
    telemetry: Mapping[int, Sequence[PairedRow]],
    anchors: Iterable[tuple[float, int]],
    **checks: Any,
) -> TimingAudit:
    """`verify_match_timing` for `(video second, telemetry frame)` anchors, on the telemetry's own clock.

    A console does not keep exactly 60 frames per second, so the clock of the file is used where
    it has one. An anchor on a frame that the telemetry lacks proves nothing and is an error.
    """
    clock = {r.frame: r.t for r in next(iter(telemetry.values()))}
    anchors = list(anchors)
    lost = [f for _, f in anchors if f not in clock]
    if lost:
        raise ValueError(f"{spec.render_id}: anchors on frames without telemetry: {lost[:5]}")
    return verify_match_timing(
        [v for v, _ in anchors], [clock[f] * FPS for _, f in anchors], spec.time_offset_s, **checks
    )


# -------------------------------------------------------------------- event extractors


@dataclass(slots=True)
class PairedEvent:
    """One way off the ledge or out of the shield. Times are on the telemetry clock."""

    kind: Literal["ledge_option", "shield_exit"]
    seat: int
    side: Side
    start_frame: int
    exit_frame: int  # first frame after the hold; `state` is from the frame before it
    decided_frame: int  # last frame that was needed to name the option
    t_start: float
    t_exit: float
    t_decided: float
    option: str
    raw: str  # the telemetry's own name for it
    state: dict[str, Any] | None
    action: dict[str, Any] | None
    label_mask: dict[str, bool]
    meta: dict[str, Any] = field(default_factory=dict)


def _holds(rows: Sequence[PairedRow], codes: frozenset[int]) -> Iterator[tuple[int, int | None]]:
    """Unbroken runs of `codes` as `(first, first after)`. The end is `None` when it was not seen."""
    start: int | None = None
    for k in range(len(rows) + 1):
        cut = k == len(rows) or rows[k].status is None or (k > 0 and _is_cut(rows[k - 1], rows[k], CUT_S))
        holding = k < len(rows) and rows[k].status in codes and rows[k].in_play is not False
        if start is not None and (cut or not holding):
            yield start, None if cut else k
            start = None
        if holding and start is None:
            start = k


def _event(
    kind: str, rows: Sequence[PairedRow], start: int, k: int, decided: int, option: str, raw: str, **meta: Any
) -> PairedEvent:
    pair = align_state_action(rows[k - 1 : k], rows[k : k + 1])
    action = pair[0].action.action if pair else None
    row = rows[k]
    return PairedEvent(
        kind, row.seat, row.side, rows[start].frame, row.frame, rows[decided].frame,
        rows[start].t, row.t, rows[decided].t, option, raw,
        state=pair[0].state.state() if pair else None,
        action=action,
        label_mask={kind: option != "unknown", "action": action is not None},
        meta=meta,
    )  # fmt: skip


def extract_ledge_options(rows: Sequence[PairedRow]) -> tuple[list[PairedEvent], int]:
    """Priority 1: departures from the ledge of one seat, and how many holds have no visible end.

    Holds, options, and conflicts are those of `eval_m3.load_m3_truth`, with one addition: a drop
    followed by a double jump within the video reader's option window is `drop_double_jump`. The
    first thing done after the drop decides, so an aerial and then a jump stays a drop.
    """
    events, unfinished = [], 0
    for start, k in _holds(rows, HOLD_STATUS):
        if k is None:
            unfinished += 1
            continue
        option, raw = _option_of(rows[k], rows[k - 1], DAMAGE_STATUS)
        decided = k
        if option == "drop_aerial_or_regrab":
            option, raw, decided = _after_drop(rows, k)
        corner = next((r.ledge for r in reversed(rows[start:k]) if r.ledge), None)
        side = None if corner is None else "left" if corner[0] < 0 else "right"
        events.append(_event("ledge_option", rows, start, k, decided, option, raw, ledge_side=side))
    return events, unfinished


def _after_drop(rows: Sequence[PairedRow], k: int) -> tuple[str, str, int]:
    for j in range(k, len(rows)):
        if rows[j].status is None or (j > k and _is_cut(rows[j - 1], rows[j], CUT_S)):
            return "unknown", "drop_then_telemetry_gap", j - 1
        if rows[j].t - rows[k].t > DROP_WINDOW_S:
            return "drop_aerial_or_regrab", "drop", j - 1
        if rows[j].status in JUMP_AERIAL_STATUS:
            return "drop_double_jump", "drop_jump_aerial", j
        if rows[j].status not in FALL_STATUS:
            return "drop_aerial_or_regrab", "drop", j
    return "unknown", "drop_then_telemetry_end", len(rows) - 1


def extract_shield_exits(rows: Sequence[PairedRow]) -> tuple[list[PairedEvent], int]:
    """Priority 2: exits from the shield of one seat, and how many shields have no visible end.

    The first state after the guard states names the exit. `follow_up` is the next named state
    that begins within `EXIT_WINDOW_S`, such as the grab after a shield drop; it never changes
    the exit. `blocked` says that the shield was hit, `parried` that the drop became a parry.
    """
    events: list[PairedEvent] = []
    unfinished = 0
    for start, k in _holds(rows, GUARD_STATUS):
        if start and rows[start - 1].status == GUARD_OFF and rows[start].status == GUARD_DAMAGE:
            if events and events[-1].raw == "guard_off" and rows[start].t - events[-1].t_exit <= EXIT_WINDOW_S:
                events[-1].meta["parried"] = True
            if all(r.status == GUARD_DAMAGE for r in rows[start:k]):
                continue  # The parry itself: the shield was already down, so there is nothing to leave.
        if k is None:
            unfinished += 1
            continue
        raw, option = _EXIT_STATUS.get(rows[k].status, (f"status_{rows[k].status:#x}", "unknown"))
        blocked = any(r.status == GUARD_DAMAGE for r in rows[start:k])
        events.append(
            _event(
                "shield_exit", rows, start, k, k, option, raw,
                blocked=blocked, parried=False, follow_up=_follow_up(rows, k, raw),
            )  # fmt: skip
        )
    return events, unfinished


def _follow_up(rows: Sequence[PairedRow], k: int, raw: str) -> str | None:
    for j in range(k + 1, len(rows)):
        gap = _is_cut(rows[j - 1], rows[j], CUT_S)
        if gap or rows[j].t - rows[k].t > EXIT_WINDOW_S or rows[j].status in GUARD_STATUS:
            return None
        name = _EXIT_STATUS.get(rows[j].status, (raw,))[0]
        if name != raw:
            return name
    return None


# ----------------------------------------------------------------------------- records


@dataclass(frozen=True, slots=True)
class Hidden:
    """A stretch of one video where a label cannot be seen: a cut, a covered fighter, a glare.

    Telemetry knows what happened, but not what the camera showed. Times are video seconds.
    `side=None` hides the label for both fighters.
    """

    label: str
    start_s: float
    end_s: float
    side: Side | None = None

    def __post_init__(self) -> None:
        if self.label not in LABELS:
            raise ValueError(f"label must be one of {LABELS}, got {self.label!r}")
        if self.side is not None and self.side not in SIDES:
            raise ValueError(f"side must be left, right or None, got {self.side!r}")
        if not self.start_s <= self.end_s:
            raise ValueError("a hidden stretch must not end before it starts")

    def covers(self, label: str, side: Side, start: float, end: float) -> bool:
        return self.label == label and self.side in (None, side) and self.start_s <= end and start <= self.end_s


@dataclass(slots=True)
class PairedRender:
    """All masked records of one video."""

    spec: PairedMatchSpec
    frames: list[dict[str, Any]]
    events: list[dict[str, Any]]
    open_ledge_holds: int
    open_shields: int


def ingest_render(
    spec: PairedMatchSpec,
    telemetry: Mapping[int, Sequence[PairedRow]] | None = None,
    *,
    hidden: Iterable[Hidden] = (),
    columns: Mapping[str, str] | None = None,
    pictures: Sequence[float] | None = None,
    unstored_as_neutral: bool = False,
) -> PairedRender:
    """Masked frame and event records of one video, from telemetry alone. No video is opened.

    `pictures` are the times of the video's distinct pictures in seconds. With them, `picture` is
    the last one taken by the end of `state_frame`, so it cannot show the action. It is `None`
    where the camera was not running or skipped more than `PICTURE_AGE_S`.

    By default (`unstored_as_neutral=False`), frames where `row.stored is False` keep
    `labels["action"] = None`, `label_mask["action"] = False`, and `action_provenance = "missing"`.
    Passing `unstored_as_neutral=True` is an opt-in **sensitivity analysis only**: it fills
    neutral `{"command": 0, "stick_x": 0, "stick_y": 0}` with `action_provenance = "inferred_neutral"`
    while preserving raw `action_stored = False`. Observable state events (`ledge_option`,
    `shield_exit`) remain eligible for state-only labels independently of action storage.

    Positions and ledges are in world units, not pixels: `eval_m3.world_to_screen` projects them
    once somebody has labelled the ledges in this video.
    """
    validate_paired_splits([spec])
    if telemetry is None:
        telemetry = load_telemetry(spec.telemetry_path, spec.seat_to_side, columns=columns)
        if spec.labels_path is not None:
            telemetry = join_seat_labels(telemetry, spec.labels_path)
    hidden = list(hidden)
    if pictures is not None:
        pictures = [float(p) for p in pictures]
        if not all(map(math.isfinite, pictures)) or any(b <= a for a, b in zip(pictures, pictures[1:])):
            raise ValueError("picture times must be finite and rise")
    ledges = _world_ledges(telemetry)
    base = {
        "match_id": spec.match_id,
        "render_id": spec.render_id,
        "source_kind": spec.source_kind,
        "split": spec.split,
    }

    def picture(t: float) -> dict[str, Any] | None:
        i = bisect.bisect_right(pictures, t + 1e-6) - 1
        if i < 0 or t - pictures[i] > PICTURE_AGE_S:
            return None
        return {"index": i, "video_t": round(pictures[i], 4), "age_s": round(t - pictures[i], 4)}

    def record(row: PairedRow, before: PairedRow | None, known: Mapping[str, Any], decided: float) -> dict[str, Any]:
        pair = align_state_action([before], [row]) if before else []
        placed = row.x is not None and row.y is not None and row.status not in (None, DEAD_STATUS, STANDBY)
        labels = dict.fromkeys(LABELS)
        labels["fighter_pos"] = {"x": row.x, "y": row.y} if placed and row.in_play is not False else None
        labels["stage_ledges"] = ledges
        if pair and row.action is not None:
            labels["action"] = row.action
            action_provenance = "stored"
        elif pair and unstored_as_neutral and row.stored is False:
            labels["action"] = {"command": 0, "stick_x": 0, "stick_y": 0}
            action_provenance = "inferred_neutral"
        else:
            labels["action"] = None  # without prior state or stored input, keep masked
            action_provenance = "missing"
        labels |= known
        t = row.t + spec.time_offset_s
        for name in LABELS:
            if any(h.covers(name, row.side, t, decided + spec.time_offset_s) for h in hidden):
                labels[name] = None
                if name == "action":
                    action_provenance = "missing"
        return {
            **base,
            "frame": row.frame,
            "video_t": round(t, 4),
            "seat": row.seat,
            "screen_side": row.side,
            "state_frame": pair[0].state_frame if pair else None,
            "state": pair[0].state.state() if pair else None,
            "labels": labels,
            "label_mask": {name: labels[name] not in (None, "unknown") for name in LABELS},
            "action_stored": row.stored,
            "action_provenance": action_provenance,
            **({} if pictures is None else {"picture": picture(before.t + spec.time_offset_s) if pair else None}),
        }

    frames: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    unfinished = [0, 0]
    for rows in telemetry.values():
        place = {r.frame: i for i, r in enumerate(rows)}
        found: list[PairedEvent] = []
        for n, extract in enumerate((extract_ledge_options, extract_shield_exits)):
            some, unseen = extract(rows)
            found += some
            unfinished[n] += unseen
        known: dict[int, dict[str, str]] = {}
        for e in found:
            i = place[e.exit_frame]
            r = record(rows[i], rows[i - 1], {e.kind: e.option}, e.t_decided)
            seen = r["labels"][e.kind] is not None
            r["labels"][e.kind] = e.option if seen else "unknown"
            known.setdefault(e.exit_frame, {})[e.kind] = r["labels"][e.kind]
            events.append(
                {
                    "record": e.kind,
                    **r,
                    "start_frame": e.start_frame,
                    "decided_frame": e.decided_frame,
                    "start_video_t": round(e.t_start + spec.time_offset_s, 4),
                    "decided_video_t": round(e.t_decided + spec.time_offset_s, 4),
                    "raw": e.raw if seen else "hidden_in_video",
                    "meta": e.meta if seen else {},
                }
            )
        for i, row in enumerate(rows):
            frames.append(
                {"record": "frame", **record(row, rows[i - 1] if i else None, known.get(row.frame, {}), row.t)}
            )
    frames.sort(key=lambda r: (r["frame"], r["seat"]))
    events.sort(key=lambda r: (r["frame"], r["seat"]))
    return PairedRender(spec, frames, events, *unfinished)


def _world_ledges(telemetry: Mapping[int, Sequence[PairedRow]]) -> dict[str, list[float]] | None:
    """Both corners in world units, or `None` unless each was grabbed at least once in the match."""
    corners = [r.ledge for rows in telemetry.values() for r in rows if r.ledge]
    sides = {"left_ledge": [c for c in corners if c[0] < 0], "right_ledge": [c for c in corners if c[0] >= 0]}
    if not all(sides.values()):
        return None
    return {k: [statistics.median(c[i] for c in found) for i in (0, 1)] for k, found in sides.items()}


def sensitivity_summary(render: PairedRender) -> dict[str, Any]:
    """Side-by-side coverage keeping state-only, stored-action, and inferred-neutral metrics separate."""
    prov_frames = Counter(r["action_provenance"] for r in render.frames)
    has_pic = [r for r in render.frames if r.get("picture", True) is not None]
    out: dict[str, Any] = {
        "frames": {
            "total": len(render.frames),
            "action_provenance": {k: prov_frames[k] for k in ("stored", "inferred_neutral", "missing")},
            "usable_stored_action": sum(r["action_provenance"] == "stored" for r in has_pic),
            "usable_inferred_neutral": sum(r["action_provenance"] == "inferred_neutral" for r in has_pic),
            "usable_missing_action": sum(r["action_provenance"] == "missing" for r in has_pic),
        }
    }
    for kind in ("ledge_option", "shield_exit"):
        mine = [r for r in render.events if r["record"] == kind]
        by_class: dict[str, dict[str, int]] = {}
        for r in mine:
            cls = str(r["labels"][kind])
            bucket = by_class.setdefault(
                cls,
                {"total": 0, "state_only_usable": 0, "with_stored_action": 0, "with_inferred_neutral": 0},
            )
            bucket["total"] += 1
            pic_ok = r.get("picture", True) is not None
            state_ok = bool(r["label_mask"][kind]) and pic_ok
            if state_ok:
                bucket["state_only_usable"] += 1
                if r["action_provenance"] == "stored":
                    bucket["with_stored_action"] += 1
                elif r["action_provenance"] == "inferred_neutral":
                    bucket["with_inferred_neutral"] += 1
        out[kind] = {
            "total": len(mine),
            "state_only_usable": sum(b["state_only_usable"] for b in by_class.values()),
            "with_stored_action": sum(b["with_stored_action"] for b in by_class.values()),
            "with_inferred_neutral": sum(b["with_inferred_neutral"] for b in by_class.values()),
            "by_class": dict(sorted(by_class.items())),
        }
    return out


# ------------------------------------------------------------------------------ export


def export_paired_pilot(
    specs: Sequence[PairedMatchSpec],
    audits: Mapping[str, TimingAudit],
    out_dir: str | pathlib.Path,
    *,
    hidden: Mapping[str, Sequence[Hidden]] | None = None,
    columns: Mapping[str, str] | None = None,
    pictures: Mapping[str, Sequence[float]] | None = None,
    unstored_as_neutral: bool = False,
    human_only: bool = False,
) -> dict[str, Any]:
    """Write `manifest.jsonl`, `records.jsonl`, and `timing_audit.json`, and return the report.

    Every render needs an audit. One that failed is listed with its reasons but gives no records:
    labels at the wrong time are worse than none. Write under `data/`, which Git ignores.
    `pictures` holds each video's picture times, see `ingest_render`.
    `unstored_as_neutral` defaults to `False` (masked); set `True` only for opt-in sensitivity runs.
    Set `human_only=True` to refuse non-human/bot check matches such as `card-000258`.
    """
    specs = list(specs)
    validate_paired_splits(specs, human_only=human_only)
    hidden = hidden or {}
    names = {s.render_id for s in specs}
    if names != set(audits):
        raise ValueError(f"need exactly one timing audit per render; odd ones: {sorted(names ^ set(audits))}")
    pictures = pictures or {}
    for what, given in (("hidden", hidden), ("pictures", pictures)):
        if set(given) - names:
            raise ValueError(f"{what} names unknown renders {sorted(set(given) - names)}")
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, Any]] = []

    def records() -> Iterator[dict[str, Any]]:
        for spec in specs:
            entry = {
                "match_id": spec.match_id,
                "render_id": spec.render_id,
                "source_kind": spec.source_kind,
                "split": spec.split,
                "seat_to_side": {str(k): v for k, v in sorted(spec.seat_to_side.items())},
                "time_offset_s": spec.time_offset_s,
                "coordinates": "world",
                "ingest_version": INGEST_VERSION,
                "unstored_as_neutral": unstored_as_neutral,
                "timing_ok": audits[spec.render_id].ok,
            }
            manifest.append(entry)
            if not entry["timing_ok"]:
                continue
            seen = pictures.get(spec.render_id)
            render = ingest_render(
                spec,
                hidden=hidden.get(spec.render_id, ()),
                columns=columns,
                pictures=seen,
                unstored_as_neutral=unstored_as_neutral,
            )
            entry |= {
                "frames": len(render.frames),
                "labelled_frames": {n: sum(r["label_mask"][n] for r in render.frames) for n in LABELS},
                "actions_not_stored": sum(r["action_stored"] is False for r in render.frames),
                "open_ledge_holds": render.open_ledge_holds,
                "open_shields": render.open_shields,
                "sensitivity": sensitivity_summary(render),
            }
            if seen is not None:
                entry["frames_with_picture"] = sum(r["picture"] is not None for r in render.frames)
            for kind in ("ledge_option", "shield_exit"):
                mine = [r for r in render.events if r["record"] == kind]
                entry[kind] = dict(sorted(Counter(r["labels"][kind] for r in mine).items()))
            yield from render.events
            yield from render.frames

    count = write_jsonl(out / "records.jsonl", records())
    write_jsonl(out / "manifest.jsonl", manifest)
    report = {
        "ingest_version": INGEST_VERSION,
        "unstored_as_neutral": unstored_as_neutral,
        "records": count,
        "excluded": [e["render_id"] for e in manifest if not e["timing_ok"]],
        "renders": {name: audits[name].to_dict() for name in sorted(names)},
    }
    (out / "timing_audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
