"""Calibrate on DEV tournament clips, freeze, then score the whole causal pipeline.

    python -m smash_vl.eval.tournament_bench calibrate --dev DIR --models DIR
    python -m smash_vl.eval.tournament_bench score --clips DIR --models DIR --out DIR
    python -m smash_vl.eval.tournament_bench leave-one-out --dev DIR --out DIR

A clip folder holds `clips.json` (`[{"id", "video", "game": [start, end]}]`) and, per clip,
`ID_timer.csv` (`video_s,clock_s`), `ID_damage.csv` (`video_s,screen_side,damage_pct`; empty
or -1 is blank) and `ID_kos.csv` (`screen_side,t`). All of it stays out of Git.

Every video is decoded once, one frame at a time: all readers see the same frame and only
their rows are kept. `calibrate` records hashes of the models and of the reader code in
`frozen.json`; `score` refuses to run when either has changed since.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pathlib
import resource
import time
from typing import Any, Iterable, Iterator

import cv2
import numpy as np

from smash_vl.eval.damage_metrics import DamageTruth, report_damage
from smash_vl.eval.metrics import match_stock_losses, report_timer
from smash_vl.eval.truth import TimerTruth
from smash_vl.geometry import ScreenGeometry
from smash_vl.layouts import load_stock_layout, load_timer_layout
from smash_vl.readers import damage, stock_loss, stocks, timer
from smash_vl.schema import Observation, StockLossEvent, write_jsonl

cv2.setNumThreads(1)

FPS = 15.0  # enough for +-0.1 s labels, at a quarter of the work of 60 fps
TIMER_MODEL, DAMAGE_MODEL, FROZEN = "timer_clean_v1.npz", "damage_clean_v1.npz", "frozen.json"
READER_CODE = (
    "geometry.py",
    "schema.py",
    "readers/__init__.py",
    "readers/timer.py",
    "readers/damage.py",
    "readers/stocks.py",
    "readers/stock_loss.py",
    "readers/localize.py",
    "layouts",
)
Clip = dict[str, Any]


# ------------------------------------------------------------------------------ clips


def load_clips(folder: str | pathlib.Path) -> list[Clip]:
    folder = pathlib.Path(folder)
    clips = json.loads((folder / "clips.json").read_text(encoding="utf-8"))
    return [{**clip, "folder": folder, "path": folder / clip["video"]} for clip in clips]


def sampled_frames(
    path: str | pathlib.Path, fps: float = FPS, at: Iterable[float] | None = None
) -> Iterator[tuple[int, float, np.ndarray]]:
    """`(frame, t, bgr)` at about `fps`, or the first frame from each of the sorted times `at`.

    Frames in between are never converted or kept.
    """
    # One decoding thread: this shares a machine with other work.
    video = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    if not video.isOpened():
        raise FileNotFoundError(f"cannot open video: {path}")
    times = iter(at) if at is not None else None
    n, due = 0, 0.0 if times is None else next(times, np.inf)
    try:
        while due < np.inf and video.grab():
            t = video.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if t >= due - 1e-3:
                ok, picture = video.retrieve()
                if ok:
                    yield n, t, picture
                    if times is None:
                        due = max(due + 1.0 / fps, t)
                    else:
                        due = next((x for x in times if x > t + 1e-3), np.inf)
            n += 1
    finally:
        video.release()


class ClockTruth(TimerTruth):
    """Displayed match clock from sparse hand labels `(video_s, clock_s)`.

    The clock runs evenly, so between two labels each change of the whole second is known.
    Nothing is claimed before the first label or after the last one.
    """

    def __init__(self, path: str | pathlib.Path):
        with open(path, encoding="utf-8", newline="") as fh:
            labels = sorted((float(r["video_s"]), float(r["clock_s"])) for r in csv.DictReader(fh))
        if len(labels) < 2:
            raise ValueError(f"at least two clock labels are needed: {path}")
        t, seconds = [labels[0][0]], [int(labels[0][1])]
        for (t0, c0), (t1, c1) in zip(labels, labels[1:]):
            if not c1 < c0:
                raise ValueError(f"the clock must run down between {t0} and {t1}: {path}")
            for whole in range(int(np.ceil(c0)) - 1, int(np.floor(c1)), -1):
                t.append(t0 + (c0 - whole) * (t1 - t0) / (c0 - c1))
                seconds.append(whole - 1)
        t.append(labels[-1][0])
        seconds.append(int(labels[-1][1]))
        self.labels = np.array([row[0] for row in labels])
        self.t, self.seconds = np.array(t), np.array(seconds, dtype=int)


def load_kos(clip: Clip) -> list[tuple[str, float]]:
    with open(clip["folder"] / f"{clip['id']}_kos.csv", encoding="utf-8", newline="") as fh:
        return [(r["screen_side"], float(r["t"])) for r in csv.DictReader(fh)]


def _damage_labels(clip: Clip) -> dict[float, dict[str, int]]:
    """Steady numbers only: labels equal to the one before them on that side."""
    out: dict[float, dict[str, int]] = {}
    last: dict[str, str] = {}
    with open(clip["folder"] / f"{clip['id']}_damage.csv", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            side, text = r["screen_side"], r["damage_pct"].strip()
            if text not in ("", "-1") and last.get(side) == text:
                out.setdefault(float(r["video_s"]), {})[side] = int(float(text))
            last[side] = text
    return out


# ------------------------------------------------------------------------ calibration


def collect(clip: Clip) -> dict[str, Any]:
    """Small labelled crops of one DEV clip: timer at mid-second, steady damage, timer decoys."""
    geometry, layout = ScreenGeometry.full(), load_timer_layout("clean-1v1")
    ref, labels = ClockTruth(clip["folder"] / f"{clip['id']}_timer.csv"), _damage_labels(clip)
    middles = {round(float((a + b) / 2), 3): int(s) for a, b, s in zip(ref.t[1:], ref.t[2:], ref.seconds[1:])}
    out: dict[str, Any] = {"id": clip["id"], "rois": [], "seconds": [], "decoys": [], "crops": [], "percents": []}
    wanted = sorted({*middles, *labels})
    left = iter(wanted)
    due = next(left, None)
    for _, t, picture in sampled_frames(clip["path"], at=wanted):
        # One picture can serve several times that fall between two frames.
        while due is not None and due <= t + 1e-3:
            _collect_one(out, picture, due, middles, labels, geometry, layout)
            due = next(left, None)
    return out


def _collect_one(out, picture, due, middles, labels, geometry, layout) -> None:
    if due in middles:
        out["rois"].append(timer.region(picture, geometry.roi_matrix(layout, picture.shape), layout).astype(np.float16))
        out["seconds"].append(middles[due])
        if len(out["rois"]) % 8 == 0:
            x, y, w, h = layout["roi"]
            for dx in (250, 500, 750, 1000):
                for dy in (0, 300, 600):
                    away = {**layout, "roi": [x - dx, y - 20 + dy, w, h]}
                    roi = timer.region(picture, geometry.roi_matrix(away, picture.shape), layout)
                    out["decoys"].append(roi.astype(np.float16))
    for side, percent in labels.get(due, {}).items():
        box = damage.side_layout(damage.CLEAN_DAMAGE_LAYOUT, side)
        out["crops"].append(damage.crop_side(picture, geometry.roi_matrix(box, picture.shape), box))
        out["percents"].append(percent)


def _timer_reader(parts: list[dict[str, Any]]) -> timer.TimerReader:
    layout = load_timer_layout("clean-1v1")
    found = [timer.examples((r.astype(np.float32) for r in p["rois"]), p["seconds"], layout) for p in parts]
    return timer.TimerReader(*(np.concatenate(x) for x in zip(*found)), layout, model_version="timer-clean-v1")


def fit_timer(parts: list[dict[str, Any]]) -> tuple[timer.TimerReader, dict[str, Any]]:
    """Templates from all clips; limits from reading each clip with the templates of the others."""
    rows = []
    for held in parts:
        others = [p for p in parts if p is not held] or parts
        reader = _timer_reader(others)
        for roi, seconds in zip(held["rois"], held["seconds"]):
            got, score, margin, colon, _ = reader.measure(roi.astype(np.float32))
            rows.append((got == seconds, score, margin, colon))
    good = np.array([r[1:] for r in rows if r[0]])
    reader = _timer_reader(parts)
    decoys = np.array([reader.measure(roi.astype(np.float32))[1:4] for p in parts for roi in p["decoys"]])
    # Half way between the weakest real timers and the strongest places that are no timer.
    reader.score = float((np.quantile(good[:, 0], 0.02) + decoys[:, 0].max()) / 2)
    reader.colon_score = float((np.quantile(good[:, 2], 0.02) + np.quantile(decoys[:, 2], 0.99)) / 2)
    wrong = [m for ok, s, m, c in rows if not ok and s >= reader.score and c >= reader.colon_score]
    reader.margin = max(0.02, 1.25 * max(wrong, default=0.0))
    return reader, {
        "pictures": len(rows),
        "right_from_other_clips": int(sum(r[0] for r in rows)),
        "decoys": len(decoys),
        "limits": {k: round(getattr(reader, k), 4) for k in ("score", "margin", "colon_score")},
    }


def fit_damage(parts: list[dict[str, Any]]) -> tuple[damage.GlyphDamageReader, dict[str, Any]]:
    crops = [crop for p in parts for crop in p["crops"]]
    percents = [percent for p in parts for percent in p["percents"]]
    reader = damage.GlyphDamageReader(*damage.glyph_templates(crops, percents))
    digits = [d for n in percents for d in damage.split_percent(n) if d is not None]
    return reader, {
        "crops": len(crops),
        "digits_0_to_9": np.bincount(digits, minlength=10).tolist(),
        "limits": {k: getattr(reader, k) for k in reader.LIMITS},
    }


def _hashes(models: pathlib.Path) -> dict[str, str]:
    root = pathlib.Path(__file__).resolve().parents[1]
    code = hashlib.sha256()
    for name in READER_CODE:
        path = root / name
        for file in sorted(path.rglob("*")) if path.is_dir() else [path]:
            if file.suffix in (".py", ".json"):
                code.update(file.relative_to(root).as_posix().encode() + file.read_bytes())
    return {
        "reader_code": code.hexdigest(),
        **{name: hashlib.sha256((models / name).read_bytes()).hexdigest() for name in (TIMER_MODEL, DAMAGE_MODEL)},
    }


def calibrate(parts: list[dict[str, Any]], models: pathlib.Path) -> dict[str, Any]:
    models.mkdir(parents=True, exist_ok=True)
    timer_reader, timer_info = fit_timer(parts)
    damage_reader, damage_info = fit_damage(parts)
    timer_reader.save(models / TIMER_MODEL)
    damage_reader.save(models / DAMAGE_MODEL)
    info = {"clips": [p["id"] for p in parts], "fps": FPS, "timer": timer_info, "damage": damage_info}
    (models / FROZEN).write_text(json.dumps({**info, "sha256": _hashes(models)}, indent=2), encoding="utf-8")
    return info


# --------------------------------------------------------------------------- pipeline


def run_pipeline(
    frames: Iterable[tuple[int, float, np.ndarray]],
    timer_reader: timer.TimerReader,
    damage_reader: damage.DamageBackend,
    source_id: str | None = None,
) -> tuple[list[Observation], list[StockLossEvent], stock_loss.StockLossDetector]:
    """All readers and the fusion in one causal pass. Holds one frame at a time."""
    geometry = ScreenGeometry.full()
    now: list[tuple[int, float, np.ndarray]] = []

    def relay() -> Iterator[tuple[int, float, np.ndarray]]:
        while True:
            yield now[0]

    clock = timer.observe_timer(relay(), timer_reader, geometry, source_id=source_id)
    percent = damage.observe_damage(relay(), damage_reader, geometry, source_id=source_id)
    icons = stocks.StockReader(geometry, layout=load_stock_layout("clean-1v1"), source_id=source_id)
    signals = [
        stock_loss.SplashSignalDetector(geometry, source_id=source_id),
        stock_loss.GameEndDetector(geometry, need=3, source_id=source_id),
    ]
    detector = stock_loss.StockLossDetector()
    rows: list[Observation] = []
    events: list[StockLossEvent] = []
    for frame in frames:
        now[:] = [frame]
        fresh = [next(clock), next(percent), next(percent), *icons.push(*frame), *(s.push(*frame) for s in signals)]
        for row in fresh:
            events += detector.push(row)
        rows += fresh
    return rows, events + detector.flush(), detector


def _runs(rows: list[Observation], name: str) -> list[list[float]]:
    out: list[list[float]] = []
    for r in rows:
        if r.field == name and r.value:
            if out and r.t - out[-1][1] < 0.5:
                out[-1][1] = r.t
            else:
                out.append([r.t, r.t])
    return out


def score_clip(clip: Clip, models: pathlib.Path, out: pathlib.Path, hold_s: float = 0.25) -> dict[str, Any]:
    begin = time.monotonic()
    rows, events, detector = run_pipeline(
        sampled_frames(clip["path"]),
        timer.TimerReader.load(models / TIMER_MODEL),
        damage.DamageReader.load(models / DAMAGE_MODEL),
        source_id=clip["id"],
    )
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / f"{clip['id']}_rows.jsonl", rows)
    write_jsonl(out / f"{clip['id']}_events.jsonl", events)

    start, end = clip["game"]
    ref = ClockTruth(clip["folder"] / f"{clip['id']}_timer.csv")
    truth = DamageTruth(clip["folder"] / f"{clip['id']}_damage.csv", hold_s=hold_s)
    dicts = [r.to_dict() for r in rows if r.field in ("timer", "damage_pct")]
    ticks = [r for r in dicts if r["field"] == "timer"]
    at_labels = [r for r in ticks if ((r["t"] >= ref.labels) & (r["t"] < ref.labels + hold_s)).any()]
    kos = load_kos(clip)
    damage_report = report_damage(dicts, truth, 0.0, start, end + 1.0)
    # The report counts every hint of a blank. These are the ones the tracker stood by.
    damage_report["blank_display"]["confirmed_blank_while_displayed"] = sum(
        r.status == "blank" and start <= r.t < end + 1.0 and int(truth.at(r.screen_side, r.t)) >= 0
        for r in rows
        if r.field == "damage_pct"
    )
    return {
        "id": clip["id"],
        "game": [start, end],
        "timer": report_timer(ticks, ref, 0.0, start, end),
        "timer_near_labels": report_timer(at_labels, ref, 0.0, start, end)["timer"],
        "damage": damage_report,
        "stock_losses": match_stock_losses([(e.screen_side, e.t) for e in events], kos),
        "truth_kos": kos,
        "events": [
            {
                "screen_side": e.screen_side,
                "t": e.t,
                "decided_t": e.decided_t,
                "stocks": [e.stocks_before, e.stocks_after],
                "strength": e.meta["strength"],
                "evidence": e.evidence,
            }
            for e in events
        ],
        "rejected": detector.rejected,
        "splash_runs": _runs(rows, "stock_splash"),
        "game_end_runs": _runs(rows, "game_end"),
        "frames": len(ticks),
        "seconds_taken": round(time.monotonic() - begin, 1),
        "peak_ram_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
    }


def summary(results: list[dict[str, Any]]) -> str:
    """Markdown tables with one line per clip."""

    def pct(x: float | None) -> str:
        return "n/a" if x is None else f"{100 * x:.1f}%"

    lines = ["| Clip | Timer pictures | Coverage | Exact | Off at a change | Wrong |", "|---|---|---|---|---|---|"]
    for r in results:
        for name, section, n in (
            (r["id"], r["timer"]["timer"], r["timer"]["match_pictures"]),
            (f"{r['id']}, near labels", r["timer_near_labels"], None),
        ):
            n = n if n is not None else round(section["read"] / section["coverage"]) if section["coverage"] else 0
            lines.append(
                f"| {name} | {n} | {pct(section['coverage'])} | {pct(section['exact_on_answered'])} "
                f"| {section['off_only_at_a_change']} | {section['wrong']} |"
            )
    lines += [
        "",
        "| Clip | Damage | Samples | Coverage | Exact on answered | Wrong | Repeat-last exact, all samples | Reader exact, all samples |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        d = r["damage"]
        for name, s in (("all", d["overall"]), *d["by_damage"].items()):
            lines.append(
                f"| {r['id']} | {name} | {s['samples']} | {pct(s['coverage'])} | {pct(s['exact_on_answered'])} "
                f"| {s['wrong']} | {pct(s['repeat_last']['exact_on_all'])} | {pct(s['exact_on_all'])} |"
            )
    lines += ["", "| Clip | Blank samples | False reads | Said blank | Hint of blank while displayed | Confirmed blank while displayed |", "|---|---|---|---|---|---|"]
    for r in results:
        b = r["damage"]["blank_display"]
        lines.append(
            f"| {r['id']} | {b['samples']} | {b['false_reads']} | {b['said_blank']} | {b['blank_while_displayed']} "
            f"| {b['confirmed_blank_while_displayed']} |"
        )
    lines += [
        "",
        "| Clip | Tolerance | Found | Extra | Missed | Precision | Recall | F1 | Median error | Wrong side |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        for tol, m in r["stock_losses"].items():
            lines.append(
                f"| {r['id']} | {tol} | {m['tp']} | {m['fp']} | {m['fn']} | {m['precision']:.2f} | {m['recall']:.2f} "
                f"| {m['f1']:.2f} | {m['median_abs_err_s']} s | {m['wrong_side_count']} |"
            )
    return "\n".join(lines) + "\n"


def _finish(results: list[dict[str, Any]], out: pathlib.Path) -> None:
    (out / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    (out / "summary.md").write_text(summary(results), encoding="utf-8")
    print(summary(results))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("calibrate", help="Fit the models on DEV clips and freeze them.")
    p.add_argument("--dev", type=pathlib.Path, required=True)
    p.add_argument("--models", type=pathlib.Path, required=True)
    p = sub.add_parser("score", help="Run the frozen pipeline over a clip folder.")
    p.add_argument("--clips", type=pathlib.Path, required=True)
    p.add_argument("--models", type=pathlib.Path, required=True)
    p.add_argument("--out", type=pathlib.Path, required=True)
    p.add_argument("--once", action="store_true", help="Refuse if this output folder already holds results.")
    p = sub.add_parser("leave-one-out", help="Score each DEV clip with models fitted on the others.")
    p.add_argument("--dev", type=pathlib.Path, required=True)
    p.add_argument("--out", type=pathlib.Path, required=True)
    p.add_argument("--only", help="Score just this clip id, so that clips can run side by side.")
    args = ap.parse_args(argv)

    if args.cmd == "calibrate":
        print(json.dumps(calibrate([collect(c) for c in load_clips(args.dev)], args.models), indent=2))
    elif args.cmd == "score":
        if args.once and (args.out / "results.json").exists():
            raise SystemExit(f"{args.out} already holds results: held-out clips are scored once")
        frozen = json.loads((args.models / FROZEN).read_text(encoding="utf-8"))["sha256"]
        if frozen != _hashes(args.models):
            raise SystemExit("models or reader code changed since they were frozen; calibrate again")
        _finish([score_clip(c, args.models, args.out) for c in load_clips(args.clips)], args.out)
    else:
        clips = load_clips(args.dev)
        parts = [collect(c) for c in clips]
        results = []
        for clip in clips:
            if args.only and clip["id"] != args.only:
                continue
            models = args.out / f"without_{clip['id']}"
            calibrate([p for p in parts if p["id"] != clip["id"]], models)
            results.append(score_clip(clip, models, args.out))
        _finish(results, args.out)


if __name__ == "__main__":
    main()
