"""Command-line interface for Smash Visual Language."""

from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np

from smash_vl.eval.metrics import report_timer
from smash_vl.eval.truth import TimerTruth, about_offset, fit_offset, parse_clock
from smash_vl.geometry import ScreenGeometry, iter_frames
from smash_vl.readers.timer import (
    DEFAULT_LAYOUT_PATH,
    TimerReader,
    examples,
    load_layout,
    observe_timer,
    region,
)
from smash_vl.schema import read_jsonl, write_jsonl


def _geometry_from_args(args: argparse.Namespace) -> ScreenGeometry:
    if getattr(args, "corners", None) and getattr(args, "crop", None):
        raise SystemExit("pass at most one of --corners or --crop")
    if getattr(args, "corners", None):
        return ScreenGeometry.from_corners_file(args.corners)
    if getattr(args, "crop", None):
        return ScreenGeometry.from_crop(args.crop)
    return ScreenGeometry.full()


def _steady(ref: TimerTruth, t: np.ndarray, offset: float, edge: float = 0.12) -> np.ndarray:
    known = ref.at(t, offset)
    return np.where((known == ref.at(t - edge, offset)) & (known == ref.at(t + edge, offset)), known, -1)


def _load_slices(args: argparse.Namespace, layout: dict, geom: ScreenGeometry):
    slices, chance = [], []
    for video, csv_path, second, shown, until in args.slice:
        ref = TimerTruth(csv_path)
        until_f = float(until)
        rois, times = [], []
        matrix = None
        away = None
        for n, t, picture in iter_frames(video):
            if t >= until_f:
                break
            if matrix is None:
                matrix = geom.roi_matrix(layout, picture.shape)
                corners = geom.resolve_corners(picture.shape)
                away = [
                    ScreenGeometry.from_corners(corners).roi_matrix(
                        {**layout, "roi": [layout["roi"][0] - dx, dy, *layout["roi"][2:]]}
                    )
                    for dx in (250, 500, 750, 1000)
                    for dy in (0, 150, 300, 450, 600)
                ]
            rois.append(region(picture, matrix, layout))
            times.append(t)
            if n % 20 == 0 and away is not None:
                chance.extend(region(picture, m, layout) for m in away)
        times_arr = np.array(times, dtype=float)
        slices.append(
            {
                "video": video,
                "ref": ref,
                "rois": rois,
                "t": times_arr,
                "half": times_arr >= until_f / 2.0,
                "offset": about_offset(ref, (second, shown)),
                "shown": (float(second), parse_clock(shown)),
                "got": np.zeros((len(times), 4)),
            }
        )
    return slices, chance


def cmd_calibrate_timer(args: argparse.Namespace) -> None:
    layout = load_layout(args.layout)
    geom = _geometry_from_args(args)
    slices, chance = _load_slices(args, layout, geom)

    def reader_without(half: bool | None) -> TimerReader:
        parts = []
        for s in slices:
            known = _steady(s["ref"], s["t"], s["offset"])
            use = np.flatnonzero((known >= 0) & (half is None or s["half"] != half))[:: args.thin]
            parts.append(examples([s["rois"][i] for i in use], known[use].tolist(), layout))
        return TimerReader(*(np.concatenate(p) for p in zip(*parts)), layout)

    for _ in range(3):
        for half in (False, True):
            reader = reader_without(half)
            for s in slices:
                for i in np.flatnonzero(s["half"] == half):
                    s["got"][i] = reader.measure(s["rois"][i])[:4]
        moved = 0.0
        for s in slices:
            old = s["offset"]
            s["offset"], s["explains"], s["low"], s["high"] = fit_offset(
                s["ref"], s["t"], s["got"][:, 0], old, reach=0.7
            )
            moved = max(moved, abs(old - s["offset"]))
        if moved < 0.03:
            break

    for s in slices:
        seen = int(s["got"][np.argmin(np.abs(s["t"] - s["shown"][0])), 0])
        if seen != s["shown"][1]:
            print(
                f"careful, {s['video']}: at {s['shown'][0]} s the reader says {seen} s, human {s['shown'][1]} s",
                file=sys.stderr,
            )

    for s in slices:
        known = _steady(s["ref"], s["t"], s["offset"])
        s["rows"] = np.column_stack([s["got"][:, 0] == known, s["got"][:, 1:]])[known >= 0]
    rows = np.concatenate([s["rows"] for s in slices])
    reader = reader_without(None)
    odd = np.array([reader.measure(r)[:4] for r in chance])
    right = rows[rows[:, 0] == 1]

    reader.score = float((np.quantile(right[:, 1], 0.02) + odd[:, 1].max()) / 2)
    reader.colon_score = float((np.quantile(right[:, 3], 0.02) + np.quantile(odd[:, 3], 0.99)) / 2)
    wrong = rows[(rows[:, 0] == 0) & (rows[:, 1] >= reader.score) & (rows[:, 3] >= reader.colon_score)]
    reader.margin = max(0.02, 1.25 * float(wrong[:, 2].max())) if len(wrong) else 0.02
    reader.save(args.model)

    out = []
    for s in slices:
        good, score, lead, colon = s["rows"].T
        taken = (score >= reader.score) & (lead >= reader.margin) & (colon >= reader.colon_score)
        out.append(
            {
                "video": s["video"],
                "pictures": len(s["t"]),
                "steady": len(good),
                "offset": round(s["offset"], 3),
                "offset_as_good": [round(s["low"], 3), round(s["high"], 3)],
                "right_before_limits": int(good.sum()),
                "accepted": int(taken.sum()),
                "accepted_wrong": int((taken & (good == 0)).sum()),
            }
        )
    print(
        json.dumps(
            {
                "other_half": out,
                "digit_pictures": np.bincount(reader.names, minlength=10).tolist(),
                "limits": {
                    "score": round(reader.score, 4),
                    "margin": round(reader.margin, 4),
                    "colon": round(reader.colon_score, 4),
                },
                "places_without_timer": len(chance),
                "of_them_accepted": sum(reader.read(r)["seconds"] is not None for r in chance),
            },
            indent=2,
        )
    )


def cmd_read_timer(args: argparse.Namespace) -> None:
    reader = TimerReader.load(args.model)
    geom = _geometry_from_args(args)
    begin = time.monotonic()
    n = write_jsonl(args.out, observe_timer(iter_frames(args.video), reader, geom))
    print(f"{n} pictures in {time.monotonic() - begin:.1f} s -> {args.out}")


def cmd_eval_timer(args: argparse.Namespace) -> None:
    rows = read_jsonl(args.rows)
    ref = TimerTruth(args.truth)
    offset = about_offset(ref, tuple(args.shows))
    how: str | dict = "one picture read by a person"
    if args.fit:
        part = [
            r
            for r in rows
            if args.fit[0] <= r["t"] < args.fit[1]
            and (r.get("value") if "field" in r else r.get("timer")) is not None
        ]
        vals = np.array([r.get("value") if "field" in r else r.get("timer") for r in part], dtype=int)
        offset, n, low, high = fit_offset(ref, [r["t"] for r in part], vals, offset)
        how = {"from_slice": args.fit, "explains": [n, len(part)], "as_good": [round(low, 3), round(high, 3)]}
    result = {"offset": round(offset, 3), "offset_from": how, **report_timer(rows, ref, offset, *args.test, gone=args.gone)}
    print(json.dumps(result, indent=2))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="smash-vl", description="Video-only Smash Ultimate observation pipeline.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_cal = sub.add_parser("calibrate-timer", help="Calibrate timer digit templates and thresholds.")
    p_cal.add_argument("model", help="Output .npz model path.")
    p_cal.add_argument("--corners", help="Switch webcam 4-corner file (ffmpeg perspective format).")
    p_cal.add_argument("--crop", help="Tournament overlay gameplay box: 'x,y,w,h'.")
    p_cal.add_argument("--layout", default=str(DEFAULT_LAYOUT_PATH), help="Timer layout JSON path.")
    p_cal.add_argument(
        "--slice",
        nargs=5,
        action="append",
        required=True,
        metavar=("VIDEO", "TRUTH_CSV", "SECOND", "M:SS", "UNTIL"),
    )
    p_cal.add_argument("--thin", type=int, default=3, help="Keep every n-th frame as an example.")

    p_read = sub.add_parser("read-timer", help="Run causal video-only timer reader -> JSONL.")
    p_read.add_argument("video", help="Input video path.")
    p_read.add_argument("model", help="Calibrated .npz model path.")
    p_read.add_argument("out", help="Output observations .jsonl path.")
    p_read.add_argument("--corners", help="Switch webcam 4-corner file.")
    p_read.add_argument("--crop", help="Tournament overlay gameplay box: 'x,y,w,h'.")

    p_eval = sub.add_parser("eval-timer", help="Evaluate timer JSONL against a ground-truth CSV.")
    p_eval.add_argument("rows", help="Observations .jsonl path.")
    p_eval.add_argument("truth", help="Ground-truth CSV path.")
    p_eval.add_argument("--shows", nargs=2, required=True, metavar=("SECOND", "M:SS"))
    p_eval.add_argument("--fit", type=float, nargs=2, metavar=("START", "END"))
    p_eval.add_argument("--test", type=float, nargs=2, required=True, metavar=("START", "END"))
    p_eval.add_argument("--gone", type=float, help="Video second after which no timer is shown.")

    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    {
        "calibrate-timer": cmd_calibrate_timer,
        "read-timer": cmd_read_timer,
        "eval-timer": cmd_eval_timer,
    }[args.cmd](args)


if __name__ == "__main__":
    main()
