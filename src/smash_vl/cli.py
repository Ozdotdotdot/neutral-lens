"""Command-line interface for Smash Visual Language."""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
import re
import sys
import time

import numpy as np

from smash_vl.coach import (
    answer_question,
    apply_side_names,
    format_answer,
    format_coaching_json,
    format_coaching_markdown,
    normalize_side_names,
    render_html,
    summarize_vod,
)
from smash_vl.coach.evidence import Side
from smash_vl.dataset import DatasetConfig, VodEntry, build_dataset
from smash_vl.dataset.builder import _VOD_ID
from smash_vl.eval.damage_metrics import DamageTruth, report_damage
from smash_vl.eval.metrics import match_stock_losses, report_timer
from smash_vl.eval.truth import TimerTruth, about_offset, fit_offset, parse_clock
from smash_vl.geometry import ScreenGeometry, iter_frames
from smash_vl.layouts import load_stock_layout, load_timer_layout
from smash_vl.readers.broadcast_profile import infer_broadcast_profile
from smash_vl.readers.damage import (
    DamageReader,
    PaddleOcrDamageBackend,
    observe_damage,
)
from smash_vl.readers.localize import localize_video
from smash_vl.readers.stock_loss import (
    GameEndDetector,
    SplashSignalDetector,
    StockLossDetector,
    format_stock_loss_report,
    merge_observations,
)
from smash_vl.readers.stocks import DEFAULT_STOCK_LAYOUT, StockReader, observe_stocks
from smash_vl.readers.timer import (
    DEFAULT_LAYOUT_PATH,
    TimerReader,
    examples,
    observe_timer,
    region,
)
from smash_vl.schema import Observation, read_jsonl, write_jsonl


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
    layout = load_timer_layout(args.layout)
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
    n = write_jsonl(args.out, observe_timer(iter_frames(args.video), reader, geom, source_id=args.video))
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


def cmd_read_damage(args: argparse.Namespace) -> None:
    if args.backend == "paddleocr":
        reader = PaddleOcrDamageBackend()
    else:
        if not args.model:
            raise SystemExit("--model is required for the template damage backend")
        reader = DamageReader.load(args.model)
    geom = _geometry_from_args(args)
    begin = time.monotonic()
    n = write_jsonl(args.out, observe_damage(iter_frames(args.video), reader, geom, source_id=args.video))
    print(f"{n} rows in {time.monotonic() - begin:.1f} s -> {args.out}")


def cmd_eval_damage(args: argparse.Namespace) -> None:
    rows = read_jsonl(args.rows)
    truth = DamageTruth(args.truth, hold_s=args.hold_s)
    result = report_damage(rows, truth, args.offset, *args.test)
    print(json.dumps(result, indent=2))


def cmd_read_stocks(args: argparse.Namespace) -> None:
    geom = _geometry_from_args(args)
    layout = load_stock_layout(args.layout) if args.layout else DEFAULT_STOCK_LAYOUT
    begin = time.monotonic()
    n = write_jsonl(
        args.out,
        observe_stocks(iter_frames(args.video), geom, layout=layout, source_id=args.video),
    )
    print(f"{n} rows in {time.monotonic() - begin:.1f} s -> {args.out}")


def cmd_detect_kos(args: argparse.Namespace) -> None:
    geom = _geometry_from_args(args)
    stock_layout = load_stock_layout(args.layout) if args.layout else DEFAULT_STOCK_LAYOUT
    detector = StockLossDetector()

    if args.obs:
        streams = ([Observation.from_dict(r) for r in read_jsonl(p)] for p in args.obs)
        events = list(detector.process_stream(merge_observations(*streams)))
    else:
        if not args.video:
            raise SystemExit("pass either a VIDEO or --obs JSONL files")
        stock_reader = StockReader(geom, layout=stock_layout, source_id=args.video)
        splash = SplashSignalDetector(geom, source_id=args.video) if not args.no_signals else None
        game_end = GameEndDetector(geom, need=3, source_id=args.video) if not args.no_signals else None
        dmg_stream = None
        if args.damage_model:
            dmg_reader = DamageReader.load(args.damage_model)
            dmg_stream = observe_damage(iter_frames(args.video), dmg_reader, geom, source_id=args.video)
            # Single-pass video iteration with damage + stocks + signals in time order
            stock_obs: list[Observation] = []
            for n, t, img in iter_frames(args.video):
                stock_obs.extend(stock_reader.push(n, t, img))
                if splash is not None:
                    stock_obs.append(splash.push(n, t, img))
                if game_end is not None:
                    stock_obs.append(game_end.push(n, t, img))
            events = list(detector.process_stream(merge_observations(stock_obs, dmg_stream)))
        else:
            events = []
            for n, t, img in iter_frames(args.video):
                for obs in stock_reader.push(n, t, img):
                    events.extend(detector.push(obs))
                if splash is not None:
                    events.extend(detector.push(splash.push(n, t, img)))
                if game_end is not None:
                    events.extend(detector.push(game_end.push(n, t, img)))
            events.extend(detector.flush())

    if args.out:
        write_jsonl(args.out, events)
    report = format_stock_loss_report(events, clip_pre_s=args.clip_pre, clip_post_s=args.clip_post, fmt=args.fmt)
    if args.report:
        with open(args.report, "w", encoding="utf-8") as fh:
            fh.write(report)
    else:
        print(report, end="")


def cmd_eval_kos(args: argparse.Namespace) -> None:
    pred_rows = read_jsonl(args.events)
    pred = [(str(r["screen_side"]), float(r["t"])) for r in pred_rows]
    truth: list[tuple[str, float]] = []
    with open(args.truth, encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            truth.append((str(row["screen_side"]), float(row["t"]) + args.offset))
    result = match_stock_losses(pred, truth, tolerances_s=tuple(args.tol))
    print(json.dumps(result, indent=2))


def cmd_localize(args: argparse.Namespace) -> None:
    res = localize_video(args.video, samples=args.samples)
    box = res.meta.get("box")
    crop_flag = ",".join(f"{v:.2f}" for v in box) if box is not None else None
    payload = {
        "mode": res.mode,
        "crop_box": list(res.crop_box) if res.crop_box is not None else None,
        "crop_arg": crop_flag,
        "scale": res.scale,
        "confidence": res.confidence,
        "frames_sampled": res.frames_sampled,
        "frames_agreed": res.frames_agreed,
        "why": res.why,
        "model_version": res.model_version,
    }
    print(json.dumps(payload, indent=2))
    if res.mode == "unknown":
        raise SystemExit(1)


def cmd_profile_broadcast(args: argparse.Namespace) -> None:
    profile = infer_broadcast_profile(
        args.video,
        samples=args.samples,
        crop=args.crop,
        localize_samples=args.localize_samples,
        start_s=args.start_s,
        end_s=args.end_s,
        preview_out=args.preview,
        max_mad=args.max_mad,
        perimeter_only=not args.allow_interior,
    )
    if args.out:
        profile.save(args.out)
    print(json.dumps(profile.to_dict(), indent=2))


def cmd_build_dataset(args: argparse.Namespace) -> None:
    cfg = DatasetConfig(
        timer_model=args.timer_model,
        damage_model=args.damage_model,
        m3_model=args.m3_model,
        m3_min_score=args.m3_min_score,
        broadcast_profile=args.broadcast_profile,
        target_fps=None if args.target_fps <= 0 else args.target_fps,
        use_stocks=not args.no_stocks,
        use_signals=not args.no_signals,
        gap_s=args.gap_s,
        min_game_s=args.min_game_s,
        localize_samples=args.localize_samples,
        min_free_gb=args.min_free_gb,
        delete_video_after=args.delete_video_after,
    )
    manifest = build_dataset(args.manifest, args.out_dir, cfg, overwrite=args.overwrite)
    summary = {k: manifest[k] for k in ("total_vods", "succeeded", "failed", "skipped_unlocalized", "total_games", "total_kos", "total_gameplay_hours", "errors") if k in manifest}
    print(json.dumps(summary, indent=2))


def _sanitize_vod_id(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw).lstrip(".").strip("_")[:128]
    return cleaned if cleaned and _VOD_ID.fullmatch(cleaned) else "match"


def _side_names_from_args(args: argparse.Namespace) -> dict[Side, str] | None:
    raw: dict[Side, str] = {}
    left = getattr(args, "left_name", None)
    right = getattr(args, "right_name", None)
    if left:
        raw["left"] = left
    if right:
        raw["right"] = right
    return normalize_side_names(raw)


def _render_summary(summary, fmt: str, *, side_names: dict[Side, str] | None = None) -> str:
    if fmt == "json":
        return format_coaching_json(summary)
    if fmt == "html":
        return render_html(summary, side_names=side_names)
    return format_coaching_markdown(summary, side_names=side_names)


def _format_answer(ans, fmt: str, *, side_names: dict[Side, str] | None = None) -> str:
    return format_answer(ans, fmt, side_names=side_names)


def cmd_coach(args: argparse.Namespace) -> None:
    summary = summarize_vod(args.vod_dir)
    side_names = _side_names_from_args(args)
    if args.ask:
        text = _format_answer(answer_question(summary, args.ask), args.fmt, side_names=side_names)
    else:
        text = _render_summary(summary, args.fmt, side_names=side_names)
    if args.out:
        out_path = pathlib.Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text, encoding="utf-8")
    else:
        print(text, end="")


def cmd_propose_inputs(args: argparse.Namespace) -> None:
    """Video-only Pillar 2 CLI: run M3 tracking + inverse-dynamics ONNX -> ActionProposal/Abstention JSONL."""
    from smash_vl.m3.inverse_dynamics import ProposalModel, VideoPlacement, propose_from_video
    from smash_vl.readers.broadcast_profile import BroadcastProfile
    from smash_vl.readers.learned_tracking import HybridTrackingReader, LearnedDetector

    exclude_zones = ()
    geom = _geometry_from_args(args)
    if args.broadcast_profile:
        prof = BroadcastProfile.load(args.broadcast_profile)
        exclude_zones = prof.exclude_zones
        if not args.crop and not args.corners and prof.mode in ("full", "crop", "overlay"):
            geom = prof.geometry()
    det = LearnedDetector.from_onnx(args.m3_model, min_score=args.m3_min_score)
    reader = HybridTrackingReader(geom, fighters=det, stage=det, exclude_zones=exclude_zones)
    model = ProposalModel.from_onnx(args.proposal_model)
    source_id = args.source_id or _sanitize_vod_id(pathlib.Path(args.video).stem)
    placement = VideoPlacement(ledge_x=args.ledge_x)
    vp = propose_from_video(
        args.video,
        reader,
        model,
        source_id=source_id,
        sample_fps=args.sample_fps,
        placement=placement,
        top_k=args.top_k,
    )
    out_summary = vp.summary()
    if args.out:
        out_path = pathlib.Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_summary["written_rows"] = vp.write(out_path)
    print(json.dumps(out_summary, indent=2))


def cmd_analyze(args: argparse.Namespace) -> None:
    if args.corners and args.crop:
        raise SystemExit("pass at most one of --corners or --crop")
    if args.fmt == "all" and args.out:
        raise SystemExit("--out cannot be used with --fmt all; use --out-dir instead")
    video_path = pathlib.Path(args.video)
    vod_id = args.vod_id if args.vod_id is not None else _sanitize_vod_id(video_path.stem)
    try:
        entry = VodEntry(
            vod_id=vod_id,
            path_or_url=str(args.video),
            crop=args.crop,
            corners=args.corners,
            layout=args.layout,
        )
        cfg = DatasetConfig(
            timer_model=args.timer_model,
            damage_model=args.damage_model,
            m3_model=args.m3_model,
            m3_min_score=args.m3_min_score,
            broadcast_profile=args.broadcast_profile,
            target_fps=None if args.target_fps <= 0 else args.target_fps,
            use_stocks=not args.no_stocks,
            use_signals=not args.no_signals,
            localize_samples=args.localize_samples,
        )
    except ValueError as err:
        raise SystemExit(str(err)) from None

    out_dir = pathlib.Path(args.out_dir) if args.out_dir else pathlib.Path("neutral_lens_out") / vod_id
    build_dataset([entry], out_dir, cfg, overwrite=args.overwrite)
    vod_dir = out_dir / "vods" / vod_id
    meta_path = vod_dir / "vod_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    if meta.get("status") != "ok":
        status = meta.get("status", "failed")
        reason = meta.get("error") or "unknown error"
        raise SystemExit(f"analyze failed ({status}): {reason}")

    summary = summarize_vod(vod_dir)
    side_names = _side_names_from_args(args)
    if args.fmt == "all":
        md_path = vod_dir / "coaching.md"
        html_path = vod_dir / "coaching.html"
        json_path = vod_dir / "coaching.json"
        md_path.write_text(format_coaching_markdown(summary, side_names=side_names), encoding="utf-8")
        html_path.write_text(render_html(summary, side_names=side_names), encoding="utf-8")
        json_path.write_text(format_coaching_json(summary), encoding="utf-8")
        wins = {side: sum(g.winner == side for g in summary.counted) for side in ("left", "right")}
        kos = sum(p.stocks_lost for p in summary.profiles.values())
        lines = [
            apply_side_names(
                f"Analyzed `{summary.vod_id}`: {len(summary.counted)} game(s), {kos} stock loss(es) "
                f"(left won {wins['left']}, right won {wins['right']}).",
                side_names,
            ),
        ]
        if summary.neutral.coverage_ok and summary.neutral.total_openings > 0:
            nl, nr = summary.neutral.sides["left"], summary.neutral.sides["right"]
            lines.append(
                apply_side_names(
                    f"Neutral openings: left {nl.openings_won} "
                    f"({100 * (nl.neutral_win_share or 0):.0f}%), right {nr.openings_won} "
                    f"({100 * (nr.neutral_win_share or 0):.0f}%).",
                    side_names,
                )
            )
        if summary.stage_control.available:
            cov = summary.stage_control.zones
            lines.append(
                apply_side_names(
                    f"Stage control: tracked left {100 * cov['left'].coverage:.0f}%, "
                    f"right {100 * cov['right'].coverage:.0f}%.",
                    side_names,
                )
            )
        if summary.ledge is not None:
            n_ledge = sum(len(p.departures) for p in summary.ledge.values())
            lines.append(f"Ledge departures: {n_ledge} event(s).")
        lines += [
            f"  markdown: {md_path}",
            f"  html:     {html_path}",
            f"  json:     {json_path}",
        ]
        print("\n".join(lines))
        if args.ask:
            print()
            print(_format_answer(answer_question(summary, args.ask), "markdown", side_names=side_names), end="")
        return

    text = (
        _format_answer(answer_question(summary, args.ask), args.fmt, side_names=side_names)
        if args.ask
        else _render_summary(summary, args.fmt, side_names=side_names)
    )
    if args.out:
        out_path = pathlib.Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text, encoding="utf-8")
    else:
        print(text, end="")


def _add_geometry_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--corners", help="Switch webcam 4-corner file (ffmpeg perspective format).")
    parser.add_argument("--crop", help="Tournament overlay gameplay box: 'x,y,w,h'.")


def _add_side_name_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--left-name",
        default=None,
        help="Optional display-only label for the left HUD side in Markdown/HTML/Q&A output (never saved to dataset files).",
    )
    parser.add_argument(
        "--right-name",
        default=None,
        help="Optional display-only label for the right HUD side in Markdown/HTML/Q&A output (never saved to dataset files).",
    )


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="neutral-lens",
        description="Watch the match. See who won neutral and why. Video-only Smash Ultimate pipeline.",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_an = sub.add_parser(
        "analyze",
        help="Analyze a single match video end-to-end and write grounded coaching reports (Markdown, HTML, JSON).",
    )
    p_an.add_argument("video", help="Local video path to analyze.")
    p_an.add_argument(
        "-o",
        "--out-dir",
        default=None,
        help="Output dataset/report directory (default: ./neutral_lens_out/<vod_id>).",
    )
    p_an.add_argument(
        "--vod-id",
        default=None,
        help="Sanitized match identifier for outputs (default: derived safely from video filename stem).",
    )
    p_an.add_argument("--m3-model", default=None, help="Optional ONNX joint/stage/fighter detector for M3 tracking.")
    p_an.add_argument("--m3-min-score", type=float, default=0.30, help="Minimum detection score for M3 ledges (default: 0.30).")
    p_an.add_argument("--broadcast-profile", default=None, help="Optional BroadcastProfile JSON (reusable crop + overlay exclusion zones).")
    p_an.add_argument("--timer-model", default=None, help="Optional calibrated TimerReader .npz path.")
    p_an.add_argument("--damage-model", default=None, help="Optional calibrated DamageReader .npz path.")
    p_an.add_argument("--target-fps", type=float, default=15.0, help="Target sampling FPS (<=0 reads every frame).")
    p_an.add_argument("--no-stocks", action="store_true", help="Disable self-templated stock counter.")
    p_an.add_argument("--no-signals", action="store_true", help="Disable splash and GAME! detectors.")
    p_an.add_argument("--localize-samples", type=int, default=40, help="Frames to sample for automatic HUD localization.")
    _add_geometry_args(p_an)
    p_an.add_argument("--layout", default="clean-1v1", help="HUD layout name (default: clean-1v1).")
    p_an.add_argument(
        "--fmt",
        choices=("markdown", "json", "html", "all"),
        default="all",
        help="Output report format; 'all' writes coaching.{md,html,json} into <out-dir>/vods/<vod_id>/.",
    )
    p_an.add_argument("--out", default=None, help="Optional output file path when --fmt is not 'all'.")
    p_an.add_argument("--ask", default=None, help="Optional coaching question to answer on the analyzed match.")
    _add_side_name_args(p_an)
    p_an.add_argument("--overwrite", action="store_true", help="Reprocess even if <out-dir>/vods/<vod_id>/ already succeeded.")

    p_cal = sub.add_parser("calibrate-timer", help="Calibrate timer digit templates and thresholds.")
    p_cal.add_argument("model", help="Output .npz model path.")
    _add_geometry_args(p_cal)
    p_cal.add_argument("--layout", default=str(DEFAULT_LAYOUT_PATH), help="Layout name (e.g. 'clean-1v1', 'webcam-timer') or JSON path.")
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
    _add_geometry_args(p_read)

    p_eval = sub.add_parser("eval-timer", help="Evaluate timer JSONL against a ground-truth CSV.")
    p_eval.add_argument("rows", help="Observations .jsonl path.")
    p_eval.add_argument("truth", help="Ground-truth CSV path.")
    p_eval.add_argument("--shows", nargs=2, required=True, metavar=("SECOND", "M:SS"))
    p_eval.add_argument("--fit", type=float, nargs=2, metavar=("START", "END"))
    p_eval.add_argument("--test", type=float, nargs=2, required=True, metavar=("START", "END"))
    p_eval.add_argument("--gone", type=float, help="Video second after which no timer is shown.")

    p_rdmg = sub.add_parser("read-damage", help="Run causal video-only damage %% reader -> JSONL.")
    p_rdmg.add_argument("video", help="Input video path.")
    p_rdmg.add_argument("out", help="Output observations .jsonl path.")
    p_rdmg.add_argument("--model", help="Calibrated DamageReader .npz path.")
    p_rdmg.add_argument("--backend", choices=("template", "paddleocr"), default="template")
    _add_geometry_args(p_rdmg)

    p_edmg = sub.add_parser("eval-damage", help="Evaluate damage %% JSONL against a ground-truth CSV.")
    p_edmg.add_argument("rows", help="Observations .jsonl path.")
    p_edmg.add_argument("truth", help="Ground-truth CSV path.")
    p_edmg.add_argument("--offset", type=float, default=0.0, help="Video offset in seconds.")
    p_edmg.add_argument("--test", type=float, nargs=2, required=True, metavar=("START", "END"))
    p_edmg.add_argument("--hold-s", type=float, default=None, help="Max hold duration for sparse hand-labeled truth.")

    p_rstk = sub.add_parser("read-stocks", help="Run self-templated stock-icon counter -> JSONL.")
    p_rstk.add_argument("video", help="Input video path.")
    p_rstk.add_argument("out", help="Output observations .jsonl path.")
    p_rstk.add_argument("--layout", default=None, help="Layout name (e.g. 'clean-1v1') or JSON path.")
    _add_geometry_args(p_rstk)

    p_ko = sub.add_parser("detect-kos", help="Detect causal stock-loss events from video or observation JSONLs.")
    p_ko.add_argument("video", nargs="?", help="Input video path (omit if passing --obs).")
    p_ko.add_argument("--obs", nargs="+", help="Precomputed observation JSONL files to fuse.")
    p_ko.add_argument("--damage-model", help="Optional calibrated DamageReader .npz path.")
    p_ko.add_argument("--layout", default=None, help="Layout name (e.g. 'clean-1v1') or JSON path.")
    p_ko.add_argument("--no-signals", action="store_true", help="Disable splash and GAME! visual detectors.")
    p_ko.add_argument("--out", help="Optional output StockLossEvent .jsonl path.")
    p_ko.add_argument("--report", help="Optional output report file path (defaults to stdout).")
    p_ko.add_argument("--fmt", choices=("markdown", "json"), default="markdown")
    p_ko.add_argument("--clip-pre", type=float, default=4.0)
    p_ko.add_argument("--clip-post", type=float, default=2.0)
    _add_geometry_args(p_ko)

    p_eko = sub.add_parser("eval-kos", help="Score predicted stock-loss JSONL against truth CSV (screen_side,t).")
    p_eko.add_argument("events", help="Predicted StockLossEvent .jsonl path.")
    p_eko.add_argument("truth", help="Ground-truth KO CSV with columns 'screen_side,t'.")
    p_eko.add_argument("--offset", type=float, default=0.0)
    p_eko.add_argument("--tol", type=float, nargs="+", default=[0.5, 1.0, 5.0])

    p_loc = sub.add_parser("localize", help="Automatically locate 1v1 gameplay box (full, overlay crop, or unknown).")
    p_loc.add_argument("video", help="Input video path.")
    p_loc.add_argument("--samples", type=int, default=40, help="Evenly spaced frames to vote across.")

    p_bp = sub.add_parser(
        "profile-broadcast",
        help="Infer a reusable per-broadcast profile (crop + static overlay exclusion zones) and optional 4-up preview sheet.",
    )
    p_bp.add_argument("video", help="Input broadcast video path.")
    p_bp.add_argument("-o", "--out", default=None, help="Optional output BroadcastProfile JSON path.")
    p_bp.add_argument("--preview", default=None, help="Optional output 2x2 annotated preview PNG path for 4-frame inspection.")
    p_bp.add_argument("--samples", type=int, default=12, help="Evenly spaced frames to scan for static overlays (default: 12).")
    p_bp.add_argument("--localize-samples", type=int, default=40, help="Frames to sample for HUD localization.")
    p_bp.add_argument("--crop", default=None, help="Optional explicit gameplay box 'x,y,w,h'.")
    p_bp.add_argument("--start-s", type=float, default=None, help="Optional start second inside the video.")
    p_bp.add_argument("--end-s", type=float, default=None, help="Optional end second inside the video.")
    p_bp.add_argument("--max-mad", type=float, default=3.5, help="Max per-pixel temporal MAD for static overlay detection (default: 3.5).")
    p_bp.add_argument("--allow-interior", action="store_true", help="Also scan the central combat band (not just perimeter margins).")

    p_ds = sub.add_parser("build-dataset", help="Build a resumable structured tournament match dataset from a manifest.")
    p_ds.add_argument("manifest", help="Manifest JSON or JSONL listing VodEntry rows.")
    p_ds.add_argument("out_dir", help="Output dataset directory (keep inside gitignored data/).")
    p_ds.add_argument("--timer-model", default=None, help="Optional calibrated TimerReader .npz path.")
    p_ds.add_argument("--damage-model", default=None, help="Optional calibrated DamageReader .npz path.")
    p_ds.add_argument("--m3-model", default=None, help="Optional ONNX joint/stage/fighter detector for M3 tracking.")
    p_ds.add_argument("--m3-min-score", type=float, default=0.30, help="Minimum detection score for M3 ledges (default: 0.30).")
    p_ds.add_argument("--broadcast-profile", default=None, help="Optional BroadcastProfile JSON (reusable crop + overlay exclusion zones).")
    p_ds.add_argument("--target-fps", type=float, default=15.0, help="Target sampling FPS (<=0 reads every frame).")
    p_ds.add_argument("--no-stocks", action="store_true", help="Disable self-templated stock counter.")
    p_ds.add_argument("--no-signals", action="store_true", help="Disable splash and GAME! detectors.")
    p_ds.add_argument("--gap-s", type=float, default=6.0, help="Non-gameplay HUD gap that ends a game segment.")
    p_ds.add_argument("--min-game-s", type=float, default=15.0, help="Minimum game duration; shorter blips go to discarded.")
    p_ds.add_argument("--localize-samples", type=int, default=40)
    p_ds.add_argument("--min-free-gb", type=float, default=10.0, help="Disk-space guard before downloading URLs.")
    p_ds.add_argument("--delete-video-after", action="store_true", help="Delete downloaded videos after extraction.")
    p_ds.add_argument("--overwrite", action="store_true", help="Reprocess already-completed VODs.")

    p_coach = sub.add_parser("coach", help="Generate a grounded coaching brief or answer a cited question on a processed VOD folder.")
    p_coach.add_argument("vod_dir", help="Processed VOD directory (e.g. data/dataset_out/vods/set_001).")
    p_coach.add_argument("--ask", default=None, help="Optional coaching question (e.g. 'biggest runs', 'early KOs', 'won vs lost').")
    p_coach.add_argument("--fmt", choices=("markdown", "json", "html"), default="markdown")
    p_coach.add_argument("--out", default=None, help="Optional output file path (defaults to stdout).")
    _add_side_name_args(p_coach)

    p_pi = sub.add_parser(
        "propose-inputs",
        help="Pillar 2 video-only inverse dynamics: track fighters/stage with M3 ONNX and emit ActionProposal/Abstention JSONL.",
    )
    p_pi.add_argument("video", help="Input match video path.")
    p_pi.add_argument("--m3-model", required=True, help="ONNX joint/stage/fighter M3 detector path.")
    p_pi.add_argument("--proposal-model", required=True, help="ONNX Pillar 2 inverse-dynamics proposal model path.")
    p_pi.add_argument("--m3-min-score", type=float, default=0.30, help="Minimum M3 detection score (default: 0.30).")
    p_pi.add_argument("--broadcast-profile", default=None, help="Optional BroadcastProfile JSON (crop + exclude_zones).")
    p_pi.add_argument("--ledge-x", type=float, default=79.99, help="Stage half-width in world units (79.99 standard, 93.67 PS2).")
    p_pi.add_argument("--sample-fps", type=float, default=15.0, help="Tracker sampling FPS (default: 15.0).")
    p_pi.add_argument("--top-k", type=int, default=5, help="Top-K candidate actions per proposal (default: 5).")
    p_pi.add_argument("--source-id", default=None, help="Sanitized source identifier (default: derived from filename).")
    p_pi.add_argument("-o", "--out", default=None, help="Optional output JSONL path for proposals and abstentions.")
    _add_geometry_args(p_pi)

    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    {
        "analyze": cmd_analyze,
        "calibrate-timer": cmd_calibrate_timer,
        "read-timer": cmd_read_timer,
        "eval-timer": cmd_eval_timer,
        "read-damage": cmd_read_damage,
        "eval-damage": cmd_eval_damage,
        "read-stocks": cmd_read_stocks,
        "detect-kos": cmd_detect_kos,
        "eval-kos": cmd_eval_kos,
        "localize": cmd_localize,
        "profile-broadcast": cmd_profile_broadcast,
        "build-dataset": cmd_build_dataset,
        "coach": cmd_coach,
        "propose-inputs": cmd_propose_inputs,
    }[args.cmd](args)


if __name__ == "__main__":
    main()
