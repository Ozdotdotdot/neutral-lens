#!/usr/bin/env python3
"""Summarize and check a dataset folder written by `smash-vl build-dataset`.

    uv run python scripts/dataset_stats.py data/tournament_dataset_v1/out
    uv run python scripts/dataset_stats.py OUT --markdown stats.md --json stats.json
    uv run python scripts/dataset_stats.py OUT --group wave=jp_major --group ubc=overlay_local

It reads `manifest.json`, `vods/*/vod_meta.json`, `games.jsonl` and `stock_losses.jsonl`,
never a video, and changes nothing in the folder. Videos appear by `vod_id` only.

The dataset has no ground truth, so nothing here is an accuracy. The nearest thing is the
three-stock check: a finished game leaves one side with exactly three stocks lost and the
other with at most two. A game that fails it has a wrong or missing stock loss, wrong
borders, or ended on time. A game that passes can still be wrong.

Broadcasts show instant replays with the full HUD, and the builder can take one for a game.
Those are counted in `games` but also reported as `likely_replays`; see `is_likely_replay`.

Broadcast groups come from the part of the `vod_id` before its last `_` or `-` number
(`vgbc_03` -> `vgbc`), renamed by `GROUPS` and `--group`.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
from collections import Counter, defaultdict
from typing import Any, Iterable

import numpy as np

STATS_VERSION = "dataset-stats-v1"
GROUPS = {
    "egs": "jp_major",
    "jp": "jp_major",
    "galint": "na_major",
    "bts": "na_major",
    "na": "na_major",
    "overlay": "overlay_local",
}
STATUSES = ("ok", "failed", "skipped_unlocalized", "pending")
QUANTILES = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)
QUANTILE_NAMES = ("min", "p10", "p25", "median", "p75", "max")
COVERAGES = ("timer_coverage", "damage_coverage_left", "damage_coverage_right", "stocks_coverage_left", "stocks_coverage_right")

STOCKS = 3
MIN_COVERAGE = {"timer": 0.8, "damage": 0.7, "stocks": 0.5}
SHORT_GAME_S = 60.0
START_CLOCKS_S = (360, 420, 480)  # 6, 7 and 8 minute rule sets
START_SLACK_S = 10
MIN_AGREEMENT = 0.5  # share of localization frames that agree on the box
GAMES_PER_SET = (2, 5)
AFTER_LAST_STOCK_S = 8.0  # a game cannot go on this long after a side lost its last stock


# ------------------------------------------------------------------------------ reading


def group_of(vod_id: str, groups: dict[str, str] | None = None) -> str:
    prefix = re.sub(r"[_-]?\d+$", "", vod_id) or "other"
    return {**GROUPS, **(groups or {})}.get(prefix, prefix)


def _jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_vods(root: str | pathlib.Path) -> list[dict[str, Any]]:
    """`{"vod_id", "meta", "games", "losses"}` per VOD of the manifest, in its order.

    A VOD that the manifest lists but that has no folder yet gets `status="pending"`.
    """
    root = pathlib.Path(root)
    path = root / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"{root} has no manifest.json: not a build-dataset output folder")
    listed = [v["vod_id"] for v in json.loads(path.read_text(encoding="utf-8")).get("vods", [])]
    folders = root / "vods"
    found = {p.parent.name for p in folders.glob("*/vod_meta.json") if not p.parent.name.startswith(".")}
    out = []
    for vod_id in [*listed, *sorted(found - set(listed))]:
        folder = folders / vod_id
        meta: dict[str, Any] = {"vod_id": vod_id, "status": "pending"}
        if vod_id in found:
            meta = json.loads((folder / "vod_meta.json").read_text(encoding="utf-8"))
        ok = meta.get("status") == "ok"
        out.append(
            {
                "vod_id": vod_id,
                "meta": meta,
                "games": _jsonl(folder / "games.jsonl") if ok else [],
                "losses": _jsonl(folder / "stock_losses.jsonl") if ok else [],
            }
        )
    return out


# ------------------------------------------------------------------------------- checks


def losses_of(game: dict[str, Any]) -> tuple[int, int]:
    return len(game["ko_events_left"]), len(game["ko_events_right"])


def passes_three_stock_check(game: dict[str, Any]) -> bool:
    low, high = sorted(losses_of(game))
    return high == STOCKS and low < STOCKS


def _starts_mid_clock(game: dict[str, Any]) -> bool:
    start = game.get("timer_start_s")
    return start is not None and not any(0 <= full - start <= START_SLACK_S for full in START_CLOCKS_S)


def is_likely_replay(game: dict[str, Any], previous: dict[str, Any] | None) -> bool:
    """The clock starts in the middle, but above where the game before it stopped.

    A game that goes on after a cutaway starts below that point, and a new game starts full.
    """
    ended = previous.get("timer_end_s") if previous else None
    return ended is not None and _starts_mid_clock(game) and game["timer_start_s"] > ended


def _replays(vod: dict[str, Any]) -> list[bool]:
    out, real = [], None
    for game in vod["games"]:
        out.append(is_likely_replay(game, real))
        if not out[-1]:
            real = game
    return out


def game_flags(game: dict[str, Any], replay: bool = False) -> list[str]:
    """Reasons for a person to look at this game; empty for most games."""
    flags = ["likely_replay"] if replay else []
    left, right = losses_of(game)
    if left + right == 0:
        flags.append("no_kos")
    elif max(left, right) > STOCKS or left == right == STOCKS:
        flags.append(f"impossible_stock_count {left}-{right}")
    elif max(left, right) < STOCKS:
        flags.append(f"no_side_lost_{STOCKS} {left}-{right}")
    events = [*game["ko_events_left"], *game["ko_events_right"]]
    early = [e for e in events if e.get("stocks_after") == 0 and game["end_t"] - e["t"] > AFTER_LAST_STOCK_S]
    if early:
        flags.append(f"goes_on_after_last_stock {len(early)}x")
    for name in COVERAGES:
        value, reader = game.get(name), name.split("_")[0]
        if value is not None and value < MIN_COVERAGE[reader]:
            flags.append(f"low_{name.replace('_coverage', '')} {value:.0%}")
    if game["duration_s"] < SHORT_GAME_S:
        flags.append(f"short {game['duration_s']:.0f}s")
    start = game.get("timer_start_s")
    if game.get("timer_coverage") is not None:
        if start is None:
            flags.append("no_start_clock")
        elif _starts_mid_clock(game):
            flags.append(f"starts_at_clock {start // 60}:{start % 60:02d}")
    if game.get("meta", {}).get("clock_continues_previous"):
        flags.append("clock_continues_previous")
    return flags


def set_flags(vod: dict[str, Any]) -> list[str]:
    meta, games = vod["meta"], vod["games"]
    if meta["status"] != "ok":
        return []
    flags = []
    low, high = GAMES_PER_SET
    if not low <= len(games) <= high:
        flags.append(f"{len(games)} games, expected {low} to {high}")
    seg = meta.get("segmentation", {})
    lost = sum(d.get("ko_count", 0) for d in seg.get("discarded", []))
    if lost:
        flags.append(f"{lost} stock losses in discarded stretches")
    if seg.get("unassigned_kos"):
        flags.append(f"{len(seg['unassigned_kos'])} stock losses outside every game")
    if seg.get("ignored_banners"):
        flags.append(f"{len(seg['ignored_banners'])} GAME! banners that ended nothing")
    where = meta.get("localization", {})
    if where.get("frames_sampled") and where.get("frames_agreed", 0) < MIN_AGREEMENT * where["frames_sampled"]:
        flags.append(f"only {where['frames_agreed']} of {where['frames_sampled']} localization frames agree")
    return flags


def integrity_problems(root: str | pathlib.Path, vods: list[dict[str, Any]]) -> list[str]:
    """Places where the files of the dataset contradict each other. Should be empty."""
    problems = []
    for vod in vods:
        meta, games = vod["meta"], vod["games"]
        if meta["status"] != "ok":
            continue
        name = vod["vod_id"]
        if meta.get("games") != len(games):
            problems.append(f"{name}: vod_meta says {meta.get('games')} games, games.jsonl has {len(games)}")
        if any(g["ko_count"] != sum(losses_of(g)) for g in games):
            problems.append(f"{name}: a ko_count differs from its events")
        seg = meta.get("segmentation", {})
        placed = sum(sum(losses_of(g)) for g in games) + len(seg.get("unassigned_kos", []))
        placed += sum(d.get("ko_count", 0) for d in seg.get("discarded", []))
        if placed != len(vod["losses"]):
            problems.append(f"{name}: {len(vod['losses'])} rows in stock_losses.jsonl, {placed} accounted for")
        if any(a["end_t"] > b["start_t"] for a, b in zip(games, games[1:])):
            problems.append(f"{name}: games overlap in time")
    manifest = json.loads((pathlib.Path(root) / "manifest.json").read_text(encoding="utf-8"))
    status = Counter(v["meta"]["status"] for v in vods)
    actual = {
        "total_vods": len(vods),
        "succeeded": status["ok"],
        "failed": status["failed"],
        "skipped_unlocalized": status["skipped_unlocalized"],
        "total_games": sum(len(v["games"]) for v in vods),
        "total_kos": sum(sum(losses_of(g)) for v in vods for g in v["games"]),
    }
    problems += [f"manifest: {k} is {manifest[k]}, files say {n}" for k, n in actual.items() if k in manifest and manifest[k] != n]
    return problems


# ------------------------------------------------------------------------------ summary


def quantiles(values: Iterable[float | None]) -> dict[str, float] | None:
    known = [v for v in values if v is not None]
    if not known:
        return None
    return {name: round(float(q), 4) for name, q in zip(QUANTILE_NAMES, np.quantile(known, QUANTILES))}


def _totals(vods: list[dict[str, Any]]) -> dict[str, Any]:
    games = [g for v in vods for g in v["games"]]
    replays = [g for v in vods for g, replay in zip(v["games"], _replays(v)) if replay]
    status = Counter(v["meta"]["status"] for v in vods)
    return {
        "vods": len(vods),
        **{name: status[name] for name in STATUSES},
        "games": len(games),
        "gameplay_hours": round(sum(g["duration_s"] for g in games) / 3600, 3),
        "video_hours": round(sum(v["meta"].get("video", {}).get("last_t", 0.0) for v in vods) / 3600, 3),
        "kos": sum(sum(losses_of(g)) for g in games),
        "likely_replays": len(replays),
        "kos_in_likely_replays": sum(sum(losses_of(g)) for g in replays),
        "games_passing_three_stock_check": sum(map(passes_three_stock_check, games)) - sum(map(passes_three_stock_check, replays)),
    }


def summarize(root: str | pathlib.Path, groups: dict[str, str] | None = None) -> dict[str, Any]:
    vods = load_vods(root)
    games = [(v["vod_id"], g) for v in vods for g in v["games"]]
    replays = [replay for v in vods for replay in _replays(v)]
    by_group = defaultdict(list)
    for vod in vods:
        by_group[group_of(vod["vod_id"], groups)].append(vod)
    total = _totals(vods)
    attempted = total["vods"] - total["pending"]

    modes: dict[str, dict[str, Any]] = {}
    for vod in vods:
        where = vod["meta"].get("localization")
        if where:
            mode = modes.setdefault(where.get("mode", "unknown"), {"vods": 0, "scales": []})
            mode["vods"] += 1
            if where.get("scale") is not None and where.get("mode") != "unknown":
                mode["scales"].append(where["scale"])
    located = {
        name: {"vods": m["vods"], "scale_min": min(m["scales"], default=None), "scale_max": max(m["scales"], default=None)}
        for name, m in sorted(modes.items())
    }

    discarded = [d for v in vods for d in v["meta"].get("segmentation", {}).get("discarded", [])]
    evidence = Counter("+".join(sorted(e["evidence"])) for v in vods for e in v["losses"])
    return {
        "stats_version": STATS_VERSION,
        "totals": {
            **total,
            "attempted": attempted,
            "success_rate": round(total["ok"] / attempted, 4) if attempted else None,
        },
        "groups": {name: _totals(members) for name, members in sorted(by_group.items())},
        "localization": located,
        "games_per_set": dict(sorted(Counter(len(v["games"]) for v in vods if v["meta"]["status"] == "ok").items())),
        "kos_per_game": dict(sorted(Counter(sum(losses_of(g)) for _, g in games).items())),
        "stocks_lost_loser_winner": dict(
            sorted(Counter("-".join(map(str, sorted(losses_of(g), reverse=True))) for _, g in games).items(), reverse=True)
        ),
        "end_reasons": dict(Counter(g["end_reason"] for _, g in games).most_common()),
        "ko_evidence": dict(evidence.most_common()),
        "duration_s": quantiles(g["duration_s"] for _, g in games),
        "coverage": {name: quantiles(g.get(name) for _, g in games) for name in COVERAGES},
        "discarded": {
            "stretches": len(discarded),
            "vods": sum(bool(v["meta"].get("segmentation", {}).get("discarded")) for v in vods),
            "seconds": round(sum(d.get("duration_s", 0.0) for d in discarded), 1),
            "kos": sum(d.get("ko_count", 0) for d in discarded),
        },
        "unassigned_kos": sum(len(v["meta"].get("segmentation", {}).get("unassigned_kos", [])) for v in vods),
        "runtime_hours": round(sum(v["meta"].get("runtime_s", 0.0) for v in vods) / 3600, 3),
        "not_ok": [
            {"vod_id": v["vod_id"], "status": v["meta"]["status"], "error": v["meta"].get("error")}
            for v in vods
            if v["meta"]["status"] != "ok"
        ],
        "sets": [
            {
                "vod_id": v["vod_id"],
                "group": group_of(v["vod_id"], groups),
                "status": v["meta"]["status"],
                "mode": v["meta"].get("localization", {}).get("mode"),
                "scale": v["meta"].get("localization", {}).get("scale"),
                "frames_agreed": v["meta"].get("localization", {}).get("frames_agreed"),
                "frames_sampled": v["meta"].get("localization", {}).get("frames_sampled"),
                "games": len(v["games"]),
                "kos": sum(sum(losses_of(g)) for g in v["games"]),
                "gameplay_s": round(sum(g["duration_s"] for g in v["games"]), 1),
                "stocks_lost": [f"{a}-{b}" for a, b in map(losses_of, v["games"])],
                "flags": set_flags(v),
            }
            for v in vods
        ],
        "flagged_games": [
            {
                "vod_id": vod_id,
                "game_index": g["game_index"],
                "start_t": g["start_t"],
                "end_t": g["end_t"],
                "end_reason": g["end_reason"],
                "flags": flags,
            }
            for (vod_id, g), replay in zip(games, replays)
            if (flags := game_flags(g, replay))
        ],
        "integrity_problems": integrity_problems(root, vods),
    }


# ----------------------------------------------------------------------------- markdown


def _time(t: float) -> str:
    return f"{int(t) // 60}:{int(t) % 60:02d}"


def _table(head: list[str], rows: Iterable[Iterable[Any]]) -> list[str]:
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for row in rows:
        cells = ("-" if c is None or c == "" else str(c).replace("|", "\\|").replace("\n", " ") for c in row)
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def format_markdown(s: dict[str, Any]) -> str:
    t = s["totals"]
    rate = "-" if t["success_rate"] is None else f"{t['success_rate']:.0%}"
    checked = f"{t['games_passing_three_stock_check']} of {t['games'] - t['likely_replays']}"
    lines = ["# Dataset statistics", ""]
    lines += _table(
        ["Total", "Value"],
        [
            ("VODs attempted", t["attempted"]),
            ("Succeeded", f"{t['ok']} ({rate})"),
            ("Failed", t["failed"]),
            ("Skipped, HUD not found", t["skipped_unlocalized"]),
            ("Not processed yet", t["pending"]),
            ("Games", t["games"]),
            ("of these likely replays, not games", f"{t['likely_replays']} with {t['kos_in_likely_replays']} stock losses"),
            ("Gameplay", f"{t['gameplay_hours']:.2f} h of {t['video_hours']:.2f} h of video"),
            ("Stock losses in games", t["kos"]),
            ("Three-stock check passed, without replays", checked),
            ("Short stretches discarded", f"{s['discarded']['stretches']} in {s['discarded']['vods']} VODs, "
             f"{s['discarded']['seconds']:.0f} s, {s['discarded']['kos']} stock losses"),
            ("Stock losses outside every game", s["unassigned_kos"]),
            ("Processing time", f"{s['runtime_hours']:.2f} h"),
        ],
    )  # fmt: skip
    lines += ["", "## Broadcast groups", ""]
    lines += _table(
        ["Group", "VODs", "OK", "Failed", "Skipped", "Games", "Likely replays", "Hours", "Stock losses", "Three-stock check"],
        (
            (n, g["vods"], g["ok"], g["failed"], g["skipped_unlocalized"], g["games"], g["likely_replays"], f"{g['gameplay_hours']:.2f}",
             g["kos"], f"{g['games_passing_three_stock_check']}/{g['games'] - g['likely_replays']}")
            for n, g in s["groups"].items()
        ),
    )  # fmt: skip
    lines += ["", "## Localization", ""]
    lines += _table(
        ["Mode", "VODs", "Scale range"],
        ((n, m["vods"], None if m["scale_min"] is None else f"{m['scale_min']:.3f} to {m['scale_max']:.3f}")
         for n, m in s["localization"].items()),
    )  # fmt: skip
    lines += ["", "## Games", ""]
    for title, key in (
        ("Games per set", "games_per_set"),
        ("Stock losses per game", "kos_per_game"),
        ("Stocks lost, most-least", "stocks_lost_loser_winner"),
        ("Ended by", "end_reasons"),
        ("Stock loss evidence", "ko_evidence"),
    ):
        lines.append(f"- {title}: " + (", ".join(f"{k} ({n}x)" for k, n in s[key].items()) or "-"))
    lines += ["", "## Quantiles over games", ""]
    rows = [("length", *(_time(v) for v in s["duration_s"].values()))] if s["duration_s"] else []
    rows += [(n.replace("_coverage", " coverage").replace("_", " "), *(f"{v:.1%}" for v in q.values())) for n, q in s["coverage"].items() if q]
    lines += _table(["", *QUANTILE_NAMES], rows)
    lines += ["", "## Sets", ""]
    lines += _table(
        ["VOD", "Group", "Status", "HUD", "Frames agreed", "Games", "Stocks lost left-right", "Look at"],
        (
            (v["vod_id"], v["group"], v["status"], f"{v['mode']} {v['scale']:.3f}" if v["scale"] else v["mode"],
             f"{v['frames_agreed']}/{v['frames_sampled']}" if v["frames_sampled"] else None,
             v["games"], ", ".join(v["stocks_lost"]), "; ".join(v["flags"]))
            for v in s["sets"]
        ),
    )  # fmt: skip
    if s["not_ok"]:
        lines += ["", "## Not in the dataset", ""]
        lines += _table(["VOD", "Status", "Reason"], ((v["vod_id"], v["status"], v["error"]) for v in s["not_ok"]))
    lines += ["", "## Games to look at", ""]
    if s["flagged_games"]:
        lines += _table(
            ["VOD", "Game", "Video time", "Ended by", "Why"],
            ((g["vod_id"], g["game_index"], f"{_time(g['start_t'])} to {_time(g['end_t'])}", g["end_reason"], "; ".join(g["flags"]))
             for g in s["flagged_games"]),
        )  # fmt: skip
    else:
        lines.append("None.")
    if s["integrity_problems"]:
        lines += ["", "## Files that contradict each other", "", *(f"- {p}" for p in s["integrity_problems"])]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    """Exit code 1 means the files of the dataset contradict each other."""
    ap = argparse.ArgumentParser(description="Summarize and check a build-dataset output folder.")
    ap.add_argument("out_dir", type=pathlib.Path)
    ap.add_argument("--markdown", type=pathlib.Path, help="Write the Markdown here instead of printing it.")
    ap.add_argument("--json", type=pathlib.Path, help="Also write the full summary as JSON.")
    ap.add_argument("--group", action="append", default=[], metavar="PREFIX=NAME", help="Name the group of a vod_id prefix.")
    args = ap.parse_args(argv)
    if any("=" not in g for g in args.group):
        ap.error("--group needs PREFIX=NAME")
    try:
        summary = summarize(args.out_dir, dict(g.split("=", 1) for g in args.group))
    except FileNotFoundError as err:
        ap.error(str(err))
    if args.json:
        args.json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    text = format_markdown(summary)
    if args.markdown:
        args.markdown.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    return 1 if summary["integrity_problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
