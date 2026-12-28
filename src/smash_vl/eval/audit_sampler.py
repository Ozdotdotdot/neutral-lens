"""Sample short review clips around detected events AND non-events for recall/FP audits.

    python -m smash_vl.eval.audit_sampler \\
        --vod-dir data/tournament_dataset_v2/out/vods/bobc8_001 \\
        --video data/tournament_dataset_v2/out/videos/bobc8_001.mp4 \\
        --out data/audit/bobc8_001

Why this exists: reviewing only detected events measures precision, never recall (missed
events). This sampler deterministically selects windows from four buckets before source video
cleanup:

  1. `detected_event`    — sampled detected stock losses (checks false positives)
  2. `low_confidence`    — active-gameplay stretches with weak/unknown/blank HUD reads and no KO
  3. `broadcast_cut`     — game boundaries ending in `gap`/`clock_reset`/`eof` or discarded stretches
  4. `negative_control`  — active-gameplay moments >=5 s away from any event or cut

Exports an offline/Tailscale-servable review sheet (game clock `M:SS`, 5-frame contact strips,
optional 4 s MP4 clips, and `audit_manifest.json`) plus `score_audit_annotations()` reporting
false positives per game and missed events per game by bucket.
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import pathlib
import random
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any, Iterable, Sequence

import cv2

from smash_vl.dataset.builder import read_observations
from smash_vl.dataset.segment import GameSegment
from smash_vl.eval.review_clips import (
    CLIP_POST_S,
    CLIP_PRE_S,
    contact_strip,
    cut_clip,
    grab_frames,
)
from smash_vl.game_clock import GameClockIndex
from smash_vl.schema import Observation, StockLossEvent, read_jsonl, write_jsonl

cv2.setNumThreads(1)

BUCKETS = ("detected_event", "low_confidence", "broadcast_cut", "negative_control")
AUDIT_VERSION = "audit-sampler-v1"


@dataclass(frozen=True, slots=True)
class AuditCandidate:
    """One sampled moment to verify visually for either a false positive or a missed event."""

    sample_id: str
    bucket: str
    vod_id: str
    game_index: int | None
    t: float
    game_clock: str | None
    screen_side: str  # "left", "right", or "global"
    reason: str
    predicted_event: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _load_games(path: pathlib.Path) -> list[GameSegment]:
    if not path.is_file():
        return []
    return [GameSegment.from_dict(row) for row in read_jsonl(path)]


def _load_stock_losses(path: pathlib.Path) -> list[StockLossEvent]:
    if not path.is_file():
        return []
    return [StockLossEvent.from_dict(row) for row in read_jsonl(path)]


def _game_for_time(games: Sequence[GameSegment], t: float) -> int | None:
    for g in games:
        if g.start_t - 1.0 <= t <= g.end_t + 1.0:
            return g.game_index
    return None


def _far_from(t: float, points: Sequence[float], min_gap: float) -> bool:
    return all(abs(t - p) >= min_gap for p in points)


def _find_low_confidence_windows(
    observations: Iterable[Observation],
    games: Sequence[GameSegment],
    event_times: Sequence[float],
    *,
    min_run_s: float = 0.45,
    min_gap_from_event_s: float = 3.0,
) -> list[tuple[float, str, str]]:
    """Find active-gameplay stretches where damage or stock reads turn unknown/weak/blank without a KO."""
    streaks: dict[tuple[str, str], tuple[float, float, int]] = {}
    raw_hits: list[tuple[float, str, str]] = []

    def _flush(key: tuple[str, str]) -> None:
        start, end, count = streaks.pop(key)
        dur = end - start
        if dur >= min_run_s and count >= 3:
            mid = 0.5 * (start + end)
            if _far_from(mid, event_times, min_gap_from_event_s):
                side, field = key
                raw_hits.append((mid, side, f"{field} unreadable/weak for {dur:.1f}s ({count} frames)"))

    for obs in observations:
        if obs.field not in ("damage_pct", "stocks"):
            continue
        if _game_for_time(games, obs.t) is None:
            continue
        key = (obs.screen_side, obs.field)
        bad = obs.status in ("unknown", "weak", "blank", "contradicts") or (
            obs.confidence is not None and obs.confidence < 0.55
        )
        if bad:
            if key in streaks:
                start, prev_t, count = streaks[key]
                if obs.t - prev_t <= 0.6:
                    streaks[key] = (start, obs.t, count + 1)
                else:
                    _flush(key)
                    streaks[key] = (obs.t, obs.t, 1)
            else:
                streaks[key] = (obs.t, obs.t, 1)
        elif key in streaks:
            _flush(key)
    for key in list(streaks):
        _flush(key)

    # Deduplicate overlapping stretches within 4 s.
    raw_hits.sort(key=lambda x: x[0])
    merged: list[tuple[float, str, str]] = []
    for item in raw_hits:
        if not merged or item[0] - merged[-1][0] >= 4.0:
            merged.append(item)
    return merged


def sample_vod_audit(
    vod_dir: str | pathlib.Path,
    *,
    max_detected: int = 4,
    max_low_conf: int = 4,
    max_cuts: int = 4,
    max_negatives: int = 4,
    seed: int = 0,
) -> tuple[list[AuditCandidate], GameClockIndex, dict[str, Any]]:
    """Deterministically sample detected events AND non-event audit windows from one processed VOD."""
    vdir = pathlib.Path(vod_dir)
    vod_id = vdir.name
    games = _load_games(vdir / "games.jsonl")
    losses = _load_stock_losses(vdir / "stock_losses.jsonl")
    obs_path = vdir / "observations.jsonl.gz"
    if not obs_path.is_file():
        obs_path = vdir / "observations.jsonl"
    observations = list(read_observations(obs_path)) if obs_path.is_file() else []
    clock_index = GameClockIndex.from_observations(observations)
    rng = random.Random(f"{seed}:{vod_id}")

    event_times = [e.t for e in losses]
    chosen_times: list[float] = []
    candidates: list[AuditCandidate] = []

    def _add(
        bucket: str,
        t: float,
        side: str,
        reason: str,
        predicted: dict[str, Any] | None = None,
        game_idx: int | None = None,
    ) -> None:
        gidx = game_idx if game_idx is not None else _game_for_time(games, t)
        clk = clock_index.lookup(t)
        sid = f"{vod_id}_{bucket}_{len(candidates) + 1:03d}_{round(1000 * t):08d}"
        candidates.append(
            AuditCandidate(
                sample_id=sid,
                bucket=bucket,
                vod_id=vod_id,
                game_index=gidx,
                t=round(t, 3),
                game_clock=clk,
                screen_side=side,
                reason=reason,
                predicted_event=predicted,
            )
        )
        chosen_times.append(t)

    # 1. Sampled detected events (prefer low-confidence or single-signal events first, then random).
    ordered_losses = sorted(losses, key=lambda e: (e.confidence, rng.random()))
    for ev in ordered_losses[:max_detected]:
        ev_dict = {
            "screen_side": ev.screen_side,
            "stocks_before": ev.stocks_before,
            "stocks_after": ev.stocks_after,
            "confidence": ev.confidence,
            "evidence": list(ev.evidence),
        }
        _add(
            "detected_event",
            ev.t,
            ev.screen_side,
            f"detected stock loss ({ev.stocks_before}->{ev.stocks_after}, conf {ev.confidence:.2f})",
            predicted=ev_dict,
        )

    # 2. Broadcast cuts / non-GAME! endings (catches final-stock cutaway misses).
    cut_pool: list[tuple[float, int | None, str]] = []
    for g in games:
        if g.end_reason in ("gap", "clock_reset", "eof"):
            cut_pool.append((max(g.start_t, g.end_t - 0.5), g.game_index, f"game {g.game_index} ended by {g.end_reason}"))
    meta_path = vdir / "vod_meta.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        for d in meta.get("discarded") or []:
            if isinstance(d, dict) and "start_t" in d and "end_t" in d:
                mid = 0.5 * (float(d["start_t"]) + float(d["end_t"]))
                cut_pool.append((mid, None, f"discarded stretch ({d.get('reason', 'short')})"))
    rng.shuffle(cut_pool)
    cuts_added = 0
    for t, gidx, reason in cut_pool:
        if cuts_added >= max_cuts:
            break
        if _far_from(t, chosen_times, 3.0):
            _add("broadcast_cut", t, "global", reason, game_idx=gidx)
            cuts_added += 1

    # 3. Low-confidence / unreadable stretches during active gameplay without a KO.
    low_pool = _find_low_confidence_windows(observations, games, event_times)
    rng.shuffle(low_pool)
    low_added = 0
    for t, side, reason in low_pool:
        if low_added >= max_low_conf:
            break
        if _far_from(t, chosen_times, 4.0):
            _add("low_confidence", t, side, reason)
            low_added += 1

    # 4. Clean negative controls far from events, cuts, and low-confidence windows.
    avoid = [*event_times, *chosen_times, *(t for t, _, _ in low_pool)]
    neg_pool: list[tuple[float, int]] = []
    for g in games:
        t = g.start_t + 6.0
        while t <= g.end_t - 6.0:
            if _far_from(t, avoid, 5.0):
                neg_pool.append((t, g.game_index))
            t += 5.0
    rng.shuffle(neg_pool)
    neg_added = 0
    for t, gidx in neg_pool:
        if neg_added >= max_negatives:
            break
        if _far_from(t, chosen_times, 6.0):
            _add("negative_control", t, "global", "random active-gameplay non-event probe", game_idx=gidx)
            neg_added += 1

    candidates.sort(key=lambda c: c.t)
    summary = {
        "audit_version": AUDIT_VERSION,
        "vod_id": vod_id,
        "games_count": len(games),
        "detected_stock_losses": len(losses),
        "pool_counts": {
            "detected_event": len(losses),
            "broadcast_cut": len(cut_pool),
            "low_confidence": len(low_pool),
            "negative_control": len(neg_pool),
        },
        "sampled_counts": dict(Counter(c.bucket for c in candidates)),
    }
    return candidates, clock_index, summary


def export_audit_sheet(
    vod_dir: str | pathlib.Path,
    video_path: str | pathlib.Path,
    out_dir: str | pathlib.Path,
    *,
    clips: bool = True,
    max_detected: int = 4,
    max_low_conf: int = 4,
    max_cuts: int = 4,
    max_negatives: int = 4,
    seed: int = 0,
    title: str | None = None,
) -> dict[str, Any]:
    """Cut strips & short MP4 clips for sampled events AND non-events and write `review.html`."""
    candidates, clock_index, summary = sample_vod_audit(
        vod_dir,
        max_detected=max_detected,
        max_low_conf=max_low_conf,
        max_cuts=max_cuts,
        max_negatives=max_negatives,
        seed=seed,
    )
    video_path, out_dir = pathlib.Path(video_path), pathlib.Path(out_dir)
    video = cv2.VideoCapture(str(video_path))
    if not video.isOpened():
        raise FileNotFoundError(f"cannot open video: {video_path}")
    (out_dir / "strips").mkdir(parents=True, exist_ok=True)
    if clips:
        (out_dir / "clips").mkdir(exist_ok=True)

    rows: list[dict[str, Any]] = []
    cards: list[str] = []
    strips: list[pathlib.Path] = []
    made_clips: list[pathlib.Path] = []
    offsets = (("-1.5s", -1.5), ("-0.5s", -0.5), ("center", 0.0), ("+0.5s", 0.5), ("+1.5s", 1.5))

    try:
        for num, c in enumerate(candidates, 1):
            moments = [(label, max(0.0, c.t + dt)) for label, dt in offsets]
            frames = grab_frames(video, [t for _, t in moments])
            captions = []
            for label, t in moments:
                clk = clock_index.lookup(t)
                captions.append(f"{label}   {clk}" if clk else f"{label}   {t:.2f} s")
            strip = contact_strip(frames, captions)
            strip_path = out_dir / "strips" / f"{c.sample_id}.png"
            if not cv2.imwrite(str(strip_path), strip):
                raise OSError(f"cannot write {strip_path}")
            strips.append(strip_path)

            clip_rel = None
            if clips:
                target = out_dir / "clips" / f"{c.sample_id}.mp4"
                start = max(0.0, c.t - CLIP_PRE_S)
                if cut_clip(video_path, start, c.t + CLIP_POST_S, target):
                    clip_rel = f"clips/{target.name}"
                    made_clips.append(target)

            row = {
                **c.to_dict(),
                "event_id": c.sample_id,
                "verdict": None,  # "true_event" | "false_positive" | "clean_non_event" | "missed_event"
                "missed_side": None,
                "reviewer": None,
                "notes": "",
            }
            rows.append(row)
            jpeg = cv2.imencode(".jpg", strip, [cv2.IMWRITE_JPEG_QUALITY, 82])[1]
            cards.append(_audit_card(num, row, base64.b64encode(jpeg.tobytes()).decode("ascii"), clip_rel))
    finally:
        video.release()

    manifest_path = out_dir / "audit_manifest.json"
    manifest_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    template_path = out_dir / "annotations_template.jsonl"
    write_jsonl(template_path, rows)
    page_path = out_dir / "review.html"
    page_title = title or f"Event & Non-Event Audit: {summary['vod_id']}"
    page_path.write_text(_audit_page(page_title, cards, rows), encoding="utf-8")
    return {
        "html": page_path,
        "manifest": manifest_path,
        "annotations": template_path,
        "strips": strips,
        "clips": made_clips,
        "samples": len(rows),
        "summary": summary,
    }


def score_audit_annotations(
    annotations_path: str | pathlib.Path,
    *,
    total_games: int,
) -> dict[str, Any]:
    """Compute false positives per game and missed events per game from reviewed audit annotations."""
    rows = list(read_jsonl(annotations_path))
    if total_games <= 0:
        raise ValueError("total_games must be positive")
    reviewed = [r for r in rows if r.get("verdict") is not None]
    by_bucket: dict[str, Counter[str]] = {b: Counter() for b in BUCKETS}
    for r in reviewed:
        b = r.get("bucket", "unknown")
        by_bucket.setdefault(b, Counter())[str(r["verdict"])] += 1

    det = by_bucket["detected_event"]
    det_total = det["true_event"] + det["false_positive"]
    fps = det["false_positive"]

    missed_by_bucket = {
        b: by_bucket[b]["missed_event"] for b in ("low_confidence", "broadcast_cut", "negative_control")
    }
    total_missed = sum(missed_by_bucket.values())
    non_event_reviewed = sum(
        by_bucket[b]["missed_event"] + by_bucket[b]["clean_non_event"]
        for b in ("low_confidence", "broadcast_cut", "negative_control")
    )

    return {
        "total_games": total_games,
        "total_samples": len(rows),
        "reviewed": len(reviewed),
        "unreviewed": len(rows) - len(reviewed),
        "detected_reviewed": det_total,
        "detected_true_positives": det["true_event"],
        "detected_false_positives": fps,
        "detected_precision": round(det["true_event"] / det_total, 4) if det_total else None,
        "false_positives_per_game": round(fps / total_games, 4),
        "non_event_reviewed": non_event_reviewed,
        "missed_events_found": total_missed,
        "missed_events_per_game": round(total_missed / total_games, 4),
        "missed_by_bucket": missed_by_bucket,
        "verdicts_by_bucket": {b: dict(c) for b, c in by_bucket.items()},
    }


# --------------------------------------------------------------------------- HTML UI


def _audit_card(number: int, row: dict[str, Any], strip_b64: str, clip: str | None) -> str:
    when = row["game_clock"] or f"{row['t']:.2f} s"
    bucket = row["bucket"]
    is_det = bucket == "detected_event"
    game_lbl = f"G{row['game_index']}" if row["game_index"] is not None else "outside game"
    side = row.get("screen_side", "global")
    who = (
        "P1 (left HUD)"
        if side == "left"
        else "P2 (right HUD)"
        if side == "right"
        else "either player"
    )
    if is_det:
        prompt = f"Engine thinks: {who} lost a stock around {when} ({row['reason']}). Did {who} actually lose a stock here?"
        verdict_opts = [
            ("true_event", f"✓ Yes — {who} really lost a stock"),
            ("false_positive", f"✕ No — false positive (no stock loss by {who})"),
        ]
    else:
        prompt = f"Engine detected NO stock loss here ({bucket.replace('_', ' ')}: {row['reason']}). Did EITHER player lose a stock in this clip?"
        verdict_opts = [
            ("clean_non_event", "✓ Confirmed — no stock loss happened here"),
            ("missed_event", "! Missed KO — someone actually lost a stock here"),
        ]
    items = "".join(
        f'<label><input type="radio" name="{html.escape(row["event_id"])}:verdict" value="{val}"> {html.escape(lbl)}</label>'
        for val, lbl in verdict_opts
    )
    media = (
        f'<video controls muted loop playsinline preload="none" src="{html.escape(clip)}"></video>' if clip else ""
    )
    return f"""<article data-id="{html.escape(row["event_id"])}">
<h2>{number}. {html.escape(game_lbl)} at {html.escape(when)} <span class="badge">{html.escape(bucket.replace('_', ' '))}</span></h2>
<p class="reason"><strong>{html.escape(prompt)}</strong></p>
<img alt="Five frames around the sampled moment" src="data:image/jpeg;base64,{strip_b64}">
{media}
<fieldset data-field="verdict"><legend>Your verdict</legend>{items}</fieldset>
<label class="notes">Notes (optional — e.g. which player died if missed) <input type="text" data-notes></label>
</article>"""


def _audit_page(title: str, cards: list[str], rows: list[dict[str, Any]]) -> str:
    data = json.dumps(rows).replace("<", "\\u003c")
    body = "\n".join(cards) or "<p>No audit samples.</p>"
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>
:root {{ color-scheme: light dark; --line: #8886; --soft: #8881; }}
body {{ font: 15px/1.45 system-ui, sans-serif; margin: 0 auto; padding: 0 16px 80px; max-width: 1240px; }}
header {{ position: sticky; top: 0; z-index: 2; padding: 10px 0; background: Canvas; border-bottom: 1px solid var(--line);
  display: flex; flex-wrap: wrap; gap: 8px 16px; align-items: center; }}
article {{ margin: 20px 0; padding: 14px; border: 1px solid var(--line); border-radius: 8px; }}
article.done {{ border-color: #2a9d5c; border-width: 2px; }}
.badge {{ font-size: 13px; font-weight: 600; padding: 2px 8px; border-radius: 999px; border: 1px solid var(--line); background: var(--soft); }}
.reason {{ margin: 6px 0 10px; }}
img {{ display: block; width: 100%; height: auto; border-radius: 4px; }}
video {{ display: block; width: min(100%, 720px); margin-top: 10px; border-radius: 4px; background: #000; }}
fieldset {{ border: 0; padding: 0; margin: 12px 0 0; }}
fieldset label {{ display: inline-block; margin: 0 8px 6px 0; padding: 6px 12px; border: 1px solid var(--line);
  border-radius: 6px; background: var(--soft); cursor: pointer; }}
fieldset label:has(input:checked) {{ border-color: #2a9d5c; background: #2a9d5c22; font-weight: 600; }}
.notes {{ display: block; margin-top: 10px; }} .notes input {{ width: min(100%, 540px); }}
.save-status {{ font-size: 13px; color: #2a9d5c; font-weight: 600; }}
</style>
</head>
<body>
<header><h1>{html.escape(title)}</h1><span id="count"></span>
<label>Reviewer <input id="reviewer" type="text" size="12"></label>
<button id="save" type="button">Save annotations.jsonl</button>
<span id="save-status" class="save-status"></span></header>
{body}
<script type="application/json" id="rows">{data}</script>
<script>
const rows = JSON.parse(document.getElementById('rows').textContent);
const answers = {{}};
const isServer = location.protocol === 'http:' || location.protocol === 'https:';
const reviewer = document.getElementById('reviewer');
const statusEl = document.getElementById('save-status');
function buildRows() {{
  return rows.map(r => ({{ ...r, ...(answers[r.event_id] || {{}}), reviewer: reviewer.value || null }}));
}}
async function saveToServer() {{
  if (!isServer) return;
  statusEl.textContent = 'Saving...';
  const resp = await fetch('/api/annotations', {{
    method: 'POST', headers: {{ 'Content-Type': 'application/json' }},
    body: JSON.stringify({{ reviewer: reviewer.value || null, rows: buildRows() }}),
  }});
  statusEl.textContent = resp.ok ? 'Saved ✓' : 'Save failed';
}}
function refresh(shouldSave = true) {{
  let done = 0;
  for (const card of document.querySelectorAll('article')) {{
    const a = answers[card.dataset.id] || {{}};
    const ok = !!a.verdict;
    card.classList.toggle('done', ok);
    done += ok;
  }}
  document.getElementById('count').textContent = done + ' of ' + rows.length + ' reviewed';
  if (shouldSave) saveToServer();
}}
for (const card of document.querySelectorAll('article')) {{
  const id = card.dataset.id;
  const a = answers[id] = {{}};
  for (const inp of card.querySelectorAll('input[type=radio]')) {{
    inp.addEventListener('change', () => {{ a.verdict = inp.value; refresh(true); }});
  }}
  const notes = card.querySelector('[data-notes]');
  notes.addEventListener('input', () => {{ a.notes = notes.value; refresh(true); }});
}}
document.getElementById('save').addEventListener('click', () => {{
  if (isServer) {{ saveToServer(); return; }}
  const text = buildRows().map(r => JSON.stringify(r)).join('\\n') + '\\n';
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([text], {{ type: 'application/x-ndjson' }}));
  a.download = 'annotations.jsonl'; a.click();
}});
async function loadFromServer() {{
  if (!isServer) return;
  try {{
    const resp = await fetch('/api/annotations', {{ cache: 'no-store' }});
    if (!resp.ok) return;
    const data = await resp.json();
    if (data.reviewer) reviewer.value = data.reviewer;
    if (data.answers) {{
      for (const [id, srv] of Object.entries(data.answers)) {{
        const a = answers[id] = answers[id] || {{}};
        if (srv.verdict) a.verdict = srv.verdict;
        if (srv.notes) a.notes = srv.notes;
      }}
      for (const card of document.querySelectorAll('article')) {{
        const a = answers[card.dataset.id] || {{}};
        for (const inp of card.querySelectorAll('input[type=radio]')) {{
          inp.checked = a.verdict === inp.value;
        }}
        const notes = card.querySelector('[data-notes]');
        if (notes) notes.value = a.notes || '';
      }}
      refresh(false);
    }}
  }} catch (e) {{}}
}}
refresh(false);
loadFromServer();
</script>
</body>
</html>
"""


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sample event & non-event audit clips for recall and FP measurement.")
    parser.add_argument("--vod-dir", required=True, help="processed VOD folder (games.jsonl, stock_losses.jsonl, observations.jsonl.gz)")
    parser.add_argument("--video", required=True, help="source MP4 video")
    parser.add_argument("--out", required=True, help="gitignored output folder, e.g. data/audit/bobc8_001")
    parser.add_argument("--no-clips", action="store_true", help="only contact strips, skip MP4 clips")
    parser.add_argument("--max-per-bucket", type=int, default=4, help="max samples per bucket (default: 4)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    n = args.max_per_bucket
    done = export_audit_sheet(
        args.vod_dir,
        args.video,
        args.out,
        clips=not args.no_clips,
        max_detected=n,
        max_low_conf=n,
        max_cuts=n,
        max_negatives=n,
        seed=args.seed,
    )
    print(f"{done['samples']} audit samples ({done['summary']['sampled_counts']}): {done['html']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
