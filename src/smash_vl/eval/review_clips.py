"""Review sheets for a human player: one strip, one clip, and three answers per event.

    python -m smash_vl.eval.review_clips --video V.mp4 --events events.jsonl --out data/review/v1

Writes `review.html` (opens from disk, needs no server), `strips/*.png`, optional
`clips/*.mp4`, and `annotations_template.jsonl`. The reviewer answers `clip_valid`,
`observed_option` and `outcome_2s` separately, so one wrong answer does not spoil the others.
Predictions stay folded away on the page until asked for: look first, then compare.

The output holds footage. Keep it in a gitignored folder such as `data/review/`.
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import math
import pathlib
import shutil
import subprocess
from typing import Any, Iterable, Sequence

import cv2
import numpy as np

from smash_vl.readers.ledge import OPTIONS, OUTCOMES, LedgeDepartureEvent
from smash_vl.schema import StockLossEvent, read_jsonl, write_jsonl

cv2.setNumThreads(1)

ReviewEvent = LedgeDepartureEvent | StockLossEvent
AFTER = (0.3, 0.8, 1.8)
CLIP_PRE_S, CLIP_POST_S = 1.5, 2.5
TILE = (384, 216)
CAPTION_H = 26


def load_events(path: str | pathlib.Path) -> list[ReviewEvent]:
    """Ledge departures or stock losses from JSONL, told apart by their fields."""
    return [
        LedgeDepartureEvent.from_dict(row) if "t_depart" in row else StockLossEvent.from_dict(row)
        for row in read_jsonl(path)
    ]


def keyframe_times(event: ReviewEvent) -> list[tuple[str, float]]:
    """Five labelled moments. A stock loss uses one second before it in place of the grab."""
    if isinstance(event, LedgeDepartureEvent):
        first, anchor = ("grab", event.t_grab), event.t_depart
        second = ("depart", anchor)
    else:
        anchor = event.t
        first, second = ("-1.0s", max(0.0, anchor - 1.0)), ("stock loss", anchor)
    return [first, second, *((f"+{dt}s", anchor + dt) for dt in AFTER)]


def _anchor(event: ReviewEvent) -> float:
    return event.t_depart if isinstance(event, LedgeDepartureEvent) else event.t


def grab_frames(video: cv2.VideoCapture, times: Sequence[float]) -> list[np.ndarray | None]:
    """The first frame at or after each time; `None` past the end of the video."""
    fps = video.get(cv2.CAP_PROP_FPS)
    half = 0.5 / fps if fps and math.isfinite(fps) and fps > 0 else 0.01
    out: list[np.ndarray | None] = []
    for t in times:
        # Land a little early and step forward: seeking alone may stop at a later keyframe.
        for lead in (0.5, 5.0, math.inf):
            video.set(cv2.CAP_PROP_POS_MSEC, 1000.0 * max(0.0, t - lead))
            ok = video.grab()
            if ok and (video.get(cv2.CAP_PROP_POS_MSEC) / 1000.0 <= t + half or t - lead <= 0):
                break
        while ok and video.get(cv2.CAP_PROP_POS_MSEC) / 1000.0 < t - half:
            ok = video.grab()
        got, frame = video.retrieve() if ok else (False, None)
        out.append(frame if got else None)
    return out


def contact_strip(frames: Sequence[np.ndarray | None], captions: Sequence[str]) -> np.ndarray:
    """Frames side by side on one row, each with its caption underneath."""
    w, h = TILE
    tiles = []
    for frame, caption in zip(frames, captions, strict=True):
        tile = np.zeros((h + CAPTION_H, w, 3), np.uint8)
        if frame is None:
            cv2.putText(tile, "no frame", (w // 2 - 50, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (150, 150, 150), 1)
        else:
            scale = min(w / frame.shape[1], h / frame.shape[0])
            size = (max(1, round(frame.shape[1] * scale)), max(1, round(frame.shape[0] * scale)))
            x, y = (w - size[0]) // 2, (h - size[1]) // 2
            tile[y : y + size[1], x : x + size[0]] = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        cv2.putText(tile, caption, (8, h + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1, cv2.LINE_AA)
        tiles.append(tile)
    return np.hstack(tiles)


def cut_clip(video_path: pathlib.Path, start: float, end: float, out: pathlib.Path) -> bool:
    """Re-encode `[start, end]` without sound; `False` when ffmpeg is missing or fails."""
    if shutil.which("ffmpeg") is None:
        return False
    command = ["ffmpeg", "-v", "error", "-nostdin", "-y", "-threads", "2", "-ss", f"{start:.3f}", "-i", str(video_path)]
    command += ["-t", f"{end - start:.3f}", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23"]
    command += ["-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-threads", "2"]
    command += ["-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)]
    done = subprocess.run(command, capture_output=True, check=False)
    if done.returncode != 0 or not out.is_file() or out.stat().st_size == 0:
        out.unlink(missing_ok=True)
        return False
    return True


def _template_row(event_id: str, event: ReviewEvent, video: pathlib.Path) -> dict[str, Any]:
    ledge = isinstance(event, LedgeDepartureEvent)
    row: dict[str, Any] = {
        "event_id": event_id,
        "event_type": "ledge_departure" if ledge else "stock_loss",
        "video": video.name,
        "source_id": event.source_id,
        "screen_side": event.screen_side,
        "t": _anchor(event),
        "model_version": event.model_version,
    }
    if ledge:
        row |= {"t_grab": event.t_grab, "t_depart": event.t_depart, "ledge_side": event.ledge_side}
        row["predicted"] = {
            "observed_option": event.observed_option,
            "outcome_2s": event.outcome_2s,
            "confidence": event.confidence,
        }
    else:
        row["predicted"] = {
            "observed_option": None,
            "outcome_2s": "ko",
            "stocks_before": event.stocks_before,
            "stocks_after": event.stocks_after,
            "confidence": event.confidence,
        }
    # Answered one by one. `null` means "not reviewed", which is not the same as "agrees".
    row |= {"clip_valid": None, "observed_option": None, "outcome_2s": None, "reviewer": None, "notes": ""}
    return row


def export_review(
    video_path: str | pathlib.Path,
    events: Iterable[ReviewEvent],
    out_dir: str | pathlib.Path,
    *,
    clips: bool = True,
    title: str = "Clip review",
    blind: bool = False,
) -> dict[str, Any]:
    """Write the review folder and return the paths and counts that went into it."""
    video_path, out_dir = pathlib.Path(video_path), pathlib.Path(out_dir)
    video = cv2.VideoCapture(str(video_path))
    if not video.isOpened():
        raise FileNotFoundError(f"cannot open video: {video_path}")
    (out_dir / "strips").mkdir(parents=True, exist_ok=True)
    if clips:
        (out_dir / "clips").mkdir(exist_ok=True)
    rows, cards, strips, made = [], [], [], []
    try:
        for number, event in enumerate(sorted(events, key=_anchor), 1):
            kind = "ledge" if isinstance(event, LedgeDepartureEvent) else "stock"
            event_id = f"{number:03d}_{kind}_{event.screen_side}_{round(1000 * _anchor(event)):08d}"
            moments = keyframe_times(event)
            frames = grab_frames(video, [t for _, t in moments])
            strip = contact_strip(frames, [f"{name}   {t:.2f} s" for name, t in moments])
            path = out_dir / "strips" / f"{event_id}.png"
            if not cv2.imwrite(str(path), strip):
                raise OSError(f"cannot write {path}")
            strips.append(path)
            clip = None
            if clips:
                target = out_dir / "clips" / f"{event_id}.mp4"
                start = max(0.0, _anchor(event) - CLIP_PRE_S)
                if cut_clip(video_path, start, _anchor(event) + CLIP_POST_S, target):
                    clip = f"clips/{target.name}"
                    made.append(target)
            row = _template_row(event_id, event, video_path)
            rows.append(row)
            jpeg = cv2.imencode(".jpg", strip, [cv2.IMWRITE_JPEG_QUALITY, 82])[1]
            cards.append(_card(number, row, base64.b64encode(jpeg.tobytes()).decode("ascii"), clip))
    finally:
        video.release()
    template, page = out_dir / "annotations_template.jsonl", out_dir / "review.html"
    write_jsonl(template, rows)
    page.write_text(_page(title, cards, rows, blind=blind), encoding="utf-8")
    return {"html": page, "annotations": template, "strips": strips, "clips": made, "events": len(rows)}


# ------------------------------------------------------------------------------ page


def _choice(row: dict[str, Any], name: str, question: str, options: Iterable[tuple[str, str]]) -> str:
    items = "".join(
        f'<label><input type="radio" name="{row["event_id"]}:{name}" value="{html.escape(value)}"> '
        f"{html.escape(text)}</label>"
        for value, text in options
    )
    return f'<fieldset data-field="{name}"><legend>{question}</legend>{items}</fieldset>'


def _prediction_sentence(row: dict[str, Any]) -> str:
    pred = row["predicted"]
    player = "P1 (left HUD, red)" if row["screen_side"] == "left" else "P2 (right HUD, blue)"
    conf = pred.get("confidence")
    conf_txt = f" (conf {conf:.2f})" if isinstance(conf, (int, float)) else ""
    if row["event_type"] == "ledge_departure":
        opt = str(pred.get("observed_option") or "unknown").replace("_", " ")
        out = str(pred.get("outcome_2s") or "unknown").replace("_", " ")
        return (
            f"Engine thinks: {player} grabbed {row['ledge_side']} ledge at {row['t_grab']:.2f} s, "
            f"departed at {row['t_depart']:.2f} s via \"{opt}\" -> within 2 s: \"{out}\"{conf_txt}."
        )
    before = pred.get("stocks_before")
    after = pred.get("stocks_after")
    stocks_txt = f" ({before} -> {after})" if before is not None and after is not None else ""
    return f"Engine thinks: {player} lost a stock{stocks_txt} at {row['t']:.2f} s{conf_txt}."


def _card(number: int, row: dict[str, Any], strip: str, clip: str | None) -> str:
    ledge = row["event_type"] == "ledge_departure"
    side_cls = "side-left" if row["screen_side"] == "left" else "side-right"
    player = "P1 (left HUD, red tag)" if row["screen_side"] == "left" else "P2 (right HUD, blue tag)"
    where = f" at {row['ledge_side']} ledge" if ledge else ""
    kind = "Ledge departure" if ledge else "Stock loss"
    summary_text = _prediction_sentence(row)
    words = [(o, o.replace("_", " ")) for o in OPTIONS]
    media = (
        f'<video controls muted loop playsinline preload="none" src="{html.escape(clip)}"></video>' if clip else ""
    )
    option = _choice(row, "observed_option", f"2. What did {player} visibly do at {row['t']:.2f} s?", words) if ledge else ""
    return f"""<article data-id="{html.escape(row["event_id"])}">
<h2>{number}. {kind} at {row["t"]:.2f} s <span class="badge {side_cls}">{player}{where}</span></h2>
<div class="pred-box">
  <span class="pred-text">{html.escape(summary_text)}</span>
  <span class="pred-actions">
    <button type="button" class="btn-confirm" data-confirm>✓ Confirm engine's read</button>
    <button type="button" class="btn-reject" data-reject>✕ Not a real event</button>
  </span>
</div>
<img alt="Five frames around the event" src="data:image/jpeg;base64,{strip}">
{media}
<div class="answers">
{_choice(row, "clip_valid", f"1. Does the clip actually show {player} doing this event{where}?", [("true", "yes"), ("false", "no")])}
{option}
{_choice(row, "outcome_2s", f"{3 if ledge else 2}. What happened to {player} within 2 s after {row['t']:.2f} s?", [(o, o.replace("_", " ")) for o in OUTCOMES])}
</div>
<label class="notes">Notes (optional — e.g. "two-frame spike", "wrong player", "missed second hang") <input type="text" data-notes></label>
</article>"""


_STYLE = """
:root { color-scheme: light dark; --line: #8886; --soft: #8881; }
body { font: 15px/1.45 system-ui, sans-serif; margin: 0 auto; padding: 0 16px 80px; max-width: 1240px; }
header { position: sticky; top: 0; z-index: 2; padding: 10px 0; background: Canvas; border-bottom: 1px solid var(--line);
  display: flex; flex-wrap: wrap; gap: 8px 16px; align-items: center; }
h1 { font-size: 20px; margin: 0; } h2 { font-size: 17px; margin: 0 0 8px; display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
.badge { font-size: 13px; font-weight: 600; padding: 2px 8px; border-radius: 999px; }
.side-left { background: #d9383822; border: 1px solid #d9383888; }
.side-right { background: #2f6fe422; border: 1px solid #2f6fe488; }
article { margin: 20px 0; padding: 14px; border: 1px solid var(--line); border-radius: 8px; }
article.done { border-color: #2a9d5c; border-width: 2px; }
.pred-box { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 10px;
  padding: 10px 12px; margin-bottom: 10px; border-radius: 6px; background: var(--soft); border: 1px solid var(--line); }
.pred-text { font-weight: 500; }
.pred-actions { display: flex; gap: 8px; flex-wrap: wrap; }
body.blind .pred-box { display: none; }
.btn-confirm { background: #2a9d5c22; border: 1px solid #2a9d5c99; border-radius: 6px; cursor: pointer; }
.btn-reject { background: #d9383822; border: 1px solid #d9383888; border-radius: 6px; cursor: pointer; }
img { display: block; width: 100%; height: auto; border-radius: 4px; }
video { display: block; width: min(100%, 720px); margin-top: 10px; border-radius: 4px; background: #000; }
fieldset { border: 0; padding: 0; margin: 12px 0 0; } legend { font-weight: 600; padding: 0; margin-bottom: 4px; }
fieldset label { display: inline-block; margin: 0 6px 6px 0; padding: 5px 10px; border: 1px solid var(--line);
  border-radius: 6px; background: var(--soft); cursor: pointer; }
fieldset label:has(input:checked) { border-color: #2a9d5c; background: #2a9d5c22; font-weight: 600; }
.notes { display: block; margin-top: 10px; } .notes input { width: min(100%, 540px); }
input, button { font: inherit; } button { padding: 5px 12px; }
"""

_SCRIPT = """
const rows = JSON.parse(document.getElementById('rows').textContent);
const byId = Object.fromEntries(rows.map(r => [r.event_id, r]));
const key = 'smash-vl-review:' + rows.map(r => r.event_id + r.video + r.model_version).join('|');
let saved = {};
try { saved = JSON.parse(localStorage.getItem(key) || '{}'); } catch (e) { saved = {}; }
const reviewer = document.getElementById('reviewer');
reviewer.value = saved.reviewer || '';
const blindToggle = document.getElementById('blind');
if (saved.blind !== undefined) blindToggle.checked = !!saved.blind;
document.body.classList.toggle('blind', blindToggle.checked);
const answers = saved.answers || {};
const parse = v => v === 'true' ? true : v === 'false' ? false : v;
function fields(card) { return [...card.querySelectorAll('fieldset')].map(f => f.dataset.field); }
function syncCardInputs(card) {
  const a = answers[card.dataset.id] || {};
  for (const input of card.querySelectorAll('input[type=radio]')) {
    const field = input.closest('fieldset').dataset.field;
    input.checked = a[field] !== undefined && String(a[field]) === input.value;
  }
}
function refresh() {
  let done = 0;
  for (const card of document.querySelectorAll('article')) {
    const a = answers[card.dataset.id] || {};
    const full = a.clip_valid === false || fields(card).every(f => a[f] !== undefined);
    card.classList.toggle('done', full);
    done += full;
  }
  document.getElementById('count').textContent = done + ' of ' + rows.length + ' reviewed';
  try { localStorage.setItem(key, JSON.stringify({ reviewer: reviewer.value, blind: blindToggle.checked, answers })); } catch (e) { /* private mode */ }
}
for (const card of document.querySelectorAll('article')) {
  const id = card.dataset.id;
  const a = answers[id] = answers[id] || {};
  const row = byId[id];
  syncCardInputs(card);
  for (const input of card.querySelectorAll('input[type=radio]')) {
    const field = input.closest('fieldset').dataset.field;
    input.addEventListener('change', () => { a[field] = parse(input.value); refresh(); });
  }
  const confirmBtn = card.querySelector('[data-confirm]');
  if (confirmBtn) {
    confirmBtn.addEventListener('click', () => {
      a.clip_valid = true;
      if (row.predicted.observed_option != null) a.observed_option = row.predicted.observed_option;
      if (row.predicted.outcome_2s != null) a.outcome_2s = row.predicted.outcome_2s;
      syncCardInputs(card);
      refresh();
    });
  }
  const rejectBtn = card.querySelector('[data-reject]');
  if (rejectBtn) {
    rejectBtn.addEventListener('click', () => {
      a.clip_valid = false;
      syncCardInputs(card);
      refresh();
    });
  }
  const notes = card.querySelector('[data-notes]');
  notes.value = a.notes || '';
  notes.addEventListener('input', () => { a.notes = notes.value; refresh(); });
}
reviewer.addEventListener('input', refresh);
blindToggle.addEventListener('change', () => {
  document.body.classList.toggle('blind', blindToggle.checked);
  refresh();
});
document.getElementById('save').addEventListener('click', () => {
  const text = rows.map(r => JSON.stringify({ ...r, ...answers[r.event_id], reviewer: reviewer.value || null })).join('\\n') + '\\n';
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob([text], { type: 'application/x-ndjson' }));
  link.download = 'annotations.jsonl';
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
});
refresh();
"""


def _page(title: str, cards: list[str], rows: list[dict[str, Any]], *, blind: bool = False) -> str:
    data = json.dumps(rows).replace("<", "\\u003c")
    body = "\n".join(cards) or "<p>No events to review.</p>"
    checked = " checked" if blind else ""
    body_cls = ' class="blind"' if blind else ""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>{_STYLE}</style>
</head>
<body{body_cls}>
<header><h1>{html.escape(title)}</h1><span id="count"></span>
<label><input id="blind" type="checkbox"{checked}> Blind mode (hide engine's read)</label>
<label>Reviewer <input id="reviewer" type="text" size="12"></label>
<button id="save" type="button">Save annotations.jsonl</button></header>
<p>Each card shows what the engine thinks happened for <strong>one specific player</strong> at the exact timestamp.
Click <strong>✓ Confirm engine's read</strong> if it got all three right, click <strong>✕ Not a real event</strong> if it hallucinated an event,
or click the individual buttons below to correct only what was wrong. When done, click <strong>Save annotations.jsonl</strong>.</p>
{body}
<script type="application/json" id="rows">{data}</script>
<script>{_SCRIPT}</script>
</body>
</html>
"""


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export a human review sheet for ledge or stock-loss events.")
    parser.add_argument("--video", required=True)
    parser.add_argument("--events", required=True, help="JSONL of ledge departures or stock losses")
    parser.add_argument("--out", required=True, help="gitignored output folder, e.g. data/review/v1")
    parser.add_argument("--no-clips", action="store_true", help="only strips, no MP4 clips")
    parser.add_argument("--blind", action="store_true", help="hide engine predictions by default")
    args = parser.parse_args(argv)
    done = export_review(args.video, load_events(args.events), args.out, clips=not args.no_clips, blind=args.blind)
    print(f"{done['events']} events, {len(done['clips'])} clips: {done['html']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
