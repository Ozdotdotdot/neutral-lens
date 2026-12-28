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
import bisect
import gzip
import html
import json
import math
import mimetypes
import os
import pathlib
import re
import shutil
import subprocess
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Iterable, Sequence
from urllib.parse import unquote, urlparse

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


def format_game_clock(seconds: float) -> str:
    """Format remaining match clock seconds as `M:SS`, e.g. `390 -> '6:30'`."""
    whole = max(0, int(round(seconds)))
    return f"{whole // 60}:{whole % 60:02d}"


class GameClockIndex:
    """Maps video seconds to on-screen match clock strings (`M:SS`) using timer observations."""

    def __init__(self, samples: Sequence[tuple[float, float]]) -> None:
        ordered = sorted(samples, key=lambda pair: pair[0])
        self._times = [t for t, _ in ordered]
        self._clocks = [c for _, c in ordered]

    @classmethod
    def from_observations(cls, source: str | pathlib.Path | Iterable[Any]) -> GameClockIndex:
        rows: Iterable[Any]
        if isinstance(source, (str, pathlib.Path)):
            path = pathlib.Path(source)
            opener = gzip.open if path.suffix == ".gz" else open
            samples: list[tuple[float, float]] = []
            with opener(path, "rt", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    if row.get("field") == "timer" and row.get("status") == "ok" and row.get("value") is not None:
                        samples.append((float(row["t"]), float(row["value"])))
            return cls(samples)
        rows = source
        samples = []
        for item in rows:
            if isinstance(item, dict):
                field, status, value, t = item.get("field"), item.get("status"), item.get("value"), item.get("t")
            else:
                field, status, value, t = (
                    getattr(item, "field", None),
                    getattr(item, "status", None),
                    getattr(item, "value", None),
                    getattr(item, "t", None),
                )
            if field == "timer" and status == "ok" and value is not None and t is not None:
                samples.append((float(t), float(value)))
        return cls(samples)

    def lookup(self, t: float, *, max_gap_s: float = 2.5) -> str | None:
        if not self._times:
            return None
        pos = bisect.bisect_right(self._times, t)
        prev_idx = pos - 1 if pos > 0 else None
        next_idx = pos if pos < len(self._times) else None
        if prev_idx is not None and t - self._times[prev_idx] <= 0.5:
            return format_game_clock(self._clocks[prev_idx])
        best_idx: int | None = None
        best_dt = max_gap_s + 1e-9
        for idx in (prev_idx, next_idx):
            if idx is None:
                continue
            dt = abs(t - self._times[idx])
            if dt <= best_dt and (best_idx is None or dt < best_dt):
                best_dt = dt
                best_idx = idx
        return None if best_idx is None else format_game_clock(self._clocks[best_idx])


def _event_clock(event: ReviewEvent, t: float, clock_index: GameClockIndex | None) -> str | None:
    if clock_index is not None:
        found = clock_index.lookup(t)
        if found is not None:
            return found
    meta = getattr(event, "meta", None) or {}
    if t == _anchor(event):
        if isinstance(meta.get("game_clock"), str) and meta["game_clock"]:
            return meta["game_clock"]
        if isinstance(meta.get("timer_s"), (int, float)):
            return format_game_clock(float(meta["timer_s"]))
    return None


def _template_row(
    event_id: str,
    event: ReviewEvent,
    video: pathlib.Path,
    *,
    clock_index: GameClockIndex | None = None,
) -> dict[str, Any]:
    ledge = isinstance(event, LedgeDepartureEvent)
    anchor_t = _anchor(event)
    row: dict[str, Any] = {
        "event_id": event_id,
        "event_type": "ledge_departure" if ledge else "stock_loss",
        "video": video.name,
        "source_id": event.source_id,
        "screen_side": event.screen_side,
        "t": anchor_t,
        "model_version": event.model_version,
    }
    clk = _event_clock(event, anchor_t, clock_index)
    if clk is not None:
        row["game_clock"] = clk
    if ledge:
        row |= {"t_grab": event.t_grab, "t_depart": event.t_depart, "ledge_side": event.ledge_side}
        clk_grab = _event_clock(event, event.t_grab, clock_index)
        if clk_grab is not None:
            row["game_clock_grab"] = clk_grab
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
    observations: str | pathlib.Path | Iterable[Any] | GameClockIndex | None = None,
) -> dict[str, Any]:
    """Write the review folder and return the paths and counts that went into it."""
    video_path, out_dir = pathlib.Path(video_path), pathlib.Path(out_dir)
    clock_index: GameClockIndex | None
    if observations is None:
        clock_index = None
    elif isinstance(observations, GameClockIndex):
        clock_index = observations
    else:
        clock_index = GameClockIndex.from_observations(observations)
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
            captions = []
            for name, t in moments:
                clk = _event_clock(event, t, clock_index)
                captions.append(f"{name}   {clk}" if clk is not None else f"{name}   {t:.2f} s")
            strip = contact_strip(frames, captions)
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
            row = _template_row(event_id, event, video_path, clock_index=clock_index)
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


_OPTION_LABELS = {"drop_double_jump": "drop-down double jump"}


def _option_label(option: str) -> str:
    return _OPTION_LABELS.get(option, option.replace("_", " "))


def _display_time(row: dict[str, Any], clock_key: str, sec_key: str) -> str:
    clk = row.get(clock_key)
    if isinstance(clk, str) and clk:
        return clk
    return f"{row[sec_key]:.2f} s"


def _prediction_sentence(row: dict[str, Any]) -> str:
    pred = row["predicted"]
    player = "P1 (left HUD, red)" if row["screen_side"] == "left" else "P2 (right HUD, blue)"
    conf = pred.get("confidence")
    conf_txt = f" (conf {conf:.2f})" if isinstance(conf, (int, float)) else ""
    if row["event_type"] == "ledge_departure":
        opt = _option_label(str(pred.get("observed_option") or "unknown"))
        out = str(pred.get("outcome_2s") or "unknown").replace("_", " ")
        grab_txt = _display_time(row, "game_clock_grab", "t_grab")
        depart_txt = _display_time(row, "game_clock", "t_depart")
        if grab_txt == depart_txt:
            held = max(0.0, float(row["t_depart"]) - float(row["t_grab"]))
            when_txt = f"grabbed {row['ledge_side']} ledge at {grab_txt} (held {held:.1f} s), departed"
        else:
            when_txt = f"grabbed {row['ledge_side']} ledge at {grab_txt}, departed at {depart_txt}"
        return f'Engine thinks: {player} {when_txt} via "{opt}" -> within 2 s: "{out}"{conf_txt}.'
    before = pred.get("stocks_before")
    after = pred.get("stocks_after")
    stocks_txt = f" ({before} -> {after})" if before is not None and after is not None else ""
    when_txt = _display_time(row, "game_clock", "t")
    return f"Engine thinks: {player} lost a stock{stocks_txt} at {when_txt}{conf_txt}."


def _card(number: int, row: dict[str, Any], strip: str, clip: str | None) -> str:
    ledge = row["event_type"] == "ledge_departure"
    side_cls = "side-left" if row["screen_side"] == "left" else "side-right"
    player = "P1 (left HUD, red tag)" if row["screen_side"] == "left" else "P2 (right HUD, blue tag)"
    where = f" at {row['ledge_side']} ledge" if ledge else ""
    kind = "Ledge departure" if ledge else "Stock loss"
    when = _display_time(row, "game_clock", "t")
    summary_text = _prediction_sentence(row)
    words = [(o, _option_label(o)) for o in OPTIONS]
    media = (
        f'<video controls muted loop playsinline preload="none" src="{html.escape(clip)}"></video>' if clip else ""
    )
    valid_q = (
        f"1. Did {player} actually grab and leave the {row['ledge_side']} ledge around {when}? "
        "(Choose yes even if the engine guessed the wrong option or outcome)"
        if ledge
        else f"1. Did {player} actually lose a stock around {when}?"
    )
    valid_opts = (
        [("true", "yes — real ledge departure"), ("false", "no — false detection or duplicate")]
        if ledge
        else [("true", "yes — real stock loss"), ("false", "no — false detection or duplicate")]
    )
    option = _choice(row, "observed_option", f"2. What did {player} visibly do at {when}?", words) if ledge else ""
    return f"""<article data-id="{html.escape(row["event_id"])}">
<h2>{number}. {kind} at {html.escape(when)} <span class="badge {side_cls}">{player}{where}</span></h2>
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
{_choice(row, "clip_valid", valid_q, valid_opts)}
{option}
{_choice(row, "outcome_2s", f"{3 if ledge else 2}. What happened to {player} within 2 s after {when}?", [(o, o.replace("_", " ")) for o in OUTCOMES])}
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
.save-status { font-size: 13px; color: #2a9d5c; font-weight: 600; }
.save-status.err { color: #d93838; }
input, button { font: inherit; } button { padding: 5px 12px; }
"""

_SCRIPT = """
const rows = JSON.parse(document.getElementById('rows').textContent);
const byId = Object.fromEntries(rows.map(r => [r.event_id, r]));
const key = 'smash-vl-review:' + rows.map(r => r.event_id + r.video + r.model_version).join('|');
const isServer = location.protocol === 'http:' || location.protocol === 'https:';
let saved = {};
try { saved = JSON.parse(localStorage.getItem(key) || '{}'); } catch (e) { saved = {}; }
const reviewer = document.getElementById('reviewer');
reviewer.value = saved.reviewer || '';
const blindToggle = document.getElementById('blind');
if (saved.blind !== undefined) blindToggle.checked = !!saved.blind;
document.body.classList.toggle('blind', blindToggle.checked);
const statusEl = document.getElementById('save-status');
const answers = saved.answers || {};
const parse = v => v === 'true' ? true : v === 'false' ? false : v;
function fields(card) { return [...card.querySelectorAll('fieldset')].map(f => f.dataset.field); }
function syncCardInputs(card) {
  const a = answers[card.dataset.id] || {};
  for (const input of card.querySelectorAll('input[type=radio]')) {
    const field = input.closest('fieldset').dataset.field;
    input.checked = a[field] !== undefined && a[field] !== null && String(a[field]) === input.value;
  }
  const notes = card.querySelector('[data-notes]');
  if (notes && notes !== document.activeElement) notes.value = a.notes || '';
}
function buildRows() {
  return rows.map(r => {
    const a = answers[r.event_id] || {};
    return {
      ...r,
      clip_valid: a.clip_valid !== undefined ? a.clip_valid : r.clip_valid,
      observed_option: a.observed_option !== undefined ? a.observed_option : r.observed_option,
      outcome_2s: a.outcome_2s !== undefined ? a.outcome_2s : r.outcome_2s,
      notes: a.notes !== undefined ? a.notes : r.notes,
      reviewer: reviewer.value || null,
    };
  });
}
let saveTimer = null;
async function saveToServer() {
  if (!isServer) return;
  statusEl.textContent = 'Saving...';
  statusEl.classList.remove('err');
  try {
    const resp = await fetch('/api/annotations', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ reviewer: reviewer.value || null, rows: buildRows() }),
    });
    if (!resp.ok) throw new Error('HTTP ' + resp.status);
    statusEl.textContent = 'Saved ✓';
  } catch (err) {
    statusEl.textContent = 'Save failed (check connection)';
    statusEl.classList.add('err');
  }
}
function scheduleSave(immediate = false) {
  if (!isServer) return;
  clearTimeout(saveTimer);
  if (immediate) { saveToServer(); return; }
  saveTimer = setTimeout(saveToServer, 300);
}
function refresh(shouldSave = true, immediate = false) {
  let done = 0;
  for (const card of document.querySelectorAll('article')) {
    const a = answers[card.dataset.id] || {};
    const full = a.clip_valid === false || fields(card).every(f => a[f] !== undefined && a[f] !== null);
    card.classList.toggle('done', full);
    done += full;
  }
  document.getElementById('count').textContent = done + ' of ' + rows.length + ' reviewed';
  try { localStorage.setItem(key, JSON.stringify({ reviewer: reviewer.value, blind: blindToggle.checked, answers })); } catch (e) { /* private mode */ }
  if (shouldSave) scheduleSave(immediate);
}
for (const card of document.querySelectorAll('article')) {
  const id = card.dataset.id;
  const a = answers[id] = answers[id] || {};
  const row = byId[id];
  syncCardInputs(card);
  for (const input of card.querySelectorAll('input[type=radio]')) {
    const field = input.closest('fieldset').dataset.field;
    input.addEventListener('change', () => { a[field] = parse(input.value); refresh(true, true); });
  }
  const confirmBtn = card.querySelector('[data-confirm]');
  if (confirmBtn) {
    confirmBtn.addEventListener('click', () => {
      a.clip_valid = true;
      if (row.predicted.observed_option != null) a.observed_option = row.predicted.observed_option;
      if (row.predicted.outcome_2s != null) a.outcome_2s = row.predicted.outcome_2s;
      syncCardInputs(card);
      refresh(true, true);
    });
  }
  const rejectBtn = card.querySelector('[data-reject]');
  if (rejectBtn) {
    rejectBtn.addEventListener('click', () => {
      a.clip_valid = false;
      syncCardInputs(card);
      refresh(true, true);
    });
  }
  const notes = card.querySelector('[data-notes]');
  notes.value = a.notes || '';
  notes.addEventListener('input', () => { a.notes = notes.value; refresh(true, false); });
}
reviewer.addEventListener('input', () => refresh(true, false));
blindToggle.addEventListener('change', () => {
  document.body.classList.toggle('blind', blindToggle.checked);
  refresh(false);
});
document.getElementById('save').addEventListener('click', async () => {
  if (isServer) {
    await saveToServer();
    return;
  }
  const text = buildRows().map(r => JSON.stringify(r)).join('\\n') + '\\n';
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob([text], { type: 'application/x-ndjson' }));
  link.download = 'annotations.jsonl';
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
});
async function loadFromServer() {
  if (!isServer) return;
  try {
    const resp = await fetch('/api/annotations', { cache: 'no-store' });
    if (!resp.ok) return;
    const data = await resp.json();
    if (data.reviewer && !reviewer.value) reviewer.value = data.reviewer;
    if (data.answers) {
      for (const [id, srv] of Object.entries(data.answers)) {
        if (!byId[id]) continue;
        const a = answers[id] = answers[id] || {};
        for (const k of ['clip_valid', 'observed_option', 'outcome_2s', 'notes']) {
          if (srv[k] !== undefined && srv[k] !== null && srv[k] !== '') a[k] = srv[k];
        }
      }
      for (const card of document.querySelectorAll('article')) syncCardInputs(card);
      refresh(false);
      statusEl.textContent = 'Loaded from server ✓';
    }
  } catch (err) { /* ignore */ }
}
refresh(false);
loadFromServer();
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
<button id="save" type="button">Save annotations.jsonl</button>
<span id="save-status" class="save-status"></span></header>
<p>Each card shows what the engine thinks happened for <strong>one specific player</strong> at the exact match clock.
Click <strong>✓ Confirm engine's read</strong> if it got all three right, click <strong>✕ Not a real event</strong> if it hallucinated an event,
or click the individual buttons below to correct only what was wrong. Answers auto-save when served over HTTP.</p>
{body}
<script type="application/json" id="rows">{data}</script>
<script>{_SCRIPT}</script>
</body>
</html>
"""


# ------------------------------------------------------------------------------ server


_RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")


def _load_saved_annotations(path: pathlib.Path) -> dict[str, Any]:
    if not path.is_file():
        return {"reviewer": None, "answers": {}}
    answers: dict[str, dict[str, Any]] = {}
    reviewer: str | None = None
    for row in read_jsonl(path):
        eid = row.get("event_id")
        if not isinstance(eid, str):
            continue
        if row.get("reviewer") and not reviewer:
            reviewer = str(row["reviewer"])
        answers[eid] = {
            "clip_valid": row.get("clip_valid"),
            "observed_option": row.get("observed_option"),
            "outcome_2s": row.get("outcome_2s"),
            "notes": row.get("notes") or "",
        }
    return {"reviewer": reviewer, "answers": answers}


def make_review_server(out_dir: str | pathlib.Path, *, host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer serving `out_dir/review.html`, media with Range support, and live JSONL saving."""
    root = pathlib.Path(out_dir).resolve()
    if not (root / "review.html").is_file():
        raise FileNotFoundError(f"missing review.html in {root}")
    annotations_path = root / "annotations.jsonl"

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return  # keep background logs clean

        def _send_json(self, payload: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _serve_file(self, target: pathlib.Path, *, head_only: bool = False) -> None:
            try:
                resolved = target.resolve()
                resolved.relative_to(root)
            except ValueError:
                self.send_error(HTTPStatus.FORBIDDEN)
                return
            if not resolved.is_file():
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            ctype, _ = mimetypes.guess_type(str(resolved))
            if resolved.suffix == ".html":
                ctype = "text/html; charset=utf-8"
            elif resolved.suffix == ".mp4":
                ctype = "video/mp4"
            ctype = ctype or "application/octet-stream"
            size = resolved.stat().st_size
            range_hdr = self.headers.get("Range")
            if range_hdr:
                match = _RANGE_RE.match(range_hdr.strip())
                if not match:
                    self.send_error(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    return
                start_s, end_s = match.groups()
                if start_s == "" and end_s == "":
                    self.send_error(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    return
                if start_s == "":
                    length = int(end_s)
                    start = max(0, size - length)
                    end = size - 1
                else:
                    start = int(start_s)
                    end = int(end_s) if end_s else size - 1
                if start >= size or end < start:
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return
                end = min(end, size - 1)
                chunk_len = end - start + 1
                self.send_response(HTTPStatus.PARTIAL_CONTENT)
                self.send_header("Content-Type", ctype)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                self.send_header("Content-Length", str(chunk_len))
                self.end_headers()
                if not head_only:
                    with open(resolved, "rb") as fh:
                        fh.seek(start)
                        remaining = chunk_len
                        while remaining > 0:
                            buf = fh.read(min(65536, remaining))
                            if not buf:
                                break
                            self.wfile.write(buf)
                            remaining -= len(buf)
                return
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            if resolved.suffix == ".html":
                self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(size))
            self.end_headers()
            if not head_only:
                with open(resolved, "rb") as fh:
                    shutil.copyfileobj(fh, self.wfile)

        def do_HEAD(self) -> None:
            path = unquote(urlparse(self.path).path)
            if path in ("/", "/review.html"):
                self._serve_file(root / "review.html", head_only=True)
                return
            if path.startswith(("/clips/", "/strips/")):
                self._serve_file(root / path.lstrip("/"), head_only=True)
                return
            self.send_error(HTTPStatus.NOT_FOUND)

        def do_GET(self) -> None:
            path = unquote(urlparse(self.path).path)
            if path in ("/", "/review.html"):
                self._serve_file(root / "review.html")
                return
            if path == "/api/annotations":
                self._send_json(_load_saved_annotations(annotations_path))
                return
            if path.startswith(("/clips/", "/strips/")):
                self._serve_file(root / path.lstrip("/"))
                return
            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            path = unquote(urlparse(self.path).path)
            if path != "/api/annotations":
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            try:
                length = int(self.headers.get("Content-Length") or "0")
                if length <= 0 or length > 2_000_000:
                    self.send_error(HTTPStatus.BAD_REQUEST, "invalid body size")
                    return
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                rows = payload.get("rows")
                if not isinstance(rows, list):
                    self.send_error(HTTPStatus.BAD_REQUEST, "missing rows list")
                    return
            except (ValueError, json.JSONDecodeError):
                self.send_error(HTTPStatus.BAD_REQUEST, "invalid json")
                return
            tmp = annotations_path.with_suffix(".jsonl.tmp")
            write_jsonl(tmp, rows)
            os.replace(tmp, annotations_path)
            self._send_json({"ok": True, "saved": len(rows), "path": annotations_path.name})

    return ThreadingHTTPServer((host, port), Handler)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export or serve a human review sheet for ledge or stock-loss events.")
    parser.add_argument("--video", help="source video (required unless --serve is used on an existing folder)")
    parser.add_argument("--events", help="JSONL of ledge departures or stock losses")
    parser.add_argument("--out", required=True, help="gitignored output folder, e.g. data/review/v1")
    parser.add_argument("--no-clips", action="store_true", help="only strips, no MP4 clips")
    parser.add_argument("--blind", action="store_true", help="hide engine predictions by default")
    parser.add_argument(
        "--observations",
        help="observations JSONL or JSONL.gz with timer rows, to display game clock (e.g. 6:30) instead of elapsed seconds",
    )
    parser.add_argument("--serve", action="store_true", help="serve the review sheet over HTTP with auto-save to annotations.jsonl")
    parser.add_argument("--host", default="127.0.0.1", help="bind host for --serve (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="bind port for --serve (default: 8765)")
    args = parser.parse_args(argv)
    if args.video or args.events:
        if not (args.video and args.events):
            parser.error("--video and --events must be passed together")
        done = export_review(
            args.video,
            load_events(args.events),
            args.out,
            clips=not args.no_clips,
            blind=args.blind,
            observations=args.observations,
        )
        print(f"{done['events']} events, {len(done['clips'])} clips: {done['html']}")
    elif not args.serve:
        parser.error("pass --video and --events to export, or --serve on an existing --out folder")
    if args.serve:
        server = make_review_server(args.out, host=args.host, port=args.port)
        actual_host, actual_port = server.server_address[:2]
        print(f"Serving {args.out} at http://{actual_host}:{actual_port}/ (auto-saving to annotations.jsonl)", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
