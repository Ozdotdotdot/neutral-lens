"""Causal stock-loss events from several independent video-only signals.

Observations in, `StockLossEvent`s out: this module never imports ground-truth telemetry
or game internals.

- `SplashSignalDetector` sees the central `N - M` count shown after a stock loss.
- `GameEndDetector` sees the `GAME!` or `GAME SET` banner.
- `StockLossDetector` fuses those (both optional) with damage and stock-icon rows.

There is no damage threshold: early KOs and 0% self-destructs count like any other.
`StockLossEvent.t` is when the loss was first visible, `decided_t` is when enough evidence
had arrived to say so. `confidence` ranks events by evidence; it is not a probability.
"""

from __future__ import annotations

import heapq
import json
from dataclasses import dataclass, field
from typing import Any, Iterable, Iterator, Literal

import cv2
import numpy as np

from smash_vl.geometry import ScreenGeometry
from smash_vl.readers.timer import _is_duplicate_frame
from smash_vl.schema import Observation, StockLossEvent

cv2.setNumThreads(1)

MODEL_VERSION = "stock-loss-multisignal-v3"
SPLASH_VERSION = "stock-splash-v2"
GAME_END_VERSION = "game-end-banner-v3"
Side = Literal["left", "right"]
SIDES: tuple[Side, Side] = ("left", "right")

# Canonical 1280x720 `x, y, w, h` boxes, measured on real broadcasts (docs/HUD-LAYOUTS.md).
SPLASH_LAYOUT: dict = {
    "screen": [1280, 720],
    "roi": [260, 220, 760, 170],
    "scale": 1,
    "dash": [607, 299, 66, 24],  # inside the white dash, which fills x 602..678, y 294..328
    "rim": {  # the dark outline on each side of it, about 4 px thick
        "top": [612, 290, 56, 3],
        "bottom": [612, 329, 56, 3],
        "left": [598, 302, 3, 18],
        "right": [679, 302, 3, 18],
    },
    "left_digit": [300, 236, 180, 150],
    "right_digit": [800, 236, 180, 150],
}
GAME_END_LAYOUT: dict = {
    "screen": [1280, 720],
    "roi": [230, 110, 820, 275],
    "scale": 1,
    # One line of banner text each: `GAME!`, and the upper line of the Japanese `GAME SET`.
    "lines": [[262, 205, 750, 155], [290, 128, 690, 155]],
    "columns": 10,
    "min_lettered": 6,
}


# --------------------------------------------------------------------------- signals


class _GlobalSignal:
    """Shared streaming part of the two central-screen detectors.

    Emits one row per frame: `True` once the picture-level score has held for `need`
    distinct pictures, `False` when absent, and an explicit `None` while undecided.
    `strong_need` pictures are enough if each of them reaches `strong_score`.
    `meta["onset_t"]` is the first picture of the current appearance.
    """

    strong_score = float("inf")
    strong_need = 2

    field_name = ""
    default_layout: dict = {}
    version = ""

    def __init__(
        self,
        geometry: ScreenGeometry,
        *,
        layout: dict | None = None,
        need: int = 2,
        min_score: float = 0.5,
        source_id: str | None = None,
        geometry_id: str | None = None,
        dup_tol: float = 0.15,
    ):
        self.geometry = geometry
        self.layout = {**self.default_layout, **(layout or {})}
        self.need = need
        self.min_score = min_score
        self.source_id = source_id
        self.geometry_id = geometry_id or geometry.mode
        self.dup_tol = dup_tol
        self.picture_id = -1
        self._pictures = 0
        self._strong = 0
        self._onset: float | None = None
        self._matrix: np.ndarray | None = None
        self._shape: tuple[int, ...] | None = None
        self._prev_thumb: np.ndarray | None = None
        self._prev_roi: np.ndarray | None = None
        self._seen_since: float | None = None

    def measure(self, roi: np.ndarray, grey: np.ndarray) -> float:
        """Score from 0 to 1 of one picture, given the BGR ROI and its grey version."""
        raise NotImplementedError

    def box(self, image: np.ndarray, box: list[int]) -> np.ndarray:
        x, y, w, h = box
        x0, y0, _, _ = self.layout["roi"]
        return image[y - y0 : y - y0 + h, x - x0 : x - x0 + w]

    def push(self, frame: int, t: float, picture: np.ndarray) -> Observation:
        if self._shape != picture.shape[:2]:
            self._shape = picture.shape[:2]
            self._matrix = self.geometry.roi_matrix(self.layout, picture.shape)
        _, _, w, h = self.layout["roi"]
        out = cv2.warpPerspective(
            picture, self._matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        grey = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY).astype(np.float32)
        thumb = cv2.resize(picture, (64, 36), interpolation=cv2.INTER_AREA)
        is_dup = _is_duplicate_frame(self._prev_thumb, thumb, self._prev_roi, grey, self.dup_tol)
        t_round = round(float(t), 3)
        score = self.measure(out, grey)
        shown = score >= self.min_score
        if not is_dup:
            self.picture_id += 1
            self._prev_thumb, self._prev_roi = thumb, grey
            self._pictures = self._pictures + 1 if shown else 0
            self._strong = self._strong + 1 if score >= self.strong_score else 0
        if not shown:
            self._pictures, self._strong, self._onset = 0, 0, None
        elif self._onset is None:
            self._onset = t_round
        enough = self._pictures >= self.need or self._strong >= self.strong_need
        value = None if shown and not enough else shown
        row = Observation(
            frame=frame,
            t=t_round,
            seen_since=self._seen_since,
            screen_side="global",
            field=self.field_name,
            value=value,
            confidence=round(score, 4),
            status="starting" if value is None else "ok",
            why="starting" if value is None else ("shown" if value else "not shown"),
            model_version=self.version,
            picture_id=self.picture_id,
            decided_t=t_round,
            source_id=self.source_id,
            geometry_id=self.geometry_id,
            meta={"onset_t": self._onset, "score": round(score, 4), "duplicate_frame": is_dup},
        )
        self._seen_since = t_round
        return row

    def observe(self, frames: Iterable[tuple[int, float, np.ndarray]]) -> Iterator[Observation]:
        for n, t, picture in frames:
            yield self.push(n, t, picture)


class SplashSignalDetector(_GlobalSignal):
    """Central `N - M` splash: an evenly white dash with a dark outline, between two big digits.

    Only the outline is dark. What lies beyond it is the stage, often lit up by the KO
    itself, so nothing is asked of it. Levels are relative to the dash: camera gain cancels.
    """

    field_name = "stock_splash"
    default_layout = SPLASH_LAYOUT
    version = SPLASH_VERSION

    def measure(self, roi: np.ndarray, grey: np.ndarray) -> float:
        dash = self.box(grey, self.layout["dash"])
        white = float(np.median(dash))
        if white < 90.0:
            return 0.0
        even = float(np.percentile(dash, 5)) / white
        rim = max(float(np.median(self.box(grey, box))) for box in self.layout["rim"].values()) / white
        ink = min(float((self.box(grey, self.layout[f"{side}_digit"]) >= 0.7 * white).mean()) for side in SIDES)
        if ink < 0.05:
            return 0.0
        return float(np.clip((even - 0.6) / 0.3, 0, 1) * np.clip((0.85 - rim) / 0.3, 0, 1))


class GameEndDetector(_GlobalSignal):
    """`GAME!` / `GAME SET` banner: vivid yellow-green letters on black, all along the line.

    Finds the end-of-match banner family; `TIME!` may look alike, which is why the banner
    alone never makes a stock loss in `StockLossDetector`. Bright edges say nothing here:
    platforms and KO beams have those too. Black next to vivid yellow-green in nearly every
    part of the line, with hardly any other colour but white, is what stages do not show.

    Broadcasts often cut to the players 0.15 s after the banner has settled. That leaves two
    pictures at 10 to 15 per second, so two clear ones count whatever `need` says.
    """

    strong_score = 0.75  # settled banners score 0.8 to 1; nothing else in DEV reached 0.5
    field_name = "game_end"
    default_layout = GAME_END_LAYOUT
    version = GAME_END_VERSION

    def measure(self, roi: np.ndarray, grey: np.ndarray) -> float:
        top = float(np.percentile(grey, 99))
        if top < 90.0:
            return 0.0
        blue, green, red = (roi[:, :, i].astype(np.float32) for i in range(3))
        ink = (green >= 0.55 * top) & (blue <= 0.65 * green) & (red <= 1.15 * green)
        black = roi.max(axis=2) <= 0.22 * top
        # The letters fade from yellow to green. Those of `GO!` go from yellow to red.
        pure_green = red <= 0.75 * green
        other = ~(ink | black | (roi.min(axis=2) >= 0.6 * top))
        best = 0.0
        for box in self.layout["lines"]:
            shares = [
                np.sort([part.mean() for part in np.array_split(self.box(mask, box), self.layout["columns"], axis=1)])
                for mask in (ink, black)
            ]
            # Black backing nearly everywhere, letters in most parts: a shine crosses the
            # letters and turns some of them white for a moment.
            letters, backing = shares[0][-self.layout["min_lettered"]], shares[1][1]
            plain = np.clip((0.42 - float(self.box(other, box).mean())) / 0.12, 0, 1)
            inked = self.box(ink, box)
            plain *= np.clip(float(self.box(pure_green, box)[inked].mean()) / 0.15, 0, 1) if inked.any() else 0.0
            best = max(best, float(np.clip(letters / 0.12, 0, 1) * np.clip(backing / 0.15, 0, 1) * plain))
        return best


def observe_stock_signals(
    frames: Iterable[tuple[int, float, np.ndarray]],
    geometry: ScreenGeometry,
    *,
    source_id: str | None = None,
    geometry_id: str | None = None,
) -> Iterator[Observation]:
    """Stream `stock_splash` then `game_end` rows for each frame in one decode pass."""
    detectors = [
        SplashSignalDetector(geometry, source_id=source_id, geometry_id=geometry_id),
        GameEndDetector(geometry, need=3, source_id=source_id, geometry_id=geometry_id),
    ]
    for n, t, picture in frames:
        for detector in detectors:
            yield detector.push(n, t, picture)


def merge_observations(*streams: Iterable[Observation]) -> Iterator[Observation]:
    """Lazily merge per-reader streams (each already in time order) into one causal stream."""
    return heapq.merge(*streams, key=lambda o: o.t)


# ---------------------------------------------------------------------------- fusion


@dataclass(slots=True)
class _Candidate:
    """One possible stock loss on one side, waiting for evidence."""

    source: Observation
    seen_since: float | None
    prior_damage: float | None
    level: float | None = None  # highest number read just before; `prior_damage` may be a misread one
    blank_t: float | None = None
    icon_t: float | None = None
    icon_before: int | None = None
    icon_after: int | None = None
    icon_score: float = 1.0
    icons_missing: int = 0
    respawn_t: float | None = None
    unchanged_icons: int = 0
    damage_went_on: int = 0
    icon_stayed: bool = False  # the old stock count was still read after the blank began
    numbers_inside: list[tuple[float, float]] = field(default_factory=list)  # (number, next blank)

    def skip_hit_flash(self) -> None:
        """Move the blank past a number that was read before the icon went.

        The last hit makes the digits glow, which reads as a short blank. If the number then
        shows once more, the fighter was still alive and the real blank began after it.
        """
        for number_t, blank_again_t in self.numbers_inside:
            if self.blank_t is not None and self.icon_t is not None and self.blank_t < number_t <= self.icon_t:
                self.blank_t, self.seen_since = blank_again_t, number_t

    @property
    def onset(self) -> float:
        return min(t for t in (self.blank_t, self.icon_t) if t is not None)


@dataclass(slots=True)
class _Side:
    # Damage: `blank_run_t` is the start of the current blank run, if any.
    damage: float | None = None
    damage_t: float | None = None
    armed: bool = False
    blank_run_t: float | None = None
    blank_run_since: float | None = None
    last_blank_t: float | None = None
    last_run_t: float | None = None
    alone_s: float = 0.0
    returned: int = 0
    returned_id: int | None = None
    returned_t: float | None = None
    recent: list[tuple[float, float]] = field(default_factory=list)  # (t, number) of the last second
    # Stock icons: `uncounted` losses were already reported before the icons showed them.
    # It is negative while the icons show a loss that the damage number disproved.
    stocks: int | None = None
    stocks_t: float | None = None
    uncounted: int = 0
    candidate: _Candidate | None = None
    last_event: StockLossEvent | None = None


@dataclass(slots=True)
class _Signal:
    t: float
    score: float
    owner: Side | None = None


@dataclass(slots=True)
class _SignalTrack:
    last_true: float | None = None
    seen: list[_Signal] = field(default_factory=list)


class StockLossDetector:
    """Strictly causal fusion of damage, icon, splash, and banner rows into stock losses.

    Feed rows in time order with `push`; it returns the events decided by that row. Call
    `flush` when the stream ends. `process_stream` does both.

    Two independent signals within `window_s` of the onset decide at once (`ok`). One
    signal must last `sustain_s` and is decided only when the window closes (`weak`), so a
    later second signal can still make it `ok`. Central signals carry no side: they only
    support a side that already has its own evidence, and support nothing if both sides do.

    The last icon can be too faint to read, and a menu or hit shake can hide the number, so a
    blank backed by only one doubtful signal (see `_awaits_return`) waits up to `return_s`. If
    the number comes back at its old value or higher, the fighter never respawned and the
    candidate is dropped. Waiting delays `decided_t`; `t` stays the start of the blank, or of
    the real blank if an icon seen meanwhile shows that the first one was only a hit flash.

    A game may end off screen: the last stock goes and the broadcast cuts to the players. If
    a side on its last stock went blank alone, and `cut_after_s` later at most the whole HUD
    went too and stayed away for `cut_hold_s`, the cut is evidence (`hud_cut_after_last_stock`).
    A cut in mid-game is not: there both readouts vanish at once, or stocks are left, or the
    HUD is soon back.

    `rejected` keeps the dropped candidates with the reason, for error analysis.
    """

    def __init__(
        self,
        *,
        window_s: float = 4.0,
        sustain_s: float = 1.2,
        cooldown_s: float = 2.5,
        together_s: float = 0.15,
        lookback_s: float = 0.5,
        respawn_damage: float = 2.0,
        respawn_blank_s: float = 0.5,
        respawn_blank_low_s: float = 1.0,
        stock_memory_s: float = 10.0,
        rearm_after_game_s: float = 4.0,
        cut_alone_s: float = 0.3,
        cut_after_s: float = 1.2,
        cut_hold_s: float = 2.5,
        return_s: float = 1.5,
        return_unseen_s: float = 1.0,
        return_damage: float = 10.0,
        return_slack: float = 2.0,
        model_version: str = MODEL_VERSION,
    ):
        self.window_s = window_s
        self.sustain_s = sustain_s
        self.cooldown_s = cooldown_s
        self.together_s = together_s
        self.lookback_s = lookback_s
        self.respawn_damage = respawn_damage
        self.respawn_blank_s = respawn_blank_s
        self.respawn_blank_low_s = respawn_blank_low_s
        self.stock_memory_s = stock_memory_s
        self.rearm_after_game_s = rearm_after_game_s
        self.cut_alone_s = cut_alone_s
        self.cut_after_s = cut_after_s
        self.cut_hold_s = cut_hold_s
        self.return_s = return_s
        self.return_unseen_s = return_unseen_s
        self.return_damage = return_damage
        self.return_slack = return_slack
        self.model_version = model_version
        self.clock: float | None = None
        self.rejected: list[dict[str, Any]] = []
        self._sides: dict[Side, _Side] = {side: _Side() for side in SIDES}
        self._signals = {"stock_splash": _SignalTrack(), "game_end": _SignalTrack()}
        self._game_end: _Signal | None = None
        self._hud_t: float | None = None  # last time any part of the HUD was read

    # ---- streaming interface

    def push(self, obs: Observation) -> list[StockLossEvent]:
        if self.clock is not None and obs.t < self.clock:
            raise ValueError(
                f"observations must be in time order (got t={obs.t} after {self.clock}); use merge_observations"
            )
        self.clock = obs.t
        events = self._close_windows()
        if obs.status == "ok" and obs.value is not None and obs.field in ("timer", "damage_pct", "stocks"):
            self._hud_t = obs.t
        if obs.field == "damage_pct" and obs.screen_side in SIDES:
            self._on_damage(obs.screen_side, obs)
        elif obs.field == "stocks" and obs.screen_side in SIDES:
            self._on_stocks(obs.screen_side, obs)
        elif obs.field in self._signals:
            self._on_signal(obs)
        return events + self._confirm()

    def flush(self) -> list[StockLossEvent]:
        """Decide what is still open at the end of the stream from what was seen so far."""
        events = []
        for side in SIDES:
            event = self._close(side, truncated=True)
            if event:
                events.append(event)
        return events

    def process_stream(self, observations: Iterable[Observation], *, flush: bool = True) -> Iterator[StockLossEvent]:
        for obs in observations:
            yield from self.push(obs)
        if flush:
            yield from self.flush()

    # ---- one row at a time

    def _on_damage(self, side: Side, obs: Observation) -> None:
        s, t = self._sides[side], obs.t
        if obs.status == "blank" or obs.meta.get("raw_status") == "blank":
            if s.returned and s.candidate and s.blank_run_t is not None:
                s.candidate.numbers_inside.append((s.returned_t, t))
            s.returned, s.returned_id = 0, None
            if s.blank_run_t is None:
                s.blank_run_t = s.last_run_t = t
                s.blank_run_since = s.damage_t if s.damage_t is not None else obs.seen_since
                s.alone_s = 0.0
                if s.candidate and s.candidate.blank_t is None and s.candidate.damage_went_on >= 3:
                    # The number outlived the icon, so this blank is not part of that loss.
                    self._disprove(side, "damage went on without a break")
                if s.candidate and s.candidate.blank_t is None:
                    s.candidate.blank_t = t
                elif s.candidate is None and s.armed and self._may_open(side, t):
                    s.candidate = _Candidate(obs, s.blank_run_since, s.damage, self._level(side, t), blank_t=t)
                s.armed = False
            elif self._sides[self._other(side)].blank_run_t is None:
                s.alone_s += t - (s.last_blank_t if s.last_blank_t is not None else t)
            s.last_blank_t = t
            return

        if obs.value is None or obs.status not in ("ok", "weak"):
            return
        value = float(obs.value)
        self._rearm()
        c = s.candidate
        low = value <= self.respawn_damage
        if s.blank_run_t is not None:
            known_high = s.damage is not None and s.damage > self.respawn_damage
            least = self.respawn_blank_s if known_high else self.respawn_blank_low_s
            if low and obs.status == "ok" and t - s.blank_run_t >= least:
                s.recent = []
                if c:
                    c.respawn_t = t
            else:
                # One stray number inside a real blank must not undo it; two pictures do.
                if obs.picture_id is None or obs.picture_id != s.returned_id:
                    s.returned += 1
                    s.returned_id, s.returned_t = obs.picture_id, t
                if s.returned < 2:
                    return
                if c and c.level is not None and self.return_damage <= c.level <= value + self.return_slack:
                    self._disprove(side, "damage came back")
                    c = None
                elif c and c.icon_t is not None:
                    c.blank_t = None
                elif c:
                    self._reject(side, "damage came back")
            s.blank_run_t = s.last_blank_t = None
            s.returned, s.returned_id = 0, None
        elif c and c.blank_t is None and c.prior_damage is not None:
            if low and c.prior_damage > self.respawn_damage and obs.status == "ok":
                # A respawn takes a while. A number that drops at once has lost a digit.
                if s.damage_t is None or t - s.damage_t >= self.respawn_blank_s:
                    c.respawn_t = t
            elif not low and value >= c.prior_damage and t >= c.onset + 0.5 and c.respawn_t is None:
                c.damage_went_on += 1
        s.damage, s.damage_t, s.armed = value, t, True
        s.recent = [x for x in s.recent if x[0] >= t - 1.0] + [(t, value)]

    def _on_stocks(self, side: Side, obs: Observation) -> None:
        if obs.value is None or obs.status != "ok":
            return
        self._rearm()
        s, t, now = self._sides[side], obs.t, int(obs.value)
        before, s.stocks, s.stocks_t = s.stocks, now, t
        c = s.candidate
        if before is None:
            return
        if now == before:
            if s.uncounted > 0 and s.last_event and t > s.last_event.t + self.window_s:
                s.uncounted = 0  # The icons never confirmed that event; do not hide the next one.
            if s.uncounted < 0:
                return  # these icons already show one loss too many, so they contradict nothing
            if c and c.icon_t is None and t >= c.onset + 1.0:
                c.unchanged_icons += 1
            if c and c.icon_t is None and t > c.onset + self.together_s:
                c.icon_stayed = True
            return
        if now > before:
            s.uncounted = 0
            self._game_end = None
            if c:
                self._reject(side, "stock count went up")
            return

        lost = before - now - s.uncounted
        s.uncounted = 0
        if lost <= 0:
            return
        onset = obs.meta.get("since_t")
        onset = t if onset is None else min(float(onset), t)
        if (c is None or onset < c.onset) and not self._may_open(side, onset):
            return
        seen = obs.meta.get("before_since_t")
        seen = obs.seen_since if seen is None else float(seen)
        if c is None:
            c = s.candidate = _Candidate(obs, seen, s.damage, self._level(side, onset))
            # The damage may have been blank already without a number ever being read before it.
            run, event = s.blank_run_t, s.last_event
            if run is not None and run >= onset - self.window_s and (
                event is None or run >= event.t + self.cooldown_s
            ):
                c.blank_t = run
                if run < onset:
                    c.seen_since = s.blank_run_since
        elif onset < c.onset:
            c.seen_since = seen
        c.icon_t = onset if c.icon_t is None else min(c.icon_t, onset)
        c.icon_before = now + lost if c.icon_before is None else c.icon_before
        c.icon_after = now
        c.icons_missing = c.icon_before - now - 1
        c.icon_score = 1.0 if obs.confidence is None else float(np.clip(obs.confidence, 0, 1))

    def _on_signal(self, obs: Observation) -> None:
        if not obs.value or obs.status not in ("ok", "weak"):
            return
        track = self._signals[obs.field]
        fresh = track.last_true is None or obs.t - track.last_true > 1.0
        track.last_true = obs.t
        if not fresh:
            return
        onset = obs.meta.get("onset_t")
        signal = _Signal(
            obs.t if onset is None else min(float(onset), obs.t),
            1.0 if obs.confidence is None else float(np.clip(obs.confidence, 0, 1)),
        )
        track.seen = [x for x in track.seen if x.t >= obs.t - 2 * self.window_s] + [signal]
        if obs.field == "game_end":
            self._game_end = signal
        # A loss reported moments ago explains this signal; it must not support the other side.
        for side in SIDES:
            event = self._sides[side].last_event
            if signal.owner is None and event and self._covers(signal, event.t):
                signal.owner = side

    # ---- evidence

    @staticmethod
    def _other(side: Side) -> Side:
        return "right" if side == "left" else "left"

    def _covers(self, signal: _Signal, onset: float) -> bool:
        return onset - self.lookback_s <= signal.t <= onset + self.window_s

    def _rearm(self) -> None:
        """A HUD readable well after the banner means a new match (or a false banner)."""
        shown = self._signals["game_end"].last_true
        if self._game_end and shown is not None and self.clock > shown + self.rearm_after_game_s:
            self._game_end = None

    def _may_open(self, side: Side, onset: float) -> bool:
        event = self._sides[side].last_event
        reason = None
        if event and onset < event.t + self.cooldown_s:
            reason = "cooldown"
        elif self._game_end and onset > self._game_end.t + self.lookback_s:
            reason = "after the game ended"
        if reason:
            self.rejected.append({"t": onset, "screen_side": side, "why": reason, "decided_t": self.clock})
        return reason is None

    def _stocks_before(self, side: Side) -> int | None:
        s = self._sides[side]
        if s.candidate and s.candidate.icon_before is not None:
            return s.candidate.icon_before
        if s.stocks is None or s.stocks_t is None or self.clock - s.stocks_t > self.stock_memory_s:
            return None
        left = s.stocks - s.uncounted
        return left if left > 0 else None

    def _shared_blank(self, side: Side) -> bool:
        """Both damage readouts vanished together: a hidden HUD looks exactly like this."""
        c, other = self._sides[side].candidate, self._sides[self._other(side)]
        return bool(
            c
            and c.blank_t is not None
            and other.last_run_t is not None
            and abs(other.last_run_t - c.blank_t) <= self.together_s
        )

    def _outlived(self, side: Side) -> bool:
        """The other side's number was read after this side's blank had begun."""
        c, other = self._sides[side].candidate, self._sides[self._other(side)]
        return other.damage_t is not None and other.damage_t > c.blank_t + self.together_s

    def _cut_after_last_stock(self, side: Side, hold_s: float) -> bool:
        """This side lost its number alone, on its last stock, and then the whole HUD went."""
        s = self._sides[side]
        c, theirs = s.candidate, self._sides[self._other(side)]
        if c.blank_t is None or s.blank_run_t is None or s.returned or c.respawn_t is not None:
            return False
        # A count never rises within a game, so an old reading of 1 still holds.
        if s.stocks is None or s.stocks - s.uncounted != 1 or c.icon_stayed:
            return False
        # KO effects may hide the winner's number until the cut. Then only counts can tell.
        if not self._outlived(side) and (theirs.stocks is None or theirs.stocks - theirs.uncounted < 2):
            return False
        if self._hud_t is None or self.clock < self._hud_t + hold_s:
            return False
        return c.blank_t + self.cut_alone_s <= self._hud_t <= c.blank_t + self.cut_after_s

    def _find_signal(self, side: Side, name: str) -> _Signal | None:
        """The latest central signal that can only belong to this side's candidate."""
        c, other = self._sides[side].candidate, self._sides[self._other(side)]
        rival = other.candidate
        mine, theirs = self._stocks_before(side), self._stocks_before(self._other(side))
        # If the other side's damage was unreadable, that side may be the one that lost.
        unsure = other.damage_t is not None and other.damage_t < c.onset - 1.0
        for signal in reversed(self._signals[name].seen):
            if signal.owner is not None or not self._covers(signal, c.onset):
                continue
            ending = name == "game_end"
            if ending and mine not in (None, 1):
                continue
            if ending and unsure and theirs in (None, 1):
                continue
            if rival is None or not self._covers(signal, rival.onset):
                return signal
            if not ending:
                continue
            if theirs not in (None, 1):
                return signal
            # The loser's damage goes first; the winner's only when the HUD is taken down.
            if mine == theirs and c.onset < rival.onset - self.together_s:
                return signal
            if mine == 1 and theirs is None:
                return signal
        return None

    def _evidence(self, side: Side, truncated: bool = False) -> dict[str, float]:
        c = self._sides[side].candidate
        out: dict[str, float] = {}
        shared = self._shared_blank(side)
        high = c.prior_damage is not None and c.prior_damage > self.respawn_damage
        respawned = c.respawn_t is not None and (high or (not shared and c.unchanged_icons < 2))
        ending = self._find_signal(side, "game_end")
        theirs = self._stocks_before(self._other(side))
        last_stock = self._stocks_before(side) == 1 and theirs is not None and theirs > 1
        # KO effects may cover the winner's number for a moment. If it is back while this one
        # is still away, the HUD was not hidden after all.
        alone = not shared or (self._sides[side].blank_run_t is not None and self._outlived(side))
        if c.blank_t is not None and (
            alone or c.icon_t is not None or respawned or (ending is not None and last_stock)
        ):
            out["damage_blank"] = 1.0
        if c.icon_t is not None:
            out["icon_drop"] = c.icon_score
        if not out:
            return out
        splash = self._find_signal(side, "stock_splash")
        if splash:
            out["stock_splash"] = splash.score
        if respawned:
            out["respawn_zero"] = 1.0
        if ending:
            out["game_end"] = ending.score
        elif self._cut_after_last_stock(side, self.cut_alone_s if truncated else self.cut_hold_s):
            out["hud_cut_after_last_stock"] = 0.7
        return out

    def _level(self, side: Side, onset: float) -> float | None:
        """The highest damage read in the second before `onset`: 62 may be misread as 2."""
        s = self._sides[side]
        return max([v for t, v in s.recent if onset - 1.0 <= t], default=s.damage)

    def _awaits_return(self, side: Side, evidence: dict[str, float]) -> bool:
        """The number may still come back and show that nothing was lost.

        Doubtful are the last icon going (it is often faint), any icon that went while the
        number was still there, and the central splash, which names no side.
        """
        s = self._sides[side]
        c = s.candidate
        if c.blank_t is None or c.level is None or c.level < self.return_damage:
            return False
        if len(evidence) < 2 or not set(evidence) <= {"damage_blank", "icon_drop", "stock_splash"}:
            return False
        if "icon_drop" in evidence:
            if c.icon_after != 0 and c.icon_t >= c.blank_t - self.together_s - 1e-6:
                return False
        # With no icon to be read at all, a splash is worth more than next to an unchanged count.
        contested = "icon_drop" in evidence or c.icon_stayed
        if self.clock < c.blank_t + (self.return_s if contested else self.return_unseen_s) - 1e-6:
            return True
        # One picture with a number is not yet an answer; give the next ones a chance.
        return s.returned > 0 and self.clock < s.returned_t + 0.5

    # ---- decisions

    def _confirm(self) -> list[StockLossEvent]:
        events = []
        for side in SIDES:
            s = self._sides[side]
            if s.candidate is None:
                continue
            evidence = self._evidence(side)
            if len(evidence) < 2 or self._awaits_return(side, evidence):
                continue
            if not {"icon_drop", "respawn_zero"} & set(evidence):
                # Only the blank names a side. Wait to see that the other side did not vanish
                # with it, and that it is not a one-picture flicker.
                if self.clock <= s.candidate.onset + self.together_s or s.returned:
                    continue
            events.append(self._emit(side, evidence, "ok"))
        return events

    def _close_windows(self) -> list[StockLossEvent]:
        events = []
        for side in SIDES:
            c = self._sides[side].candidate
            if c and self.clock > c.onset + self.window_s and not self._awaits_return(side, self._evidence(side)):
                event = self._close(side)
                if event:
                    events.append(event)
        return events

    def _close(self, side: Side, truncated: bool = False) -> StockLossEvent | None:
        s = self._sides[side]
        c = s.candidate
        if c is None:
            return None
        evidence = self._evidence(side, truncated)
        if len(evidence) >= 2:
            # The stream ended before the number could come back: nothing speaks against it.
            if self._awaits_return(side, evidence) and not s.returned:
                return self._emit(side, evidence, "ok", truncated)
            # Held back only by the `together_s` check, so the stream ended inside it.
            return self._emit(side, evidence, "weak", truncated)
        reason = None
        if not evidence:
            reason = "both damage readouts vanished together"
        elif "icon_drop" in evidence:
            if self.clock - c.icon_t < self.sustain_s:
                reason = "icon drop too short"
            elif c.damage_went_on >= 3:
                reason = "damage went on without a break"
        elif s.alone_s < self.sustain_s - 1e-6:
            reason = "blank too short, or the other side was blank too"
        elif c.unchanged_icons >= 2:
            reason = "icons show no loss"
        if reason:
            (self._disprove if c.damage_went_on >= 3 else self._reject)(side, reason)
            return None
        return self._emit(side, evidence, "weak", truncated)

    def _reject(self, side: Side, why: str) -> None:
        s = self._sides[side]
        self.rejected.append({"t": s.candidate.onset, "screen_side": side, "why": why, "decided_t": self.clock})
        s.candidate = None

    def _disprove(self, side: Side, why: str) -> None:
        """Drop a candidate whose number stayed, and stop believing the icons that went."""
        s = self._sides[side]
        if s.candidate.icon_t is not None:
            s.uncounted -= s.candidate.icon_before - s.candidate.icon_after
        self._reject(side, why)

    def _emit(self, side: Side, evidence: dict[str, float], strength: str, truncated: bool = False) -> StockLossEvent:
        s = self._sides[side]
        c = s.candidate
        c.skip_hit_flash()
        before = self._stocks_before(side)
        after = c.icon_after if c.icon_after is not None else (None if before is None else before - 1)
        for name in ("stock_splash", "game_end"):
            signal = self._find_signal(side, name) if name in evidence else None
            if signal:
                signal.owner = side
        doubt = float(np.prod([1.0 - 0.6 * score for score in evidence.values()]))
        confidence = 1.0 - doubt if strength == "ok" else min(1.0 - doubt, 0.5)
        meta: dict[str, Any] = {
            "strength": strength,
            "scores": {name: round(score, 4) for name, score in evidence.items()},
            "blank_t": c.blank_t,
            "icon_t": c.icon_t,
            "respawn_t": c.respawn_t,
            "damage_before": c.prior_damage,
        }
        if c.icons_missing:
            meta["unseen_losses"] = c.icons_missing
        if truncated:
            meta["truncated"] = True
        event = StockLossEvent(
            t=round(c.onset, 3),
            seen_since=c.seen_since,
            screen_side=side,
            stocks_before=before,
            stocks_after=after,
            confidence=round(confidence, 4),
            model_version=self.model_version,
            decided_t=round(self.clock, 3),
            source_id=c.source.source_id,
            geometry_id=c.source.geometry_id,
            evidence=list(evidence),
            meta=meta,
        )
        if c.icon_t is None and s.stocks is not None:
            s.uncounted += 1
        s.last_event = event
        s.candidate = None
        return event


# ---------------------------------------------------------------------------- report


def _clock_text(t: float) -> str:
    tenths = int(round(max(0.0, t) * 10))
    return f"{tenths // 600}:{tenths % 600 // 10:02d}.{tenths % 10}"


def format_stock_loss_report(
    events: Iterable[StockLossEvent],
    clip_pre_s: float = 4.0,
    clip_post_s: float = 2.0,
    *,
    fmt: Literal["markdown", "json"] = "markdown",
) -> str:
    """Player-facing list of stock losses with a clip range around each one."""
    if fmt not in ("markdown", "json"):
        raise ValueError(f"fmt must be 'markdown' or 'json', got {fmt!r}")
    rows = []
    for number, e in enumerate(sorted(events, key=lambda e: (e.t, e.screen_side)), 1):
        before, after = ("?" if n is None else str(n) for n in (e.stocks_before, e.stocks_after))
        start, end = max(0.0, e.t - clip_pre_s), e.t + clip_post_s
        rows.append(
            {
                "number": number,
                "screen_side": e.screen_side,
                "stocks": f"{before} -> {after}",
                "time": _clock_text(e.t),
                "t": e.t,
                "clip": [round(start, 3), round(end, 3)],
                "clip_text": f"[{_clock_text(start)}, {_clock_text(end)}]",
                "strength": e.meta.get("strength", "unknown"),
                "confidence": e.confidence,
                "evidence": list(e.evidence),
            }
        )
    if fmt == "json":
        return json.dumps(rows, indent=2)
    if not rows:
        return "# Stock losses\n\nNo stock losses detected.\n"
    lines = [
        "# Stock losses",
        "",
        "| # | Side | Stocks | KO time | Clip | Strength | Evidence |",
        "|---|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {r['number']} | {r['screen_side']} | {r['stocks']} | {r['time']} | {r['clip_text']} "
        f"| {r['strength']} | {', '.join(r['evidence'])} |"
        for r in rows
    ]
    return "\n".join(lines) + "\n"
