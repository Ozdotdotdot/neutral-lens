"""Split the observation stream of a multi-game set into individual 1v1 games.

`Observation` and `StockLossEvent` rows in, `GameSegment`s out: this module never opens a
video and never imports ground-truth telemetry or the evaluation code.

A game is a stretch of active gameplay: the clock counts down, or damage or stock counts
are readable on both sides. It ends at the first of
  - the `GAME!` banner (`game_end`),
  - a new match starting without a break (`clock_reset`): the clock jumps up, or the stock
    counts go back up (`meta["end_signal"]` says which),
  - `gap_s` seconds without gameplay (`gap`),
  - the end of the stream (`eof`).

Unlike the readers this is an offline step: it may look ahead, because it only indexes
rows that are already final. Nothing is dropped silently. Stretches shorter than
`min_game_s` and instant replays go to `meta["discarded"]` with their stock losses counted
(`reason` is `too_short` or `instant_replay`; replays are also in `meta["replays"]`), and
stock losses outside every stretch go to `meta["unassigned_kos"]`.
"""

from __future__ import annotations

from array import array
from bisect import bisect_left, bisect_right
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, Literal, NamedTuple

from smash_vl.schema import Observation, StockLossEvent

SEGMENT_VERSION = "game-segment-v2"
EndReason = Literal["game_end", "clock_reset", "gap", "eof"]
SIDES = ("left", "right")

CLOCK_WINDOW_S = 3.0  # the clock has to move within this time to count as running
CLOCK_SLACK_S = 2.0  # how far a clock reading may be off before it is another clock
CONFIRM_S = 1.0  # a new clock has to keep counting this long
MEMORY_S = 10.0  # older readings say nothing about what is happening now
AFTER_BANNER_S = 4.0  # the HUD may stay up this long after `GAME!`
SETTLE_S = 3.0  # clock and stock counts of a new match appear within this time
KO_SLACK_S = 1.0  # the last stock loss may be this much later than the end of its game

# An instant replay shows the end of the last game again, soon after it and mostly in slow
# motion, with the full HUD. Its clock gives it away; see `_is_replay`.
REPLAY_WITHIN_S = 45.0  # it starts this soon after the game (or after another replay of it)
REPLAY_MAX_S = 45.0  # and is no longer than this
REPLAY_MID_CLOCK_S = 10  # its clock starts this far below that of a fresh match
REPLAY_PAST_END_S = 5  # and gets this far past the end of the game at most (it may be cut early)
REPLAY_MAX_KOS = 2  # the last KO, and a false one as its HUD is taken down


@dataclass(slots=True)
class GameSegment:
    """One game of a set. `game_index` counts from 1.

    `ko_events_left` are the stocks the left player lost, `ko_events_right` those the right
    player lost. A coverage is the share of rows between `start_t` and `end_t` that carry an
    answer (for damage, a confirmed blank is one), or `None` if that reader did not run.
    """

    game_index: int
    source_id: str | None
    start_t: float
    end_t: float
    duration_s: float
    timer_start_s: int | None
    timer_end_s: int | None
    ko_count: int
    ko_events_left: list[StockLossEvent]
    ko_events_right: list[StockLossEvent]
    timer_coverage: float | None
    damage_coverage_left: float | None
    damage_coverage_right: float | None
    stocks_coverage_left: float | None
    stocks_coverage_right: float | None
    end_reason: EndReason
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def ko_events(self) -> list[StockLossEvent]:
        """Stock losses of both sides in time order."""
        return sorted([*self.ko_events_left, *self.ko_events_right], key=lambda e: (e.t, e.screen_side))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GameSegment:
        values = dict(data)
        for name in ("ko_events_left", "ko_events_right"):
            values[name] = [StockLossEvent.from_dict(e) for e in data[name]]
        return cls(**values)


class GameSegments(list[GameSegment]):
    """The games of one video, plus `meta` about everything that did not become a game."""

    def __init__(self, games: Iterable[GameSegment] = (), meta: dict[str, Any] | None = None):
        super().__init__(games)
        self.meta: dict[str, Any] = meta or {}


class _Reading(NamedTuple):
    t: float
    value: int
    onset: float  # when this value first showed, if the reader confirmed it later


class _Reset(NamedTuple):
    t: float  # the new match is first seen
    before_t: float  # the old match is last seen
    signal: str


@dataclass(slots=True)
class _Stretch:
    start: float
    last: float
    end: float = 0.0
    reason: EndReason = "eof"
    signal: str = ""
    kos: list[StockLossEvent] = field(default_factory=list)


class _Channel:
    """Times of all rows of one field and side, and of those with an answer."""

    def __init__(self) -> None:
        self.rows = array("d")
        self.answered = array("d")
        self.readings: list[_Reading] = []

    def coverage(self, start: float, end: float) -> float | None:
        if not self.rows:
            return None
        rows, answered = (bisect_right(a, end) - bisect_left(a, start) for a in (self.rows, self.answered))
        return round(answered / rows, 4) if rows else 0.0

    def before(self, t: float) -> _Reading | None:
        """The last reading before `t`, unless it is too old."""
        i = bisect_left(self.readings, t, key=lambda r: r.t)
        found = self.readings[i - 1] if i else None
        return found if found and t - found.t <= MEMORY_S else None

    def between(self, start: float, end: float) -> list[_Reading]:
        i = bisect_left(self.readings, start, key=lambda r: r.t)
        return self.readings[i : bisect_right(self.readings, end, key=lambda r: r.t)]


class GameSegmenter:
    """Incremental front end of `segment_games`: `push` every row, then `finish` once.

    Only a few numbers are kept per frame, so the rows themselves can be written to disk
    and forgotten.
    """

    def __init__(self, *, gap_s: float = 6.0, min_game_s: float = 15.0, source_id: str | None = None):
        if gap_s <= 0 or min_game_s < 0:
            raise ValueError(f"gap_s must be positive and min_game_s not negative, got {gap_s} and {min_game_s}")
        self.gap_s = gap_s
        self.min_game_s = min_game_s
        self.source_id = source_id
        self.clock: float | None = None
        self._timer = _Channel()
        self._damage = {side: _Channel() for side in SIDES}
        self._stocks = {side: _Channel() for side in SIDES}
        self._both = array("d")  # times with damage, or stocks, readable on both sides
        self._new_clock_since: float | None = None
        self._banners: list[float] = []
        self._banner_last: float | None = None
        self._events: list[StockLossEvent] = []

    # ---- input

    def push(self, obs: Observation) -> None:
        t = obs.t
        if self.clock is not None and t < self.clock:
            raise ValueError(f"observations must be in time order (got t={t} after {self.clock})")
        self.clock = t
        if self.source_id is None:
            self.source_id = obs.source_id
        known = obs.value is not None and obs.status in ("ok", "weak")
        if obs.field == "timer":
            self._on_timer(obs, known)
        elif obs.field in ("damage_pct", "stocks") and obs.screen_side in SIDES:
            channels = self._damage if obs.field == "damage_pct" else self._stocks
            channel = channels[obs.screen_side]
            channel.rows.append(t)
            if known or obs.status == "blank":
                channel.answered.append(t)
            if known:
                since = obs.meta.get("since_t") if obs.field == "stocks" else None
                channel.readings.append(_Reading(t, int(obs.value), t if since is None else min(float(since), t)))
                other = channels["left" if obs.screen_side == "right" else "right"].readings
                if other and other[-1].t == t:
                    self._both.append(t)
        elif obs.field == "game_end" and known and obs.value:
            if self._banner_last is None or t - self._banner_last > 1.0:
                onset = obs.meta.get("onset_t")
                self._banners.append(t if onset is None else min(float(onset), t))
            self._banner_last = t

    def push_event(self, event: StockLossEvent) -> None:
        self._events.append(event)

    def _on_timer(self, obs: Observation, known: bool) -> None:
        self._timer.rows.append(obs.t)
        if not known:
            # The tracker refuses a jumped clock for a few pictures before it follows.
            if obs.status != "contradicts":
                self._new_clock_since = None
            elif self._new_clock_since is None:
                self._new_clock_since = obs.t
            return
        since, self._new_clock_since = self._new_clock_since, None
        onset = since if since is not None and obs.t - since <= CONFIRM_S else obs.t
        self._timer.answered.append(obs.t)
        self._timer.readings.append(_Reading(obs.t, int(obs.value), onset))

    # ---- evidence

    def _running_clock(self) -> list[float]:
        """Times at which the clock is counting down, not merely readable."""
        readings, out = self._timer.readings, []
        first = last = 0
        for r in readings:
            while readings[first].t < r.t - CLOCK_WINDOW_S:
                first += 1
            while last + 1 < len(readings) and readings[last + 1].t <= r.t + CLOCK_WINDOW_S:
                last += 1
            if readings[last].value < r.value or readings[first].value > r.value:
                out.append(r.t)
        return out

    def _clock_continues(self, t: float, after_s: float = CLOCK_WINDOW_S) -> bool:
        """The clock seen before `t` is still counting down `after_s` later: the same game."""
        before = self._timer.before(t)
        later = self._timer.between(t + after_s, t + after_s + MEMORY_S)
        if before is None or not later:
            return False
        expected = before.value - (later[0].t - before.t)
        # A clock frozen by `GAME!` loses at most a second, so ask for a real drop.
        return later[0].value <= before.value - 2 and abs(later[0].value - expected) <= 2 * CLOCK_SLACK_S

    def _stocks_continue(self, t: float, after_s: float, within_s: float) -> bool:
        """Unequal stock counts are the same before and after `t`: not a new game."""
        before = [self._stocks[side].before(t) for side in SIDES]
        later = [self._stocks[side].between(t + after_s, t + after_s + within_s) for side in SIDES]
        if None in before or not all(later):
            return False
        old = [r.value for r in before]  # type: ignore[union-attr]
        return old[0] != old[1] and old == [r[0].value for r in later]

    def _keeps_counting(self, r: _Reading) -> bool:
        later = self._timer.between(r.t, r.t + CLOCK_WINDOW_S)
        good = [x for x in later if r.value - (x.t - r.t) - 1.5 <= x.value <= r.value]
        return good[-1].t - r.t >= CONFIRM_S - 1e-6 and len(good) >= 0.8 * len(later)

    def _clock_resets(self) -> list[_Reset]:
        out: list[_Reset] = []
        last: _Reading | None = None
        older: list[_Reading] = []  # clocks left behind by a fall that may be a misreading
        for r in self._timer.readings:
            if last is not None:
                least = last.value - (r.t - last.t) - CLOCK_SLACK_S
                rise = r.value > last.value + CLOCK_SLACK_S
                if (rise or r.value < least) and not self._keeps_counting(r):
                    continue
                if rise:
                    back = any(abs(r.value - o.value + r.t - o.t) <= 2 * CLOCK_SLACK_S for o in older)
                    if not back:
                        if self._stocks_continue(r.onset, 0.0, SETTLE_S):
                            continue
                        out.append(_Reset(r.onset, last.t, "clock"))
                    older = []
                elif r.value < least:
                    older.append(last)
            last = r
        return out

    def _stock_resets(self) -> list[_Reset]:
        """Both counts equal again, after a rise that one misread icon cannot explain."""
        out = []
        rises = {
            now.onset if now.onset > old.t else now.t
            for side in SIDES
            for old, now in zip(self._stocks[side].readings, self._stocks[side].readings[1:])
            if now.value > old.value
        }
        for t in sorted(rises):
            before = [self._stocks[side].before(t) for side in SIDES]
            after = [self._stocks[side].between(t, t + SETTLE_S) for side in SIDES]
            if not all(after) or after[0][-1].value != after[1][-1].value:
                continue
            count = after[0][-1].value
            gains = {r.t: count - r.value for r in before if r is not None and count > r.value}
            both_rose = sum(r is not None and count > r.value for r in before) == 2
            if gains and (both_rose or max(gains.values()) >= 2) and not self._clock_continues(t):
                out.append(_Reset(t, max(gains), "stocks"))
        return out

    def _resets(self) -> list[_Reset]:
        merged: list[_Reset] = []
        for r in sorted([*self._clock_resets(), *self._stock_resets()]):
            if merged and r.t - merged[-1].t <= SETTLE_S:
                a = merged[-1]
                signal = "clock" if "clock" in (a.signal, r.signal) else a.signal
                merged[-1] = _Reset(a.t, min(a.t, max(a.before_t, r.before_t)), signal)
            else:
                merged.append(r)
        return merged

    # ---- output

    def _stretches(self) -> tuple[list[_Stretch], list[float]]:
        """All gameplay stretches however short, and the banners that ended nothing."""
        marks: list[tuple[float, int, Any]] = [(r.t, 0, r) for r in self._resets()]
        marks += [(t, 1, None) for t in {*self._both, *self._running_clock()}]
        marks += [(t, 2, None) for t in self._banners]
        out: list[_Stretch] = []
        ignored: list[float] = []
        now: _Stretch | None = None
        after_banner = float("-inf")

        def close(end: float, reason: EndReason, signal: str) -> None:
            nonlocal now
            now.end, now.reason, now.signal = end, reason, signal  # type: ignore[union-attr]
            out.append(now)  # type: ignore[arg-type]
            now = None

        for t, kind, reset in sorted(marks, key=lambda m: m[:2]):
            if now and t - now.last > self.gap_s:
                close(now.last, "gap", "hud_gone")
            if kind == 0:
                after_banner = float("-inf")
                # If the current stretch began after the old match, it already is the new one.
                if now and now.start <= reset.before_t:
                    close(now.last, "clock_reset", reset.signal)
            elif kind == 1:
                if now is None and t > after_banner:
                    now = _Stretch(t, t)
                elif now:
                    now.last = t
            elif now is None or self._clock_continues(t) or self._stocks_continue(t, AFTER_BANNER_S, MEMORY_S):
                ignored.append(t)
            else:
                close(t, "game_end", "banner")
                after_banner = t + AFTER_BANNER_S
        if now:
            if self.clock is not None and self.clock - now.last > self.gap_s:
                close(now.last, "gap", "hud_gone")
            else:
                close(now.last, "eof", "stream_end")
        return out, ignored

    def _assign(self, stretches: list[_Stretch]) -> list[StockLossEvent]:
        """Attach every stock loss to its stretch; returns those that fit nowhere."""
        unassigned = []
        for event in sorted(self._events, key=lambda e: (e.t, e.screen_side)):
            home = next((s for s in stretches if s.start <= event.t <= s.end), None)
            if home is None:
                home = next((s for s in stretches if s.end < event.t <= s.end + KO_SLACK_S), None)
            if home is None:
                unassigned.append(event)
            else:
                home.kos.append(event)
                home.end = max(home.end, event.t)
        return unassigned

    def _is_replay(self, s: _Stretch, clock: list[_Reading], games: list[GameSegment], since: float) -> bool:
        """The clock starts in mid-match, above where the last game stopped, and stays there.

        `since` is the end of the last game or replay. Without an earlier game this is never
        true: a broadcast that joins its first game late looks the same. A game that goes on
        after a cutaway starts at or below the old clock, and a new one starts at the top.
        """
        ends = games[-1].timer_end_s if games else None
        if not clock or ends is None:
            return False
        # A set keeps its time limit, so earlier games show what a fresh match starts from.
        # Fixed limits would not do: many 7:00 games end, and are replayed, close to 5:00.
        full = max(g.timer_start_s for g in games if g.timer_start_s is not None)
        return (
            s.start - since < REPLAY_WITHIN_S
            and s.end - s.start < REPLAY_MAX_S
            and len(s.kos) <= REPLAY_MAX_KOS
            and ends < clock[0].value < full - REPLAY_MID_CLOCK_S
            and clock[-1].value >= ends - REPLAY_PAST_END_S
        )

    def finish(self) -> GameSegments:
        stretches, ignored = self._stretches()
        unassigned = self._assign(stretches)
        games = GameSegments()
        discarded: list[dict[str, Any]] = []
        since_last_game: list[dict[str, Any]] = []
        replays: list[dict[str, Any]] = []
        previous_end: float | None = None
        shown_until = float("-inf")  # end of the last game or of the last replay of it
        for s in stretches:
            duration = round(s.end - s.start, 3)
            clock = self._timer.between(s.start, s.end)
            replay = self._is_replay(s, clock, games, shown_until)
            if replay or duration < self.min_game_s:
                entry = {
                    "start_t": round(s.start, 3),
                    "end_t": round(s.end, 3),
                    "duration_s": duration,
                    "end_reason": s.reason,
                    "ko_count": len(s.kos),
                    "timer_start_s": clock[0].value if clock else None,
                    "timer_end_s": clock[-1].value if clock else None,
                    "reason": "instant_replay" if replay else "too_short",
                    "why": f"instant replay of game {len(games)}" if replay else f"shorter than min_game_s={self.min_game_s:g}",
                }
                if replay:
                    shown_until = s.end
                    replays.append(entry)
                discarded.append(entry)
                since_last_game.append(entry)
                continue
            meta: dict[str, Any] = {
                "end_signal": s.signal,
                "weak_kos": sum(e.meta.get("strength") == "weak" for e in s.kos),
                "discarded": since_last_game,
                "model_version": SEGMENT_VERSION,
            }
            if previous_end is not None and self._clock_continues(
                previous_end + 1e-6, max(CLOCK_WINDOW_S, s.start - previous_end)
            ):
                # A long cutaway inside one game looks like this; the user can join the two.
                meta["clock_continues_previous"] = True
            previous_end = shown_until = s.end
            since_last_game = []
            games.append(
                GameSegment(
                    game_index=len(games) + 1,
                    source_id=self.source_id,
                    start_t=round(s.start, 3),
                    end_t=round(s.end, 3),
                    duration_s=duration,
                    timer_start_s=clock[0].value if clock else None,
                    timer_end_s=clock[-1].value if clock else None,
                    ko_count=len(s.kos),
                    ko_events_left=[e for e in s.kos if e.screen_side == "left"],
                    ko_events_right=[e for e in s.kos if e.screen_side == "right"],
                    timer_coverage=self._timer.coverage(s.start, s.end),
                    damage_coverage_left=self._damage["left"].coverage(s.start, s.end),
                    damage_coverage_right=self._damage["right"].coverage(s.start, s.end),
                    stocks_coverage_left=self._stocks["left"].coverage(s.start, s.end),
                    stocks_coverage_right=self._stocks["right"].coverage(s.start, s.end),
                    end_reason=s.reason,
                    meta=meta,
                )
            )
        if games and since_last_game:
            games[-1].meta["discarded"] = games[-1].meta["discarded"] + since_last_game
        games.meta = {
            "discarded": discarded,
            "replays": replays,
            "unassigned_kos": [e.to_dict() for e in unassigned],
            "ignored_banners": [round(t, 3) for t in ignored],
            "gap_s": self.gap_s,
            "min_game_s": self.min_game_s,
            "model_version": SEGMENT_VERSION,
        }
        return games


def segment_games(
    observations: Iterable[Observation],
    stock_losses: Iterable[StockLossEvent] = (),
    *,
    gap_s: float = 6.0,
    min_game_s: float = 15.0,
    source_id: str | None = None,
) -> GameSegments:
    """Split time-ordered rows of one video into games.

    Returns a list of `GameSegment`. Its `meta["discarded"]` lists every shorter stretch and
    every instant replay (the replays alone are in `meta["replays"]`);
    the same entries are in the `meta["discarded"]` of the game that follows them (or of
    the last game), so they survive in `games.jsonl`.
    """
    segmenter = GameSegmenter(gap_s=gap_s, min_game_s=min_game_s, source_id=source_id)
    for obs in observations:
        segmenter.push(obs)
    for event in stock_losses:
        segmenter.push_event(event)
    return segmenter.finish()
