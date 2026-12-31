"""Where the fighters stood: stage control, corner and offstage pressure, and where stocks went.

Input is the video-only `fighter_pos` and `stage_ledges` rows, next to the damage, stock losses
and ledge departures that `smash_vl.coach.analytics` has already checked. No video is opened.

Places are relative to the stage: `x` is -1 at the left ledge, 0 at center and 1 at the right
ledge; `y` counts stage widths below the deck. They are the place of the fighter's name tag,
just above the head.

A fighter is often not tracked, so every number says how much it rests on:

  - `coverage` is the share of the game's time with a known place. Below `min_tracking_coverage`
    there are no shares, no comparison and no ranking of stretches for that side.
  - A stock is placed only if enough of the seconds before it was tracked. Otherwise its
    situation is `unknown`.
  - For `respawn_s` after a stock loss a fighter stands on, or drops from, the platform above
    center. That is not stage control, so it is left out.
  - A fighter in the off-screen bubble has no place. That time is counted apart (`offscreen_s`),
    so offstage shares are low estimates.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Iterable, Literal, NamedTuple, Sequence

from smash_vl.coach.evidence import SIDES, Citation, Side, Statement, cite, clock
from smash_vl.game_clock import GameClockIndex
from smash_vl.readers.ledge import LedgeDepartureEvent
from smash_vl.schema import Observation

if TYPE_CHECKING:
    from smash_vl.coach.analytics import GameCoachingSummary

STAGE_CONTROL_VERSION = "stage-control-v1"
STAGE_INTENTS = ("stage_control", "corner_pressure", "offstage", "stock_situations")
Zone = Literal["center_stage", "mid_corner", "offstage"]
ZONES: tuple[Zone, ...] = ("center_stage", "mid_corner", "offstage")
Situation = Literal["ledge_trap", "offstage_edgeguard", "corner_pressure", "center_stage", "unknown"]
SITUATIONS: tuple[Situation, ...] = (
    "ledge_trap",
    "offstage_edgeguard",
    "corner_pressure",
    "center_stage",
    "unknown",
)
EPS = 1e-6  # times are decimals, so a limit of 1.2 s must not turn 11.2 - 10.0 away
OTHER: dict[Side, Side] = {"left": "right", "right": "left"}


@dataclass(frozen=True, slots=True)
class StageControlConfig:
    """Distances as in the module text, times in seconds."""

    min_tracking_coverage: float = 0.25
    max_frame_s: float = 0.25  # one picture speaks for no longer than this
    respawn_s: float = 3.0
    # Zones.
    center_x: float = 0.45
    ledge_x: float = 1.02
    below_y: float = 0.15
    # Who is closer to center.
    center_margin: float = 0.10
    min_edge: float = 0.10  # a smaller difference between the two shares is called even
    # Stretches in the corner or offstage.
    corner_x: float = 0.55
    span_min_s: float = 1.2
    span_gap_s: float = 0.5
    span_after_s: float = 1.5  # damage and a stock loss this soon after still belong to it
    span_pad_s: float = 1.0
    # Where a stock was lost.
    ko_window_s: float = 3.0
    ko_recent_s: float = 2.5  # for the ledge and offstage
    ko_post_s: float = 2.0
    min_ko_coverage: float = 0.25  # tracked share of the window
    min_pattern: int = 2  # placed stocks before anything is called a pattern
    pattern_share: float = 0.6


# ---------------------------------------------------------------------------- tracking rows


class Place(NamedTuple):
    x: float
    y: float


class StageTrack:
    """The places of both fighters, one entry per new picture."""

    def __init__(self) -> None:
        self.times: list[float] = []
        self.stage_ok: list[bool] = []
        self.places: dict[Side, list[Place | None]] = {s: [] for s in SIDES}
        self.offscreen: dict[Side, list[bool]] = {s: [] for s in SIDES}
        self.versions: dict[str, str] = {}
        self.fighters_seen = False  # any `fighter_pos` row, even one without a place

    def push(self, row: Observation) -> None:
        """Take a tracking row; ignore any other. Raises `ValueError` if time runs backwards."""
        if row.field not in ("fighter_pos", "stage_ledges"):
            return
        self.versions[row.field] = row.model_version
        is_fighter = row.field == "fighter_pos" and row.screen_side in SIDES
        self.fighters_seen |= is_fighter
        if row.meta.get("duplicate_frame"):
            return  # a repeated picture is no new evidence
        if not self.times or row.t > self.times[-1]:
            self.times.append(row.t)
            self.stage_ok.append(True)
            for side in SIDES:
                self.places[side].append(None)
                self.offscreen[side].append(False)
        elif row.t < self.times[-1]:
            raise ValueError("tracking rows are out of order")
        if not is_fighter:
            self.stage_ok[-1] = row.value is not None
            return
        value = row.value if row.status in ("ok", "weak") else None
        if value is None:
            return
        self.offscreen[row.screen_side][-1] = bool(value.get("offscreen"))
        x, y = value.get("stage_rel_x"), value.get("stage_rel_y")
        if x is None or y is None or not (math.isfinite(x) and math.isfinite(y)):
            return
        self.places[row.screen_side][-1] = Place(float(x), float(y))


class _Frame(NamedTuple):
    t: float
    dt: float  # the time this picture stands for
    place: dict[Side, Place | None]
    offscreen: dict[Side, bool]


def _frames(
    track: StageTrack, start: float, end: float, losses: dict[Side, list[float]], cfg: StageControlConfig
) -> list[_Frame]:
    at = [i for i, t in enumerate(track.times) if start <= t <= end]
    out = []
    for n, i in enumerate(at):
        t = track.times[i]
        until = track.times[at[n + 1]] if n + 1 < len(at) else end
        place, offscreen = {}, {}
        for side in SIDES:
            back = any(k < t < k + cfg.respawn_s for k in losses[side])
            place[side] = track.places[side][i] if track.stage_ok[i] and not back else None
            offscreen[side] = track.offscreen[side][i] and not back
        out.append(_Frame(t, min(until - t, cfg.max_frame_s), place, offscreen))
    return out


def zone_of(p: Place, cfg: StageControlConfig) -> Zone:
    if abs(p.x) > cfg.ledge_x or p.y > cfg.below_y:
        return "offstage"
    return "center_stage" if abs(p.x) <= cfg.center_x else "mid_corner"


# ----------------------------------------------------------------------------------- results


@dataclass(slots=True)
class ZoneProfile:
    """Where one side was. `share` is of the tracked time, and `None` if too little was tracked."""

    side: Side
    game_s: float
    tracked_s: float
    coverage: float
    offscreen_s: float  # in the off-screen bubble: seen, but without a place
    seconds: dict[str, float]
    share: dict[str, float] | None

    @property
    def enough(self) -> bool:
        return self.share is not None


@dataclass(slots=True)
class CenterControl:
    """Who was closer to center while both were tracked on stage."""

    both_tracked_coverage: float  # share of the game in which both had a place, on stage or not
    both_on_stage_s: float
    closer_s: dict[str, float]  # left, right, even
    share: dict[str, float] | None  # of `both_on_stage_s`; None if too little was tracked
    leader: Side | None  # None: even, or not known (then `share` is None too)


@dataclass(slots=True)
class PressureSpan:
    """An unbroken stretch in which one side was in the corner or offstage."""

    game_index: int
    side: Side
    kind: Literal["corner", "offstage"]  # where it was for most of the stretch
    ledge: Side  # the end of the stage it was at
    start_t: float
    end_t: float
    duration_s: float
    offstage_share: float
    damage_taken: int | None  # None: no damage number was readable
    ended_in_ko: bool
    ko_t: float | None
    citation: Citation
    ko_citation: Citation | None


@dataclass(slots=True)
class PressureTotals:
    side: Side
    stretches: int
    seconds: float
    damage_taken: int  # over the stretches with a readable number
    stocks_lost: int


@dataclass(slots=True)
class StockSituation:
    game_index: int
    side: Side
    t: float
    situation: Situation
    why: str
    tracked_share: float  # of the seconds before the loss
    citation: Citation


@dataclass(slots=True)
class GameStageControl:
    game_index: int
    game_s: float
    zones: dict[str, ZoneProfile]
    center: CenterControl
    spans: list[PressureSpan]  # in time order, also for a side with too little coverage
    situations: list[StockSituation]
    has_ledge_rows: bool


@dataclass(slots=True)
class SetStageControl:
    """All counted games together. Shares use only the games with enough coverage."""

    available: bool = False
    why: str = "this set has no fighter_pos rows"
    zones: dict[str, ZoneProfile] = field(default_factory=dict)
    center: CenterControl | None = None
    pressure: dict[str, PressureTotals | None] = field(default_factory=dict)
    situations: dict[str, dict[str, int]] = field(default_factory=dict)
    version: str = STAGE_CONTROL_VERSION


# ---------------------------------------------------------------------------------- one game


class Rise(NamedTuple):
    """A hit: the old number was last seen at `before_t`, the new one first at `t`."""

    before_t: float
    t: float
    amount: int


@dataclass(slots=True)
class DamageRecord:
    rises: list[Rise] = field(default_factory=list)  # those with a believable time and size
    readable: list[tuple[float, float]] = field(default_factory=list)


def _zones(side: Side, game_s: float, seconds: dict[str, float], offscreen_s: float, enough: bool) -> ZoneProfile:
    tracked = sum(seconds.values())
    return ZoneProfile(
        side=side,
        game_s=round(game_s, 3),
        tracked_s=round(tracked, 2),
        coverage=round(tracked / game_s, 4) if game_s > 0 else 0.0,
        offscreen_s=round(offscreen_s, 2),
        seconds={z: round(seconds[z], 2) for z in ZONES},
        share={z: round(seconds[z] / tracked, 4) for z in ZONES} if enough and tracked > 0 else None,
    )


def _center(both_s: float, game_s: float, closer: dict[str, float], enough: bool, cfg: StageControlConfig) -> CenterControl:
    total = sum(closer.values())
    share = {k: round(v / total, 4) for k, v in closer.items()} if enough and total > 0 else None
    leader: Side | None = None
    if share and abs(share["left"] - share["right"]) >= cfg.min_edge:
        leader = "left" if share["left"] > share["right"] else "right"
    return CenterControl(
        both_tracked_coverage=round(both_s / game_s, 4) if game_s > 0 else 0.0,
        both_on_stage_s=round(total, 2),
        closer_s={k: round(v, 2) for k, v in closer.items()},
        share=share,
        leader=leader,
    )


def _find_spans(
    game: int,
    side: Side,
    frames: list[_Frame],
    losses: list[float],
    damage: DamageRecord,
    clocks: GameClockIndex,
    cfg: StageControlConfig,
) -> list[PressureSpan]:
    groups: list[list[tuple[_Frame, Place, bool]]] = []
    for f in frames:
        p = f.place[side]
        if p is None:
            continue
        off = zone_of(p, cfg) == "offstage"
        if not off and abs(p.x) < cfg.corner_x:
            continue
        last = groups[-1][-1] if groups else None
        if (
            last is None
            or f.t - last[0].t > cfg.span_gap_s + EPS
            or last[1].x * p.x < 0  # nobody crosses the whole stage in that time: a tracking error
            or any(last[0].t <= k < f.t for k in losses)
        ):
            groups.append([])
        groups[-1].append((f, p, off))
    groups = [g for g in groups if g[-1][0].t - g[0][0].t >= cfg.span_min_s - EPS]

    spans = []
    for n, g in enumerate(groups):
        start, end = g[0][0].t, g[-1][0].t
        until = end + cfg.span_after_s
        if n + 1 < len(groups):
            until = min(until, groups[n + 1][0][0].t)  # nothing counts for two stretches
        ko = next((k for k in losses if start < k <= until + EPS), None)
        if ko is not None:
            until = ko
        readable = any(a <= until and b >= start for a, b in damage.readable)
        # A hit that was already landing as the stretch began is what led to it, not part of it. A
        # number can be confirmed a little after the stock is gone, as the display shakes.
        shown = until + (0.5 if ko is not None else 0.0)
        taken = sum(r.amount for r in damage.rises if start <= r.before_t <= until and r.t <= shown + EPS)
        time_off = sum(f.dt for f, _, off in g if off)
        share = time_off / (sum(f.dt for f, _, _ in g) or 1.0)
        spans.append(
            PressureSpan(
                game_index=game,
                side=side,
                kind="offstage" if share >= 0.5 else "corner",
                ledge="left" if g[0][1].x < 0 else "right",
                start_t=round(start, 3),
                end_t=round(end, 3),
                duration_s=round(end - start, 2),
                offstage_share=round(share, 3),
                damage_taken=taken if readable else None,
                ended_in_ko=ko is not None,
                ko_t=ko,
                citation=cite(
                    game, start, start - cfg.span_pad_s, end + cfg.span_after_s, "stage_pressure", clocks.lookup(start)
                ),
                ko_citation=None if ko is None else _cite_loss(game, ko, clocks, cfg),
            )
        )
    return spans


def _cite_loss(game: int, t: float, clocks: GameClockIndex, cfg: StageControlConfig) -> Citation:
    return cite(game, t, t - cfg.ko_window_s - cfg.span_pad_s, t + cfg.ko_post_s, "stock_loss", clocks.lookup(t))


def _place_loss(
    side: Side, t: float, start: float, frames: list[_Frame], ledge: Iterable[LedgeDepartureEvent], cfg: StageControlConfig
) -> tuple[Situation, str, float]:
    """The situation, the evidence for it in words, and the tracked share of the window."""
    window = [f for f in frames if max(start, t - cfg.ko_window_s) <= f.t < t and f.place[side] is not None]
    seen = sum(f.dt for f in window)
    share = min(1.0, seen / cfg.ko_window_s)
    # A departure is dated by when the hang was last seen, so it may still hang there when it is hit.
    hangs = [e for e in ledge if e.screen_side == side and t - cfg.ko_recent_s <= e.t_depart + EPS and e.t_grab <= t]
    if hangs:
        ago = max(0.0, t - max(e.t_depart for e in hangs))
        return "ledge_trap", f"{ago:.1f} s after hanging on the ledge", share
    if share < cfg.min_ko_coverage:
        return "unknown", f"tracked for only {seen:.1f} of the {cfg.ko_window_s:g} s before", share

    recent = [f for f in window if f.t >= t - cfg.ko_recent_s]
    recent_s = sum(f.dt for f in recent)
    off_s = sum(f.dt for f in recent if zone_of(f.place[side], cfg) == "offstage")  # type: ignore[arg-type]
    if recent_s >= cfg.min_ko_coverage * cfg.ko_recent_s and off_s > 0.5 * recent_s:
        text = f"offstage for {100 * off_s / recent_s:.0f}% of the {recent_s:.1f} s tracked in the last {cfg.ko_recent_s:g} s"
        return "offstage_edgeguard", text, share
    for name, test in (
        ("corner_pressure", lambda p: zone_of(p, cfg) == "mid_corner" and abs(p.x) >= cfg.corner_x),
        ("center_stage", lambda p: zone_of(p, cfg) == "center_stage"),
    ):
        part = sum(f.dt for f in window if test(f.place[side]))
        if part > 0.5 * seen:
            where = "in the corner" if name == "corner_pressure" else "at center stage"
            text = f"{where} for {100 * part / seen:.0f}% of the {seen:.1f} s tracked in the last {cfg.ko_window_s:g} s"
            return name, text, share  # type: ignore[return-value]
    return "unknown", f"in no one place for most of the {seen:.1f} s tracked before it", share


def summarize_stage(
    game_index: int,
    start: float,
    end: float,
    track: StageTrack,
    *,
    losses: dict[Side, list[float]],
    damage: dict[Side, DamageRecord],
    ledge: Sequence[LedgeDepartureEvent] | None,
    clocks: GameClockIndex,
    cfg: StageControlConfig,
) -> GameStageControl:
    """One game. `losses` are the times of the accepted stock losses."""
    frames = _frames(track, start, end, losses, cfg)
    game_s = end - start
    seconds = {s: dict.fromkeys(ZONES, 0.0) for s in SIDES}
    offscreen = dict.fromkeys(SIDES, 0.0)
    closer = {"left": 0.0, "right": 0.0, "even": 0.0}
    both = 0.0
    for f in frames:
        at: dict[Side, Zone] = {}
        for side in SIDES:
            p = f.place[side]
            if p is not None:
                at[side] = zone_of(p, cfg)
                seconds[side][at[side]] += f.dt
            elif f.offscreen[side]:
                offscreen[side] += f.dt
        if len(at) == 2:
            both += f.dt
            if "offstage" not in at.values():
                lead = abs(f.place["right"].x) - abs(f.place["left"].x)  # type: ignore[union-attr]
                even = abs(lead) < cfg.center_margin - 1e-9
                closer["even" if even else "left" if lead > 0 else "right"] += f.dt
    need = cfg.min_tracking_coverage * game_s
    zones = {s: _zones(s, game_s, seconds[s], offscreen[s], sum(seconds[s].values()) >= need) for s in SIDES}
    spans = [x for s in SIDES for x in _find_spans(game_index, s, frames, losses[s], damage[s], clocks, cfg)]
    situations = []
    for side in SIDES:
        before = start
        for t in sorted(losses[side]):
            name, why, share = _place_loss(side, t, before, frames, ledge or (), cfg)
            situations.append(
                StockSituation(game_index, side, round(t, 3), name, why, round(share, 3), _cite_loss(game_index, t, clocks, cfg))
            )
            before = t
    return GameStageControl(
        game_index=game_index,
        game_s=round(game_s, 3),
        zones=zones,
        center=_center(both, game_s, closer, both >= need, cfg),
        spans=sorted(spans, key=lambda x: (x.start_t, x.side)),
        situations=sorted(situations, key=lambda x: (x.t, x.side)),
        has_ledge_rows=ledge is not None,
    )


# --------------------------------------------------------------------------------- whole set


def _add_zones(side: Side, games: list[GameStageControl]) -> ZoneProfile:
    """Shares over the games with enough coverage; time and coverage over all of them."""
    every = [g.zones[side] for g in games]
    used = [z for z in every if z.enough]
    total = _zones(
        side,
        sum(z.game_s for z in every),
        {k: sum(z.seconds[k] for z in used) for k in ZONES},
        sum(z.offscreen_s for z in every),
        bool(used),
    )
    total.tracked_s = round(sum(z.tracked_s for z in every), 2)
    total.coverage = round(total.tracked_s / total.game_s, 4) if total.game_s > 0 else 0.0
    return total


def _add_center(games: list[GameStageControl], cfg: StageControlConfig) -> CenterControl:
    used = [g.center for g in games if g.center.share]
    game_s = sum(g.game_s for g in games)
    both = sum(g.center.both_tracked_coverage * g.game_s for g in games)
    closer = {k: sum(c.closer_s[k] for c in used) for k in ("left", "right", "even")}
    return _center(both, game_s, closer, bool(used), cfg)


def _spans_of(games: list[GameStageControl], side: Side) -> list[PressureSpan]:
    return [x for g in games if g.zones[side].enough for x in g.spans if x.side == side]


def _totals(side: Side, spans: list[PressureSpan]) -> PressureTotals:
    return PressureTotals(
        side=side,
        stretches=len(spans),
        seconds=round(sum(x.duration_s for x in spans), 2),
        damage_taken=sum(x.damage_taken or 0 for x in spans),
        stocks_lost=sum(x.ended_in_ko for x in spans),
    )


def combine_stage(games: list[GameStageControl], cfg: StageControlConfig) -> SetStageControl:
    counts = {s: Counter(x.situation for g in games for x in g.situations if x.side == s) for s in SIDES}
    zones = {s: _add_zones(s, games) for s in SIDES}
    return SetStageControl(
        available=True,
        why=f"fighters were tracked in {sum(any(z.tracked_s for z in g.zones.values()) for g in games)} of {len(games)} games",
        zones=zones,  # type: ignore[arg-type]
        center=_add_center(games, cfg),
        pressure={s: _totals(s, _spans_of(games, s)) if zones[s].enough else None for s in SIDES},
        situations={s: {name: counts[s][name] for name in SITUATIONS} for s in SIDES},
    )


def worst_first(spans: Iterable[PressureSpan]) -> list[PressureSpan]:
    """A lost stock is worst, then the most damage, then the longest."""
    return sorted(spans, key=lambda x: (not x.ended_in_ko, -(x.damage_taken or 0), -x.duration_s, x.game_index, x.start_t))


# --------------------------------------------------------------------------------- sentences


def _pct(share: float) -> str:
    return f"{100 * share:.0f}%"


def _count(n: int, noun: str, ending: str = "s") -> str:
    return f"{n} {noun}{'' if n == 1 else ending}"


def _when(c: Citation, games: int) -> str:
    text = c.game_clock or clock(c.t)
    return f"G{c.game_index} {text}" if games > 1 else text


def describe_span(x: PressureSpan) -> str:
    where = f"offstage by the {x.ledge} ledge" if x.kind == "offstage" else f"stuck in the {x.ledge} corner"
    text = f"{x.side} was {where} for {x.duration_s:.1f} s"
    if x.damage_taken is None:
        text += " (damage not readable)"
    elif x.damage_taken:
        text += f" and took {x.damage_taken}%"
    else:
        text += " and took no damage"
    if x.ko_citation:
        text += f", then lost the stock at {x.ko_citation.game_clock or clock(x.ko_citation.t)}"
    return text


def cite_span(x: PressureSpan) -> tuple[Citation, ...]:
    return (x.citation, x.ko_citation) if x.ko_citation else (x.citation,)


_WHERE = {
    "ledge_trap": "at the ledge",
    "offstage_edgeguard": "offstage",
    "corner_pressure": "in the corner",
    "center_stage": "from center stage",
}


def describe_situation(x: StockSituation) -> str:
    if x.situation == "unknown":
        return f"where {x.side} lost this stock is unknown: {x.why}"
    return f"{x.side} lost a stock {_WHERE[x.situation]}: {x.why}"


def _pattern(side: Side, losses: list[StockSituation], cfg: StageControlConfig) -> list[Statement]:
    """Where a side loses its stocks. A pattern needs several placed stocks, and most of them."""
    placed = [x for x in losses if x.situation != "unknown"]
    if not placed:
        return []
    games = len({x.game_index for x in losses})
    rest = len(losses) - len(placed)
    tail = f"; {_count(rest, 'more loss', 'es')} could not be placed" if rest else ""

    def times(rows: list[StockSituation]) -> str:
        return ", ".join(_when(x.citation, games) for x in rows)

    families = [
        [x for x in placed if x.situation in names]
        for names in (("ledge_trap", "offstage_edgeguard"), ("corner_pressure",), ("center_stage",))
    ]
    top = max(families, key=len)
    if len(placed) >= cfg.min_pattern and 2 * len(placed) >= len(losses) and len(top) >= cfg.pattern_share * len(placed):
        kinds = {x.situation for x in top}
        where = _WHERE[kinds.pop()] if len(kinds) == 1 else "offstage or at the ledge"
        text = f"{side} lost {len(top)} of {len(placed)} tracked stocks {where} ({times(top)}){tail}"
        return [Statement(text, tuple(x.citation for x in top))]
    found = {name: [x for x in placed if x.situation == name] for name in SITUATIONS}
    parts = [f"{len(rows)} {_WHERE[name]} ({times(rows)})" for name, rows in found.items() if rows]
    text = f"{side} lost {_count(len(placed), 'tracked stock')}: {', '.join(parts)}{tail}"
    if len(parts) == 1:
        text = f"{side} lost {_count(len(placed), 'tracked stock')} {parts[0].split(' ', 1)[1]}{tail}"
    return [Statement(text, tuple(x.citation for rows in found.values() for x in rows))]


class StageScope(NamedTuple):
    side: Side | None  # the side under pressure, or that lost the stock
    games: list[GameCoachingSummary]
    last: int | None


def _cited(games: list[tuple[GameStageControl, Citation]], side: Side) -> tuple[Citation, ...]:
    return tuple(c for g, c in games if g.zones[side].enough)


def _say_center(games: list[tuple[GameStageControl, Citation]], cfg: StageControlConfig) -> tuple[list[Statement], list[str]]:
    c = _add_center([g for g, _ in games], cfg)
    if c.share is None:
        return [], [
            f"No center-stage verdict: both sides were tracked at once for only {_pct(c.both_tracked_coverage)} "
            f"of the time, and a game needs {_pct(cfg.min_tracking_coverage)}."
        ]
    game_s = sum(g.game_s for g, _ in games)
    basis = f"of the {c.both_on_stage_s:.0f} s ({_pct(c.both_on_stage_s / game_s)} of play) with both tracked on stage"
    even = f"{_pct(c.share['even'])} was too close to call"
    if c.leader:
        other = OTHER[c.leader]
        text = (
            f"{c.leader} had the better stage control: closer to center for {_pct(c.share[c.leader])} {basis}, "
            f"against {_pct(c.share[other])} for {other}; {even}"
        )
    else:
        text = (
            f"neither side controlled center stage: left was closer for {_pct(c.share['left'])} {basis}, "
            f"right for {_pct(c.share['right'])}; {even}"
        )
    return [Statement(text, tuple(x for g, x in games if g.center.share))], []


def _say_zones(games: list[tuple[GameStageControl, Citation]], side: Side) -> list[Statement]:
    z = _add_zones(side, [g for g, _ in games])
    if z.share is None:
        return []
    text = (
        f"{side} spent {_pct(z.share['center_stage'])} of its tracked time at center stage, "
        f"{_pct(z.share['mid_corner'])} toward the corners and {_pct(z.share['offstage'])} offstage"
    )
    return [Statement(text, _cited(games, side))]


def _say_totals(games: list[tuple[GameStageControl, Citation]], side: Side, spans: list[PressureSpan], what: str) -> list[Statement]:
    cited = _cited(games, side)
    if not cited:
        return []
    if not spans:
        return [Statement(f"no long stretch {what} was tracked for {side}", cited)]
    t = _totals(side, spans)
    text = f"{side} had {_count(t.stretches, 'long stretch', 'es')} {what}"
    text += f": {t.seconds:.0f} s, {t.damage_taken}% taken and {_count(t.stocks_lost, 'stock')} lost"
    return [Statement(text, cited)]


def answer_stage(intent: str, scope: StageScope, cfg: StageControlConfig) -> tuple[list[Statement], list[str]]:
    """The statements and notes for one of `STAGE_INTENTS`."""
    games = [(g.stage_control, g.citation) for g in scope.games if g.stage_control is not None]
    if not games:
        return [], ["This set has no fighter_pos rows, so nothing is known about where the fighters were."]
    rows = [g for g, _ in games]
    sides = [scope.side] if scope.side else list(SIDES)
    losses = {s: [x for g in rows for x in g.situations if x.side == s] for s in sides}
    out: list[Statement] = []
    notes: list[str] = []
    several = len(games) > 1

    if intent == "stock_situations":
        chosen = sorted((x for s in sides for x in losses[s]), key=lambda x: (x.game_index, x.t))
        chosen = chosen[-scope.last :] if scope.last else chosen
        for s in sides:
            out += _pattern(s, [x for x in chosen if x.side == s], cfg)
        out += [Statement(describe_situation(x), (x.citation,)) for x in chosen]
        if not chosen:
            out = [Statement("no accepted stock loss was recorded", tuple(c for _, c in games))]
        return out, notes + (_loss_notes(rows) if chosen else [])

    if intent == "stage_control":
        out, notes = _say_center(games, cfg)
        for s in sides:
            out += _say_zones(games, s)
        for s in sides:
            out += [Statement(describe_span(x), cite_span(x)) for x in worst_first(_spans_of(rows, s))[:1]]
        for s in sides:
            out += _pattern(s, losses[s], cfg)
        relevant = [x for s in sides for x in losses[s]]
    else:
        kind = "corner" if intent == "corner_pressure" else "offstage"
        names = ("corner_pressure",) if kind == "corner" else ("ledge_trap", "offstage_edgeguard")
        spans = [x for s in sides for x in _spans_of(rows, s) if x.kind == kind]
        for s in sides:
            what = "in the corner" if kind == "corner" else "offstage"
            out += _say_totals(games, s, [x for x in spans if x.side == s], what)
        if scope.last:
            shown = sorted(spans, key=lambda x: (x.game_index, x.start_t))[-scope.last :]
        else:
            shown = worst_first(spans)[:5]
        out += [Statement(describe_span(x), cite_span(x)) for x in shown]
        relevant = [x for s in sides for x in losses[s] if x.situation in names]
        out += [Statement(describe_situation(x), (x.citation,)) for x in relevant]
        if len(shown) < len(spans):
            notes.append(f"Showing {len(shown)} of {len(spans)} stretches.")
    for s in sides:
        for g in rows:
            if not g.zones[s].enough:
                where = f" in game {g.game_index}" if several else ""
                notes.append(
                    f"No zone shares or stretches for {s}{where}: its place was known for only "
                    f"{_pct(g.zones[s].coverage)} of the game, and it takes {_pct(cfg.min_tracking_coverage)}."
                )
    if out:
        z = {s: _add_zones(s, rows) for s in sides}
        basis = ", ".join(f"{s} for {_pct(z[s].coverage)}" for s in sides)
        away = sum(x.offscreen_s for x in z.values())
        text = f"Tracked share of the game: {basis}. What happened in the rest is not known"
        text += f"; for {away:.0f} s of it a fighter was off the screen." if away >= 1 else "."
        notes.append(text)
    return out, notes + (_loss_notes(rows) if relevant else [])


def _loss_notes(games: list[GameStageControl]) -> list[str]:
    notes = ["A place is where the fighter was seen before the loss. The rows cannot tell an edgeguard from being launched offstage."]
    if not all(g.has_ledge_rows for g in games):
        notes.append("There are no ledge rows, so a stock lost after a ledge hang counts by position alone.")
    return notes


# --------------------------------------------------------------------------------- questions

_LOSS = r"(?:lose|loses|lost|losing|die[ds]?|dying|deaths?|stocks?|kos?|ko'?d|killed)"
STAGE_TOPICS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (intent, re.compile(pattern))
    for intent, pattern in (
        ("stock_situations", rf"\bwhere\b.*\b{_LOSS}\b|\bsituations?\b|\bledge[- ]?trap\w*"),
        ("stage_control", r"\bstage[- ]?(?:control|position\w*|presence)\b|\bcent(?:er|re)\b"),
        ("corner_pressure", r"\bcorner\w*"),
        ("offstage", r"\boff[- ]?stage\b|\bedge[- ]?guard\w*"),
    )
)


def stage_topic(text: str) -> str | None:
    return next((name for name, p in STAGE_TOPICS if p.search(text)), None)


def pressured_side(intent: str, side: Side, text: str) -> Side:
    """Whom a question about `side` is about: `edgeguards by left` are about right."""
    active = r"\bedge[- ]?guards?\b|\bedge[- ]?guarding\b|\b(?:get|got|take|took|score\w*|secure\w*)\b.*\b(?:kos?|kills?|stocks?)\b"
    passive = r"\bedge[- ]?guarded\b|\bagainst\b|\b(?:lose|loses|lost|losing|die[ds]?|dying|deaths?|ko'd|koed|killed)\b"
    if intent in ("offstage", "stock_situations") and re.search(active, text) and not re.search(passive, text):
        return OTHER[side]
    return side
