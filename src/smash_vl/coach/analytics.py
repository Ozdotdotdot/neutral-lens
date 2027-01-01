"""Citation-backed coaching analytics over the verified rows of one processed VOD.

    summary = summarize_vod("out/vods/bobc8_001")
    answer_question(summary, "What changed between the games left won and lost?")

Input is a folder written by `smash_vl.dataset`: `games.jsonl`, `stock_losses.jsonl`,
`observations.jsonl.gz` and, if there are any, `ledge_departures.jsonl` and `tracking.jsonl`
(`fighter_pos` and `stage_ledges` rows, which may also be among the observations; see
`smash_vl.coach.stage_control`). No video is opened.

Every `Statement` carries at least one `Citation` (game, match clock or video time, clip), and
one without raises. The rows are checked against each other first, because a confirmed row can be wrong:

  - The damage reader can lose a leading digit (122 -> 27 -> 127). A number that falls without
    a stock loss is not used until it is back, so it is neither a hit nor a death percentage.
  - A stock loss after which the old number comes back, or whose stock count is impossible or
    repeated, is `disputed`: it is listed, and left out of all statistics.
  - A game has a winner only if the stock counts read 3 -> 2 -> 1 -> 0 for exactly one side.

`left` and `right` are HUD sides, not people. File names, paths and URLs are never kept.
"""

from __future__ import annotations

import json
import pathlib
import re
import statistics
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Literal, NamedTuple

from smash_vl.coach.evidence import SIDES, Citation, Side, Statement, cite as _cite, clock
from smash_vl.coach.neutral import (
    GameNeutralSummary,
    NeutralConfig,
    NeutralOpening,
    NeutralSideProfile,
    SetNeutralSummary,
    answer_neutral,
    combine_neutral,
    empty_set_neutral,
    summarize_neutral_game,
)
from smash_vl.coach.stage_control import (
    STAGE_INTENTS,
    DamageRecord,
    GameStageControl,
    Rise,
    SetStageControl,
    StageControlConfig,
    StageScope,
    StageTrack,
    answer_stage,
    combine_stage,
    pressured_side,
    stage_topic,
    summarize_stage,
)
from smash_vl.dataset.builder import read_observations
from smash_vl.dataset.segment import GameSegment
from smash_vl.game_clock import GameClockIndex
from smash_vl.readers.ledge import OPTIONS, OUTCOMES, LedgeDepartureEvent
from smash_vl.schema import Observation, StockLossEvent

COACH_VERSION = "coach-grounded-v1"
DeathCategory = Literal["zero_or_sd", "early_ko", "standard", "late_survival", "unknown"]
CATEGORIES: tuple[str, ...] = ("zero_or_sd", "early_ko", "standard", "late_survival", "unknown")

RESPAWN_S = 1.0  # a new stock's number never shows this soon after the loss
NEW_CLOCK_SLACK_S = 10  # a clock starting further below a fresh one started in mid-match
_NAME = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9._-]{0,127}")
_CODE = re.compile(r"[a-z0-9_]{1,40}")
_VERSION = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9._+-]{0,127}")


@dataclass(frozen=True, slots=True)
class CoachConfig:
    """Times in seconds, damage in percentage points."""

    run_min_damage: int = 30
    run_max_counter: int = 5  # the attacker has to take less than this
    run_max_gap_s: float = 4.0  # between two hits, and from the last hit to the stock loss
    run_pad_s: float = 2.0
    ko_pre_s: float = 4.0
    ko_post_s: float = 2.0
    ledge_pre_s: float = 2.0
    ledge_post_s: float = 2.0
    max_read_age_s: float = 3.0  # an older number says nothing about the death percentage
    max_unread_s: float = 2.0  # damage found after a longer blind spell has no usable time
    max_step: int = 50  # more than this at once is more likely a misreading than a hit
    max_heal: int = 15  # a larger fall without a stock loss is a misreading
    stocks_per_game: int = 3
    low_coverage: float = 0.8
    stage: StageControlConfig = field(default_factory=StageControlConfig)
    neutral: NeutralConfig = field(default_factory=NeutralConfig)


# ---------------------------------------------------------------------------- results


@dataclass(slots=True)
class StockDeath:
    """One accepted stock loss. `death_pct` is the last confirmed number at or before `t`."""

    game_index: int
    side: Side
    t: float
    stocks_before: int | None
    stocks_after: int | None
    death_pct: int | None
    category: DeathCategory
    read_t: float | None  # when that number was last seen
    later_pct: int | None  # a higher number of the same stock, confirmed just after `t`
    why_unknown: str | None
    evidence: list[str]
    citation: Citation


@dataclass(slots=True)
class DisputedLoss:
    """A stock-loss row that other rows contradict. Not used in any statistic."""

    game_index: int
    side: Side
    t: float
    stocks_before: int | None
    stocks_after: int | None
    why: str
    citation: Citation


@dataclass(slots=True)
class StockProfile:
    side: Side
    stocks_lost: int
    known: int  # deaths with a percentage; the mean and median are over these alone
    mean_death_pct: float | None
    median_death_pct: float | None
    categories: dict[str, int]
    deaths: list[StockDeath]


@dataclass(slots=True)
class DamageRun:
    """Unanswered damage. `start_t` is the last moment before the first hit registered."""

    game_index: int
    attacker_side: Side
    victim_side: Side
    start_t: float
    end_t: float
    damage_dealt: int
    damage_from: int
    damage_to: int
    attacker_damage_taken: int
    ended_in_ko: bool
    ko_t: float | None
    ko_uncertain: bool  # no accepted stock loss, but the record cannot rule one out
    hits: list[tuple[float, int, int]]  # (confirmed at, number before, number after)
    clip_start: float
    clip_end: float
    game_clock: str | None = None  # the match clock at `start_t`
    ko_game_clock: str | None = None  # and at `ko_t`

    @property
    def citation(self) -> Citation:
        return Citation(self.game_index, self.start_t, self.clip_start, self.clip_end, "damage_run", self.game_clock)


@dataclass(slots=True)
class GameCoverage:
    """How much of a game could be read, and what is wrong with the rest."""

    timer: float | None
    damage: dict[str, float | None]
    stocks: dict[str, float | None]
    untrusted_damage_s: dict[str, float]  # time without a believable number, though one was confirmed
    unlocated_damage: dict[str, int]  # damage without a usable time, so in no run
    issues: list[str]


@dataclass(slots=True)
class GameCoachingSummary:
    game_index: int
    start_t: float
    end_t: float
    duration_s: float
    end_reason: str
    in_totals: bool  # false for what looks like a replay or a piece of another game
    winner: Side | None
    outcome_why: str
    lead_fraction: dict[str, float] | None  # share of the game: left ahead, right ahead, even
    comeback: bool | None  # the winner had been behind in stocks
    comeback_deficit: int | None
    comeback_from: Citation | None
    profiles: dict[str, StockProfile]
    runs: list[DamageRun]
    disputed: list[DisputedLoss]
    coverage: GameCoverage
    citation: Citation
    stage_control: GameStageControl | None = None  # None: the set has no fighter tracking
    neutral: GameNeutralSummary | None = None


@dataclass(slots=True)
class OutcomeGroup:
    """The games one side won."""

    games: list[int]
    mean_duration_s: float
    mean_death_pct: dict[str, float | None]
    known_deaths: dict[str, int]
    stocks_lost: dict[str, int]
    early_kos: dict[str, int]
    largest_run_against: dict[str, DamageRun | None]


@dataclass(slots=True)
class SetAdaptationComparison:
    """Games left won against games right won. Every shift is left-won minus right-won."""

    available: bool
    why: str
    left_won: OutcomeGroup | None
    right_won: OutcomeGroup | None
    death_pct_shift: dict[str, float | None]
    early_kos_per_game_shift: dict[str, float | None]
    largest_run_shift: dict[str, int | None]  # no run in a group counts as unknown
    duration_shift_s: float | None
    excluded: dict[int, str]


@dataclass(slots=True)
class LedgeDeparture:
    game_index: int
    side: Side
    t_grab: float
    t_depart: float
    option: str
    outcome: str
    damage_taken: float | None
    damage_dealt: float | None
    confidence: float
    citation: Citation


@dataclass(slots=True)
class LedgeProfile:
    side: Side
    options: dict[str, int]
    outcomes: dict[str, int]
    punished: int  # hit_taken + ko
    decided: int  # departures whose two seconds could be followed to the end
    punish_rate: float | None
    departures: list[LedgeDeparture]


@dataclass(slots=True)
class SetCoachingSummary:
    vod_id: str
    games: list[GameCoachingSummary]
    profiles: dict[str, StockProfile]
    adaptation: SetAdaptationComparison
    ledge: dict[str, LedgeProfile] | None  # None: there was no ledge file
    ledge_outside_games: int
    losses_outside_games: int
    observations: int
    model_versions: dict[str, str]
    config: CoachConfig = field(default_factory=CoachConfig)
    version: str = COACH_VERSION
    stage_control: SetStageControl = field(default_factory=SetStageControl)
    neutral: SetNeutralSummary = field(default_factory=empty_set_neutral)

    @property
    def counted(self) -> list[GameCoachingSummary]:
        return [g for g in self.games if g.in_totals]

    @property
    def runs(self) -> list[DamageRun]:
        """Runs of all counted games, largest first."""
        return sorted((r for g in self.counted for r in g.runs), key=lambda r: (-r.damage_dealt, r.start_t))


# ---------------------------------------------------------------------------- loading


class _Span(NamedTuple):
    """One confirmed value and when it was seen, without a break longer than a respawn."""

    start: float
    end: float
    value: int


class _Trace:
    """The confirmed values of one field and side. Small: one entry per change."""

    def __init__(self) -> None:
        self.spans: list[_Span] = []

    def push(self, t: float, value: int) -> None:
        last = self.spans[-1] if self.spans else None
        if last and last.value == value and t - last.end <= RESPAWN_S:
            self.spans[-1] = last._replace(end=t)
        else:
            self.spans.append(_Span(t, t, value))

    def between(self, start: float, end: float) -> list[_Span]:
        return [
            _Span(max(s.start, start), min(s.end, end), s.value)
            for s in self.spans
            if s.end >= start and s.start <= end
        ]


@dataclass(slots=True)
class VodRows:
    """The rows of one VOD, with the observations reduced to their confirmed changes."""

    vod_id: str
    games: list[GameSegment]
    stock_losses: list[StockLossEvent]
    ledge: list[LedgeDepartureEvent] | None
    damage: dict[str, _Trace]
    stocks: dict[str, _Trace]
    observations: int
    model_versions: dict[str, str]
    clocks: GameClockIndex = field(default_factory=lambda: GameClockIndex([]))
    track: StageTrack | None = None  # None: no `fighter_pos` rows


def _rows(path: pathlib.Path, build: Callable[[dict[str, Any]], Any]) -> list[Any]:
    """Parse a JSONL file. Errors name the file and line only: the rest may be private."""
    if not path.is_file():
        raise FileNotFoundError(f"the VOD folder has no {path.name}")
    out = []
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            if line.strip():
                try:
                    out.append(build(json.loads(line)))
                except (ValueError, KeyError, TypeError, AttributeError):
                    raise ValueError(f"{path.name} line {n} is not a valid row") from None
    return out


def load_vod(folder: str | pathlib.Path, *, vod_id: str | None = None) -> VodRows:
    """Read one `vods/<vod_id>/` folder. `vod_id` defaults to the name of the folder."""
    folder = pathlib.Path(folder)
    vod_id = folder.resolve().name if vod_id is None else vod_id
    if not _NAME.fullmatch(vod_id):
        raise ValueError("the vod_id must be letters, digits, '.', '_' or '-'")
    games = _rows(folder / "games.jsonl", GameSegment.from_dict)
    losses = _rows(folder / "stock_losses.jsonl", StockLossEvent.from_dict)
    ledge_file = folder / "ledge_departures.jsonl"
    ledge = _rows(ledge_file, LedgeDepartureEvent.from_dict) if ledge_file.is_file() else None
    traces: dict[str, dict[str, _Trace]] = {name: {s: _Trace() for s in SIDES} for name in ("damage_pct", "stocks")}
    versions: dict[str, str] = {}
    timer: list[tuple[float, float]] = []
    track_file = folder / "tracking.jsonl"
    track, own_track = StageTrack(), not track_file.is_file()
    count, last = 0, float("-inf")
    observations = folder / "observations.jsonl.gz"
    if not observations.is_file():
        raise FileNotFoundError("the VOD folder has no observations.jsonl.gz")
    try:
        for obs in read_observations(observations):
            count += 1
            if obs.t < last:
                raise ValueError
            last = obs.t
            if obs.field == "timer" and obs.status == "ok" and obs.value is not None:
                timer.append((obs.t, float(obs.value)))
            if obs.field in traces and obs.screen_side in SIDES:
                versions[obs.field] = obs.model_version
                # Only "ok" is confirmed. A blank or unknown display never becomes a number.
                if obs.status == "ok" and obs.value is not None:
                    traces[obs.field][obs.screen_side].push(obs.t, int(obs.value))
            elif own_track:
                track.push(obs)
    except (ValueError, KeyError, TypeError, EOFError, OSError):
        raise ValueError(f"observations.jsonl.gz is damaged or out of order near row {count}") from None
    if not own_track:  # tracking that was run on its own; it replaces any inside the observations
        _rows(track_file, lambda data: track.push(Observation.from_dict(data)))
    if track.fighters_seen:
        versions |= track.versions
    if losses:
        versions["stock_losses"] = losses[0].model_version
    if ledge:
        versions["ledge_departures"] = ledge[0].model_version
    return VodRows(
        vod_id=vod_id,
        games=sorted(games, key=lambda g: g.start_t),
        stock_losses=losses,
        ledge=ledge,
        damage=traces["damage_pct"],
        stocks=traces["stocks"],
        observations=count,
        model_versions={k: v if _VERSION.fullmatch(v) else "unrecognized" for k, v in sorted(versions.items())},
        clocks=GameClockIndex(timer),
        track=track if track.fighters_seen else None,
    )


# ----------------------------------------------------------------------- damage per game


class _Hit(NamedTuple):
    before_t: float  # the old number was last confirmed
    t: float  # the new number was first confirmed
    before: int
    after: int
    usable: bool  # its time and size are believable

    @property
    def size(self) -> int:
        return self.after - self.before


@dataclass(slots=True)
class _Damage:
    """One side's damage number through one game, with doubtful readings set aside."""

    hits: list[_Hit] = field(default_factory=list)
    falls: list[float] = field(default_factory=list)  # small drops, such as healing
    blind: list[tuple[float, float]] = field(default_factory=list)  # untrusted, never resolved
    untrusted_s: float = 0.0  # from the last number believed until it is back, or the stock is over
    # Per stock loss: percentage, when it was read, later percentage, why it is unknown.
    deaths: dict[float, tuple[int | None, float | None, int | None, str | None]] = field(default_factory=dict)


def _lost_digit(old: int, new: int) -> bool:
    return new < old and new in (old % 10, old % 100)


def _follow_damage(spans: list[_Span], losses: list[float], end: float, cfg: CoachConfig) -> _Damage:
    """Split the number into stocks, hits and doubtful readings. `losses` are times."""
    out = _Damage()
    waiting = sorted(losses)
    stock: list[_Span] = []  # trusted readings of the current stock
    doubt: float | None = None  # when the readings not believed now began

    def give_up(until: float) -> None:
        out.blind.append((stock[-1].end, until))
        out.untrusted_s += max(0.0, until - stock[-1].end)

    def lose_stock(kt: float) -> None:
        nonlocal stock, doubt
        seen = [s for s in stock if s.start <= kt]
        later = [s.value for s in stock if s.start > kt]
        why = pct = read_t = None
        if doubt is not None and doubt <= kt:
            why = "the number had fallen without a stock loss, as when a digit is lost"
        elif not seen:
            why = "no damage number was confirmed on this stock"
        else:
            read_t = min(seen[-1].end, kt)
            if kt - read_t > cfg.max_read_age_s:
                why = f"the number had not been readable for {kt - read_t:.1f} s"
            else:
                pct = seen[-1].value
        higher = later[-1] if later and pct is not None and later[-1] > pct else None
        out.deaths[kt] = (pct, read_t if pct is not None else None, higher, why)
        if doubt is not None:
            give_up(kt)
        stock, doubt = [], None

    for span in spans:
        while waiting and span.start >= waiting[0]:
            if span.start <= waiting[0] + RESPAWN_S and not (stock and span.value < stock[-1].value):
                break  # still the last number of the stock being lost
            lose_stock(waiting.pop(0))
        if not stock:
            stock.append(span)
            continue
        old = stock[-1]
        if span.value < old.value:
            if old.value - span.value > cfg.max_heal or _lost_digit(old.value, span.value):
                doubt = span.start if doubt is None else doubt
                continue
            out.falls.append(span.start)
        elif span.value > old.value:
            step = span.value - old.value
            usable = span.start - old.end <= cfg.max_unread_s and step <= cfg.max_step
            out.hits.append(_Hit(old.end, span.start, old.value, span.value, usable))
        if doubt is not None:  # the number is back
            out.untrusted_s += span.start - old.end
            doubt = None
        stock.append(span)
    for kt in waiting:
        lose_stock(kt)
    if doubt is not None:
        give_up(end)
    return out


def _disproof(spans: list[_Span], t: float, end: float) -> str | None:
    """Why the damage number says that no stock was lost at `t`. A new stock starts at 0."""
    before = [s.value for s in spans if s.start <= t]
    after = [s.value for s in spans if s.start <= end and min(s.end, end) > t + RESPAWN_S]
    if not before or not after or before[-1] == 0:
        return None
    old, new = before[-1], after[0]
    if new >= old or (new > 0 and _lost_digit(old, new)):
        return f"the damage number went from {old}% to {new}% instead of back to 0%"
    return None


# ------------------------------------------------------------------------- one game


def _category(pct: int | None) -> DeathCategory:
    if pct is None:
        return "unknown"
    if pct <= 10:
        return "zero_or_sd"
    if pct < 80:
        return "early_ko"
    return "standard" if pct <= 130 else "late_survival"


def _profile(side: Side, deaths: Iterable[StockDeath]) -> StockProfile:
    deaths = sorted(deaths, key=lambda d: d.t)
    known = [d.death_pct for d in deaths if d.death_pct is not None]
    counts = Counter(d.category for d in deaths)
    return StockProfile(
        side=side,
        stocks_lost=len(deaths),
        known=len(known),
        mean_death_pct=round(statistics.fmean(known), 1) if known else None,
        median_death_pct=round(float(statistics.median(known)), 1) if known else None,
        categories={name: counts[name] for name in CATEGORIES},
        deaths=deaths,
    )


def _check_losses(
    game: GameSegment, rows: VodRows, spans: dict[str, list[_Span]], cfg: CoachConfig
) -> tuple[list[StockLossEvent], list[tuple[StockLossEvent, str]]]:
    """Separate the stock losses of a game into accepted ones and contradicted ones."""
    listed = {(e.screen_side, round(e.t, 3)) for e in rows.stock_losses}
    good: list[StockLossEvent] = []
    bad: list[tuple[StockLossEvent, str]] = []
    for e in game.ko_events:
        before, after = e.stocks_before, e.stocks_after
        why = _disproof(spans[e.screen_side], e.t, game.end_t)
        if (e.screen_side, round(e.t, 3)) not in listed:
            why = "it is not in stock_losses.jsonl"
        elif before is not None and after is not None:
            if before > cfg.stocks_per_game or after < 0 or before - after != 1:
                why = f"the stock count {before} -> {after} is not one stock of a {cfg.stocks_per_game}-stock game"
        if why:
            bad.append((e, why))
        else:
            good.append(e)
    # Two losses of the same stock: nothing here says which is real.
    count = Counter((e.screen_side, e.stocks_after) for e in good if e.stocks_after is not None)
    repeated = [e for e in good if count[e.screen_side, e.stocks_after] > 1]
    bad += [(e, f"the count {e.stocks_before} -> {e.stocks_after} is reported more than once") for e in repeated]
    return [e for e in good if e not in repeated], sorted(bad, key=lambda b: b[0].t)


def _find_runs(
    game: GameSegment,
    damage: dict[str, _Damage],
    losses: dict[str, list[float]],
    uncertain_end: bool,
    disputed: list[DisputedLoss],
    clocks: GameClockIndex,
    cfg: CoachConfig,
) -> list[DamageRun]:
    """Longest unanswered strings of damage, taken greedily in time order."""
    runs: list[DamageRun] = []
    for victim in SIDES:
        attacker: Side = "right" if victim == "left" else "left"
        theirs = damage[attacker]
        ends = sorted([*losses["left"], *losses["right"], *damage[victim].falls])

        def taken(start: float, end: float) -> int:
            """Damage to the attacker that may have happened between `start` and `end`."""
            if any(a <= end and b >= start for a, b in theirs.blind):
                return cfg.run_max_counter  # cannot be shown to be less
            return sum(
                h.size
                for h in theirs.hits
                if (start <= h.before_t <= end if h.usable else h.before_t <= end and h.t >= start)
            )

        def close(hits: list[_Hit]) -> None:
            if not hits:
                return
            start, last = hits[0].before_t, hits[-1]
            dealt = last.after - hits[0].before
            counter = taken(start, last.before_t)
            if dealt < cfg.run_min_damage or counter >= cfg.run_max_counter:
                return
            limit = last.t + cfg.run_max_gap_s
            ko = next((k for k in losses[victim] if last.before_t <= k <= limit), None)
            if ko is not None:
                attacker_died = any(last.before_t <= k <= ko for k in losses[attacker])
                if attacker_died or taken(start, ko) >= cfg.run_max_counter:
                    ko = None
            doubtful = any(d.side == victim and last.before_t <= d.t <= limit for d in disputed)
            runs.append(
                DamageRun(
                    game_index=game.game_index,
                    attacker_side=attacker,
                    victim_side=victim,
                    start_t=round(start, 3),
                    end_t=round(last.t, 3),
                    damage_dealt=dealt,
                    damage_from=hits[0].before,
                    damage_to=last.after,
                    attacker_damage_taken=counter,
                    ended_in_ko=ko is not None,
                    ko_t=ko,
                    ko_uncertain=ko is None and (doubtful or (uncertain_end and game.end_t <= limit)),
                    hits=[(round(h.t, 3), h.before, h.after) for h in hits],
                    clip_start=round(max(0.0, start - cfg.run_pad_s), 3),
                    clip_end=round(last.t + cfg.run_pad_s, 3),
                    game_clock=clocks.lookup(start),
                    ko_game_clock=None if ko is None else clocks.lookup(ko),
                )
            )

        now: list[_Hit] = []
        for hit in damage[victim].hits:
            if not hit.usable:
                close(now)
                now = []
                continue
            if now and (
                hit.t - now[-1].t > cfg.run_max_gap_s
                or any(now[-1].before_t < e <= hit.t for e in ends)
                or taken(now[0].before_t, hit.before_t) >= cfg.run_max_counter
            ):
                close(now)
                now = []
            now.append(hit)
        close(now)
    return sorted(runs, key=lambda r: (r.start_t, r.victim_side))


def _summarize_game(game: GameSegment, rows: VodRows, in_totals: bool, cfg: CoachConfig) -> GameCoachingSummary:
    n = game.game_index
    spans = {s: rows.damage[s].between(game.start_t, game.end_t + RESPAWN_S) for s in SIDES}
    good, bad = _check_losses(game, rows, spans, cfg)
    clocks = rows.clocks.between(game.start_t, game.end_t)

    def ko_clip(t: float) -> Citation:
        return _cite(n, t, t - cfg.ko_pre_s, t + cfg.ko_post_s, "stock_loss", clocks.lookup(t))

    disputed = [
        DisputedLoss(n, e.screen_side, round(e.t, 3), e.stocks_before, e.stocks_after, why, ko_clip(e.t))
        for e, why in bad
    ]
    losses = {s: [e.t for e in good if e.screen_side == s] for s in SIDES}
    damage = {s: _follow_damage(spans[s], losses[s], game.end_t, cfg) for s in SIDES}
    deaths = []
    for e in good:
        pct, read_t, later, why_not = damage[e.screen_side].deaths[e.t]
        deaths.append(
            StockDeath(
                game_index=n,
                side=e.screen_side,
                t=round(e.t, 3),
                stocks_before=e.stocks_before,
                stocks_after=e.stocks_after,
                death_pct=pct,
                category=_category(pct),
                read_t=read_t,
                later_pct=later,
                why_unknown=why_not,
                evidence=[x for x in e.evidence if _CODE.fullmatch(x)],
                citation=ko_clip(e.t),
            )
        )

    # Do the counts tell a whole story? A side that lost nothing must have shown its stocks.
    full = cfg.stocks_per_game
    ladder = [(k, k - 1) for k in range(full, 0, -1)]
    clean = {}
    for side in SIDES:
        steps = [(e.stocks_before, e.stocks_after) for e in good if e.screen_side == side]
        shown: Counter[int] = Counter()
        for s in rows.stocks[side].between(game.start_t, game.end_t):
            shown[s.value] += s.end - s.start  # type: ignore[assignment]
        clean[side] = steps == ladder[: len(steps)] and (bool(steps) or (bool(shown) and max(shown, key=shown.__getitem__) == full))
    winner: Side | None = None
    out = [s for s in SIDES if clean[s] and len(losses[s]) == full]
    if not all(clean.values()):
        why = f"the stock counts do not follow {full} down to 0 without gaps or doubts"
    elif len(out) != 1:
        why = f"no side was seen losing all {full} stocks" if not out else "both sides were seen losing every stock"
    elif good[-1].screen_side != out[0] or game.end_t - good[-1].t > 6.0:
        why = "play went on after a side had lost its last stock"
    else:
        winner = "right" if out[0] == "left" else "left"
        why = f"{out[0]} lost all {full} stocks"

    lead = comeback = deficit = origin = None
    if all(clean.values()) and game.duration_s > 0:
        spent = {"left": 0.0, "right": 0.0, "even": 0.0}
        lost = {"left": 0, "right": 0}
        since, worst = game.start_t, 0
        for e in [*good, None]:
            until = min(e.t, game.end_t) if e else game.end_t
            ahead = "even" if lost["left"] == lost["right"] else min(lost, key=lost.__getitem__)
            spent[ahead] += until - since
            since = until
            if e:
                lost[e.screen_side] += 1
                behind = lost[winner] - lost["left" if winner == "right" else "right"] if winner else 0
                if behind > worst:
                    worst, origin = behind, ko_clip(e.t)
        lead = {k: round(v / game.duration_s, 3) for k, v in spent.items()}
        if winner:
            comeback, deficit = worst > 0, worst

    coverage = {"left": game.damage_coverage_left, "right": game.damage_coverage_right}
    issues = []
    if not in_totals:
        issues.append(
            "the match clock starts well below a fresh one, so this is a replay, a highlight or part of a game; "
            "it is left out of all set totals"
        )
    if game.meta.get("clock_continues_previous"):
        issues.append("the clock carries on from the game before, so the two may be one game with a cutaway")
    if winner is None:
        issues.append(f"winner unknown: {why}")
    if disputed:
        issues.append(f"{len(disputed)} disputed stock loss(es) left out")
    for side in SIDES:
        missing = sum(d.death_pct is None for d in deaths if d.side == side)
        if missing:
            issues.append(f"{missing} of {len(losses[side])} death percentages unknown for {side}")
        if coverage[side] is None:
            issues.append(f"the damage reader did not run for {side}")
        elif coverage[side] < cfg.low_coverage:
            issues.append(f"the damage of {side} was readable in only {100 * coverage[side]:.0f}% of the rows")
        if damage[side].untrusted_s > 0:
            issues.append(
                f"{damage[side].untrusted_s:.1f} s of {side}'s damage readings not used: "
                "the number fell without a stock loss, as when a digit is lost"
            )
    lost_track = {s: sum(h.size for h in damage[s].hits if not h.usable) for s in SIDES}
    for side in SIDES:
        if lost_track[side]:
            issues.append(f"{lost_track[side]}% damage to {side} has no reliable time or size, so it is in no run")
    rises_by_side: dict[Side, list[Rise]] = {
        s: [Rise(h.before_t, h.t, h.size) for h in damage[s].hits if h.usable] for s in SIDES
    }
    untrusted_by_side: dict[Side, list[tuple[float, float]]] = {
        s: [*damage[s].blind, *((h.before_t, h.t) for h in damage[s].hits if not h.usable)] for s in SIDES
    }
    stage_ctrl = (
        None
        if rows.track is None
        else summarize_stage(
            n,
            game.start_t,
            game.end_t,
            rows.track,
            losses=losses,
            damage={
                s: DamageRecord(
                    rises=rises_by_side[s],
                    readable=[(x.start, x.end) for x in spans[s]],
                )
                for s in SIDES
            },
            ledge=rows.ledge,
            clocks=clocks,
            cfg=cfg.stage,
        )
    )
    neutral_game = summarize_neutral_game(
        n,
        rises=rises_by_side,
        losses=losses,
        damage_coverage=coverage,
        clocks=clocks,
        cfg=cfg.neutral,
        untrusted=untrusted_by_side,
        track=rows.track,
        stage_control=stage_ctrl,
        stage_cfg=cfg.stage,
        ko_pre_s=cfg.ko_pre_s,
        ko_post_s=cfg.ko_post_s,
    )
    return GameCoachingSummary(
        game_index=n,
        start_t=game.start_t,
        end_t=game.end_t,
        duration_s=game.duration_s,
        end_reason=game.end_reason if _CODE.fullmatch(str(game.end_reason)) else "unrecognized",
        in_totals=in_totals,
        winner=winner,
        outcome_why=why,
        lead_fraction=lead,
        comeback=comeback,
        comeback_deficit=deficit,
        comeback_from=origin,
        profiles={s: _profile(s, (d for d in deaths if d.side == s)) for s in SIDES},
        runs=_find_runs(game, damage, losses, winner is None, disputed, clocks, cfg),
        disputed=disputed,
        coverage=GameCoverage(
            timer=game.timer_coverage,
            damage=dict(coverage),
            stocks={"left": game.stocks_coverage_left, "right": game.stocks_coverage_right},
            untrusted_damage_s={s: round(damage[s].untrusted_s, 2) for s in SIDES},
            unlocated_damage=lost_track,
            issues=issues,
        ),
        citation=_cite(n, game.start_t, game.start_t, game.end_t, "game", clocks.lookup(game.start_t)),
        stage_control=stage_ctrl,
        neutral=neutral_game,
    )


# -------------------------------------------------------------------------- whole set


def _largest(runs: Iterable[DamageRun], victim: str) -> DamageRun | None:
    return max((r for r in runs if r.victim_side == victim), key=lambda r: r.damage_dealt, default=None)


def _group(games: list[GameCoachingSummary]) -> OutcomeGroup:
    merged = {s: _profile(s, (d for g in games for d in g.profiles[s].deaths)) for s in SIDES}
    return OutcomeGroup(
        games=[g.game_index for g in games],
        mean_duration_s=round(statistics.fmean(g.duration_s for g in games), 1),
        mean_death_pct={s: merged[s].mean_death_pct for s in SIDES},
        known_deaths={s: merged[s].known for s in SIDES},
        stocks_lost={s: merged[s].stocks_lost for s in SIDES},
        early_kos={s: merged[s].categories["early_ko"] for s in SIDES},
        largest_run_against={s: _largest((r for g in games for r in g.runs), s) for s in SIDES},
    )


def _compare(games: list[GameCoachingSummary]) -> SetAdaptationComparison:
    won = {s: [g for g in games if g.in_totals and g.winner == s] for s in SIDES}
    excluded = {
        g.game_index: g.outcome_why if g.in_totals else "not a whole game" for g in games if not (g.in_totals and g.winner)
    }
    a, b = (_group(won[s]) if won[s] else None for s in SIDES)
    if a is None or b is None:
        known = len(won["left"]) + len(won["right"])
        only = "left" if won["left"] else "right"
        if known == 0:
            why = "no game has a known winner"
        elif known == 1:
            why = "only one game has a known winner"
        else:
            why = f"{only} won every game with a known winner, so there is no lost game to compare"
        nothing: dict[str, Any] = dict.fromkeys(SIDES)
        return SetAdaptationComparison(
            False, why, a, b, dict(nothing), dict(nothing), dict(nothing), None, excluded
        )

    def minus(x: float | None, y: float | None) -> float | None:
        return None if x is None or y is None else round(x - y, 1)

    # A missing percentage is no random gap: a lost leading digit hides only those above 99%.
    # It could also be an early KO. So averages and counts compare only if all are known.
    whole = {s: all(g.known_deaths[s] == g.stocks_lost[s] for g in (a, b)) for s in SIDES}
    runs = {s: [g.largest_run_against[s] for g in (a, b)] for s in SIDES}
    return SetAdaptationComparison(
        available=True,
        why=f"left won {len(a.games)} and right won {len(b.games)} of the games with a known winner",
        left_won=a,
        right_won=b,
        death_pct_shift={s: minus(a.mean_death_pct[s], b.mean_death_pct[s]) if whole[s] else None for s in SIDES},
        early_kos_per_game_shift={
            s: round(a.early_kos[s] / len(a.games) - b.early_kos[s] / len(b.games), 2) if whole[s] else None
            for s in SIDES
        },
        largest_run_shift={s: x.damage_dealt - y.damage_dealt if x and y else None for s, (x, y) in runs.items()},
        duration_shift_s=minus(a.mean_duration_s, b.mean_duration_s),
        excluded=excluded,
    )


def _ledge(
    events: list[LedgeDepartureEvent], games: list[GameCoachingSummary], clocks: GameClockIndex, cfg: CoachConfig
) -> tuple[dict[str, LedgeProfile], int]:
    found: dict[str, list[LedgeDeparture]] = {s: [] for s in SIDES}
    outside = 0
    for e in sorted(events, key=lambda e: e.t_depart):
        game = next((g for g in games if g.in_totals and g.start_t <= e.t_depart <= g.end_t), None)
        if game is None or e.screen_side not in SIDES:
            outside += 1
            continue
        found[e.screen_side].append(
            LedgeDeparture(
                game_index=game.game_index,
                side=e.screen_side,
                t_grab=round(e.t_grab, 3),
                t_depart=round(e.t_depart, 3),
                option=e.observed_option,
                outcome=e.outcome_2s,
                damage_taken=e.damage_taken_2s,
                damage_dealt=e.damage_dealt_2s,
                confidence=e.confidence,
                citation=_cite(
                    game.game_index,
                    e.t_depart,
                    e.t_grab - cfg.ledge_pre_s,
                    e.t_depart + cfg.ledge_post_s,
                    "ledge_departure",
                    clocks.between(game.start_t, game.end_t).lookup(e.t_depart),
                ),
            )
        )
    profiles = {}
    for side, rows in found.items():
        options, outcomes = Counter(d.option for d in rows), Counter(d.outcome for d in rows)
        punished = outcomes["hit_taken"] + outcomes["ko"]
        decided = len(rows) - outcomes["interrupted_clip"]
        profiles[side] = LedgeProfile(
            side=side,  # type: ignore[arg-type]
            options={name: options[name] for name in OPTIONS},
            outcomes={name: outcomes[name] for name in OUTCOMES},
            punished=punished,
            decided=decided,
            punish_rate=round(punished / decided, 3) if decided else None,
            departures=rows,
        )
    return profiles, outside


def summarize_rows(rows: VodRows, config: CoachConfig | None = None) -> SetCoachingSummary:
    cfg = config or CoachConfig()
    games: list[GameCoachingSummary] = []
    fresh: int | None = None  # the clock a match of this set starts from
    for game in rows.games:
        start = game.timer_start_s
        partial = (
            fresh is not None
            and start is not None
            and start < fresh - NEW_CLOCK_SLACK_S
            and not game.meta.get("clock_continues_previous")
        )
        if start is not None:
            fresh = max(start, fresh or 0)
        games.append(_summarize_game(game, rows, not partial, cfg))
    inside = {(e.screen_side, round(e.t, 3)) for g in rows.games for e in g.ko_events}
    ledge, ledge_outside = _ledge(rows.ledge, games, rows.clocks, cfg) if rows.ledge is not None else (None, 0)
    return SetCoachingSummary(
        vod_id=rows.vod_id,
        games=games,
        profiles={
            s: _profile(s, (d for g in games if g.in_totals for d in g.profiles[s].deaths)) for s in SIDES
        },
        adaptation=_compare(games),
        ledge=ledge,
        ledge_outside_games=ledge_outside,
        losses_outside_games=sum((e.screen_side, round(e.t, 3)) not in inside for e in rows.stock_losses),
        observations=rows.observations,
        model_versions=rows.model_versions,
        config=cfg,
        stage_control=combine_stage([g.stage_control for g in games if g.in_totals and g.stage_control], cfg.stage)
        if rows.track is not None
        else SetStageControl(),
        neutral=combine_neutral([g.neutral for g in games if g.in_totals and g.neutral is not None], cfg.neutral),
    )


def summarize_vod(
    folder: str | pathlib.Path, config: CoachConfig | None = None, *, vod_id: str | None = None
) -> SetCoachingSummary:
    """Load one processed VOD folder and compute its coaching summary."""
    return summarize_rows(load_vod(folder, vod_id=vod_id), config)


# ------------------------------------------------------------------------- questions

# Every set can answer these. `STAGE_INTENTS` need fighter tracking on top.
INTENTS = (
    "stock_losses",
    "early_kos",
    "biggest_runs",
    "neutral",
    "won_vs_lost",
    "ledge_departures",
    "stock_lead",
    "coverage",
)


@dataclass(slots=True)
class Answer:
    """`statements` are facts with evidence. `notes` say what is missing or was assumed."""

    question: str
    intent: str | None
    answered: bool
    statements: list[Statement]
    notes: list[str]

    def __str__(self) -> str:
        return "\n".join([*(f"- {s}" for s in self.statements), *(f"Note: {n}" for n in self.notes)])


class _Scope(NamedTuple):
    side: Side | None  # the side that lost the stock, took the damage or left the ledge
    attacker: Side | None  # damage runs only
    games: list[GameCoachingSummary]
    last: int | None
    options: list[str]


def describe_death(d: StockDeath) -> str:
    count = "" if d.stocks_before is None else f" ({d.stocks_before} -> {d.stocks_after})"
    if d.death_pct is None:
        return f"{d.side} lost a stock{count} at an unknown percentage: {d.why_unknown}"
    label = {
        "zero_or_sd": "10% or less, possibly a self-destruct",
        "early_ko": "early, under 80%",
        "standard": "standard, 80-130%",
        "late_survival": "late, over 130%",
    }[d.category]
    later = "" if d.later_pct is None else f"; {d.later_pct}% was confirmed just after"
    return f"{d.side} lost a stock{count} at {d.death_pct}% ({label}{later})"


def describe_run(r: DamageRun) -> str:
    text = (
        f"{r.victim_side} went from {r.damage_from}% to {r.damage_to}% (+{r.damage_dealt}%) in "
        f"{r.end_t - r.start_t:.1f} s while {r.attacker_side} took {r.attacker_damage_taken}%"
    )
    if r.ended_in_ko:
        return f"{text}; {r.victim_side} lost the stock at {r.ko_game_clock or clock(r.ko_t or 0.0)}"
    return f"{text}; whether a stock loss followed is not known" if r.ko_uncertain else text


def cite_run(r: DamageRun, cfg: CoachConfig) -> tuple[Citation, ...]:
    if r.ko_t is None:
        return (r.citation,)
    loss = _cite(r.game_index, r.ko_t, r.ko_t - cfg.ko_pre_s, r.ko_t + cfg.ko_post_s, "stock_loss", r.ko_game_clock)
    return (r.citation, loss)


def describe_departure(d: LedgeDeparture) -> str:
    option = "with an option that could not be identified" if d.option == "unknown" else f"with {d.option}"
    taken = "" if not d.damage_taken else f" ({d.damage_taken:g}% taken)"
    outcome = {
        "hit_taken": f"was hit within 2 s{taken}",
        "ko": "lost the stock within 2 s",
        "hit_dealt": "landed a hit within 2 s",
        "escaped_no_hit": "was not hit within 2 s",
        "interrupted_clip": "could not be followed for 2 s",
    }[d.outcome]
    return f"{d.side} left the ledge {option} and {outcome}"


def _last(items: list[Any], scope: _Scope) -> list[Any]:
    return items[-scope.last :] if scope.last else items


def _games_of(scope: _Scope) -> tuple[Citation, ...]:
    return tuple(g.citation for g in scope.games)


def _mean_text(side: str, mean: float | None, known: int, lost: int) -> str:
    if not lost:
        return f"{side} lost no stock"
    if mean is None:
        return f"{side} has no known death percentage ({lost} stocks lost)"
    return f"{side} lost stocks at {mean:g}% on average ({known} of {lost} known)"


def _missing_note(deaths: Iterable[StockDeath]) -> list[str]:
    missing = sum(d.death_pct is None for d in deaths)
    if not missing:
        return []
    return [
        f"{missing} death percentage(s) are unknown, so averages may be off. They are too low if the reader "
        "lost the leading digit, because that only happens above 99%, and an unknown one could also be early."
    ]


def _say_losses(s: SetCoachingSummary, scope: _Scope) -> tuple[list[Statement], list[str]]:
    sides = [scope.side] if scope.side else list(SIDES)
    deaths = sorted((d for g in scope.games for x in sides for d in g.profiles[x].deaths), key=lambda d: d.t)
    deaths = _last(deaths, scope)
    if not deaths:
        return [Statement("no accepted stock loss was recorded", _games_of(scope))], []
    out = [Statement(describe_death(d), (d.citation,)) for d in deaths]
    if len(deaths) > 1:
        for side in sides:
            p = _profile(side, (d for d in deaths if d.side == side))
            if p.deaths:
                text = _mean_text(side, p.mean_death_pct, p.known, p.stocks_lost)
                if p.median_death_pct is not None:
                    text += f", median {p.median_death_pct:g}%"
                out.append(Statement(text, tuple(d.citation for d in p.deaths)))
    disputed = sum(d.side in sides for g in scope.games for d in g.disputed)
    notes = _missing_note(deaths)
    if disputed:
        notes.append(f"{disputed} disputed stock loss(es) are not in this answer.")
    return out, notes


def _say_early(s: SetCoachingSummary, scope: _Scope) -> tuple[list[Statement], list[str]]:
    sides = [scope.side] if scope.side else list(SIDES)
    deaths = sorted((d for g in scope.games for x in sides for d in g.profiles[x].deaths), key=lambda d: d.t)
    early = _last([d for d in deaths if d.category in ("early_ko", "zero_or_sd")], scope)
    out = [Statement(describe_death(d), (d.citation,)) for d in early]
    if not early:
        out = [Statement("no stock loss under 80% was recorded", _games_of(scope))]
    notes = _missing_note(deaths)
    if any(d.category == "zero_or_sd" for d in early):
        notes.append("The rows cannot tell a self-destruct from a KO at a very low percentage.")
    return out, notes


def _say_runs(s: SetCoachingSummary, scope: _Scope) -> tuple[list[Statement], list[str]]:
    runs = [
        r
        for g in scope.games
        for r in g.runs
        if scope.side in (None, r.victim_side) and scope.attacker in (None, r.attacker_side)
    ]
    c = s.config
    rule = f"A run is {c.run_min_damage}% or more with under {c.run_max_counter}% in return and at most {c.run_max_gap_s:g} s between hits."
    notes = [rule]
    unused = [g for g in scope.games if max(g.coverage.untrusted_damage_s.values()) > s.config.max_unread_s]
    if unused:
        names = ", ".join(f"G{g.game_index}" for g in unused)
        notes.append(f"Runs may be missing or cut short in {names}, where damage readings could not be used.")
    if not runs:
        return [Statement("no unanswered damage run was found", _games_of(scope))], notes
    if scope.last:
        shown = sorted(runs, key=lambda r: r.start_t)[-scope.last :]
    else:
        shown = sorted(runs, key=lambda r: (-r.damage_dealt, r.start_t))[:5]
    if len(shown) < len(runs):
        notes.append(f"Showing {len(shown)} of {len(runs)} runs.")
    return [Statement(describe_run(r), cite_run(r, c)) for r in shown], notes


def _say_adaptation(s: SetCoachingSummary, scope: _Scope) -> tuple[list[Statement], list[str]]:
    a = s.adaptation
    notes = [f"Game {n} is not compared: {why}." for n, why in a.excluded.items()]
    if not a.available or a.left_won is None or a.right_won is None:
        return [], [f"Nothing to compare: {a.why}.", *notes]
    games = {g.game_index: g for g in s.games}
    groups = {"left": a.left_won, "right": a.right_won}
    names = {w: f"in the games {w} won ({', '.join(f'G{n}' for n in g.games)})" for w, g in groups.items()}
    cited = {w: tuple(games[n].citation for n in g.games) for w, g in groups.items()}
    out = []
    compared = [d for g in groups.values() for n in g.games for x in SIDES for d in games[n].profiles[x].deaths]
    notes += _missing_note(d for d in compared if scope.side in (None, d.side))
    for side in [scope.side] if scope.side else SIDES:
        parts, evidence, per_game, early = [], [], [], []
        for w, g in groups.items():
            deaths = [d for n in g.games for d in games[n].profiles[side].deaths]
            evidence += [d.citation for d in deaths] or cited[w]
            early += [d.citation for d in deaths if d.category == "early_ko"] or cited[w]
            parts.append(f"{names[w]} {_mean_text(side, g.mean_death_pct[side], g.known_deaths[side], g.stocks_lost[side])}")
            unknown = g.stocks_lost[side] - g.known_deaths[side]
            per_game.append(f"{g.early_kos[side]}{f' (and {unknown} unknown)' if unknown else ''} {names[w]}")
        shift = a.death_pct_shift[side]
        tail = "" if shift is None else f"; a difference of {shift:+g} points"
        out.append(Statement(f"{parts[0]}, and {parts[1]}{tail}", tuple(evidence)))
        out.append(Statement(f"early stock losses (under 80%) of {side}: {'; '.join(per_game)}", tuple(early)))
        parts, evidence = [], []
        for w, g in groups.items():
            run = g.largest_run_against[side]
            parts.append(f"{f'+{run.damage_dealt}%' if run else 'none found'} {names[w]}")
            evidence += [run.citation] if run else cited[w]
        out.append(Statement(f"largest unanswered run against {side}: {'; '.join(parts)}", tuple(evidence)))
    lengths = "; ".join(f"{clock(g.mean_duration_s)} {names[w]}" for w, g in groups.items())
    out.append(Statement(f"average game length: {lengths}", (*cited["left"], *cited["right"])))
    notes.append(
        f"This describes {len(a.left_won.games) + len(a.right_won.games)} games. It shows what differed, not why a game was won."
    )
    return out, notes


def _say_ledge(s: SetCoachingSummary, scope: _Scope) -> tuple[list[Statement], list[str]]:
    if s.ledge is None:
        return [], ["This set has no ledge_departures.jsonl, so nothing is known about ledge options."]
    sides = [scope.side] if scope.side else list(SIDES)
    wanted = {g.game_index for g in scope.games}
    rows = sorted((d for x in sides for d in s.ledge[x].departures if d.game_index in wanted), key=lambda d: d.t_depart)
    if scope.options:
        rows = [d for d in rows if d.option in scope.options]
    rows = _last(rows, scope)
    if not rows:
        return [Statement("no matching ledge departure was recorded", _games_of(scope))], []
    out = [Statement(describe_departure(d), (d.citation,)) for d in rows]
    for side in sides:
        mine = [d for d in rows if d.side == side]
        decided = [d for d in mine if d.outcome != "interrupted_clip"]
        if len(mine) > 1 and decided:
            hit = sum(d.outcome in ("hit_taken", "ko") for d in decided)
            text = f"{side} was hit or lost the stock within 2 s after {hit} of {len(decided)} departures that could be followed"
            out.append(Statement(text, tuple(d.citation for d in decided)))
    return out, ["Options are visible paths, not button presses."]


def _say_lead(s: SetCoachingSummary, scope: _Scope) -> tuple[list[Statement], list[str]]:
    out, notes = [], []
    for g in scope.games:
        if g.lead_fraction is None:
            notes.append(f"Stock lead of game {g.game_index} is unknown: {g.outcome_why}.")
            continue
        f = g.lead_fraction
        text = (
            f"in game {g.game_index} left was ahead in stocks for {100 * f['left']:.0f}% of the time, "
            f"right for {100 * f['right']:.0f}%, and it was even for {100 * f['even']:.0f}%"
        )
        cited = [g.citation]
        if g.winner:
            text += f"; {g.winner} won"
            if g.comeback and g.comeback_from:
                text += f" after being {g.comeback_deficit} stock(s) behind"
                cited.append(g.comeback_from)
        else:
            notes.append(f"Game {g.game_index} has no known winner: {g.outcome_why}.")
        out.append(Statement(text, tuple(cited)))
    return out, notes


def _say_coverage(s: SetCoachingSummary, scope: _Scope) -> tuple[list[Statement], list[str]]:
    out = [
        Statement(f"game {g.game_index}: {'; '.join(g.coverage.issues) or 'no problem noted'}", (g.citation,))
        for g in scope.games
    ]
    out += [
        Statement(f"disputed: {d.side} losing a stock ({d.stocks_before} -> {d.stocks_after}); {d.why}", (d.citation,))
        for g in scope.games
        for d in g.disputed
    ]
    notes = []
    if s.losses_outside_games:
        notes.append(f"{s.losses_outside_games} stock loss(es) lie outside every game and are not used.")
    if s.ledge is None:
        notes.append("There are no ledge rows for this set.")
    elif s.ledge_outside_games:
        notes.append(f"{s.ledge_outside_games} ledge departure(s) lie outside every counted game and are not used.")
    for g in scope.games:
        if g.stage_control:
            z = g.stage_control.zones
            text = f"game {g.game_index}: place on the stage known for {100 * z['left'].coverage:.0f}% of the time for left"
            out.append(Statement(f"{text} and {100 * z['right'].coverage:.0f}% for right", (g.citation,)))
    return out, notes


def _say_neutral(s: SetCoachingSummary, scope: _Scope) -> tuple[list[Statement], list[str]]:
    return answer_neutral(scope.games, side=scope.side, last=scope.last, cfg=s.config.neutral)


_SAY: dict[str, Callable[[SetCoachingSummary, _Scope], tuple[list[Statement], list[str]]]] = {
    "stock_losses": _say_losses,
    "early_kos": _say_early,
    "biggest_runs": _say_runs,
    "neutral": _say_neutral,
    "won_vs_lost": _say_adaptation,
    "ledge_departures": _say_ledge,
    "stock_lead": _say_lead,
    "coverage": _say_coverage,
}

# Tried in this order: the first match wins, so the specific topics come first.
_TOPICS = tuple(
    (intent, re.compile(pattern))
    for intent, pattern in (
        ("ledge_departures", r"\bledges?\b|\bgetups?\b|\bget-ups?\b"),
        ("coverage", r"\b(coverage|missing|gaps?|unknowns?|reliable|data quality|disputed|trust)\b"),
        (
            "won_vs_lost",
            r"\bw[io]ns?\b.*\b(lost|loss|losses|lose|losing)\b|\b(lost|losses|lose|losing)\b.*\bw(on|ins?|inning)\b"
            r"|\b(chang\w*|adapt\w*|differ\w*|compar\w*)\b",
        ),
        ("neutral", r"\b(neutral\w*|openings?|punish\w*|convers\w*|convert\w*|trades?)\b"),
        ("stock_lead", r"\b(leads?|leading|ahead|behind|comebacks?|who won|winner)\b"),
        ("biggest_runs", r"\b(runs?|combos?|combo'?d|strings?|unanswered|disadvantage|advantage|most damage|biggest|largest)\b"),
        ("early_kos", r"\b(early|earliest|too soon|low percent\w*|sds?|self[- ]destructs?|gimp\w*)\b"),
        ("stock_losses", r"\b(stocks?|kos?|ko'?d|die[ds]?|dying|deaths?|kill\w*|surviv\w*|lose|lost|losing)\b"),
    )
)
_NUMBERS = {w: n for n, w in enumerate("one two three four five six seven eight nine ten".split(), 1)}
_NUMBER = r"(\d{1,2}|" + "|".join(_NUMBERS) + r")\b"
# "left" is also a verb and "right" also means "just" or "correct".
_LEFT = re.compile(r"(?<!\bi )(?<!\bwe )(?<!\bthey )(?<!\bwho )(?<!\byou )(?<!\bare )(?<!\bstocks )(?<!\bstock )\bleft\b(?! (?:the |a )?ledges?\b)")
_RIGHT = re.compile(r"(?<!\bam i )(?<!\bthat )\bright\b(?! (?:before|after|now|away|when|as|at|ledges?)\b)")
_OPTION_WORDS = (
    ("getup_attack", r"\bget-?up attacks?\b|\bledge attacks?\b"),
    ("drop_double_jump", r"\bdrop[- ]?(?:down )?double[- ]?jump\w*\b|\bledge[- ]?drop (?:double[- ]?jump|dj)\b"),
    ("roll", r"\broll\w*\b"),
    ("jump", r"\bjump\w*\b"),
    ("drop_aerial_or_regrab", r"\bdrop\w*\b|\bregrab\w*\b"),
    ("normal_getup", r"\b(?:normal|neutral|regular) get-?ups?\b"),
)


def _numbers(text: str) -> list[int]:
    return [int(w) if w.isdigit() else _NUMBERS[w] for w in re.findall(_NUMBER, text)]


def answer_question(summary: SetCoachingSummary, question: str) -> Answer:
    """Answer from the summary alone, by fixed rules. The same question gives the same answer.

    `question` is one of `INTENTS` or `STAGE_INTENTS`, or plain English about one of them. It may name a side,
    games ("game 2", "games 1 and 3") and a number of events ("the last three"). Anything
    else is not guessed at: `answered` is false and `notes` say why.
    """
    text = " ".join(question.lower().replace("’", "'").split())
    key = text.replace(" ", "_").replace("-", "_").strip("?._")
    tracked = summary.stage_control.available
    place = stage_topic(text)
    notes: list[str] = []
    if key in INTENTS or key in STAGE_INTENTS:
        intent: str | None = key
    else:
        intent = next((name for name, p in _TOPICS if p.search(text)), None)
        if place and intent != "neutral" and (tracked or intent is None):
            intent = place
        elif place and intent != "neutral":
            notes.append("This set has no fighter tracking, so nothing here says where on the stage it happened.")
    if intent is None:
        topics = ", ".join([*INTENTS, *(STAGE_INTENTS if tracked else ())])
        return Answer(question, None, False, [], [f"No verified rows cover this. Topics: {topics}."])
    plain = key != intent

    games = summary.counted
    named = re.search(rf"\b(?:games? ?|g){_NUMBER}(?:(?:,| and|, and| or| vs\.?) {_NUMBER})*", text) if plain else None
    if named and intent != "won_vs_lost":
        numbers = _numbers(re.sub(r"^g(?=\d)", "", named[0]))
        everything = {g.game_index: g for g in summary.games}
        absent = [n for n in numbers if n not in everything]
        if absent:
            return Answer(question, intent, False, [], [f"There is no game {absent[0]} in this set."])
        games = [everything[n] for n in sorted(set(numbers))]
    elif named:
        notes.append("This always compares all games with a known winner.")
    if not games:
        return Answer(question, intent, False, [], ["This set has no game to report on."])

    sides: list[Side] = []
    if plain:
        sides = [s for s, p in (("left", _LEFT), ("right", _RIGHT)) if p.search(text)]  # type: ignore[misc]
    side: Side | None = sides[0] if len(sides) == 1 else None
    attacker: Side | None = None
    other: dict[Side, Side] = {"left": "right", "right": "left"}
    if side and intent == "biggest_runs":
        if re.search(r"\b(deal\w*|dealt|land\w*|did|by|advantage|attack\w*)\b", text) and not re.search(
            r"\b(take\w*|took|taken|against|suffer\w*|disadvantage|received?|combo'?d|get|got)\b", text
        ):
            side, attacker = None, side
        notes.append(f"Read as damage {'by ' + attacker if attacker else 'to ' + str(side)}.")
    elif side and intent in STAGE_INTENTS:
        side = pressured_side(intent, side, text)
        if intent != "stage_control":
            notes.append(f"Read as about {side} being under pressure or losing the stock.")
    elif side and intent in ("stock_losses", "early_kos"):
        verb, noun = r"\b(get|got|take|took|taken|score\w*|land\w*|secure\w*)\b", r"\b(kos?|kills?|stocks?)\b"
        takes = rf"{verb}.*{noun}|{noun}.*{verb}"
        loses = r"\b(lose|lost|loses|losing|die[ds]?|dying|deaths?|ko'd|koed|killed)\b"
        if re.search(takes, text) and not re.search(loses, text):
            side = other[side]
        notes.append(f"Read as stocks lost by {side}.")
    if plain and side is None and attacker is None and re.search(r"\b(i|me|my|we|our)\b", text):
        notes.append("The rows do not say which side you are, so this covers both. Name left or right to narrow it.")
    if plain and re.search(r"\b(why|should|could|intend\w*|mean to|trying|press\w*|input\w*|buttons?)\b", text):
        notes.append("The rows show what happened. They do not show causes, inputs, intentions or better choices.")
    last = re.search(rf"\blast {_NUMBER}", text) if plain else None
    count = _numbers(last[1])[0] if last else 1 if plain and re.search(r"\blast time\b", text) else None
    options = [name for name, p in _OPTION_WORDS if re.search(p, text)] if plain and intent == "ledge_departures" else []

    if intent in STAGE_INTENTS:
        statements, more = answer_stage(intent, StageScope(side, games, count), summary.config.stage)
    else:
        statements, more = _SAY[intent](summary, _Scope(side, attacker, games, count, options))
    return Answer(question, intent, bool(statements), statements, notes + more)
