"""Neutral openings and punish-game conversion analytics over verified VOD rows.

Operates per game using confirmed damage jumps, accepted stock losses, and optional M3
stage-relative fighter positions. Strictly causal and video-only: no video is opened and
no telemetry is used.

Definitions:
  - Discrete hit: a usable damage increase of at least `min_hit_damage` (default 2.0%),
    ignoring 1% rounding jitter, healing drops, and post-KO resets.
  - Neutral opening: a hit after a clean neutral reset — at least `reset_s` (2.0 s) since
    the previous hit by either side, or the start of a game / respawn after a stock loss.
    If both sides land a hit within `trade_s` (0.25 s) on the opening exchange, it is
    classified honestly as a `trade` rather than assigned to either side.
  - Punish sequence: continues while the same opening winner lands hits with inter-hit
    gaps `<= extend_s` (3.0 s) without an opponent counter-hit or stock loss. If the
    victim loses a stock within `extend_s` (3.0 s) of the last hit (with no counter-hit
    or attacker stock loss first), `converted_to_ko` is True.
  - Honest coverage gating: if either side's damage coverage in a game is missing or
    below `min_damage_coverage` (50%), an explicit low-coverage note is emitted and
    neutral win share is abstained (`None`).
"""

from __future__ import annotations

import bisect
import statistics
from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Iterable, Literal, Mapping, NamedTuple, Sequence

from smash_vl.coach.evidence import SIDES, Citation, Side, Statement, cite, clock
from smash_vl.coach.stage_control import (
    EPS,
    OTHER,
    GameStageControl,
    Place,
    Rise,
    StageControlConfig,
    StageTrack,
    zone_of,
)
from smash_vl.game_clock import GameClockIndex

if TYPE_CHECKING:
    from smash_vl.coach.analytics import GameCoachingSummary

NEUTRAL_VERSION = "neutral-v1"
NeutralWinner = Literal["left", "right", "trade"]
NeutralZone = Literal["center_stage", "corner", "offstage", "unknown"]
NEUTRAL_ZONES: tuple[NeutralZone, ...] = ("center_stage", "corner", "offstage", "unknown")

_ZONE_MAP: dict[str, NeutralZone] = {
    "center_stage": "center_stage",
    "mid_corner": "corner",
    "offstage": "offstage",
}
_ZONE_LABELS: dict[NeutralZone, str] = {
    "center_stage": "center stage",
    "corner": "the corner",
    "offstage": "offstage",
    "unknown": "unknown",
}


@dataclass(frozen=True, slots=True)
class NeutralConfig:
    """Times in seconds, damage in percentage points."""

    min_hit_damage: float = 2.0  # ignore 1% rounding jitter
    reset_s: float = 2.0  # hit-free gap needed for a clean neutral reset
    trade_s: float = 0.25  # simultaneous opening hits within this window -> trade
    extend_s: float = 3.0  # max gap between punish hits, and from last hit to KO
    pad_s: float = 2.0  # clip padding around each opening/punish
    zone_lookback_s: float = 0.75  # window before start_t for M3 position lookup
    min_damage_coverage: float = 0.50  # below this, abstain from neutral win-share verdict


@dataclass(slots=True)
class NeutralOpening:
    """One neutral opening (or simultaneous trade) and its immediate punish sequence."""

    game_index: int
    winner: NeutralWinner
    start_t: float
    end_t: float
    game_clock: str | None
    damage_dealt: int
    hits: int
    converted_to_ko: bool
    zone: NeutralZone
    citation: Citation
    ko_t: float | None = None
    ko_game_clock: str | None = None
    ko_citation: Citation | None = None


@dataclass(slots=True)
class NeutralSideProfile:
    """Aggregated neutral opening and punish conversion metrics for one HUD side."""

    side: Side
    openings_won: int
    neutral_win_share: float | None
    trades: int
    total_damage: int
    mean_damage_per_opening: float | None
    median_damage_per_opening: float | None
    ko_conversions: int
    ko_conversion_rate: float | None
    by_zone: dict[str, int]


@dataclass(slots=True)
class GameNeutralSummary:
    """Neutral opening and punish summary for one game."""

    game_index: int
    damage_coverage: dict[str, float | None]
    coverage_ok: bool
    zone_tracking_available: bool
    sides: dict[str, NeutralSideProfile]
    trades: int
    total_openings: int
    openings: list[NeutralOpening]
    notes: list[str]


@dataclass(slots=True)
class SetNeutralSummary:
    """Neutral opening and punish summary across all counted games in a set."""

    games_counted: int = 0
    games_with_coverage: int = 0
    coverage_ok: bool = False
    zone_tracking_available: bool = False
    sides: dict[str, NeutralSideProfile] = field(default_factory=dict)
    trades: int = 0
    total_openings: int = 0
    openings: list[NeutralOpening] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    version: str = NEUTRAL_VERSION


# ---------------------------------------------------------------------------- internals


class _DiscreteHit(NamedTuple):
    attacker: Side
    victim: Side
    before_t: float
    t: float
    amount: int


class _ActivePunish:
    __slots__ = ("winner", "victim", "hits", "zone")

    def __init__(self, winner: Side, victim: Side, first: _DiscreteHit, zone: NeutralZone) -> None:
        self.winner = winner
        self.victim = victim
        self.hits: list[_DiscreteHit] = [first]
        self.zone = zone

    @property
    def first(self) -> _DiscreteHit:
        return self.hits[0]

    @property
    def last(self) -> _DiscreteHit:
        return self.hits[-1]


def _coverage_ok(cov: Mapping[str, float | None], min_cov: float) -> bool:
    return all(cov.get(s) is not None and float(cov[s]) >= min_cov - EPS for s in SIDES)


def _fmt_cov(val: float | None) -> str:
    return "n/a" if val is None else f"{100 * val:.0f}%"


def _latest_place(
    track: StageTrack,
    side: Side,
    t: float,
    lookback_s: float,
    losses: Sequence[float],
    stage_cfg: StageControlConfig,
) -> Place | None:
    idx = bisect.bisect_right(track.times, t + EPS) - 1
    floor = t - lookback_s - EPS
    while idx >= 0 and track.times[idx] >= floor:
        ft = track.times[idx]
        if track.stage_ok[idx]:
            place = track.places[side][idx]
            if place is not None and not any(k < ft < k + stage_cfg.respawn_s for k in losses):
                return place
        idx -= 1
    return None


def _lookup_zone(
    track: StageTrack | None,
    stage_control: GameStageControl | None,
    stage_cfg: StageControlConfig,
    losses: Mapping[Side, Sequence[float]],
    winner: NeutralWinner,
    start_t: float,
    lookback_s: float,
) -> NeutralZone:
    if track is None or stage_control is None:
        return "unknown"
    enough = {s: stage_control.zones[s].enough for s in SIDES}
    if winner in SIDES:
        side: Side = winner  # type: ignore[assignment]
        victim = OTHER[side]
        if enough[side]:
            p = _latest_place(track, side, start_t, lookback_s, losses[side], stage_cfg)
            if p is not None:
                return _ZONE_MAP[zone_of(p, stage_cfg)]
        if enough[victim]:
            p = _latest_place(track, victim, start_t, lookback_s, losses[victim], stage_cfg)
            if p is not None:
                return _ZONE_MAP[zone_of(p, stage_cfg)]
        return "unknown"

    # Simultaneous trade: use midpoint if both tracked, else whichever side is tracked.
    found: list[Place] = []
    for side in SIDES:
        if enough[side]:
            p = _latest_place(track, side, start_t, lookback_s, losses[side], stage_cfg)
            if p is not None:
                found.append(p)
    if not found:
        return "unknown"
    if len(found) == 2:
        mid = Place(0.5 * (found[0].x + found[1].x), 0.5 * (found[0].y + found[1].y))
        return _ZONE_MAP[zone_of(mid, stage_cfg)]
    return _ZONE_MAP[zone_of(found[0], stage_cfg)]


def _side_profile(
    side: Side,
    openings: Sequence[NeutralOpening],
    total_non_trade: int,
    trades: int,
    allow_share: bool,
) -> NeutralSideProfile:
    mine = [o for o in openings if o.winner == side]
    won = len(mine)
    damages = [o.damage_dealt for o in mine]
    kos = sum(o.converted_to_ko for o in mine)
    zones = Counter(o.zone for o in mine)
    return NeutralSideProfile(
        side=side,
        openings_won=won,
        neutral_win_share=round(won / total_non_trade, 4) if allow_share and total_non_trade > 0 else None,
        trades=trades,
        total_damage=sum(damages),
        mean_damage_per_opening=round(statistics.fmean(damages), 1) if damages else None,
        median_damage_per_opening=round(float(statistics.median(damages)), 1) if damages else None,
        ko_conversions=kos,
        ko_conversion_rate=round(kos / won, 4) if won > 0 else None,
        by_zone={z: zones[z] for z in NEUTRAL_ZONES},
    )


def _caveat_note(cfg: NeutralConfig) -> str:
    return (
        f"Neutral openings are detected from damage jumps (>= {cfg.min_hit_damage:g}%) after "
        f">= {cfg.reset_s:g} s without a hit (or after a stock loss), extending while the same side "
        f"lands hits within {cfg.extend_s:g} s; damage rows cannot distinguish self-inflicted damage "
        "or projectiles from direct melee hits."
    )


# ---------------------------------------------------------------------------- per game


def summarize_neutral_game(
    game_index: int,
    *,
    rises: Mapping[Side, Sequence[Rise]],
    losses: Mapping[Side, Sequence[float]],
    damage_coverage: Mapping[str, float | None],
    clocks: GameClockIndex,
    cfg: NeutralConfig,
    untrusted: Mapping[Side, Sequence[tuple[float, float]]] | None = None,
    track: StageTrack | None = None,
    stage_control: GameStageControl | None = None,
    stage_cfg: StageControlConfig | None = None,
    ko_pre_s: float = 4.0,
    ko_post_s: float = 2.0,
) -> GameNeutralSummary:
    """Detect neutral openings, trades, and punish conversions for one game."""
    s_cfg = stage_cfg or StageControlConfig()
    all_losses = sorted(k for s in SIDES for k in losses[s])
    all_untrusted = sorted(
        (a, b) for s in SIDES for a, b in ((untrusted or {}).get(s) or ())
    )

    # Damage on victim side means the opposite side is the attacker.
    hits: list[_DiscreteHit] = []
    for victim in SIDES:
        attacker = OTHER[victim]
        for r in rises[victim]:
            if r.amount >= cfg.min_hit_damage - EPS:
                hits.append(_DiscreteHit(attacker, victim, r.before_t, r.t, int(r.amount)))
    hits.sort(key=lambda h: (h.before_t, h.t, h.attacker))

    openings: list[NeutralOpening] = []
    cur: _ActivePunish | None = None
    last_any_before_t: float | None = None

    def has_loss_between(lo: float, hi: float) -> bool:
        return any(lo - EPS <= k <= hi + EPS for k in all_losses)

    def untrusted_between(lo: float, hi: float) -> list[tuple[float, float]]:
        return [(a, b) for a, b in all_untrusted if a < hi - EPS and b > lo + EPS]

    def close_cur(cap_t: float | None = None) -> None:
        nonlocal cur
        if cur is None:
            return
        last = cur.last
        limit = last.t + cfg.extend_s + EPS
        if cap_t is not None:
            limit = min(limit, cap_t + EPS)
        # Victim stock loss converts the punish unless attacker died first.
        ko_t = next((k for k in sorted(losses[cur.victim]) if last.before_t - EPS <= k <= limit), None)
        if ko_t is not None:
            if any(last.before_t - EPS <= k <= ko_t + EPS for k in losses[cur.winner]):
                ko_t = None
        start_t = round(cur.first.before_t, 3)
        end_t = round(last.t, 3)
        g_clk = clocks.lookup(start_t)
        ko_clk = None if ko_t is None else clocks.lookup(ko_t)
        ko_cit = (
            None
            if ko_t is None
            else cite(game_index, ko_t, ko_t - ko_pre_s, ko_t + ko_post_s, "stock_loss", ko_clk)
        )
        openings.append(
            NeutralOpening(
                game_index=game_index,
                winner=cur.winner,
                start_t=start_t,
                end_t=end_t,
                game_clock=g_clk,
                damage_dealt=sum(x.amount for x in cur.hits),
                hits=len(cur.hits),
                converted_to_ko=ko_t is not None,
                zone=cur.zone,
                citation=cite(game_index, start_t, start_t - cfg.pad_s, end_t + cfg.pad_s, "neutral_opening", g_clk),
                ko_t=None if ko_t is None else round(ko_t, 3),
                ko_game_clock=ko_clk,
                ko_citation=ko_cit,
            )
        )
        cur = None

    def trade_cluster_end(start_idx: int) -> int:
        """Index past all hits within `trade_s` of hits[start_idx] (without crossing a stock loss)."""
        base_t = hits[start_idx].before_t
        j = start_idx + 1
        while j < len(hits) and hits[j].before_t - base_t <= cfg.trade_s + EPS:
            if has_loss_between(base_t, hits[j].before_t):
                break
            j += 1
        return j

    i = 0
    while i < len(hits):
        h = hits[i]
        # 1. Close any active punish if its window expired, a stock loss happened, or an untrusted gap occurred.
        if cur is not None:
            gap = h.before_t - cur.last.before_t
            loss_between = has_loss_between(cur.last.before_t, h.before_t)
            bad_gaps = untrusted_between(cur.last.before_t, h.before_t)
            if gap > cfg.extend_s + EPS or loss_between or bad_gaps:
                cap = bad_gaps[0][0] if (bad_gaps and not loss_between) else None
                close_cur(cap_t=cap)
                if loss_between:
                    last_any_before_t = None
                elif bad_gaps:
                    last_any_before_t = max(last_any_before_t or bad_gaps[-1][1], bad_gaps[-1][1])

        # 2. If a punish is still active, either extend it cleanly or close it on counter-hit / trade.
        if cur is not None:
            cluster_end = trade_cluster_end(i)
            cluster = hits[i:cluster_end]
            has_opponent = any(x.attacker != cur.winner for x in cluster)
            if h.attacker == cur.winner and not has_opponent:
                cur.hits.append(h)
                last_any_before_t = h.before_t
                i += 1
                continue
            # Opponent landed a counter-hit (alone or simultaneously): cap KO check before counter-hit.
            close_cur(cap_t=h.before_t - EPS)

        # 3. Non-punish state: check respawn reset and untrusted intervals since last hit.
        if last_any_before_t is not None and has_loss_between(last_any_before_t, h.before_t):
            last_any_before_t = None
        if last_any_before_t is not None:
            bad_gaps = untrusted_between(last_any_before_t, h.before_t)
            if bad_gaps:
                last_any_before_t = max(last_any_before_t, bad_gaps[-1][1])
                if has_loss_between(last_any_before_t, h.before_t):
                    last_any_before_t = None
        else:
            # Even before the first usable hit, a recent untrusted interval right before `h` prevents a clean reset
            # unless a stock loss intervened.
            recent_bad = [b for a, b in all_untrusted if a < h.before_t - EPS and b <= h.before_t + EPS]
            if recent_bad:
                latest_b = max(recent_bad)
                if not has_loss_between(latest_b, h.before_t) and h.before_t - latest_b < cfg.reset_s - EPS:
                    last_any_before_t = latest_b

        is_clean = last_any_before_t is None or (h.before_t - last_any_before_t >= cfg.reset_s - EPS)
        cluster_end = trade_cluster_end(i)
        cluster = hits[i:cluster_end]
        attackers = {x.attacker for x in cluster}

        if is_clean:
            if len(attackers) > 1:
                # Honest simultaneous trade on a neutral opening.
                start_t = round(min(x.before_t for x in cluster), 3)
                end_t = round(max(x.t for x in cluster), 3)
                g_clk = clocks.lookup(start_t)
                zone = _lookup_zone(track, stage_control, s_cfg, losses, "trade", start_t, cfg.zone_lookback_s)
                openings.append(
                    NeutralOpening(
                        game_index=game_index,
                        winner="trade",
                        start_t=start_t,
                        end_t=end_t,
                        game_clock=g_clk,
                        damage_dealt=sum(x.amount for x in cluster),
                        hits=len(cluster),
                        converted_to_ko=False,
                        zone=zone,
                        citation=cite(
                            game_index, start_t, start_t - cfg.pad_s, end_t + cfg.pad_s, "neutral_opening", g_clk
                        ),
                    )
                )
                last_any_before_t = max(x.before_t for x in cluster)
                i = cluster_end
            else:
                zone = _lookup_zone(track, stage_control, s_cfg, losses, h.attacker, h.before_t, cfg.zone_lookback_s)
                cur = _ActivePunish(h.attacker, h.victim, h, zone)
                last_any_before_t = h.before_t
                i += 1
        else:
            # Scramble / counter-hit during cooldown: updates last hit time without creating an opening.
            if len(attackers) > 1:
                last_any_before_t = max(x.before_t for x in cluster)
                i = cluster_end
            else:
                last_any_before_t = h.before_t
                i += 1

    if cur is not None:
        close_cur()

    cov_ok = _coverage_ok(damage_coverage, cfg.min_damage_coverage)
    trades = sum(o.winner == "trade" for o in openings)
    non_trade = len(openings) - trades
    zone_avail = bool(stage_control is not None and any(z.enough for z in stage_control.zones.values()))

    notes: list[str] = []
    if not cov_ok:
        notes.append(
            f"Low damage coverage in game {game_index} "
            f"(left {_fmt_cov(damage_coverage.get('left'))}, right {_fmt_cov(damage_coverage.get('right'))}; "
            f"minimum {100 * cfg.min_damage_coverage:.0f}%): abstaining from neutral win-share verdict."
        )

    return GameNeutralSummary(
        game_index=game_index,
        damage_coverage={s: damage_coverage.get(s) for s in SIDES},
        coverage_ok=cov_ok,
        zone_tracking_available=zone_avail,
        sides={s: _side_profile(s, openings, non_trade, trades, cov_ok) for s in SIDES},
        trades=trades,
        total_openings=non_trade,
        openings=openings,
        notes=notes,
    )


# ---------------------------------------------------------------------------- whole set


def empty_set_neutral() -> SetNeutralSummary:
    return SetNeutralSummary(
        games_counted=0,
        games_with_coverage=0,
        coverage_ok=False,
        zone_tracking_available=False,
        sides={s: _side_profile(s, [], 0, 0, False) for s in SIDES},
        trades=0,
        total_openings=0,
        openings=[],
        notes=[],
    )


def combine_neutral(games: Sequence[GameNeutralSummary], cfg: NeutralConfig) -> SetNeutralSummary:
    """Aggregate counted games; only games meeting damage coverage contribute to set totals."""
    used = [g for g in games if g.coverage_ok]
    openings = [o for g in used for o in g.openings]
    trades = sum(o.winner == "trade" for o in openings)
    non_trade = len(openings) - trades
    cov_ok = bool(used)
    zone_avail = any(g.zone_tracking_available for g in used)
    notes: list[str] = []
    for g in games:
        if not g.coverage_ok:
            notes.extend(g.notes)
    return SetNeutralSummary(
        games_counted=len(games),
        games_with_coverage=len(used),
        coverage_ok=cov_ok,
        zone_tracking_available=zone_avail,
        sides={s: _side_profile(s, openings, non_trade, trades, cov_ok) for s in SIDES},
        trades=trades,
        total_openings=non_trade,
        openings=openings,
        notes=notes,
    )


# ---------------------------------------------------------------------------- sentences & Q&A


def describe_opening(o: NeutralOpening) -> str:
    zone = "" if o.zone == "unknown" else f" at {_ZONE_LABELS[o.zone]}"
    hit_word = "hit" if o.hits == 1 else "hits"
    if o.winner == "trade":
        return f"simultaneous trade{zone} ({o.damage_dealt}% exchanged across {o.hits} {hit_word})"
    dur = max(0.0, o.end_t - o.start_t)
    text = f"{o.winner} won neutral{zone} for +{o.damage_dealt}% ({o.hits} {hit_word} in {dur:.1f} s)"
    if o.converted_to_ko and o.ko_t is not None:
        text += f", converting to a stock at {o.ko_game_clock or clock(o.ko_t)}"
    return text


def cite_opening(o: NeutralOpening) -> tuple[Citation, ...]:
    return (o.citation, o.ko_citation) if o.ko_citation is not None else (o.citation,)


def top_punishes(openings: Iterable[NeutralOpening]) -> list[NeutralOpening]:
    """Solo openings ranked by damage dealt (highest first), then KO conversion, then time."""
    solo = [o for o in openings if o.winner in SIDES]
    return sorted(solo, key=lambda o: (-o.damage_dealt, not o.converted_to_ko, o.game_index, o.start_t))


def _format_side_headline(p: NeutralSideProfile, total: int, *, include_total: bool) -> str:
    share = "" if p.neutral_win_share is None else f" ({100 * p.neutral_win_share:.0f}%)"
    of_total = f" of {total}" if include_total else ""
    avg = "" if p.mean_damage_per_opening is None else f", averaging {p.mean_damage_per_opening:.1f}% per opening"
    kos = ""
    if p.ko_conversions > 0:
        kos = f" ({p.ko_conversions} stock{'s' if p.ko_conversions != 1 else ''})"
    return f"{p.side} won {p.openings_won}{of_total} neutral openings{share}{avg}{kos}"


def answer_neutral(
    games: Sequence[GameCoachingSummary],
    *,
    side: Side | None = None,
    last: int | None = None,
    cfg: NeutralConfig,
    max_highlights: int = 3,
) -> tuple[list[Statement], list[str]]:
    """Build cited coaching statements and honest notes for neutral openings & punish game."""
    valid = [g for g in games if g.neutral is not None]
    if not valid:
        return [], ["No neutral opening data is available for this selection."]

    used = [g for g in valid if g.neutral is not None and g.neutral.coverage_ok]
    notes: list[str] = []
    for g in valid:
        if g.neutral is not None and not g.neutral.coverage_ok:
            notes.extend(g.neutral.notes)

    if not used:
        notes.append(_caveat_note(cfg))
        return [], notes

    merged = combine_neutral([g.neutral for g in used if g.neutral is not None], cfg)
    game_cites = tuple(g.citation for g in used)
    out: list[Statement] = []

    if merged.total_openings == 0 and merged.trades == 0:
        out.append(Statement("no neutral openings were recorded", game_cites))
        notes.append(_caveat_note(cfg))
        return out, notes

    if merged.total_openings == 0 and merged.trades > 0:
        trade_word = "trade" if merged.trades == 1 else "trades"
        out.append(
            Statement(
                f"no solo neutral openings were recorded ({merged.trades} simultaneous {trade_word})",
                game_cites,
            )
        )
    elif side is not None:
        p = merged.sides[side]
        text = _format_side_headline(p, merged.total_openings, include_total=True)
        if p.ko_conversion_rate is not None and p.openings_won > 0:
            text += f"; stock-conversion rate {100 * p.ko_conversion_rate:.0f}% ({p.ko_conversions} of {p.openings_won})"
        out.append(Statement(text, game_cites))
    else:
        ordered = sorted(
            (merged.sides["left"], merged.sides["right"]),
            key=lambda p: (-p.openings_won, 0 if p.side == "left" else 1),
        )
        lead, trail = ordered[0], ordered[1]
        headline = (
            f"{_format_side_headline(lead, merged.total_openings, include_total=True)}; "
            f"{_format_side_headline(trail, merged.total_openings, include_total=False)}"
        )
        if merged.trades > 0:
            headline += f"; {merged.trades} simultaneous trade{'s' if merged.trades != 1 else ''}"
        out.append(Statement(headline, game_cites))

    # Stage-zone attribution breakdown when M3 tracking met coverage.
    sides_to_show: tuple[Side, ...] = (side,) if side is not None else SIDES
    if merged.zone_tracking_available:
        for s in sides_to_show:
            p = merged.sides[s]
            known_z = sum(p.by_zone[z] for z in ("center_stage", "corner", "offstage"))
            if known_z > 0:
                parts = [
                    f"{p.by_zone[z]} {'center stage' if z == 'center_stage' else z}"
                    for z in ("center_stage", "corner", "offstage")
                    if p.by_zone[z] > 0
                ]
                tail = f"; {p.by_zone['unknown']} unknown" if p.by_zone["unknown"] > 0 else ""
                out.append(Statement(f"{s} neutral openings by stage zone: {', '.join(parts)}{tail}", game_cites))

    # Top punish highlights (or last N openings when asked).
    pool = [o for o in merged.openings if side is None or o.winner == side]
    if last is not None:
        shown = pool[-last:]
    else:
        shown = top_punishes(pool)[:max_highlights]
    for o in shown:
        out.append(Statement(describe_opening(o), cite_opening(o)))

    if merged.trades > 0:
        notes.append(
            f"Simultaneous exchanges within {cfg.trade_s:g} s are counted as trades rather than assigned to either side."
        )
    notes.append(_caveat_note(cfg))
    return out, notes
