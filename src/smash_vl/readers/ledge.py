"""Causal ledge departures: what a fighter visibly did after a hang, and what came of it.

Observations in, `LedgeDepartureEvent`s out. The option names describe a visible path, never
a button press or an intention: `roll` means "moved far along the deck at deck level". All
distances are in stage widths relative to the ledge corner, so camera zoom cancels.

An event is decided only after its 2 s outcome window, and later still while a hit or stock
loss inside that window may yet be reported. When the path cannot be seen, the option is
`unknown`; when the footage or both damage readouts end first, the outcome is
`interrupted_clip`. This module never imports ground-truth telemetry.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, Iterator, Literal, get_args

from smash_vl.schema import Observation, StockLossEvent

MODEL_VERSION = "ledge-departure-v3"
Side = Literal["left", "right"]
SIDES: tuple[Side, Side] = ("left", "right")
LedgeOption = Literal[
    "normal_getup",
    "roll",
    "jump",
    "drop_double_jump",
    "getup_attack",
    "drop_aerial_or_regrab",
    "hit_on_ledge",
    "unknown",
]
LedgeOutcome = Literal["hit_taken", "hit_dealt", "escaped_no_hit", "ko", "interrupted_clip"]
OPTIONS: tuple[str, ...] = get_args(LedgeOption)
OUTCOMES: tuple[str, ...] = get_args(LedgeOutcome)


@dataclass(slots=True)
class LedgeDepartureEvent:
    """One visible departure from a ledge hang, with its two-second outcome."""

    t_grab: float
    t_depart: float
    decided_t: float
    screen_side: Side
    ledge_side: Side
    hang_duration_s: float
    observed_option: LedgeOption
    outcome_2s: LedgeOutcome
    damage_taken_2s: float | None
    damage_dealt_2s: float | None
    confidence: float
    model_version: str
    source_id: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LedgeDepartureEvent:
        def number(name: str) -> float | None:
            return None if data.get(name) is None else float(data[name])

        if data["observed_option"] not in OPTIONS or data["outcome_2s"] not in OUTCOMES:
            raise ValueError(f"unknown option or outcome: {data['observed_option']!r}, {data['outcome_2s']!r}")
        return cls(
            t_grab=float(data["t_grab"]),
            t_depart=float(data["t_depart"]),
            decided_t=float(data["decided_t"]),
            screen_side=data["screen_side"],
            ledge_side=data["ledge_side"],
            hang_duration_s=float(data["hang_duration_s"]),
            observed_option=data["observed_option"],
            outcome_2s=data["outcome_2s"],
            damage_taken_2s=number("damage_taken_2s"),
            damage_dealt_2s=number("damage_dealt_2s"),
            confidence=float(data["confidence"]),
            model_version=str(data["model_version"]),
            source_id=data.get("source_id"),
            meta=dict(data.get("meta") or {}),
        )


@dataclass(frozen=True, slots=True)
class LedgeThresholds:
    """Distances in stage widths, times in seconds.

    The hang zone and `brief_s` were set on DEV matches with telemetry, and checked on one broadcast
    clip. The arc rule comes from the jump after one real hang. The other option distances are first
    guesses, checked on synthetic paths only (docs/M3-TRACKING-DESIGN.md).
    """

    # Hang: the marker rests just outside the corner, about level with the deck.
    hang_out: tuple[float, float] = (-0.035, 0.06)
    hang_y: tuple[float, float] = (-0.06, 0.12)  # the tag of a fighter who stands at the corner is higher
    hang_speed: float = 0.35
    min_hang_s: float = 0.1
    brief_s: float = 0.17  # seen to arrive and to leave again within this: it only passed the ledge
    leave: float = 0.02  # how far beyond the zone counts as gone
    still: float = 0.02  # distance from the resting place that is noise
    moved: float = 0.045  # distance from the resting place that is a departure
    wobble_s: float = 0.1  # back at rest this soon after a departure: the same hang
    hang_gap_s: float = 0.6  # marker lost for longer: the departure itself was not seen
    lost_hang_s: float = 1.0  # lost no longer than this, then found hanging again: the same hang
    regrab_drop: float = 0.1  # less far down than this, and still at the ledge: it never let go
    # A hang is one fixed pose. A "hang" this much lower, this shortly before one, was the way up to it.
    approach_s: float = 1.0
    approach_low: float = 0.08
    unseen_ledge_s: float = 0.35  # a ledge out of view for longer is not known well enough to hang from
    # Option, from the path during `option_s` after the departure.
    option_s: float = 0.7
    min_seen: float = 0.6
    max_gap_s: float = 0.2
    min_confidence: float = 0.35
    drop: float = 0.05
    outward: float = 0.09
    jump_rise: float = 0.19
    arc_rise: float = 0.11  # a lower rise is a jump only if the marker then comes down again:
    arc_fall: float = 0.05  # standing up also lifts it, by the height of the fighter
    roll_in: float = 0.14
    getup_in: float = 0.015
    # Stood on the deck: stayed within `stand_move` for `stand_s`. A rise later than `getup_s` is
    # then a jump from the stage, not from the ledge.
    stand_s: float = 0.15
    stand_move: float = 0.04
    getup_s: float = 0.35
    attack_s: float = 0.45
    ledge_hit_s: float = 0.15
    min_ledge_hit: float = 4.0  # less damage than this needs a launch to count as hit off the ledge
    launch_speed: float = 1.6
    # Outcome.
    window_s: float = 2.0
    min_hit: float = 0.05
    chip: float = 2.0  # a tick this small does not decide the outcome
    real_hit: float = 5.0  # if a hit this large follows
    damage_wait_s: float = 0.6
    ko_wait_s: float = 4.5
    stream_gap_s: float = 0.75


@dataclass(slots=True)
class _Sample:
    t: float
    out: float  # stage widths beyond the corner; negative is over the stage
    y: float  # stage widths below the deck; negative is above
    confidence: float
    ledge: Side
    sure: bool = True  # this ledge was in view, or a moment ago


@dataclass(slots=True)
class _Hit:
    """A rise of one damage readout, first shown at `t`, not yet shown at `since`."""

    side: Side
    t: float
    since: float
    amount: float


@dataclass(slots=True)
class _Damage:
    value: float | None = None
    t: float | None = None
    blank_since: float | None = None


@dataclass(slots=True)
class _Hang:
    first: float
    last: float
    ledge: Side
    samples: list[_Sample]
    arrived: bool = False  # seen just before it: the hang is not longer than what was seen of it


@dataclass(slots=True)
class _Episode:
    """A departure whose outcome window is still open."""

    side: Side
    ledge: Side
    t_grab: float
    t_depart: float
    level: float
    seen_leaving: bool
    passing: bool  # too brief for a hang: no event, unless a wobble turns out to have cut it short
    source_id: str | None
    path: list[_Sample] = field(default_factory=list)
    pictures: int = 0
    regrab_t: float | None = None


def _other(side: Side) -> Side:
    return "right" if side == "left" else "left"


class LedgeDepartureDetector:
    """Feed rows in the order they became known; `push` returns the events they decide.

    Uses `fighter_pos`, `stage_ledges` and `damage_pct` observations and `StockLossEvent`s.
    `merge_ledge_streams` puts separate streams into the right order. Call `flush` at the end.
    """

    def __init__(self, thresholds: LedgeThresholds | None = None, *, model_version: str = MODEL_VERSION):
        self.k = thresholds or LedgeThresholds()
        self.model_version = model_version
        self.clock: float | None = None
        self._stage_ok = True
        self._stage_t: float | None = None
        self._in_view: dict[str, bool] = {}  # per ledge: may a hang be told from it?
        self._hangs: dict[Side, _Hang | None] = {side: None for side in SIDES}
        self._episodes: list[_Episode] = []
        self._damage: dict[Side, _Damage] = {side: _Damage() for side in SIDES}
        self._hits: list[_Hit] = []
        self._losses: list[StockLossEvent] = []
        self._resets: list[tuple[Side, float]] = []  # (side, start of the blank before a lower number)
        self._pictures: dict[Side, int | None] = {side: None for side in SIDES}
        self._seen_t: dict[Side, float] = dict.fromkeys(SIDES, -math.inf)  # last place relative to the stage

    # ---- streaming interface

    def push(self, row: Observation | StockLossEvent) -> list[LedgeDepartureEvent]:
        now = known_at(row)
        if self.clock is not None and now < self.clock:
            raise ValueError(
                f"rows must come in the order they were known (got {now} after {self.clock}); use merge_ledge_streams"
            )
        events: list[LedgeDepartureEvent] = []
        if self.clock is not None and now - self.clock > self.k.stream_gap_s:
            events += self._cut(now)
        self.clock = now
        if isinstance(row, StockLossEvent):
            self._losses.append(row)
        elif row.field == "stage_ledges":
            self._stage_ok, self._stage_t = row.value is not None, row.t
            lately = float(row.meta.get("extrapolated_s") or 0.0) <= self.k.unseen_ledge_s
            visible = (row.value or {}).get("visible") or {}
            self._in_view = {side: seen or lately for side, seen in visible.items()}
        elif row.field == "fighter_pos" and row.screen_side in SIDES:
            self._on_fighter(row.screen_side, row)
        elif row.field == "damage_pct" and row.screen_side in SIDES:
            self._on_damage(row.screen_side, row)
        return events + self._close_due()

    def flush(self) -> list[LedgeDepartureEvent]:
        """End of the stream. A hang without a departure is no event."""
        return self._cut(self.clock) if self.clock is not None else []

    def process_stream(self, rows: Iterable[Observation | StockLossEvent]) -> Iterator[LedgeDepartureEvent]:
        for row in rows:
            yield from self.push(row)
        yield from self.flush()

    def _cut(self, now: float) -> list[LedgeDepartureEvent]:
        """The footage stops here: open windows cannot be completed."""
        end = self.clock
        events = [self._decide(e, now, interrupted=not self._settled(e, end)) for e in self._episodes if not e.passing]
        self._episodes = []
        self._hangs = {side: None for side in SIDES}
        self._damage = {side: _Damage() for side in SIDES}
        self._hits, self._losses, self._resets = [], [], []
        return events

    # ---- fighters

    def _on_fighter(self, side: Side, row: Observation) -> None:
        if row.meta.get("duplicate_frame"):
            return
        if row.picture_id is not None:
            if row.picture_id == self._pictures[side]:
                return
            self._pictures[side] = row.picture_id
        for e in self._episodes:
            if e.side == side and row.t <= e.t_depart + self.k.option_s:
                e.pictures += 1
        sample = self._sample(row)
        hang = self._hangs[side]
        if hang and row.t - hang.last > self.k.hang_gap_s:
            # It may still hang there unseen. Say only that it was lost while hanging.
            self._hangs[side] = None
            if hang.last - hang.first >= self.k.min_hang_s:
                self._depart(side, hang, hang.last, [], row, seen_leaving=False)
            hang = None
        if sample is None:
            return
        for e in self._episodes:
            if e.side == side:
                e.path.append(sample)
        self._follow_hang(side, hang, sample, row)
        self._seen_t[side] = row.t

    def _sample(self, row: Observation) -> _Sample | None:
        v = row.value
        if v is None or not self._stage_ok or v.get("stage_rel_x") is None or v.get("stage_rel_y") is None:
            return None
        rel_x, rel_y = float(v["stage_rel_x"]), float(v["stage_rel_y"])
        confidence = 1.0 if row.confidence is None else float(row.confidence)
        ledge = "left" if rel_x < 0 else "right"
        return _Sample(row.t, (abs(rel_x) - 1.0) / 2.0, rel_y, confidence, ledge, self._in_view.get(ledge, True))

    def _in_zone(self, s: _Sample, slack: float = 0.0) -> bool:
        k = self.k
        return (
            k.hang_out[0] - slack <= s.out <= k.hang_out[1] + slack
            and k.hang_y[0] - slack <= s.y <= k.hang_y[1] + slack
        )

    def _follow_hang(self, side: Side, hang: _Hang | None, s: _Sample, row: Observation) -> None:
        k = self.k
        arrived = s.t - self._seen_t[side] <= k.max_gap_s
        if not s.sure:
            # Where the ledge is out of view, its place is good enough to tell the corner from mid-stage, but not
            # a hang from standing or jumping there. Such a picture says no more than one without a stage.
            if hang and hang.last - hang.first < k.min_hang_s:
                self._hangs[side] = None
            return
        if hang is None:
            if self._in_zone(s):
                self._hangs[side] = _Hang(s.t, s.t, s.ledge, [s], arrived)
            return
        settled = hang.last - hang.first >= k.min_hang_s
        if not settled:
            # Not yet a hang: it must rest in the zone, not just fly or run through it.
            start = hang.samples[0]
            dt = s.t - start.t
            speed = math.hypot(s.out - start.out, s.y - start.y) / dt if dt > 0 else 0.0
            # Nor do two sightings far apart show that it rested in between.
            unwatched = s.t - hang.last > k.max_gap_s
            if not self._in_zone(s) or s.ledge != hang.ledge or speed > k.hang_speed or unwatched:
                self._hangs[side] = _Hang(s.t, s.t, s.ledge, [s], arrived) if self._in_zone(s) else None
                return
            hang.samples.append(s)
            hang.last = s.t
            if hang.last - hang.first >= k.min_hang_s:
                self._join(side, hang)
                for e in self._episodes:
                    if e.side == side and e.regrab_t is None and hang.first > e.t_depart:
                        e.regrab_t = hang.first
            return
        out, level = self._rest(hang)
        moved = math.hypot(s.out - out, s.y - level)
        if self._in_zone(s, k.leave) and s.ledge == hang.ledge and moved < k.moved:
            hang.samples.append(s)
            # Small steps away stay open: they date the departure if it goes on, and are noise
            # or camera drift if it does not.
            if moved < k.still or s.t - hang.last > 0.3:
                hang.last = s.t
            return
        self._hangs[side] = None
        path = [*(x for x in hang.samples if x.t > hang.last), s]
        # If nobody saw it leave, the unseen part belongs to the path, as a hole in it.
        t = path[0].t if path[0].t - hang.last <= k.max_gap_s else hang.last
        self._depart(side, hang, t, path, row, seen_leaving=True)

    def _join(self, side: Side, hang: _Hang) -> None:
        """Undo a departure that this new hang on the same ledge shows to have been none."""
        k = self.k
        for e in self._episodes:
            away = hang.first - e.t_depart
            if e.side != side or e.ledge != hang.ledge or away < 0:
                continue
            # It was seen nowhere else since: it still hangs there. To grab a ledge again, it must first leave it.
            stayed = all(
                s.ledge == e.ledge and self._in_zone(s, k.leave) and s.y - e.level < k.regrab_drop for s in e.path
            )
            if away <= k.wobble_s or (stayed and away <= k.lost_hang_s):
                hang.first = e.t_grab  # No fighter regrabs a ledge as fast as a wobble.
            elif away > k.approach_s or e.level - self._rest(hang)[1] < k.approach_low:
                continue
            self._episodes.remove(e)
            return

    @staticmethod
    def _rest(hang: _Hang) -> tuple[float, float]:
        """Median place during the last half second before the marker started to move."""
        rest = [x for x in hang.samples if hang.last - 0.5 <= x.t <= hang.last]
        return sorted(x.out for x in rest)[len(rest) // 2], sorted(x.y for x in rest)[len(rest) // 2]

    def _depart(
        self, side: Side, hang: _Hang, t: float, path: list[_Sample], row: Observation, *, seen_leaving: bool
    ) -> None:
        level = self._rest(hang)[1]
        # The small steps that date the departure were still made at the ledge.
        there = path[-2].t if len(path) > 1 else hang.last
        passing = hang.arrived and seen_leaving and there - hang.first < self.k.brief_s
        self._episodes.append(
            _Episode(side, hang.ledge, hang.first, t, level, seen_leaving, passing, row.source_id, path, len(path))
        )

    # ---- damage

    def _on_damage(self, side: Side, row: Observation) -> None:
        d = self._damage[side]
        if row.status == "blank":
            d.blank_since = row.t if d.blank_since is None else d.blank_since
            return
        if row.value is None or row.status not in ("ok", "weak"):
            return
        value = float(row.value)
        if d.value is not None and value > d.value + self.k.min_hit:
            self._hits.append(_Hit(side, row.t, d.t, value - d.value))
        elif d.value is not None and value < d.value - self.k.min_hit and d.blank_since is not None:
            self._resets.append((side, d.blank_since))
        d.value, d.t, d.blank_since = value, row.t, None

    def _hits_in(self, side: Side, start: float, end: float) -> list[_Hit]:
        """Rises first shown in the window, or shown later but hidden since before its end."""
        late = end + self.k.damage_wait_s
        return [
            h
            for h in self._hits
            if h.side == side
            and h.t > start
            and (h.t <= end or (h.since < end and h.t <= late and h.t - h.since > 0.1))
        ]

    def _loss(self, side: Side, start: float, end: float) -> StockLossEvent | None:
        return next((x for x in self._losses if x.screen_side == side and start - 0.1 <= x.t <= end), None)

    def _ko_t(self, side: Side, start: float, end: float) -> tuple[float, str] | None:
        """A reported stock loss, or a damage readout that went blank and came back lower."""
        loss = self._loss(side, start, end)
        if loss:
            return loss.t, "stock_loss"
        reset = next((t for s, t in self._resets if s == side and start <= t <= end), None)
        return None if reset is None else (reset, "damage_reset")

    # ---- decisions

    def _settled(self, e: _Episode, now: float) -> bool:
        """Can anything still change what happened inside the window?"""
        k = self.k
        end = e.t_depart + k.window_s
        if now <= end:
            return False
        if self._ko_t(e.side, e.t_depart, end):
            return True
        for side in SIDES:
            d = self._damage[side]
            if d.blank_since is not None and d.blank_since <= end and not self._ko_t(side, e.t_depart, end):
                # A readout that vanished may be a stock loss, which is reported much later.
                if now < end + k.ko_wait_s:
                    return False
            elif d.t is not None and d.t < end and now < end + k.damage_wait_s:
                return False
        return True

    def _close_due(self) -> list[LedgeDepartureEvent]:
        due = [e for e in self._episodes if self._settled(e, self.clock)]
        self._episodes = [e for e in self._episodes if e not in due]
        events = [self._decide(e, self.clock) for e in due if not e.passing]
        oldest = min((e.t_grab for e in self._episodes), default=self.clock) - 10.0
        self._hits = [h for h in self._hits if h.t >= oldest]
        self._losses = [x for x in self._losses if x.t >= oldest]
        self._resets = [x for x in self._resets if x[1] >= oldest]
        return events

    def _classify(self, e: _Episode) -> tuple[LedgeOption, float, str]:
        """Option, confidence, and reason, from the visible path and the damage readouts."""
        k = self.k
        own = self._hits_in(e.side, e.t_depart - k.ledge_hit_s, e.t_depart + 0.6)
        path = [s for s in e.path if s.t <= e.t_depart + k.option_s]
        launch = 0.0
        for a in path:
            for b in path:
                if 0.03 <= b.t - a.t <= 0.12 and b.t <= e.t_depart + 0.25:
                    # Away from the stage or straight up, faster than any fighter jumps.
                    outward = (b.out - a.out) / (b.t - a.t)
                    launch = max(launch, outward if outward > 0 else 0.0, (a.y - b.y) / (b.t - a.t) / 1.5)
        prompt = sum(h.amount for h in own if h.t <= e.t_depart + k.ledge_hit_s)
        flung = [h for h in own if h.since <= e.t_depart + k.ledge_hit_s]
        # A tick of 1-2% from a projectile or a lasting effect knocks nobody off the ledge.
        if prompt >= k.min_ledge_hit or (flung and launch >= k.launch_speed):
            return "hit_on_ledge", 0.9, "own damage rose as the hang ended"
        if not e.seen_leaving:
            return "unknown", 0.2, "marker lost while hanging"
        confidence = sum(s.confidence for s in path) / len(path) if path else 0.0
        times = [e.t_depart, *(s.t for s in path)]
        # Drops and jumps are decided by the first part of the path alone.
        gap = 0.0
        in_far = peak = 0.0
        landed: _Sample | None = None
        still: _Sample | None = None  # where the marker last came to rest over the deck
        stood = jumped_later = False
        for idx, (before, s) in enumerate(zip(times, path)):
            gap = max(gap, s.t - before)
            if gap > k.max_gap_s:
                break
            if s.ledge != e.ledge:
                break  # Crossed the whole stage half: far beyond any ledge option.
            if s.y - e.level >= k.drop or s.out >= k.outward:
                prev_t = s.t
                for later in path[idx + 1 :]:
                    if later.t - prev_t > k.max_gap_s or later.ledge != e.ledge:
                        break
                    prev_t = later.t
                    if e.level - later.y >= k.jump_rise:
                        return self._sure(
                            "drop_double_jump", confidence, "dropped off the ledge, then jumped above the deck"
                        )
                return self._sure("drop_aerial_or_regrab", confidence, "went down or away from the stage first")
            rise = e.level - s.y
            peak = max(peak, rise)
            arc = peak >= k.arc_rise and peak - rise >= k.arc_fall
            if rise >= k.jump_rise or arc:
                if stood and s.t - e.t_depart >= k.getup_s:
                    jumped_later = True
                    break
                why = "rose far above the deck" if rise >= k.jump_rise else "rose and came down again"
                return self._sure("jump", confidence, why)
            if s.out > -k.getup_in or rise >= k.arc_rise:
                still = None
            elif still is None or math.hypot(s.out - still.out, s.y - still.y) > k.stand_move:
                still = s
            else:
                stood |= s.t - still.t >= k.stand_s
            if s.out < in_far:
                in_far, landed = s.out, s
        seen = len(path) / max(e.pictures, 1)
        tail = min(self.clock, e.t_depart + k.option_s) - times[-1]
        if e.regrab_t is not None and e.regrab_t <= e.t_depart + k.window_s and landed is None:
            return self._sure("drop_aerial_or_regrab", confidence, "back on the ledge")
        # Too few sightings could hide a roll, but not from where the fighter was seen to stand.
        if gap > k.max_gap_s or tail > k.max_gap_s or (seen < k.min_seen and not stood):
            return "unknown", 0.2, "path not seen well enough"
        if self.clock < e.t_depart + k.option_s - 0.1:
            return "unknown", 0.2, "footage ends before the option is clear"
        inward = -in_far
        then = ", then jumped" if jumped_later else ""
        if inward >= k.roll_in:
            return self._sure("roll", confidence, "moved far along the deck" + then)
        if inward >= k.getup_in and landed is not None:
            dealt = self._hits_in(_other(e.side), e.t_depart, e.t_depart + k.attack_s)
            if any(h.t <= e.t_depart + k.attack_s for h in dealt):
                return self._sure("getup_attack", confidence, "short move onto the deck, opponent hit at once")
            return self._sure("normal_getup", confidence, "short move onto the deck" + then)
        return "unknown", 0.2, "path fits no option"

    def _deciding_hit(self, hits: list[_Hit]) -> _Hit:
        """The first hit, unless it is a mere chip and a real hit on one side follows."""
        k = self.k
        solid = [h for h in hits if h.amount > k.chip]
        if hits[0].amount <= k.chip and any(h.side == solid[0].side and h.amount >= k.real_hit for h in solid):
            return solid[0]
        return hits[0]

    def _sure(self, option: LedgeOption, confidence: float, why: str) -> tuple[LedgeOption, float, str]:
        if confidence < self.k.min_confidence:
            return "unknown", round(confidence, 4), "marker too uncertain"
        return option, confidence, why

    def _decide(self, e: _Episode, now: float, *, interrupted: bool = False) -> LedgeDepartureEvent:
        k = self.k
        end = e.t_depart + k.window_s
        option, confidence, why = self._classify(e)
        start = e.t_depart - k.ledge_hit_s
        taken = self._hits_in(e.side, start if option == "hit_on_ledge" else e.t_depart, end)
        dealt = self._hits_in(_other(e.side), e.t_depart, end)
        read = {s: self._damage[s].t is not None and self._damage[s].t >= e.t_depart - 2.0 for s in SIDES}
        loss, their_loss = (self._ko_t(s, start, end) for s in (e.side, _other(e.side)))
        vanished = any(d.blank_since is not None and d.blank_since <= end for d in self._damage.values())
        hits = sorted([*taken, *dealt], key=lambda h: h.t)
        meta: dict[str, Any] = {
            "why": why,
            "departure_seen": e.seen_leaving,
            "hits": [
                {"t": round(h.t, 3), "since": round(h.since, 3), "taken": h.side == e.side, "amount": round(h.amount, 2)}
                for h in hits
            ],
        }
        outcome: LedgeOutcome
        if loss:
            outcome = "ko"
            meta["ko_t"], meta["ko_evidence"] = round(loss[0], 3), loss[1]
        elif interrupted:
            outcome = "interrupted_clip"
            meta["interrupted"] = "footage ended or was cut inside the window"
        elif hits:
            first = self._deciding_hit(hits)
            outcome = "hit_taken" if first.side == e.side else "hit_dealt"
            if first.side != hits[0].side:
                meta["chip_ignored"] = True
        elif all(read.values()) and (not vanished or their_loss):
            outcome = "escaped_no_hit"
        else:
            # No hit was seen, but nobody was watching both numbers either.
            outcome = "interrupted_clip"
            meta["interrupted"] = "damage not readable"
        if their_loss:
            meta["opponent_ko_t"] = round(their_loss[0], 3)
        if e.regrab_t is not None and e.regrab_t <= end:
            meta["regrab_t"] = round(e.regrab_t, 3)
        return LedgeDepartureEvent(
            t_grab=round(e.t_grab, 3),
            t_depart=round(e.t_depart, 3),
            decided_t=round(max(now, e.t_depart), 3),
            screen_side=e.side,
            ledge_side=e.ledge,
            hang_duration_s=round(e.t_depart - e.t_grab, 3),
            observed_option=option,
            outcome_2s=outcome,
            damage_taken_2s=round(sum(h.amount for h in taken), 2) if read[e.side] else None,
            damage_dealt_2s=round(sum(h.amount for h in dealt), 2) if read[_other(e.side)] else None,
            confidence=round(min(1.0, confidence), 4),
            model_version=self.model_version,
            source_id=e.source_id,
            meta=meta,
        )


def known_at(row: Observation | StockLossEvent) -> float:
    """When a row became known: a stock loss is reported well after it happened."""
    return row.t if row.decided_t is None else max(row.t, row.decided_t)


def merge_ledge_streams(
    *streams: Iterable[Observation | StockLossEvent],
) -> Iterator[Observation | StockLossEvent]:
    """Lazily merge streams, each already in the order its rows were decided."""
    return heapq.merge(*streams, key=known_at)
