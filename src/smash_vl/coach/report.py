"""Write a `SetCoachingSummary` as a Markdown or HTML brief, or as JSON for a language model.

Nothing is computed here: all formats repeat what `smash_vl.coach.analytics` found, and
every fact keeps its citation. The JSON also holds the rules a summarizer has to follow.
"""

from __future__ import annotations

import html
import json
import math
import re
from collections.abc import Mapping
from dataclasses import asdict, fields, is_dataclass
from typing import Any

from smash_vl.coach.analytics import (
    INTENTS,
    SIDES,
    Answer,
    Citation,
    SetCoachingSummary,
    Side,
    Statement,
    answer_question,
    cite_run,
    clock,
    describe_death,
    describe_run,
)
from smash_vl.coach.neutral import answer_neutral, top_punishes
from smash_vl.coach.stage_control import STAGE_INTENTS, StageScope, answer_stage, worst_first

REPORT_VERSION = "coach-report-v2"
GROUNDING_RULES = (
    "State only what is in `facts`, and repeat the citations of each fact you use.",
    "An unknown value stays unknown. Do not estimate it.",
    "Do not name causes, button presses, intentions or better choices: the rows do not contain them.",
    "`game_clock` is the match timer on the screen, which counts down. All other times are seconds of the video.",
    "`left` and `right` are screen sides. Nothing here says who the players are, or that they kept their sides.",
)
CAVEATS = (
    "Left and right are screen sides. If the players swapped sides between games, set totals mix them.",
    "Death percentages are the last confirmed number. The final hit can still be hidden by "
    "hit shake, so the true value may be higher.",
    'A run counts damage to one side. The rows cannot tell self-inflicted damage from a hit, and "the stock loss '
    'followed" is an order in time, not a cause.',
)
NONE = "–"

# Match HUD side words ("left" / "right") while leaving stage geometry ("left ledge",
# "right corner") and verbs ("left the ledge", "left out") untouched.
_SIDE_TOKEN = re.compile(
    r"\b(?P<side>left|right)\b(?!\s+(?:the\s+ledge\b|ledge\b|corner\b|out\b))"
)
_NEUTRAL_ZONE_NAMES = {
    "center_stage": "center stage",
    "corner": "corner",
    "offstage": "offstage",
    "unknown": "unknown",
}


def normalize_side_names(side_names: Mapping[Side, str] | None) -> dict[Side, str] | None:
    """Validate optional display-only labels for `"left"` and `"right"`."""
    if not side_names:
        return None
    cleaned: dict[Side, str] = {}
    for side in SIDES:
        raw = side_names.get(side)
        if raw is not None:
            label = " ".join(str(raw).replace("|", "/").split()).strip()
            if label:
                cleaned[side] = label
    return cleaned or None


def apply_side_names(text: str, side_names: Mapping[Side, str] | None) -> str:
    """Presentation-only substitution of `"left"` / `"right"` HUD side tokens."""
    names = normalize_side_names(side_names)
    if not names:
        return text
    return _SIDE_TOKEN.sub(lambda m: names.get(m.group("side"), m.group(0)), text)  # type: ignore[arg-type]


def _side_label(side: str, names: dict[Side, str] | None) -> str:
    if not names:
        return side
    return names.get(side, side)  # type: ignore[arg-type]


def _plain(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        out = {f.name: _plain(getattr(value, f.name)) for f in fields(value)}
        if isinstance(value, Citation):
            out["label"] = str(value)
        return out
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def to_dict(summary: SetCoachingSummary) -> dict[str, Any]:
    """The whole summary as plain JSON types, plus the cited `facts` of every topic.

    A set without fighter tracking has no key about stage control at all.
    """
    tracked = summary.stage_control.available
    facts = {}
    for intent in (*INTENTS, *(STAGE_INTENTS if tracked else ())):
        answer = answer_question(summary, intent)
        facts[intent] = {"statements": _plain(answer.statements), "notes": answer.notes}
    data = _plain(summary)
    if not tracked:
        del data["stage_control"], data["config"]["stage"]
        for game in data["games"]:
            del game["stage_control"]
    return {
        "report_version": REPORT_VERSION,
        "grounding_rules": list(GROUNDING_RULES),
        "caveats": list(CAVEATS),
        "facts": facts,
        **data,
    }


def format_coaching_json(summary: SetCoachingSummary, *, indent: int | None = 2) -> str:
    return json.dumps(to_dict(summary), indent=indent, ensure_ascii=False, allow_nan=False) + "\n"


# --------------------------------------------------------------------------- Markdown


def _pct(value: float | None) -> str:
    return NONE if value is None else f"{value:g}%"


def _share(value: float | None) -> str:
    return NONE if value is None else f"{100 * value:.0f}%"


def _clip(c: Citation) -> str:
    return f"[{clock(c.clip_start)}, {clock(c.clip_end)}]"


def _table(head: list[str], rows: list[list[Any]]) -> list[str]:
    lines = [head, ["---"] * len(head), *rows]
    return ["| " + " | ".join(str(cell) for cell in line) + " |" for line in lines]


def _has_game_clock(s: SetCoachingSummary) -> bool:
    deaths = [d.citation for g in s.games for p in g.profiles.values() for d in p.deaths]
    departures = [d.citation for p in (s.ledge or {}).values() for d in p.departures]
    openings = [o.citation for g in s.games if g.neutral is not None for o in g.neutral.openings]
    cited = [*(g.citation for g in s.games), *deaths, *(r.citation for r in s.runs), *departures, *openings]
    return any(c.game_clock is not None for c in cited)


def _key_moments(s: SetCoachingSummary) -> list[Statement]:
    out = []
    for side in SIDES:
        against = [r for r in s.runs if r.victim_side == side]
        if against:
            out.append(Statement(f"Largest run against {side}: {describe_run(against[0])}", cite_run(against[0], s.config)))
    for side in SIDES:
        known = [d for d in s.profiles[side].deaths if d.death_pct is not None]
        if known:
            first = min(known, key=lambda d: d.death_pct or 0)
            out.append(Statement(f"Lowest known death percentage of {side}: {describe_death(first)}", (first.citation,)))
    out += [
        Statement(
            f"{g.winner} won game {g.game_index} after being {g.comeback_deficit} stock(s) behind",
            (g.comeback_from, g.citation),
        )
        for g in s.counted
        if g.comeback and g.comeback_from
    ]
    return out


_SITUATION_NAMES = {
    "ledge_trap": "at the ledge",
    "offstage_edgeguard": "offstage",
    "corner_pressure": "in the corner",
    "center_stage": "center stage",
    "unknown": "unknown",
}


def _neutral_section(s: SetCoachingSummary, max_runs: int, names: dict[Side, str] | None) -> list[str]:
    lines = ["", "## Neutral & punish game", ""]
    said, notes = answer_neutral(s.counted, cfg=s.config.neutral, max_highlights=0)
    lines += [f"- {apply_side_names(str(x), names)}" for x in said]
    lines += [f"- *{apply_side_names(n, names)}*" for n in notes]
    n = s.neutral
    if not n.coverage_ok:
        return lines

    has_zones = n.zone_tracking_available
    head = ["Side", "Openings won", "Win share", "Total dmg", "Avg dmg / opening", "Median dmg", "KO conversions", "KO conv. rate"]
    if has_zones:
        head.append("By zone (C / Cor / Off / Unk)")
    rows = []
    for side in SIDES:
        p = n.sides[side]
        row: list[Any] = [
            _side_label(side, names),
            p.openings_won,
            _share(p.neutral_win_share),
            f"{p.total_damage}%",
            _pct(p.mean_damage_per_opening),
            _pct(p.median_damage_per_opening),
            p.ko_conversions,
            _share(p.ko_conversion_rate),
        ]
        if has_zones:
            z = p.by_zone
            row.append(f"{z['center_stage']} / {z['corner']} / {z['offstage']} / {z['unknown']}")
        rows.append(row)
    lines += ["", *_table(head, rows)]
    if n.trades > 0:
        lines += ["", f"Simultaneous trades (<= {s.config.neutral.trade_s:g} s): {n.trades}."]

    solo = top_punishes(n.openings)
    if solo:
        shown = solo[:max_runs]
        which = (
            f"The {len(shown)} largest of {len(solo)} neutral openings by punish damage:"
            if len(shown) < len(solo)
            else "All neutral openings by punish damage:"
        )
        o_head = ["Game", "Winner", *(["Zone"] if has_zones else []), "Damage", "Hits", "Length", "KO conversion", "Start", "Clip"]
        o_rows = []
        for o in shown:
            o_row: list[Any] = [o.game_index, _side_label(o.winner, names)]
            if has_zones:
                o_row.append(_NEUTRAL_ZONE_NAMES[o.zone])
            o_row += [
                f"+{o.damage_dealt}%",
                o.hits,
                f"{max(0.0, o.end_t - o.start_t):.1f} s",
                f"yes, {o.ko_game_clock or clock(o.ko_t)}" if o.converted_to_ko and o.ko_t is not None else "no",
                o.game_clock or clock(o.start_t),
                _clip(o.citation),
            ]
            o_rows.append(o_row)
        lines += ["", which, "", *_table(o_head, o_rows)]
    return lines


def _stage_section(s: SetCoachingSummary, max_spans: int, names: dict[Side, str] | None) -> list[str]:
    games = [(g, g.stage_control) for g in s.games if g.stage_control]
    cfg = s.config.stage
    lines = ["", "## Stage control", ""]
    said, notes = answer_stage("stage_control", StageScope(None, s.counted, None), cfg)
    lines += [f"- {apply_side_names(str(x), names)}" for x in said]
    lines += [f"- *{apply_side_names(n, names)}*" for n in notes]
    rows = []
    for g, c in games:
        for side in SIDES:
            z = c.zones[side]
            share = z.share or {}
            rows.append(
                [g.game_index if g.in_totals else f"{g.game_index} (not counted)", _side_label(side, names), _share(z.coverage)]
                + [_share(share.get(k)) for k in ("center_stage", "mid_corner", "offstage")]
                + [_share((c.center.share or {}).get(side))]
            )
    lines += ["", "Shares are of the time in which the fighter was tracked:", ""]
    lines += _table(["Game", "Side", "Tracked", "Center stage", "Toward a corner", "Offstage", "Closer to center"], rows)

    spans = worst_first(x for g, c in games if g.in_totals for x in c.spans if c.zones[x.side].enough)
    if spans:
        shown = spans[:max_spans]
        which = f"The {len(shown)} worst of {len(spans)}" if len(shown) < len(spans) else "All"
        lines += [
            "",
            f"{which} stretches of at least {cfg.span_min_s:g} s in the corner or offstage. Damage counts until "
            f"{cfg.span_after_s:g} s after, without the hit that began the stretch:",
            "",
        ]
        lines += _table(
            ["Game", "Side", "Where", "Length", "Damage taken", "Stock lost", "Start", "Clip"],
            [
                [
                    x.game_index,
                    _side_label(x.side, names),
                    f"{x.kind}, {x.ledge} ledge",
                    f"{x.duration_s:.1f} s",
                    _pct(x.damage_taken),
                    f"yes, {x.ko_citation.game_clock or clock(x.ko_citation.t)}" if x.ko_citation else "no",
                    x.citation.game_clock or clock(x.start_t),
                    _clip(x.citation),
                ]
                for x in shown
            ],
        )
    losses = [x for g, c in games if g.in_totals for x in c.situations]
    if losses:
        lines += ["", "Where each stock was lost:", ""]
        lines += _table(
            ["Game", "Side", "Where", "Seen", "Time", "Clip"],
            [
                [
                    x.game_index,
                    _side_label(x.side, names),
                    _SITUATION_NAMES[x.situation],
                    x.why,
                    x.citation.game_clock or clock(x.t),
                    _clip(x.citation),
                ]
                for x in losses
            ],
        )
    return lines


def format_coaching_markdown(
    summary: SetCoachingSummary,
    *,
    max_runs: int = 10,
    side_names: Mapping[Side, str] | None = None,
) -> str:
    """A brief to read next to the video.

    Moments are given on the match clock (`6:24`) where the timer was read, and as a position
    in the video (`0:46.2`) where it was not. Clips are always positions in the video.

    Optional `side_names` (`{"left": ..., "right": ...}`) substitutes HUD side labels at
    presentation time only; the underlying summary remains anonymized.
    """
    s = summary
    names = normalize_side_names(side_names)
    left_lbl = _side_label("left", names)
    right_lbl = _side_label("right", names)
    wins = {side: sum(g.winner == side for g in s.counted) for side in SIDES}
    unknown = len(s.counted) - sum(wins.values())
    side_note = (
        f" Display labels: {left_lbl} (left side), {right_lbl} (right side); screen sides are not verified identities."
        if names
        else " Left and right are screen sides."
    )
    lines = [
        f"# Coaching brief: `{s.vod_id}`",
        "",
        f"{len(s.counted)} games: {left_lbl} won {wins['left']}, {right_lbl} won {wins['right']}"
        + (f", {unknown} without a known winner." if unknown else ".")
        + (
            " Citations read `G<game> <match clock> [video <clip start>, <clip end>]`. The match clock is the timer on "
            "the screen and counts down, like `6:24`. A time with tenths, like `0:46.2`, is a position in the video."
            if _has_game_clock(s)
            else " Citations read `G<game> <video time> [clip start, clip end]`."
        )
        + side_note,
        "",
        "## Games",
        "",
    ]
    rows = []
    for g in s.games:
        lead = g.lead_fraction
        rows.append(
            [
                g.game_index if g.in_totals else f"{g.game_index} (not counted)",
                _clip(g.citation),
                clock(g.duration_s),
                _side_label(g.winner, names) if g.winner else "unknown",
                f"{g.profiles['left'].stocks_lost} / {g.profiles['right'].stocks_lost}",
                f"{_share(lead['left'])} / {_share(lead['right'])}" if lead else NONE,
                NONE if g.comeback is None else f"yes, from {g.comeback_deficit} down" if g.comeback else "no",
            ]
        )
    pair_hdr = f"{left_lbl} / {right_lbl}" if names else "L / R"
    lines += _table(
        ["Game", "Video", "Length", "Winner", f"Stocks lost ({pair_hdr})", f"Time ahead in stocks ({pair_hdr})", "Comeback"],
        rows,
    )

    moments = _key_moments(s)
    if moments:
        lines += ["", "## Key moments", "", *(f"- {apply_side_names(str(m), names)}" for m in moments)]

    lines += _neutral_section(s, max_runs, names)

    if s.stage_control.available:
        lines += _stage_section(s, max_runs, names)

    lines += ["", "## Stock losses", ""]
    rows = []
    for side, p in s.profiles.items():
        c = p.categories
        rows.append(
            [_side_label(side, names), p.stocks_lost, f"{p.known} of {p.stocks_lost}", _pct(p.mean_death_pct), _pct(p.median_death_pct)]
            + [c[k] for k in ("zero_or_sd", "early_ko", "standard", "late_survival", "unknown")]
        )
    lines += _table(
        ["Side", "Lost", "Known %", "Mean", "Median", "0-10% (maybe SD)", "Early <80%", "80-130%", "Late >130%", "Unknown"],
        rows,
    )
    deaths = sorted((d for p in s.profiles.values() for d in p.deaths), key=lambda d: d.t)
    if deaths:
        lines.append("")
        lines += _table(
            ["Game", "Side", "Stocks", "Death %", "Category", "Time", "Clip"],
            [
                [
                    d.game_index,
                    _side_label(d.side, names),
                    NONE if d.stocks_before is None else f"{d.stocks_before} -> {d.stocks_after}",
                    _pct(d.death_pct) + (f" ({d.later_pct}% just after)" if d.later_pct else ""),
                    d.category,
                    d.citation.game_clock or clock(d.t),
                    _clip(d.citation),
                ]
                for d in deaths
            ],
        )

    cfg = s.config
    lines += [
        "",
        "## Unanswered damage",
        "",
        f"At least {cfg.run_min_damage}% on one side while the other took under {cfg.run_max_counter}%, "
        f"with at most {cfg.run_max_gap_s:g} s between hits.",
    ]
    if s.runs:
        shown = s.runs[:max_runs]
        lines += ["", f"The {len(shown)} largest of {len(s.runs)}:" if len(shown) < len(s.runs) else "All of them:", ""]
        lines += _table(
            ["Game", "By", "Against", "Damage", "From -> to", "Taken", "Stock loss followed", "Start", "Clip"],
            [
                [
                    r.game_index,
                    _side_label(r.attacker_side, names),
                    _side_label(r.victim_side, names),
                    f"+{r.damage_dealt}%",
                    f"{r.damage_from}% -> {r.damage_to}%",
                    f"{r.attacker_damage_taken}%",
                    f"yes, {r.ko_game_clock or clock(r.ko_t)}" if r.ko_t is not None else "unknown" if r.ko_uncertain else "no",
                    r.game_clock or clock(r.start_t),
                    _clip(r.citation),
                ]
                for r in shown
            ],
        )
        totals = []
        for side in SIDES:
            mine = [r for r in s.runs if r.attacker_side == side]
            totals.append(f"{side} {len(mine)} runs, {sum(r.ended_in_ko for r in mine)} followed by a stock loss")
        lines += ["", f"- {apply_side_names(str(Statement('; '.join(totals), tuple(g.citation for g in s.counted))), names)}"]
    else:
        lines += ["", "None found."]
    # The rule itself is stated above.
    lines += [f"- *{n}*" for n in answer_question(s, "biggest_runs").notes if n.startswith("Runs may be")]

    for title, intent in (("Games won against games lost", "won_vs_lost"), ("Ledge departures", "ledge_departures")):
        answer = answer_question(s, intent)
        lines += ["", f"## {title}", ""]
        if intent == "ledge_departures" and s.ledge:
            for side, p in s.ledge.items():
                if not p.departures:
                    continue
                options = ", ".join(f"{k} {v}" for k, v in p.options.items() if v)
                rate = f"{_share(p.punish_rate)} ({p.punished} of {p.decided})"
                text = f"{side}: {len(p.departures)} departures ({options}); hit or lost the stock within 2 s: {rate}"
                lines.append(f"- {apply_side_names(str(Statement(text, tuple(d.citation for d in p.departures))), names)}")
        lines += [f"- {apply_side_names(str(x), names)}" for x in answer.statements]
        lines += [f"- *{apply_side_names(n, names)}*" for n in answer.notes]

    lines += ["", "## Data quality", ""]
    lines += _table(
        ["Game", "Timer", f"Damage ({pair_hdr})", f"Stocks ({pair_hdr})"],
        [
            [g.game_index, _share(g.coverage.timer)]
            + [f"{_share(x['left'])} / {_share(x['right'])}" for x in (g.coverage.damage, g.coverage.stocks)]
            for g in s.games
        ],
    )
    answer = answer_question(s, "coverage")
    skipped = [g for g in s.games if not g.in_totals]
    lines += ["", *(f"- {apply_side_names(str(x), names)}" for x in answer.statements)]
    lines += [
        f"- {apply_side_names(str(Statement(f'game {g.game_index}: ' + '; '.join(g.coverage.issues), (g.citation,))), names)}"
        for g in skipped
    ]
    lines += [f"- *{apply_side_names(n, names)}*" for n in answer.notes]
    lines += [f"- *{n}*" for n in CAVEATS]
    versions = ", ".join(f"{k} `{v}`" for k, v in s.model_versions.items())
    lines += ["", f"Made by `{s.version}` from {s.observations} observations. Readers: {versions}."]
    return "\n".join(lines) + "\n"


render_markdown = format_coaching_markdown


# ------------------------------------------------------------------------------- HTML

_CSS = """
:root { color-scheme: light dark; }
body { font: 16px/1.5 system-ui, sans-serif; max-width: 62rem; margin: 2rem auto; padding: 0 1rem; }
h2 { margin-top: 2.2rem; }
.scroll { overflow-x: auto; }
table { border-collapse: collapse; font-size: .9rem; font-variant-numeric: tabular-nums; }
th, td { text-align: left; padding: .35rem .7rem; border-bottom: 1px solid #8884; }
li { margin: .35rem 0; }
.chart { margin: 1rem 0 1.25rem; }
.chart svg { width: 100%; max-width: 680px; height: auto; display: block; font-family: system-ui, -apple-system, sans-serif; }
"""

_SVG_W = 640
_SVG_STYLE = "width: 100%; max-width: 680px; height: auto;"
_COLOR_LEFT = "#d64545"
_COLOR_RIGHT = "#2e6fd9"
_COLOR_SLATE = "#6b7280"
_COLOR_GRID = "#e5e7eb"
_COLOR_CENTER = "#2f855a"
_COLOR_CORNER = "#d69e2e"
_COLOR_OFFSTAGE = "#c53030"
_MAX_TIMELINE_GAMES = 5


def _svg_esc(text: str) -> str:
    return html.escape(str(text), quote=True)


def _short_label(text: str, limit: int = 16) -> str:
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _rounded_pcts(values: list[float]) -> list[int]:
    """Round non-negative shares to integers summing to 100 via largest remainder."""
    clamped = [max(0.0, float(v)) for v in values]
    total = sum(clamped)
    if total <= 0:
        return [0] * len(clamped)
    scaled = [100.0 * v / total for v in clamped]
    floors = [math.floor(x) for x in scaled]
    rem = 100 - sum(floors)
    order = sorted(range(len(scaled)), key=lambda i: (-(scaled[i] - floors[i]), i))
    for i in order[:rem]:
        floors[i] += 1
    return floors


def _svg_wrap(height: int, label: str, body: list[str]) -> str:
    esc_label = _svg_esc(label)
    parts = [
        f'<svg viewBox="0 0 {_SVG_W} {height}" role="img" aria-label="{esc_label}" style="{_SVG_STYLE}">',
        f"<title>{esc_label}</title>",
        *body,
        "</svg>",
    ]
    return "\n".join(parts)


def _svg_neutral_punish(s: SetCoachingSummary, names: dict[Side, str] | None) -> str | None:
    """Inline SVG for Neutral Win Share and Average Damage per Opening (Punish Game)."""
    n = s.neutral
    if not n.coverage_ok or n.total_openings <= 0:
        return None
    left = n.sides.get("left")
    right = n.sides.get("right")
    if left is None or right is None or left.neutral_win_share is None or right.neutral_win_share is None:
        return None

    left_lbl = _side_label("left", names)
    right_lbl = _side_label("right", names)
    left_short = _short_label(left_lbl, 16)
    right_short = _short_label(right_lbl, 16)
    l_share_txt = _share(left.neutral_win_share)
    r_share_txt = _share(right.neutral_win_share)
    l_avg_txt = _pct(left.mean_damage_per_opening)
    r_avg_txt = _pct(right.mean_damage_per_opening)
    l_ko_txt = f"{left.ko_conversions} KO{'s' if left.ko_conversions != 1 else ''}"
    r_ko_txt = f"{right.ko_conversions} KO{'s' if right.ko_conversions != 1 else ''}"

    trade_desc = f", {n.trades} trade{'s' if n.trades != 1 else ''}" if n.trades > 0 else ""
    aria = (
        f"Neutral openings and punish game: {left_lbl} {l_share_txt} ({left.openings_won} openings, "
        f"avg {l_avg_txt}, {l_ko_txt}) vs {right_lbl} {r_share_txt} ({right.openings_won} openings, "
        f"avg {r_avg_txt}, {r_ko_txt}){trade_desc}"
    )

    body: list[str] = []
    # Top section: Neutral Win Share horizontal split bar.
    openings_word = "opening" if n.total_openings == 1 else "openings"
    body.append(
        f'<text x="16" y="20" font-size="13" font-weight="600" fill="currentColor">'
        f'Neutral win share <tspan font-size="11" font-weight="400" fill-opacity="0.65">'
        f"({n.total_openings} {openings_word})</tspan></text>"
    )
    if n.trades > 0:
        badge_txt = f"{n.trades} trade{'s' if n.trades != 1 else ''}"
        badge_w = max(68, len(badge_txt) * 7 + 16)
        badge_x = 624 - badge_w
        body.append(f'<rect x="{badge_x}" y="7" width="{badge_w}" height="20" rx="10" fill="{_COLOR_SLATE}" />')
        body.append(
            f'<text x="{badge_x + badge_w / 2:.1f}" y="20" text-anchor="middle" '
            f'font-size="11" font-weight="600" fill="#ffffff">{_svg_esc(badge_txt)}</text>'
        )

    body.append(f'<circle cx="21" cy="38" r="4" fill="{_COLOR_LEFT}" />')
    body.append(
        f'<text x="30" y="42" font-size="12" font-weight="600" fill="currentColor">'
        f"{_svg_esc(left_short)}: {l_share_txt} ({left.openings_won})</text>"
    )
    body.append(
        f'<text x="610" y="42" text-anchor="end" font-size="12" font-weight="600" fill="currentColor">'
        f"{_svg_esc(right_short)}: {r_share_txt} ({right.openings_won})</text>"
    )
    body.append(f'<circle cx="619" cy="38" r="4" fill="{_COLOR_RIGHT}" />')

    bar_x, bar_y, bar_w, bar_h = 16, 50, 608, 26
    l_frac = max(0.0, min(1.0, left.neutral_win_share))
    l_w = round(bar_w * l_frac, 2)
    r_w = round(bar_w - l_w, 2)
    body.append(
        f'<defs><clipPath id="nl-neutral-split">'
        f'<rect x="{bar_x}" y="{bar_y}" width="{bar_w}" height="{bar_h}" rx="5" />'
        f"</clipPath></defs>"
    )
    body.append(f'<rect x="{bar_x}" y="{bar_y}" width="{bar_w}" height="{bar_h}" rx="5" fill="{_COLOR_GRID}" />')
    body.append('<g clip-path="url(#nl-neutral-split)">')
    if l_w > 0:
        body.append(f'<rect x="{bar_x}" y="{bar_y}" width="{l_w:.2f}" height="{bar_h}" fill="{_COLOR_LEFT}" />')
    if r_w > 0:
        body.append(f'<rect x="{bar_x + l_w:.2f}" y="{bar_y}" width="{r_w:.2f}" height="{bar_h}" fill="{_COLOR_RIGHT}" />')
    if l_w > 0 and r_w > 0:
        body.append(
            f'<line x1="{bar_x + l_w:.2f}" y1="{bar_y}" x2="{bar_x + l_w:.2f}" y2="{bar_y + bar_h}" '
            f'stroke="#ffffff" stroke-width="1.5" />'
        )
    body.append("</g>")
    mid_x = bar_x + bar_w / 2
    body.append(
        f'<line x1="{mid_x:.1f}" y1="{bar_y - 2}" x2="{mid_x:.1f}" y2="{bar_y + bar_h + 2}" '
        f'stroke="currentColor" stroke-opacity="0.3" stroke-dasharray="2,2" stroke-width="1" />'
    )
    if l_w >= 44:
        body.append(
            f'<text x="{bar_x + l_w / 2:.1f}" y="{bar_y + 17}" text-anchor="middle" '
            f'font-size="12" font-weight="700" fill="#ffffff">{l_share_txt}</text>'
        )
    if r_w >= 44:
        body.append(
            f'<text x="{bar_x + l_w + r_w / 2:.1f}" y="{bar_y + 17}" text-anchor="middle" '
            f'font-size="12" font-weight="700" fill="#ffffff">{r_share_txt}</text>'
        )

    # Bottom section: Average Damage per Opening (Punish Game).
    body.append(f'<line x1="16" y1="90" x2="624" y2="90" stroke="{_COLOR_GRID}" stroke-width="1" />')
    body.append(
        '<text x="16" y="110" font-size="13" font-weight="600" fill="currentColor">'
        "Average damage per opening (punish game)</text>"
    )

    p_x, p_w = 144, 340
    avgs = [v for v in (left.mean_damage_per_opening, right.mean_damage_per_opening) if v is not None]
    max_avg = max(avgs) if avgs else 10.0
    scale_max = max(10.0, math.ceil(max_avg / 10.0) * 10.0)

    for frac in (0.0, 0.5, 1.0):
        gx = p_x + p_w * frac
        body.append(f'<line x1="{gx:.1f}" y1="120" x2="{gx:.1f}" y2="180" stroke="{_COLOR_GRID}" stroke-width="1" />')
        tick_val = scale_max * frac
        body.append(
            f'<text x="{gx:.1f}" y="194" text-anchor="middle" font-size="10" '
            f'fill="currentColor" fill-opacity="0.65">{tick_val:g}%</text>'
        )

    rows = (
        (left_short, left.mean_damage_per_opening, l_avg_txt, l_ko_txt, _COLOR_LEFT, 124),
        (right_short, right.mean_damage_per_opening, r_avg_txt, r_ko_txt, _COLOR_RIGHT, 154),
    )
    for short_lbl, avg_val, avg_txt, ko_txt, color, row_y in rows:
        body.append(
            f'<text x="136" y="{row_y + 15}" text-anchor="end" font-size="12" fill="currentColor">'
            f"{_svg_esc(short_lbl)}</text>"
        )
        body.append(
            f'<rect x="{p_x}" y="{row_y}" width="{p_w}" height="22" rx="4" '
            f'fill="{_COLOR_GRID}" fill-opacity="0.55" />'
        )
        if avg_val is not None and avg_val > 0:
            w = max(2.0, min(float(p_w), p_w * (avg_val / scale_max)))
            body.append(f'<rect x="{p_x}" y="{row_y}" width="{w:.2f}" height="22" rx="4" fill="{color}" />')
        body.append(
            f'<text x="{p_x + p_w + 10}" y="{row_y + 15}" font-size="12" font-weight="600" fill="currentColor">'
            f"{_svg_esc(avg_txt)} · {_svg_esc(ko_txt)}</text>"
        )

    return _svg_wrap(202, aria, body)


def _svg_stage_control(s: SetCoachingSummary, names: dict[Side, str] | None) -> str | None:
    """Inline SVG for Stage Control Zone Share stacked horizontal bars."""
    sc = s.stage_control
    if not sc.available or not sc.zones:
        return None
    if not any(z.share is not None for z in sc.zones.values()):
        return None

    left_lbl = _side_label("left", names)
    right_lbl = _side_label("right", names)
    left_short = _short_label(left_lbl, 16)
    right_short = _short_label(right_lbl, 16)

    lz = sc.zones.get("left")
    rz = sc.zones.get("right")
    l_tag = left_short if names else "L"
    r_tag = right_short if names else "R"
    tracked_parts: list[str] = []
    if lz is not None:
        tracked_parts.append(f"{l_tag} {_share(lz.coverage)}")
    if rz is not None:
        tracked_parts.append(f"{r_tag} {_share(rz.coverage)}")
    tracked_note = "Tracked: " + ", ".join(tracked_parts)

    side_descs: list[str] = []
    side_specs = (
        ("left", left_lbl, left_short, _COLOR_LEFT, lz, 56),
        ("right", right_lbl, right_short, _COLOR_RIGHT, rz, 94),
    )
    for _, full_lbl, _, _, zp, _ in side_specs:
        if zp is not None and zp.share is not None:
            c_p, cor_p, off_p = _rounded_pcts(
                [zp.share.get("center_stage", 0.0), zp.share.get("mid_corner", 0.0), zp.share.get("offstage", 0.0)]
            )
            side_descs.append(f"{full_lbl} {c_p}% center, {cor_p}% corner, {off_p}% offstage")
        elif zp is not None:
            side_descs.append(f"{full_lbl} low tracking coverage ({_share(zp.coverage)})")

    aria = f"Stage control zone share: {'; '.join(side_descs)}. {tracked_note}"

    bar_x, bar_w, bar_h = 144, 368, 28
    body: list[str] = [
        '<text x="16" y="20" font-size="13" font-weight="600" fill="currentColor">Stage control zone share</text>',
        # Legend row
        f'<rect x="16" y="31" width="10" height="10" rx="2" fill="{_COLOR_CENTER}" />',
        '<text x="31" y="40" font-size="11" fill="currentColor">Center stage</text>',
        f'<rect x="130" y="31" width="10" height="10" rx="2" fill="{_COLOR_CORNER}" />',
        '<text x="145" y="40" font-size="11" fill="currentColor">Toward a corner</text>',
        f'<rect x="265" y="31" width="10" height="10" rx="2" fill="{_COLOR_OFFSTAGE}" />',
        '<text x="280" y="40" font-size="11" fill="currentColor">Offstage</text>',
    ]

    # Gridlines & percentage ticks.
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        gx = bar_x + bar_w * frac
        body.append(f'<line x1="{gx:.1f}" y1="52" x2="{gx:.1f}" y2="128" stroke="{_COLOR_GRID}" stroke-width="1" />')
        body.append(
            f'<text x="{gx:.1f}" y="142" text-anchor="middle" font-size="10" '
            f'fill="currentColor" fill-opacity="0.65">{int(round(frac * 100))}%</text>'
        )

    clip_defs: list[str] = []
    bar_elems: list[str] = []
    zones_meta = (
        ("center_stage", _COLOR_CENTER, "#ffffff"),
        ("mid_corner", _COLOR_CORNER, "#1f2937"),
        ("offstage", _COLOR_OFFSTAGE, "#ffffff"),
    )

    for side, _, short_lbl, side_color, zp, row_y in side_specs:
        bar_elems.append(f'<circle cx="21" cy="{row_y + bar_h / 2:.1f}" r="4" fill="{side_color}" />')
        bar_elems.append(
            f'<text x="30" y="{row_y + 18}" font-size="12" font-weight="600" fill="currentColor">'
            f"{_svg_esc(short_lbl)}</text>"
        )
        if zp is None or zp.share is None:
            cov_txt = f"Low tracking coverage ({_share(zp.coverage)})" if zp is not None else "No tracking data"
            bar_elems.append(
                f'<rect x="{bar_x}" y="{row_y}" width="{bar_w}" height="{bar_h}" rx="4" '
                f'fill="{_COLOR_GRID}" fill-opacity="0.45" stroke="{_COLOR_SLATE}" '
                f'stroke-dasharray="4,3" stroke-opacity="0.5" />'
            )
            bar_elems.append(
                f'<text x="{bar_x + bar_w / 2:.1f}" y="{row_y + 18}" text-anchor="middle" '
                f'font-size="11" fill="currentColor" fill-opacity="0.7">{_svg_esc(cov_txt)}</text>'
            )
            continue

        raw_vals = [max(0.0, float(zp.share.get(k, 0.0))) for k, _, _ in zones_meta]
        pcts = _rounded_pcts(raw_vals)
        raw_total = sum(raw_vals) or 1.0
        clip_id = f"nl-stage-{side}"
        clip_defs.append(
            f'<clipPath id="{clip_id}"><rect x="{bar_x}" y="{row_y}" width="{bar_w}" height="{bar_h}" rx="4" /></clipPath>'
        )
        bar_elems.append(f'<rect x="{bar_x}" y="{row_y}" width="{bar_w}" height="{bar_h}" rx="4" fill="{_COLOR_GRID}" />')
        bar_elems.append(f'<g clip-path="url(#{clip_id})">')
        cur_x = float(bar_x)
        last_pos = max((i for i, v in enumerate(raw_vals) if v > 0), default=-1)
        for idx, ((_, fill_c, txt_c), raw_v, pct_i) in enumerate(zip(zones_meta, raw_vals, pcts)):
            if raw_v <= 0:
                continue
            seg_w = (bar_x + bar_w - cur_x) if idx == last_pos else round(bar_w * (raw_v / raw_total), 2)
            bar_elems.append(
                f'<rect x="{cur_x:.2f}" y="{row_y}" width="{seg_w:.2f}" height="{bar_h}" fill="{fill_c}" />'
            )
            if seg_w >= 38 and pct_i > 0:
                bar_elems.append(
                    f'<text x="{cur_x + seg_w / 2:.1f}" y="{row_y + 18}" text-anchor="middle" '
                    f'font-size="11" font-weight="700" fill="{txt_c}">{pct_i}%</text>'
                )
            cur_x += seg_w
        bar_elems.append("</g>")
        bar_elems.append(
            f'<text x="{bar_x + bar_w + 10}" y="{row_y + 18}" font-size="11" '
            f'fill="currentColor" fill-opacity="0.85">{pcts[0]}% / {pcts[1]}% / {pcts[2]}%</text>'
        )

    if clip_defs:
        body.append("<defs>" + "".join(clip_defs) + "</defs>")
    body.extend(bar_elems)
    body.append(
        f'<text x="16" y="162" font-size="11" fill="currentColor" fill-opacity="0.7">'
        f"{_svg_esc(tracked_note)} · Shares of tracked time</text>"
    )
    return _svg_wrap(174, aria, body)


def _svg_game_timelines(s: SetCoachingSummary, names: dict[Side, str] | None) -> str | None:
    """Inline SVG per-game timelines of unanswered damage runs and stock losses (up to 5 games)."""
    eligible = [
        g
        for g in s.counted
        if g.duration_s > 0 and (g.runs or any(p.deaths for p in g.profiles.values()))
    ]
    if not eligible:
        return None
    shown = eligible[:_MAX_TIMELINE_GAMES]

    left_lbl = _side_label("left", names)
    right_lbl = _side_label("right", names)
    left_leg = _short_label(left_lbl, 12)
    right_leg = _short_label(right_lbl, 12)

    header_h = 56
    band_h = 98
    total_h = header_h + len(shown) * band_h + 10
    plot_x, plot_w, track_h = 42, 550, 22

    game_ids = ", ".join(f"G{g.game_index}" for g in shown)
    aria = (
        f"Per-game stock-loss and unanswered-run timeline for {left_lbl} vs {right_lbl} ({game_ids})"
    )

    body: list[str] = [
        '<text x="16" y="20" font-size="13" font-weight="600" fill="currentColor">'
        "Stock-loss &amp; unanswered-run timeline</text>",
    ]
    if len(eligible) > len(shown):
        body.append(
            f'<text x="624" y="20" text-anchor="end" font-size="11" fill="currentColor" fill-opacity="0.65">'
            f"Showing first {len(shown)} of {len(eligible)} games</text>"
        )

    # Shared legend row.
    body.extend(
        [
            f'<rect x="16" y="32" width="12" height="10" rx="2" fill="{_COLOR_LEFT}" fill-opacity="0.24" stroke="{_COLOR_LEFT}" stroke-width="1" />',
            f'<text x="33" y="41" font-size="11" fill="currentColor">{_svg_esc(left_leg)} run</text>',
            f'<rect x="166" y="32" width="12" height="10" rx="2" fill="{_COLOR_RIGHT}" fill-opacity="0.24" stroke="{_COLOR_RIGHT}" stroke-width="1" />',
            f'<text x="183" y="41" font-size="11" fill="currentColor">{_svg_esc(right_leg)} run</text>',
            f'<line x1="322" y1="30" x2="322" y2="44" stroke="{_COLOR_LEFT}" stroke-width="2" />',
            f'<circle cx="322" cy="31" r="3" fill="{_COLOR_LEFT}" />',
            f'<text x="331" y="41" font-size="11" fill="currentColor">{_svg_esc(left_leg)} stock lost</text>',
            f'<line x1="482" y1="30" x2="482" y2="44" stroke="{_COLOR_RIGHT}" stroke-width="2" />',
            f'<circle cx="482" cy="31" r="3" fill="{_COLOR_RIGHT}" />',
            f'<text x="491" y="41" font-size="11" fill="currentColor">{_svg_esc(right_leg)} stock lost</text>',
        ]
    )

    for idx, g in enumerate(shown):
        y0 = header_h + idx * band_h
        track_y = y0 + 38
        deaths = sorted((d for p in g.profiles.values() for d in p.deaths), key=lambda d: (d.t, d.side))
        runs = sorted(g.runs, key=lambda r: (r.start_t, r.end_t))

        if idx > 0:
            body.append(f'<line x1="16" y1="{y0}" x2="624" y2="{y0}" stroke="{_COLOR_GRID}" stroke-width="1" />')

        win_txt = f" · {_side_label(g.winner, names)} won" if g.winner else ""
        body.append(
            f'<text x="16" y="{y0 + 16}" font-size="12" font-weight="600" fill="currentColor">'
            f"Game {g.game_index}"
            f'<tspan font-weight="400" fill-opacity="0.7"> · {clock(g.duration_s)}{_svg_esc(win_txt)}</tspan></text>'
        )
        loss_word = "stock loss" if len(deaths) == 1 else "stock losses"
        run_word = "run" if len(runs) == 1 else "runs"
        body.append(
            f'<text x="624" y="{y0 + 16}" text-anchor="end" font-size="11" fill="currentColor" fill-opacity="0.65">'
            f"{len(deaths)} {loss_word}, {len(runs)} {run_word}</text>"
        )

        # Timeline track & quarter gridlines.
        body.append(
            f'<rect x="{plot_x}" y="{track_y}" width="{plot_w}" height="{track_h}" rx="4" '
            f'fill="{_COLOR_GRID}" fill-opacity="0.45" stroke="{_COLOR_GRID}" stroke-width="1" />'
        )
        for frac in (0.25, 0.5, 0.75):
            gx = plot_x + plot_w * frac
            body.append(
                f'<line x1="{gx:.1f}" y1="{track_y}" x2="{gx:.1f}" y2="{track_y + track_h}" '
                f'stroke="{_COLOR_GRID}" stroke-width="1" />'
            )
        body.append(
            f'<text x="{plot_x - 4}" y="{track_y + 15}" text-anchor="end" font-size="9.5" '
            f'fill="currentColor" fill-opacity="0.65">0:00</text>'
        )
        body.append(
            f'<text x="{plot_x + plot_w + 4}" y="{track_y + 15}" text-anchor="start" font-size="9.5" '
            f'fill="currentColor" fill-opacity="0.65">{clock(g.duration_s)}</text>'
        )

        # Shaded unanswered damage run spans.
        last_top_run_x = -1e9
        for r in runs:
            rel_s = max(0.0, min(g.duration_s, r.start_t - g.start_t))
            rel_e = max(rel_s, min(g.duration_s, r.end_t - g.start_t))
            x1 = plot_x + (rel_s / g.duration_s) * plot_w
            x2 = plot_x + (rel_e / g.duration_s) * plot_w
            rw = max(5.0, x2 - x1)
            if x1 + rw > plot_x + plot_w:
                x1 = plot_x + plot_w - rw
            color = _COLOR_LEFT if r.attacker_side == "left" else _COLOR_RIGHT
            body.append(
                f'<rect x="{x1:.1f}" y="{track_y + 1}" width="{rw:.1f}" height="{track_h - 2}" rx="3" '
                f'fill="{color}" fill-opacity="0.24" stroke="{color}" stroke-opacity="0.75" stroke-width="1" />'
            )
            cx = max(plot_x + 16.0, min(plot_x + plot_w - 16.0, x1 + rw / 2))
            if cx - last_top_run_x >= 36.0:
                ly = track_y - 5
                last_top_run_x = cx
            else:
                ly = track_y + 14
            body.append(
                f'<text x="{cx:.1f}" y="{ly}" text-anchor="middle" font-size="10.5" '
                f'font-weight="700" fill="{color}">+{r.damage_dealt}%</text>'
            )

        # Vertical stock-loss markers with 2-row anti-overlap label placement.
        lane_last_x = [-1e9, -1e9]
        for d in deaths:
            rel_t = max(0.0, min(g.duration_s, d.t - g.start_t))
            mx = plot_x + (rel_t / g.duration_s) * plot_w
            color = _COLOR_LEFT if d.side == "left" else _COLOR_RIGHT
            t_lbl = d.citation.game_clock or clock(d.t)
            pct_lbl = _pct(d.death_pct)
            lbl = f"{t_lbl} ({pct_lbl})"

            body.append(
                f'<line x1="{mx:.1f}" y1="{track_y - 3}" x2="{mx:.1f}" y2="{track_y + track_h + 4}" '
                f'stroke="{color}" stroke-width="2" />'
            )
            body.append(
                f'<circle cx="{mx:.1f}" cy="{track_y - 3}" r="3.5" fill="{color}" stroke="#ffffff" stroke-width="1" />'
            )

            if mx < plot_x + 36:
                anchor = "start"
                lx = max(float(plot_x), mx - 4.0)
            elif mx > plot_x + plot_w - 36:
                anchor = "end"
                lx = min(float(plot_x + plot_w), mx + 4.0)
            else:
                anchor = "middle"
                lx = mx

            if lx - lane_last_x[0] >= 74.0:
                lane = 0
            elif lx - lane_last_x[1] >= 74.0:
                lane = 1
            else:
                lane = 0 if (lx - lane_last_x[0]) >= (lx - lane_last_x[1]) else 1
            lane_last_x[lane] = lx
            ly = track_y + track_h + (15 if lane == 0 else 28)
            if lane == 1:
                body.append(
                    f'<line x1="{mx:.1f}" y1="{track_y + track_h + 4}" x2="{mx:.1f}" y2="{ly - 9}" '
                    f'stroke="{color}" stroke-opacity="0.4" stroke-width="1" />'
                )
            body.append(
                f'<text x="{lx:.1f}" y="{ly}" text-anchor="{anchor}" font-size="10" '
                f'font-weight="600" fill="{color}">{_svg_esc(lbl)}</text>'
            )

    return _svg_wrap(total_h, aria, body)


def _inline(text: str) -> str:
    text = html.escape(text)
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    return re.sub(r"^\*(.+)\*$", r"<em>\1</em>", text)


def render_html(
    summary: SetCoachingSummary,
    *,
    max_runs: int = 10,
    side_names: Mapping[Side, str] | None = None,
) -> str:
    """The Markdown brief as one HTML page that loads nothing else."""
    names = normalize_side_names(side_names)
    section_charts = {
        "Neutral & punish game": _svg_neutral_punish(summary, names),
        "Stage control": _svg_stage_control(summary, names),
        "Stock losses": _svg_game_timelines(summary, names),
    }
    out: list[str] = []
    block = ""  # the open element: ul, table or nothing
    for line in format_coaching_markdown(summary, max_runs=max_runs, side_names=side_names).splitlines():
        kind = "ul" if line.startswith("- ") else "table" if line.startswith("| ") else ""
        if kind != block:
            out += {"ul": ["</ul>"], "table": ["</table></div>"]}.get(block, [])
            out += {"ul": ["<ul>"], "table": ['<div class="scroll"><table>']}.get(kind, [])
        if kind == "ul":
            out.append(f"<li>{_inline(line[2:])}</li>")
        elif kind == "table":
            cells = [c.strip() for c in line[2:-2].split(" | ")]
            if set(cells) != {"---"}:
                tag = "td" if block == "table" else "th"
                out.append("<tr>" + "".join(f"<{tag}>{_inline(c)}</{tag}>" for c in cells) + "</tr>")
        elif line.startswith("#"):
            marks, title = line.split(" ", 1)
            out.append(f"<h{len(marks)}>{_inline(title)}</h{len(marks)}>")
            if len(marks) == 2:
                chart = section_charts.get(title)
                if chart:
                    out.append(f'<figure class="chart">\n{chart}\n</figure>')
        elif line:
            out.append(f"<p>{_inline(line)}</p>")
        block = kind
    out += {"ul": ["</ul>"], "table": ["</table></div>"]}.get(block, [])
    head = f'<meta charset="utf-8"><title>Coaching brief: {html.escape(summary.vod_id)}</title><style>{_CSS}</style>'
    viewport = '<meta name="viewport" content="width=device-width, initial-scale=1">'
    return "\n".join(['<!doctype html>', '<html lang="en">', f"<head>{head}{viewport}</head>", "<body>", *out, "</body>", "</html>"]) + "\n"


def format_answer(
    answer: Answer,
    fmt: str = "markdown",
    *,
    side_names: Mapping[Side, str] | None = None,
) -> str:
    """Format one Q&A `Answer` as Markdown, HTML, or JSON with optional display-only side labels."""
    names = normalize_side_names(side_names)
    if fmt == "json":
        payload = {
            "question": answer.question,
            "intent": answer.intent,
            "answered": answer.answered,
            "statements": [
                {
                    "text": apply_side_names(st.text, names),
                    "citations": [
                        {**asdict(c), "label": str(c)} if is_dataclass(c) else str(c)
                        for c in st.citations
                    ],
                }
                for st in answer.statements
            ],
            "notes": [apply_side_names(n, names) for n in answer.notes],
        }
        return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    if fmt == "html":
        heading = f"{answer.intent}: {answer.question}"
        body = [f"<h1>{html.escape(heading)}</h1>"]
        if answer.statements:
            body.append("<ul>")
            for st in answer.statements:
                cites = ", ".join(c.format() if hasattr(c, "format") else str(c) for c in st.citations)
                text = apply_side_names(st.text, names)
                item = text + (f" ({cites})" if cites else "")
                body.append(f"<li>{html.escape(item)}</li>")
            body.append("</ul>")
        for note in answer.notes:
            body.append(f"<p><em>{html.escape(apply_side_names(note, names))}</em></p>")
        title = html.escape(f"Coaching answer: {answer.question}")
        return (
            '<!doctype html>\n<html lang="en">\n'
            f'<head><meta charset="utf-8"><title>{title}</title></head>\n'
            "<body>\n" + "\n".join(body) + "\n</body>\n</html>\n"
        )
    lines = [f"# {answer.intent}: {answer.question}", ""]
    for st in answer.statements:
        cites = ", ".join(c.format() if hasattr(c, "format") else str(c) for c in st.citations)
        text = apply_side_names(st.text, names)
        lines.append(f"- {text}" + (f" ({cites})" if cites else ""))
    if answer.notes:
        lines.append("")
        lines.extend(f"> {apply_side_names(n, names)}" for n in answer.notes)
    return "\n".join(lines) + "\n"
