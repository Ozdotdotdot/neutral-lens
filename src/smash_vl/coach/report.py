"""Write a `SetCoachingSummary` as a Markdown or HTML brief, or as JSON for a language model.

Nothing is computed here: all formats repeat what `smash_vl.coach.analytics` found, and
every fact keeps its citation. The JSON also holds the rules a summarizer has to follow.
"""

from __future__ import annotations

import html
import json
import re
from dataclasses import fields, is_dataclass
from typing import Any

from smash_vl.coach.analytics import (
    INTENTS,
    SIDES,
    Citation,
    SetCoachingSummary,
    Statement,
    answer_question,
    cite_run,
    clock,
    describe_death,
    describe_run,
)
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
    cited = [*(g.citation for g in s.games), *deaths, *(r.citation for r in s.runs), *departures]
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


def _stage_section(s: SetCoachingSummary, max_spans: int) -> list[str]:
    games = [(g, g.stage_control) for g in s.games if g.stage_control]
    cfg = s.config.stage
    lines = ["", "## Stage control", ""]
    said, notes = answer_stage("stage_control", StageScope(None, s.counted, None), cfg)
    lines += [f"- {x}" for x in said]
    lines += [f"- *{n}*" for n in notes]
    rows = []
    for g, c in games:
        for side in SIDES:
            z = c.zones[side]
            share = z.share or {}
            rows.append(
                [g.game_index if g.in_totals else f"{g.game_index} (not counted)", side, _share(z.coverage)]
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
                    x.side,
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
                    x.side,
                    _SITUATION_NAMES[x.situation],
                    x.why,
                    x.citation.game_clock or clock(x.t),
                    _clip(x.citation),
                ]
                for x in losses
            ],
        )
    return lines


def format_coaching_markdown(summary: SetCoachingSummary, *, max_runs: int = 10) -> str:
    """A brief to read next to the video.

    Moments are given on the match clock (`6:24`) where the timer was read, and as a position
    in the video (`0:46.2`) where it was not. Clips are always positions in the video.
    """
    s = summary
    wins = {side: sum(g.winner == side for g in s.counted) for side in SIDES}
    unknown = len(s.counted) - sum(wins.values())
    lines = [
        f"# Coaching brief: `{s.vod_id}`",
        "",
        f"{len(s.counted)} games: left won {wins['left']}, right won {wins['right']}"
        + (f", {unknown} without a known winner." if unknown else ".")
        + (
            " Citations read `G<game> <match clock> [video <clip start>, <clip end>]`. The match clock is the timer on "
            "the screen and counts down, like `6:24`. A time with tenths, like `0:46.2`, is a position in the video."
            if _has_game_clock(s)
            else " Citations read `G<game> <video time> [clip start, clip end]`."
        )
        + " Left and right are screen sides.",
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
                g.winner or "unknown",
                f"{g.profiles['left'].stocks_lost} / {g.profiles['right'].stocks_lost}",
                f"{_share(lead['left'])} / {_share(lead['right'])}" if lead else NONE,
                NONE if g.comeback is None else f"yes, from {g.comeback_deficit} down" if g.comeback else "no",
            ]
        )
    lines += _table(
        ["Game", "Video", "Length", "Winner", "Stocks lost (L / R)", "Time ahead in stocks (L / R)", "Comeback"], rows
    )

    moments = _key_moments(s)
    if moments:
        lines += ["", "## Key moments", "", *(f"- {m}" for m in moments)]

    if s.stage_control.available:
        lines += _stage_section(s, max_runs)

    lines += ["", "## Stock losses", ""]
    rows = []
    for side, p in s.profiles.items():
        c = p.categories
        rows.append(
            [side, p.stocks_lost, f"{p.known} of {p.stocks_lost}", _pct(p.mean_death_pct), _pct(p.median_death_pct)]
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
                    d.side,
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
                    r.attacker_side,
                    r.victim_side,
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
        lines += ["", f"- {Statement('; '.join(totals), tuple(g.citation for g in s.counted))}"]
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
                lines.append(f"- {Statement(text, tuple(d.citation for d in p.departures))}")
        lines += [f"- {x}" for x in answer.statements]
        lines += [f"- *{n}*" for n in answer.notes]

    lines += ["", "## Data quality", ""]
    lines += _table(
        ["Game", "Timer", "Damage (L / R)", "Stocks (L / R)"],
        [
            [g.game_index, _share(g.coverage.timer)]
            + [f"{_share(x['left'])} / {_share(x['right'])}" for x in (g.coverage.damage, g.coverage.stocks)]
            for g in s.games
        ],
    )
    answer = answer_question(s, "coverage")
    skipped = [g for g in s.games if not g.in_totals]
    lines += ["", *(f"- {x}" for x in answer.statements)]
    lines += [f"- {Statement(f'game {g.game_index}: ' + '; '.join(g.coverage.issues), (g.citation,))}" for g in skipped]
    lines += [f"- *{n}*" for n in (*answer.notes, *CAVEATS)]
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
"""


def _inline(text: str) -> str:
    text = html.escape(text)
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    return re.sub(r"^\*(.+)\*$", r"<em>\1</em>", text)


def render_html(summary: SetCoachingSummary, *, max_runs: int = 10) -> str:
    """The Markdown brief as one HTML page that loads nothing else."""
    out: list[str] = []
    block = ""  # the open element: ul, table or nothing
    for line in format_coaching_markdown(summary, max_runs=max_runs).splitlines():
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
        elif line:
            out.append(f"<p>{_inline(line)}</p>")
        block = kind
    out += {"ul": ["</ul>"], "table": ["</table></div>"]}.get(block, [])
    head = f'<meta charset="utf-8"><title>Coaching brief: {html.escape(summary.vod_id)}</title><style>{_CSS}</style>'
    viewport = '<meta name="viewport" content="width=device-width, initial-scale=1">'
    return "\n".join(['<!doctype html>', '<html lang="en">', f"<head>{head}{viewport}</head>", "<body>", *out, "</body>", "</html>"]) + "\n"
