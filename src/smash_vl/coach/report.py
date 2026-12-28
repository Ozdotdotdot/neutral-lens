"""Write a `SetCoachingSummary` as a Markdown brief or as JSON for a language model.

Nothing is computed here: both formats repeat what `smash_vl.coach.analytics` found, and
every fact keeps its citation. The JSON also holds the rules a summarizer has to follow.
"""

from __future__ import annotations

import json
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
    """The whole summary as plain JSON types, plus the cited `facts` of every topic."""
    facts = {}
    for intent in INTENTS:
        answer = answer_question(summary, intent)
        facts[intent] = {"statements": _plain(answer.statements), "notes": answer.notes}
    return {
        "report_version": REPORT_VERSION,
        "grounding_rules": list(GROUNDING_RULES),
        "caveats": list(CAVEATS),
        "facts": facts,
        **_plain(summary),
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
