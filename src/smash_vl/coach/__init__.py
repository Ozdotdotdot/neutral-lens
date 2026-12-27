"""Grounded coaching analytics: every statement cites a game, a video time and a clip."""

from smash_vl.coach.analytics import (
    INTENTS,
    Answer,
    Citation,
    CoachConfig,
    DamageRun,
    GameCoachingSummary,
    LedgeProfile,
    SetAdaptationComparison,
    SetCoachingSummary,
    Statement,
    StockDeath,
    StockProfile,
    answer_question,
    load_vod,
    summarize_rows,
    summarize_vod,
)
from smash_vl.coach.report import format_coaching_json, format_coaching_markdown, to_dict

__all__ = [
    "INTENTS",
    "Answer",
    "Citation",
    "CoachConfig",
    "DamageRun",
    "GameCoachingSummary",
    "LedgeProfile",
    "SetAdaptationComparison",
    "SetCoachingSummary",
    "Statement",
    "StockDeath",
    "StockProfile",
    "answer_question",
    "format_coaching_json",
    "format_coaching_markdown",
    "load_vod",
    "summarize_rows",
    "summarize_vod",
    "to_dict",
]
