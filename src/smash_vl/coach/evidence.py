"""What every coaching fact is made of: a sentence, and the moments of the video that show it."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Side = Literal["left", "right"]
SIDES: tuple[Side, Side] = ("left", "right")


def clock(t: float) -> str:
    """Video time as `M:SS.s`, as in the stock-loss report."""
    tenths = int(round(max(0.0, t) * 10))
    return f"{tenths // 600}:{tenths % 600 // 10:02d}.{tenths % 10}"


@dataclass(frozen=True, slots=True)
class Citation:
    """Where to look: a moment in one game and the clip around it, in video seconds.

    `game_clock` is what the match timer on the screen read at `t`, such as `6:24`. It counts
    down, and is `None` where no timer reading is near.
    """

    game_index: int
    t: float
    clip_start: float
    clip_end: float
    kind: str  # stock_loss, damage_run, ledge_departure, stage_pressure or game
    game_clock: str | None = None

    def __str__(self) -> str:
        clip = f"{clock(self.clip_start)}, {clock(self.clip_end)}"
        if self.game_clock is not None:
            return f"G{self.game_index} {self.game_clock} [video {clip}]"
        return f"G{self.game_index} {clock(self.t)} [{clip}]"


def cite(game: int, t: float, start: float, end: float, kind: str, game_clock: str | None) -> Citation:
    return Citation(game, round(t, 3), round(max(0.0, start), 3), round(end, 3), kind, game_clock)


@dataclass(frozen=True, slots=True)
class Statement:
    text: str
    citations: tuple[Citation, ...]

    def __post_init__(self) -> None:
        if not self.citations:
            raise ValueError(f"statement without evidence: {self.text!r}")

    def __str__(self) -> str:
        return f"{self.text} ({'; '.join(map(str, self.citations))})"
