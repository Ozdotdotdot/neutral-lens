"""Synthetic tests for the grounded coaching layer: no footage, no game assets, no network."""

from __future__ import annotations

import gzip
import json
import re

import pytest

from smash_vl.coach import (
    INTENTS,
    Citation,
    CoachConfig,
    Statement,
    answer_question,
    format_coaching_json,
    format_coaching_markdown,
    load_vod,
    summarize_vod,
    to_dict,
)
from smash_vl.coach.analytics import SIDES, clock
from smash_vl.dataset import GameSegment, segment_games
from smash_vl.readers.ledge import LedgeDepartureEvent
from smash_vl.schema import Observation, StockLossEvent, write_jsonl

DT = 0.1
SHAKE_S = 0.3  # the number is unreadable this long after a hit
BLANK_S = 1.4  # and gone this long after a stock loss
CITED = re.compile(r"G\d+ \d+:\d\d\.\d \[\d+:\d\d\.\d, \d+:\d\d\.\d\]")


# ------------------------------------------------------------------------ synthetic sets


def obs(field, t, value, side="global", status="ok"):
    return Observation(
        frame=round(t * 60), t=round(t, 3), seen_since=None, screen_side=side, field=field, value=value,
        confidence=1.0, status=status, why="/home/someone/secret.mp4", model_version="test-v1", source_id="set",
    )  # fmt: skip


def ko(t, side, before=3, after=None):
    after = before - 1 if after is None and before is not None else after
    return StockLossEvent(t, None, side, before, after, 0.9, "loss-v1", evidence=["damage_blank", "/home/x/a.mp4"])


class Game:
    """One game. `damage` holds `(t, value)` per side and `losses` are `(t, side)`, both
    relative to the start. A new stock starts at 0 by itself. Without `timer` the match clock
    was never read, so every time is a position in the video."""

    def __init__(self, length, damage, losses, *, index=1, start=0.0, clock_start=420, reason="game_end", events=None, meta=None, timer=False):
        self.start, self.end, self.index = start, start + length, index
        self.damage, self.losses = damage, sorted(losses)
        self.clock_start, self.reason, self.meta, self.timer = clock_start, reason, meta or {}, timer
        left = {"left": 3, "right": 3}
        self.events = events
        if events is None:
            self.events = []
            for t, side in self.losses:
                self.events.append(ko(round(start + t, 3), side, left[side]))
                left[side] -= 1

    def observations(self):
        rows = []
        for i in range(round((self.end - self.start) / DT) + 1):
            now = round(i * DT, 3)
            t = self.start + now
            if self.timer:
                rows.append(obs("timer", t, int(self.clock_start - now)))
            for side in SIDES:
                lost = [k for k, s in self.losses if s == side and k <= now + 1e-9]
                rows.append(obs("stocks", t, 3 - len(lost), side))
                since = lost[-1] if lost else -1e9
                if now - since < BLANK_S - 1e-9:
                    rows.append(obs("damage_pct", t, None, side, "blank"))
                    continue
                steps = [(a, v) for a, v in self.damage.get(side, []) if since < a <= now + 1e-9]
                at, value = steps[-1] if steps else (-1e9, 0)
                hidden = value is None or now - at < SHAKE_S - 1e-9
                rows.append(obs("damage_pct", t, None if hidden else value, side, "unknown" if hidden else "ok"))
        return rows

    def segment(self):
        return GameSegment(
            game_index=self.index, source_id="set", start_t=self.start, end_t=self.end,
            duration_s=round(self.end - self.start, 3), timer_start_s=self.clock_start, timer_end_s=0,
            ko_count=len(self.events),
            ko_events_left=[e for e in self.events if e.screen_side == "left"],
            ko_events_right=[e for e in self.events if e.screen_side == "right"],
            timer_coverage=1.0, damage_coverage_left=0.95, damage_coverage_right=0.95,
            stocks_coverage_left=1.0, stocks_coverage_right=1.0, end_reason=self.reason, meta=self.meta,
        )  # fmt: skip


def save(folder, observations, losses, games, ledge=None):
    folder.mkdir(parents=True, exist_ok=True)
    with gzip.open(folder / "observations.jsonl.gz", "wt", encoding="utf-8") as fh:
        for row in observations:
            fh.write(json.dumps(row.to_dict()) + "\n")
    write_jsonl(folder / "stock_losses.jsonl", losses)
    write_jsonl(folder / "games.jsonl", games)
    if ledge is not None:
        write_jsonl(folder / "ledge_departures.jsonl", ledge)
    return folder


@pytest.fixture
def summarize(tmp_path):
    def run(*games, ledge=None, config=None):
        rows = [r for g in games for r in g.observations()]
        events = [e for g in games for e in g.events]
        folder = save(tmp_path / "set_01", rows, events, [g.segment() for g in games], ledge)
        return summarize_vod(folder, config)

    return run


def hits(t, *values, every=1.0):
    return [(round(t + i * every, 3), v) for i, v in enumerate(values)]


def left_wins(index=1, start=0.0, right_deaths=(50, 100, 140), length=100.0, left_death=100):
    """Left loses one stock, right loses all three at the given percentages."""
    a, b, c = right_deaths
    return Game(
        length,
        {"right": [(5, a), (25, b), (60, c)], "left": [(40, left_death)]},
        [(10, "right"), (30, "right"), (45, "left"), (length - 0.2, "right")],
        index=index, start=start,
    )  # fmt: skip


def right_wins(index=1, start=0.0, left_deaths=(60, 70, 140), length=60.0):
    a, b, c = left_deaths
    return Game(
        length,
        {"left": [(5, a), (20, b), (40, c)]},
        [(10, "left"), (25, "left"), (length - 0.2, "left")],
        index=index, start=start,
    )  # fmt: skip


def departure(t, side="left", option="roll", outcome="escaped_no_hit", **extra):
    values = dict(damage_taken_2s=0.0, damage_dealt_2s=0.0, confidence=0.8, model_version="ledge-v1") | extra
    return LedgeDepartureEvent(t - 1.0, t, t + 2.5, side, "left", 1.0, option, outcome, **values)


# ------------------------------------------------------------------------- stock losses


def test_death_percentages_and_categories(summarize):
    game = Game(
        100,
        {"left": [(5, 45), (30, 100), (60, 150)], "right": [(40, 130)]},
        [(8, "left"), (20, "right"), (33, "left"), (45, "right"), (99.8, "left")],
    )
    s = summarize(game)
    left, right = s.profiles["left"], s.profiles["right"]
    assert [(d.death_pct, d.category) for d in left.deaths] == [(45, "early_ko"), (100, "standard"), (150, "late_survival")]
    assert [(d.death_pct, d.category) for d in right.deaths] == [(0, "zero_or_sd"), (130, "standard")]
    assert (left.mean_death_pct, left.median_death_pct, left.known) == (98.3, 100, 3)
    assert left.categories == {"zero_or_sd": 0, "early_ko": 1, "standard": 1, "late_survival": 1, "unknown": 0}
    first = left.deaths[0]
    assert first.citation == Citation(1, 8, 4, 10, "stock_loss")
    assert str(first.citation) == "G1 0:08.0 [0:04.0, 0:10.0]"
    assert first.evidence == ["damage_blank"]  # free text from the rows is not passed on


@pytest.mark.parametrize(
    ("pct", "category"), [(10, "zero_or_sd"), (11, "early_ko"), (79, "early_ko"), (80, "standard"), (131, "late_survival")]
)
def test_category_limits(summarize, pct, category):
    s = summarize(Game(30, {"left": [(5, pct)]}, [(10, "left")]))
    assert s.profiles["left"].deaths[0].category == category


def test_unreadable_number_gives_no_death_percentage(summarize):
    game = Game(60, {"left": [(5, 60), (10, None), (32, None)]}, [(20, "left"), (40, "left")])
    first, second = summarize(game).profiles["left"].deaths
    assert first.death_pct is None and first.category == "unknown" and first.read_t is None
    assert "had not been readable for 10.1 s" in first.why_unknown
    assert second.death_pct is None  # the 0% of the new stock is too old; the 60% is another stock
    assert summarize(game).profiles["left"].mean_death_pct is None


def test_percentage_never_comes_from_the_stock_before(summarize):
    game = Game(40, {"left": [(5, 90), (11.2, None)]}, [(10, "left"), (12, "left")])
    first, second = summarize(game).profiles["left"].deaths
    assert first.death_pct == 90
    assert second.death_pct is None and "no damage number was confirmed" in second.why_unknown


def test_number_confirmed_just_after_the_loss_is_reported_apart(summarize, tmp_path):
    game = Game(40, {"left": [(5, 83)]}, [(10, "left")])
    rows = game.observations()
    rows = [obs("damage_pct", r.t, 85, "left") if r.field == "damage_pct" and r.screen_side == "left" and 10.1 < r.t < 10.4 else r for r in rows]  # fmt: skip
    s = summarize_vod(save(tmp_path / "v", rows, game.events, [game.segment()]))
    death = s.profiles["left"].deaths[0]
    assert (death.death_pct, death.later_pct) == (83, 85)


def test_lost_digit_is_neither_a_death_percentage_nor_a_run(summarize):
    dip = {"left": [(5, 95), (6, 122), (15, 27), (17, 127), (25, 27)]}
    s = summarize(Game(60, dip, [(30, "left")]))
    death = s.profiles["left"].deaths[0]
    assert death.death_pct is None and "fallen without a stock loss" in death.why_unknown
    assert all(r.damage_to <= 122 for r in s.runs)
    game = s.games[0]
    assert game.coverage.untrusted_damage_s["left"] == pytest.approx(2.4 + 5.1, abs=0.01)
    assert any("not used" in text for text in game.coverage.issues)


def test_short_dip_does_not_break_a_run(summarize):
    s = summarize(Game(60, {"left": [(10, 80), (11, 101), (12, 1), (12.6, 113)]}, []))
    assert [(r.damage_from, r.damage_to) for r in s.runs] == [(80, 113)]  # 0 -> 80 at once is no single hit
    assert s.games[0].coverage.unlocated_damage["left"] == 80


def test_small_drop_is_healing_and_ends_the_run(summarize):
    s = summarize(Game(60, {"left": [(10, 20), (11, 41), (12, 36), (13, 60), (14, 70)]}, []))
    assert [(r.damage_from, r.damage_to) for r in s.runs] == [(0, 41), (36, 70)]
    assert s.games[0].coverage.untrusted_damage_s["left"] == 0


# --------------------------------------------------------------------- disputed losses


def test_loss_is_disputed_when_the_old_number_comes_back(summarize):
    game = Game(60, {"left": [(5, 90), (20, None), (21, 90), (25, 99)]}, [(40, "left")], events=[ko(20, "left"), ko(40, "left")])
    s = summarize(game)
    assert [d.t for d in s.games[0].disputed] == [20]
    assert "from 90% to 90%" in s.games[0].disputed[0].why
    assert [d.death_pct for d in s.profiles["left"].deaths] == [99]


def test_impossible_and_repeated_counts_are_disputed(summarize):
    events = [ko(5, "right", 5, 3), ko(10, "right", 3), ko(20, "left", 3), ko(30, "left", 3)]
    s = summarize(Game(60, {}, [(5, "right"), (10, "right"), (20, "left"), (30, "left")], events=events))
    assert [(d.side, d.t) for d in s.games[0].disputed] == [("right", 5), ("left", 20), ("left", 30)]
    assert s.profiles["left"].stocks_lost == 0 and s.profiles["right"].stocks_lost == 1
    assert "disputed" in str(answer_question(s, "coverage"))


def test_loss_missing_from_the_event_table_is_not_used(tmp_path):
    game = left_wins()
    s = summarize_vod(save(tmp_path / "v", game.observations(), game.events[1:], [game.segment()]))
    assert "stock_losses.jsonl" in s.games[0].disputed[0].why
    assert s.games[0].winner is None


def test_losses_outside_every_game_are_counted_not_used(tmp_path):
    game = left_wins()
    s = summarize_vod(save(tmp_path / "v", game.observations(), [*game.events, ko(500, "left")], [game.segment()]))
    assert s.losses_outside_games == 1
    assert s.profiles["left"].stocks_lost == 1


# ------------------------------------------------------------------- outcomes and leads


def test_winner_lead_and_comeback(summarize):
    game = Game(100, {}, [(20, "left"), (40, "right"), (60, "right"), (99.8, "right")])
    g = summarize(game).games[0]
    assert g.winner == "left"
    assert g.lead_fraction == {"left": 0.4, "right": 0.2, "even": 0.4}
    assert (g.comeback, g.comeback_deficit, g.comeback_from.t) == (True, 1, 20)


def test_winner_who_was_never_behind_made_no_comeback(summarize):
    g = summarize(left_wins()).games[0]
    assert (g.winner, g.comeback, g.comeback_deficit, g.comeback_from) == ("left", False, 0, None)


def test_missing_last_stock_leaves_the_winner_unknown(summarize):
    s = summarize(Game(60, {}, [(20, "left"), (40, "left")], reason="gap"))
    g = s.games[0]
    assert g.winner is None and g.comeback is None
    assert g.lead_fraction["right"] == pytest.approx(0.667, abs=1e-3)
    assert "no side was seen losing all 3 stocks" in str(answer_question(s, "coverage"))


def test_play_after_the_last_stock_leaves_the_winner_unknown(summarize):
    g = summarize(Game(100, {}, [(10, "left"), (20, "left"), (30, "left")])).games[0]
    assert g.winner is None and "play went on" in g.outcome_why


def test_game_joined_late_has_no_lead(summarize):
    g = summarize(Game(60, {}, [(20, "left"), (59.8, "left")], events=[ko(20, "left", 2), ko(59.8, "left", 1)])).games[0]
    assert g.winner is None and g.lead_fraction is None


def test_replay_is_left_out_of_the_totals(summarize):
    replay = Game(20, {"right": hits(1, 20, 40, 60)}, [(10, "left")], index=2, start=120, clock_start=300)
    s = summarize(left_wins(), replay)
    assert [g.in_totals for g in s.games] == [True, False]
    assert s.profiles["left"].stocks_lost == 1 and all(r.game_index == 1 for r in s.runs)
    assert "2 (not counted)" in format_coaching_markdown(s)


# -------------------------------------------------------------------------- damage runs


def test_unanswered_run(summarize):
    s = summarize(Game(60, {"right": hits(10, 12, 25, 41)}, []))
    (run,) = s.runs
    assert (run.attacker_side, run.victim_side) == ("left", "right")
    assert (run.damage_dealt, run.damage_from, run.damage_to) == (41, 0, 41)
    assert (run.start_t, run.end_t) == (9.9, 12.3)  # last old number, first new one
    assert (run.clip_start, run.clip_end) == (7.9, 14.3)
    assert [h[1:] for h in run.hits] == [(0, 12), (12, 25), (25, 41)]
    assert not run.ended_in_ko and not run.ko_uncertain and run.attacker_damage_taken == 0


def test_run_that_ends_in_a_stock_loss(summarize):
    (run,) = summarize(Game(60, {"right": hits(10, 40, 80, 110)}, [(13, "right")])).runs
    assert run.ended_in_ko and run.ko_t == 13
    s = summarize(Game(60, {"right": hits(10, 40, 80, 110)}, [(17, "right")]))
    assert not s.runs[0].ended_in_ko  # more than 4 s after the last hit
    cited = answer_question(summarize(Game(60, {"right": hits(10, 40, 80, 110)}, [(13, "right")])), "biggest_runs")
    assert [c.kind for c in cited.statements[0].citations] == ["damage_run", "stock_loss"]


def test_hit_back_ends_the_run(summarize):
    s = summarize(Game(60, {"right": hits(10, 20, 40, 60, 80), "left": [(11.5, 5)]}, []))
    assert [(r.damage_from, r.damage_to) for r in s.runs] == [(0, 40), (40, 80)]
    assert not summarize(Game(60, {"right": hits(10, 15, 29, 44), "left": [(11.5, 9)]}, [])).runs


def test_a_chip_below_the_limit_does_not_end_the_run(summarize):
    (run,) = summarize(Game(60, {"right": hits(10, 20, 40, 60, 80), "left": [(11.5, 4)]}, [])).runs
    assert (run.damage_dealt, run.attacker_damage_taken) == (80, 4)


def test_trade_is_not_unanswered(summarize):
    assert not summarize(Game(60, {"right": [(10, 35)], "left": [(10, 12)]}, [])).runs


def test_gap_between_hits_is_configurable(summarize):
    game = Game(60, {"right": hits(10, 20, 40, every=5.0)}, [])
    assert not summarize(game).runs
    assert len(summarize(game, config=CoachConfig(run_max_gap_s=6.0)).runs) == 1


def test_run_below_the_minimum_is_not_reported(summarize):
    assert not summarize(Game(60, {"right": hits(10, 15, 29)}, [])).runs
    assert len(summarize(Game(60, {"right": hits(10, 15, 30)}, [])).runs) == 1


def test_run_does_not_cross_a_stock_loss(summarize):
    s = summarize(Game(60, {"right": [(10, 25), (13.6, 25)]}, [(11, "right")]))
    assert not s.runs
    attacker_died = Game(60, {"right": hits(10, 20, 40)}, [(10.5, "left")])
    assert not summarize(attacker_died).runs


def test_damage_found_after_a_blind_spell_is_in_no_run(summarize):
    s = summarize(Game(60, {"right": [(10, None), (15, 40)]}, []))
    assert not s.runs
    assert s.games[0].coverage.unlocated_damage["right"] == 40


def test_run_at_the_end_of_an_unfinished_game_is_uncertain(summarize):
    (run,) = summarize(Game(20, {"right": hits(16, 20, 40, 60)}, [], reason="gap")).runs
    assert not run.ended_in_ko and run.ko_uncertain


# --------------------------------------------------------------------------- adaptation


def test_won_against_lost(summarize):
    s = summarize(left_wins(1), right_wins(2, 200), left_wins(3, 400, right_deaths=(70, 90, 100), length=120))
    a = s.adaptation
    assert a.available and a.left_won.games == [1, 3] and a.right_won.games == [2]
    assert a.left_won.mean_death_pct == {"left": 100, "right": pytest.approx(91.7, abs=0.05)}
    assert a.right_won.mean_death_pct == {"left": 90, "right": None}
    assert a.death_pct_shift == {"left": 10, "right": None}
    assert a.early_kos_per_game_shift == {"left": -2, "right": 1}
    assert a.duration_shift_s == 50
    assert a.excluded == {}
    text = str(answer_question(s, "What changed between the games left won and lost?"))
    assert "a difference of +10 points" in text and "not why a game was won" in text


def test_largest_run_against_each_side_is_compared(summarize):
    first = left_wins(1)
    first.damage["left"] = hits(36, 20, 40, 60)
    second = right_wins(2, 200)
    second.damage["left"] = [*hits(5, 15, 32), (20, 70), (40, 140)]
    a = summarize(first, second).adaptation
    assert a.left_won.largest_run_against["left"].damage_dealt == 60
    assert a.right_won.largest_run_against["left"].damage_dealt == 32
    assert a.largest_run_shift["left"] == 28


def test_no_shift_when_a_percentage_is_missing(summarize):
    game = right_wins(2, 200)
    game.damage["left"][0] = (5, None)
    a = summarize(left_wins(1), game).adaptation
    assert a.available and a.right_won.known_deaths["left"] == 2
    assert a.death_pct_shift["left"] is None and a.early_kos_per_game_shift["left"] is None


def test_comparison_needs_games_won_by_both(summarize):
    s = summarize(left_wins(1), left_wins(2, 200), Game(60, {}, [(20, "left")], index=3, start=400))
    a = s.adaptation
    assert not a.available and "left won every game" in a.why and list(a.excluded) == [3]
    answer = answer_question(s, "won_vs_lost")
    assert not answer.answered and answer.statements == [] and "Nothing to compare" in answer.notes[0]


# -------------------------------------------------------------------------------- ledge


def test_set_without_ledge_rows(summarize):
    s = summarize(left_wins())
    answer = answer_question(s, "What happened the last three times I left the ledge?")
    assert s.ledge is None and not answer.answered and answer.statements == []


def test_ledge_departures(summarize):
    rows = [
        departure(20, option="roll", outcome="hit_taken", damage_taken_2s=12.0),
        departure(35, option="jump"),
        departure(50, option="roll", outcome="ko"),
        departure(70, option="unknown", outcome="interrupted_clip"),
        departure(55, "right", "normal_getup", "hit_dealt"),
        departure(500),
    ]
    s = summarize(left_wins(), ledge=rows)
    left = s.ledge["left"]
    assert (left.options["roll"], left.options["jump"], left.options["unknown"], left.options["getup_attack"]) == (2, 1, 1, 0)
    assert (left.punished, left.decided, left.punish_rate) == (2, 3, 0.667)
    assert left.departures[0].citation == Citation(1, 20, 17, 22, "ledge_departure")
    assert s.ledge["right"].punish_rate == 0 and s.ledge_outside_games == 1

    answer = answer_question(s, "What happened the last three times left left the ledge?")
    assert [x.citations[0].t for x in answer.statements[:3]] == [35, 50, 70]
    rolls = answer_question(s, "How often does left get punished for rolling from the ledge?")
    assert "after 2 of 2 departures" in rolls.statements[-1].text
    assert "67% (2 of 3)" in format_coaching_markdown(s)


def test_empty_ledge_file_is_not_a_missing_one(summarize):
    s = summarize(left_wins(), ledge=[])
    assert s.ledge["left"].departures == [] and s.ledge["left"].punish_rate is None
    assert answer_question(s, "ledge_departures").answered


# ---------------------------------------------------------------------------- questions


@pytest.fixture
def rich(summarize):
    first = left_wins(1)
    first.damage["right"] = [*hits(3, 20, 35, 50), (25, 100), (60, 140)]
    return summarize(first, right_wins(2, 200), ledge=[departure(20), departure(230, "right", outcome="hit_taken")])


@pytest.mark.parametrize(
    ("question", "intent"),
    [
        ("When did I lose my stocks?", "stock_losses"),
        ("list every KO", "stock_losses"),
        ("Why did left lose game 2?", "stock_losses"),
        ("Which stocks did left lose early?", "early_kos"),
        ("What were the biggest combos?", "biggest_runs"),
        ("when was right at a disadvantage", "biggest_runs"),
        ("What changed between games won vs. lost?", "won_vs_lost"),
        ("How did my wins differ from my losses?", "won_vs_lost"),
        ("What happened the last 3 times I left the ledge?", "ledge_departures"),
        ("Were there any comebacks?", "stock_lead"),
        ("What data is missing?", "coverage"),
        *((name, name) for name in INTENTS),
    ],
)
def test_question_topics(rich, question, intent):
    answer = answer_question(rich, question)
    assert answer.intent == intent and answer.answered
    assert answer == answer_question(rich, question)
    assert all(CITED.search(str(s)) for s in answer.statements)


def deaths(answer):
    return [s.citations[0].t for s in answer.statements if s.text.split()[1:4] == ["lost", "a", "stock"]]


def test_question_filters(rich):
    assert deaths(answer_question(rich, "When did right lose stocks?")) == [10, 30, 99.8]
    assert deaths(answer_question(rich, "When did left lose stocks in game 2?")) == [210, 225, 259.8]
    assert deaths(answer_question(rich, "the last two stocks lost")) == [225, 259.8]
    assert deaths(answer_question(rich, "What KOs did left get?")) == [10, 30, 99.8]  # left took them
    assert len(deaths(answer_question(rich, "When did I lose stocks right before the end?"))) == 7
    runs = answer_question(rich, "biggest runs by left")
    assert runs.statements and all("while left took" in s.text for s in runs.statements)
    assert "Read as damage by left." in runs.notes


def test_what_cannot_be_answered_is_not_answered(rich):
    for question in ("What character is he playing?", "", "hello"):
        answer = answer_question(rich, question)
        assert (answer.intent, answer.answered, answer.statements) == (None, False, [])
    missing = answer_question(rich, "stocks lost in game 9")
    assert not missing.answered and "no game 9" in missing.notes[0]
    why = answer_question(rich, "Why do I die early, and what should I press?")
    assert any("do not show causes" in n for n in why.notes)
    assert any("do not say which side you are" in n for n in why.notes)


def test_statement_needs_evidence():
    with pytest.raises(ValueError, match="without evidence"):
        Statement("left always rolls", ())


# ------------------------------------------------------------------- reports and privacy


def test_markdown(rich):
    text = format_coaching_markdown(rich)
    for part in ("# Coaching brief: `set_01`", "## Key moments", "## Games won against games lost", "## Data quality"):
        assert part in text
    assert "| 1 | right | 3 -> 2 | 50% | early_ko | 0:10.0 | [0:06.0, 0:12.0] |" in text
    # Every bullet is either a cited statement or a caveat in italics.
    bullets = [line for line in text.splitlines() if line.startswith("- ")]
    assert bullets and all(CITED.search(b) or b.startswith("- *") for b in bullets)


def test_json(rich):
    data = json.loads(format_coaching_json(rich))
    assert data == json.loads(json.dumps(to_dict(rich)))
    assert data["vod_id"] == "set_01" and set(data["facts"]) == set(INTENTS)
    for fact in data["facts"].values():
        for s in fact["statements"]:
            assert s["citations"] and all({"game_index", "t", "clip_start", "clip_end", "label"} <= set(c) for c in s["citations"])
    assert data["games"][0]["profiles"]["right"]["deaths"][0]["death_pct"] == 50


def test_outputs_hold_no_paths_or_urls(tmp_path):
    game = left_wins(1)
    game.meta = {"note": "https://example.com/watch?v=1", "discarded": [{"why": "/home/someone/x.mp4"}]}
    ledge = [departure(20, model_version="https://example.com/m", meta={"file": "/home/someone/x.mp4"})]
    folder = save(tmp_path / "set_01", game.observations(), game.events, [game.segment()], ledge)
    (folder / "vod_meta.json").write_text(json.dumps({"error": "/home/someone/Player Name.mp4"}))
    s = summarize_vod(folder)
    for text in (format_coaching_markdown(s), format_coaching_json(s), repr(s)):
        for private in ("http", "example.com", "/home", ".mp4", "someone", "Player", str(tmp_path)):
            assert private not in text


def test_errors_hold_no_paths(tmp_path):
    folder = save(tmp_path / "v", [], [], [])
    (folder / "games.jsonl").write_text('{"file": "/home/someone/x.mp4"}\n')
    with pytest.raises(ValueError, match="games.jsonl line 1 is not a valid row") as err:
        load_vod(folder)
    assert "someone" not in str(err.value)
    (folder / "games.jsonl").unlink()
    with pytest.raises(FileNotFoundError) as missing:
        load_vod(folder)
    assert str(tmp_path) not in str(missing.value)
    with pytest.raises(ValueError, match="vod_id"):
        load_vod(folder, vod_id="a/b")


def test_damaged_observations_are_refused(tmp_path):
    game = left_wins()
    folder = save(tmp_path / "v", game.observations()[::-1], game.events, [game.segment()])
    with pytest.raises(ValueError, match="out of order"):
        load_vod(folder)


def test_set_without_games(tmp_path):
    s = summarize_vod(save(tmp_path / "v", [], [], []))
    assert not any(answer_question(s, name).answered for name in INTENTS)
    assert "0 games" in format_coaching_markdown(s)


def test_games_from_the_real_segmenter(tmp_path):
    game = left_wins()
    game.timer = True
    rows = [*game.observations(), *(obs("game_end", 100.0 + i * DT, True) for i in range(1, 8))]
    games = segment_games(rows, game.events)
    s = summarize_vod(save(tmp_path / "v", rows, game.events, games))
    assert [g.winner for g in s.games] == ["left"]
    assert [d.death_pct for d in s.profiles["right"].deaths] == [50, 100, 140]


def test_clock_text_rounds_up_to_the_next_minute():
    assert [clock(t) for t in (0, 59.96, 61.25, 3725.0)] == ["0:00.0", "1:00.0", "1:01.2", "62:05.0"]


# --------------------------------------------------------------------------- match clock


def test_citation_shows_the_match_clock_when_it_is_known():
    assert str(Citation(1, 46.2, 42.2, 48.2, "stock_loss", "6:24")) == "G1 6:24 [video 0:42.2, 0:48.2]"
    assert str(Citation(1, 46.2, 42.2, 48.2, "stock_loss")) == "G1 0:46.2 [0:42.2, 0:48.2]"


def test_match_clock_in_every_kind_of_citation(summarize):
    game = Game(60, {"right": hits(10, 40, 80, 110)}, [(13, "right")], start=100, timer=True)
    s = summarize(game, ledge=[departure(120)])
    assert s.games[0].citation.game_clock == "7:00"
    death = s.profiles["right"].deaths[0]
    assert str(death.citation) == "G1 6:47 [video 1:49.0, 1:55.0]"
    assert death.citation.t == 113  # the position in the video is still there
    (run,) = s.runs
    assert (run.game_clock, run.ko_game_clock, run.citation.game_clock) == ("6:50", "6:47", "6:50")
    text = str(answer_question(s, "biggest_runs"))
    assert "right lost the stock at 6:47 (G1 6:50 [video 1:47.9, 1:54.3]; G1 6:47 [video 1:49.0, 1:55.0])" in text
    assert s.ledge["left"].departures[0].citation.game_clock == "6:40"


def test_match_clock_in_the_reports(summarize):
    s = summarize(Game(60, {"right": hits(10, 40, 80, 110)}, [(13, "right")], timer=True))
    text = format_coaching_markdown(s)
    assert "`G<game> <match clock> [video <clip start>, <clip end>]`" in text and "counts down" in text
    assert "| 1 | right | 3 -> 2 | 110% | standard | 6:47 | [0:09.0, 0:15.0] |" in text
    assert "| 1 | left | right | +110% | 0% -> 110% | 0% | yes, 6:47 | 6:50 | [0:07.9, 0:14.3] |" in text
    (cited,) = to_dict(s)["facts"]["stock_losses"]["statements"][0]["citations"]
    assert (cited["game_clock"], cited["t"], cited["label"]) == ("6:47", 13, "G1 6:47 [video 0:09.0, 0:15.0]")


def test_video_time_where_the_match_clock_was_not_read(tmp_path):
    """Only confirmed readings near the moment and inside the same game count."""
    first = Game(60, {"left": [(5, 90), (30, 100)]}, [(10, "left"), (40, "left")], timer=True)
    second = Game(60, {"left": [(0.5, 90)]}, [(1, "left")], index=2, start=61, timer=True)
    rows = []
    for row in [*first.observations(), *second.observations()]:
        if row.field == "timer" and (35 < row.t < 45 or 61 <= row.t < 70):
            row = obs("timer", row.t, 99, status="weak")
        rows.append(row)
    folder = save(tmp_path / "v", rows, [*first.events, *second.events], [first.segment(), second.segment()])
    s = summarize_vod(folder)
    assert [d.citation.game_clock for g in s.games for d in g.profiles["left"].deaths] == ["6:50", None, None]
    text = format_coaching_markdown(s)
    assert "| 100% | standard | 0:40.0 | [0:36.0, 0:42.0] |" in text
    assert "| 90% | standard | 6:50 | [0:06.0, 0:12.0] |" in text
    assert "1:39" not in text


def test_report_without_a_match_clock_does_not_mention_one(rich):
    text = format_coaching_markdown(rich)
    assert "Citations read `G<game> <video time> [clip start, clip end]`" in text and "match clock" not in text
