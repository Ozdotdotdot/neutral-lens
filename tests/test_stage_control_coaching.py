"""Synthetic tests for stage control in the coaching layer: no footage, no game assets."""

from __future__ import annotations

import gzip
import json
import re

import pytest

from smash_vl.coach import (
    INTENTS,
    SITUATIONS,
    STAGE_INTENTS,
    Citation,
    CoachConfig,
    StageControlConfig,
    answer_question,
    format_coaching_json,
    render_html,
    render_markdown,
    summarize_vod,
    to_dict,
)
from smash_vl.coach.stage_control import Place, zone_of
from smash_vl.dataset import GameSegment
from smash_vl.readers.ledge import LedgeDepartureEvent
from smash_vl.schema import Observation, StockLossEvent, write_jsonl

DT = 0.1
CFG = StageControlConfig()
CITED = re.compile(r"G\d+ \d+:\d\d(\.\d)? \[(video )?\d+:\d\d\.\d, \d+:\d\d\.\d\]")
CENTER, CORNER, OFF, LOW = (0.0, -0.1), (0.8, -0.1), (1.4, 0.0), (0.9, 0.4)


def row(field, t, value, side="global", status="ok", **meta):
    return Observation(
        frame=round(t * 60), t=round(t, 3), seen_since=None, screen_side=side, field=field, value=value,
        confidence=1.0, status=status, why="/home/someone/secret.mp4", model_version=f"{field}-v1+learned-ab12", meta=meta,
    )  # fmt: skip


def at(path, t):
    """`path` is `(from, place)` steps. A place is `(x, y)`, None (not seen) or "bubble"."""
    return [p for since, p in path if since <= t + 1e-9][-1]


def fighter(t, side, place, status="ok", **meta):
    if place is None:
        return row("fighter_pos", t, None, side, "unknown", **meta)
    x, y = (None, None) if place == "bubble" else place
    value = {"x": 1.0, "y": 1.0, "offscreen": place == "bubble", "stage_rel_x": x, "stage_rel_y": y}
    return row("fighter_pos", t, value, side, status, **meta)


class Match:
    """One game with a clock from 7:00. `damage` holds `(t, value)`, `losses` `(t, side)`, all from its start."""

    def __init__(self, left, right, *, length=40.0, damage=None, losses=(), index=1, start=0.0):
        self.paths, self.length, self.index, self.start = {"left": left, "right": right}, length, index, start
        self.damage, self.losses = damage or {}, sorted(losses)
        counts, self.events = {"left": 3, "right": 3}, []
        for t, side in self.losses:
            n = counts[side]
            counts[side] -= 1
            self.events.append(StockLossEvent(start + t, None, side, n, n - 1, 0.9, "loss-v1"))

    def times(self):
        return [round(i * DT, 3) for i in range(round(self.length / DT) + 1)]

    def hud(self):
        for now in self.times():
            t = self.start + now
            yield row("timer", t, int(420 - now))
            for side in ("left", "right"):
                lost = [k for k, s in self.losses if s == side and k <= now]
                yield row("stocks", t, 3 - len(lost), side)
                since = lost[-1] if lost else -9.0
                blank = now - since < 1.4
                value = ([v for k, v in self.damage.get(side, []) if since < k <= now] or [0])[-1]
                yield row("damage_pct", t, None if blank else value, side, "blank" if blank else "ok")

    def tracking(self):
        for now in self.times():
            t = self.start + now
            yield row("stage_ledges", t, {"deck_y": 400.0})
            for side, path in self.paths.items():
                yield fighter(t, side, at(path, now))

    def segment(self):
        end = self.start + self.length
        return GameSegment(
            self.index, "set", self.start, end, self.length, 420, 0, len(self.events),
            [e for e in self.events if e.screen_side == "left"], [e for e in self.events if e.screen_side == "right"],
            1.0, 1.0, 1.0, 1.0, 1.0, "game_end",
        )  # fmt: skip


def hang(t_grab, t_depart, side="left"):
    return LedgeDepartureEvent(t_grab, t_depart, t_depart + 2.5, side, "right", 0.5, "jump", "ko", None, None, 0.8, "ledge-v1")


@pytest.fixture
def coach(tmp_path):
    def run(*matches, ledge=None, config=None, tracking="observations", extra=None):
        folder = tmp_path / "set_01"
        folder.mkdir(exist_ok=True)
        tracks = [r for m in matches for r in m.tracking()] if extra is None else extra
        rows = [r for m in matches for r in m.hud()]
        if tracking == "observations":
            rows = sorted([*rows, *tracks], key=lambda r: r.t)
        elif tracking == "file":
            write_jsonl(folder / "tracking.jsonl", tracks)
        with gzip.open(folder / "observations.jsonl.gz", "wt", encoding="utf-8") as fh:
            fh.writelines(json.dumps(r.to_dict()) + "\n" for r in rows)
        write_jsonl(folder / "stock_losses.jsonl", [e for m in matches for e in m.events])
        write_jsonl(folder / "games.jsonl", [m.segment() for m in matches])
        if ledge is not None:
            write_jsonl(folder / "ledge_departures.jsonl", ledge)
        return summarize_vod(folder, config)

    return run


def still(place):
    return [(0, place)]


def texts(answer):
    return [s.text for s in answer.statements]


def assert_cited(statements):
    for s in statements:
        assert s.citations
        for c in s.citations:
            assert isinstance(c, Citation) and c.game_index >= 1 and c.kind
            assert c.clip_start <= c.t <= c.clip_end and re.fullmatch(r"\d+:\d\d", c.game_clock)


# ------------------------------------------------------------------------------- zones


@pytest.mark.parametrize(
    ("x", "y", "zone"),
    [
        (0.45, 0.0, "center_stage"), (-0.45, -0.9, "center_stage"), (0.46, 0.15, "mid_corner"), (-1.02, 0.0, "mid_corner"),
        (1.03, 0.0, "offstage"), (0.0, 0.16, "offstage"), (-1.03, -0.9, "offstage"),
    ],
)  # fmt: skip
def test_zone_limits(x, y, zone):
    assert zone_of(Place(x, y), CFG) == zone


def test_zone_breakdown_is_of_the_tracked_time(coach):
    left = [(0, CENTER), (10, CORNER), (15, OFF), (20, None)]
    g = coach(Match(left, still(LOW))).games[0].stage_control
    z = g.zones["left"]
    assert z.seconds == pytest.approx({"center_stage": 10, "mid_corner": 5, "offstage": 5})
    assert z.share == pytest.approx({"center_stage": 0.5, "mid_corner": 0.25, "offstage": 0.25})
    assert z.coverage == pytest.approx(0.5)
    assert g.zones["right"].share["offstage"] == 1


def test_only_real_places_count(coach):
    match = Match(still(CENTER), still(CENTER))
    rows = []
    for r in match.tracking():
        if r.field == "stage_ledges" and r.t >= 30:
            r = row("stage_ledges", r.t, None, status="unknown")  # a place relative to nothing
        elif r.screen_side == "left" and r.t < 10:
            r = fighter(r.t, "left", CENTER, "weak")  # a followed body is a place too
        elif r.screen_side == "left" and r.t < 20:
            r = fighter(r.t, "left", "bubble")
        elif r.screen_side == "left" and r.t < 30:
            r = fighter(r.t, "left", CENTER, "contradicts")
        rows.append(r)
    z = coach(match, extra=rows).games[0].stage_control.zones["left"]
    assert (z.coverage, z.tracked_s, z.offscreen_s) == (pytest.approx(0.25, abs=0.01), pytest.approx(10), pytest.approx(10))


def test_repeated_pictures_add_no_evidence(coach):
    match = Match(still(CENTER), still(CENTER))
    rows = [row(r.field, r.t, r.value, r.screen_side, r.status, duplicate_frame=r.t > 10) for r in match.tracking()]
    assert coach(match, extra=rows).games[0].stage_control.zones["left"].tracked_s == pytest.approx(10.25)


def test_coverage_counts_time_without_any_row(coach):
    match = Match(still(CENTER), still(CENTER))
    rows = [r for r in match.tracking() if r.t < 8]
    assert coach(match, extra=rows).games[0].stage_control.zones["left"].coverage == pytest.approx(0.2, abs=0.01)


def test_respawn_platform_is_not_center_stage(coach):
    s = coach(Match([(0, CORNER), (10.1, (0.0, -0.6)), (13, CORNER)], still(CENTER), losses=[(10, "left")]))
    z = s.games[0].stage_control.zones["left"]
    assert z.seconds["center_stage"] == 0 and z.coverage == pytest.approx(37 / 40, abs=0.01)


# --------------------------------------------------------------------- center-stage control


def test_center_control(coach):
    left = [(0, (0.0, 0.0)), (24, (-0.6, 0.0)), (32, (0.3, 0.0))]
    right = [(0, (0.5, 0.0)), (32, (-0.35, 0.0)), (36, OFF)]
    c = coach(Match(left, right)).games[0].stage_control.center
    # 24 s left closer, 8 s right closer by the margin exactly, 4 s within it, 4 s offstage.
    assert c.closer_s == pytest.approx({"left": 24, "right": 8, "even": 4})
    assert c.share == pytest.approx({"left": 24 / 36, "right": 8 / 36, "even": 4 / 36}, abs=1e-3)
    assert (c.leader, c.both_tracked_coverage) == ("left", 1.0)


def test_margin_is_inclusive_and_a_small_edge_is_even(coach):
    c = coach(Match(still((0.3, 0.0)), [(0, (0.4, 0.0)), (21, (0.2, 0.0))])).games[0].stage_control.center
    assert c.closer_s["even"] == 0 and c.leader is None and c.share
    s = coach(Match(still((0.3, 0.0)), [(0, (0.4, 0.0)), (21, (0.2, 0.0))]))
    assert "neither side controlled center stage" in texts(answer_question(s, "stage_control"))[0]


def test_center_statement(coach):
    s = coach(Match(still(CENTER), still(CORNER)))
    first = answer_question(s, "Who controlled center stage?").statements[0]
    assert first.text.startswith("left had the better stage control: closer to center for 100% of the 40 s (100% of play)")
    assert_cited([first])


# ------------------------------------------------------------------------ pressure stretches


def test_corner_stretch_with_damage_and_stock_loss(coach):
    left = [(0, CENTER), (10, CORNER), (14, None), (18, CENTER)]
    match = Match(left, still(CENTER), damage={"left": [(5, 20), (11, 32), (13, 50)]}, losses=[(15, "left")])
    s = coach(match)
    (x,) = s.games[0].stage_control.spans
    assert (x.side, x.kind, x.ledge, x.start_t, x.end_t) == ("left", "corner", "right", 10, 13.9)
    assert (x.damage_taken, x.ended_in_ko, x.ko_t) == (30, True, 15)
    assert (x.citation.game_clock, x.citation.kind, x.ko_citation.game_clock) == ("6:50", "stage_pressure", "6:45")
    said = answer_question(s, "Did left get cornered?")
    want = "left was stuck in the right corner for 3.9 s and took 30%, then lost the stock at 6:45"
    assert want in texts(said) and said.intent == "corner_pressure"
    assert_cited(said.statements)


def test_damage_belongs_to_a_stretch_until_shortly_after_it(coach):
    left = [(0, CENTER), (10, OFF), (12, CENTER)]
    for t, taken in ((9.95, 0), (10.5, 15), (13.3, 15), (13.6, 0)):
        (x,) = coach(Match(left, still(CENTER), damage={"left": [(t, 15)]})).games[0].stage_control.spans
        assert (x.kind, x.damage_taken) == ("offstage", taken), t


def test_no_hit_counts_for_two_stretches(coach):
    left = [(0, CENTER), (10, OFF), (12, CENTER), (12.8, CORNER), (15, CENTER)]
    s = coach(Match(left, still(CENTER), damage={"left": [(13, 15)]}))
    assert [x.damage_taken for x in s.games[0].stage_control.spans] == [0, 15]
    assert s.stage_control.pressure["left"].damage_taken == 15


def test_stretch_length_gap_and_corner_limits(coach):
    def spans(path, **k):
        return [(x.start_t, x.end_t) for x in coach(Match(path, still(CENTER), **k)).games[0].stage_control.spans]

    assert spans([(0, CENTER), (10, CORNER), (11.2, CENTER)]) == []  # seen for 1.1 s
    assert spans([(0, CENTER), (10, CORNER), (11.3, CENTER)]) == [(10, 11.2)]
    assert spans([(0, CENTER), (10, CORNER), (12, None), (12.4, CORNER), (14, CENTER)]) == [(10, 13.9)]
    assert spans([(0, CENTER), (10, CORNER), (12, None), (12.5, CORNER), (14, CENTER)]) == [(10, 11.9), (12.5, 13.9)]
    assert spans([(0, CENTER), (10, (0.54, 0.0)), (14, CENTER)]) == []  # toward the corner, not in it
    assert spans([(0, CENTER), (10, CORNER), (12, (-0.8, 0.0)), (14, CENTER)]) == [(10, 11.9), (12, 13.9)]


def test_unreadable_damage_is_not_zero_damage(coach):
    match = Match([(0, CENTER), (10, CORNER), (14, CENTER)], still(CENTER))
    hud = [r for r in match.hud() if not (r.field == "damage_pct" and 8 < r.t < 20)]
    match.hud = lambda: hud
    s = coach(match)
    assert s.games[0].stage_control.spans[0].damage_taken is None
    assert any("(damage not readable)" in x for x in texts(answer_question(s, "corner_pressure")))


def test_worst_stretch_comes_first(coach):
    left = [(0, CENTER), (5, CORNER), (12, CENTER), (15, CORNER), (17, CENTER), (20, OFF), (22, None), (26, CENTER)]
    s = coach(Match(left, still(CENTER), damage={"left": [(16, 25), (21, 30)]}, losses=[(23, "left")]))
    # The lost stock comes before the larger damage, and that before the longer stretch.
    lines = [x for x in render_markdown(s).splitlines() if re.match(r"\| 1 \| left \| (corner|offstage), ", x)]
    assert [x.split(" | ")[4] for x in lines] == ["5%", "25%", "0%"]
    assert "lost the stock at 6:37" in " ".join(texts(answer_question(s, "stage_control")))


# ------------------------------------------------------------------------ where stocks went


def situation(s, side="left"):
    return [x.situation for x in s.games[0].stage_control.situations if x.side == side]


@pytest.mark.parametrize(
    ("place", "ledge", "want"),
    [
        (OFF, [], "offstage_edgeguard"),
        (LOW, None, "offstage_edgeguard"),
        (CORNER, [], "corner_pressure"),
        (CENTER, [], "center_stage"),
        (None, [], "unknown"),
        ("bubble", [], "unknown"),
        ((0.5, 0.0), [], "unknown"),  # neither center nor corner
        (OFF, [hang(16, 17.6)], "ledge_trap"),
        (None, [hang(16, 17.6)], "ledge_trap"),  # the hang itself is evidence
        (OFF, [hang(16, 17.4)], "offstage_edgeguard"),  # too long before
        (OFF, [hang(16, 17.6, "right")], "offstage_edgeguard"),  # the other fighter
        (OFF, [hang(20.5, 21)], "offstage_edgeguard"),  # after the loss
    ],
)
def test_where_a_stock_was_lost(coach, place, ledge, want):
    s = coach(Match([(0, CENTER), (17, place), (20.1, CENTER)], still(CENTER), losses=[(20, "left")]), ledge=ledge)
    assert situation(s) == [want]
    assert s.stage_control.situations["left"] == {k: int(k == want) for k in SITUATIONS}
    answer = answer_question(s, "Where did left lose stocks?")
    assert answer.intent == "stock_situations" and answer.answered
    assert_cited(answer.statements)
    if want == "unknown":
        assert texts(answer)[0].startswith("where left lost this stock is unknown")


def test_sparse_tracking_before_a_loss_is_unknown(coach):
    for seen, want in ((0.6, "unknown"), (0.9, "offstage_edgeguard")):
        path = [(0, CENTER), (17, None), (18, OFF), (18 + seen, None), (24, CENTER)]
        s = coach(Match(path, still(CENTER), losses=[(20, "left")]))
        assert situation(s) == [want], seen
        assert s.games[0].stage_control.zones["left"].enough  # good coverage elsewhere does not help


def test_the_stock_before_says_nothing_about_this_one(coach):
    s = coach(Match([(0, OFF), (20.1, None)], still(CENTER), losses=[(20, "left"), (21.5, "left")]))
    assert situation(s) == ["offstage_edgeguard", "unknown"]


def test_pattern_over_several_stocks(coach):
    path = [(0, CENTER), (8, OFF), (10.1, None), (14, CENTER), (18, OFF), (20.1, None), (24, CENTER), (28, OFF), (30.1, None)]
    match = Match(path, still(CENTER), losses=[(10, "left"), (20, "left"), (30, "left")])
    s = coach(match, ledge=[hang(18, 19)])
    first = answer_question(s, "Which situation did left lose to?").statements[0]
    assert first.text == "left lost 3 of 3 tracked stocks offstage or at the ledge (6:50, 6:40, 6:30)"
    assert [c.t for c in first.citations] == [10, 20, 30] and all(c.kind == "stock_loss" for c in first.citations)
    s = coach(match, ledge=[])
    assert texts(answer_question(s, "stock_situations"))[0] == "left lost 3 of 3 tracked stocks offstage (6:50, 6:40, 6:30)"


def test_no_pattern_without_enough_placed_stocks(coach):
    path = [(0, CENTER), (8, OFF), (10.1, None), (24, CENTER), (28, CORNER), (30.1, CENTER)]
    s = coach(Match(path, still(CENTER), losses=[(10, "left"), (20, "left"), (30, "left")]))
    text = texts(answer_question(s, "stock_situations"))[0]
    assert text == "left lost 2 tracked stocks: 1 offstage (6:50), 1 in the corner (6:30); 1 more loss could not be placed"


def test_disputed_losses_are_not_placed(coach):
    match = Match(still(OFF), still(CENTER), losses=[(20, "left")])
    match.events[0].stocks_after = 0  # 3 -> 0 is not one stock
    assert coach(match).games[0].stage_control.situations == []


# --------------------------------------------------------------------------- honest coverage


def test_low_coverage_gives_no_verdict(coach):
    left = [(0, CORNER), (4, None), (17, OFF), (20.1, None)]  # 18% of the game
    s = coach(Match(left, still(CENTER), damage={"left": [(2, 30)]}, losses=[(20, "left")]))
    g = s.games[0].stage_control
    assert g.zones["left"].share is None and g.center.share is None and g.center.leader is None
    assert s.stage_control.pressure["left"] is None
    answer = answer_question(s, "How was the stage control?")
    said = " ".join(texts(answer))
    assert "better stage control" not in said and "left spent" not in said and "left was" not in said
    assert "right spent 100% of its tracked time at center stage" in said
    assert "left lost 1 tracked stock offstage (6:40)" in said  # that moment was tracked well
    assert any("No center-stage verdict" in n for n in answer.notes)
    assert any("known for only 18% of the game, and it takes 25%" in n for n in answer.notes)
    assert "| 1 | left | 18% | – | – | – | – |" in render_markdown(s)


def test_nothing_is_said_when_nobody_was_tracked(coach):
    s = coach(Match(still(None), still(None)))
    assert s.stage_control.available and s.games[0].stage_control.zones["left"].coverage == 0
    for intent in ("stage_control", "corner_pressure", "offstage"):
        answer = answer_question(s, intent)
        assert not answer.answered and answer.notes


def test_threshold_is_configurable(coach):
    match = Match([(0, CENTER), (4, None)], still(CORNER))
    assert coach(match).stage_control.center.leader is None
    s = coach(match, config=CoachConfig(stage=StageControlConfig(min_tracking_coverage=0.05)))
    assert s.stage_control.center.leader == "left"


def test_a_badly_tracked_game_does_not_change_the_set(coach):
    good = Match(still(CENTER), still(CORNER))
    bad = Match([(0, OFF), (4, None)], still(CENTER), index=2, start=60)
    s = coach(good, bad)
    z = s.stage_control.zones["left"]
    assert z.share["center_stage"] == 1 and z.coverage == pytest.approx(0.55, abs=0.01)
    answer = answer_question(s, "stage_control")
    assert [c.game_index for c in answer.statements[0].citations] == [1]
    assert any("for left in game 2" in n for n in answer.notes)


# --------------------------------------------------------------------- questions and reports


@pytest.fixture
def rich(coach):
    left = [(0, CENTER), (8, CORNER), (12, CENTER), (18, OFF), (20.1, None), (22, CENTER)]
    right = [(0, CORNER), (6, CENTER), (26, CORNER), (30.1, CENTER)]
    damage = {"left": [(9, 20), (19, 60)], "right": [(27, 90)]}
    return coach(Match(left, right, damage=damage, losses=[(20, "left"), (30, "right")]), ledge=[hang(3, 4)])


@pytest.mark.parametrize(
    ("question", "intent"),
    [
        ("Who had better stage control?", "stage_control"),
        ("Did I hold center stage?", "stage_control"),
        ("How often was left in the corner?", "corner_pressure"),
        ("What happened offstage?", "offstage"),
        ("Did left get edgeguarded?", "offstage"),
        ("Where did left lose stocks?", "stock_situations"),
        ("where did right lose stocks", "stock_situations"),
        ("Which situation do I lose to a lot?", "stock_situations"),
        ("When did left lose stocks?", "stock_losses"),
        ("What happened when left left the ledge?", "ledge_departures"),
        *((name, name) for name in (*INTENTS, *STAGE_INTENTS) if name != "won_vs_lost"),
    ],
)
def test_question_topics(rich, question, intent):
    answer = answer_question(rich, question)
    assert (answer.intent, answer.answered) == (intent, True)
    assert_cited(answer.statements)


def test_questions_about_one_side(rich):
    left = answer_question(rich, "Where did left lose stocks?")
    assert texts(left)[0] == "left lost 1 tracked stock offstage (6:40)" and not any("right lost" in x for x in texts(left))
    right = answer_question(rich, "Where did right lose stocks?")
    assert texts(right)[0] == "right lost 1 tracked stock in the corner (6:30)"
    by_right = answer_question(rich, "edgeguards by right")  # right's edgeguards are left offstage
    assert any(x.startswith("left was offstage by the right ledge") for x in texts(by_right))
    assert texts(answer_question(rich, "Did left get edgeguarded?")) == texts(by_right)
    assert not answer_question(rich, "stage control in game 4").answered


def test_markdown_and_html(rich):
    text = render_markdown(rich)
    assert text.index("## Key moments") < text.index("## Stage control") < text.index("## Stock losses")
    for part in ("Closer to center", "| 1 | left | offstage |", "| yes, 6:40 |", "place on the stage known for"):
        assert part in text
    bullets = [x for x in text.splitlines() if x.startswith("- ")]
    assert all(CITED.search(b) or b.startswith("- *") for b in bullets)
    page = render_html(rich)
    assert "<h2>Stage control</h2>" in page and "<th>Closer to center</th>" in page
    assert page.count("<table>") == page.count("</table>") == text.count("| --- |\n")
    assert page.count("<li>") == len(bullets) and "<script" not in page and "- *" not in page
    for private in ("/home", "secret", "http", ".mp4"):
        assert private not in text and private not in page and private not in format_coaching_json(rich)


def test_json(rich):
    data = json.loads(format_coaching_json(rich))
    assert set(data["facts"]) == {*INTENTS, *STAGE_INTENTS}
    assert data["stage_control"]["available"] and data["games"][0]["stage_control"]["situations"][0]["situation"] == "offstage_edgeguard"
    assert data["model_versions"]["fighter_pos"] == "fighter_pos-v1+learned-ab12"


def test_tracking_file_gives_the_same_result(coach):
    match = Match([(0, CENTER), (18, OFF), (20.1, None), (24, CENTER)], still(CORNER), losses=[(20, "left")])
    inside, apart = coach(match), coach(match, tracking="file")
    assert apart.stage_control == inside.stage_control and apart.stage_control.available
    assert apart.games[0].stage_control == inside.games[0].stage_control


def test_damaged_tracking_file_is_refused_without_its_content(coach):
    match = Match(still(CENTER), still(CENTER))
    with pytest.raises(ValueError, match=r"^tracking.jsonl line 2 is not a valid row$"):
        coach(match, tracking="file", extra=[fighter(5, "left", CENTER), fighter(4, "left", CENTER)])


# ------------------------------------------------------------------- sets without tracking


def test_set_without_tracking_is_as_before(coach):
    s = coach(Match([], [], losses=[(20, "left")]), tracking=None, extra=[])
    assert not s.stage_control.available and s.stage_control.why and s.games[0].stage_control is None
    data = to_dict(s)
    assert "stage_control" not in data and "stage" not in data["config"] and "stage_control" not in data["games"][0]
    assert set(data["facts"]) == set(INTENTS) and set(data["model_versions"]) == {"damage_pct", "stocks", "stock_losses"}
    assert "Stage control" not in render_markdown(s) and "Stage control" not in render_html(s)
    for question in (*STAGE_INTENTS, "Who had better stage control?", "What happened offstage?"):
        answer = answer_question(s, question)
        assert not answer.answered and answer.statements == [] and "no fighter_pos rows" in answer.notes[-1]
    # The stocks themselves are known, only not where they were lost.
    where = answer_question(s, "Where did left lose stocks?")
    assert where.intent == "stock_losses" and where.answered and "no fighter tracking" in where.notes[0]
    assert "stage_control" not in answer_question(s, "hello").notes[0]
