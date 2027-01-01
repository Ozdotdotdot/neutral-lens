"""Synthetic unit tests for Pillar 1 Neutral Openings & Punish-Game analytics and display-only side labels.

No real footage, no game assets, no network.
"""

from __future__ import annotations

import gzip
import json
import re

import pytest
from test_analyze_cli import _make_full_models, _make_one_game_video
from test_coach import Game, hits, left_wins, save
from test_stage_control_coaching import CENTER, CORNER, LOW, OFF, Match, hang, still

from smash_vl import cli
from smash_vl.coach import (
    INTENTS,
    NEUTRAL_ZONES,
    CoachConfig,
    NeutralConfig,
    answer_question,
    apply_side_names,
    format_answer,
    format_coaching_json,
    format_coaching_markdown,
    render_html,
    summarize_vod,
    to_dict,
)
from smash_vl.schema import write_jsonl

CITED = re.compile(r"G\d+ \d+:\d\d(\.\d)? \[(video )?\d+:\d\d\.\d, \d+:\d\d\.\d\]")


def _build_vod(tmp_path, *games, name="set_neutral", ledge=None, config=None):
    rows = [r for g in games for r in g.observations()]
    events = [e for g in games for e in g.events]
    folder = save(tmp_path / name, rows, events, [g.segment() for g in games], ledge)
    return folder, summarize_vod(folder, config)


def _build_tracked_vod(tmp_path, *matches, name="set_tracked", ledge=None, config=None):
    folder = tmp_path / name
    folder.mkdir(parents=True, exist_ok=True)
    rows = sorted([r for m in matches for r in (*m.hud(), *m.tracking())], key=lambda r: r.t)
    with gzip.open(folder / "observations.jsonl.gz", "wt", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r.to_dict()) + "\n" for r in rows)
    write_jsonl(folder / "stock_losses.jsonl", [e for m in matches for e in m.events])
    write_jsonl(folder / "games.jsonl", [m.segment() for m in matches])
    if ledge is not None:
        write_jsonl(folder / "ledge_departures.jsonl", ledge)
    return folder, summarize_vod(folder, config)


# ------------------------------------------------------------------ core state machine


def test_solo_openings_and_1pct_jitter_ignored(tmp_path):
    # 1% jitter on left at t=2 should be ignored; real openings at t=5 (left wins), t=10 (right wins).
    game = Game(
        40,
        {
            "left": [(2.0, 1), (10.0, 15)],  # 0->1 ignored; 1->15 (+14) is right's opening
            "right": [(5.0, 12)],  # 0->12 (+12) is left's opening
        },
        [],
        timer=True,
    )
    _, s = _build_vod(tmp_path, game)
    n = s.games[0].neutral
    assert n is not None and n.coverage_ok
    assert [(o.winner, o.damage_dealt, o.hits, o.converted_to_ko) for o in n.openings] == [
        ("left", 12, 1, False),
        ("right", 14, 1, False),
    ]
    assert n.total_openings == 2 and n.trades == 0
    assert n.sides["left"].openings_won == 1 and n.sides["left"].neutral_win_share == pytest.approx(0.5)
    assert n.sides["right"].openings_won == 1 and n.sides["right"].neutral_win_share == pytest.approx(0.5)
    assert n.openings[0].game_clock == "6:55"
    assert n.openings[0].citation.kind == "neutral_opening"
    assert n.openings[0].zone == "unknown"


def test_multi_hit_punish_extension_vs_new_opening(tmp_path):
    # Left hits right at t=5, 7.5 (+2.5s <= 3.0s extends), 10.0 (+2.5s <= 3.0s extends) -> 1 opening, 3 hits, +36%.
    # Then left hits again at t=13.5 (+3.5s > 3.0s) -> NEW neutral opening, 1 hit, +10%.
    game = Game(
        40,
        {"right": [(5.0, 12), (7.5, 24), (10.0, 36), (13.5, 46)]},
        [],
    )
    _, s = _build_vod(tmp_path, game)
    openings = s.neutral.openings
    assert [(o.winner, o.damage_dealt, o.hits) for o in openings] == [
        ("left", 36, 3),
        ("left", 10, 1),
    ]
    lp = s.neutral.sides["left"]
    assert (lp.openings_won, lp.total_damage, lp.mean_damage_per_opening, lp.median_damage_per_opening) == (
        2,
        46,
        23.0,
        23.0,
    )
    assert lp.neutral_win_share == pytest.approx(1.0)
    assert s.neutral.sides["right"].openings_won == 0
    assert s.neutral.sides["right"].mean_damage_per_opening is None


def test_counter_hit_ends_punish_and_requires_reset_for_new_opening(tmp_path):
    # Left wins neutral at t=5.0 (+12%).
    # Right counter-hits at t=6.2 (1.2s < 2.0s reset): ends left's punish, NOT a neutral opening for right!
    # Left hits back at t=7.4 (1.2s < 2.0s): still scramble, NOT a neutral opening!
    # Clean gap of 2.5s -> Right hits at t=9.9 (>= 2.0s reset): NEW neutral opening for right (+15%)!
    game = Game(
        40,
        {
            "right": [(5.0, 12), (7.4, 22)],
            "left": [(6.2, 10), (9.9, 25)],
        },
        [],
    )
    _, s = _build_vod(tmp_path, game)
    assert [(o.winner, o.damage_dealt, o.hits) for o in s.neutral.openings] == [
        ("left", 12, 1),
        ("right", 15, 1),
    ]


def test_opponent_hit_after_reset_starts_new_opening(tmp_path):
    # Left wins neutral at t=5.0 (+10%).
    # 2.2s later (>= 2.0s reset, even though <= 3.0s extend_s), RIGHT lands a hit -> clean reset, right wins opening!
    game = Game(
        40,
        {"right": [(5.0, 10)], "left": [(7.2, 18)]},
        [],
    )
    _, s = _build_vod(tmp_path, game)
    assert [(o.winner, o.damage_dealt) for o in s.neutral.openings] == [("left", 10), ("right", 18)]


def test_simultaneous_trade_classified_honestly(tmp_path):
    # t=5.0 and t=5.2 (0.2s <= 0.25s) -> classified as "trade" (neither side gets a solo neutral win).
    # t=10.0 and t=10.4 (0.4s > 0.25s) -> left wins neutral at 10.0, right counter-hits at 10.4 (ends punish).
    # t=15.0 -> right wins solo neutral opening.
    game = Game(
        40,
        {
            "right": [(5.0, 10), (10.0, 24)],
            "left": [(5.2, 8), (10.4, 15), (15.0, 35)],
        },
        [],
    )
    _, s = _build_vod(tmp_path, game)
    assert [(o.winner, o.damage_dealt, o.hits) for o in s.neutral.openings] == [
        ("trade", 18, 2),
        ("left", 14, 1),
        ("right", 20, 1),
    ]
    assert s.neutral.trades == 1
    assert s.neutral.total_openings == 2
    assert s.neutral.sides["left"].neutral_win_share == pytest.approx(0.5)
    assert s.neutral.sides["right"].neutral_win_share == pytest.approx(0.5)
    assert not s.neutral.openings[0].converted_to_ko


def test_ko_conversion_and_post_ko_respawn_reset(tmp_path):
    # Opening 1: Left hits right at t=5.0 (+20), t=6.5 (+25); right loses stock at t=8.5 (within 3.0s) -> converted_to_ko=True!
    # Stock loss resets neutral -> right respawns (~1.4s blank) and hits left at t=10.2 -> clean new opening for right!
    # Opening 3: Left hits right at t=16.0 (+30), right loses stock at t=21.0 (> 3.0s after) -> converted_to_ko=False!
    game = Game(
        40,
        {
            "right": [(5.0, 20), (6.5, 45), (16.0, 30)],
            "left": [(10.2, 18)],
        },
        [(8.5, "right"), (21.0, "right")],
        timer=True,
    )
    _, s = _build_vod(tmp_path, game)
    openings = s.neutral.openings
    assert [(o.winner, o.damage_dealt, o.hits, o.converted_to_ko) for o in openings] == [
        ("left", 45, 2, True),
        ("right", 18, 1, False),
        ("left", 30, 1, False),
    ]
    assert openings[0].ko_t == pytest.approx(8.5)
    assert openings[0].ko_game_clock == "6:52" or openings[0].ko_game_clock == "6:51"
    assert openings[0].ko_citation is not None and openings[0].ko_citation.kind == "stock_loss"
    lp = s.neutral.sides["left"]
    assert lp.ko_conversions == 1
    assert lp.ko_conversion_rate == pytest.approx(0.5)


def test_counter_hit_before_ko_prevents_false_conversion(tmp_path):
    # Left hits right at t=5.0, right counter-hits left at t=6.0, then right dies at t=7.0 -> left's punish was broken at 6.0!
    game = Game(
        30,
        {"right": [(5.0, 25)], "left": [(6.0, 10)]},
        [(7.0, "right")],
    )
    _, s = _build_vod(tmp_path, game)
    assert len(s.neutral.openings) == 1
    assert s.neutral.openings[0].winner == "left"
    assert s.neutral.openings[0].converted_to_ko is False


def test_attacker_sd_ends_punish_without_conversion(tmp_path):
    # Left hits right at t=5.0, left loses stock at t=6.0, right loses stock at t=7.0 -> attacker died first -> no KO conversion.
    game = Game(
        30,
        {"right": [(5.0, 25)]},
        [(6.0, "left"), (7.0, "right")],
    )
    _, s = _build_vod(tmp_path, game)
    assert len(s.neutral.openings) == 1
    assert s.neutral.openings[0].converted_to_ko is False


# ------------------------------------------------------------------ M3 stage-zone attribution


def test_m3_zone_attribution_center_corner_offstage_and_unknown(tmp_path):
    # Left moves through center (0..10), corner (10..20), offstage (20..30), then untracked (30..40).
    left_path = [(0, CENTER), (10, CORNER), (20, LOW), (30, None)]
    right_path = [(0, CENTER), (10, CORNER), (20, OFF), (30, None)]
    match = Match(
        left_path,
        right_path,
        length=40.0,
        damage={
            "right": [(5.0, 15), (15.0, 30), (25.0, 45), (35.0, 60)],
        },
    )
    _, s = _build_tracked_vod(tmp_path, match)
    assert s.neutral.zone_tracking_available is True
    assert [o.zone for o in s.neutral.openings] == ["center_stage", "corner", "offstage", "unknown"]
    assert s.neutral.sides["left"].by_zone == {
        "center_stage": 1,
        "corner": 1,
        "offstage": 1,
        "unknown": 1,
    }
    assert tuple(s.neutral.sides["left"].by_zone) == NEUTRAL_ZONES

    ans = answer_question(s, "who won neutral?")
    assert any("neutral openings by stage zone: 1 center stage, 1 corner, 1 offstage; 1 unknown" in st.text for st in ans.statements)


def test_m3_low_tracking_coverage_abstains_zone_to_unknown(tmp_path):
    # Only 15% tracked (< 25% min_tracking_coverage) -> zone must remain "unknown" and zone_tracking_available False.
    left_path = [(0, CENTER), (6.0, None)]
    right_path = [(0, CORNER), (6.0, None)]
    match = Match(
        left_path,
        right_path,
        length=40.0,
        damage={"right": [(3.0, 15), (15.0, 30)]},
    )
    _, s = _build_tracked_vod(tmp_path, match)
    assert s.neutral.zone_tracking_available is False
    assert [o.zone for o in s.neutral.openings] == ["unknown", "unknown"]


# ------------------------------------------------------------------ honest damage coverage gating


def test_low_damage_coverage_abstains_from_win_share(tmp_path):
    game = Game(40, {"right": [(5.0, 15), (12.0, 30)], "left": [(20.0, 12)]}, [])
    seg = game.segment()
    seg.damage_coverage_left = 0.35
    seg.damage_coverage_right = 0.92
    folder = save(tmp_path / "low_cov", game.observations(), game.events, [seg])
    s = summarize_vod(folder)

    gn = s.games[0].neutral
    assert gn is not None and gn.coverage_ok is False
    assert gn.sides["left"].neutral_win_share is None
    assert gn.sides["right"].neutral_win_share is None
    assert any("Low damage coverage in game 1 (left 35%, right 92%; minimum 50%)" in note for note in gn.notes)

    assert s.neutral.coverage_ok is False
    assert s.neutral.sides["left"].neutral_win_share is None
    ans = answer_question(s, "who won neutral?")
    assert not ans.answered and ans.statements == []
    assert any("Low damage coverage" in n for n in ans.notes)
    md = format_coaching_markdown(s)
    assert "## Neutral & punish game" in md
    assert "Low damage coverage in game 1" in md


def test_low_coverage_game_excluded_from_set_totals_while_good_game_kept(tmp_path):
    g1 = Game(40, {"right": [(5.0, 20), (15.0, 35)]}, [], index=1, start=0.0)
    g2 = Game(40, {"left": [(5.0, 20), (15.0, 35), (25.0, 50)]}, [], index=2, start=50.0)
    seg1, seg2 = g1.segment(), g2.segment()
    seg2.damage_coverage_right = 0.20  # below 50%
    rows = [*g1.observations(), *g2.observations()]
    folder = save(tmp_path / "mixed_cov", rows, [], [seg1, seg2])
    s = summarize_vod(folder)

    assert s.neutral.games_counted == 2 and s.neutral.games_with_coverage == 1 and s.neutral.coverage_ok is True
    assert s.neutral.sides["left"].openings_won == 2 and s.neutral.sides["right"].openings_won == 0
    assert s.neutral.sides["left"].neutral_win_share == pytest.approx(1.0)
    assert any("Low damage coverage in game 2" in note for note in s.neutral.notes)


# ------------------------------------------------------------------ Q&A intents and routing


def test_qa_neutral_opening_punish_conversion_queries(tmp_path):
    g1 = Game(
        50,
        {"right": [(5.0, 15), (6.5, 30), (20.0, 50)], "left": [(12.0, 18)]},
        [(8.0, "right")],
        index=1,
        start=0.0,
        timer=True,
    )
    g2 = Game(
        50,
        {"left": [(5.0, 20), (15.0, 40)]},
        [],
        index=2,
        start=60.0,
        timer=True,
    )
    _, s = _build_vod(tmp_path, g1, g2)
    assert "neutral" in INTENTS

    for q in (
        "neutral",
        "who won neutral?",
        "punish game",
        "opening",
        "How many openings did left win?",
        "What was left's stock conversion rate?",
        "conversion",
        "punish",
        "Show the last 2 neutral openings",
        "Who won neutral in game 2?",
    ):
        ans = answer_question(s, q)
        assert ans.intent == "neutral", q
        assert ans.answered is True, q
        assert ans.statements and all(CITED.search(str(st)) for st in ans.statements), q
        assert any("cannot distinguish self-inflicted damage or projectiles" in n for n in ans.notes), q

    g2_ans = answer_question(s, "Who won neutral in game 2?")
    assert "right won 2 of 2 neutral openings (100%)" in g2_ans.statements[0].text

    left_ans = answer_question(s, "How many openings did left win?")
    assert "left won 2 of 5 neutral openings (40%)" in left_ans.statements[0].text
    assert "stock-conversion rate 50% (1 of 2)" in left_ans.statements[0].text

    # Non-neutral intents remain intact.
    assert answer_question(s, "Who won game 1?").intent == "stock_lead"
    assert answer_question(s, "How often does left get punished for rolling from the ledge?").intent == "ledge_departures"


# ------------------------------------------------------------------ Markdown, HTML, JSON & side_names


def test_markdown_html_json_include_neutral_section_and_facts(tmp_path):
    match = Match(
        still(CENTER),
        still(CORNER),
        length=40.0,
        damage={"right": [(5.0, 20), (6.0, 35), (15.0, 50)], "left": [(10.0, 12)]},
        losses=[(7.5, "right")],
    )
    _, s = _build_tracked_vod(tmp_path, match)

    md = format_coaching_markdown(s)
    assert "## Neutral & punish game" in md
    assert "By zone (C / Cor / Off / Unk)" in md
    assert "cannot distinguish self-inflicted damage or projectiles" in md
    bullets = [line for line in md.splitlines() if line.startswith("- ")]
    assert bullets and all(CITED.search(b) or b.startswith("- *") for b in bullets)

    page = render_html(s)
    assert "<h2>Neutral &amp; punish game</h2>" in page
    assert page.count("<table>") == page.count("</table>") == md.count("| --- |\n")
    assert page.count("<li>") == len(bullets)

    data = json.loads(format_coaching_json(s))
    assert data == json.loads(json.dumps(to_dict(s)))
    assert "neutral" in data and "neutral" in data["facts"]
    assert data["neutral"]["sides"]["left"]["openings_won"] == 2
    assert data["neutral"]["sides"]["left"]["ko_conversions"] == 1
    assert data["games"][0]["neutral"]["openings"][0]["zone"] == "center_stage"


def test_apply_side_names_preserves_stage_geometry_and_verbs():
    names = {"left": "P1 (Marth)", "right": "P2 (Fox)"}
    assert (
        apply_side_names("left was stuck in the right corner for 3.9 s", names)
        == "P1 (Marth) was stuck in the right corner for 3.9 s"
    )
    assert (
        apply_side_names("right was offstage by the left ledge for 2.1 s", names)
        == "P2 (Fox) was offstage by the left ledge for 2.1 s"
    )
    assert (
        apply_side_names("left left the ledge with roll and was hit within 2 s", names)
        == "P1 (Marth) left the ledge with roll and was hit within 2 s"
    )
    assert (
        apply_side_names("2 disputed stock loss(es) left out", names)
        == "2 disputed stock loss(es) left out"
    )
    # Single-pass replacement handles overlapping labels cleanly.
    swap = {"left": "right-hand", "right": "lefty"}
    assert apply_side_names("left won 2, right won 1", swap) == "right-hand won 2, lefty won 1"


def test_side_names_display_only_in_reports_and_qa(tmp_path):
    match = Match(
        [(0, CENTER), (10, CORNER), (14, CENTER), (20, OFF), (24, CENTER)],
        still(CENTER),
        length=30.0,
        damage={"right": [(5.0, 20), (6.0, 40)], "left": [(11.0, 15)]},
        losses=[(7.5, "right")],
    )
    folder, s = _build_tracked_vod(tmp_path, match, ledge=[hang(3.0, 4.0, "left")])

    names = {"left": "P1 (Marth)", "right": "P2 (Fox)"}
    md_default = format_coaching_markdown(s)
    md_named = format_coaching_markdown(s, side_names=names)
    html_named = render_html(s, side_names=names)
    json_raw = format_coaching_json(s)

    assert "P1 (Marth)" not in md_default and "P2 (Fox)" not in md_default
    assert "P1 (Marth)" in md_named and "P2 (Fox)" in md_named
    assert "P1 (Marth)" in html_named and "P2 (Fox)" in html_named
    # Stage geometry ("right ledge") is preserved even when side names are applied.
    assert "corner, right ledge" in md_named
    assert "P1 (Marth) left the ledge" in md_named
    # Underlying summary and JSON stay 100% anonymized.
    assert "P1 (Marth)" not in json_raw and "P2 (Fox)" not in json_raw
    assert "P1 (Marth)" not in repr(s) and "P2 (Fox)" not in repr(s)

    # Q&A formatting applies display labels cleanly across markdown, html, and json.
    ans = answer_question(s, "who won neutral?")
    qa_md = format_answer(ans, "markdown", side_names=names)
    qa_html = format_answer(ans, "html", side_names=names)
    qa_json = json.loads(format_answer(ans, "json", side_names=names))
    assert "P1 (Marth)" in qa_md and "P2 (Fox)" in qa_md
    assert "P1 (Marth)" in qa_html and "P2 (Fox)" in qa_html
    assert "P1 (Marth)" in qa_json["statements"][0]["text"]
    # Original Answer object is untouched.
    assert "left" in ans.statements[0].text and "P1 (Marth)" not in ans.statements[0].text


def test_cli_coach_and_analyze_side_names_stay_display_only(tmp_path, capsys):
    # 1. Test `coach` with --left-name / --right-name in markdown, html, and --ask.
    game = Game(
        40,
        {"right": [(5.0, 20), (6.5, 40)], "left": [(12.0, 15)]},
        [(8.0, "right")],
        timer=True,
    )
    folder, _ = _build_vod(tmp_path, game)
    cli.main(["coach", str(folder), "--fmt", "markdown", "--left-name", "P1 (Marth)", "--right-name", "P2 (Fox)"])
    out_md = capsys.readouterr().out
    assert "P1 (Marth)" in out_md and "P2 (Fox)" in out_md and "## Neutral & punish game" in out_md

    cli.main(["coach", str(folder), "--fmt", "html", "--left-name", "P1 (Marth)", "--right-name", "P2 (Fox)"])
    out_html = capsys.readouterr().out
    assert "P1 (Marth)" in out_html and "<h2>Neutral &amp; punish game</h2>" in out_html

    cli.main(
        ["coach", str(folder), "--ask", "who won neutral?", "--left-name", "P1 (Marth)", "--right-name", "P2 (Fox)"]
    )
    out_ask = capsys.readouterr().out
    assert "# neutral: who won neutral?" in out_ask
    assert "P1 (Marth)" in out_ask and "P2 (Fox)" in out_ask

    # 2. Test `analyze` with --left-name / --right-name: labels appear ONLY in coaching.{md,html}/stdout,
    # NEVER in vod_meta.json, games.jsonl, stock_losses.jsonl, observations.jsonl.gz, or coaching.json!
    timer_model, damage_model = _make_full_models(tmp_path)
    video = _make_one_game_video(tmp_path / "match.avi", with_tags=False, fps=10)
    out_dir = tmp_path / "out_labeled"
    cli.main(
        [
            "analyze",
            str(video),
            "--out-dir",
            str(out_dir),
            "--vod-id",
            "labeled_match",
            "--timer-model",
            str(timer_model),
            "--damage-model",
            str(damage_model),
            "--crop",
            "0,0,1280,720",
            "--target-fps",
            "10",
            "--left-name",
            "P1 (Marth)",
            "--right-name",
            "P2 (Fox)",
            "--ask",
            "who won neutral?",
        ]
    )
    stdout = capsys.readouterr().out
    assert "P1 (Marth)" in stdout and "P2 (Fox)" in stdout
    assert "# neutral: who won neutral?" in stdout

    vod_dir = out_dir / "vods" / "labeled_match"
    md_text = (vod_dir / "coaching.md").read_text(encoding="utf-8")
    html_text = (vod_dir / "coaching.html").read_text(encoding="utf-8")
    assert "P1 (Marth)" in md_text and "P2 (Fox)" in md_text
    assert "P1 (Marth)" in html_text and "P2 (Fox)" in html_text
    assert "## Neutral & punish game" in md_text

    # Strict dataset anonymity check: player labels must NEVER persist to dataset/JSON files.
    for fname in ("vod_meta.json", "games.jsonl", "stock_losses.jsonl", "coaching.json"):
        blob = (vod_dir / fname).read_text(encoding="utf-8")
        assert "P1 (Marth)" not in blob, fname
        assert "P2 (Fox)" not in blob, fname
    with gzip.open(vod_dir / "observations.jsonl.gz", "rt", encoding="utf-8") as fh:
        obs_blob = fh.read()
    assert "P1 (Marth)" not in obs_blob and "P2 (Fox)" not in obs_blob
