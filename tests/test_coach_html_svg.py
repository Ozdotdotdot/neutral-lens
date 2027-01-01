"""Synthetic unit tests for zero-JS inline SVG charts in `render_html()`.

No real footage, no game assets, no network.
"""

from __future__ import annotations

import gzip
import json
import re
import xml.etree.ElementTree as ET

import pytest
from test_coach import Game, hits, left_wins, right_wins, save
from test_stage_control_coaching import CENTER, CORNER, LOW, OFF, Match, still

from smash_vl.coach import (
    format_coaching_json,
    format_coaching_markdown,
    render_html,
    summarize_vod,
)
from smash_vl.schema import write_jsonl

_SVG_RE = re.compile(r"<svg\b[^>]*>.*?</svg>", re.DOTALL)


def _extract_svgs(html_text: str) -> list[tuple[str, ET.Element]]:
    raw = _SVG_RE.findall(html_text)
    return [(chunk, ET.fromstring(chunk)) for chunk in raw]


def _svg_text(elem: ET.Element) -> str:
    return " ".join(t.strip() for t in elem.itertext() if t and t.strip())


def _build_vod(tmp_path, *games, name="svg_set", config=None):
    rows = [r for g in games for r in g.observations()]
    events = [e for g in games for e in g.events]
    folder = save(tmp_path / name, rows, events, [g.segment() for g in games])
    return summarize_vod(folder, config)


def _build_tracked_vod(tmp_path, *matches, name="svg_tracked", config=None):
    folder = tmp_path / name
    folder.mkdir(parents=True, exist_ok=True)
    rows = sorted([r for m in matches for r in (*m.hud(), *m.tracking())], key=lambda r: r.t)
    with gzip.open(folder / "observations.jsonl.gz", "wt", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r.to_dict()) + "\n" for r in rows)
    write_jsonl(folder / "stock_losses.jsonl", [e for m in matches for e in m.events])
    write_jsonl(folder / "games.jsonl", [m.segment() for m in matches])
    return summarize_vod(folder, config)


# ------------------------------------------------------------------ XML / zero-JS / accessibility


def test_full_brief_renders_all_three_well_formed_zero_js_svgs(tmp_path):
    left_path = [(0, CENTER), (16, CORNER), (32, OFF), (36, CENTER)]
    right_path = [(0, CORNER), (20, CENTER), (36, OFF)]
    match = Match(
        left_path,
        right_path,
        length=40.0,
        damage={
            "right": [(4.0, 20), (5.0, 42), (6.0, 62), (22.0, 35)],
            "left": [(12.0, 15), (13.0, 48)],
        },
        losses=[(7.5, "right"), (15.0, "left")],
    )
    s = _build_tracked_vod(tmp_path, match)

    page = render_html(s)
    assert "<script" not in page.lower()
    assert "http://" not in page and "https://" not in page and "http" not in page
    assert "<link" not in page.lower() and "<img" not in page.lower()

    svgs = _extract_svgs(page)
    assert len(svgs) == 3

    for raw, root in svgs:
        assert root.tag == "svg"
        assert root.attrib["viewBox"].startswith("0 0 640 ")
        assert root.attrib["role"] == "img"
        assert root.attrib.get("aria-label")
        style = root.attrib.get("style", "")
        assert "width: 100%" in style and "max-width: 680px" in style and "height: auto" in style
        title = root.find("title")
        assert title is not None and title.text
        assert "<script" not in raw.lower()

    # Check exact placement right under the three expected section headers.
    h_neutral = page.index("<h2>Neutral &amp; punish game</h2>")
    h_stage = page.index("<h2>Stage control</h2>")
    h_stocks = page.index("<h2>Stock losses</h2>")
    pos = [page.index(raw) for raw, _ in svgs]
    assert h_neutral < pos[0] < h_stage < pos[1] < h_stocks < pos[2]

    # Markdown and JSON remain 100% SVG-free and valid.
    md = format_coaching_markdown(s)
    js = format_coaching_json(s)
    assert "<svg" not in md and "<svg" not in js
    assert json.loads(js)["vod_id"] == "svg_tracked"


def test_adversarial_side_names_escaped_across_all_svgs(tmp_path):
    match = Match(
        [(0, CENTER), (15, CORNER), (30, OFF)],
        still(CENTER),
        length=40.0,
        damage={"right": [(5.0, 20), (6.0, 55)], "left": [(15.0, 35)]},
        losses=[(7.0, "right"), (17.0, "left")],
    )
    s = _build_tracked_vod(tmp_path, match)

    evil = {
        "left": '<script>alert(1)</script>',
        "right": 'P2 & "Friends" <img src=x onerror=alert(2)>',
    }
    page = render_html(s, side_names=evil)

    # Raw executable tags must NEVER appear anywhere in HTML or SVG.
    assert "<script" not in page.lower()
    assert "<img" not in page.lower()
    assert "onerror=" not in page.lower() or "&lt;img" in page

    svgs = _extract_svgs(page)
    assert len(svgs) == 3
    for raw, root in svgs:
        # Every SVG parses strictly as XML and carries escaped labels safely.
        assert root.tag == "svg"
        assert "&lt;script&gt;alert(1)&lt;/script&gt;" in raw
        assert "&amp;" in raw
        assert "&quot;Friends&quot;" in raw

    # JSON stays completely anonymized even if side_names are used in HTML.
    js = format_coaching_json(s)
    assert "alert(1)" not in js and "Friends" not in js


# ------------------------------------------------------------------ Chart 1: Neutral & punish


def test_neutral_svg_matches_exact_summary_numbers_and_trades(tmp_path):
    # t=5.0/5.2 simultaneous trade; t=10.0 left wins (+30% -> KO at 11.5);
    # t=18.0 left wins (+12%); t=26.0 right wins (+20%).
    game = Game(
        40,
        {
            "right": [(5.0, 10), (10.0, 25), (10.8, 40), (18.0, 12)],
            "left": [(5.2, 8), (26.0, 28)],
        },
        [(11.5, "right")],
        timer=True,
    )
    s = _build_vod(tmp_path, game)
    assert s.neutral.coverage_ok is True
    assert s.neutral.trades == 1
    assert s.neutral.total_openings == 3

    page = render_html(s, side_names={"left": "P1 (Marth)", "right": "P2 (Fox)"})
    svgs = _extract_svgs(page)
    # No stage tracking -> Neutral SVG + Timeline SVG.
    assert len(svgs) == 2
    raw, root = svgs[0]
    text = _svg_text(root)

    lp, rp = s.neutral.sides["left"], s.neutral.sides["right"]
    assert "Neutral win share" in text
    assert "(3 openings)" in text
    assert "1 trade" in text
    assert f"P1 (Marth): {100 * lp.neutral_win_share:.0f}% ({lp.openings_won})" in text
    assert f"P2 (Fox): {100 * rp.neutral_win_share:.0f}% ({rp.openings_won})" in text
    assert f"{lp.mean_damage_per_opening:g}% · {lp.ko_conversions} KO" in text
    assert f"{rp.mean_damage_per_opening:g}% · {rp.ko_conversions} KOs" in text
    assert "#d64545" in raw and "#2e6fd9" in raw and "#6b7280" in raw


def test_neutral_svg_handles_one_sided_openings_and_no_trades(tmp_path):
    game = Game(40, {"right": [(5.0, 20), (12.0, 44)]}, [])
    s = _build_vod(tmp_path, game)
    assert s.neutral.sides["left"].openings_won == 2
    assert s.neutral.sides["right"].openings_won == 0
    assert s.neutral.trades == 0

    page = render_html(s)
    svgs = _extract_svgs(page)
    # No deaths, no runs >=30% (each hit separated by 7s), no stage control -> only Neutral SVG.
    assert len(svgs) == 1
    text = _svg_text(svgs[0][1])
    assert "left: 100% (2)" in text
    assert "right: 0% (0)" in text
    assert "22% · 0 KOs" in text
    assert "– · 0 KOs" in text
    assert "trade" not in text.lower()


def test_neutral_svg_omitted_on_low_coverage_or_zero_non_trade_openings(tmp_path):
    # Case A: low damage coverage abstains honestly -> no neutral SVG.
    g_low = Game(40, {"right": [(5.0, 15), (15.0, 30)]}, [])
    seg = g_low.segment()
    seg.damage_coverage_left = 0.25
    folder = save(tmp_path / "low_cov", g_low.observations(), [], [seg])
    s_low = summarize_vod(folder)
    assert s_low.neutral.coverage_ok is False
    assert _extract_svgs(render_html(s_low)) == []

    # Case B: only simultaneous trades (total_openings == 0) -> no neutral SVG.
    g_trade = Game(40, {"right": [(5.0, 10)], "left": [(5.1, 10)]}, [])
    s_trade = _build_vod(tmp_path, g_trade, name="only_trades")
    assert s_trade.neutral.coverage_ok is True
    assert s_trade.neutral.trades == 1 and s_trade.neutral.total_openings == 0
    assert _extract_svgs(render_html(s_trade)) == []


# ------------------------------------------------------------------ Chart 2: Stage control


def test_stage_control_svg_stacked_bars_sum_to_100_and_show_tracked_footnote(tmp_path):
    left_path = [(0, CENTER), (10, CORNER), (15, OFF), (20, None)]  # 50% tracked: 50/25/25
    right_path = [(0, CENTER), (12, CORNER), (28, LOW), (32, None)]  # 80% tracked: 37.5/50/12.5 -> 38/50/12
    s = _build_tracked_vod(tmp_path, Match(left_path, right_path, length=40.0))

    page = render_html(s)
    svgs = _extract_svgs(page)
    assert len(svgs) == 1  # No hits/deaths -> only Stage Control SVG.
    raw, root = svgs[0]
    text = _svg_text(root)

    assert "Stage control zone share" in text
    assert "Center stage" in text and "Toward a corner" in text and "Offstage" in text
    assert "#2f855a" in raw and "#d69e2e" in raw and "#c53030" in raw
    assert "Tracked: L 50%, R 80%" in text

    # Every displayed side breakdown triplet sums cleanly to 100%.
    triplets = re.findall(r"(\d+)% / (\d+)% / (\d+)%", text)
    assert len(triplets) == 2
    for a, b, c in triplets:
        assert int(a) + int(b) + int(c) == 100
    assert ("50", "25", "25") in triplets


def test_stage_control_svg_partial_and_zero_coverage_honesty(tmp_path):
    # Partial coverage: left untracked (<25%), right tracked 100% -> chart renders honestly.
    s_part = _build_tracked_vod(
        tmp_path,
        Match([(0, CORNER), (4, None)], still(CENTER), length=40.0),
        name="partial_cov",
    )
    svgs = _extract_svgs(render_html(s_part))
    assert len(svgs) == 1
    text = _svg_text(svgs[0][1])
    assert "Low tracking coverage (10%)" in text
    assert "100% / 0% / 0%" in text
    assert "Tracked: L 10%, R 100%" in text

    # Zero coverage on both sides -> stage control SVG cleanly omitted.
    s_none = _build_tracked_vod(
        tmp_path,
        Match(still(None), still(None), length=40.0),
        name="zero_cov",
    )
    assert s_none.stage_control.available is True
    assert _extract_svgs(render_html(s_none)) == []


# ------------------------------------------------------------------ Chart 3: Per-game timeline


def test_timeline_svg_renders_runs_and_stock_losses_with_exact_labels(tmp_path):
    game = Game(
        60,
        {"right": hits(10, 40, 80, 110), "left": [(35, 57)]},
        [(13, "right"), (40, "left")],
        timer=True,
    )
    s = _build_vod(tmp_path, game)
    page = render_html(s)
    svgs = _extract_svgs(page)
    # Neutral SVG + Timeline SVG.
    assert len(svgs) == 2
    raw, root = svgs[1]
    text = _svg_text(root)

    assert "Stock-loss & unanswered-run timeline" in text
    assert "Game 1" in text
    assert "+110%" in text
    assert "6:47 (110%)" in text
    assert "6:20 (57%)" in text
    assert "#d64545" in raw and "#2e6fd9" in raw


def test_timeline_svg_handles_run_only_and_unknown_death_pct(tmp_path):
    # Game 1: unanswered run only, zero stock losses.
    g1 = Game(40, {"right": hits(8, 20, 45)}, [], index=1, start=0.0)
    # Game 2: stock loss with unknown death percentage, zero runs.
    g2 = Game(40, {"left": [(5, 60), (10, None)]}, [(25, "left")], index=2, start=50.0)
    s = _build_vod(tmp_path, g1, g2)

    page = render_html(s)
    svgs = _extract_svgs(page)
    timeline_svg = [root for _, root in svgs if "timeline" in _svg_text(root).lower()]
    assert len(timeline_svg) == 1
    text = _svg_text(timeline_svg[0])
    assert "Game 1" in text and "+45%" in text and "0 stock losses, 1 run" in text
    assert "Game 2" in text and "1 stock loss, 0 runs" in text and "(–)" in text


def test_timeline_svg_caps_at_first_five_games(tmp_path):
    games = [
        left_wins(index=i, start=(i - 1) * 120.0) if i % 2 else right_wins(index=i, start=(i - 1) * 120.0)
        for i in range(1, 8)
    ]
    s = _build_vod(tmp_path, *games, name="seven_games")
    assert len(s.counted) == 7

    page = render_html(s)
    svgs = _extract_svgs(page)
    timeline_svg = [root for _, root in svgs if "timeline" in _svg_text(root).lower()]
    assert len(timeline_svg) == 1
    text = _svg_text(timeline_svg[0])
    assert "Showing first 5 of 7 games" in text
    for idx in range(1, 6):
        assert f"Game {idx}" in text
    assert "Game 6" not in text and "Game 7" not in text


def test_empty_set_renders_zero_svgs(tmp_path):
    s = summarize_vod(save(tmp_path / "empty", [], [], []))
    page = render_html(s)
    assert _extract_svgs(page) == []
    assert "<script" not in page.lower()
