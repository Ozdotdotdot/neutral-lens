"""Evaluation metrics for timer readers and 1-to-1 gameplay event matching."""

from __future__ import annotations

from typing import Any

import numpy as np

from smash_vl.eval.truth import TimerTruth


def _extract_timer_fields(row: dict[str, Any]) -> tuple[float, int | None, int | None, str]:
    """Accept both unified `Observation` rows and legacy `tools/vod` rows."""
    t = float(row["t"])
    why = str(row.get("why", ""))
    if "field" in row:
        val = row.get("value")
        raw = (row.get("meta") or {}).get("raw")
    else:
        val = row.get("timer")
        raw = row.get("raw")
    return t, raw, val, why


def report_timer(
    rows: list[dict[str, Any]],
    ref: TimerTruth,
    offset: float,
    a: float,
    b: float,
    gone: float | None = None,
    edge: float = 0.12,
) -> dict[str, Any]:
    """Evaluate timer predictions on `[a, b)` against `ref` at `offset`."""
    parsed = [p for p in (_extract_timer_fields(r) for r in rows) if a <= p[0] < b]
    t = np.array([p[0] for p in parsed], dtype=float)
    known, soon, late = (ref.at(t + d, offset) for d in (0.0, edge, -edge))
    out: dict[str, Any] = {
        "slice": [a, b],
        "pictures": len(parsed),
        "match_pictures": int((known >= 0).sum()),
    }

    series = {
        "raw": np.array([-1 if p[1] is None else int(p[1]) for p in parsed], dtype=int),
        "timer": np.array([-1 if p[2] is None else int(p[2]) for p in parsed], dtype=int),
    }
    for name, got in series.items():
        live, said = known >= 0, got >= 0
        exact = live & said & (got == known)
        close = live & said & ((got == known) | (got == soon) | (got == late))
        bad = np.flatnonzero(live & said & ~close)
        away = ~live & (t > offset + ref.t[-1])
        section: dict[str, Any] = {
            "read": int((live & said).sum()),
            "coverage": round(float(said[live].mean()), 4) if live.any() else None,
            "exact": int(exact.sum()),
            "exact_on_answered": round(float(exact.sum() / (live & said).sum()), 4) if (live & said).any() else None,
            "off_only_at_a_change": int((close & ~exact).sum()),
            "wrong": int(len(bad)),
            "wrong_at": [(float(t[i]), int(got[i]), int(known[i])) for i in bad[:20]],
            "silent_at": [float(x) for x in t[live & ~said]][:40],
            "after_the_end": {
                "pictures": int(away.sum()),
                "read": int((away & said).sum()),
                "values": sorted({int(v) for v in got[away & said]}),
            },
        }
        if gone is not None:
            section["without_timer"] = {
                "pictures": int((t >= gone).sum()),
                "read": int(((t >= gone) & said).sum()),
            }
        out[name] = section

    out["timer"]["from_weak_readings"] = sum(1 for p in parsed if p[3].startswith("weak,"))

    tracked = [(p[0], int(p[2])) for p in parsed if p[2] is not None]
    lags = []
    for (_, x), (now, y) in zip(tracked, tracked[1:]):
        if y == x - 1 and (ref.seconds == y).any():
            lags.append(now - offset - float(ref.t[np.argmax(ref.seconds == y)]))
    changes = [
        i
        for i in range(1, len(ref.t))
        if ref.seconds[i] != ref.seconds[i - 1] and a <= ref.t[i] + offset < b
    ]
    out["changes"] = {
        "in_game": len(changes),
        "seen_as_steps_of_one": len(lags),
        "first_seen_late_s": (
            dict(
                zip(
                    ("min", "p5", "median", "p95", "max"),
                    np.round(np.quantile(lags, [0, 0.05, 0.5, 0.95, 1.0]), 3).tolist(),
                )
            )
            if lags
            else None
        ),
    }
    return out


def match_events_1to1(
    pred_times: list[float],
    truth_times: list[float],
    tol_s: float = 0.5,
) -> dict[str, Any]:
    """Match predicted event timestamps to ground-truth timestamps 1-to-1 within `tol_s`."""
    pairs: list[tuple[float, int, int]] = []
    for pi, pt in enumerate(pred_times):
        for ti, tt in enumerate(truth_times):
            err = abs(pt - tt)
            if err <= tol_s:
                pairs.append((err, pi, ti))
    pairs.sort()

    used_p: set[int] = set()
    used_t: set[int] = set()
    matched: list[dict[str, float]] = []
    for err, pi, ti in pairs:
        if pi in used_p or ti in used_t:
            continue
        used_p.add(pi)
        used_t.add(ti)
        matched.append(
            {
                "pred_t": round(float(pred_times[pi]), 3),
                "truth_t": round(float(truth_times[ti]), 3),
                "signed_err_s": round(float(pred_times[pi] - truth_times[ti]), 3),
                "abs_err_s": round(float(err), 3),
            }
        )
    matched.sort(key=lambda m: m["truth_t"])

    missed = [round(float(truth_times[i]), 3) for i in range(len(truth_times)) if i not in used_t]
    extra = [round(float(pred_times[i]), 3) for i in range(len(pred_times)) if i not in used_p]
    tp = len(matched)
    precision = tp / len(pred_times) if pred_times else (1.0 if not truth_times else 0.0)
    recall = tp / len(truth_times) if truth_times else (1.0 if not pred_times else 0.0)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    abs_errs = [m["abs_err_s"] for m in matched]

    return {
        "tol_s": tol_s,
        "matched": matched,
        "missed_truth_t": missed,
        "extra_pred_t": extra,
        "tp": tp,
        "fp": len(extra),
        "fn": len(missed),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "median_abs_err_s": round(float(np.median(abs_errs)), 3) if abs_errs else None,
    }


def match_stock_losses(
    pred_events: list[tuple[str, float]],
    truth_events: list[tuple[str, float]],
    tolerances_s: tuple[float, ...] = (0.5, 1.0, 5.0),
) -> dict[str, Any]:
    """Match `(screen_side, t)` stock-loss events 1-to-1 per side across tolerances.

    Also explicitly counts `wrong_side` errors where an unmatched predicted KO falls
    within tolerance of an unmatched ground-truth KO on the opposite side.
    """
    sides = sorted({side for side, _ in pred_events} | {side for side, _ in truth_events})
    by_tol: dict[str, Any] = {}
    for tol in tolerances_s:
        per_side: dict[str, Any] = {}
        tp = fp = fn = 0
        all_errs: list[float] = []
        rem_pred: list[tuple[str, float]] = []
        rem_truth: list[tuple[str, float]] = []
        for side in sides:
            p_times = [t for s, t in pred_events if s == side]
            t_times = [t for s, t in truth_events if s == side]
            res = match_events_1to1(p_times, t_times, tol_s=tol)
            per_side[side] = res
            tp += res["tp"]
            fp += res["fp"]
            fn += res["fn"]
            all_errs.extend(m["abs_err_s"] for m in res["matched"])
            rem_pred.extend((side, t) for t in res["extra_pred_t"])
            rem_truth.extend((side, t) for t in res["missed_truth_t"])

        # Detect wrong-side KOs among unmatched remainders.
        cross_pairs = []
        for pi, (ps, pt) in enumerate(rem_pred):
            for ti, (ts, tt) in enumerate(rem_truth):
                if ps != ts and abs(pt - tt) <= tol:
                    cross_pairs.append((abs(pt - tt), pi, ti))
        cross_pairs.sort()
        used_cp, used_ct = set(), set()
        wrong_side = []
        for err, pi, ti in cross_pairs:
            if pi in used_cp or ti in used_ct:
                continue
            used_cp.add(pi)
            used_ct.add(ti)
            wrong_side.append(
                {
                    "pred_side": rem_pred[pi][0],
                    "pred_t": rem_pred[pi][1],
                    "truth_side": rem_truth[ti][0],
                    "truth_t": rem_truth[ti][1],
                    "abs_err_s": round(float(err), 3),
                }
            )

        total_p = len(pred_events)
        total_t = len(truth_events)
        precision = tp / total_p if total_p else (1.0 if not total_t else 0.0)
        recall = tp / total_t if total_t else (1.0 if not total_p else 0.0)
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        by_tol[f"{tol:g}s"] = {
            "tol_s": tol,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "wrong_side_count": len(wrong_side),
            "wrong_side": wrong_side,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "median_abs_err_s": round(float(np.median(all_errs)), 3) if all_errs else None,
            "per_side": per_side,
        }
    return by_tol
