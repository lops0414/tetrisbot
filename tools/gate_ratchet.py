#!/usr/bin/env python3
"""Strict monotonic non-regression gate ratchet for TetrisBot evolution.

Single source of truth for Stage 1 / Stage 2 / Stage 3 gate evaluation and
Champion promotion locking so once any gate turns green, no regressed model
can ever overwrite the active Champion.
"""
from __future__ import annotations

SURVIVAL_GATES: list[tuple[str, str, str, float]] = [
    ("survival", "surv_pcs", ">=", 185.0),
    ("survival", "p25_pcs", ">=", 115.0),
    ("survival", "cancel", ">=", 0.30),
    ("survival", "holes", "<=", 3.8),
    ("survival", "clear_dist", "<=", 1.30),
]

BOSS_GATES: list[tuple[str, str, str, float]] = [
    ("boss", "wr_pct", ">=", 60.0),
    ("boss", "app", ">=", 0.95),
    ("boss", "apl", ">=", 1.35),
    ("boss", "b2b_pct", ">=", 55.0),
    ("boss", "t2_100", ">=", 5.5),
    ("boss", "t3_100", ">=", 1.0),
]

SPIRAL_GATES: list[tuple[str, str, str, float]] = [
    ("spiral", "wr_champ_pct", ">=", 55.0),
    ("spiral", "wr_hof_pct", ">=", 55.0),
    ("spiral", "elo", ">=", 1570.0),
]

PROTECTED_GATE_KEYS: set[str] = {"wr_pct"}


def _metric_value(metrics: dict, key: str) -> float:
    if key == "wr_pct":
        if "wr_pct" in metrics and metrics["wr_pct"] is not None:
            return float(metrics["wr_pct"])
        return float(metrics.get("wr", 0.0) or 0.0) * 100.0
    if key == "elo":
        val = metrics.get("elo")
        if val is None:
            val = metrics.get("elo_est", 0.0)
        return float(val or 0.0)
    if key == "wr_champ_pct":
        if "wr_champ_pct" in metrics and metrics["wr_champ_pct"] is not None:
            return float(metrics["wr_champ_pct"])
        return float(metrics.get("wr_champ", 0.0) or 0.0) * 100.0
    if key == "wr_hof_pct":
        if "wr_hof_pct" in metrics and metrics["wr_hof_pct"] is not None:
            return float(metrics["wr_hof_pct"])
        return float(metrics.get("wr_hof", 0.0) or 0.0) * 100.0
    if key == "clear_dist":
        val = metrics.get("clear_dist")
        if val is None or float(val) <= 0.0:
            return 9.99
        return float(val)
    return float(metrics.get(key, 0.0) or 0.0)


def evaluate_gates(metrics: dict, stage: str) -> tuple[bool, list[tuple], set[str]]:
    """Evaluate ZZZ adversarial / Stage 3 league gates.

    Returns (overall_pass, rows, passed_keys) where each row is
    (group, key, value, op, target, passed).
    """
    specs = list(SURVIVAL_GATES) + list(BOSS_GATES)
    if stage == "STAGE3_ALPHAZERO":
        specs.extend(SPIRAL_GATES)

    rows: list[tuple] = []
    passed_keys: set[str] = set()
    for grp, key, op, tgt in specs:
        val = _metric_value(metrics, key)
        good = (val >= tgt) if op == ">=" else (val <= tgt)
        rows.append((grp, key, val, op, tgt, good))
        if good:
            passed_keys.add(key)

    wr_frac = float(metrics.get("wr", _metric_value(metrics, "wr_pct") / 100.0) or 0.0)
    boss_pass = (wr_frac >= 0.60)
    if stage == "STAGE3_ALPHAZERO":
        wr_champ = float(metrics.get("wr_champ", _metric_value(metrics, "wr_champ_pct") / 100.0) or 0.0)
        wr_hof = float(metrics.get("wr_hof", _metric_value(metrics, "wr_hof_pct") / 100.0) or 0.0)
        overall_pass = boss_pass and (wr_champ >= 0.55) and (wr_hof >= 0.55)
    else:
        overall_pass = boss_pass
    return overall_pass, rows, passed_keys


def check_champion_promotion(
    evo: dict,
    metrics: dict,
    score: float,
    stage: str,
    round_no: int,
    is_baseline: bool = False,
    stage3_league_ok: bool = False,
) -> dict:
    """Win-Rate-First Champion promotion: ONLY Win Rate gates promotion; auxiliary metrics are tie-breakers."""
    overall_pass, rows, passed_keys = evaluate_gates(metrics, stage)
    cur_wr = _metric_value(metrics, "wr_pct") / 100.0

    if is_baseline:
        locked = ["wr_pct"] if "wr_pct" in passed_keys else []
        evo["baseline_score"] = round(score, 2)
        evo["best_score"] = round(score, 2)
        evo["best_wr_zzz"] = round(cur_wr, 4)
        evo["champ_round"] = round_no
        evo["champ_metrics"] = dict(metrics)
        evo["champ_pass"] = bool(overall_pass)
        evo["locked_gates"] = locked
        return {
            "promote": False,
            "baseline_init": True,
            "overall_pass": overall_pass,
            "rows": rows,
            "passed": sorted(passed_keys),
            "locked_gates": locked,
            "newly_unlocked": list(locked),
            "regressed": [],
            "reason": "baseline",
        }

    if stage == "STAGE3_ALPHAZERO":
        if stage3_league_ok:
            new_locked = ["wr_pct"] if "wr_pct" in passed_keys else list(evo.get("locked_gates") or [])
            evo["locked_gates"] = new_locked
            evo["champ_metrics"] = dict(metrics)
            evo["champ_round"] = round_no
            evo["champ_pass"] = bool(overall_pass)
            evo["best_wr_zzz"] = round(max(float(evo.get("best_wr_zzz", 0.0)), cur_wr), 4)
            evo["best_score"] = round(max(float(evo.get("best_score", -1e18)), score), 2)
            return {
                "promote": True,
                "baseline_init": False,
                "overall_pass": overall_pass,
                "rows": rows,
                "passed": sorted(passed_keys),
                "locked_gates": new_locked,
                "newly_unlocked": sorted(set(new_locked) - set(evo.get("locked_gates") or [])),
                "regressed": [],
                "reason": "stage3_league_pass",
            }
        return {
            "promote": False,
            "baseline_init": False,
            "overall_pass": overall_pass,
            "rows": rows,
            "passed": sorted(passed_keys),
            "locked_gates": list(evo.get("locked_gates") or []),
            "newly_unlocked": [],
            "regressed": [],
            "reason": "league_failed",
        }

    champ_m = evo.get("champ_metrics") if isinstance(evo.get("champ_metrics"), dict) else {}
    champ_wr = (_metric_value(champ_m, "wr_pct") / 100.0) if champ_m else float(evo.get("best_wr_zzz", 0.0) or 0.0)
    best_sc = float(evo.get("best_score", -1e18))
    prev_locked = list(evo.get("locked_gates") or [])

    if cur_wr < champ_wr - 1e-6:
        return {
            "promote": False,
            "baseline_init": False,
            "overall_pass": overall_pass,
            "rows": rows,
            "passed": sorted(passed_keys),
            "locked_gates": prev_locked,
            "newly_unlocked": [],
            "regressed": ["wr_pct"] if "wr_pct" in prev_locked else [],
            "reason": f"wr_below_champ({cur_wr*100:.1f}%<{champ_wr*100:.1f}%)",
        }

    if cur_wr > champ_wr + 1e-6:
        new_locked = ["wr_pct"] if "wr_pct" in passed_keys else prev_locked
        evo["locked_gates"] = new_locked
        evo["champ_metrics"] = dict(metrics)
        evo["champ_round"] = round_no
        evo["champ_pass"] = bool(overall_pass)
        evo["best_wr_zzz"] = round(max(champ_wr, cur_wr), 4)
        evo["best_score"] = round(score, 2)
        newly = sorted(set(new_locked) - set(prev_locked))
        return {
            "promote": True,
            "baseline_init": False,
            "overall_pass": overall_pass,
            "rows": rows,
            "passed": sorted(passed_keys),
            "locked_gates": new_locked,
            "newly_unlocked": newly,
            "regressed": [],
            "reason": f"wr_improved({champ_wr*100:.1f}%->{cur_wr*100:.1f}%)",
        }

    # Exact WR tie: break ties cleanly by composite tie-breaker score
    if score > best_sc:
        new_locked = ["wr_pct"] if "wr_pct" in passed_keys else prev_locked
        evo["locked_gates"] = new_locked
        evo["champ_metrics"] = dict(metrics)
        evo["champ_round"] = round_no
        evo["champ_pass"] = bool(overall_pass)
        evo["best_score"] = round(score, 2)
        return {
            "promote": True,
            "baseline_init": False,
            "overall_pass": overall_pass,
            "rows": rows,
            "passed": sorted(passed_keys),
            "locked_gates": new_locked,
            "newly_unlocked": sorted(set(new_locked) - set(prev_locked)),
            "regressed": [],
            "reason": "wr_tied_tiebreak_improved",
        }

    return {
        "promote": False,
        "baseline_init": False,
        "overall_pass": overall_pass,
        "rows": rows,
        "passed": sorted(passed_keys),
        "locked_gates": prev_locked,
        "newly_unlocked": [],
        "regressed": [],
        "reason": f"wr_tied_score_below({score:.1f}<={best_sc:.1f})",
    }
