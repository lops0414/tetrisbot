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

PROTECTED_GATE_KEYS: set[str] = {k for _, k, _, _ in SURVIVAL_GATES + BOSS_GATES}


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
    apl = float(metrics.get("apl", 0.0) or 0.0)
    boss_pass = (wr_frac >= 0.60 and apl >= 1.35)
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
    """Enforce strict monotonic gate latching on Champion promotion."""
    overall_pass, rows, passed_keys = evaluate_gates(metrics, stage)
    protected_passed = passed_keys & PROTECTED_GATE_KEYS

    if is_baseline:
        locked = sorted(set(evo.get("locked_gates") or []) & PROTECTED_GATE_KEYS | protected_passed)
        best_sc = float(evo.get("best_score", -1e18))
        evo["baseline_score"] = round(score, 2)
        evo["best_score"] = round(max(best_sc, score), 2)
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
            "newly_unlocked": sorted(protected_passed),
            "regressed": [],
            "reason": "baseline",
        }

    locked_set = set(evo.get("locked_gates") or []) & PROTECTED_GATE_KEYS
    regressed = sorted(k for k in locked_set if k not in protected_passed)
    if regressed:
        return {
            "promote": False,
            "baseline_init": False,
            "overall_pass": overall_pass,
            "rows": rows,
            "passed": sorted(passed_keys),
            "locked_gates": sorted(locked_set),
            "newly_unlocked": [],
            "regressed": regressed,
            "reason": "regressed:" + ",".join(regressed),
        }

    newly_unlocked = sorted(protected_passed - locked_set)
    best_sc = float(evo.get("best_score", -1e18))
    if stage == "STAGE3_ALPHAZERO":
        should_promote = bool(stage3_league_ok)
    else:
        should_promote = (len(newly_unlocked) > 0 and score >= best_sc - 15.0) or (score > best_sc)

    if should_promote:
        new_locked = sorted(locked_set | protected_passed)
        evo["locked_gates"] = new_locked
        evo["champ_metrics"] = dict(metrics)
        evo["champ_round"] = round_no
        evo["champ_pass"] = bool(overall_pass)
        evo["best_score"] = round(max(best_sc, score), 2)
        reason = "unlocked:" + ",".join(newly_unlocked) if newly_unlocked else "score_improved"
        return {
            "promote": True,
            "baseline_init": False,
            "overall_pass": overall_pass,
            "rows": rows,
            "passed": sorted(passed_keys),
            "locked_gates": new_locked,
            "newly_unlocked": newly_unlocked,
            "regressed": [],
            "reason": reason,
        }

    reason = "league_failed" if stage == "STAGE3_ALPHAZERO" else f"score_below_best({score:.1f}<={best_sc:.1f})"
    return {
        "promote": False,
        "baseline_init": False,
        "overall_pass": overall_pass,
        "rows": rows,
        "passed": sorted(passed_keys),
        "locked_gates": sorted(locked_set),
        "newly_unlocked": [],
        "regressed": [],
        "reason": reason,
    }
