#!/usr/bin/env python3
"""Unit tests for Win-Rate-First Champion promotion."""
import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from gate_ratchet import PROTECTED_GATE_KEYS, _metric_value, check_champion_promotion, evaluate_gates


def _make_metrics(**overrides) -> dict:
    m = {
        "surv_pcs": 120.0,
        "p25_pcs": 70.0,
        "cancel": 0.25,
        "holes": 5.5,
        "clear_dist": 1.45,
        "wr": 0.10,
        "wr_pct": 10.0,
        "app": 0.80,
        "apl": 1.20,
        "b2b_pct": 50.0,
        "t2_100": 3.5,
        "t3_100": 0.2,
        "elo": 1100.0,
    }
    m.update(overrides)
    if "wr" in overrides and "wr_pct" not in overrides:
        m["wr_pct"] = overrides["wr"] * 100.0
    return m


class TestGateRatchet(unittest.TestCase):
    def test_baseline_initializes_wr_first_state(self):
        evo = {"best_score": -1e18}
        base_m = _make_metrics(wr=0.15, cancel=0.35, b2b_pct=60.0)
        dec = check_champion_promotion(evo, base_m, 1520.0, "STAGE2_BEAT_ZZZ", round_no=1, is_baseline=True)
        self.assertFalse(dec["promote"])
        self.assertTrue(dec["baseline_init"])
        self.assertEqual(evo["locked_gates"], [])
        self.assertEqual(evo["best_wr_zzz"], 0.15)
        self.assertEqual(evo["champ_round"], 1)
        self.assertEqual(evo["best_score"], 1520.0)

    def test_lower_wr_is_always_rejected_even_with_better_aux_metrics(self):
        evo = {"best_score": -1e18}
        base_m = _make_metrics(wr=0.15, surv_pcs=157.4, app=0.834, apl=1.28, b2b_pct=53.7, holes=5.34)
        check_champion_promotion(evo, base_m, 1510.0, "STAGE2_BEAT_ZZZ", round_no=1, is_baseline=True)

        # Like task-1184 R2: unlocks apl/app/b2b/cd/surv, but WR drops 15% -> 7.5% -> MUST REJECT!
        cand_m = _make_metrics(wr=0.075, surv_pcs=182.6, app=0.960, apl=1.38, b2b_pct=55.6, clear_dist=1.30, holes=4.69)
        dec = check_champion_promotion(evo, cand_m, 2000.0, "STAGE2_BEAT_ZZZ", round_no=2)
        self.assertFalse(dec["promote"])
        self.assertIn("wr_below_champ", dec["reason"])
        self.assertEqual(evo["champ_round"], 1)
        self.assertEqual(evo["best_wr_zzz"], 0.15)

    def test_higher_wr_promotes_even_when_aux_metrics_dip(self):
        evo = {"best_score": -1e18}
        base_m = _make_metrics(wr=0.15, p25_pcs=123.0, clear_dist=1.28, b2b_pct=60.0, apl=1.40, holes=4.2)
        check_champion_promotion(evo, base_m, 1530.0, "STAGE2_BEAT_ZZZ", round_no=1, is_baseline=True)

        cand_m = _make_metrics(wr=0.30, p25_pcs=85.0, clear_dist=1.42, b2b_pct=48.0, apl=1.28, holes=5.4)
        dec = check_champion_promotion(evo, cand_m, 3000.0, "STAGE2_BEAT_ZZZ", round_no=2)
        self.assertTrue(dec["promote"])
        self.assertIn("wr_improved", dec["reason"])
        self.assertEqual(evo["champ_round"], 2)
        self.assertEqual(evo["best_wr_zzz"], 0.30)

    def test_equal_wr_breaks_tie_by_score(self):
        evo = {"best_score": -1e18}
        check_champion_promotion(evo, _make_metrics(wr=0.20, surv_pcs=180.0), 2020.0, "STAGE2_BEAT_ZZZ", round_no=1, is_baseline=True)

        dec_lo = check_champion_promotion(evo, _make_metrics(wr=0.20, surv_pcs=160.0), 2010.0, "STAGE2_BEAT_ZZZ", round_no=2)
        self.assertFalse(dec_lo["promote"])
        self.assertIn("wr_tied_score_below", dec_lo["reason"])

        dec_hi = check_champion_promotion(evo, _make_metrics(wr=0.20, surv_pcs=210.0), 2035.0, "STAGE2_BEAT_ZZZ", round_no=3)
        self.assertTrue(dec_hi["promote"])
        self.assertEqual(dec_hi["reason"], "wr_tied_tiebreak_improved")
        self.assertEqual(evo["champ_round"], 3)

    def test_boss_pass_triggers_purely_on_wr(self):
        m = _make_metrics(wr=0.60, apl=1.10, b2b_pct=40.0, holes=6.0)
        ok, _, passed = evaluate_gates(m, "STAGE2_BEAT_ZZZ")
        self.assertTrue(ok)
        self.assertIn("wr_pct", passed)

    def test_stage3_promotes_purely_on_league_pass(self):
        evo = {"best_score": -1e18}
        base_m = _make_metrics(wr=0.65, b2b_pct=62.0)
        check_champion_promotion(evo, base_m, 6500.0, "STAGE2_BEAT_ZZZ", round_no=1, is_baseline=True)
        self.assertEqual(evo["locked_gates"], ["wr_pct"])

        s3_bad = dict(base_m, b2b_pct=50.0, wr_champ=0.45, wr_champ_pct=45.0, wr_hof=0.60, wr_hof_pct=60.0)
        dec_bad = check_champion_promotion(evo, s3_bad, 6600.0, "STAGE3_ALPHAZERO", round_no=2, stage3_league_ok=False)
        self.assertFalse(dec_bad["promote"])

        s3_ok = dict(base_m, b2b_pct=50.0, wr_champ=0.60, wr_champ_pct=60.0, wr_hof=0.60, wr_hof_pct=60.0, elo=1600.0)
        dec_ok = check_champion_promotion(evo, s3_ok, 6600.0, "STAGE3_ALPHAZERO", round_no=3, stage3_league_ok=True)
        self.assertTrue(dec_ok["promote"])
        self.assertEqual(dec_ok["reason"], "stage3_league_pass")

    def test_randomized_50_rounds_wr_strictly_monotonic(self):
        rng = random.Random(20261224)
        evo = {"best_score": -1e18}
        prev_wr = -1.0
        for r in range(1, 51):
            m = _make_metrics(
                surv_pcs=rng.uniform(100, 220),
                p25_pcs=rng.uniform(60, 140),
                cancel=rng.uniform(0.20, 0.55),
                holes=rng.uniform(2.5, 6.5),
                clear_dist=rng.uniform(1.10, 1.65),
                wr=rng.uniform(0.05, 0.80),
                app=rng.uniform(0.75, 1.15),
                apl=rng.uniform(1.10, 1.70),
                b2b_pct=rng.uniform(45, 70),
            )
            sc = 10000.0 * m["wr"] + 0.1 * m["surv_pcs"]
            check_champion_promotion(evo, m, sc, "STAGE2_BEAT_ZZZ", round_no=r, is_baseline=(r == 1))
            cur_wr = _metric_value(evo["champ_metrics"], "wr_pct") / 100.0
            self.assertGreaterEqual(cur_wr, prev_wr - 1e-9)
            self.assertTrue(set(evo["locked_gates"]).issubset(PROTECTED_GATE_KEYS))
            prev_wr = cur_wr


if __name__ == "__main__":
    unittest.main(verbosity=2)
