#!/usr/bin/env python3
"""Unit tests for strict monotonic non-regression gate latching."""
import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from gate_ratchet import LOCK_TOLERANCE, PROTECTED_GATE_KEYS, _metric_value, check_champion_promotion, evaluate_gates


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
    def test_baseline_initializes_locked_gates(self):
        evo = {"best_score": -1e18}
        base_m = _make_metrics(cancel=0.35, b2b_pct=60.0)
        dec = check_champion_promotion(evo, base_m, 200.0, "STAGE1_SURVIVAL", round_no=1, is_baseline=True)
        self.assertFalse(dec["promote"])
        self.assertTrue(dec["baseline_init"])
        self.assertEqual(evo["locked_gates"], ["b2b_pct", "cancel"])
        self.assertEqual(evo["champ_round"], 1)
        self.assertEqual(evo["best_score"], 200.0)
        self.assertEqual(evo["champ_metrics"]["b2b_pct"], 60.0)

    def test_higher_score_with_regressed_gate_is_hard_rejected(self):
        evo = {"best_score": -1e18}
        base_m = _make_metrics(cancel=0.35, b2b_pct=60.0)
        check_champion_promotion(evo, base_m, 200.0, "STAGE1_SURVIVAL", round_no=1, is_baseline=True)

        cand_m = _make_metrics(cancel=0.45, b2b_pct=52.0, surv_pcs=195.0)
        dec = check_champion_promotion(evo, cand_m, 350.0, "STAGE1_SURVIVAL", round_no=2)
        self.assertFalse(dec["promote"])
        self.assertEqual(dec["regressed"], ["b2b_pct"])
        self.assertTrue(dec["reason"].startswith("regressed:b2b_pct"))
        # Champion state must remain untouched
        self.assertEqual(evo["champ_round"], 1)
        self.assertEqual(evo["best_score"], 200.0)
        self.assertEqual(evo["locked_gates"], ["b2b_pct", "cancel"])
        self.assertEqual(evo["champ_metrics"]["b2b_pct"], 60.0)

    def test_unlock_new_gate_promotes_even_with_small_score_dip(self):
        evo = {"best_score": -1e18}
        check_champion_promotion(evo, _make_metrics(cancel=0.35), 220.0, "STAGE1_SURVIVAL", round_no=1, is_baseline=True)

        cand_m = _make_metrics(cancel=0.36, b2b_pct=58.0, apl=1.38)
        dec = check_champion_promotion(evo, cand_m, 210.0, "STAGE1_SURVIVAL", round_no=2)
        self.assertTrue(dec["promote"])
        self.assertEqual(dec["newly_unlocked"], ["apl", "b2b_pct"])
        self.assertEqual(evo["locked_gates"], ["apl", "b2b_pct", "cancel"])
        self.assertEqual(evo["champ_round"], 2)
        self.assertEqual(evo["best_score"], 220.0)

    def test_higher_score_without_regression_promotes(self):
        evo = {"best_score": -1e18}
        check_champion_promotion(evo, _make_metrics(cancel=0.35), 200.0, "STAGE1_SURVIVAL", round_no=1, is_baseline=True)

        cand_m = _make_metrics(cancel=0.40, surv_pcs=160.0)
        dec = check_champion_promotion(evo, cand_m, 240.0, "STAGE1_SURVIVAL", round_no=2)
        self.assertTrue(dec["promote"])
        self.assertEqual(dec["reason"], "score_improved")
        self.assertEqual(evo["best_score"], 240.0)
        self.assertEqual(evo["champ_round"], 2)

    def test_stage3_blocks_regression_even_when_league_passes(self):
        evo = {"best_score": -1e18}
        base_m = _make_metrics(surv_pcs=195.0, p25_pcs=120.0, cancel=0.40, holes=3.2, clear_dist=1.24,
                               wr=0.65, app=1.00, apl=1.45, b2b_pct=62.0)
        check_champion_promotion(evo, base_m, 500.0, "STAGE2_BEAT_ZZZ", round_no=1, is_baseline=True)

        s3_bad = dict(base_m, b2b_pct=50.0, wr_champ=0.60, wr_champ_pct=60.0, wr_hof=0.60, wr_hof_pct=60.0, elo=1600.0)
        dec_bad = check_champion_promotion(evo, s3_bad, 600.0, "STAGE3_ALPHAZERO", round_no=2, stage3_league_ok=True)
        self.assertFalse(dec_bad["promote"])
        self.assertEqual(dec_bad["regressed"], ["b2b_pct"])

        s3_ok = dict(base_m, t2_100=6.0, wr_champ=0.60, wr_champ_pct=60.0, wr_hof=0.60, wr_hof_pct=60.0, elo=1600.0)
        dec_ok = check_champion_promotion(evo, s3_ok, 620.0, "STAGE3_ALPHAZERO", round_no=3, stage3_league_ok=True)
        self.assertTrue(dec_ok["promote"])
        self.assertIn("t2_100", evo["locked_gates"])

    def test_noisy_gate_tolerance_and_wr_breakthrough(self):
        evo = {"best_score": -1e18}
        base_m = _make_metrics(surv_pcs=183.2, p25_pcs=123.0, cancel=0.37, clear_dist=1.28,
                               wr=0.15, app=1.003, apl=1.39, holes=4.63)
        check_champion_promotion(evo, base_m, 466.0, "STAGE1_SURVIVAL", round_no=1, is_baseline=True)

        # Within tolerance (p25=97>=95, cd=1.32<=1.34, app=0.966>=0.93) + unlocks surv_pcs promotes!
        r3_like = _make_metrics(surv_pcs=200.9, p25_pcs=97.0, cancel=0.35, clear_dist=1.32,
                                wr=0.30, app=0.966, apl=1.43, holes=4.48)
        dec_ok = check_champion_promotion(evo, r3_like, 460.0, "STAGE1_SURVIVAL", round_no=3)
        self.assertTrue(dec_ok["promote"])
        self.assertEqual(dec_ok["reason"], "unlocked:surv_pcs")

        # Pure WR breakthrough (+5% WR over champ, surv>=185, no new unlock, score slightly lower) promotes!
        r4_wr = _make_metrics(surv_pcs=190.0, p25_pcs=96.0, cancel=0.33, clear_dist=1.33,
                              wr=0.35, app=0.95, apl=1.40, holes=4.60)
        dec_wr = check_champion_promotion(evo, r4_wr, 440.0, "STAGE1_SURVIVAL", round_no=4)
        self.assertTrue(dec_wr["promote"])
        self.assertIn("wr_breakthrough", dec_wr["reason"])

        # Outside tolerance (p25=85<95, cd=1.38>1.34) still hard-rejects!
        bad_m = _make_metrics(surv_pcs=210.0, p25_pcs=85.0, cancel=0.40, clear_dist=1.38,
                              wr=0.35, app=0.98, apl=1.45, holes=4.2)
        dec_bad = check_champion_promotion(evo, bad_m, 600.0, "STAGE1_SURVIVAL", round_no=5)
        self.assertFalse(dec_bad["promote"])
        self.assertEqual(dec_bad["regressed"], ["clear_dist", "p25_pcs"])

    def test_randomized_50_rounds_strictly_monotonic(self):
        rng = random.Random(20261224)
        evo = {"best_score": -1e18}
        prev_locked = set()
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
                t2_100=rng.uniform(2.5, 7.0),
                t3_100=rng.uniform(0.0, 2.0),
            )
            sc = rng.uniform(150.0, 600.0)
            check_champion_promotion(evo, m, sc, "STAGE1_SURVIVAL", round_no=r, is_baseline=(r == 1))
            cur_locked = set(evo["locked_gates"])
            self.assertTrue(prev_locked.issubset(cur_locked), f"Monotonicity violated at round {r}: {prev_locked} -> {cur_locked}")
            self.assertTrue(cur_locked.issubset(PROTECTED_GATE_KEYS))
            _, _, active_passed = evaluate_gates(evo["champ_metrics"], "STAGE1_SURVIVAL")
            for k in cur_locked:
                if k in LOCK_TOLERANCE:
                    mode, bound = LOCK_TOLERANCE[k]
                    val = _metric_value(evo["champ_metrics"], k)
                    self.assertTrue((val >= bound) if mode == "min" else (val <= bound),
                                    f"Tolerance violated for {k}: {val} vs {mode} {bound}")
                else:
                    self.assertIn(k, active_passed)
            prev_locked = cur_locked


if __name__ == "__main__":
    unittest.main(verbosity=2)
