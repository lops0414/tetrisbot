#!/usr/bin/env python3
"""Unit tests for Stage 3 PFSP Hall-of-Fame League (HallOfFameRoster)."""
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from hall_of_fame import ANCHOR_ELO, ANCHOR_ID, HallOfFameRoster


class TestHallOfFameRoster(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.hof_dir = Path(self.tmp.name) / "hall_of_fame"
        self.roster = HallOfFameRoster(self.hof_dir, initial_champ_elo=1560.0)

    def tearDown(self):
        self.tmp.cleanup()

    def _touch(self, rel: str) -> Path:
        p = self.hof_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"NNUE_MOCK")
        return p

    def test_pfsp_weight_monotonicity_and_sampling(self):
        p_hard = self._touch("champ_v1.nnue")
        p_mid = self._touch("champ_v2.nnue")
        p_easy = self._touch("champ_v3.nnue")
        self.roster.add_champion(1, p_hard, 1550.0, 10)
        self.roster.add_champion(2, p_mid, 1570.0, 20)
        self.roster.add_champion(3, p_easy, 1540.0, 30)

        for oid, wr in (("champ_v1", 0.10), ("champ_v2", 0.50), ("champ_v3", 0.90)):
            o = next(x for x in self.roster.opponents if x["id"] == oid)
            o["wr_vs_champ"] = wr
        self.roster.save()

        dist = {d["id"]: d for d in self.roster.pfsp_distribution()}
        # Exact formula: (1 - w)^2 + 0.05
        self.assertAlmostEqual(dist["champ_v1"]["weight"], (1.0 - 0.10) ** 2 + 0.05, places=6)
        self.assertAlmostEqual(dist["champ_v2"]["weight"], (1.0 - 0.50) ** 2 + 0.05, places=6)
        self.assertAlmostEqual(dist["champ_v3"]["weight"], (1.0 - 0.90) ** 2 + 0.05, places=6)
        self.assertGreater(dist["champ_v1"]["prob"], dist["champ_v2"]["prob"])
        self.assertGreater(dist["champ_v2"]["prob"], dist["champ_v3"]["prob"])

        rng = random.Random(42)
        counts = {"champ_v1": 0, "champ_v2": 0, "champ_v3": 0}
        for _ in range(1000):
            pick = self.roster.sample_opponents(1, rng=rng)
            counts[pick[0]["id"]] += 1
        self.assertGreater(counts["champ_v1"], counts["champ_v2"])
        self.assertGreater(counts["champ_v2"], counts["champ_v3"])

    def test_boss_hot_discovery_and_deactivation(self):
        boss = self._touch("bosses/rush_cannon.nnue")
        added = self.roster.scan_bosses()
        self.assertEqual(added, ["boss_rush_cannon"])
        entry = next(x for x in self.roster.opponents if x["id"] == "boss_rush_cannon")
        self.assertEqual(entry["type"], "boss")
        self.assertAlmostEqual(entry["elo"], 1560.0)
        self.assertAlmostEqual(entry["wr_vs_champ"], 0.50)
        self.assertTrue(entry["active"])

        # Removal marks inactive without erasing history
        boss.unlink()
        self.roster.scan_bosses()
        entry2 = next(x for x in self.roster.opponents if x["id"] == "boss_rush_cannon")
        self.assertFalse(entry2["active"])

    def test_elo_update_and_anchor_locked_at_1500(self):
        # Beat anchor 100% -> cand rises, anchor stays strictly 1500.0
        new_c, dc, do = self.roster.record_match(ANCHOR_ID, 1.0, 10, cand_elo=1560.0, k_cand=32.0, k_opp=16.0)
        self.assertGreater(dc, 0.0)
        self.assertEqual(do, 0.0)
        anchor = next(x for x in self.roster.opponents if x["id"] == ANCHOR_ID)
        self.assertEqual(anchor["elo"], ANCHOR_ELO)

        # Lose to anchor 0% -> cand drops, anchor STILL strictly 1500.0
        new_c2, dc2, do2 = self.roster.record_match(ANCHOR_ID, 0.0, 10, cand_elo=new_c, k_cand=32.0, k_opp=16.0)
        self.assertLess(dc2, 0.0)
        self.assertEqual(do2, 0.0)
        self.assertEqual(anchor["elo"], ANCHOR_ELO)

        # Regular HoF match: K_cand=32, K_opp=16 -> -delta_opp / delta_cand == 0.5
        p = self._touch("champ_v1.nnue")
        self.roster.add_champion(1, p, 1500.0, 5)
        _, dc3, do3 = self.roster.record_match("champ_v1", 0.75, 10, cand_elo=1500.0, k_cand=32.0, k_opp=16.0)
        self.assertAlmostEqual(dc3, 8.0, places=2)
        self.assertAlmostEqual(do3, -4.0, places=2)
        self.assertAlmostEqual(-do3 / dc3, 0.5, places=6)

    def test_hof_cap_24_uniform_thinning_keeps_files(self):
        paths = []
        for g in range(1, 31):
            p = self._touch(f"champ_v{g}.nnue")
            paths.append(p)
            elo = 1500.0 + (g * 5.0) + (200.0 if g in (5, 10, 12, 14, 16, 18) else 0.0)
            self.roster.add_champion(g, p, elo, round_no=g * 2, max_active=24)

        hofs = [o for o in self.roster.opponents if o["type"] == "hof"]
        active = [o for o in hofs if o["active"]]
        self.assertEqual(len(hofs), 30)
        self.assertEqual(len(active), 24)
        active_ids = {o["id"] for o in active}
        # Earliest 2
        self.assertIn("champ_v1", active_ids)
        self.assertIn("champ_v2", active_ids)
        # Latest 8
        for g in range(23, 31):
            self.assertIn(f"champ_v{g}", active_ids)
        # Top 6 Elo
        for g in (5, 10, 12, 14, 16, 18):
            self.assertIn(f"champ_v{g}", active_ids)
        # Never delete .nnue files on disk
        for p in paths:
            self.assertTrue(p.exists())

    def test_atomic_save_and_crush_quota_switch(self):
        self.assertEqual(self.roster.sampling_quotas(), (0.55, 0.25, 0.20))
        self.roster.update_zzz_crush(0.95)
        self.roster.update_zzz_crush(0.90)
        self.assertEqual(self.roster.sampling_quotas(), (0.55, 0.25, 0.20))
        self.roster.update_zzz_crush(0.92)
        self.assertEqual(self.roster.sampling_quotas(), (0.65, 0.30, 0.05))

        # Reload verifies atomic persistence and valid JSON
        reloaded = HallOfFameRoster(self.hof_dir)
        self.assertEqual(reloaded.zzz_crush_streak, 3)
        self.assertEqual(reloaded.sampling_quotas(), (0.65, 0.30, 0.05))
        raw = json.loads((self.hof_dir / "roster.json").read_text(encoding="utf-8"))
        self.assertIn("opponents", raw)
        self.assertFalse((self.hof_dir / "roster.json.tmp").exists())


if __name__ == "__main__":
    unittest.main()
