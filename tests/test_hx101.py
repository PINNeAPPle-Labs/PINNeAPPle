import math
import unittest

from pinneapple_systems.digital_twin.hx101 import simulate


class TestCounterflow(unittest.TestCase):
    def test_equal_capacity_limit(self):
        case = simulate(cold_kg_s=1)["clean"]
        self.assertAlmostEqual(case["effectiveness"], 5 / (4.18 + 5))

    def test_energy_balance_and_lmtd(self):
        for hot_flow, cold_flow in [(1, 1.5), (2, .7), (.1, 10), (10, .1)]:
            study = simulate(hot_kg_s=hot_flow, cold_kg_s=cold_flow)
            for r in (study["clean"], study["operating"]):
                self.assertAlmostEqual(4.18 * hot_flow * (85 - r["hot_out"]), r["kw"])
                self.assertAlmostEqual(4.18 * cold_flow * (r["cold_out"] - 20), r["kw"])
                a, b = 85 - r["cold_out"], r["hot_out"] - 20
                self.assertAlmostEqual(r["ua"] * (a - b) / math.log(a / b), r["kw"], places=7)
                self.assertAlmostEqual(r["profile"][0][1], r["cold_out"])
                self.assertAlmostEqual(r["profile"][-1][0], r["hot_out"])
                self.assertTrue(all(h > c for h, c in r["profile"]))
            self.assertLess(study["operating"]["kw"], study["clean"]["kw"])

    def test_limits(self):
        for params in [{"hot_c": 20}, {"loss_pct": 101}, {"cold_kg_s": 0},
                       {"hot_c": True}, {"cold_c": math.nan}, {"unknown": 2}]:
            with self.assertRaises(ValueError):
                simulate(**params)

    def test_geometry_changes_duty(self):
        a = simulate(tubes=7, length_m=2, diameter_mm=16)
        b = simulate(tubes=7, length_m=4, diameter_mm=16)
        self.assertAlmostEqual(b["area_m2"], 2 * a["area_m2"])
        self.assertAlmostEqual(b["clean"]["ua"], 2 * a["clean"]["ua"])
        self.assertGreater(b["operating"]["kw"], a["operating"]["kw"])
        for bad in [dict(tubes=8), dict(length_m=-1), dict(diameter_mm=33)]:
            with self.assertRaises(ValueError):
                simulate(**bad)

    def test_step_roundtrip(self):
        import tempfile
        from pathlib import Path

        try:
            import cadquery as cq
        except ImportError:
            self.skipTest("Optional CadQuery unavailable")
        from pinneapple_systems.digital_twin.hx101_cad import export_step

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.step"
            export_step(simulate(tubes=7, length_m=2, diameter_mm=16), path)
            parts = cq.importers.importStep(str(path)).solids().vals()
            self.assertEqual(len(parts), 18)
            self.assertTrue(all(part.isValid() for part in parts))
            tubes = [s for s in parts if abs(s.BoundingBox().xlen - 2036) < .01]
            self.assertEqual(len(tubes), 7)
            self.assertAlmostEqual(tubes[0].BoundingBox().ylen, 16, places=4)
