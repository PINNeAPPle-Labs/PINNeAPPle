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

    def test_laminar_hagen_poiseuille(self):
        flow = simulate(material="inox", hot_kg_s=.1)["flow"]
        self.assertEqual(flow["regime"], "laminar")
        self.assertEqual(flow["nu"], 3.66)
        dp = 128 * .000547 * 3 * (.1 / 988 / 19) / (math.pi * .017**4)
        self.assertAlmostEqual(flow["dp_pa"], dp)

    def test_material_resistance(self):
        case = simulate(material="inox")
        self.assertEqual(case["flow"]["regime"], "turbulento")
        self.assertAlmostEqual(case["materials"]["inox"]["kw"], case["operating"]["kw"])
        self.assertGreater(case["materials"]["cobre"]["kw"], case["operating"]["kw"])
        self.assertAlmostEqual(case["operating"]["kw"], 4.18 * (85-case["operating"]["hot_out"]))
        self.assertEqual(simulate(tubes=37)["flow"]["regime"], "transição")
        with self.assertRaises(ValueError):
            simulate(material="unknown")

    def test_screen(self):
        from pinneapple_systems.digital_twin.hx101 import screen

        rows = screen(simulate(material="inox"))
        self.assertEqual(len({(r["tubes"], r["diameter"], r["length"]) for r in rows}), 27)
        self.assertEqual([r["area"] for r in rows], sorted(r["area"] for r in rows))
        for r in rows:
            self.assertGreater(r["dp"], 0)
            self.assertTrue(0 < r["kw"] < 4.18 * 65)

    def test_radial_poiseuille(self):
        from pinneapple_systems.digital_twin.hx101_flow import solve

        result = solve(.017, 3, .1/19, 64)
        reference = 128 * .000547 * 3 * (.1/19) / (988 * math.pi * .017**4)
        self.assertAlmostEqual(result["dp"], reference, places=8)
        self.assertEqual(result["velocity"][0], 0)
        for radius, v in zip(result["radius_fraction"], result["velocity"]):
            self.assertAlmostEqual(v, result["velocity"][-1]*(1-radius**2))

    def test_pressure_surrogate(self):
        from pinneapple_systems.digital_twin.hx101_flow import evaluate, predict

        data = evaluate(simulate(), 17)
        self.assertEqual(data["status"], "unvalidated")
        self.assertTrue(all(data["checks"].values()))
        self.assertFalse({x["flow"] for x in data["train"]} & {x["flow"] for x in data["held"]})
        self.assertEqual(len(data["held"]), 12)
        with self.assertRaises(ValueError):
            predict(data["model"], 2)
        with self.assertRaises(ValueError):
            evaluate(simulate(), 20)
        self.assertNotIn("model", evaluate(simulate(tubes=37)))
