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
