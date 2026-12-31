import unittest

from pinneapple_systems.digital_twin.pcv332 import from_prompt, simulate


class TestValve(unittest.TestCase):
    def test_balance(self):
        for row in simulate(0, 18)["stuck"][15:]:
            self.assertAlmostEqual(row["bar"], 12 + (row["t"] - 15) * 1.18 / 30)

    def test_equilibrium(self):
        data = simulate(52, 0)
        self.assertEqual(data["stuck"], data["normal"])
        self.assertEqual(data["normal"][-1]["bar"], 12)

    def test_fault(self):
        data = simulate()
        self.assertEqual(len(data["normal"]), 121)
        self.assertGreater(data["stuck"][-1]["bar"], data["normal"][-1]["bar"])
        self.assertEqual(data["stuck"][-1]["pct"], 52)

    def test_gas_flows(self):
        rows = simulate(0, 18)["stuck"]
        self.assertEqual(rows[14]["inlet_kg_s"], 1)
        self.assertEqual(rows[14]["outlet_kg_s"], 1)
        self.assertAlmostEqual(rows[15]["inlet_kg_s"], 1.18)
        self.assertEqual(rows[15]["outlet_kg_s"], 0)

    def test_linear_outlet_solution(self):
        # With fixed 52% opening, the time constant is 30 * 12 seconds.
        import math

        for row in simulate()["stuck"][15:]:
            exact = 12 + 2.16 * (1 - math.exp(-(row["t"] - 15) / 360))
            self.assertAlmostEqual(row["bar"], exact, delta=0.0001)

    def test_model(self):
        self.assertEqual(from_prompt("test", llm=lambda _: '{"step_pct":12,"stuck_pct":42}'),
                         simulate(42, 12))
        for bad in ['{}', '{"step_pct":0,"stuck_pct":true}', '{"step_pct":51,"stuck_pct":0}']:
            with self.assertRaises(ValueError):
                from_prompt("test", llm=lambda _, bad=bad: bad)
