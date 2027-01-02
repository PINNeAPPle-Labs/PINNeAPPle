import unittest

import numpy as np

from pinneapple_analysis.critical_events import gradient_trend, screen_upper_bound


class TestCriticalEvents(unittest.TestCase):
    def test_burgers_refinement(self):
        # u0(a)=-sin(a), x=a-t*sin(a). First crossing at t=1.
        times = np.linspace(0, 0.8, 9)
        errors = []
        for n in (33, 129, 513):
            x = np.linspace(-np.pi, np.pi, n)
            a = np.broadcast_to(x, (len(times), n)).copy()
            for _ in range(15):
                a -= (a - times[:, None] * np.sin(a) - x) / (1 - times[:, None] * np.cos(a))
            np.testing.assert_allclose(a - times[:, None] * np.sin(a), np.tile(x, (9, 1)), atol=1e-12)
            result = gradient_trend(times, x, -np.sin(a))
            self.assertLess(abs(result.location), x[1] - x[0])
            errors.append(abs(result.candidate_time - 1))
        self.assertTrue(errors[0] > errors[1] > errors[2])
        self.assertLess(errors[-1], 0.001)

    def test_stationary_and_saturating(self):
        t = np.arange(5)
        for y in (np.zeros(5), np.ones(5), [1, 2, 3, 3.1, 3.2]):
            self.assertIsNone(gradient_trend(t, [0, 1], np.outer(y, [0, 1])).candidate_time)

    def test_bad_inputs(self):
        for x in ([1, 1], [0, np.nan], [1, 0]):
            with self.assertRaises(ValueError):
                gradient_trend(range(5), x, np.ones((5, 2)))
        with self.assertRaises(ValueError):
            screen_upper_bound([[1]], sum, 0, reference=lambda p: np.inf)

    def test_reference_budget(self):
        calls = []

        def solver(p):
            calls.append(p)
            return 5 - p[0]

        rows = screen_upper_bound([[1], [3], [3], [2]], sum, 2, reference=solver, budget=2)
        self.assertEqual(calls, [(3,), (2,)])
        self.assertEqual([r.status for r in rows], ["reference_within", "reference_exceeds", "unchecked"])
        self.assertEqual(screen_upper_bound([[3]], sum, 2)[0].status, "candidate")
