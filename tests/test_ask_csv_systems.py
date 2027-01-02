import json
import unittest

import numpy as np

import pinneapple as pp


def query(header, data):
    text = header + "\n" + "\n".join(",".join(f"{v:.12g}" for v in row) for row in data)
    return pp.ask("sindy csv", csv_text=text)


class TestCSVSystems(unittest.TestCase):
    def test_oscillator_and_holdout(self):
        t = np.linspace(0, 10, 301)
        data = np.c_[t, np.cos(t), -np.sin(t)]
        a = query("t,x,y", data)
        self.assertEqual(a["numerical_status"], "PASS")
        self.assertAlmostEqual(a["terms"]["x"]["y"]["coefficient"], 1, places=4)
        self.assertAlmostEqual(a["terms"]["y"]["x"]["coefficient"], -1, places=4)
        data[240:, 2] += 1
        b = query("t,x,y", data)
        self.assertEqual(a["terms"], b["terms"])
        self.assertEqual(a["series"]["y"]["second"], b["series"]["y"]["second"])
        self.assertEqual(b["numerical_status"], "REVIEW")

    def test_three_states(self):
        t = np.linspace(0, 10, 301)
        a = query("t,x,y,z", np.c_[t, np.cos(t), -np.sin(t), np.exp(-t/2)])
        self.assertEqual(set(a["series"]), {"x", "y", "z"})
        self.assertAlmostEqual(a["terms"]["z"]["z"]["coefficient"], -.5, places=4)
        json.dumps(a, allow_nan=False)

    def test_field(self):
        x = np.linspace(0, 1, 49)
        t = np.linspace(0, 1, 65)
        u = sum(np.outer(np.exp(-.03*(k*np.pi)**2*t), np.sin(k*np.pi*x))/k for k in (1, 2, 3))
        header = "t," + ",".join(map(str, x))
        a = query(header, np.c_[t, u])
        self.assertAlmostEqual(a["terms"]["u_xx"]["coefficient"], .03, delta=.001)
        self.assertEqual(np.shape(a["forecast"]), (13, 49))
        self.assertLess(a["checks"]["RMSE / amplitude"]["value"], .001)
        if a["failed_checks"]:
            self.assertEqual(a["numerical_status"], "REVIEW")
        u[52:, :] += 1
        b = query(header, np.c_[t, u])
        self.assertEqual(a["forecast"], b["forecast"])
        self.assertEqual(b["numerical_status"], "REVIEW")
        with self.assertRaises(ValueError):
            query(header, np.c_[t, u+t[:, None]])

    def test_invalid_channels(self):
        t = np.arange(120)
        for header in ["t,x,x", "t,y,x", "t,x,a"]:
            with self.assertRaises(ValueError):
                query(header, np.c_[t, t, t])
