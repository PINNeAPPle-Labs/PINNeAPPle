import unittest

import numpy as np

from pinneapple_systems.digital_twin.mmhx import cell, simulate


class TestFin(unittest.TestCase):
    def test_channel_limit(self):
        # Parallel plates at z = 0 and 6 lattice units. nu = 0.1.
        u = np.asarray(cell(fins=False)["slices"])[:, 0, 0]
        z = np.arange(.5, 6)
        exact = .0003*z*(6-z)/.2
        self.assertLess(np.linalg.norm(u-exact)/np.linalg.norm(exact), .03)

    def test_thickness(self):
        cases = [simulate(t) for t in (.2, .4, .6)]
        for case in cases:
            self.assertTrue(all(case["checks"].values()))
            self.assertEqual(case["experimental_rows"], 0)
            self.assertEqual(case["status"], "unvalidated")
            self.assertEqual(np.shape(case["flow"]["slices"]), (6,12,24))
            self.assertLess(case["materials"][0]["efficiency"], case["materials"][1]["efficiency"])
        for a, b in zip(cases, cases[1:]):
            self.assertGreater(a["flow"]["flux"], b["flow"]["flux"])

    def test_bounds(self):
        for bad in [dict(h=0), dict(h=501), dict(thickness_mm=.3)]:
            with self.assertRaises(ValueError):
                simulate(**bad)

    def test_network_endpoints(self):
        for h in (10, 500):
            for m in simulate(h=h)["materials"]:
                self.assertLess(m["relative_l2"], .001)
                self.assertAlmostEqual(m["predicted"], m["efficiency"], delta=.0001)

    def test_vector_export(self):
        import xml.etree.ElementTree as ET

        from pinneapple_systems.digital_twin.mmhx import vti

        case = simulate()
        fields = ET.fromstring(vti(case)).findall(".//DataArray")
        velocity = np.fromstring(fields[0].text, sep=" ").reshape(8, 12, 24, 3)
        wall = np.fromstring(fields[1].text, sep=" ").reshape(8, 12, 24).astype(bool)
        self.assertTrue(np.all(velocity[wall] == 0))
        self.assertAlmostEqual(velocity[..., 0][~wall].mean(), case["flow"]["mean"])

    def test_conjugate_energy(self):
        from pinneapple_systems.digital_twin.mmhx_cht import study

        for k in [16, 320]:
            case = study(conductivity=k)
            self.assertEqual(case["theta"].shape, (6, 12, 24))
            self.assertTrue(np.all((case["theta"] >= 0) & (case["theta"] <= 1+1e-8)))
            self.assertLess(case["imbalance"], 1e-7)
            self.assertGreater(case["w_per_k"], 0)
            self.assertLess(case["fluid_mean"], 1)

    def test_periodic_geometry(self):
        # A different strip length and offset must change the solid mask.
        self.assertNotEqual(cell()["solid"], cell(strip=6, offset=4)["solid"])
        with self.assertRaises(ValueError):
            cell(scale=0)
