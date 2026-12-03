"""Unit and conservation checks for a small explicit finite-volume run."""
import unittest

import numpy as np

from enthalpy_control import HL, HS, LATENT, TL, TS, T0, Grid, temp_from_h


class TestEnthalpyControl(unittest.TestCase):
    def test_enthalpy_to_temperature_at_phase_edges(self):
        self.assertEqual(temp_from_h(0.),T0)
        self.assertEqual(temp_from_h(HS),TS)
        self.assertEqual(temp_from_h(HL),TL)
        self.assertLess(temp_from_h(HS+LATENT/2),(TS+TL)/2)

    def test_zero_source_maintains_ambient(self):
        val=Grid(40e-6).solve(.8,0.,duration=.00004)
        np.testing.assert_allclose(val["temperature"],T0,atol=1e-12)
        self.assertEqual(val["solidus_length_um"],0.)

    def test_transient_energy_audit_and_half_beam(self):
        val=Grid(40e-6).solve(.8,50.,duration=.0001)
        self.assertAlmostEqual(val["power_in_half_w"],25.,places=6)
        self.assertLess(abs(val["energy_closure_residual_w"]),1e-7)
        self.assertGreater(val["storage_rate_half_w"],0.)


if __name__=="__main__":
    unittest.main()
