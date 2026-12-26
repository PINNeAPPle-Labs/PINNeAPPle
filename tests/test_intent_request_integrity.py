import unittest

from pinneapple_intent import StudyContract, compile_study


class RequestIntegrity(unittest.TestCase):
    def test_explicit_range_cannot_be_approved_as_last_endpoint(self):
        for text in (
            "Varrer diâmetro de 20 a 80 mm e vazão de 0,1 a 0,5 m³/h, perda de carga de água.",
            "Sweep pipe diameter from 20 to 80 mm and flow rate from 1 to 6 m3/h.",
        ):
            out = compile_study(text, mode="physics_ai")
            self.assertNotIsInstance(out, StudyContract)
            self.assertIn("range", out.reason)

    def test_valid_laminar_and_turbulent(self):
        text = ("Water at 20 C in circular pipe of 50 mm diameter and 40 m length, "
                "flow rate 0.3 m3/h, viscosity 1.002 mPa*s, pressure drop.")
        result = compile_study(text)
        self.assertIsInstance(result, StudyContract)
        self.assertEqual(result.status, "ready")
        rejected = compile_study(text.replace("0.3 m3/h", "3 m3/h"))
        self.assertNotIsInstance(rejected, StudyContract)
        self.assertIn("Reynolds", rejected.reason)

    def test_no_straight_pipe_fallback_for_local_losses(self):
        text = ("Water at 20 C in circular pipe of 50 mm diameter and 40 m length "
                "with 2 bends, flow rate 0.3 m3/h, viscosity 1.002 mPa*s, pressure drop.")
        result = compile_study(text)
        self.assertNotIsInstance(result, StudyContract)
        self.assertIn("local losses", result.reason)

if __name__ == "__main__":
    unittest.main()
