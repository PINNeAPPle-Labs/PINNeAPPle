"""Pure evidence-checker fixtures; no solver is invoked by these tests."""

import math
import runpy
import tempfile
import unittest
from pathlib import Path

import numpy as np

CHECKER = runpy.run_path(
    str(
        Path(__file__).resolve().parents[1]
        / "benchmarks"
        / "native_closed_box"
        / "convergence"
        / "check_baseline.py"
    )
)


def fixture_fields(n=4):
    shape = (n, n, 2 * n)
    coordinates = np.stack(
        np.meshgrid(*[(np.arange(k) + 0.5) / n for k in shape], indexing="ij"), axis=-1
    )
    return {
        "coordinates": coordinates,
        "time": np.arange(0.0, 13.0, 2.0),
        "velocity": np.zeros((7, *shape, 3)),
        "pressure_correction": np.zeros((7, *shape)),
        "face_x": np.zeros((n + 1, n, 2 * n)),
        "face_y": np.zeros((n, n + 1, 2 * n)),
        "face_z": np.zeros((n, n, 2 * n + 1)),
    }


class TestStagedEvidenceChecker(unittest.TestCase):
    def test_field_contract_refuses_shape_time_and_nonfinite_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "fixture.npz"
            fields = fixture_fields()
            np.savez_compressed(p, **fields)
            loaded = CHECKER["load_fields"](p, 4)
            np.testing.assert_array_equal(
                loaded["pressure_correction"], fields["pressure_correction"]
            )
            for key, wrong in (
                ("pressure_correction", np.zeros((4, 4, 8))),
                ("time", np.arange(7.0)),
                ("velocity", np.full((7, 4, 4, 8, 3), np.nan)),
            ):
                with self.subTest(key=key):
                    changed = dict(fields)
                    changed[key] = wrong
                    np.savez_compressed(p, **changed)
                    with self.assertRaises(ValueError):
                        CHECKER["load_fields"](p, 4)
            changed = dict(fields)
            changed["extra"] = np.zeros(1)
            np.savez_compressed(p, **changed)
            with self.assertRaisesRegex(ValueError, "archive members"):
                CHECKER["load_fields"](p, 4)

    def test_final_face_checks_see_boundary_flux_and_velocity_disagreement(self):
        fields = fixture_fields()
        clean = CHECKER["face_checks"](fields, 4)
        self.assertTrue(all(value == 0 for value in clean.values()))
        fields["face_x"][-1, 0, 0] = 0.5
        detected = CHECKER["face_checks"](fields, 4)
        self.assertEqual(detected["final_max_normal_wall_velocity_over_U"], 0.5)
        self.assertEqual(detected["final_signed_net_boundary_flux_over_UB2"], 0.5 / 16)
        self.assertGreater(detected["final_max_divergence_U_over_B"], 0)
        self.assertGreater(detected["final_face_to_cell_velocity_max_abs_error_over_U"], 0)

    def test_reproduction_refuses_changed_or_unknown_numeric_metrics(self):
        check = CHECKER["compare_numeric_records"]
        self.assertEqual(
            check({"group": {"value": 0.5}}, {"group": {"value": 0.5}}, 1e-8, 1e-13)["count"], 1
        )
        with self.assertRaisesRegex(ValueError, "mismatch"):
            check({"value": 0.6}, {"value": 0.5}, 1e-8, 1e-13)
        with self.assertRaisesRegex(ValueError, "Unknown"):
            check({"unknown": 0.5}, {"value": 0.5}, 1e-8, 1e-13)

    def test_adjacent_pair_rejects_tampered_records_and_altered_interior_fields(self):
        check = CHECKER["verify_adjacent_pair"]
        coarse, fine = fixture_fields(4), fixture_fields(6)
        # Constant field with known independent profile and volume L2 = 1/2.
        coarse["velocity"][:] = 1.0
        fine["velocity"][:] = 2.0
        coarse_prediction, fine_prediction = np.ones(4), np.full(4, 2.0)
        expected = {"profile_relative_l2": 0.5, "common_volume_relative_l2": 0.5}
        pair = check(coarse, fine, coarse_prediction, fine_prediction, expected, 1e-8, 1e-13)
        for value in pair.values():
            self.assertAlmostEqual(value, 0.5)
        for key in expected:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "mismatch"):
                check(
                    coarse,
                    fine,
                    coarse_prediction,
                    fine_prediction,
                    {**expected, key: 0.4},
                    1e-8,
                    1e-13,
                )
        with self.assertRaisesRegex(ValueError, "mismatch"):
            check(coarse, fine, 0.5 * coarse_prediction, fine_prediction, expected, 1e-8, 1e-13)
        for invalid in (float("nan"), float("inf"), True, "0.5"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                check(
                    coarse,
                    fine,
                    coarse_prediction,
                    fine_prediction,
                    {**expected, "common_volume_relative_l2": invalid},
                    1e-8,
                    1e-13,
                )
        # Change an earlier interior field while leaving final face data and
        # supplied marker vectors/records unchanged.
        fine["velocity"][2, 1, 1, 1, 2] = 4.0
        with self.assertRaisesRegex(ValueError, "mismatch"):
            check(coarse, fine, coarse_prediction, fine_prediction, expected, 1e-8, 1e-13)

    def test_adjacent_pair_refuses_missing_records_and_undefined_denominator(self):
        check = CHECKER["verify_adjacent_pair"]
        coarse, fine = fixture_fields(4), fixture_fields(6)
        coarse["velocity"][:] = 1.0
        fine["velocity"][:] = 2.0
        a, b = np.ones(4), np.full(4, 2.0)
        with self.assertRaises(ValueError):
            check(coarse, fine, a, b, {"profile_relative_l2": 0.5}, 1e-8, 1e-13)
        with self.assertRaises(ValueError):
            check(
                coarse,
                fine,
                a,
                np.zeros(4),
                {"profile_relative_l2": 0.5, "common_volume_relative_l2": 0.5},
                1e-8,
                1e-13,
            )

    def test_effective_order_is_only_reported_for_aligned_differences(self):
        meshes = (16, 24, 32)
        vectors = [np.array([1.0, 2.0]) + np.array([0.7, -0.2]) / n**2 for n in meshes]
        good = CHECKER["order_diagnostic"](vectors, meshes)[0]
        self.assertTrue(math.isclose(good["effective_order"], 2.0, rel_tol=1e-10))
        unaligned = [np.array([1.0, 0.0]), np.array([0.0, 0.0]), np.array([0.0, 0.5])]
        bad = CHECKER["order_diagnostic"](unaligned, meshes)[0]
        self.assertIsNone(bad["effective_order"])

    def test_verdict_requires_two_spatial_pairs_and_finest_temporal_evidence(self):
        gates = {
            "required_consecutive_spatial_pairs": 2,
            "profile_relative_l2_max": 0.01,
            "common_volume_relative_l2_max": 0.02,
            "fixed_mesh_half_step_profile_relative_l2_max": 0.002,
            "fixed_mesh_half_step_volume_relative_l2_max": 0.004,
        }
        good = {"profile_relative_l2": 0.005, "common_volume_relative_l2": 0.01}
        time = {"profile_relative_l2": 0.001, "common_volume_relative_l2": 0.002}
        verdict = CHECKER["spatial_verdict"]
        self.assertEqual(verdict([good, good], None, True, gates), "REVIEW")
        self.assertEqual(verdict([good], time, True, gates), "REVIEW")
        self.assertEqual(verdict([good, good], time, False, gates), "REJECT")
        self.assertEqual(verdict([good, good], time, True, gates), "PASS")


if __name__ == "__main__":
    unittest.main()
