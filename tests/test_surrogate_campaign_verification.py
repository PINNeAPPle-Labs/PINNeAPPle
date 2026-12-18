"""Measured gate records are preserved; absent or failed checks cannot pass."""
import unittest

from pinneapple_arena.fieldbench.tuning import _gate_evidence
from pinneapple_neural.auto_surrogate import Budget, CandidateRejected, _campaign
from pinneapple_veriphysics.check_record import CheckReport, CheckResult
from pinneapple_veriphysics.findings import FAIL, NOT_RUN, PASS


class VerificationTests(unittest.TestCase):
    def test_pass_not_run_missing_and_fail_remain_distinct(self):
        success = CheckResult("boundary", PASS, 0.01, 0.03)
        report = CheckReport.of("validation", [success])
        evidence = _gate_evidence(report, ("boundary",))
        self.assertTrue(evidence["passed"])
        self.assertEqual(evidence["qualification"], "NOT_ASSESSED")
        self.assertFalse(_gate_evidence(report, ("residual",))["passed"])
        incomplete = CheckReport.of("incomplete", [success, CheckResult("residual", NOT_RUN)])
        # Aggregated CheckReport.status can be PASS despite a NOT_RUN record.
        self.assertEqual(incomplete.status, PASS)
        self.assertFalse(_gate_evidence(incomplete, ("boundary", "residual"))["passed"])
        failed = CheckReport.of("failed", [CheckResult("boundary", FAIL, 0.1, 0.03)])
        self.assertFalse(_gate_evidence(failed)["passed"])

    def test_no_claim_from_boolean_empty_duplicate_or_nonfinite(self):
        self.assertTrue(_gate_evidence(True)["passed"])
        self.assertFalse(_gate_evidence(True, ("boundary",))["passed"])
        self.assertFalse(_gate_evidence(CheckReport.of("empty", []))["passed"])
        x = CheckResult("boundary", PASS, 0.01)
        self.assertFalse(_gate_evidence(CheckReport.of("duplicate", [x, x]))["passed"])
        x = CheckResult("boundary", PASS, float("nan"))
        self.assertFalse(_gate_evidence(CheckReport.of("nonfinite", [x]))["passed"])

    def test_rejected_candidate_keeps_existing_check_report(self):
        report = CheckReport.of("validation", [CheckResult("residual", FAIL, 1.0, 0.01)])

        def evaluate(name, *args):
            if name == "bad":
                raise CandidateRejected("validation physics gate rejected",
                                        {"validation_gate": _gate_evidence(report), "normalized_rmse": 0.001})
            return 0.5, object(), (), {}

        result = _campaign([("bad", {}, {}), ("ok", {}, {})], evaluate,
                           budget=Budget(max_trials=2), seeds=(0,), rejected={})
        self.assertEqual(result.best.architecture, "ok")
        rejected = result.trials[0]
        self.assertEqual(rejected.status, "rejected")
        self.assertEqual(rejected.details[0]["validation_gate"]["report"]["results"][0]["status"], FAIL)


if __name__ == "__main__":
    unittest.main()
