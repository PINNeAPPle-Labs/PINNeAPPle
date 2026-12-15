"""Unit tests for the parts of the challenge that do not need a solved case.

    python -m pytest examples/end_to_end/veriphysics_trust_challenge/tests -q

The tests use synthetic fields on the real lattice: a uniform stream (no divergence, no curl), a linear field with a
known divergence, and a perturbation of a good answer. They check the operators and the contract wiring, not the
science -- the science is what the stages measure and the report quotes.
"""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLE = os.path.dirname(HERE)
ROOT = os.path.abspath(os.path.join(EXAMPLE, "..", "..", ".."))
sys.path[:0] = [EXAMPLE, ROOT]

from vp_trust import checks, models, scenarios, volume  # noqa: E402
from vp_trust.checks import FieldCase  # noqa: E402


def synthetic(kind: str = "uniform", speed: float = 40.0) -> FieldCase:
    lat = volume.lattice()
    P = lat.points
    if kind == "uniform":
        U = np.tile([speed, 0.0, 0.0], (len(P), 1))
    elif kind == "linear":
        U = np.stack([P[:, 0] * speed, P[:, 1] * speed, P[:, 2] * speed], axis=-1)
    elif kind == "shear":
        U = np.stack([P[:, 2] * speed, 0 * P[:, 0], 0 * P[:, 0]], axis=-1)
    else:
        raise ValueError(kind)
    inside = np.zeros(len(P), bool)
    params = {"slant_deg": 25.0, "clearance": 0.05, "speed": speed}
    return FieldCase(id=kind, params=params, U=U, p=np.zeros(len(P)), inside=inside,
                     cp=np.full(1751, 0.0), cd=0.30, cl=0.10, cd_pressure=0.26, source="reference")


def test_lattice_is_the_declared_one():
    lat = volume.lattice()
    assert lat.shape == (100, 32, 36)
    assert lat.points.shape == (100 * 32 * 36, 3)
    assert lat.points[0, 0] == lat.xs[0] and np.isclose(lat.points[-1, 2], lat.zs[-1])


def test_mirror_flips_the_spanwise_component_only():
    lat = volume.lattice()
    U = synthetic("uniform").U.copy()
    U[:, 1] = 1.0
    ys, g = volume.full_vector(lat, U)
    assert len(ys) == 2 * len(lat.ys) - 1
    left, right = g[:, 0], g[:, -1]            # the two extremes are mirrors of each other
    assert np.allclose(left[..., 0], right[..., 0])          # streamwise even
    assert np.allclose(left[..., 1], -right[..., 1])         # spanwise odd
    assert np.allclose(g[:, len(lat.ys) - 1, :, 1], 1.0)     # the symmetry plane itself is unchanged


def test_mass_balance_of_a_uniform_stream_is_zero():
    lat = volume.lattice()
    mb = checks.mass_balance(lat, synthetic("uniform").U)
    assert mb["total"] > 0
    assert mb["relative"] < 1e-9


def test_continuity_separates_divergence_free_from_divergent():
    lat = volume.lattice()
    free = checks.continuity_residual(lat, synthetic("uniform").U, np.zeros(len(lat.points), bool))
    divergent = checks.continuity_residual(lat, synthetic("linear").U, np.zeros(len(lat.points), bool))
    assert free["relative"] < 1e-6
    assert divergent["relative"] > 0.5


def test_momentum_residual_runs_and_is_normalised():
    lat = volume.lattice()
    out = checks.momentum_residual(lat, synthetic("uniform").U, np.zeros(len(lat.points)), np.zeros(len(lat.points), bool))
    assert np.isfinite(out["relative"])
    assert out["points"] > 0


def test_perturbations_are_labelled_and_change_the_field():
    good = synthetic("uniform")
    for kind in ("speed_scale", "pressure_offset", "wake_fill", "noise", "blur"):
        bad = scenarios.perturb(good, kind, 0.05, rng=np.random.default_rng(0))
        assert bad.source == "perturbed"
        assert "controlled perturbation" in bad.note
        assert bad.id != good.id
        assert bad.U.shape == good.U.shape
    assert np.allclose(scenarios.perturb(good, "speed_scale", 0.1).U, good.U * 1.1)


def test_clean_prediction_passes_the_battery():
    ref = synthetic("uniform")
    results = checks.battery(ref, ref, tol={"mass_conservation": 0.02, "continuity_residual": 0.05,
                                            "momentum_residual": 0.10, "pressure_bounds": 0.05,
                                            "reference_agreement_field": 0.2, "reference_agreement_cd": 0.1,
                                            "validated_domain": 0.15})
    status = {c.name: c.status for c in results}
    assert status["conservation/mass_balance"] == "pass"
    assert status["conservation/continuity"] == "pass"
    assert status["validation/reference_field"] == "pass"


def test_a_scaled_field_is_caught_only_by_the_reference_comparison():
    """A uniform stream scaled by 25 % conserves mass and is divergence-free: the physics checks pass.

    That is the point of the battery and the reason the reference comparison is in it -- a field can be a perfect
    solution of the equations it is checked against and still be the wrong answer.
    """
    ref = synthetic("uniform")
    bad = scenarios.perturb(ref, "speed_scale", 0.25)
    results = {c.name: c for c in checks.battery(bad, ref)}
    assert results["validation/reference_field"].status == "fail"
    assert results["conservation/mass_balance"].status == "pass"          # in = out, on a uniform field
    assert results["conservation/continuity"].status == "pass"            # still divergence-free


def test_noise_breaks_continuity():
    ref = synthetic("uniform")
    noisy = scenarios.perturb(ref, "noise", 0.1, rng=np.random.default_rng(3))
    results = {c.name: c for c in checks.battery(noisy, ref)}
    assert results["conservation/continuity"].status == "fail"


def test_contract_judges_the_three_states():
    from vp_trust.scenarios import CONTRACT

    from pinneapple_veriphysics.check_record import CheckReport
    from pinneapple_veriphysics.contracts import CHECK_ALIASES as CONTRACT_ALIASES

    def report(statuses: dict[str, str]) -> CheckReport:
        out = []
        for name, st in statuses.items():
            if st == "not run":
                out.append(checks.CheckResult(name, "not run", message="not measured"))
            else:
                out.append(checks.CheckResult(name, st, value=0.0 if st == "pass" else 1.0, threshold=0.5))
        return CheckReport.of("t", out)

    alias_of = {check: aliases[0] for check, aliases in CONTRACT_ALIASES.items() if aliases}

    def build(default: str, overrides: dict[str, str] | None = None) -> CheckReport:
        st = {alias_of[a]: default for a in CONTRACT.required_checks if a in alias_of}
        for check, s in (overrides or {}).items():
            st[alias_of[check]] = s
        return report(st)

    accepted = CONTRACT.evaluate(build("pass"), domain_verdict={"status": "EMPIRICALLY_SUPPORTED"})
    assert accepted.status == "accepted"
    rejected = CONTRACT.evaluate(build("pass", {"mass_conservation": "fail"}),
                                 domain_verdict={"status": "EMPIRICALLY_SUPPORTED"})
    assert rejected.status == "rejected"
    missing = CONTRACT.evaluate(build("pass", {"reference_field": "not run"}),
                                domain_verdict={"status": "EMPIRICALLY_SUPPORTED"})
    assert missing.status == "inconclusive"
    out = CONTRACT.evaluate(build("pass"), domain_verdict={"status": "UNSUPPORTED", "reason": "outside"})
    assert out.status == "conditional"


def test_state_names_follow_the_contract():
    assert checks.state_of(None, "accepted")[0] == "APPROVED"
    assert checks.state_of(None, "rejected")[0] == "REJECTED"
    assert checks.state_of(None, "inconclusive")[0] == "UNVERIFIED"


def test_split_holds_the_measured_sweep_once():
    from pinneapple_autolab.study.dataset import StudyDataset

    ids = ["doe001", "doe002", "doe003", "doe004", "val_25.0", "val_30.0"]
    ds = StudyDataset(ids=ids, inputs=list(models.INPUTS), outputs=["CD"],
                      X=np.zeros((len(ids), 3)), Y=np.zeros((len(ids), 1)), fields={})
    sp = models.split(ds)
    assert set(sp["test"]) == {"val_25.0", "val_30.0"}
    assert set(sp["train"]) | set(sp["val"]) | set(sp["test"]) == set(ids)
    assert not set(sp["train"]) & set(sp["val"])


def test_every_perturbation_says_what_it_did():
    """A perturbation is a controlled corruption of a good answer, and it is labelled as one, never as a failure."""
    good = synthetic("uniform")
    for kind in ("speed_scale", "pressure_offset", "wake_fill", "noise", "blur"):
        bad = scenarios.perturb(good, kind, 0.1, other=synthetic("shear"))
        assert bad.source == "perturbed"
        assert kind in bad.note and "not a model failure" in bad.note
        assert bad.id != good.id
        assert bad.U.shape == good.U.shape


def test_pressure_offset_moves_the_skin_field_with_the_volume():
    """A pressure bias added to the volume is also a bias in Cp: the two representations are one prediction."""
    good = synthetic("uniform", speed=40.0)
    bad = scenarios.perturb(good, "pressure_offset", 0.1)
    assert np.allclose(bad.p - good.p, 0.1 * 40.0 ** 2)
    assert np.allclose(bad.cp - good.cp, 0.2)          # cp = 2 (p - p_inf) / U_inf^2
    # a constant bias differentiates away: the momentum equation cannot see it, which is why the skin field must
    lat = volume.lattice()
    assert np.isclose(checks.momentum_residual(lat, bad.U, bad.p, bad.inside)["relative"],
                      checks.momentum_residual(lat, good.U, good.p, good.inside)["relative"], rtol=1e-6)


def test_speed_scaled_field_obeys_the_equations_and_the_reference_catches_it():
    """The whole point of the example in one assertion: a field can be a solution and still be the wrong answer."""
    good = synthetic("uniform", speed=40.0)
    scaled = scenarios.perturb(good, "speed_scale", 0.2)
    lat = volume.lattice()
    t = checks.tolerances()
    for case in (good, scaled):
        assert checks.continuity_residual(lat, case.U, case.inside)["relative"] <= t["continuity_residual"]
        assert checks.momentum_residual(lat, case.U, case.p, case.inside)["relative"] <= t["momentum_residual"]
        assert checks.mass_balance(lat, case.U)["relative"] <= t["mass_conservation"]
    assert not np.isclose(float(scaled.cd), float(good.cd))       # the forces moved with the freestream


def test_the_wall_check_is_not_dressed_up_as_a_verdict():
    """The lattice resolves no boundary layer, so the row says so instead of inventing a number to compare."""
    case = synthetic("uniform")
    row = [c for c in checks.battery(case, case) if c.name == "physics/wall_velocity"][0]
    assert row.status == "not run"
    assert "boundary layer" in row.message and row.value is None


def test_the_domain_radius_is_one_design_spacing():
    from pinneapple_autolab.study.dataset import StudyDataset

    ids = ["a", "b", "c"]
    X = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    ds = StudyDataset(ids=ids, inputs=list(models.INPUTS), outputs=["CD"], X=X, Y=np.zeros((3, 1)), fields={},
                      bounds={k: (0.0, 1.0) for k in models.INPUTS})
    rule = scenarios.domain_rule(ds, {"a": {}, "b": {}, "c": {}})
    assert float(rule["radius"]) == float(rule["median_nn"])
    assert rule["radius"] < rule["radius_two_spacings"]
