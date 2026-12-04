"""The proof's own apparatus: the inviscid answer against d'Alembert, the lattice, and the judge's wiring."""
from __future__ import annotations

import numpy as np
import pytest

from pinneapple_autolab.domains import airfrans_figures as figures
from pinneapple_autolab.domains import airfrans_proof as proof
from pinneapple_simulation.pipelines.airfrans_benchmark.identity import CaseIdentity

CASE = "airFoil2D_SST_31.534_-3.342_0.303_3.977_17.149"


@pytest.fixture(scope="module")
def identity() -> CaseIdentity:
    return CaseIdentity.from_name(CASE)


def test_the_lattice_is_fixed_and_the_body_is_masked(identity):
    grid = proof.lattice()
    assert grid.shape == (proof.LATTICE["nx"] * proof.LATTICE["ny"], 2)
    points, n_lattice, n_wall, inside = proof.probe_set(identity, grid)
    assert n_lattice + n_wall == len(points)
    assert 0 < n_lattice < len(grid)          # some of the lattice is inside the section
    assert n_wall == 2 * 161                  # both surfaces, offset off the wall
    assert inside.sum() == len(grid) - n_lattice


def test_the_inviscid_answer_has_no_drag_and_the_lift_the_camber_line_implies(identity):
    values = proof.panel_quantities(identity, proof.lattice())
    # d'Alembert: the inviscid drag is zero, and what is left is the quadrature of a lifting contour
    assert abs(values["cd"]) < 0.05
    assert values["cd_viscous"] == 0.0
    # the pressure the panels integrate to and the circulation the section carries are two computations of one number
    assert abs(values["cl"] - values["kj_lift"]) < 0.05 * abs(values["kj_lift"])
    # a stagnation point on the section, and the no-penetration condition on the panels
    assert 0.85 <= max(values["cp_wall"]) <= 1.05
    assert values["no_penetration"] < 1e-2


def test_the_integral_layer_adds_friction_and_leaves_the_pressure_alone(identity):
    panels = proof.panel_quantities(identity, proof.lattice())
    integral = proof.integral_quantities(identity, proof.lattice())
    assert integral["cl"] == pytest.approx(panels["cl"])
    assert integral["cd_viscous"] > 0.0
    assert integral["cd"] == pytest.approx(integral["cd_pressure"] + integral["cd_viscous"])


def test_the_five_methods_are_distinct_and_say_what_they_assume():
    assert len(proof.VARIANT_KEYS) == 5
    assert {proof.VARIANTS[k].kind for k in proof.VARIANT_KEYS} == {"panel", "integral", "rans"}
    for key in proof.VARIANT_KEYS:
        assert proof.VARIANTS[key].assumption and proof.VARIANTS[key].what_it_leaves_out


def _record(case_id: str, cd: float, cl: float) -> dict:
    return {"case_id": case_id, "ok": True, "cd": cd, "cl": cl, "cd_pressure": cd * 0.3,
            "cd_viscous": cd * 0.7, "reynolds": 2.0e6, "aoa_deg": 3.0, "cp_wall": [0.98, -0.4],
            "no_penetration": 1e-3, "kj_lift": cl, "mesh_quality": {"ok": True},
            "run": {"solver_ok": True}, "wall_speed_ratio": 1e-6, "profile": {"assumption": "a" * 10}}


def test_the_judge_decides_from_the_checks_and_the_reference():
    record = _record(CASE, cd=0.0112, cl=-0.31)
    truth = {CASE: {"cd": 0.0112, "cl": -0.31}}
    judged = proof.judge("rans_wall", [record], truth)
    # the layer never authorises on its own: the best it says without a recorded expert decision is "review required"
    assert judged["status"] == "review required"
    assert {c["check_id"] for c in judged["checks"]} >= {"solver_converged", "wall_friction_present",
                                                        "drag_decomposition"}

    wrong = _record(CASE, cd=0.0078, cl=-0.28)
    judged = proof.judge("rans_coarse", [wrong], truth)
    assert judged["status"] == "failed"
    assert "above" in judged["reason"].lower() or "criterion" in judged["reason"].lower()


def test_a_check_that_did_not_run_is_never_a_pass():
    record = _record(CASE, cd=0.0112, cl=-0.31)
    record.pop("cd_viscous")                       # nothing measured the friction: the check cannot pass
    record["cd_pressure"] = 0.0112
    judged = proof.judge("rans_coarse", [record], {CASE: {"cd": 0.0112, "cl": -0.31}})
    friction = next(c for c in judged["checks"] if c["check_id"] == "wall_friction_present")
    assert friction["passed"] is None


def test_the_detection_table_reads_the_data_and_the_layer_separately():
    truth = {CASE: {"cd": 0.01, "cl": 0.5}}
    good = _record(CASE, cd=0.0105, cl=0.51)
    bad = _record(CASE, cd=0.002, cl=0.5)
    judgements = {"rans_wall": proof.judge("rans_wall", [good], truth),
                  "rans_coarse": proof.judge("rans_coarse", [bad], truth)}
    errors = {"rans_wall": {CASE: proof.quantity_errors(good, truth[CASE])},
              "rans_coarse": {CASE: proof.quantity_errors(bad, truth[CASE])}}
    table = proof.detection_table(judgements, errors)
    rows = {row["variant"]: row for row in table["rows"]}
    assert rows["rans_wall"]["accuracy_says_valid"] is True
    assert rows["rans_coarse"]["accuracy_says_valid"] is False
    assert table["total"] == 2
    assert table["agree"] == 2


def test_the_figures_draw_from_a_record(tmp_path, identity):
    figures.style()
    record = _record(CASE, cd=0.0078, cl=-0.28)
    record.update({"cp_field": [float("nan")] * len(proof.lattice()),
                   "u_field": [float("nan")] * len(proof.lattice()),
                   "v_field": [float("nan")] * len(proof.lattice()),
                   "cp_wall": list(np.linspace(1.0, -0.5, 322)), "wall_upper": [1] * 161 + [0] * 161})
    judged = proof.judge("rans_coarse", [record], {CASE: {"cd": 0.0112, "cl": -0.31}})
    judged.pop("case")
    judged.pop("assessment")
    target = tmp_path / "method.png"
    figures.method_figure(identity, record, {"cd": 0.0112, "cl": -0.31}, judged,
                          proof.quantity_errors(record, {"cd": 0.0112, "cl": -0.31}), str(target))
    assert target.exists() and target.stat().st_size > 10_000
