"""Native implicit elastoplastic compression/unloading, not plastic contact impact."""
from __future__ import annotations

import hashlib
import json
import shutil

import numpy as np
import pytest

from pinneapple_simulation.external_solvers.calculix.elastoplastic_coupon import (
    ElastoplasticCoupon,
    build_elastoplastic_coupon,
    run_elastoplastic_coupon,
)

REAL = pytest.mark.skipif(shutil.which("ccx") is None, reason="native CalculiX ccx required")


@pytest.mark.parametrize("kwargs", [
    {"length": 0.}, {"yield_stress": float("nan")}, {"hardening_modulus": 0.},
    {"poisson_ratio": .5}, {"peak_compression": .003}, {"peak_compression": .04},
    {"nx": True}, {"nx": 1001}, {"ny": 0}, {"loading_time": .0001},
    {"output_every": 1000}, {"max_time_increment": 1e-8},
])
def test_config_guard(kwargs):
    with pytest.raises(ValueError):
        ElastoplasticCoupon(**kwargs)


def test_native_keywords_and_reference_not_a_prescribed_residual():
    p = ElastoplasticCoupon()
    built = build_elastoplastic_coupon(p)
    deck = built.case.files()["job.inp"].decode("ascii")
    assert deck.count("*DYNAMIC, ALPHA=-0.05") == 2
    assert "*PLASTIC, HARDENING=ISOTROPIC" in deck
    assert "*DENSITY" in deck
    assert "*CONTACT PAIR" not in deck
    load, unload = deck.split("*STEP, NLGEOM, INC=20000")[1:]
    assert "*BOUNDARY, AMPLITUDE=LOAD" in load and "TIP, 1, 1" in load
    assert "*BOUNDARY, OP=NEW" in unload and "TIP, 1, 1" not in unload
    assert "*CLOAD, AMPLITUDE=UNLOAD" in unload
    ref = p.reference()
    assert ref["plastic_work_j"] > 0
    assert 0 < ref["residual_shortening_m"] < p.length*p.peak_compression


@REAL
@pytest.mark.parametrize("p", [
    ElastoplasticCoupon(),
    ElastoplasticCoupon(nx=8, ny=2, nz=1, young_modulus=1.5e9, yield_stress=7e6,
                         hardening_modulus=80e6, peak_compression=.018, loading_time=.012,
                         unloading_time=.012, max_time_increment=4e-5),
])
def test_real_implicit_dynamics_permanent_strain_and_independent_work(tmp_path, p):
    r = run_elastoplastic_coupon(p, tmp_path/"native")
    m = r.metrics
    ref = p.reference()
    assert m["numerical_screen"] == "pass", m["relative_errors"]
    assert r.time_s[-1] == pytest.approx(p.loading_time+p.unloading_time)
    assert np.all(np.diff(r.time_s) > 0)
    assert m["free_residual_shortening_m"] == pytest.approx(ref["residual_shortening_m"], rel=.04)
    assert m["final_equivalent_plastic_strain"] == pytest.approx(ref["equivalent_plastic_strain"], rel=.04)
    assert m["peak_stress_pa"] == pytest.approx(ref["peak_cauchy_stress_pa"], rel=.03)
    assert m["net_external_work_j"] == pytest.approx(ref["plastic_work_j"], rel=.06)
    assert m["elastic_unloading_recovered_work_j"] == pytest.approx(ref["elastic_energy_peak_j"], rel=.06)
    assert abs(m["final_stress_pa"])/p.yield_stress < .02
    assert abs(m["final_tip_force_n"])/ref["peak_nominal_force_n"] < .01
    assert m["max_native_kinetic_energy_j"]/ref["plastic_work_j"] < .015
    assert m["relative_errors"]["native_loading_energy_vs_work"] < .02
    assert m["relative_errors"]["native_unloading_energy_change_vs_work"] < .02
    # Native absolute internal-energy offset is not treated as global closure.
    assert "transition" in m["energy_limit"] and "No global" in m["energy_limit"]
    assert np.isfinite(m["native_transition_energy_change_j"])
    assert r.native.manifest["solver_version"]
    path = r.native.workdir/"coupon_fields.npz"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == m["field_sha256"]
    with np.load(path, allow_pickle=False) as fields:
        np.testing.assert_array_equal(fields["node_ids"], r.native.frd.node_ids)
        np.testing.assert_allclose(fields["equivalent_plastic_strain"], r.equivalent_plastic_strain)
        np.testing.assert_allclose(fields["external_work_j"], r.external_work_j)
        assert fields["connectivity"].shape == (p.nx*p.ny*p.nz, 8)
    saved = json.loads((r.native.workdir/"coupon_metrics.json").read_text())
    assert saved["native_provenance"]["input_sha256"] == r.native.manifest["input_sha256"]
    assert r.stress_pa.shape[:2] == (len(r.time_s), len(r.native.frd.node_ids))

    # Native final-state fields are accepted by the existing front door for LPM
    # custom data without changing coordinates or manufacturing training labels.
    import pinneapple as pp
    x = r.native.frd.coordinates
    normals = np.isclose(x, x.max(axis=0)).astype(float) - np.isclose(x, x.min(axis=0)).astype(float)
    surface = np.any(normals != 0., axis=1)
    n = normals[surface]
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    problem = pp.lpm.problem(
        "coupon_final",
        dim=3,
        fields={"equivalent_plastic_strain": "1"},
        reference={"name": "Native CCX coupon", "implements": "solver",
                   "provenance": "synthetic test run", "licence": "test fixture only"},
        geometry_params={"length": (.04, .06), "width": (.008, .012), "depth": (.008, .012)},
        operating_params={"young_modulus": (1e9, 2.5e9), "yield_stress": (5e6, 15e6),
                          "hardening_modulus": (50e6, 150e6), "peak_compression": (.01, .02),
                          "loading_time": (.008, .015), "unloading_time": (.008, .015)},
        field_scale=(.01,), characteristic_length_m=.05,
    )
    case = pp.lpm.case(
        points=x[surface], normals=n, query=x, target=r.equivalent_plastic_strain[-1],
        geometry={"length": p.length, "width": p.width, "depth": p.depth},
        operating={"young_modulus": p.young_modulus, "yield_stress": p.yield_stress,
                   "hardening_modulus": p.hardening_modulus, "peak_compression": p.peak_compression,
                   "loading_time": p.loading_time, "unloading_time": p.unloading_time},
        geometry_id=0,
    )
    design = case.design(problem)
    np.testing.assert_allclose(design.target.numpy() * .01, r.equivalent_plastic_strain[-1], rtol=1e-6)
