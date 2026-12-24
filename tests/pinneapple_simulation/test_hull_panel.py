"""Civil hull side-shell FEA, matched-load solvers and LPM reference cases."""

import hashlib
import json
from dataclasses import replace

import numpy as np
import pytest

from pinneapple_simulation.external_solvers.calculix.runner import ccx_executable
from pinneapple_simulation.naval.hull_panel import (
    HullPanel,
    compare_hull_panel,
    hull_panel_lpm_case,
    hull_panel_lpm_problem,
    navier_centre_deflection,
    solve_hull_panel,
)


def test_panel_contract_and_consistent_load():
    with pytest.raises(ValueError, match="submerged"):
        HullPanel(depth_top_m=-1)
    with pytest.raises(ValueError, match="even cell counts"):
        HullPanel(cells=(5, 4, 2))
    with pytest.raises(ValueError, match="explicit"):
        solve_hull_panel(HullPanel(), backend="other")
    p = HullPanel(cells=(6, 4, 2))
    r = solve_hull_panel(p)
    expected = -p.pressure_pa(0) * p.length_m * p.height_m
    np.testing.assert_allclose(r.nodal_force_n.sum(0), [0, 0, expected], rtol=1e-12)
    expected_moment = p.water_density_kg_m3 * p.gravity_m_s2 * p.length_m * p.height_m**3 / 12
    np.testing.assert_allclose(
        np.dot(r.mesh.nodes[:, 1], r.nodal_force_n[:, 2]), expected_moment, rtol=1e-12
    )
    assert r.summary["force_equilibrium_relative"] < 1e-8
    assert np.max(np.abs(r.displacement_m[r.support_mask])) == 0
    assert r.to_upd().schema["units"]["stress"] == "Pa"


def test_internal_refinement_and_field_artifact(tmp_path):
    p = HullPanel()
    results = [solve_hull_panel(replace(p, cells=c)) for c in [(6, 4, 2), (12, 8, 2), (24, 16, 4)]]
    w = np.asarray([r.summary["center_normal_deflection_m"] for r in results])
    ref = navier_centre_deflection(p)
    rel = np.abs(w - ref) / ref
    assert np.all(np.diff(rel) < 0) and rel[-1] < 0.01
    assert abs(w[-1] - w[-2]) / w[-1] < 0.035
    saved = results[-1].save(tmp_path / "panel")
    fields = np.load(saved["fields"])
    np.testing.assert_equal(fields["coordinates_m"], results[-1].mesh.nodes)
    np.testing.assert_equal(fields["stress_pa"], results[-1].stress_pa)
    metadata = json.loads(saved["evidence"].read_text())
    assert metadata["array_sha256"] == hashlib.sha256(saved["fields"].read_bytes()).hexdigest()
    assert metadata["provenance"]["si_units"]
    with pytest.raises(FileExistsError):
        results[-1].save(tmp_path / "panel")


@pytest.mark.skipif(not ccx_executable(), reason="native CalculiX not installed")
def test_native_matched_hull_panel(tmp_path):
    out = compare_hull_panel(HullPanel(), native_workdir=tmp_path / "native")
    assert out["comparison"]["identical_nodal_loads"]
    assert out["comparison"]["displacement_relative_l2"] < 1e-4
    assert out["comparison"]["nodal_stress_relative_l2"] < 1e-3
    assert out["calculix"].summary["force_equilibrium_relative"] < 1e-4
    assert out["calculix"].provenance["native_manifest"]["status"] == "completed"
    assert out["calculix"].provenance["native_manifest"]["solver_version"]


def test_lpm_native_dataset_from_fea(tmp_path):
    import pinneapple as pp

    problem = hull_panel_lpm_problem()
    d = pp.lpm.generate_dataset(
        problem,
        tmp_path / "lpm",
        n_geometries=2,
        conditions_per_geometry=2,
        seed=42,
        simulate=lambda spec: hull_panel_lpm_case(spec, cells=(6, 4, 2)),
    )
    assert d["n_designs"] == 4 and d["n_failed"] == 0 and d["n_rejected_by_geometry"] == 0
    assert len({item["geometry_id"] for item in d["designs"]}) == 2
    assert all(item["n_fields"] == 4 and item["n_query_points"] == 105 for item in d["designs"])
    for item in d["designs"]:
        data = tmp_path / "lpm" / item["file"]
        assert hashlib.sha256(data.read_bytes()).hexdigest() == item["sha256"]
