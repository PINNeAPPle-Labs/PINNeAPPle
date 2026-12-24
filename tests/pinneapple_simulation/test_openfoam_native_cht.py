"""Native transient CHT using existing PINNeAPPle concentric candidate."""
import shutil

import numpy as np
import pytest

from pinneapple_simulation.external_solvers.openfoam import (
    MultiRegionCHTConfig,
    NativeField,
    RegionRequest,
    run_concentric_cht,
    run_native_cht,
)
from pinneapple_systems.process_components.cht_case_spec import plan_concentric_cht

_NATIVE = pytest.mark.skipif(
    not all(shutil.which(name) for name in ("blockMesh", "splitMeshRegions", "checkMesh", "chtMultiRegionFoam")),
    reason="native CHT application not installed",
)


def _plan():
    hot = dict(mass_flow=.003, density=998, viscosity=.001, cp=4180, thermal_k=.6, temperature_k=323.15)
    cold = dict(mass_flow=.006, density=998, viscosity=.001, cp=4180, thermal_k=.6, temperature_k=293.15)
    return plan_concentric_cht((.01, .012, .025), .08, hot, cold, 16., 12, 8)


def test_multi_region_contract(tmp_path):
    t = (NativeField("T", 1, (0, 0, 0, 1, 0, 0, 0)),)
    with pytest.raises(ValueError, match="fluid and solid"):
        MultiRegionCHTConfig((RegionRequest("hot", "fluid", t),), .1)
    cfg = MultiRegionCHTConfig((RegionRequest("hot", "fluid", t), RegionRequest("wall", "solid", t)), .1)
    with pytest.raises(ValueError, match="trusted_case"):
        run_native_cht(tmp_path, cfg)


@_NATIVE
def test_native_concentric_cht_transient_heat_balance():
    result = run_concentric_cht(_plan(), quadrant_cells=2, radial_cells=(2,1,2))
    out, d = result.native, result.diagnostics
    assert out.completed
    np.testing.assert_allclose(out.times, np.arange(6, 61, 6), atol=1e-9)
    assert {r: len(q.cell_centres) for r,q in out.regions.items()} == {"hot":240, "cold":192, "wall":96}
    assert all(q.steady_converged is None for q in out.regions.values())
    assert all(np.isfinite(q.fields["T"]).all() for q in out.regions.values())
    assert len(out.interfaces) == 2
    assert max(x["max_interface_temperature_gap_k"] for x in out.interfaces) < .001
    assert out.regions["hot"].to_upd(field_units={"T":"K"}).is_mesh()
    assert d["hot_heat_loss_w"] > 10 and d["cold_heat_gain_w"] > 10
    # The coarse polygon inlet areas differ from analytic circular areas;
    # compare native in/out mass conservation rather than requested flows.
    assert max(d["hot_mass_relative_error"], d["cold_mass_relative_error"]) < 1e-6
    assert d["patches"]["hotOutlet"]["temperature_k"] < d["patches"]["hotInlet"]["temperature_k"]
    assert d["patches"]["coldOutlet"]["temperature_k"] > d["patches"]["coldInlet"]["temperature_k"]
    assert d["heat_duty_w"] is None and not d["steady_state_asserted"]
    b = d["transient_sensible_budget"]
    assert abs(b["net_advective_minus_storage_w"]) < .3
    assert not b["scientifically_validated"]
    assert out.provenance["mesh_sha256"] and out.provenance["output_sha256"]
    print("Native CHT diagnostics", d)


@_NATIVE
def test_existing_region_mesh_and_bad_mapping(tmp_path):
    import subprocess

    from pinneapple_systems.process_components.cht_case import assemble_case
    source = tmp_path / "prepared"
    candidate = assemble_case(_plan(), end_time=.1, delta_t=.01, quadrant_cells=2, radial_cells=(2,1,2))
    for name, value in candidate["files"].items():
        p = source / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(value)
    for args in (["blockMesh"], ["splitMeshRegions", "-cellZones", "-overwrite"]):
        subprocess.run(args, cwd=source, capture_output=True, check=True)
    t = (NativeField("T", 1, (0, 0, 0, 1, 0, 0, 0)),)
    cfg = MultiRegionCHTConfig((RegionRequest("hot","fluid",t), RegionRequest("cold","fluid",t),
                                RegionRequest("wall","solid",t)), .1, mesh="existing")
    before = {str(p.relative_to(source)): p.read_bytes() for p in source.rglob("*") if p.is_file()}
    out = run_native_cht(source, cfg, trusted_case=True)
    assert out.completed and out.provenance["mesh"] == "existing"
    assert all(len(region.fields["T"]) == 1 for region in out.regions.values())
    after = {str(p.relative_to(source)): p.read_bytes() for p in source.rglob("*") if p.is_file()}
    assert before == after
    # Same existing mesh but incorrect initial thermal coupling. The
    # runner must reject before a solver runs, not return partial fields.
    tfile = source / "0/hot/T"
    tfile.write_text(tfile.read_text().replace("kappaMethod fluidThermo", "kappaMethod solidThermo"))
    with pytest.raises(ValueError, match="kappa method"):
        run_native_cht(source, cfg, trusted_case=True)
