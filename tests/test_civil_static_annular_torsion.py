from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.civil_static_annular_torsion import (
    audit_native,
    native_check,
    run_convergence,
    simulate_native,
)
from pinneapple_simulation.numerical_solvers.civil_static_annular_torsion import (
    TorsionConfig,
    audit,
    solve,
)


def test_limits():
    c = TorsionConfig(axial_force=0)
    d = audit(c, solve(c))
    native_check(d)
    assert d["circular_solution_relative_l2"] < 0.06
    c = replace(c, nu=0, axial_force=200)
    d = audit(c, solve(c))
    native_check(d)
    assert d["circular_solution_relative_l2"] < 0.06
    z = replace(c, torque=0, axial_force=0)
    assert np.all(solve(z)["displacement"] == 0)


def test_convergence(tmp_path):
    d = run_convergence(tmp_path / "study")
    assert d["resolutions"]["grid_48"]["native_screen"] == "PASS"
    assert all(v["passed"] for v in d["sensitivity"].values())
    assert (
        d["resolutions"]["grid_48"]["polar_circle_relative"]
        < d["resolutions"]["grid_12"]["polar_circle_relative"]
    )


def test_archive_and_geometry(tmp_path):
    c = TorsionConfig()
    _, _, q, y = simulate_native({}, {}, tmp_path / "case", config=c)
    f = tmp_path / "case" / "native_fields.npz"
    assert (f.parent / "annular_coupon.scad").is_file()
    assert (f.parent / "native_surface.obj").is_file()
    audit_native(f, {}, {}, q, y, config=c)
    with np.load(f) as a:
        d = {k: a[k] for k in a.files}
    d["stress"][0, 0, 0] += 1e5
    np.savez_compressed(f, **d)
    with pytest.raises(ValueError, match="stress"):
        audit_native(f, {}, {}, q, y, config=c)


def test_legacy():
    from pinneapple_physics.pde_environment.presets import get_preset

    s = get_preset("rotary_coupling_torsion")
    assert s.fields == ("ux", "uy", "uz")
    assert s.conditions[1].traction_map == {"tx": "ux", "ty": "uy", "tz": "uz"}
