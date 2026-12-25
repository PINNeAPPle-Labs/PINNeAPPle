"""Visible transparent microrod near-field numerical controls."""

from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.visible_glass_microrod import audit_native, simulate_native
from pinneapple_simulation.numerical_solvers.visible_glass_microrod import (
    VisibleGlassRod,
    audit,
    solve,
)


def test_visible_lossless_fem_and_energy():
    c = VisibleGlassRod()
    r = solve(c)
    d = audit(c, r)
    assert (
        max(
            d[k]
            for k in (
                "weak_residual_relative",
                "robin_imaginary_identity_relative",
                "polygon_area_relative",
                "analytical_truncation_relative",
            )
        )
        < 1e-8
    )
    assert d["total_boundary_net_flux_normalized"] < 0.02
    assert d["near_field_complex_relative_l2"] < 0.15


def test_contrast_free_exact():
    c = VisibleGlassRod(refractive_index=1.0)
    r = solve(c)
    d = audit(c, r)
    assert np.array_equal(r["scattered_field"], np.zeros_like(r["scattered_field"]))
    assert d["near_field_complex_relative_l2"] < 1e-14


def test_independent_manufactured_robin_mesh_refines():
    c = VisibleGlassRod(boundary="analytic_robin")
    errs = []
    for nt, ni, no in ((32, 3, 12), (64, 5, 22), (96, 8, 34)):
        conf = replace(c, theta_cells=nt, inner_rings=ni, outer_rings=no)
        errs.append(audit(conf, solve(conf))["near_field_complex_relative_l2"])
    assert errs[2] < errs[1] < errs[0]
    assert errs[2] < 0.1


def test_visible_scope_and_legacy():
    from pinneapple_physics.pde_environment.presets.electromagnetics import em_cylinder_scattering

    p = em_cylinder_scattering()
    assert p.pde.kind == "maxwell_tm_frequency"
    with pytest.raises(ValueError):
        solve(VisibleGlassRod(wavelength_m=1e-3))


def test_native_field_tamper(tmp_path):
    _, _, q, y = simulate_native({}, {}, tmp_path / "native")
    p = tmp_path / "native/native_fields.npz"
    assert audit_native(p, {}, {}, q, y)["weak_residual_relative"] < 1e-8
    with np.load(p, allow_pickle=False) as a:
        r = {k: a[k] for k in a.files}
    r["scattered_field"][0] += 0.1
    np.savez_compressed(p, **r)
    with pytest.raises(ValueError):
        audit_native(p, {}, {}, q, y)
