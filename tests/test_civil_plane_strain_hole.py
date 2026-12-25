"""Independent actual mapped Q4 plane-strain specimen verification."""

from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.civil_plane_strain_hole import (
    audit_native,
    predicted_ledger,
    run_convergence,
    simulate_native,
)
from pinneapple_simulation.numerical_solvers.civil_plane_strain_hole import (
    PlaneStrainConfig,
    affine_patch_test,
    audit,
    mesh,
    solve,
)


def test_ring_mesh_and_tags():
    c = PlaneStrainConfig(n=4)
    p, e, b, t = mesh(c)
    assert len(e) == 4 * c.n**2 and len(p) == 4 * c.n * (c.n + 1)
    assert np.allclose(np.linalg.norm(p[np.unique(b[t == 3])], axis=1), c.radius_m)
    assert np.all(p[np.unique(b[t == 1]), 0] == -c.width_m / 2)
    assert np.all(p[np.unique(b[t == 2]), 0] == c.width_m / 2)


def test_actual_plane_strain_reaction_energy_affine():
    c = PlaneStrainConfig()
    r = solve(c)
    d = audit(c, r)
    assert (
        max(
            d[k]
            for k in (
                "free_residual_relative",
                "force_relative",
                "moment_relative",
                "energy_relative",
                "applied_force_relative",
                "applied_moment_relative",
                "polygon_area_relative",
            )
        )
        < 1e-9
    )
    assert d["mean_right_displacement_m"] > 0
    assert d["peak_abs_sigma_zz_pa"] > 0
    assert np.allclose(
        r["stress"][:, :, 2],
        c.nu * (r["stress"][:, :, 0] + r["stress"][:, :, 1]),
        rtol=1e-12,
        atol=1e-9,
    )
    a = affine_patch_test(c)
    assert a["displacement_relative"] < 1e-10 and a["strain_max_absolute"] < 1e-12
    assert a["sigma_zz_error_pa"] < 1e-5
    assert np.all(solve(replace(c, traction_pa=0))["displacement"] == 0)
    assert np.all(solve(replace(c, nu=0))["stress"][:, :, 2] == 0)


def test_mesh_and_load_material_scaling(tmp_path):
    d = run_convergence(tmp_path / "study")
    r = d["resolutions"]
    assert r["mesh_24"]["circle_area_relative"] < r["mesh_4"]["circle_area_relative"]
    assert abs(
        r["mesh_24"]["mean_right_displacement_m"] - r["mesh_16"]["mean_right_displacement_m"]
    ) < abs(r["mesh_8"]["mean_right_displacement_m"] - r["mesh_4"]["mean_right_displacement_m"])
    assert d["double_modulus_displacement_ratio"] == pytest.approx(0.5, rel=1e-10)
    assert d["double_traction_displacement_ratio"] == pytest.approx(2.0, rel=1e-10)


def test_archive_native_and_learned(tmp_path):
    c = PlaneStrainConfig(n=4)
    folder = tmp_path / "native"
    _, _, q, y = simulate_native({}, {}, folder, config=c)
    assert (folder / "geometry.scad").is_file() and (folder / "mesh.obj").is_file()
    assert (
        audit_native(folder / "native_fields.npz", {}, {}, q, y, config=c)["energy_relative"] < 1e-9
    )
    assert predicted_ledger(c, q, y)["free_residual_relative"] < 1e-9
    bad = y.copy()
    bad[-1, 0] += 1e-5
    assert predicted_ledger(c, q, bad)["free_residual_relative"] > 0.01
    with np.load(folder / "native_fields.npz", allow_pickle=False) as a:
        r = {k: a[k] for k in a.files}
    r["stress"][0, 0, 2] += 1e5
    np.savez_compressed(folder / "native_fields.npz", **r)
    with pytest.raises(ValueError, match="stress mismatch"):
        audit_native(folder / "native_fields.npz", {}, {}, q, y, config=c)
