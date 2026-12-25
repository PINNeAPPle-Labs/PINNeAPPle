"""Real 3D nonconvex civilian support FEA checks."""

from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.civil_shelf_bracket import (
    audit_native,
    predicted_ledger,
    run_convergence,
    simulate_native,
)
from pinneapple_simulation.numerical_solvers.civil_shelf_bracket import (
    BracketConfig,
    affine_patch_test,
    audit,
    mesh,
    solve,
)


def test_mesh_nonconvex_and_boundary():
    c = BracketConfig(n=2)
    p, e, g, faces, tags = mesh(c)
    assert len(e) == 3 * c.n**3
    assert np.min(e) == 0 and np.max(e) == len(p) - 1
    assert len(faces[tags == 1]) == 2 * c.n**2 and len(faces[tags == 2]) == c.n**2
    assert np.all(p[np.unique(faces[tags == 1]), 0] == 0)
    assert np.allclose(p[np.unique(faces[tags == 2]), 0], c.mount_m + c.span_m)
    # Re-entrant void contains no element centres.
    centers = p[e].mean(axis=1)
    assert not np.any((centers[:, 0] > c.mount_m) & (centers[:, 2] > c.arm_m))


def test_native_force_moment_energy_and_patch():
    c = BracketConfig(n=3)
    r = solve(c)
    d = audit(c, r)
    assert (
        max(
            d[k]
            for k in (
                "force_relative",
                "moment_relative",
                "applied_force_relative",
                "applied_moment_relative",
                "free_residual_relative",
                "energy_relative",
                "volume_relative",
            )
        )
        < 1e-9
    )
    assert d["mean_tip_displacement_m"] > 0
    assert d["peak_gauss_vm_pa"] > 0
    a = affine_patch_test(c)
    assert a["interior_nodes"] > 0
    assert a["displacement_relative"] < 1e-10
    assert a["max_strain_absolute"] < 1e-12
    assert np.all(solve(replace(c, traction_pa=0))["displacement"] == 0)


def test_convergence(tmp_path):
    q = run_convergence(tmp_path / "study")
    d = q["resolutions"]
    assert abs(
        d["mesh_8"]["mean_tip_displacement_m"] - d["mesh_6"]["mean_tip_displacement_m"]
    ) < abs(d["mesh_4"]["mean_tip_displacement_m"] - d["mesh_2"]["mean_tip_displacement_m"])
    assert q["affine_patch_test"]["displacement_relative"] < 1e-10


def test_native_archive_and_learned(tmp_path):
    c = BracketConfig(n=2)
    folder = tmp_path / "native"
    _, _, q, y = simulate_native({}, {}, folder, config=c)
    assert (folder / "geometry.scad").is_file() and (folder / "surface.obj").is_file()
    assert (
        audit_native(folder / "native_fields.npz", {}, {}, q, y, config=c)["energy_relative"] < 1e-9
    )
    assert predicted_ledger(c, q, y)["free_residual_relative"] < 1e-9
    bad = y.copy()
    bad[-1, 2] += 1e-4
    assert predicted_ledger(c, q, bad)["free_residual_relative"] > 0.01
    with np.load(folder / "native_fields.npz", allow_pickle=False) as a:
        r = {k: a[k] for k in a.files}
    r["stress"][0, 0, 0] += 1e6
    np.savez_compressed(folder / "native_fields.npz", **r)
    with pytest.raises(ValueError, match="stress mismatch"):
        audit_native(folder / "native_fields.npz", {}, {}, q, y, config=c)
