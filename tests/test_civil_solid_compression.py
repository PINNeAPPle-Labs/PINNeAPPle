from dataclasses import replace

import numpy as np
import pytest
import torch

from examples.industrial_lpm.civil_solid_compression import (
    audit_native,
    prediction_gates,
    simulate_native,
)
from pinneapple_physics.pde_environment.presets import get_preset
from pinneapple_simulation.numerical_solvers.civil_solid_compression import (
    CivilCompressionConfig,
    audit,
    solve,
    uniform_exact,
)
from pinneapple_simulation.numerical_solvers.registry import SolverRegistry, register_all


def test_native_uniform_exact_including_axis():
    c = CivilCompressionConfig(profile=0.0, nr=6, nz=8)
    r = solve(c)
    d = audit(c, r)
    assert d["uniform_displacement_relative"] < 1e-10
    assert d["uniform_stress_relative"] < 1e-10
    assert d["axial_force_relative"] < 1e-10
    assert d["energy_relative"] < 1e-10


def test_native_nonuniform_and_archive(tmp_path):
    c = CivilCompressionConfig(nr=6, nz=8)
    _, _, q, y = simulate_native({}, {}, tmp_path / "case", config=c)
    d = audit_native(tmp_path / "case" / "native_fields.npz", {}, {}, q, y, config=c)
    assert d["free_weak_relative"] < 1e-10
    assert prediction_gates(c, q, y)["weak_equilibrium_relative"] < 1e-10
    bad = y.copy()
    bad[:, 1] *= 1.2
    assert prediction_gates(c, q, bad)["weak_equilibrium_relative"] > 0.01
    with pytest.raises(ValueError):
        audit_native(tmp_path / "case" / "native_fields.npz", {}, {}, q, bad, config=c)


def test_legacy_public_preset_applies_axial_traction_and_axis():
    register_all()
    c = CivilCompressionConfig(profile=0.0, nr=6, nz=8)
    spec = get_preset(
        "axisymmetric_linear_elasticity_2d",
        r_min=0.0,
        r_max=c.radius_m,
        z_min=0.0,
        z_max=c.height_m,
        E=c.young_pa,
        nu=c.poisson,
        traction_z_top=-c.pressure_pa,
        fix_z_bottom=True,
        fix_r_inner=False,
    )
    out = SolverRegistry.build("fem", nx=c.nr, ny=c.nz).solve(spec)
    u = out.extras["u"].detach().cpu().numpy().reshape(-1, 2)
    nodes = out.extras["nodes"].detach().cpu().numpy()
    expected = uniform_exact(c, nodes)
    assert np.linalg.norm(u - expected) / np.linalg.norm(expected) < 1e-5
    assert torch.count_nonzero(out.extras["ur"][0]) == 0
    assert float(out.losses["residual"]) < 1e-6


def test_legacy_generic_neumann_fails_closed_and_bad_archive():
    register_all()
    spec = get_preset(
        "axisymmetric_linear_elasticity_2d",
        r_min=0.01,
        r_max=0.025,
        z_min=0.0,
        z_max=0.04,
        p_inner=1e5,
    )
    with pytest.raises(NotImplementedError, match="axial top traction"):
        SolverRegistry.build("fem", nx=4, ny=4).solve(spec)
    c = CivilCompressionConfig(nr=4, nz=6)
    r = solve(c)
    r["gauss_stress_pa"][0, 0, 2] += 1e3
    with pytest.raises(ValueError):
        audit(c, r)


def test_generic_axisymmetric_nonzero_axis_constraint_rejected():
    register_all()
    from pinneapple_physics.pde_environment.conditions import DirichletBC

    spec = get_preset(
        "axisymmetric_linear_elasticity_2d",
        r_min=0.0,
        r_max=0.025,
        z_min=0.0,
        z_max=0.04,
        fix_r_inner=False,
    )
    wrong = DirichletBC(
        "incorrect_axis_displacement",
        ("u_r",),
        "tag",
        {"tag": "left"},
        lambda X, ctx: np.full((len(X), 1), 1e-6),
    )
    with pytest.raises(ValueError, match="Nonzero radial displacement"):
        SolverRegistry.build("fem", nx=4, ny=4).solve(
            replace(spec, conditions=spec.conditions + (wrong,))
        )
