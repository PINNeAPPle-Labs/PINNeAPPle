"""Regression for #3763: stress-valued prescribed loads are not displacement derivatives.

These manufactured fields test the individual boundary conditions, not a global
solution of every other constraint in the preset.
"""
import numpy as np
import pytest
import torch

from pinneapple_physics.pde_environment import get_preset
from pinneapple_physics.pinn_solver.compiler.compile import compile_problem


class _Analytic(torch.nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn
        self.scale = torch.nn.Parameter(torch.tensor(1., dtype=torch.float64))

    def forward(self, X):
        # Retain differentiable graphs even for constant derivatives in the PDE.
        return self.scale * self.fn(X) + 0.0 * X.prod(dim=1, keepdim=True)**3


def _boundary_loss(spec, name, points, normal, analytic):
    xbc = torch.tensor(points, dtype=torch.float64)
    n = torch.tensor(normal, dtype=torch.float64).expand(len(xbc), -1)
    # Interior columns away from the cylindrical coordinate singularity.
    xcol = torch.full((8, len(spec.coords)), 0.3, dtype=torch.float64)
    batch = {"x_col": xcol, "x_bc": xbc, "n_bc": n, "ctx": {}}
    for cond in spec.conditions:
        batch[f"mask_{cond.name}"] = torch.full((len(xbc),), cond.name == name, dtype=torch.bool)
    return float(compile_problem(spec)(_Analytic(analytic), None, batch)[f"bc_{name}"])


@pytest.mark.parametrize("preset,condition", [
    ("plane_stress_2d", "traction_load"),
    ("linear_elasticity_3d", "traction"),
    ("threaded_coupling_tc50_pin", "traction_top"),
    ("threaded_coupling_tc50_box", "traction_shoulder"),
    ("threaded_coupling_tc50_rotating", "axial_traction_top"),
    ("axisymmetric_linear_elasticity_2d", "axial_traction_top"),
])
def test_uniaxial_traction_uses_stress(preset, condition):
    spec = get_preset(preset, **({"traction_z_top": 1e6} if preset == "axisymmetric_linear_elasticity_2d" else {}))
    bc = next(c for c in spec.conditions if c.name == condition)
    ncoord = len(spec.coords)
    points = np.full((6, ncoord), 0.5)
    normal = [0.] * (ncoord - 1) + [1.]
    s = float(bc.values(points, {})[0, -1])
    E, nu = spec.pde.params["E"], spec.pde.params["nu"]

    def field(X):
        spatial = X * X.new_tensor([-nu*s/E]*(ncoord-1) + [s/E])
        return torch.cat((spatial, 0.0*X[:, :1]), dim=1) if len(spec.fields) > ncoord else spatial

    def wrong(X):
        result = field(X)
        shift = torch.zeros_like(result)
        shift[:, ncoord-1] = 0.01 * X[:, -1]
        return result + shift

    assert bc.traction_map is not None
    assert _boundary_loss(spec, condition, points, normal, field) / s**2 < 1e-12
    assert _boundary_loss(spec, condition, points, normal, wrong) / s**2 > 1e-4


def test_rotary_coupling_torsion_uses_vector_traction():
    spec = get_preset("rotary_coupling_torsion")
    p, meta = spec.pde.params, spec.pde.meta
    E, nu, mu = p["E"], p["nu"], p["mu"]
    s = meta["analytical_sigma_z"]
    J = np.pi / 2 * (meta["r_outer"]**4 - meta["r_inner"]**4)
    a = meta["torque"] / (J * mu)
    points = np.array([[0.06, 0., 0.5], [0., 0.06, 0.5], [0.04, 0.04, 0.5]])

    def field(X):
        x, y, z = X.split(1, dim=1)
        return torch.cat((-nu*s/E*x-a*y*z, -nu*s/E*y+a*x*z, s/E*z), dim=1)

    assert _boundary_loss(spec, "torsion_traction", points, [0., 0., 1.], field) / s**2 < 1e-12
    assert _boundary_loss(spec, "torsion_traction", points, [0., 0., 1.], lambda X: 0.0*X) / s**2 > 1e-4


@pytest.mark.parametrize("condition,radius,normal", [("inner_pressure", "a", [-1., 0.]), ("outer_surface", "b", [1., 0.])])
def test_lame_exact_pressure_on_both_walls(condition, radius, normal):
    spec = get_preset("thick_walled_cylinder_lame", p_b=2e7)
    meta, p = spec.pde.meta, spec.pde.params
    a, b, pa, pb = (meta[k] for k in ("a", "b", "p_a", "p_b"))
    E, nu = p["E"], p["nu"]
    A = (a*a*pa - b*b*pb)/(b*b-a*a)
    B = a*a*b*b*(pa-pb)/(b*b-a*a)
    points = np.column_stack([np.full(6, meta[radius]), np.linspace(1., 10., 6)])

    def field(X):
        r, z = X.split(1, dim=1)
        return torch.cat(((1+nu)/E*((1-2*nu)*A*r+B/r), 0.0*z), dim=1)

    pressure = pa if radius == "a" else pb
    assert _boundary_loss(spec, condition, points, normal, field) / pressure**2 < 1e-12
    assert _boundary_loss(spec, condition, points, normal, lambda X: 0.0*X) / pressure**2 > 1e-4


@pytest.mark.parametrize("preset,condition", [("threaded_coupling_tc50_rotating", "bore_pressure"),
                                               ("axisymmetric_linear_elasticity_2d", "inner_pressure")])
def test_axisymmetric_pressure_includes_hoop_strain(preset, condition):
    spec = get_preset(preset, **({"p_inner": 1e6} if preset == "axisymmetric_linear_elasticity_2d" else {}))
    bc = next(c for c in spec.conditions if c.name == condition)
    points = np.full((6, 2), 0.5)
    pressure = abs(float(bc.values(points, {})[0, 0]))
    p = spec.pde.params
    coef = -pressure/(2*p["lambda"]+2*p["mu"])

    def field(X):
        r, z = X.split(1, dim=1)
        vals = [coef*r, 0.0*z]
        if len(spec.fields) == 3:
            vals.append(0.0*r*z)
        return torch.cat(vals, dim=1)

    assert bc.normal_stress_field == "p_normal"
    assert _boundary_loss(spec, condition, points, [-1., 0.], field) / pressure**2 < 1e-12
    assert _boundary_loss(spec, condition, points, [-1., 0.], lambda X: 0.0*field(X)) / pressure**2 > 1e-4
