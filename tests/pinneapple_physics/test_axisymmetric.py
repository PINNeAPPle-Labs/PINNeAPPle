"""Contracts of ``pinneapple_physics.axisymmetric``.

The point of these tests is that the two independent implementations in the module —
the automatic-differentiation residual and the structured-grid numerical residual —
must agree with the closed form and with each other.  A sign, a chain-rule factor or a
1/r term that were wrong would show up in one of the three.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from pinneapple_physics.axisymmetric import (  # noqa: E402
    CurvilinearGridOperators,
    CylindricalScales,
    axisymmetric_swirl_residuals,
    fd_first,
    fd_second,
    field_gradients,
)

SCALES = CylindricalScales(H=0.15, dT=60.0, nu=8.0e-4, alpha=2.81e-5,
                           beta=1.5e-4, g=9.81, T_ref=1717.0)


class Analytic(torch.nn.Module):
    """u~=a xi eta, w~=b xi^2, v~=c eta^2, p~=d xi eta, T~=e xi^2 + f eta."""

    def __init__(self, coef=(0.3, -0.2, 0.5, 0.7, 0.9, -0.4)):
        super().__init__()
        self.coef = coef

    def forward(self, x):
        a, b, c, d, e, f = self.coef
        xi, eta = x[:, 0:1], x[:, 1:2]
        return torch.cat([a * xi * eta, b * xi ** 2, c * eta ** 2,
                          d * xi * eta, e * xi ** 2 + f * eta], dim=1)


def analytic_residual(x, coef, scales):
    a, b, c, d, e, f = coef
    xi, eta = x[:, 0:1], x[:, 1:2]
    ur, uz, ut = a * xi * eta, b * xi ** 2, c * eta ** 2
    T = e * xi ** 2 + f * eta          # the pressure enters only through its gradient
    zero = torch.zeros_like(xi)
    iRe, iPe, B = 1.0 / scales.Re, 1.0 / scales.Pe, scales.buoyancy

    ur_xi, ur_et = a * eta, a * xi
    uz_xi, uz_et = 2 * b * xi, zero
    ut_xi, ut_et = zero, 2 * c * eta
    p_xi, p_et = d * eta, d * xi
    T_xi, T_et = 2 * e * xi, torch.full_like(xi, f)
    ur_xixi = zero
    ur_etet = zero
    uz_xixi = torch.full_like(xi, 2 * b)
    uz_etet = zero
    ut_xixi = zero
    ut_etet = torch.full_like(xi, 2 * c)
    T_xixi = torch.full_like(xi, 2 * e)
    T_etet = zero

    return {
        "continuity": ur_xi + ur / xi + uz_et,
        "momentum_r": (ur * ur_xi + uz * ur_et - ut ** 2 / xi + p_xi
                       - iRe * (ur_xixi + ur_xi / xi - ur / xi ** 2 + ur_etet)),
        "momentum_z": (ur * uz_xi + uz * uz_et + p_et
                       - iRe * (uz_xixi + uz_xi / xi + uz_etet) - B * T),
        "momentum_theta": (ur * ut_xi + uz * ut_et + ur * ut / xi
                           - iRe * (ut_xixi + ut_xi / xi - ut / xi ** 2 + ut_etet)),
        "energy": ur * T_xi + uz * T_et - iPe * (T_xixi + T_xi / xi + T_etet),
    }


# -- scales -----------------------------------------------------------------

def test_scales_contract():
    assert SCALES.U0 == pytest.approx(np.sqrt(9.81 * 1.5e-4 * 60.0 * 0.15), rel=1e-12)
    assert SCALES.buoyancy == pytest.approx(1.0, rel=1e-12)
    assert SCALES.Pe == pytest.approx(SCALES.Re * SCALES.Pr, rel=1e-12)
    assert SCALES.Re == pytest.approx(SCALES.U0 * 0.15 / 8.0e-4, rel=1e-12)
    assert SCALES.pressure_scale > 0


def test_scales_reject_impossible_input():
    with pytest.raises(ValueError):
        CylindricalScales(H=0.0, dT=1.0, nu=1e-6, alpha=1e-6)
    with pytest.raises(ValueError):
        CylindricalScales(H=1.0, dT=1.0, nu=-1e-6, alpha=1e-6)


def test_normalisation_round_trip():
    u = np.array([-0.01, 0.0, 0.02])
    T = np.array([1685.0, 1750.0, 1785.0])
    np.testing.assert_allclose(SCALES.dim_velocity(SCALES.nondim_velocity(u)), u, rtol=1e-12)
    np.testing.assert_allclose(SCALES.dim_temperature(SCALES.nondim_temperature(T)), T, rtol=1e-12)


# -- residuals --------------------------------------------------------------

def test_residual_matches_the_closed_form():
    gen = torch.Generator().manual_seed(0)
    x = torch.rand((48, 2), generator=gen) * torch.tensor([2.0, 1.0]) + torch.tensor([0.05, 0.02])
    model = Analytic()
    got = axisymmetric_swirl_residuals(model, x, SCALES).as_dict()
    want = analytic_residual(x, model.coef, SCALES)
    for k in want:
        np.testing.assert_allclose(got[k].detach().numpy(), want[k].numpy(),
                                   rtol=1e-4, atol=1e-5, err_msg=f"{k} mismatch")


def test_zero_field_has_zero_residual():
    model = Analytic(coef=(0.0,) * 6)
    x = torch.rand((16, 2)) * torch.tensor([2.0, 1.0]) + torch.tensor([0.05, 0.02])
    for k, v in axisymmetric_swirl_residuals(model, x, SCALES).as_dict().items():
        assert torch.abs(v).max() < 1e-6, k


def test_axis_points_are_clamped_and_never_divided_by_zero():
    model = Analytic()
    x = torch.zeros((8, 2))
    x[:, 1] = torch.linspace(0, 1, 8)
    res = axisymmetric_swirl_residuals(model, x, SCALES).as_dict()
    for k, v in res.items():
        assert torch.isfinite(v).all(), k


def test_field_gradients_returns_both_directions():
    model = Analytic()
    x = torch.rand((10, 2)) + torch.tensor([0.1, 0.1])
    out = field_gradients(model, x)
    assert out["fields"].shape == (10, 5)
    assert out["u_r_xi"].shape == (10, 1)
    np.testing.assert_allclose(out["T_xi"].detach().numpy(),
                               analytic_residual(x, model.coef, SCALES)["energy"].detach().numpy() * 0
                               + 2 * model.coef[4] * x[:, 0:1].numpy(), rtol=1e-5)


# -- numerical operators ----------------------------------------------------

def test_fd_stencils_reproduce_polynomials():
    x = np.linspace(0, 1, 21)
    np.testing.assert_allclose(fd_first(np.broadcast_to(x ** 2, (2, 21)).copy(), x, axis=1)[0, 1:-1],
                               2 * x[1:-1], rtol=1e-10)
    np.testing.assert_allclose(fd_second(np.broadcast_to(x ** 3, (2, 21)).copy(), x, axis=1)[0, 1:-1],
                               6 * x[1:-1], rtol=1e-10)


def _curved_grid(nj=41, ni=51):
    z = np.linspace(0, 1, nj)
    xi = np.linspace(0, 1, ni)
    R = np.empty((nj, ni))
    for j in range(nj):
        R[j] = xi ** 1.3 * (1.0 - 0.1 * z[j]) + 0.05 * z[j] * xi * (1 - xi)
    R[:, 0] = 0.0
    return R, z


def test_curvilinear_operator_reproduces_an_analytic_field():
    R, Z = _curved_grid()
    ops = CurvilinearGridOperators(R, Z)
    Zg = np.broadcast_to(Z[:, None], R.shape)
    f = R ** 2 * Zg + np.sin(3 * R) * np.exp(Zg)
    exact = {
        "f_r": 2 * R * Zg + 3 * np.cos(3 * R) * np.exp(Zg),
        "f_z": R ** 2 + np.sin(3 * R) * np.exp(Zg),
        "f_rr": 2 * Zg - 9 * np.sin(3 * R) * np.exp(Zg),
        "f_zz": np.sin(3 * R) * np.exp(Zg),
        "f_rz": 2 * R + 3 * np.cos(3 * R) * np.exp(Zg),
    }
    got = ops.derivatives(f)
    inner = (slice(1, -1), slice(1, -1))
    for k, want in exact.items():
        rel = np.linalg.norm(got[k][inner] - want[inner]) / np.linalg.norm(want[inner])
        assert rel < 1e-3, f"{k}: {rel:.2e}"


def test_curvilinear_operator_kills_a_constant():
    R, Z = _curved_grid()
    ops = CurvilinearGridOperators(R, Z)
    for v in (0.0, 2.5):
        for k, arr in ops.derivatives(np.full(R.shape, v)).items():
            assert np.abs(arr).max() < 1e-10, k


def test_grid_residual_and_autodiff_residual_agree():
    """The two implementations, evaluated on the same analytic field, must match.

    This is the cross-check the module exists to make possible: a mistake in the
    chain rule of the grid operator and a mistake in the autodiff assembly would have
    to be identical to survive it.
    """
    R, Z = _curved_grid(31, 41)
    ops = CurvilinearGridOperators(R, Z)
    Zg = np.broadcast_to(Z[:, None], R.shape)
    coef = (0.3, -0.2, 0.5, 0.7, 0.9, -0.4)
    a, b, c, d, e, f = coef
    fields = {
        "u_r": a * R * Zg, "u_z": b * R ** 2, "u_swirl": c * Zg ** 2,
        "p": d * R * Zg, "T": e * R ** 2 + f * Zg,
    }
    grid_res = ops.residuals(fields, SCALES)

    model = Analytic(coef)
    pts = torch.tensor(np.stack([R.ravel(), Zg.ravel()], axis=1), dtype=torch.float64)
    ad = axisymmetric_swirl_residuals(model, pts, SCALES).as_dict()

    inner = (slice(1, -1), slice(1, -1))
    for k, arr in grid_res.items():
        want = arr[inner].ravel()
        got = ad[k].detach().numpy().reshape(R.shape)[inner].ravel()
        scale = np.linalg.norm(want) or 1.0
        assert np.linalg.norm(got - want) / scale < 5e-3, f"{k} disagrees"


def test_residuals_put_nan_on_the_axis_and_leave_the_rest_finite():
    R, Z = _curved_grid(21, 31)
    ops = CurvilinearGridOperators(R, Z)
    Zg = np.broadcast_to(Z[:, None], R.shape)
    fields = {"u_r": 0.1 * R * Zg, "u_z": -0.1 * R ** 2, "u_swirl": 0.2 * Zg,
              "p": 0.3 * R, "T": 0.4 * R + 0.1 * Zg}
    res = ops.residuals(fields, SCALES)
    for k, arr in res.items():
        assert np.all(np.isnan(arr[:, 0])), k
        assert np.isfinite(arr[:, 1:]).all(), k
