"""Axisymmetric Navier–Stokes with swirl and energy transport, for PINNs.

The library already has Cartesian Navier–Stokes (``pde_environment``) and a symbolic
PDE compiler, but nothing that writes the ``(r, theta, z)`` equations with
``d/dtheta = 0``: the ``1/r`` and ``1/r^2`` terms, the centrifugal coupling
``-u_theta^2/r``, the azimuthal transport ``+u_r u_theta/r`` and the coordinate
singularity on the axis.  Those are exactly the terms an implementation gets wrong, so
this module provides them once, with the axis handled explicitly rather than by
dividing by zero, and with an independent numerical operator for verification.

Everything is written in the non-dimensional form

    xi = r/H,  eta = z/H,  u~ = u/U0,  T~ = (T-T_c)/dT,  p~ = p/(rho U0^2)

for which the residuals are

    continuity    u~_xi + u~/xi + w~_eta = 0
    radial        u~ u~_xi + w~ u~_eta - v~^2/xi + p~_xi
                      - (1/Re)(u~_xi2 + u~_xi/xi - u~/xi^2 + u~_eta2) = 0
    axial         u~ w~_xi + w~ w~_eta + p~_eta
                      - (1/Re)(w~_xi2 + w~_xi/xi + w~_eta2) - B T~ = 0
    azimuthal     u~ v~_xi + w~ v~_eta + u~ v~/xi
                      - (1/Re)(v~_xi2 + v~_xi/xi - v~/xi^2 + v~_eta2) = 0
    energy        u~ T~_xi + w~ T~_eta - (1/Pe)(T~_xi2 + T~_xi/xi + T~_eta2) = 0

with ``B = g beta dT H / U0^2``.  Choosing ``U0 = sqrt(g beta dT H)`` makes ``B = 1``,
which is what :class:`CylindricalScales` does by default.

Example
-------
>>> import torch
>>> from pinneapple_physics.axisymmetric import CylindricalScales, axisymmetric_swirl_residuals
>>> scales = CylindricalScales(H=0.15, dT=60.0, nu=8.0e-4, alpha=2.81e-5,
...                            beta=1.5e-4, g=9.81, T_ref=1717.0)
>>> net = torch.nn.Sequential(torch.nn.Linear(2, 32), torch.nn.Tanh(), torch.nn.Linear(32, 5))
>>> pts = torch.rand(64, 2) * torch.tensor([2.0, 1.0])
>>> res = axisymmetric_swirl_residuals(net, pts, scales)
>>> sorted(res)
['continuity', 'energy', 'momentum_r', 'momentum_theta', 'momentum_z']
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

__all__ = [
    "CylindricalScales",
    "AxisymmetricResiduals",
    "axisymmetric_swirl_residuals",
    "field_gradients",
    "CurvilinearGridOperators",
    "fd_first",
    "fd_second",
]


# --------------------------------------------------------------------------
# Scales
# --------------------------------------------------------------------------

@dataclass
class CylindricalScales:
    """Non-dimensionalisation of one axisymmetric operating point.

    Parameters
    ----------
    H:
        Length scale, normally the height of the domain.
    dT:
        Temperature scale (a temperature difference).
    nu, alpha:
        Kinematic viscosity and thermal diffusivity.
    beta, g, T_ref:
        Thermal expansion, gravity and the Boussinesq reference temperature.  Only
        ``beta``, ``g`` and ``dT`` enter the equations, through ``B``.
    U0:
        Velocity scale.  ``None`` uses the buoyancy velocity ``sqrt(g beta dT H)``,
        which makes the buoyancy coefficient exactly one.
    rho:
        Density, used only to report the pressure scale.

    Attributes
    ----------
    Re, Pe, Pr, buoyancy:
        The dimensionless groups that end up in the residuals.
    """

    H: float
    dT: float
    nu: float
    alpha: float
    beta: float = 0.0
    g: float = 9.81
    T_ref: float = 0.0
    U0: float | None = None
    rho: float = 1.0
    T_c: float = 0.0
    xi_min: float = 1e-3
    _derived: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        if self.U0 is None:
            self.U0 = float(np.sqrt(abs(self.g * self.beta * self.dT) * self.H)) or 1.0
        if self.nu <= 0 or self.alpha <= 0 or self.H <= 0:
            raise ValueError("H, nu and alpha must be positive")

    @property
    def Re(self) -> float:
        return self.U0 * self.H / self.nu

    @property
    def Pe(self) -> float:
        return self.U0 * self.H / self.alpha

    @property
    def Pr(self) -> float:
        return self.nu / self.alpha

    @property
    def buoyancy(self) -> float:
        """``g beta dT H / U0^2`` — one when ``U0`` is the buoyancy velocity."""
        return self.g * self.beta * self.dT * self.H / self.U0 ** 2

    @property
    def pressure_scale(self) -> float:
        return self.rho * self.U0 ** 2

    def to_dict(self) -> dict:
        return {"H": self.H, "dT": self.dT, "nu": self.nu, "alpha": self.alpha,
                "beta": self.beta, "g": self.g, "T_ref": self.T_ref, "U0": self.U0,
                "Re": self.Re, "Pe": self.Pe, "Pr": self.Pr,
                "buoyancy_coefficient": self.buoyancy}

    # field normalisation
    def nondim_velocity(self, u):
        return u / self.U0

    def dim_velocity(self, u):
        return u * self.U0

    def nondim_temperature(self, T):
        return (T - self.T_c) / self.dT

    def dim_temperature(self, T):
        return self.T_c + T * self.dT

    def nondim_pressure(self, p):
        return p / self.pressure_scale

    def dim_pressure(self, p):
        return p * self.pressure_scale


# --------------------------------------------------------------------------
# Residuals (automatic differentiation)
# --------------------------------------------------------------------------

@dataclass
class AxisymmetricResiduals:
    """The five residuals, each shaped ``(N, 1)``."""

    continuity: torch.Tensor
    momentum_r: torch.Tensor
    momentum_z: torch.Tensor
    momentum_theta: torch.Tensor
    energy: torch.Tensor

    def as_dict(self) -> dict:
        return {"continuity": self.continuity, "momentum_r": self.momentum_r,
                "momentum_z": self.momentum_z, "momentum_theta": self.momentum_theta,
                "energy": self.energy}

    def mean_square(self) -> dict:
        return {k: (v ** 2).mean() for k, v in self.as_dict().items()}

    def rms(self) -> dict:
        return {k: float(torch.sqrt((v ** 2).mean())) for k, v in self.as_dict().items()}


_DERIV_CACHE = None


def _derivative_transform(model):
    """Vmapped Jacobian + Hessian of ``model``, built once per module.

    Rebuilding the ``torch.func`` transform on every optimisation step costs more
    than the derivative itself for the network sizes a PINN normally uses.
    """
    global _DERIV_CACHE
    if _DERIV_CACHE is None:
        import weakref
        _DERIV_CACHE = weakref.WeakKeyDictionary()
    fn = _DERIV_CACHE.get(model)
    if fn is None:
        def one(pt):
            return model(pt.unsqueeze(0))[0]

        def derivs(pt):
            return (torch.func.jacfwd(one)(pt),
                    torch.func.jacfwd(torch.func.jacfwd(one))(pt))

        fn = torch.func.vmap(derivs)
        _DERIV_CACHE[model] = fn
    return fn


def axisymmetric_swirl_residuals(model, points, scales: CylindricalScales,
                                 component_order=("u_r", "u_z", "u_theta", "p", "T")):
    """Residuals of the five equations at the normalised points ``points``.

    Parameters
    ----------
    model:
        Callable mapping ``(N, 2)`` normalised coordinates to ``(N, 5)`` normalised
        fields, in ``component_order``.
    points:
        ``(N, 2)`` tensor of ``(xi, eta)``.  Points on the axis are pushed to
        ``scales.xi_min`` so no singular term is ever evaluated at ``xi = 0``; the
        axis itself belongs in the boundary conditions, not in the collocation set.
    scales:
        The :class:`CylindricalScales` of the operating point.

    Returns
    -------
    AxisymmetricResiduals

    Notes
    -----
    The derivatives come from one vmapped forward-mode Jacobian pass and one
    vmapped Hessian pass, which is roughly three times cheaper than thirteen
    reverse-mode backward passes for the same numbers.
    """
    if component_order != ("u_r", "u_z", "u_theta", "p", "T"):
        raise ValueError("component_order must be (u_r, u_z, u_theta, p, T) for the "
                         "residuals to be assembled correctly")
    x = points.clone()
    x[:, 0] = torch.clamp(x[:, 0], min=scales.xi_min)
    y = model(x)
    d1, d2 = _derivative_transform(model)(x)
    ur, uz, ut, p, T = (y[:, i:i + 1] for i in range(5))

    ur_xi, ur_et = d1[:, 0, 0:1], d1[:, 0, 1:2]
    uz_xi, uz_et = d1[:, 1, 0:1], d1[:, 1, 1:2]
    ut_xi, ut_et = d1[:, 2, 0:1], d1[:, 2, 1:2]
    p_xi, p_et = d1[:, 3, 0:1], d1[:, 3, 1:2]
    T_xi, T_et = d1[:, 4, 0:1], d1[:, 4, 1:2]

    ur_xixi, ur_etet = d2[:, 0, 0, 0:1], d2[:, 0, 1, 1:2]
    uz_xixi, uz_etet = d2[:, 1, 0, 0:1], d2[:, 1, 1, 1:2]
    ut_xixi, ut_etet = d2[:, 2, 0, 0:1], d2[:, 2, 1, 1:2]
    T_xixi, T_etet = d2[:, 4, 0, 0:1], d2[:, 4, 1, 1:2]

    xi = x[:, 0:1]
    iRe, iPe, B = 1.0 / scales.Re, 1.0 / scales.Pe, scales.buoyancy

    continuity = ur_xi + ur / xi + uz_et
    momentum_r = (ur * ur_xi + uz * ur_et - ut ** 2 / xi + p_xi
                  - iRe * (ur_xixi + ur_xi / xi - ur / xi ** 2 + ur_etet))
    momentum_z = (ur * uz_xi + uz * uz_et + p_et
                  - iRe * (uz_xixi + uz_xi / xi + uz_etet) - B * T)
    momentum_theta = (ur * ut_xi + uz * ut_et + ur * ut / xi
                      - iRe * (ut_xixi + ut_xi / xi - ut / xi ** 2 + ut_etet))
    energy = (ur * T_xi + uz * T_et
              - iPe * (T_xixi + T_xi / xi + T_etet))
    return AxisymmetricResiduals(continuity, momentum_r, momentum_z, momentum_theta, energy)


def field_gradients(model, points, component_order=("u_r", "u_z", "u_theta", "p", "T")):
    """Fields and their first derivatives at ``points``, for gates and plotting."""
    def one(pt):
        return model(pt.unsqueeze(0))[0]

    d1 = torch.func.vmap(torch.func.jacfwd(one))(points)
    out = {"fields": model(points)}
    for i, name in enumerate(component_order):
        out[name + "_xi"] = d1[:, i, 0:1]
        out[name + "_eta"] = d1[:, i, 1:2]
    return out


# --------------------------------------------------------------------------
# Independent numerical operators on a structured grid
# --------------------------------------------------------------------------

def _prepare(f, x, axis):
    f = np.asarray(f, float)
    x = np.asarray(x, float)
    f = np.moveaxis(f, axis, -1)
    if x.ndim == 1:
        if x.size != f.shape[-1]:
            raise ValueError(f"coordinate length {x.size} does not match axis length {f.shape[-1]}")
        x = x.reshape((1,) * (f.ndim - 1) + (x.size,))
    else:
        x = np.moveaxis(x, axis, -1)
    return f, np.broadcast_to(x, f.shape)


def fd_first(f, x, axis):
    """Second-order first derivative of ``f`` with respect to ``x`` along ``axis``.

    ``x`` may be a vector shared by every line or an array shaped like ``f``, which
    is what a coordinate that varies along each line needs.  Non-uniform spacing is
    supported and the edges use second-order one-sided stencils.
    """
    f, x = _prepare(f, x, axis)
    if f.shape[-1] < 3:
        raise ValueError("a second-order derivative needs at least 3 points")
    d = np.empty_like(f)
    h_p = x[..., 2:] - x[..., 1:-1]
    h_m = x[..., 1:-1] - x[..., :-2]
    d[..., 1:-1] = (-h_p / (h_m * (h_m + h_p))) * f[..., :-2] \
        + ((h_p - h_m) / (h_m * h_p)) * f[..., 1:-1] \
        + (h_m / (h_p * (h_m + h_p))) * f[..., 2:]
    h0, h1 = x[..., 1] - x[..., 0], x[..., 2] - x[..., 1]
    d[..., 0] = (-(2 * h0 + h1) / (h0 * (h0 + h1))) * f[..., 0] \
        + ((h0 + h1) / (h0 * h1)) * f[..., 1] \
        - (h0 / (h1 * (h0 + h1))) * f[..., 2]
    hn0, hn1 = x[..., -1] - x[..., -2], x[..., -2] - x[..., -3]
    d[..., -1] = ((2 * hn0 + hn1) / (hn0 * (hn0 + hn1))) * f[..., -1] \
        - ((hn0 + hn1) / (hn0 * hn1)) * f[..., -2] \
        + (hn0 / (hn1 * (hn0 + hn1))) * f[..., -3]
    return np.moveaxis(d, -1, axis)


def fd_second(f, x, axis):
    """Second-order second derivative of ``f`` with respect to ``x`` along ``axis``."""
    f, x = _prepare(f, x, axis)
    d = np.empty_like(f)
    h_p = x[..., 2:] - x[..., 1:-1]
    h_m = x[..., 1:-1] - x[..., :-2]
    d[..., 1:-1] = (2.0 / (h_m * (h_m + h_p))) * f[..., :-2] \
        - (2.0 / (h_m * h_p)) * f[..., 1:-1] \
        + (2.0 / (h_p * (h_m + h_p))) * f[..., 2:]
    h0, h1 = x[..., 1] - x[..., 0], x[..., 2] - x[..., 1]
    d[..., 0] = (2.0 / (h0 * (h0 + h1))) * f[..., 0] \
        - (2.0 / (h0 * h1)) * f[..., 1] \
        + (2.0 / (h1 * (h0 + h1))) * f[..., 2]
    hn0, hn1 = x[..., -1] - x[..., -2], x[..., -2] - x[..., -3]
    d[..., -1] = (2.0 / (hn0 * (hn0 + hn1))) * f[..., -1] \
        - (2.0 / (hn0 * hn1)) * f[..., -2] \
        + (2.0 / (hn1 * (hn0 + hn1))) * f[..., -3]
    return np.moveaxis(d, -1, axis)


class CurvilinearGridOperators:
    """Derivatives on a structured grid whose radial lines curve.

    The mapping is ``r = R[j, i]``, ``z = Z[j]``: ``z`` depends only on the level
    index, so a level line is a line of constant ``z`` while the lines running in
    the level direction are curved.  CFD exports of rectangular domains are often
    not tensor-product, and differentiating them as if they were puts a systematic
    error in every derivative — this class applies the exact chain rule instead.

    Because ``z`` does not depend on ``i``, the radial derivative at constant ``z``
    is a plain row derivative, and the axial one follows from

        f_z   = (D_j f - f_r D_j r) / D_j z
        f_rz  = (D_j f_r - f_rr D_j r) / D_j z
        f_zz  = (D_jj f - f_rr (D_j r)^2 - 2 f_rz D_j r D_j z - f_r D_jj r
                 - f_z D_jj z) / (D_j z)^2

    with ``D_j`` the derivative with respect to the *level index*, not with respect
    to ``z``.  Mixing the two conventions is the mistake this class exists to avoid.
    """

    def __init__(self, R, Z):
        self.R = np.asarray(R, float)
        self.Z = np.asarray(Z, float)
        if self.R.ndim != 2:
            raise ValueError("R must be a 2-D array of shape (levels, radial nodes)")
        if self.Z.ndim != 1 or self.Z.size != self.R.shape[0]:
            raise ValueError("Z must be 1-D with one value per level")
        j = np.arange(self.Z.size, dtype=float)
        self.r_j = fd_first(self.R, j, axis=0)
        self.r_jj = fd_second(self.R, j, axis=0)
        self.z_j = fd_first(self.Z, j, axis=0)
        self.z_jj = fd_second(self.Z, j, axis=0)
        self.j_index = j

    def derivatives(self, f) -> dict:
        """``f_r``, ``f_z``, ``f_rr``, ``f_zz``, ``f_rz`` on the grid."""
        f = np.asarray(f, float)
        f_r = fd_first(f, self.R, axis=1)
        f_rr = fd_second(f, self.R, axis=1)
        f_j = fd_first(f, self.j_index, axis=0)
        f_jj = fd_second(f, self.j_index, axis=0)
        f_rj = fd_first(f_r, self.j_index, axis=0)
        r_j, z_j = self.r_j, self.z_j[:, None]
        r_jj, z_jj = self.r_jj, self.z_jj[:, None]
        f_z = (f_j - f_r * r_j) / z_j
        f_rz = (f_rj - f_rr * r_j) / z_j
        f_zz = (f_jj - f_rr * r_j ** 2 - 2.0 * f_rz * r_j * z_j
                - f_r * r_jj - f_z * z_jj) / z_j ** 2
        return {"f_r": f_r, "f_z": f_z, "f_rr": f_rr, "f_zz": f_zz, "f_rz": f_rz}

    def divergence(self, u_r, u_z):
        """``(1/r) d(r u_r)/dr + du_z/dz``, with the axis handled by regularity."""
        ur = self.derivatives(u_r)
        uz = self.derivatives(u_z)
        with np.errstate(divide="ignore", invalid="ignore"):
            out = ur["f_r"] + u_r / self.R + uz["f_z"]
        out[:, 0] = 2.0 * ur["f_r"][:, 0] + uz["f_z"][:, 0]
        return out

    def laplacian(self, f):
        """``f_rr + f_r/r + f_zz``, with the axis handled by regularity."""
        d = self.derivatives(f)
        with np.errstate(divide="ignore", invalid="ignore"):
            out = d["f_rr"] + d["f_r"] / self.R + d["f_zz"]
        out[:, 0] = 2.0 * d["f_rr"][:, 0] + d["f_zz"][:, 0]
        return out

    def residuals(self, fields: dict, scales: CylindricalScales) -> dict:
        """The five residuals evaluated on the grid, in the same non-dimensional form."""
        ur, uz, ut = fields["u_r"], fields["u_z"], fields["u_swirl"]
        p, T = fields["p"], fields["T"]
        R = self.R
        dur, duz, dut = (self.derivatives(v) for v in (ur, uz, ut))
        dp, dT_ = self.derivatives(p), self.derivatives(T)
        nu_alpha = 1.0
        with np.errstate(divide="ignore", invalid="ignore"):
            cont = dur["f_r"] + ur / R + duz["f_z"]
            mom_r = (ur * dur["f_r"] + uz * dur["f_z"] - ut ** 2 / R + dp["f_r"]
                     - (dur["f_rr"] + dur["f_r"] / R - ur / R ** 2 + dur["f_zz"]) / scales.Re)
            mom_z = (ur * duz["f_r"] + uz * duz["f_z"] + dp["f_z"]
                     - (duz["f_rr"] + duz["f_r"] / R + duz["f_zz"]) / scales.Re
                     - scales.buoyancy * T)
            mom_t = (ur * dut["f_r"] + uz * dut["f_z"] + ur * ut / R
                     - (dut["f_rr"] + dut["f_r"] / R - ut / R ** 2 + dut["f_zz"]) / scales.Re)
            energy = (ur * dT_["f_r"] + uz * dT_["f_z"]
                      - (dT_["f_rr"] + dT_["f_r"] / R + dT_["f_zz"]) / scales.Pe)
        for arr in (cont, mom_r, mom_z, mom_t, energy):
            arr[:, 0] = np.nan          # the axis carries 0/0 limits; judge it separately
        return {"continuity": cont, "momentum_r": mom_r, "momentum_z": mom_z,
                "momentum_theta": mom_t, "energy": energy}
