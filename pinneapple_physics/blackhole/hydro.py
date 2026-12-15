"""Viscous hydrodynamics of accretion around a Schwarzschild black hole, axisymmetric (r, theta), PyTorch.

The set-up of the simulations behind Duarte, Nemmen & Navarro (2022, MNRAS 512, 5848), "Black hole weather
forecasting with deep learning", which were run with PLUTO (Almeida & Nemmen 2020): a radiatively inefficient
accretion flow (RIAF) that grows from a hot torus of gas around the hole.

Physics
-------
* Units G = M = c = 1: lengths in GM/c^2, times in GM/c^3 ("M"). Schwarzschild radius r_s = 2.
* Paczynski-Wiita potential Phi = -1 / (r - 2): Newtonian hydro that reproduces the innermost stable orbit
  (r = 6) and the marginally bound orbit (r = 4) of the Schwarzschild metric.
* Adiabatic gas (gamma = 5/3), no cooling (radiatively inefficient), total energy evolved, so viscous heating
  stays in the gas.
* Shear viscosity with only the azimuthal stress components T_rphi and T_thetaphi, the usual choice for
  alpha-viscosity RIAF simulations (Stone, Pringle & Begelman 1999), with two prescriptions:
  ``"SS"`` (Shakura-Sunyaev) nu = alpha c_s^2 / Omega_K and ``"ST"`` (Stone et al. K-model) nu = alpha r^(1/2).
* Initial condition: an equilibrium torus with a power-law specific angular momentum l(R) = l_c (R/R_c)^a,
  in a cold, tenuous atmosphere.

Numerics
--------
Finite volume on a log-spaced r grid and a uniform theta grid in [0, pi]; MUSCL (minmod) reconstruction of
primitive variables, HLL fluxes, SSP-RK2. The conserved variables are (rho, rho v_r, rho v_theta, rho l, E)
with l = r sin(theta) v_phi, so angular momentum is conserved to round-off: its only sources are the fluxes
through the radial boundaries. Exact geometric source terms (cell-averaged 1/r and the theta-face area
difference) keep a uniform pressure in balance to round-off.

Boundaries: outflow at r_in and r_out (no inflow: v_r <= 0 at r_in, v_r >= 0 at r_out), reflecting at the
poles. The mass and angular momentum that leave through each radial boundary are accumulated, so the global
budgets close (``budget()``), which the tests check.

Backends: this module is the reference. ``RIAFConfig(backend="numba")`` runs the same scheme as fused loops on the
CPU (:mod:`~pinneapple_physics.blackhole.hydro_numba`) and ``backend="warp"`` as the GPU vendor Warp kernels
(:mod:`~pinneapple_physics.blackhole.hydro_warp`), which is also the path that runs on a GPU and behind ``wp.Tape``.
Both are optional, and the tests check each against this module to round-off.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

__all__ = ["RIAFConfig", "AccretionFlow", "accreted_mass", "torus_state", "bondi_pw"]


@dataclass
class RIAFConfig:
    nr: int = 128
    ntheta: int = 64
    r_in: float = 4.0                 # 2 Schwarzschild radii
    r_out: float = 400.0              # 200 Schwarzschild radii
    gamma: float = 5.0 / 3.0
    alpha: float = 0.1
    viscosity: str = "SS"             # "SS" | "ST" | "none"
    cfl: float = 0.3
    rho_floor: float = 1e-7
    p_floor: float = 1e-11
    v_max: float = 0.9                # speed cap (units of c) for near-empty cells
    t_cap: float | None = 2.0      # temperature ceiling c_s^2 <= t_cap |Phi| (None: off)
    outer_bc: str = "outflow"         # "outflow" (no inflow) | "fixed" (ghosts keep their initial state, e.g. Bondi)
    backend: str = "torch"            # "torch" (reference, also spelled "reference") | "numba" (fused loops, CPU)
                                      # | "warp" (the GPU vendor Warp kernels: CPU or GPU, and behind wp.Tape)
    # torus (pressure maximum at R_c on the equator, inner edge at R_edge, l = l_c (R / R_c)**a)
    torus_rc: float = 20.0
    torus_edge: float = 12.0                # outer edge ~58 for a = 0
    torus_a: float = 0.0
    rho_atm: float = 1e-4             # atmosphere density at r_in (falls as r**-1.5), relative to torus max
    perturbation: float = 0.01        # relative random density noise in the torus (breaks symmetry)
    perturbation_kind: str = "cell"   # "cell": white noise per cell | "modes": seeded smooth modes, same on every grid
    seed: int = 0
    dtype: torch.dtype = torch.float64
    device: str = "cpu"

    def name(self) -> str:
        return f"PL{self.torus_a:g}{self.viscosity}{self.alpha:g}"

    def __post_init__(self):
        # "reference" is the name the Warp work uses for the PyTorch solver; keep one spelling internally
        if self.backend == "reference":
            self.backend = "torch"
        if self.backend not in ("torch", "numba", "warp"):
            raise ValueError(f"unknown backend {self.backend!r}: 'torch' (reference), 'numba' or 'warp'")


def _phi(r):
    return -1.0 / (r - 2.0)


def _dphi(r):
    return 1.0 / (r - 2.0) ** 2


def _omega_k(r):
    return 1.0 / ((r - 2.0) * torch.sqrt(r) if torch.is_tensor(r) else (r - 2.0) * math.sqrt(r))


def _minmod(a, b):
    return torch.where(a * b > 0, torch.sign(a) * torch.minimum(a.abs(), b.abs()), torch.zeros_like(a))


class AccretionFlow:
    """2.5-D (axisymmetric, with v_phi) viscous accretion flow; ``run`` saves snapshots of the primitives."""

    NG = 2

    def __init__(self, cfg: RIAFConfig):
        self.cfg = c = cfg
        dt_, dev = c.dtype, torch.device(c.device)
        self.kw = dict(dtype=dt_, device=dev)
        g = self.NG
        # faces including ghosts: r log-spaced, theta uniform (ghost faces continue the spacing)
        dlr = math.log(c.r_out / c.r_in) / c.nr
        rf = c.r_in * np.exp(dlr * np.arange(-g, c.nr + g + 1))
        dth = math.pi / c.ntheta
        thf = dth * np.arange(-g, c.ntheta + g + 1)
        self.rf_np, self.thf_np = rf, thf
        rf_t, thf_t = torch.tensor(rf, **self.kw), torch.tensor(thf, **self.kw)
        r0, r1 = rf_t[:-1], rf_t[1:]
        t0, t1 = thf_t[:-1], thf_t[1:]
        # cell centres: volume-weighted r, mid theta
        self.r = (0.75 * (r1 ** 4 - r0 ** 4) / (r1 ** 3 - r0 ** 3))[:, None]
        self.th = (0.5 * (t0 + t1))[None, :]
        self.inv_r = (1.5 * (r1 ** 2 - r0 ** 2) / (r1 ** 3 - r0 ** 3))[:, None]          # <1/r> over the cell
        self.dcos = (torch.cos(t0) - torch.cos(t1))[None, :]                            # > 0 inside [0, pi]
        self.vol = ((r1 ** 3 - r0 ** 3) / 3.0)[:, None] * self.dcos                    # / (2 pi)
        self.area_r = (rf_t ** 2)[:, None] * self.dcos                                  # r faces (nr+2g+1, nth+2g)
        self.area_t = (0.5 * (r1 ** 2 - r0 ** 2))[:, None] * torch.sin(thf_t)[None, :].abs()  # theta faces
        self.geo_t = (torch.sin(t1) - torch.sin(t0))[None, :] / self.dcos                # pressure source in theta
        self.sin = torch.sin(self.th)
        self.R = self.r * self.sin                                                     # cylindrical radius
        self.rf_c = rf_t[:, None]                                                      # r at r-faces
        self.thf_c = thf_t[None, :]
        self.dr_c = (r1 - r0)[:, None]
        self.W = torch.zeros((5, c.nr + 2 * g, c.ntheta + 2 * g), **self.kw)          # rho, vr, vth, vphi, p
        self.t = 0.0
        self.boundary = {"mass_in": 0.0, "mass_out": 0.0, "angmom_in": 0.0, "angmom_out": 0.0}
        self.mdot_in = 0.0                                                             # latest accretion rate
        self.capped = 0
        self.ii = (slice(None), slice(g, -g), slice(g, -g))
        self._outer = None                     # fixed outer ghosts (outer_bc="fixed"), set by set_primitives
        if c.backend == "warp":                # fail here, with the install line, not at the first step
            from . import hydro_warp
            hydro_warp.require_warp()

    # ------------------------------------------------------------------ state
    def interior(self, A: torch.Tensor) -> torch.Tensor:
        return A[..., self.NG:-self.NG, self.NG:-self.NG]

    def set_primitives(self, W_int) -> None:
        self.W[self.ii] = torch.as_tensor(W_int, **self.kw)
        self._outer = None
        if self.cfg.outer_bc == "fixed":                # hold the outer ghosts at the initial outermost state
            g = self.NG
            self.W[:, -g:, :] = self.W[:, -g - 1:-g, :]
            self._outer = self.W[:, -g:, :].clone()
        self._bc(self.W)
        if self._outer is not None:
            self._outer = self.W[:, -self.NG:, :].clone()   # with the pole ghosts filled in

    def prim_to_cons(self, W, R=None):
        rho, vr, vth, vph, p = W
        R = self.R if R is None else R
        return torch.stack([rho, rho * vr, rho * vth, rho * vph * R,
                            p / (self.cfg.gamma - 1) + 0.5 * rho * (vr ** 2 + vth ** 2 + vph ** 2)])

    def cons_to_prim(self, U):
        c = self.cfg
        rho = U[0].clamp(min=c.rho_floor)
        vr, vth = U[1] / rho, U[2] / rho
        vph = U[3] / (rho * self.R)
        ek = 0.5 * rho * (vr ** 2 + vth ** 2 + vph ** 2)
        p = ((c.gamma - 1) * (U[4] - ek)).clamp(min=c.p_floor)
        return torch.stack([rho, vr, vth, vph, p])

    # ------------------------------------------------------------------ boundaries
    def _bc(self, W):
        """Fill the ghost cells in place and return ``W`` (the steppers call this on their own state)."""
        W.copy_(self.bc_functional(W))
        return W

    def bc_functional(self, W):
        """The same boundaries as a new tensor, which is what autograd can go through.

        ``W[1, :g, :] = W[1, :g, :].clamp(max=0.0)`` writes into the tensor ``clamp`` saved for its backward, and
        torch then refuses the backward pass ("a variable needed for gradient computation has been modified by an
        inplace operation"). Here every read is from the tensor being left behind and every write goes into a fresh
        clone, so the rules -- ghost rows: zero gradient at r_in, held at r_out, no inflow; ghost columns: reflected
        at the poles with v_theta flipped -- are written once and ``_bc`` is a copy of the result.
        """
        g = self.NG
        outer = getattr(self, "_outer", None)
        W2 = W.clone()
        for k in range(g):
            W2[:, k, :] = W[:, g, :]                      # inner r: zero gradient
            W2[:, -1 - k, :] = W[:, -1 - g, :]            # outer r
        W2[1, :g, :] = W[1, g:g + 1, :].clamp(max=0.0)    # no inflow at r_in
        if outer is not None:
            W2[:, -g:, :] = outer                         # held outer ghosts (outer_bc="fixed")
        else:
            W2[1, -g:, :] = W[1, -g - 1:-g, :].clamp(min=0.0)
        for k in range(g):                               # poles: reflect (v_theta flips sign)
            W2[:, :, g - 1 - k] = W2[:, :, g + k]
            W2[:, :, -g + k] = W2[:, :, -g - 1 - k]
        W2[2, :, :g] = -W2[2, :, :g]
        W2[2, :, -g:] = -W2[2, :, -g:]
        return W2

    # ------------------------------------------------------------------ physics pieces
    def _nu(self, W):
        c = self.cfg
        if c.viscosity == "none" or c.alpha == 0:
            return torch.zeros_like(W[0])
        if c.viscosity == "SS":
            cs2 = c.gamma * W[4] / W[0]
            return c.alpha * cs2 / _omega_k(self.r)
        if c.viscosity == "ST":
            return (c.alpha * torch.sqrt(self.r)).expand_as(W[0])
        raise ValueError(f"unknown viscosity '{c.viscosity}'")

    def _flux(self, WL, WR, d, Rf):
        """HLL flux through faces normal to direction d (0 = r, 1 = theta); Rf = cylindrical radius at the faces."""
        gam = self.cfg.gamma

        def phys(W):
            rho, vr, vth, vph, p = W
            vn = vr if d == 0 else vth
            ell = vph * Rf
            E = p / (gam - 1) + 0.5 * rho * (vr ** 2 + vth ** 2 + vph ** 2)
            U = torch.stack([rho, rho * vr, rho * vth, rho * ell, E])
            F = torch.stack([rho * vn, rho * vr * vn + (p if d == 0 else 0 * p),
                             rho * vth * vn + (p if d == 1 else 0 * p), rho * ell * vn, (E + p) * vn])
            return U, F, vn, torch.sqrt(gam * p / rho)

        UL, FL, vL, cL = phys(WL)
        UR, FR, vR, cR = phys(WR)
        SL = torch.minimum(vL - cL, vR - cR).clamp(max=0.0)
        SR = torch.maximum(vL + cL, vR + cR).clamp(min=0.0)
        return (SR * FL - SL * FR + SL * SR * (UR - UL)) / (SR - SL + 1e-300)

    def _recon(self, W, d):
        """Left/right states at the interior faces along d (faces between cells 1..n+2g-2)."""
        if d == 0:
            dm, dp = W[:, 1:-1] - W[:, :-2], W[:, 2:] - W[:, 1:-1]
            s = _minmod(dm, dp)
            Wc = W[:, 1:-1]
            return (Wc + 0.5 * s)[:, :-1], (Wc - 0.5 * s)[:, 1:]
        dm, dp = W[:, :, 1:-1] - W[:, :, :-2], W[:, :, 2:] - W[:, :, 1:-1]
        s = _minmod(dm, dp)
        Wc = W[:, :, 1:-1]
        return (Wc + 0.5 * s)[:, :, :-1], (Wc - 0.5 * s)[:, :, 1:]

    def rhs(self, W):
        """dU/dt on the interior cells, plus the mass / angular-momentum fluxes through r_in and r_out."""
        c, g = self.cfg, self.NG
        rho, vr, vth, vph, p = W
        # ---- r direction: faces g .. n+g (the n+1 faces bounding the interior), theta interior
        nr, nt = c.nr, c.ntheta
        WL, WR = self._recon(W, 0)                       # output face m lies between cells m+1 and m+2
        WL, WR = WL[:, g - 2:g - 1 + nr, g:-g], WR[:, g - 2:g - 1 + nr, g:-g]
        rfc = self.rf_c[g:g + nr + 1]                     # (nr+1, 1)
        sin_c = self.sin[:, g:-g]
        Fr = self._flux(WL, WR, 0, rfc * sin_c)
        # ---- theta direction
        WL, WR = self._recon(W, 1)
        WL, WR = WL[:, g:-g, g - 2:g - 1 + nt], WR[:, g:-g, g - 2:g - 1 + nt]
        thf = self.thf_c[:, g:g + nt + 1]
        Rft = self.r[g:-g] * torch.sin(thf)
        Ft = self._flux(WL, WR, 1, Rft)
        # ---- viscous stresses (only T_rphi, T_thetaphi)
        nu = self._nu(W)
        if c.viscosity != "none" and c.alpha > 0:
            Om = vph / self.R.abs().clamp(min=1e-12)
            rn = rho * nu
            # r faces
            rn_f = 0.5 * (rn[g - 1:-g, g:-g] + rn[g:-(g - 1) or None, g:-g])
            dOm = (Om[g:-(g - 1) or None, g:-g] - Om[g - 1:-g, g:-g]) / (self.r[g:-(g - 1) or None] - self.r[g - 1:-g])
            T_rp = rn_f * rfc * sin_c * dOm
            vph_f = 0.5 * (vph[g - 1:-g, g:-g] + vph[g:-(g - 1) or None, g:-g])
            Fr = Fr.clone()
            Fr[3] = Fr[3] - rfc * sin_c * T_rp
            Fr[4] = Fr[4] - vph_f * T_rp
            # theta faces
            rn_f = 0.5 * (rn[g:-g, g - 1:-g] + rn[g:-g, g:-(g - 1) or None])
            dth = self.th[:, g:-(g - 1) or None] - self.th[:, g - 1:-g]
            dOm = (Om[g:-g, g:-(g - 1) or None] - Om[g:-g, g - 1:-g]) / dth
            sf = torch.sin(thf)
            T_tp = rn_f * sf * dOm
            vph_f = 0.5 * (vph[g:-g, g - 1:-g] + vph[g:-g, g:-(g - 1) or None])
            Ft = Ft.clone()
            Ft[3] = Ft[3] - self.r[g:-g] * sf * T_tp
            Ft[4] = Ft[4] - vph_f * T_tp
        Ar = self.area_r[g:g + nr + 1, g:-g]              # (nr+1, nth)
        At = self.area_t[g:-g, g:g + nt + 1]              # (nr, nth+1)
        vol = self.vol[g:-g, g:-g]
        aFr, aFt = Ar * Fr, At * Ft
        dU = -((aFr[:, 1:] - aFr[:, :-1]) + (aFt[:, :, 1:] - aFt[:, :, :-1])) / vol
        # ---- sources
        Wi = W[self.ii]
        rho, vr, vth, vph, p = Wi
        ir = self.inv_r[g:-g]
        r = self.r[g:-g]
        cot_geo = self.geo_t[:, g:-g]
        cot = torch.cos(self.th[:, g:-g]) / self.sin[:, g:-g]
        S = torch.zeros_like(dU)
        S[1] = ir * (rho * (vth ** 2 + vph ** 2) + 2 * p) - rho * _dphi(r)
        S[2] = ir * (p * cot_geo + rho * vph ** 2 * cot - rho * vr * vth)
        S[4] = -rho * vr * _dphi(r)
        fluxes = {"mass_in": -aFr[0, 0].sum(), "mass_out": aFr[0, -1].sum(),
                  "angmom_in": -aFr[3, 0].sum(), "angmom_out": aFr[3, -1].sum()}
        return dU + S, fluxes, nu

    def _numba(self):
        if getattr(self, "_nb", None) is None:
            from .hydro_numba import NumbaStepper
            if self.cfg.dtype != torch.float64 or self.cfg.device != "cpu":
                raise ValueError("backend='numba' needs float64 on the CPU")
            self._nb = NumbaStepper(self)
        return self._nb

    def _warp(self):
        """The Warp stepper of this flow (``backend="warp"``), built on first use from :mod:`hydro_warp`."""
        if getattr(self, "_wp_backend", None) is None:
            from .hydro_warp import warp_stepper
            self._wp_backend = warp_stepper(self)
        return self._wp_backend

    def dt(self, nu=None) -> float:
        if self.cfg.backend == "numba":
            return float(self._numba().dt())
        c, g = self.cfg, self.NG
        Wi = self.W[self.ii]
        cs = torch.sqrt(c.gamma * Wi[4] / Wi[0])
        dr = self.dr_c[g:-g]
        rdt = self.r[g:-g] * (math.pi / c.ntheta)
        dt_h = torch.minimum(dr / (Wi[1].abs() + cs), rdt / (Wi[2].abs() + cs)).min()
        if nu is None:
            nu = self._nu(self.W)
        nu_i = self.interior(nu)
        if float(nu_i.max()) > 0:
            dmin = torch.minimum(dr, rdt) ** 2
            dt_v = (0.25 * dmin / nu_i.clamp(min=1e-300)).min()      # explicit diffusion limit
            return float(torch.minimum(c.cfl * dt_h, dt_v))
        return float(c.cfl * dt_h)

    def step(self, dt: float | None = None) -> float:
        dt = self.dt() if dt is None else dt
        if self.cfg.backend in ("numba", "warp"):
            stepper = self._numba() if self.cfg.backend == "numba" else self._warp()
            f1, f2, self.capped = stepper.step(dt)
            two_pi = 2 * math.pi
            for n_, k in enumerate(("mass_in", "mass_out", "angmom_in", "angmom_out")):
                self.boundary[k] += float(0.5 * dt * (f1[n_] + f2[n_])) * two_pi
            self.mdot_in = float(0.5 * (f1[0] + f2[0])) * two_pi
            self.t += dt
            return dt
        g = self.NG
        U0 = self.prim_to_cons(self.W[self.ii], self.R[g:-g, g:-g])
        k1, f1, _ = self.rhs(self.W)
        U1 = U0 + dt * k1
        self.W[self.ii] = self.cons_to_prim_i(U1)
        self._bc(self.W)
        k2, f2, _ = self.rhs(self.W)
        U2 = 0.5 * (U0 + U1 + dt * k2)
        self.W[self.ii] = self.cons_to_prim_i(U2)
        self._bc(self.W)
        two_pi = 2 * math.pi
        for k in self.boundary:
            self.boundary[k] += float(0.5 * dt * (f1[k] + f2[k])) * two_pi
        self.mdot_in = float(0.5 * (f1["mass_in"] + f2["mass_in"])) * two_pi
        self.t += dt
        return dt

    def cons_to_prim_i(self, U):
        """cons_to_prim on interior cells (uses the interior cylindrical radius), with the usual safety caps of
        black-hole hydro codes in the tenuous atmosphere: speeds below ``v_max`` (in units of c) and a
        temperature ceiling c_s^2 <= t_cap |Phi|. Both act only on near-empty cells; ``self.capped`` counts them."""
        c, g = self.cfg, self.NG
        R = self.R[g:-g, g:-g]
        r = self.r[g:-g]
        rho = U[0].clamp(min=c.rho_floor)
        vr, vth = U[1] / rho, U[2] / rho
        vph = U[3] / (rho * R)
        vmag = torch.sqrt(vr ** 2 + vth ** 2 + vph ** 2)
        scale = (c.v_max / vmag.clamp(min=1e-300)).clamp(max=1.0)
        vr, vth, vph = vr * scale, vth * scale, vph * scale
        ek = 0.5 * rho * (vr ** 2 + vth ** 2 + vph ** 2)
        p = ((c.gamma - 1) * (U[4] - ek)).clamp(min=c.p_floor)
        self.capped = int((scale < 1).sum())
        if c.t_cap is not None:
            p_max = c.t_cap * rho / (c.gamma * (r - 2.0))
            self.capped += int((p > p_max).sum())
            p = torch.minimum(p, p_max)
        return torch.stack([rho, vr, vth, vph, p])

    # ------------------------------------------------------------------ diagnostics
    def totals(self) -> dict[str, float]:
        g = self.NG
        U = self.prim_to_cons(self.W)[:, g:-g, g:-g]
        vol = self.vol[g:-g, g:-g] * 2 * math.pi
        return {"mass": float((U[0] * vol).sum()), "angmom": float((U[3] * vol).sum())}

    def budget(self) -> dict[str, float]:
        """Totals plus everything that crossed the radial boundaries (in - out), for conservation checks."""
        tot = self.totals()
        b = self.boundary
        return {"mass": tot["mass"] + b["mass_in"] + b["mass_out"],
                "angmom": tot["angmom"] + b["angmom_in"] + b["angmom_out"]}

    def primitives(self) -> np.ndarray:
        """Interior primitive fields (5, nr, ntheta): rho, v_r, v_theta, v_phi, p."""
        return self.interior(self.W).cpu().numpy()

    def grid(self) -> dict[str, np.ndarray]:
        g = self.NG
        return {"r": self.r[g:-g, 0].cpu().numpy(), "theta": self.th[0, g:-g].cpu().numpy(),
                "r_faces": self.rf_np[g:-g], "theta_faces": self.thf_np[g:-g]}

    def run(self, t_end: float, every: float, *, callback=None, max_steps: int = 10 ** 9) -> dict[str, np.ndarray]:
        """Advance to ``t_end``, saving the primitives every ``every`` (times are hit exactly).

        Returns {"t": (T,), "frames": (T, 5, nr, ntheta) float32, "mdot": (T,)}, frame 0 = current state.
        """
        times, frames, mdot = [self.t], [self.primitives().astype(np.float32)], [self.mdot_in]
        t_next, n = self.t + every, 0
        while self.t < t_end - 1e-9 and n < max_steps:
            dt = min(self.dt(), t_next - self.t)
            self.step(dt)
            n += 1
            if not np.isfinite(self.mdot_in):
                raise FloatingPointError(f"non-finite state at t = {self.t:.3f}")
            if self.t >= t_next - 1e-9:
                times.append(self.t)
                frames.append(self.primitives().astype(np.float32))
                mdot.append(self.mdot_in)
                if callback is not None:
                    callback(self, len(frames) - 1)
                t_next += every
        return {"t": np.asarray(times), "frames": np.stack(frames), "mdot": np.asarray(mdot)}


def accreted_mass(flow: AccretionFlow, steps: int, *, dt: float) -> torch.Tensor:
    """Mass through ``r_in`` over ``steps`` SSP-RK2 steps, as a 0-dim tensor that keeps the autograd graph.

    ``AccretionFlow.step`` reports the accretion rate as a Python float (``float(...)``), which detaches it, and it
    writes each new state into ``self.W`` in place, which autograd cannot back-propagate through (the previous
    stage's operands are needed and have been overwritten). This runs the same two stages out of place -- a fresh
    clone per update, and :meth:`AccretionFlow.bc_functional` for the ghost cells -- and returns
    ``dt x (stage-1 + stage-2 inner flux)`` summed over the steps, times 2 pi, which is the mass ``run`` would have
    accumulated in ``boundary["mass_in"]``.

    ``dt`` is fixed here on purpose: the reference picks it from the state, and a step that depends on ``alpha``
    would have to be differentiated as well, while the number of steps to reach a physical time is not a
    differentiable quantity at all. With ``dt`` fixed, ``total.backward()`` gives the derivative of the accreted mass
    with respect to ``cfg.alpha`` (or any torus parameter that enters through the state) at that time step.

    ``flow.W`` is left where it was: build a fresh flow for each evaluation.
    """
    g = AccretionFlow.NG
    ii = flow.ii
    R = flow.R[g:-g, g:-g]
    W = flow.W.clone()
    total = torch.zeros((), **flow.kw)
    two_pi = 2 * math.pi
    for _ in range(steps):
        U0 = flow.prim_to_cons(W[ii], R)
        k1, f1, _ = flow.rhs(W)
        U1 = U0 + dt * k1
        W = W.clone()
        W[ii] = flow.cons_to_prim_i(U1)
        W = flow.bc_functional(W)
        k2, f2, _ = flow.rhs(W)
        U2 = 0.5 * (U0 + U1 + dt * k2)
        W = W.clone()
        W[ii] = flow.cons_to_prim_i(U2)
        W = flow.bc_functional(W)
        total = total + 0.5 * dt * (f1["mass_in"] + f2["mass_in"]) * two_pi
    return total


# ---------------------------------------------------------------------- initial conditions
def _mode_noise(rng, x, y, kmax: int = 24) -> np.ndarray:
    """Sum of sin/cos modes in the unit square (x = normalised log r, y = theta / pi) with seeded random phases.

    A continuous field, so every grid samples the same perturbation (needed for a resolution study); the
    shortest wavelength (1/kmax of the domain) is resolved by the coarsest 64 x 32 grid. Scaled to [-1, 1].
    """
    modes = [(kx, ky, rng.normal() / math.hypot(kx, ky), rng.uniform(0, 2 * math.pi), rng.uniform(0, 2 * math.pi))
             for kx in range(1, kmax + 1) for ky in range(1, kmax // 2 + 1)]

    def field(xx, yy):
        out = np.zeros(np.broadcast_shapes(np.shape(xx), np.shape(yy)))
        for kx, ky, a, px, py in modes:
            out += a * np.sin(2 * math.pi * kx * xx + px) * np.sin(2 * math.pi * ky * yy + py)
        return out

    s = np.linspace(0, 1, 513)                          # fixed normalisation grid: the same scale on every grid
    return field(x, y) / np.abs(field(s[:, None], s[None, :])).max()


def torus_state(flow: AccretionFlow) -> np.ndarray:
    """Equilibrium torus with l(R) = l_c (R/R_c)^a (pressure maximum at R_c, inner edge at R_edge) in an atmosphere.

    Enthalpy h = gamma/(gamma-1) p/rho = C - Phi(r) + int l^2/R^3 dR; with the polytrope p = K rho^gamma and
    the density maximum normalised to 1.
    """
    c, g = flow.cfg, AccretionFlow.NG
    r = flow.r[g:-g].cpu().numpy()
    th = flow.th[:, g:-g].cpu().numpy()
    R = r * np.sin(th)
    a, Rc, Re, gam = c.torus_a, c.torus_rc, c.torus_edge, c.gamma
    lc = Rc ** 1.5 / (Rc - 2.0)                         # Keplerian (Paczynski-Wiita) at the pressure maximum

    def psi(Rr):                                        # int l^2 / R^3 dR
        return -lc ** 2 * (Rr / Rc) ** (2 * a) / ((2 - 2 * a) * Rr ** 2)

    C = _phi(Re) - psi(Re)
    h = C - _phi(r) + psi(np.maximum(R, 1e-6))
    hmax = C - _phi(Rc) + psi(Rc)
    if hmax <= 0:
        raise ValueError("torus parameters give no bound torus (h_max <= 0)")
    K = (gam - 1) / gam * hmax                          # so that rho = 1 where h = hmax
    inside = h > 0
    rho_t = np.where(inside, (np.clip(h, 0, None) * (gam - 1) / (gam * K)) ** (1 / (gam - 1)), 0.0)
    p_t = K * rho_t ** gam
    rho_atm = c.rho_atm * (r / c.r_in) ** -1.5 * np.ones_like(th)
    p_atm = 1e-2 * rho_atm / r                          # cold: c_s^2 ~ 1e-2 v_ff^2
    torus = inside & (rho_t > rho_atm)
    rng = np.random.default_rng(c.seed)
    if c.perturbation_kind == "modes":
        noise = _mode_noise(rng, np.log(r / c.r_in) / np.log(c.r_out / c.r_in) * np.ones_like(th), th / math.pi * np.ones_like(r))
    else:
        noise = rng.uniform(-1, 1, rho_t.shape)
    rho = np.where(torus, rho_t * (1 + c.perturbation * noise), rho_atm)
    p = np.where(torus, p_t, p_atm)
    ell = lc * (np.maximum(R, 1e-6) / Rc) ** a
    vph = np.where(torus, ell / np.maximum(R, 1e-6), 0.0)
    zero = np.zeros_like(rho)
    return np.stack([rho, zero, zero, vph, p])


def bondi_pw(r: np.ndarray, *, cs_inf: float, gamma: float = 1.4, rho_inf: float = 1.0):
    """Transonic Bondi accretion in the Paczynski-Wiita potential (exact, by root finding).

    Bernoulli v^2/2 + c^2/(gamma-1) + Phi(r) = c_inf^2/(gamma-1) and r^2 rho v = const through the sonic point
    r_c, where v_c^2 = c_c^2 = r_c / (2 (r_c - 2)^2). Returns (rho, v_r < 0, p, mdot, r_c).
    """
    from scipy.optimize import brentq

    n = 1.0 / (gamma - 1)
    B = n * cs_inf ** 2

    def f(rc):
        cc2 = rc / (2 * (rc - 2) ** 2)
        return cc2 * (0.5 + n) - 1 / (rc - 2) - B

    grid = 2.0 + np.logspace(-4, 7, 4000)
    vals = np.array([f(x) for x in grid])
    flips = np.nonzero(np.sign(vals[:-1]) != np.sign(vals[1:]))[0]
    if not len(flips):
        raise ValueError("no sonic point for these parameters")
    k = flips[-1]                                       # outer (X-type) sonic point, the classical Bondi branch
    rc = brentq(f, grid[k], grid[k + 1])
    cc2 = rc / (2 * (rc - 2) ** 2)
    rho_c = rho_inf * (cc2 / cs_inf ** 2) ** n
    lam = rho_c * math.sqrt(cc2) * rc ** 2               # r^2 rho |v|
    rho_out, v_out = np.empty_like(r), np.empty_like(r)
    for i, ri in enumerate(r):
        def g(ln_rho, ri=ri):
            rho = math.exp(ln_rho)
            c2 = cs_inf ** 2 * (rho / rho_inf) ** (gamma - 1)
            v = lam / (rho * ri ** 2)
            return 0.5 * v * v + n * c2 - 1 / (ri - 2) - B
        # the density where v = c splits the two roots: outside r_c the flow is subsonic (denser root),
        # inside it is supersonic
        rho_s = (lam / (ri ** 2 * cs_inf) * rho_inf ** ((gamma - 1) / 2)) ** (2 / (gamma + 1))
        lo, hi = (math.log(rho_s), math.log(rho_s) + 30) if ri > rc else (math.log(rho_s) - 30, math.log(rho_s))
        ln_rho = math.log(rho_s) if g(math.log(rho_s)) >= 0 else brentq(g, lo, hi)
        rho_out[i] = math.exp(ln_rho)
        v_out[i] = -lam / (rho_out[i] * ri ** 2)
    p = rho_inf * cs_inf ** 2 / gamma * (rho_out / rho_inf) ** gamma
    return rho_out, v_out, p, 4 * math.pi * lam, rc
