"""Civil layered 2D compressible illustrative binary compositional transport.

Conservative total component moles, local pressure-volume closure from a
monotone illustrative two-phase K/volume law, phase-volume Darcy flux, sensible
thermal inventory including solid heat capacity. No calibrated EOS, miscibility,
phase enthalpy or pressure work, gravity, capillary trapping, water, actual
field prediction or reserve/recovery qualification. Not an OPM backend.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SCOPE = (
    "Heterogeneous layered 2D pressure-driven binary CO2/pseudo-oil FV, local pressure-volume "
    "inversion with illustrative pressure/temperature K values and unequal compressible phase "
    "molar volumes; component-mole and sensible fluid/rock energy conservation. No calibrated "
    "EOS, real-phase solubility/miscibility, water, capillarity, gravity, diffusion, latent heat, "
    "pressure work, geomechanics, trapping, storage/reserves or field recovery prediction. Not OPM."
)


@dataclass(frozen=True)
class LayeredCompositionalConfig:
    length_m: float = 24.0
    width_m: float = 12.0
    thickness_m: float = 3.0
    nx: int = 16
    ny: int = 8
    porosity: float = 0.22
    permeability_m2: float = 3e-14
    layer_contrast: float = 2.5
    transverse_ratio: float = 0.35
    heterogeneity: float = 0.15
    inlet_pressure_pa: float = 12.5e6
    outlet_pressure_pa: float = 8.5e6
    initial_temperature_k: float = 340.0
    injection_temperature_k: float = 320.0
    rock_bath_k: float = 340.0
    initial_co2_mole_fraction: float = 0.04
    injection_co2_mole_fraction: float = 0.85
    reference_pressure_pa: float = 10e6
    reference_temperature_k: float = 340.0
    reference_k_co2: float = 3.2
    reference_k_oil: float = 0.15
    liquid_volume_m3_mol: float = 1.0e-4
    vapor_volume_m3_mol: float = 1.9e-4
    liquid_compressibility_pa_inv: float = 6e-8
    vapor_compressibility_pa_inv: float = 1.1e-7
    liquid_expansivity_k_inv: float = 0.001
    vapor_expansivity_k_inv: float = 0.002
    liquid_viscosity_pa_s: float = 0.0035
    vapor_viscosity_pa_s: float = 0.0006
    fluid_molar_cp_j_molk: float = 110.0
    rock_bulk_heat_capacity_j_m3k: float = 1.8e6
    rock_exchange_w_m3k: float = 0.025
    heat_reference_k: float = 280.0
    duration_s: float = 600000.0
    max_step_s: float = 3000.0
    cfl: float = 0.45
    switch_fraction: float = 0.55
    late_inlet_pressure_factor: float = 1.05
    late_injection_co2_fraction: float = 0.7

    def __post_init__(self):
        a = np.asarray(list(self.__dict__.values()), float)
        if (
            not np.isfinite(a).all()
            or np.min(a) <= 0
            or any(type(n) is not int for n in (self.nx, self.ny))
        ):
            raise ValueError("positive finite parameters and integer grid required")
        if not (
            8 <= self.nx <= 64
            and 4 <= self.ny <= 32
            and self.ny % 2 == 0
            and 0 < self.porosity < 0.5
            and 1 <= self.layer_contrast <= 6
            and 0 < self.transverse_ratio <= 1
            and self.heterogeneity < 0.45
            and 5e6 <= self.outlet_pressure_pa < self.inlet_pressure_pa <= 16e6
            and self.inlet_pressure_pa
            <= self.inlet_pressure_pa * self.late_inlet_pressure_factor
            <= 16e6
            and 0.05 <= self.switch_fraction <= 0.95
            and 0 < self.cfl < 0.8
            and 0
            < self.initial_co2_mole_fraction
            < min(self.injection_co2_mole_fraction, self.late_injection_co2_fraction)
            < 1
            and max(self.injection_co2_mole_fraction, self.late_injection_co2_fraction) <= 1
            and 290
            <= min(self.initial_temperature_k, self.injection_temperature_k, self.rock_bath_k)
            <= max(self.initial_temperature_k, self.injection_temperature_k, self.rock_bath_k)
            <= 380
            and self.heat_reference_k
            < min(self.initial_temperature_k, self.injection_temperature_k, self.rock_bath_k)
            and self.reference_k_co2 > 1 > self.reference_k_oil > 0
            and self.vapor_volume_m3_mol > self.liquid_volume_m3_mol
            and self.vapor_compressibility_pa_inv >= self.liquid_compressibility_pa_inv
        ):
            raise ValueError("outside declared bounded two-phase illustrative reservoir domain")
        # Fail closed if phase order/K regime would reverse anywhere in the admitted p/T box.
        for p in (4e6, 19e6):
            for T in (290.0, 380.0):
                k1, k2 = self.k_values(p, T)
                vl, vv = self.volumes(p, T)
                if not (k1 > 1 > k2 > 0 and vv > vl > 0):
                    raise ValueError("unsupported K-value/phase volume regime")

    @property
    def dx(self):
        return self.length_m / self.nx

    @property
    def dy(self):
        return self.width_m / self.ny

    @property
    def volume(self):
        return self.dx * self.dy * self.thickness_m

    @property
    def axes(self):
        return ((np.arange(self.nx) + 0.5) * self.dx, (np.arange(self.ny) + 0.5) * self.dy)

    def rock(self):
        x, y = self.axes
        xx = x[:, None] / self.length_m
        yy = y[None, :] / self.width_m
        layer = np.where(yy < 0.5, 1.0, self.layer_contrast)
        perm = (
            self.permeability_m2
            * layer
            * (1 + self.heterogeneity * np.sin(2 * np.pi * xx) * np.cos(2 * np.pi * yy))
        )
        phi = self.porosity * np.broadcast_to(np.where(yy < 0.5, 0.94, 1.06), (self.nx, self.ny))
        return perm, phi

    def k_values(self, p, T):
        return (
            self.reference_k_co2
            * self.reference_pressure_pa
            / p
            * np.exp(0.003 * (T - self.reference_temperature_k)),
            self.reference_k_oil
            * self.reference_pressure_pa
            / p
            * np.exp(0.0015 * (T - self.reference_temperature_k)),
        )

    def volumes(self, p, T):
        return (
            self.liquid_volume_m3_mol
            * np.exp(
                -self.liquid_compressibility_pa_inv * (p - self.reference_pressure_pa)
                + self.liquid_expansivity_k_inv * (T - self.reference_temperature_k)
            ),
            self.vapor_volume_m3_mol
            * np.exp(
                -self.vapor_compressibility_pa_inv * (p - self.reference_pressure_pa)
                + self.vapor_expansivity_k_inv * (T - self.reference_temperature_k)
            ),
        )

    def control(self, t):
        if t < self.duration_s * self.switch_fraction - 1e-8:
            return self.inlet_pressure_pa, self.injection_co2_mole_fraction
        return (
            self.inlet_pressure_pa * self.late_inlet_pressure_factor,
            self.late_injection_co2_fraction,
        )


def phase(c, z, p, T):
    k1, k2 = c.k_values(p, T)
    a = k1 - 1
    b = k2 - 1
    f0 = z * a + (1 - z) * b
    f1 = z * a / k1 + (1 - z) * b / k2
    beta = np.where(f0 <= 0, 0.0, np.where(f1 >= 0, 1.0, -f0 / (a * b)))
    x = z / (1 + beta * a)
    y = k1 * x
    x = np.where(beta >= 1, (z / k1) / (z / k1 + (1 - z) / k2), x)
    y = np.where(beta <= 0, k1 * z / (k1 * z + k2 * (1 - z)), y)
    y = np.where(beta >= 1, z, y)
    vl, vv = c.volumes(p, T)
    vm = (1 - beta) * vl + beta * vv
    sg = beta * vv / vm
    return beta, x, y, vl, vv, sg, vm


def volume_pressure(c, moles, z, T, pore, guess):
    """Safeguarded Newton local pore-volume inversion (monotone bounded model)."""
    lo = np.full_like(z, 4e6)
    hi = np.full_like(z, 19e6)
    if np.any(moles * phase(c, z, lo, T)[-1] < pore) or np.any(
        moles * phase(c, z, hi, T)[-1] > pore
    ):
        raise ValueError("local pore volume outside supported pressure/phase domain")
    p = np.minimum(hi, np.maximum(lo, np.asarray(guess).copy()))
    for _ in range(40):
        vm = phase(c, z, p, T)[-1]
        res = moles * vm - pore
        if np.max(abs(res) / pore) < 2e-11:
            return p
        lo = np.where(res > 0, p, lo)
        hi = np.where(res <= 0, p, hi)
        derivative = moles * (phase(c, z, p + 200.0, T)[-1] - phase(c, z, p - 200.0, T)[-1]) / 400.0
        if np.any(derivative >= 0) or not np.isfinite(derivative).all():
            raise ValueError("unsupported nonmonotone phase volume law")
        candidate = p - res / derivative
        # Keep already converged cells unchanged; otherwise a bracket midpoint is safe.
        p = np.where(
            abs(res) / pore < 2e-11,
            p,
            np.where((candidate > lo) & (candidate < hi), candidate, 0.5 * (lo + hi)),
        )
    raise ValueError("pressure volume inversion did not converge")


def fluxes(c, p, T, z, permeability, pressure_in, z_in):
    """Signed phase-volume Darcy flux and phase-component molar flux per face."""
    b, x, y, vl, vv, sg, _ = phase(c, z, p, T)
    ml = (1 - sg) ** 2 / c.liquid_viscosity_pa_s
    mv = sg**2 / c.vapor_viscosity_pa_s
    shape = p.shape
    qx = np.zeros((2, shape[0] + 1, shape[1]))
    qy = np.zeros((2, shape[0], shape[1] + 1))
    fx = np.zeros_like(qx)
    fy = np.zeros_like(qy)  # total and CO2 moles/s
    hx = np.zeros(qx.shape[1:])
    hy = np.zeros(qy.shape[1:])
    transsum = np.zeros(shape)

    def calc(dp, trans, upvals):
        liq_mobility, v, x0, y0, vl0, vv0, T0 = upvals
        ql = trans * dp * liq_mobility
        qv = trans * dp * v
        nl = ql / vl0
        nv = qv / vv0
        nt = nl + nv
        na = nl * x0 + nv * y0
        H = nt * c.fluid_molar_cp_j_molk * (T0 - c.heat_reference_k)
        return [ql, qv], [nt, na], H, trans * (liq_mobility + v)

    for axis, q, f, h in ((0, qx, fx, hx), (1, qy, fy, hy)):
        left = [slice(None)] * 2
        right = left.copy()
        left[axis] = slice(None, -1)
        right[axis] = slice(1, None)
        left = tuple(left)
        right = tuple(right)
        target = [slice(None)] * 2
        target[axis] = slice(1, -1)
        target = tuple(target)
        area = (c.dy if axis == 0 else c.dx) * c.thickness_m
        d = c.dx if axis == 0 else c.dy
        k = permeability * (1.0 if axis == 0 else c.transverse_ratio)
        trans = area / d * (2 * k[left] * k[right] / (k[left] + k[right]))
        dp = p[left] - p[right]
        select = dp >= 0
        up = [np.where(select, a[left], a[right]) for a in (ml, mv, x, y, vl, vv, T)]
        qq, ff, hh, tt = calc(dp, trans, up)
        q[(slice(None), *target)] = qq
        f[(slice(None), *target)] = ff
        h[target] = hh
        transsum[left] += tt
        transsum[right] += tt
    # Fixed pressure injection/production; reject reverse flow at open boundaries,
    # because no independent external producer-return composition is defined.
    pin = pressure_in
    pout = c.outlet_pressure_pa
    dp_in = pin - p[0]
    dp_out = p[-1] - pout
    if np.any(dp_in < -1e-7) or np.any(dp_out < -1e-7):
        raise ValueError("unsupported boundary reverse flow")
    bb, xx, yy, vl0, vv0, ss, _ = phase(c, z_in, pin, c.injection_temperature_k)
    trans = 2 * permeability[0] * c.dy * c.thickness_m / c.dx
    qq, ff, hh, tt = calc(
        dp_in,
        trans,
        (
            (1 - ss) ** 2 / c.liquid_viscosity_pa_s,
            ss**2 / c.vapor_viscosity_pa_s,
            xx,
            yy,
            vl0,
            vv0,
            c.injection_temperature_k,
        ),
    )
    qx[:, 0] = qq
    fx[:, 0] = ff
    hx[0] = hh
    transsum[0] += tt
    trans = 2 * permeability[-1] * c.dy * c.thickness_m / c.dx
    qq, ff, hh, tt = calc(dp_out, trans, (ml[-1], mv[-1], x[-1], y[-1], vl[-1], vv[-1], T[-1]))
    qx[:, -1] = qq
    fx[:, -1] = ff
    hx[-1] = hh
    transsum[-1] += tt
    return qx, qy, fx, fy, hx, hy, transsum


def divergence(fx, fy):
    return fx[..., :-1, :] - fx[..., 1:, :] + fy[..., :, :-1] - fy[..., :, 1:]


@dataclass(frozen=True)
class LayeredCompositionalResult:
    time_s: np.ndarray
    pressure_pa: np.ndarray
    temperature_k: np.ndarray
    total_moles: np.ndarray
    co2_moles: np.ndarray
    sensible_j: np.ndarray
    vapor_mole_fraction: np.ndarray
    vapor_volume_fraction: np.ndarray
    liquid_co2: np.ndarray
    vapor_co2: np.ndarray
    phase_volume_m3: np.ndarray
    phase_flux_x_m3_s: np.ndarray
    phase_flux_y_m3_s: np.ndarray
    component_flux_x_mol_s: np.ndarray
    component_flux_y_mol_s: np.ndarray
    sensible_flux_x_w: np.ndarray
    sensible_flux_y_w: np.ndarray
    rock_heat_w: np.ndarray
    control_pressure_pa: np.ndarray
    control_co2_fraction: np.ndarray

    def diagnostics(self, c):
        _, phi = c.rock()
        pore = phi * c.volume
        total = self.total_moles.sum((1, 2))
        co2 = self.co2_moles.sum((1, 2))
        oil = total - co2
        dt = np.diff(self.time_s)
        fx = self.component_flux_x_mol_s
        flux_in = fx[:, :, 0, :].sum(-1)
        flux_out = fx[:, :, -1, :].sum(-1)
        intin = np.cumsum(dt[:, None] * flux_in, axis=0)
        intout = np.cumsum(dt[:, None] * flux_out, axis=0)
        inv = self.sensible_j.sum((1, 2))
        ein = dt * self.sensible_flux_x_w[:, 0, :].sum(-1)
        eout = dt * self.sensible_flux_x_w[:, -1, :].sum(-1)
        erock = dt * self.rock_heat_w.sum((1, 2))
        den = max(float(total[0]), 1.0)
        v = self.phase_volume_m3.sum(1)
        return {
            "total_residual": float(
                np.max(abs(total[1:] - total[0] - intin[:, 0] + intout[:, 0])) / den
            ),
            "co2_residual": float(np.max(abs(co2[1:] - co2[0] - intin[:, 1] + intout[:, 1])) / den),
            "oil_residual": float(
                np.max(
                    abs(
                        oil[1:]
                        - oil[0]
                        - (intin[:, 0] - intin[:, 1])
                        + (intout[:, 0] - intout[:, 1])
                    )
                )
                / den
            ),
            "sensible_energy_residual": float(
                np.max(abs(inv[1:] - inv[0] - np.cumsum(ein - eout + erock)))
                / max(abs(inv[0]), 1.0)
            ),
            "pore_volume_residual": float(np.max(abs(v - pore) / pore)),
            "max_phase_component_residual": float(
                np.max(
                    abs(
                        (1 - self.vapor_mole_fraction) * self.liquid_co2
                        + self.vapor_mole_fraction * self.vapor_co2
                        - self.co2_moles / self.total_moles
                    )
                )
            ),
            "injected_co2_mol": float(intin[-1, 1]),
            "produced_co2_mol": float(intout[-1, 1]),
            "produced_oil_mol": float(intout[-1, 0] - intout[-1, 1]),
            "injected_pore_volume_ratio": float(
                np.sum(dt * self.phase_flux_x_m3_s[:, :, 0, :].sum((1, 2))) / pore.sum()
            ),
            "peak_vapor_volume_fraction": float(self.vapor_volume_fraction.max()),
            "peak_vapor_mole_fraction": float(self.vapor_mole_fraction.max()),
            "max_pressure_pa": float(self.pressure_pa.max()),
            "min_temperature_k": float(self.temperature_k.min()),
        }


def solve_layered(c):
    perm, phi = c.rock()
    pore = phi * c.volume
    p = np.broadcast_to(
        np.linspace(
            c.inlet_pressure_pa - 0.5 * (c.inlet_pressure_pa - c.outlet_pressure_pa) / c.nx,
            c.outlet_pressure_pa + 0.5 * (c.inlet_pressure_pa - c.outlet_pressure_pa) / c.nx,
            c.nx,
        )[:, None],
        pore.shape,
    ).copy()
    T = np.full_like(p, c.initial_temperature_k)
    z = np.full_like(p, c.initial_co2_mole_fraction)
    n = pore / phase(c, z, p, T)[-1]
    a = n * z
    C = c.rock_bulk_heat_capacity_j_m3k * c.volume
    U = (C + c.fluid_molar_cp_j_molk * n) * (T - c.heat_reference_k)
    time = [0.0]
    states = []
    fluxhist = []
    controls = []

    def append():
        b, x, y, vl, vv, sg, vm = phase(c, a / n, p, T)
        states.append(
            (
                p.copy(),
                T.copy(),
                n.copy(),
                a.copy(),
                U.copy(),
                b.copy(),
                sg.copy(),
                x.copy(),
                y.copy(),
                np.stack([n * (1 - b) * vl, n * b * vv]),
            )
        )

    append()
    for _step in range(30000):
        current = time[-1]
        if current >= c.duration_s - 1e-8:
            break
        pin, zin = c.control(current)
        qx, qy, fx, fy, hx, hy, trans = fluxes(c, p, T, a / n, perm, pin, zin)
        rock = c.rock_exchange_w_m3k * c.volume * (c.rock_bath_k - T)
        # Local pressure-volume stiffness and outward molar rate guard.
        derivative = (
            -n * (phase(c, a / n, p + 200.0, T)[-1] - phase(c, a / n, p - 200.0, T)[-1]) / 400.0
        )
        outgoing = (
            np.maximum(fx[0, 1:], 0.0)
            + np.maximum(-fx[0, :-1], 0.0)
            + np.maximum(fy[0, :, 1:], 0.0)
            + np.maximum(-fy[0, :, :-1], 0.0)
        )
        dt = min(
            c.max_step_s,
            c.cfl * float(np.min(derivative / np.maximum(trans, 1e-30))),
            c.cfl * float(np.min(n / np.maximum(outgoing, 1e-30))),
            c.duration_s - current,
        )
        event = c.duration_s * c.switch_fraction
        if current < event - 1e-8:
            dt = min(dt, event - current)
        if not np.isfinite(dt) or dt <= 1e-8:
            raise ValueError("unsupported pressure transport step")
        dn, da = divergence(fx, fy)
        dU = divergence(hx, hy) + rock
        for _ in range(18):
            nn = n + dt * dn
            aa = a + dt * da
            UU = U + dt * dU
            TT = c.heat_reference_k + UU / (C + c.fluid_molar_cp_j_molk * nn)
            if (
                np.all(nn > 0)
                and np.min(aa) >= 0
                and np.all(aa <= nn)
                and TT.min() >= 290
                and TT.max() <= 380
            ):
                try:
                    pp = volume_pressure(c, nn, aa / nn, TT, pore, p)
                    # Pressure-control reversal at event is handled by physically
                    # defining the next injection pressure before next flux.
                    next_pin, _ = c.control(current + dt)
                    if np.all(pp[0] <= next_pin + 1e-7) and np.all(
                        pp[-1] >= c.outlet_pressure_pa - 1e-7
                    ):
                        break
                except ValueError:
                    pass
            dt *= 0.5
        else:
            raise ValueError("explicit compositional step rejected")
        n, a, U, T, p = nn, aa, UU, TT, pp
        fluxhist.append((qx, qy, fx, fy, hx, hy, rock))
        controls.append((pin, zin))
        time.append(current + dt)
        append()
    else:
        raise ValueError("native bounded explicit time budget exceeded")
    fields = [np.stack(v) for v in zip(*states, strict=True)]
    flux = [np.stack(v) for v in zip(*fluxhist, strict=True)]
    cont = np.asarray(controls)
    r = LayeredCompositionalResult(np.asarray(time), *fields, *flux, cont[:, 0], cont[:, 1])
    d = r.diagnostics(c)
    if (
        max(
            d[k]
            for k in (
                "total_residual",
                "co2_residual",
                "oil_residual",
                "sensible_energy_residual",
                "pore_volume_residual",
                "max_phase_component_residual",
            )
        )
        > 1e-8
    ):
        raise ValueError("native component/thermal/volume closure failed")
    return r
