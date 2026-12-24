"""Civil specimen 3-D heterogeneous scalar acoustic pressure-wave reference.

Conservative finite-volume pressure operator with harmonic face inverse density,
centered second-order time stepping and nonnegative volumetric sponge damping.
Finite virtual interior aperture, paired homogeneous-reference subtraction.
Scalar longitudinal-wave surrogate, no shear/mode conversion, actual solid
elastic boundaries, coupling wedge, calibrated transducer, cracks, detectability
certification or safety/security applications.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SCOPE = (
    "3-D scalar longitudinal acoustic pressure in a rectangular civil material coupon with a smooth "
    "ellipsoidal acoustic impedance inclusion, voxel-staircase material boundary, finite virtual interior "
    "disk aperture, tapered computational sponge. Pressure-wave derivative energy identity (J/s²), not "
    "elastic strain/physical acoustic energy. No shear waves, mode conversion, transducer coupling, "
    "crack mechanics, calibrated sensitivity or field acceptance."
)


@dataclass(frozen=True)
class Acoustic3DConfig:
    length_m: float = 0.048
    width_m: float = 0.032
    depth_m: float = 0.036
    nx: int = 40
    ny: int = 28
    nz: int = 32
    defect_x_fraction: float = 0.5
    defect_y_fraction: float = 0.5
    defect_z_fraction: float = 0.55
    defect_radius_m: float = 0.0038
    defect_aspect_y: float = 0.9
    defect_aspect_z: float = 0.7
    background_speed_m_s: float = 5100.0
    background_density_kg_m3: float = 7800.0
    inclusion_speed_ratio: float = 0.77
    inclusion_density_ratio: float = 0.45
    frequency_hz: float = 620000.0
    source_amplitude_pa: float = 1e5
    aperture_radius_m: float = 0.003
    aperture_depth_m: float = 0.002
    probe_depth_m: float = 0.008
    sponge_width_m: float = 0.006
    sponge_strength: float = 3.5
    duration_s: float = 21e-6
    cfl: float = 0.75
    blank_until_s: float = 5.0e-6
    speed_mismatch_fraction: float = 0.01

    def __post_init__(self):
        v = np.asarray(list(self.__dict__.values()), float)
        if (
            not np.isfinite(v).all()
            or min(v) < 0
            or any(type(n) is not int or not 16 <= n <= 96 for n in (self.nx, self.ny, self.nz))
        ):
            raise ValueError("invalid acoustic geometry/parameters")
        if not (
            min(
                self.length_m,
                self.width_m,
                self.depth_m,
                self.background_speed_m_s,
                self.background_density_kg_m3,
                self.frequency_hz,
                self.source_amplitude_pa,
                self.aperture_radius_m,
                self.aperture_depth_m,
                self.defect_radius_m,
            )
            > 0
            and all(
                0.25 < f < 0.75
                for f in (self.defect_x_fraction, self.defect_y_fraction, self.defect_z_fraction)
            )
            and 0 < self.defect_aspect_y <= 2
            and 0 < self.defect_aspect_z <= 2
            and 0 < self.inclusion_speed_ratio <= 1.2
            and 0 < self.inclusion_density_ratio <= 2
            and 0 < self.cfl < 1
            and 0 < self.blank_until_s < self.duration_s
            and 0 <= self.speed_mismatch_fraction <= 0.03
            and self.sponge_width_m + self.aperture_depth_m / 2 < self.probe_depth_m
            and self.probe_depth_m + self.aperture_depth_m / 2 < self.depth_m - self.sponge_width_m
            and 0 < self.sponge_width_m < min(self.length_m, self.width_m, self.depth_m) / 3
            and self.sponge_width_m + self.aperture_radius_m
            < 0.35 * min(self.length_m, self.width_m)
            and self.defect_center[2] - self.defect_radius_m * self.defect_aspect_z
            > self.probe_depth_m + self.aperture_depth_m
            and all(
                self.sponge_width_m + r < x < L - self.sponge_width_m - r
                for x, r, L in zip(
                    self.defect_center,
                    self.defect_radii,
                    (self.length_m, self.width_m, self.depth_m),
                    strict=True,
                )
            )
        ):
            raise ValueError("outside declared civilian coupon domain")

    @property
    def spacing(self):
        return np.array([self.length_m / self.nx, self.width_m / self.ny, self.depth_m / self.nz])

    @property
    def axes(self):
        return tuple(
            (np.arange(n) + 0.5) * d
            for n, d in zip((self.nx, self.ny, self.nz), self.spacing, strict=True)
        )

    @property
    def defect_center(self):
        return np.array(
            [
                self.length_m * self.defect_x_fraction,
                self.width_m * self.defect_y_fraction,
                self.depth_m * self.defect_z_fraction,
            ]
        )

    @property
    def defect_radii(self):
        return self.defect_radius_m * np.array([1.0, self.defect_aspect_y, self.defect_aspect_z])

    @property
    def probes(self):
        return np.array(
            [
                [self.length_m * x, self.width_m * y, self.probe_depth_m]
                for x, y in ((0.35, 0.5), (0.5, 0.35), (0.5, 0.5), (0.5, 0.65), (0.65, 0.5))
            ]
        )


def material(c, homogeneous=False, mismatch=False):
    xyz = np.meshgrid(*c.axes, indexing="ij", sparse=True)
    mask = (
        sum(
            ((a - b) / r) ** 2 for a, b, r in zip(xyz, c.defect_center, c.defect_radii, strict=True)
        )
        <= 1
    )
    if homogeneous or mismatch:
        mask = np.zeros_like(mask)
    rho = np.where(
        mask, c.background_density_kg_m3 * c.inclusion_density_ratio, c.background_density_kg_m3
    )
    speed = np.where(
        mask,
        c.background_speed_m_s * c.inclusion_speed_ratio,
        c.background_speed_m_s * (1 + c.speed_mismatch_fraction if mismatch else 1.0),
    )
    return rho, rho * speed**2, mask


def sponge(c):
    if c.sponge_strength == 0:
        return np.zeros((c.nx, c.ny, c.nz))
    result = 0.0
    for a, L in zip(
        np.meshgrid(*c.axes, indexing="ij", sparse=True),
        (c.length_m, c.width_m, c.depth_m),
        strict=True,
    ):
        d = np.minimum(a, L - a)
        result = result + np.maximum(0.0, 1 - d / c.sponge_width_m) ** 3
    return c.sponge_strength * c.background_speed_m_s / c.sponge_width_m * result


def aperture(c, point):
    """Finite disk with raised-cosine profile in transverse and thickness directions."""
    x, y, z = np.meshgrid(*c.axes, indexing="ij", sparse=True)
    radial = np.sqrt((x - point[0]) ** 2 + (y - point[1]) ** 2) / c.aperture_radius_m
    axial = 2 * abs(z - point[2]) / c.aperture_depth_m
    r = np.where(radial < 1, 0.5 * (1 + np.cos(np.pi * radial)), 0.0)
    h = np.where(axial < 1, 0.5 * (1 + np.cos(np.pi * axial)), 0.0)
    weights = r * h
    if weights.sum() <= 0:
        raise ValueError("aperture unresolved")
    return weights / weights.sum()


def timestep(c):
    ds = c.spacing
    # Certified spectral upper bound for variable K and rho, not merely local c.
    rho_min = c.background_density_kg_m3 * min(1.0, c.inclusion_density_ratio)
    K_max = (
        c.background_density_kg_m3
        * c.background_speed_m_s**2
        * max(
            (1 + c.speed_mismatch_fraction) ** 2,
            c.inclusion_density_ratio * c.inclusion_speed_ratio**2,
        )
    )
    dt = c.cfl / np.sqrt(K_max / rho_min * np.sum(1 / ds**2))
    n = int(np.ceil(c.duration_s / dt))
    return c.duration_s / n, n


def waveform(c, t):
    u = np.pi * c.frequency_hz * (t - 1.5 / c.frequency_hz)
    return (
        (2 * np.pi * c.frequency_hz) ** 2 * c.source_amplitude_pa * (1 - 2 * u * u) * np.exp(-u * u)
    )


def conductance(c, rho):
    V = float(np.prod(c.spacing))
    result = []
    for axis, d in enumerate(c.spacing):
        left = [slice(None)] * 3
        r = left.copy()
        left[axis] = slice(None, -1)
        r[axis] = slice(1, None)
        left = tuple(left)
        r = tuple(r)
        face = V / d / (d * 0.5 * (rho[left] + rho[r]))
        result.append((left, r, face))
    return result


def apply_operator(p, faces):
    """Positive stiffness (minus conservative discrete div/rho grad)."""
    out = np.zeros_like(p)
    for left, r, g in faces:
        flux = g * (p[left] - p[r])
        out[left] += flux
        out[r] -= flux
    return out


@dataclass(frozen=True)
class Shot3D:
    time_s: np.ndarray
    receiver_pa: np.ndarray
    mixed_wave_energy_j_s2: np.ndarray
    source_work_j_s2: np.ndarray
    dissipated_j_s2: np.ndarray
    snapshot_indices: np.ndarray
    pressure_snapshots_pa: np.ndarray
    source_pa_s2: np.ndarray

    def residual(self):
        denom = max(float(np.max(abs(self.source_work_j_s2))), 1e-30)
        return float(
            np.max(abs(self.mixed_wave_energy_j_s2 + self.dissipated_j_s2 - self.source_work_j_s2))
            / denom
        )


def solve_shot(c, source, receivers, *, homogeneous=False, mismatch=False, snapshot_stride=0):
    rho, K, mask = material(c, homogeneous, mismatch)
    ds = c.spacing
    V = float(np.prod(ds))
    M = V / K
    faces = conductance(c, rho)
    sigma = sponge(c)
    dt, n = timestep(c)
    t = np.arange(n + 1) * dt
    src = aperture(c, np.asarray(source))
    rec = np.stack([aperture(c, np.asarray(x)) for x in receivers])
    if np.any(mask & (src > 0)):
        raise ValueError("source aperture overlaps inclusion")
    volume = np.pi * c.aperture_radius_m**2 * c.aperture_depth_m
    spatial = M * src * (volume / V)
    source_rate = waveform(c, t[:-1])
    prev = np.zeros_like(M)
    p = prev.copy()
    ener = [0.0]
    work = [0.0]
    loss = [0.0]
    traces = [np.zeros(len(receivers))]
    snaps = []
    indices = []
    if snapshot_stride:
        snaps.append(p.copy())
        indices.append(0)
    for i in range(n):
        Lp = apply_operator(p, faces)
        f = spatial * source_rate[i]
        nextp = (2 * p - (1 - sigma * dt) * prev + dt * dt * (f - Lp) / M) / (1 + sigma * dt)
        mid = (nextp - prev) / (2 * dt)
        work.append(work[-1] + dt * float(np.sum(f * mid)))
        loss.append(loss[-1] + dt * float(np.sum(2 * sigma * M * mid**2)))
        derivative = (nextp - p) / dt
        E = 0.5 * float(np.sum(M * derivative**2) + np.sum(nextp * Lp))
        ener.append(E)
        traces.append(np.einsum("ijk,rijk->r", nextp, rec))
        prev, p = p, nextp
        if snapshot_stride and ((i + 1) % snapshot_stride == 0 or i + 1 == n):
            snaps.append(p.copy())
            indices.append(i + 1)
    result = Shot3D(
        t,
        np.asarray(traces),
        np.asarray(ener),
        np.asarray(work),
        np.asarray(loss),
        np.asarray(indices, int),
        np.asarray(snaps),
        source_rate,
    )
    if (
        not np.isfinite(result.receiver_pa).all()
        or result.residual() > 2e-9
        or np.min(result.mixed_wave_energy_j_s2)
        < -1e-10 * max(abs(result.source_work_j_s2).max(), 1e-30)
    ):
        raise ValueError("native discrete wave energy admission failed")
    return result


def echo_features(c, t, defect, reference):
    signal = defect - reference
    mask = t >= c.blank_until_s
    trace = signal[:, mask]
    time = t[mask]
    i = np.argmax(abs(trace), axis=1)
    return np.column_stack(
        [abs(trace[np.arange(len(trace)), i]), time[i], np.sqrt(np.mean(trace**2, axis=1))]
    )


def analytic_axis_mode(c, mode=3):
    """Manufactured homogeneous Neumann eigenmode, discrete dispersion vs continuum."""
    rho, K, _ = material(c, homogeneous=True)
    ds = c.spacing
    V = float(np.prod(ds))
    M = V / K
    faces = conductance(c, rho)
    dt, _ = timestep(c)
    k = mode * np.pi / c.length_m
    p = np.broadcast_to(np.cos(k * c.axes[0])[:, None, None], M.shape).copy()
    omega = c.background_speed_m_s * k
    w = 2 / dt * np.arcsin(c.background_speed_m_s * dt / ds[0] * np.sin(k * ds[0] / 2))
    discrete = 4 * c.background_speed_m_s**2 / ds[0] ** 2 * np.sin(k * ds[0] / 2) ** 2
    residual = float(
        np.linalg.norm(apply_operator(p, faces) / M - discrete * p) / np.linalg.norm(discrete * p)
    )
    prev = p * np.cos(w * dt)
    initial = p.copy()
    for _ in range(30):
        nextp = 2 * p - prev - dt * dt * apply_operator(p, faces) / M
        prev, p = p, nextp
    error = float(np.linalg.norm(p - initial * np.cos(30 * w * dt)) / np.linalg.norm(initial))
    return {
        "eigenmode_residual": residual,
        "time_recurrence_error": error,
        "analytic_angular_frequency": omega,
        "discrete_angular_frequency": float(w),
        "relative_dispersion": float(abs(w - omega) / omega),
    }


def homogeneous_benchmarks(c):
    """Known two-receiver geometric travel difference and absorber comparison.

    Time pick uses the same nominal first-arrival window for each receiver;
    reports actual pick error, not idealized exact source time. Late interior
    monostatic RMS with sponge / rigid boundary is a numerical reflection proxy,
    not a calibrated plane-wave reflection coefficient.
    """
    from dataclasses import replace

    p = c.probes[len(c.probes) // 2]
    near = p.copy()
    near[2] += 0.008
    far = p.copy()
    far[2] += 0.015
    if far[2] + c.aperture_depth_m / 2 >= c.depth_m - c.sponge_width_m:
        raise ValueError("benchmark receivers outside clear interior")
    r = solve_shot(c, p, [p, near, far], homogeneous=True)
    rigid = solve_shot(replace(c, sponge_strength=0.0), p, [p, near, far], homogeneous=True)
    t = r.time_s
    tr = r.receiver_pa
    arr = []
    for dist, v in zip((0.008, 0.015), tr[:, 1:].T, strict=True):
        expected = 1.5 / c.frequency_hz + dist / c.background_speed_m_s
        ix = np.flatnonzero(abs(t - expected) < 1.2 / c.frequency_hz)
        arr.append(float(t[ix[np.argmax(abs(v[ix]))]]))
    lag = arr[1] - arr[0]
    expected = 0.007 / c.background_speed_m_s
    late = t > 14e-6
    if not np.any(late):
        raise ValueError("benchmark needs late observation window")
    ratio = float(
        np.sqrt(np.mean(tr[late, 0] ** 2) / max(np.mean(rigid.receiver_pa[late, 0] ** 2), 1e-30))
    )
    dt = t[1]
    k = 2 * np.pi * c.frequency_hz / c.background_speed_m_s
    w = (
        2
        / dt
        * np.arcsin(c.background_speed_m_s * dt / c.spacing[2] * np.sin(k * c.spacing[2] / 2))
    )
    evidence = {
        "near_pick_s": arr[0],
        "far_pick_s": arr[1],
        "measured_differential_tof_s": lag,
        "geometric_tof_s": expected,
        "relative_tof_error": abs(lag - expected) / expected,
        "late_rms_sponge_to_rigid": ratio,
        "operating_axis_dispersion": float(
            abs(w - 2 * np.pi * c.frequency_hz) / (2 * np.pi * c.frequency_hz)
        ),
        "sponge_dissipation_fraction": float(
            r.dissipated_j_s2[-1] / max(r.source_work_j_s2[-1], 1e-30)
        ),
        "sponge_energy_residual": r.residual(),
        "rigid_energy_residual": rigid.residual(),
        **analytic_axis_mode(c),
    }
    return evidence, r, rigid
