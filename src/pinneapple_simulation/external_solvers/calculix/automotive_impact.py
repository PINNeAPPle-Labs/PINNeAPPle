"""Explicit, low-speed elastic component impact for civilian automotive safety studies.

A guided homogeneous coupon approaches a fixed barrier under its initial velocity.
The native CalculiX solver advances structural dynamics and penalty contact; no
quasistatic displacement substitution, no simplified crash force law. This is a
controlled elastic impact/rebound benchmark, NOT a full vehicle crash or a
validated irreversible crush/occupant-injury model.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from pinneapple_data.cae.ccx import read_totals

from .contact import deck as D
from .contact.mesh import Grid, axis
from .native import NativeCase, NativeResult, run_native_case


@dataclass(frozen=True)
class GuidedImpact:
    """SI parameters for a guided automotive component material coupon.

    Synthetic elastic properties are deliberately configurable; Poisson's ratio
    is zero and transverse motion is constrained to enable a 1D wave/impulse
    reference. It is not a fitted manufacturing material card. Use other native
    decks through NativeCase, rather than extrapolating this test to full crash.
    """

    length: float = 0.1
    width: float = 0.02
    depth: float = 0.02
    density: float = 1000.0
    young_modulus: float = 1e8
    speed: float = 2.0
    gap: float = 0.0002
    nx: int = 20
    ny: int = 1
    nz: int = 1
    contact_penalty_scale: float = 1.0
    max_time_increment: float = 1e-6
    end_time: float = 0.001
    output_every: int = 10

    def __post_init__(self) -> None:
        vals = (
            self.length,
            self.width,
            self.depth,
            self.density,
            self.young_modulus,
            self.speed,
            self.gap,
            self.contact_penalty_scale,
            self.max_time_increment,
            self.end_time,
        )
        if any(not math.isfinite(x) or x <= 0 for x in vals):
            raise ValueError("positive finite physical and time parameters required")
        if any(
            not isinstance(x, int) or isinstance(x, bool) or x < 1
            for x in (self.nx, self.ny, self.nz, self.output_every)
        ):
            raise ValueError("positive integral mesh divisions and output frequency required")
        if self.nx * self.ny * self.nz > 2000:
            raise ValueError("guided coupon mesh exceeds bounded demonstration size")
        # This is an intentionally controlled low-speed axial benchmark. The
        # bounds guard use outside the tested small-strain elastic regime.
        if self.speed > 5.0 or self.speed / self.wave_speed > 0.04:
            raise ValueError("this elastic verification is limited to guided low-speed impact")
        if self.gap >= 0.2 * self.length or not 0.1 <= self.contact_penalty_scale <= 5:
            raise ValueError("gap or penalty scale outside guided benchmark scope")
        if (
            self.max_time_increment
            > 0.1
            * min(self.length / self.nx, self.width / self.ny, self.depth / self.nz)
            / self.wave_speed
        ):
            raise ValueError("time increment too large for the conservative wave-speed guard")
        if (
            self.end_time <= self.gap / self.speed
            or self.end_time / self.max_time_increment > 20000
        ):
            raise ValueError(
                "time window must reach contact and remain within bounded dynamics run"
            )
        if self.end_time / (self.max_time_increment * self.output_every) < 10:
            raise ValueError("at least ten output intervals are required")

    @property
    def mass(self) -> float:
        return self.length * self.width * self.depth * self.density

    @property
    def wave_speed(self) -> float:
        return math.sqrt(self.young_modulus / self.density)

    @property
    def reference_force(self) -> float:
        return self.width * self.depth * self.density * self.wave_speed * self.speed

    @property
    def initial_kinetic_energy(self) -> float:
        return 0.5 * self.mass * self.speed**2


@dataclass(frozen=True)
class BuiltImpact:
    case: NativeCase
    coupon: Grid
    barrier: Grid


def build_guided_impact(config: GuidedImpact) -> BuiltImpact:
    """Build a native dynamic/contact .inp with coordinates selected geometrically."""
    p = config
    bar = Grid(axis(0, p.length, p.nx), axis(0, p.width, p.ny), axis(0, p.depth, p.nz))
    wall_x = p.length + p.gap
    thickness = min(p.length / p.nx, p.width, p.depth)
    wall = Grid(
        axis(wall_x, wall_x + thickness, 1),
        axis(-p.width / 2, 1.5 * p.width, 2),
        axis(-p.depth / 2, 1.5 * p.depth, 2),
        first_node=bar.next_node,
        first_elem=bar.next_elem,
    )
    d = D.Deck("guided elastic automotive safety component impact", units="SI")
    D.geometry(d, [("COUPON", bar), ("BARRIER", wall)])
    D.material(d, "ELASTIC", p.young_modulus, 0.0)
    d.block("*DENSITY", f"{p.density:.12g}")
    D.section(d, "COUPON", "ELASTIC")
    D.section(d, "BARRIER", "ELASTIC")
    D.node_set(d, "MOVING", bar.node_ids)
    D.node_set(d, "WALLFIX", wall.node_ids)
    D.surface(d, "MASTER", wall.faces("x", wall_x, side=+1))
    D.surface(d, "SLAVE", bar.faces("x", p.length, side=-1))
    d.block("*SURFACE INTERACTION, NAME=CONTACTLAW")
    penalty = p.contact_penalty_scale * p.young_modulus / (p.length / p.nx)
    d.block("*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR", f"{penalty:.12g}")
    D.contact_pair(d, "CONTACT", "SLAVE", "MASTER", "CONTACTLAW", kind="SURFACE TO SURFACE")
    d.block("*BOUNDARY", "WALLFIX, 1, 3, 0", "MOVING, 2, 3, 0")
    d.block("*INITIAL CONDITIONS, TYPE=VELOCITY", f"MOVING, 1, {p.speed:.12g}")
    max_inc = min(24000, int(math.ceil(p.end_time / p.max_time_increment)) + 1000)
    # Adaptive explicit time integration with a tiny minimum increment, not
    # requested mass scaling; no imposed coupon translation or step load.
    d.block(
        f"*STEP, NLGEOM, INC={max_inc}",
        "*DYNAMIC, EXPLICIT=2, ALPHA=-0.05",
        f"{p.max_time_increment:.12g}, {p.end_time:.12g}, {p.max_time_increment * 1e-6:.12g}, {p.max_time_increment:.12g}",
    )
    freq = p.output_every
    d.block(f"*NODE FILE, FREQUENCY={freq}", "U, V, RF")
    d.block(f"*EL FILE, FREQUENCY={freq}", "S")
    d.block(f"*EL PRINT, ELSET=COUPON, TOTALS=ONLY, FREQUENCY={freq}", "ELKE, ELSE")
    d.block(f"*NODE PRINT, NSET=WALLFIX, TOTALS=ONLY, FREQUENCY={freq}", "RF")
    d.block(f"*CONTACT FILE, FREQUENCY={freq}", "CDISP, CSTRESS")
    d.block("*END STEP")
    # The shared Deck helper has a typographic dash in its generated comment;
    # this API requires native ASCII and retains all actual keyword cards.
    case = NativeCase(
        d.text().replace("—", "-"),
        "SI",
        required_fields=("DISP", "VELO", "STRESS", "FORC", "CONTACT"),
    )
    return BuiltImpact(case, bar, wall)


@dataclass(frozen=True)
class ImpactEnergy:
    time: np.ndarray
    initial: np.ndarray
    kinetic: np.ndarray
    internal: np.ndarray
    contact: np.ndarray
    friction: np.ndarray
    work: np.ndarray
    total: np.ndarray


def read_impact_energy(log: str) -> ImpactEnergy:
    """Read native dynamic balance blocks, reject malformed/missing/infinite values."""
    keys = {
        "initial": "initial energy (at start of step)",
        "kinetic": "kinetic energy",
        "internal": "internal energy",
        "contact": "elastic contact energy",
        "friction": "energy lost due to friction",
        "work": "netto work",
        "total": "total energy",
    }
    rows = []
    parts = re.split(r"(?m)^\s*actual total time\s*=\s*(\S+)\s*$", log)
    for i in range(1, len(parts), 2):
        t, block = float(parts[i]), parts[i + 1]
        row = [t]
        for label in keys.values():
            m = re.findall(rf"(?m)^\s*{re.escape(label)}\s*=\s*(\S+)\s*$", block)
            if len(m) != 1:
                raise ValueError(f"missing/ambiguous native energy value {label}")
            row.append(float(m[0]))
        rows.append(row)
    arr = np.asarray(rows, float)
    if (
        arr.ndim != 2
        or len(arr) < 2
        or not np.isfinite(arr).all()
        or np.any(np.diff(arr[:, 0]) <= 0)
    ):
        raise ValueError("incomplete, nonfinite or nonmonotone native dynamic energy history")
    return ImpactEnergy(*(arr[:, i] for i in range(arr.shape[1])))


@dataclass(frozen=True)
class GuidedImpactResult:
    native: NativeResult
    energy: ImpactEnergy
    time: np.ndarray
    wall_force: np.ndarray
    coupon_velocity: np.ndarray
    max_penetration: np.ndarray
    compression: np.ndarray
    metrics: dict


def _aligned_frames(native: NativeResult, name: str, time: np.ndarray) -> np.ndarray:
    frames = [f for f in native.frd.fields if f.name == name]
    when = np.array([f.abscissa for f in frames])
    # Native ASCII FRD abscissae typically have six significant digits,
    # while the native energy/DAT history has seven. Match strictly ordered
    # one-to-one frames within the relative rounding envelope (half a last
    # significant digit), not an artificially tighter floating-point test.
    if (
        when.shape != time.shape
        or np.any(np.diff(when) <= 0)
        or not np.allclose(when, time, rtol=6e-6, atol=1e-12)
    ):
        raise ValueError(f"native output times do not align: {name}")
    return np.stack([f.aligned(native.frd.node_ids) for f in frames])


def run_guided_impact(
    config: GuidedImpact, workdir: str | Path, *, threads: int = 1, timeout: float = 120.0
) -> GuidedImpactResult:
    """Execute native explicit dynamics and save field history plus measured checks.

    `metrics['numerical_screen']` is a scoped energy/momentum/contact screening
    result, not structural safety qualification or a VeriPhysics verdict.
    """
    built = build_guided_impact(config)
    r = run_native_case(built.case, workdir, threads=threads, timeout=timeout)
    log = (r.workdir / "solver.log").read_text()
    if "Explicit time integration" not in log:
        raise ValueError("native explicit dynamics not confirmed")
    energy = read_impact_energy(log)
    t = energy.time
    if not math.isclose(t[-1], config.end_time, rel_tol=2e-6, abs_tol=1e-12):
        raise ValueError("native dynamics did not report specified end time")
    disp = _aligned_frames(r, "DISP", t)
    velo = _aligned_frames(r, "VELO", t)
    stress = _aligned_frames(r, "STRESS", t)
    forc = _aligned_frames(r, "FORC", t)
    contact = _aligned_frames(r, "CONTACT", t)
    for name, comps in {
        "DISP": ("D1", "D2", "D3"),
        "VELO": ("V1", "V2", "V3"),
        "FORC": ("F1", "F2", "F3"),
        "CONTACT": ("COPEN", "CSLIP1", "CSLIP2", "CPRESS", "CSHEAR1", "CSHEAR2"),
    }.items():
        if any(f.components != comps for f in r.frd.fields if f.name == name):
            raise ValueError(f"unexpected native components for {name}")
    nodes = r.frd.node_ids
    if set(nodes.tolist()) != set(built.coupon.nodes) | set(built.barrier.nodes):
        raise ValueError("native result nodes do not match this component assembly")
    expected_nodes = built.coupon.nodes | built.barrier.nodes
    if not np.allclose(
        r.frd.coordinates, np.array([expected_nodes[n] for n in nodes]), rtol=6e-6, atol=1e-10
    ):
        raise ValueError("native result coordinates do not match this component assembly")
    index = {int(n): k for k, n in enumerate(nodes)}
    # Consistent nodal masses for the equal structured bricks, used only to
    # integrate measured native velocities, not to generate dynamics labels.
    weights = np.zeros(len(nodes))
    cell_mass = config.mass / len(built.coupon.cells)
    for cell in built.coupon.cells:
        for n in cell:
            weights[index[n]] += cell_mass / 8
    mean_vx = (velo[:, :, 0] @ weights) / config.mass
    wall = np.array([index[n] for n in built.barrier.node_ids], int)
    force = read_totals((r.workdir / "job.dat").read_bytes()).get("WALLFIX")
    if force is None:
        raise ValueError("missing native support reaction history")
    when = np.array([x for x, _ in force.history])
    wall_force = np.array([v[0] for _, v in force.history])
    if (
        when.shape != t.shape
        or not np.allclose(when, t, rtol=2e-6, atol=1e-12)
        or not np.isfinite(wall_force).all()
    ):
        raise ValueError("native reaction and energy times differ")
    # Compare independent representations: native nodal file and DAT totals.
    if not np.allclose(
        forc[:, wall, 0].sum(axis=1), wall_force, rtol=1e-4, atol=1e-4 * config.reference_force
    ):
        raise ValueError("native support force totals disagree with nodal forces")
    front = np.array([index[n] for n in built.coupon.nodes_on("x", config.length)], int)
    rear = np.array([index[n] for n in built.coupon.nodes_on("x", 0.0)], int)
    tip = (r.frd.coordinates[front, 0][None, :] + disp[:, front, 0]).max(axis=1)
    depth = np.maximum(tip - config.length - config.gap, 0.0)
    compression = disp[:, rear, 0].mean(axis=1) - disp[:, front, 0].mean(axis=1)
    # The fully fixed barrier's support reaction is the external force on the
    # coupon+barrier system. Barrier momentum is zero. The initial force is zero.
    tt = np.r_[0, t]
    ff = np.r_[0, wall_force]
    impulse = float(np.sum(np.diff(tt) * (ff[:-1] + ff[1:]) / 2))
    e0 = config.initial_kinetic_energy
    p0 = config.mass * config.speed
    energy_error = float(np.max(np.abs(energy.total - energy.work - e0)) / e0)
    energy_components_error = float(
        np.max(
            np.abs(
                energy.total - energy.kinetic - energy.internal - energy.contact - energy.friction
            )
        )
        / e0
    )
    momentum_error = float(abs(impulse - config.mass * (mean_vx[-1] - config.speed)) / p0)
    checks = {
        "initial_kinetic_energy": bool(np.allclose(energy.initial, e0, rtol=1e-5, atol=1e-12)),
        "energy_balance": energy_error <= 0.05,
        "energy_components": energy_components_error <= 0.01,
        "momentum_balance": momentum_error <= 0.05,
        "contact_observed": bool(np.max(contact[:, front, 3]) > 0),
        "penetration_small_relative_length": float(depth.max()) / config.length <= 0.01,
    }
    rebound = bool(
        mean_vx[-1] < 0
        and float(np.max(contact[-1, front, 3]))
        <= 1e-6 * config.density * config.wave_speed * config.speed
    )
    metrics = {
        "case": asdict(config),
        "native_version": r.manifest["solver_version"],
        "scope": "guided low-speed elastic automotive coupon, fixed barrier, numerical verification only",
        "native_completed": True,
        "native_output_frames": len(t),
        "mass_kg": config.mass,
        "wave_speed_m_s": config.wave_speed,
        "initial_kinetic_energy_J": e0,
        "max_internal_energy_J": float(energy.internal.max()),
        "final_internal_energy_J": float(energy.internal[-1]),
        "final_kinetic_energy_J": float(energy.kinetic[-1]),
        "peak_compressive_support_force_N": float(max(0.0, -wall_force.min())),
        "elastic_wave_reference_force_N": config.reference_force,
        "wall_impulse_Ns": impulse,
        "elastic_complete_rebound_reference_impulse_Ns": -2 * p0,
        "final_mean_coupon_velocity_m_s": float(mean_vx[-1]),
        "peak_contact_pressure_Pa": float(contact[:, front, 3].max()),
        "max_compression_m": float(max(0.0, compression.max())),
        "max_penetration_m": float(depth.max()),
        "max_energy_residual_relative_initial": energy_error,
        "momentum_residual_relative_initial": momentum_error,
        "rebound_observed": rebound,
        "checks": checks,
        "numerical_screen": "PASS" if all(checks.values()) else "REVIEW",
        "native_manifest_sha256": hashlib.sha256((r.workdir / "run.json").read_bytes()).hexdigest(),
    }
    # Preserve full native node-major time histories and explicit physical
    # fields; do not collapse a transient to training labels at one frame.
    data_path = r.workdir / "impact_fields.npz"
    np.savez_compressed(
        data_path,
        time_s=t,
        node_ids=nodes,
        coordinates_m=r.frd.coordinates,
        displacement_m=disp,
        velocity_m_s=velo,
        stress_Pa=stress,
        nodal_force_N=forc,
        contact_raw=contact,
        kinetic_J=energy.kinetic,
        internal_J=energy.internal,
        contact_J=energy.contact,
        total_J=energy.total,
        work_J=energy.work,
        wall_force_N=wall_force,
        mean_coupon_velocity_m_s=mean_vx,
        compression_m=compression,
        penetration_m=depth,
    )
    metrics["field_artifact_sha256"] = hashlib.sha256(data_path.read_bytes()).hexdigest()
    metrics["contact_raw_components"] = [
        "COPEN [m]",
        "CSLIP1 [m]",
        "CSLIP2 [m]",
        "CPRESS [Pa]",
        "CSHEAR1 [Pa]",
        "CSHEAR2 [Pa]",
    ]
    metrics["stress_components"] = list(r.field("STRESS").components)
    (r.workdir / "impact_metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n"
    )
    return GuidedImpactResult(r, energy, t, wall_force, mean_vx, depth, compression, metrics)
