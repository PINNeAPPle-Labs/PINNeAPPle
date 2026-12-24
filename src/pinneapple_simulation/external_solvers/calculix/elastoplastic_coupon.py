"""Native implicit-dynamics elastoplastic compression/unloading coupon.

A civilian automotive material-characterization subproblem, not a contact
impact or a crash/failure model. The coupon is loaded by a smooth displacement
and then unloaded by an independently estimated nominal force ramp, with the
tip displacement constraint removed. It has real inertia, isotropic hardening
and permanent strain; its intentionally slow loading limits dynamic effects.

CalculiX executes the two nonlinear dynamic steps. No constitutive response,
field or residual deformation is substituted from the reference formulas.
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
class ElastoplasticCoupon:
    """SI coupon geometry, synthetic bilinear hardening, ramp and mesh controls.

    The axial stress state is nearly uniaxial, with free lateral deformation
    and minimal rigid-mode constraints. The demonstration is limited to
    moderate compressive strains and slow loading, with positive hardening.
    """
    length: float = 0.05
    width: float = 0.01
    depth: float = 0.01
    density: float = 1200.
    young_modulus: float = 2e9
    poisson_ratio: float = 0.3
    yield_stress: float = 10e6
    hardening_modulus: float = 100e6
    peak_compression: float = 0.015
    loading_time: float = 0.01
    unloading_time: float = 0.01
    max_time_increment: float = 5e-5
    nx: int = 4
    ny: int = 1
    nz: int = 1
    output_every: int = 5

    def __post_init__(self) -> None:
        positive = (self.length, self.width, self.depth, self.density, self.young_modulus,
                    self.yield_stress, self.hardening_modulus, self.loading_time,
                    self.unloading_time, self.max_time_increment)
        if any(not math.isfinite(x) or x <= 0 for x in positive):
            raise ValueError("positive finite geometry, material, and time parameters required")
        if not math.isfinite(self.poisson_ratio) or not 0 <= self.poisson_ratio < 0.45:
            raise ValueError("Poisson ratio outside the supported coupon range")
        if not math.isfinite(self.peak_compression) or not 0 < self.peak_compression <= 0.03:
            raise ValueError("coupon peak compression must be in (0, 0.03]")
        if not self.yield_stress / self.young_modulus < self.peak_compression:
            raise ValueError("peak compression must exceed elastic yield strain")
        if self.peak_log_strain <= self.yield_stress / self.young_modulus:
            raise ValueError("plastic loading is required")
        if any(type(v) is not int or v < 1 for v in (self.nx, self.ny, self.nz, self.output_every)):
            raise ValueError("positive integral mesh divisions and output frequency required")
        if self.nx * self.ny * self.nz > 1000:
            raise ValueError("coupon mesh exceeds demonstration limit")
        if min(self.loading_time, self.unloading_time) < 50 * self.length / self.wave_speed:
            raise ValueError("loading must be slow versus the elastic wave-transit time")
        if self.max_time_increment * self.output_every > min(self.loading_time, self.unloading_time) / 20:
            raise ValueError("require at least 20 output intervals per step")
        if (self.loading_time + self.unloading_time) / self.max_time_increment > 10000:
            raise ValueError("requested time integration exceeds demonstration limit")

    @property
    def wave_speed(self) -> float:
        return math.sqrt(self.young_modulus / self.density)

    @property
    def peak_log_strain(self) -> float:
        return -math.log1p(-self.peak_compression)

    @property
    def volume(self) -> float:
        return self.length * self.width * self.depth

    def reference(self) -> dict[str, float]:
        """Independent uniaxial log-strain bilinear hardening estimate.

        Assuming uniaxial stress, associative plastic flow and small elastic
        strains, compression magnitudes satisfy e = sigma/E + ep and
        sigma = Y + H*ep. The approximate nominal force accounts for the
        lateral elastic and incompressible plastic log-strain expansion.
        Neither this approximation nor its predicted permanent strain is
        imposed on the unloaded native solution.
        """
        e = self.peak_log_strain
        ep = (self.young_modulus * e - self.yield_stress) / (
            self.young_modulus + self.hardening_modulus)
        sig = self.yield_stress + self.hardening_modulus * ep
        area = self.width * self.depth * math.exp(ep + 2 * self.poisson_ratio * sig / self.young_modulus)
        return {
            "peak_cauchy_stress_pa": sig,
            "peak_nominal_force_n": sig * area,
            "equivalent_plastic_strain": ep,
            "residual_shortening_m": self.length * -math.expm1(-ep),
            "plastic_work_j": self.volume * (self.yield_stress * ep + .5 * self.hardening_modulus * ep**2),
            "elastic_energy_peak_j": self.volume * sig**2 / (2 * self.young_modulus),
        }


@dataclass(frozen=True)
class BuiltCoupon:
    case: NativeCase
    grid: Grid
    tip_ids: tuple[int, ...]


def build_elastoplastic_coupon(config: ElastoplasticCoupon) -> BuiltCoupon:
    """Write a native two-step nonlinear implicit-dynamics CCX deck."""
    p = config
    g = Grid(axis(0, p.length, p.nx), axis(0, p.width, p.ny), axis(0, p.depth, p.nz))
    d = D.Deck("civilian material coupon: implicit dynamic compression and unloading", units="SI")
    D.geometry(d, [("COUPON", g)])
    D.material(d, "MAT", p.young_modulus, p.poisson_ratio)
    d.block("*DENSITY", f"{p.density:.12g}")
    # The tabulated linear hardening extends beyond the supported test strain.
    d.block("*PLASTIC, HARDENING=ISOTROPIC", f"{p.yield_stress:.12g}, 0",
            f"{p.yield_stress + .1 * p.hardening_modulus:.12g}, 0.1")
    D.section(d, "COUPON", "MAT")
    root = [i for i, x in g.nodes.items() if x[0] == 0.]
    tip = [i for i, x in g.nodes.items() if x[0] == p.length]
    corner = next(i for i, x in g.nodes.items() if x == (0., 0., 0.))
    edge = next(i for i, x in g.nodes.items() if x == (0., p.width, 0.))
    D.node_set(d, "ROOT", root)
    D.node_set(d, "TIP", tip)
    supports = ("ROOT, 1, 1, 0", f"{corner}, 2, 3, 0", f"{edge}, 3, 3, 0")
    d.block("*BOUNDARY", *supports)
    for name, duration, unload in (
        ("LOAD", p.loading_time, False), ("UNLOAD", p.unloading_time, True),
    ):
        t = np.linspace(0, duration, 41)
        ramp = .5 * (1 - np.cos(np.pi * t / duration))
        if unload:
            ramp = 1. - ramp
        d.block(f"*AMPLITUDE, NAME={name}", *[
            f"{tt:.12g}, {v:.12g}" for tt, v in zip(t, ramp, strict=True)])

    def step(duration: float) -> None:
        d.block("*STEP, NLGEOM, INC=20000", "*DYNAMIC, ALPHA=-0.05",
                f"{p.max_time_increment:.12g}, {duration:.12g}, "
                f"{p.max_time_increment * 1e-6:.12g}, {p.max_time_increment:.12g}")

    def output() -> None:
        freq = p.output_every
        d.block(f"*NODE FILE, FREQUENCY={freq}", "U, RF, V")
        d.block(f"*EL FILE, FREQUENCY={freq}", "S, PE, E")
        d.block(f"*EL PRINT, ELSET=COUPON, TOTALS=ONLY, FREQUENCY={freq}", "ELKE, ELSE")
        d.block(f"*NODE PRINT, NSET=TIP, TOTALS=ONLY, FREQUENCY={freq}", "RF")
        d.block("*END STEP")

    step(p.loading_time)
    d.block("*BOUNDARY, AMPLITUDE=LOAD", f"TIP, 1, 1, {-p.length * p.peak_compression:.12g}")
    output()
    step(p.unloading_time)
    # The tip is genuinely free to move axially in the second step. A smooth
    # load-control ramp starts near the peak force and ends at zero force.
    d.block("*BOUNDARY, OP=NEW", *supports)
    weights = [(.5 if g.nodes[i][1] in (0., p.width) else 1.)
               * (.5 if g.nodes[i][2] in (0., p.depth) else 1.) for i in tip]
    total = sum(weights)
    force = -p.reference()["peak_nominal_force_n"]
    d.block("*CLOAD, AMPLITUDE=UNLOAD", *[f"{i}, 1, {force*w/total:.12g}"
                                         for i, w in zip(tip, weights, strict=True)])
    output()
    return BuiltCoupon(NativeCase(d.text().replace("—", "-"), "SI",
                                  required_fields=("DISP", "VELO", "FORC", "STRESS", "PE", "TOSTRAIN")),
                       g, tuple(tip))


@dataclass(frozen=True)
class ElastoplasticCouponResult:
    native: NativeResult
    time_s: np.ndarray
    displacement_m: np.ndarray
    velocity_m_s: np.ndarray
    stress_pa: np.ndarray
    strain: np.ndarray
    equivalent_plastic_strain: np.ndarray
    tip_force_n: np.ndarray
    tip_displacement_m: np.ndarray
    external_work_j: np.ndarray
    native_internal_energy_j: np.ndarray
    native_kinetic_energy_j: np.ndarray
    metrics: dict


def _aligned(native: NativeResult, field: str, components: tuple[str, ...], time: np.ndarray) -> np.ndarray:
    frames = [f for f in native.frd.fields if f.name == field]
    when = np.array([f.abscissa for f in frames])
    if when.shape != time.shape or not np.allclose(when, time, rtol=2e-6, atol=1e-12):
        raise ValueError(f"native {field} frames do not align with displacement time")
    if any(f.components != components for f in frames):
        raise ValueError(f"unexpected native components for {field}")
    out = np.stack([f.aligned(native.frd.node_ids) for f in frames])
    if not np.isfinite(out).all():
        raise ValueError(f"nonfinite native values in {field}")
    return out


def _total_energy(dat: str, kind: str, time: np.ndarray) -> np.ndarray:
    rows = re.findall(rf"total {kind} energy for set COUPON and time\s+(\S+)\s+(\S+)", dat, re.I)
    vals = np.asarray(rows, float)
    if (vals.shape != (len(time), 2) or not np.isfinite(vals).all()
            or not np.allclose(vals[:, 0], time, rtol=2e-6, atol=1e-12)
            or np.any(vals[:, 1] < 0)):
        raise ValueError(f"invalid/incomplete native {kind} energy history")
    return vals[:, 1]


def run_elastoplastic_coupon(
    config: ElastoplasticCoupon, workdir: str | Path, *, threads: int = 1, timeout: float = 120.
) -> ElastoplasticCouponResult:
    """Run real implicit dynamics; return fields, observed residual and checked work.

    A numerical screen is reported, not an engineering qualification. CCX
    absolute internal energy may jump across the change from displacement
    constraint to applied force; the absolute cross-step native energy
    balance is NOT accepted as proof. Instead check direct force-displacement
    work against the independent uniaxial plastic-work estimate and compare
    within each step to its native kinetic/internal-energy change.
    """
    p = config
    built = build_elastoplastic_coupon(p)
    r = run_native_case(built.case, workdir, threads=threads, timeout=timeout)
    log = (r.workdir / "solver.log").read_text()
    if log.count("Dynamic analysis was selected") != 2 or "Nonlinear material laws are taken into account" not in log:
        raise ValueError("native dynamic/plastic analysis not confirmed")
    if "Explicit time integration" in log:
        raise ValueError("unexpected explicit integration")
    time = np.array([f.abscissa for f in r.frd.fields if f.name == "DISP"])
    if (len(time) < 40 or not np.isfinite(time).all() or np.any(np.diff(time) <= 0)
            or not math.isclose(time[-1], p.loading_time + p.unloading_time, rel_tol=2e-6)):
        raise ValueError("incomplete or nonmonotone native time history")
    peak_indices = np.where(np.isclose(time, p.loading_time, rtol=2e-6, atol=1e-12))[0]
    if len(peak_indices) != 1 or not 0 < peak_indices[0] < len(time)-2:
        raise ValueError("native frames must contain the load/unload transition")
    peak = int(peak_indices[0])
    ids = r.frd.node_ids
    if set(ids.tolist()) != set(built.grid.nodes) or not np.allclose(
        r.frd.coordinates, [built.grid.nodes[int(i)] for i in ids], rtol=6e-6, atol=1e-10
    ) or len(r.frd.elements) != p.nx * p.ny * p.nz:
        raise ValueError("native coupon geometry or topology mismatch")

    disp = _aligned(r, "DISP", ("D1", "D2", "D3"), time)
    velo = _aligned(r, "VELO", ("V1", "V2", "V3"), time)
    forc = _aligned(r, "FORC", ("F1", "F2", "F3"), time)
    stress = _aligned(r, "STRESS", ("SXX", "SYY", "SZZ", "SXY", "SYZ", "SZX"), time)
    strain = _aligned(r, "TOSTRAIN", ("EXX", "EYY", "EZZ", "EXY", "EYZ", "EZX"), time)
    pe = _aligned(r, "PE", ("PE",), time)
    if np.min(pe) < -1e-8:
        raise ValueError("negative equivalent plastic strain")
    tip = np.isin(ids, built.tip_ids)
    tip_u = np.mean(disp[:, tip, 0], axis=1)
    tip_force = np.sum(forc[:, tip, 0], axis=1)
    dat = (r.workdir / "job.dat").read_text()
    force_history = read_totals(dat).get("TIP")
    if force_history is None:
        raise ValueError("native printed TIP force history unavailable")
    dat_t = np.array([t for t, _ in force_history.history])
    dat_f = np.array([f for _, f in force_history.history])
    if (dat_t.shape != time.shape or not np.isfinite(dat_f).all()
            or not np.allclose(dat_t, time, rtol=2e-6, atol=1e-12)
            or not np.allclose(dat_f[:, 0], tip_force, rtol=5e-5, atol=1e-2)):
        raise ValueError("FRD and printed native tip forces disagree")
    internal = _total_energy(dat, "internal", time)
    kinetic = _total_energy(dat, "kinetic", time)
    # Work integrates each actual native nodal force against its displacement.
    # No assumption of uniform tip displacements during the free unloading.
    fd = np.concatenate((np.zeros((1, int(tip.sum()))), forc[:, tip, 0]), axis=0)
    ud = np.concatenate((np.zeros((1, int(tip.sum()))), disp[:, tip, 0]), axis=0)
    work = np.cumsum(np.sum(.5 * (fd[:-1] + fd[1:]) * np.diff(ud, axis=0), axis=1))
    # Printed energy may use a different offset when changing control mode.
    # Compare within-step changes only; explicitly record the discontinuity.
    native_energy = internal + kinetic
    reference = p.reference()
    peak_stress = -float(np.mean(stress[peak, :, 0]))
    final_stress = float(np.mean(stress[-1, :, 0]))
    plastic_strain = float(np.mean(pe[-1, :, 0]))
    residual = -float(tip_u[-1])
    peak_work = float(work[peak])
    recovered = float(work[peak] - work[-1])
    net_work = float(work[-1])
    den = reference["plastic_work_j"]
    scale = reference["peak_nominal_force_n"]
    epsref = reference["equivalent_plastic_strain"]
    metrics = {
        "config": asdict(p), "reference": reference, "frames": len(time), "peak_time_s": float(time[peak]),
        "end_time_s": float(time[-1]), "peak_stress_pa": peak_stress, "final_stress_pa": final_stress,
        "final_equivalent_plastic_strain": plastic_strain, "free_residual_shortening_m": residual,
        "peak_compressive_force_n": -float(tip_force[peak]), "final_tip_force_n": float(tip_force[-1]),
        "peak_external_work_j": peak_work, "elastic_unloading_recovered_work_j": recovered,
        "net_external_work_j": net_work,
        "native_transition_energy_change_j": float(native_energy[peak+1] - native_energy[peak]),
        "native_transition_work_increment_j": float(work[peak+1] - work[peak]),
        "max_native_kinetic_energy_j": float(kinetic.max()),
        "relative_errors": {
            "peak_stress": abs(peak_stress/reference["peak_cauchy_stress_pa"]-1),
            "plastic_strain": abs(plastic_strain/epsref-1),
            "residual_shortening": abs(residual/reference["residual_shortening_m"]-1),
            "net_external_work_vs_plastic_work": abs(net_work/den-1),
            "recovered_work_vs_elastic_energy": abs(recovered/reference["elastic_energy_peak_j"]-1),
            "native_loading_energy_vs_work": abs(native_energy[peak] - peak_work)/max(peak_work, den),
            "native_unloading_energy_change_vs_work": abs(
                (native_energy[-1] - native_energy[peak+1]) - (work[-1] - work[peak+1]))/den,
            "final_force_vs_peak_reference": abs(float(tip_force[-1]))/scale,
            "final_stress_vs_yield": abs(final_stress)/p.yield_stress,
            "kinetic_vs_plastic_work": float(kinetic.max())/den,
            "prescribed_peak_displacement": abs(-tip_u[peak]/(p.length*p.peak_compression)-1),
        },
        "scope": ("Native CCX implicit slow controlled compression and free force-unloading; no contact. "
                  "Net external mechanical work includes isotropic hardening work, not measured heat/damage."),
        "energy_limit": ("Native absolute internal energy can jump across the control-mode transition. "
                         "No global native log energy closure claimed; use independently integrated work and step changes."),
    }
    limits = {
        "peak_stress": .03, "plastic_strain": .04, "residual_shortening": .04,
        "net_external_work_vs_plastic_work": .06, "recovered_work_vs_elastic_energy": .06,
        "native_loading_energy_vs_work": .02, "native_unloading_energy_change_vs_work": .02,
        "final_force_vs_peak_reference": .01, "final_stress_vs_yield": .02,
        "kinetic_vs_plastic_work": .015, "prescribed_peak_displacement": .0001,
    }
    metrics["screen_thresholds"] = limits
    metrics["numerical_screen"] = "pass" if (
        0 < residual < p.length*p.peak_compression and net_work > 0 and recovered > 0
        and all(metrics["relative_errors"][key] <= tol for key, tol in limits.items())
    ) else "review"
    target = r.workdir / "coupon_fields.npz"
    np.savez_compressed(target, time_s=time, node_ids=ids, coordinates_m=r.frd.coordinates,
                        connectivity=np.asarray([e.node_ids for e in r.frd.elements], dtype=np.int64),
                        element_ids=np.asarray([e.element_id for e in r.frd.elements], dtype=np.int64),
                        displacement_m=disp, velocity_m_s=velo, stress_pa=stress, strain=strain,
                        equivalent_plastic_strain=pe, tip_force_n=tip_force, tip_displacement_m=tip_u,
                        external_work_j=work, native_internal_energy_j=internal, native_kinetic_energy_j=kinetic)
    metrics["field_sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
    metrics["native_provenance"] = r.manifest
    (r.workdir / "coupon_metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False)+"\n")
    return ElastoplasticCouponResult(r, time, disp, velo, stress, strain, pe, tip_force, tip_u,
                                    work, internal, kinetic, metrics)
