"""IIT Bombay wedge-hopper reproduction workflow (civil bulk-solids research).

JFM 1027 A14 (Yogi & Khakhar 2026), DOI 10.1017/jfm.2025.11066.
Uses LAMMPS Hookean contact-history DEM, rather than the native Hertz/volume
law. The separate PRE exit-region workbook is not a JFM validation dataset.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

JFM_DOI = "10.1017/jfm.2025.11066"
PRE_DOI = "10.1103/1ryw-6q89"
DATASET_DOI = "10.5281/zenodo.20554446"
EXPT_MD5 = "c701fb415580d6ffa6d9fc9945bce0fe"
SOURCES = {"jfm": JFM_DOI, "pre": PRE_DOI, "exit_data": DATASET_DOI}
HEIGHT = 0.385
DEPTH = 0.012
ANGLE_DEG = 20.0
D_MEAN = 0.00186
D_SD = 0.00017
DENSITY = 2470.0
KN = 5686.0  # Table 2: 5.686e6 dyn/cm = 5686 N/m
KT = 2 * KN / 3
GAMMA_N = 4044.0
DT = 1.2e-6
G = 9.81
REFERENCE_MASS_FLOW = 0.229  # JFM Fig.22, measured, D0=25 mm only


@dataclass(frozen=True)
class HopperCase:
    opening_mm: float = 25.0
    seed: int = 11
    particles: int = 600
    steps: int = 12000
    warmup_steps: int = 0
    mode: str = "smoke"

    def __post_init__(self):
        if (
            not math.isfinite(self.opening_mm)
            or not 10 <= self.opening_mm <= 35
            or type(self.seed) is not int
            or not 0 <= self.seed <= 100000
            or type(self.particles) is not int
            or type(self.steps) is not int
            or type(self.warmup_steps) is not int
            or self.mode not in {"smoke", "paper"}
        ):
            raise ValueError("invalid hopper case")
        if self.mode == "smoke" and not (
            100 <= self.particles <= 1500
            and 1000 <= self.steps <= 30000
            and self.warmup_steps == 0
        ):
            raise ValueError("smoke case outside bounded runtime")
        if self.mode == "paper" and not (
            self.particles == 120000
            and self.warmup_steps >= 1666667
            and self.steps >= 500000
        ):
            raise ValueError(
                "paper-scale case requires published resolution and averaging"
            )


def paper_case(opening_mm=25.0, seed=11):
    """The published 120k-particle run; preparation differs from unpublished initial packing."""
    return HopperCase(opening_mm, seed, 120000, 500000, 1666667, "paper")


def _packing(case: HopperCase):
    rng = np.random.default_rng(case.seed)
    a = math.radians(ANGLE_DEG)
    slope = math.tan(a)
    half = case.opening_mm * 0.0005
    # Reserve a clearance for the largest final bead at the glass and slanted walls.
    # Paper packing starts at reduced diameters and is expanded under DEM before measurement.
    dmax = D_MEAN + 3 * D_SD
    margin = dmax / 2 + 1e-5
    if case.mode == "paper":
        pitch, ymax, diameter_scale = 0.0016, HEIGHT - margin, 0.60
    else:
        pitch, ymax, diameter_scale = dmax + 1e-5, min(0.09, HEIGHT - margin), 1.0
    rows = []
    zs = np.arange(-DEPTH / 2 + margin, DEPTH / 2 - margin + 1e-12, pitch)
    for y in np.arange(margin, ymax, pitch):
        xmin = -half - y * slope + margin / math.cos(a)
        xmax = -xmin
        xs = np.arange(xmin, xmax + 1e-12, pitch)
        rows.extend((x, y, z) for x in xs for z in zs)
    xyz = np.asarray(rows)
    if case.particles > len(xyz):
        raise ValueError(
            f"cannot place {case.particles} particles with clearance: {len(xyz)} sites"
        )
    # Lower-filled physical aperture at smoke scale (entire apparatus retained).
    if case.mode == "smoke":
        xyz = xyz[: max(case.particles, min(len(xyz), 2 * case.particles))]
    xyz = xyz[rng.choice(len(xyz), case.particles, replace=False)]
    diameter = np.clip(
        rng.normal(D_MEAN, D_SD, case.particles), D_MEAN - 3 * D_SD, dmax
    )
    return xyz, diameter, diameter_scale


def prepare(case: HopperCase, folder: Path):
    """Write an executable fixed-physics input and immutable SI provenance manifest."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if any(
        (folder / n).exists()
        for n in ("hopper.in", "hopper.data", "hopper-config.json", "trajectory.dump")
    ):
        raise FileExistsError("hopper runs require a new output directory")
    xyz, diameter, scale = _packing(case)
    half = case.opening_mm * 0.0005
    angle = math.radians(ANGLE_DEG)
    width = half + HEIGHT * math.tan(angle) + 0.003
    with (folder / "hopper.data").open("w", encoding="utf-8") as f:
        f.write(
            f"IITB wedge hopper generated packing\n\n{len(xyz)} atoms\n1 atom types\n\n"
            f"{-width:.12g} {width:.12g} xlo xhi\n0 {HEIGHT} ylo yhi\n"
            f"{-DEPTH / 2} {DEPTH / 2} zlo zhi\n\nAtoms # sphere\n\n"
        )
        for i, ((x, y, z), d) in enumerate(zip(xyz, diameter, strict=True), 1):
            f.write(
                f"{i} 1 {d * scale:.12g} {DENSITY:.12g} {x:.12g} {y:.12g} {z:.12g}\n"
            )

    # The two sloping planes are separate regions; their normals point INTO the hopper.
    # y is periodic as in JFM, with exit count tracked via signed image index.
    wall = f"{KN} {KT} {GAMMA_N} 0"
    text = f"""units si
dimension 3
boundary f p f
atom_style sphere 1
atom_modify map array
read_data hopper.data
comm_modify vel yes
neighbor 0.0012 bin
neigh_modify delay 0 every 1 check yes
pair_style gran/hooke/history {wall} 0.4 0
pair_coeff * *
region left plane {-half:.12g} 0 0 {math.cos(angle):.12g} {math.sin(angle):.12g} 0 units box
region right plane {half:.12g} 0 0 {-math.cos(angle):.12g} {math.sin(angle):.12g} 0 units box
fix wall_left all wall/gran/region hooke/history {wall} 0.4 0 region left
fix wall_right all wall/gran/region hooke/history {wall} 0.4 0 region right
fix glass all wall/gran hooke/history {wall} 0.15 0 zplane {-DEPTH / 2} {DEPTH / 2}
fix grav all gravity {G} vector 0 -1 0
fix integrate all nve/sphere
timestep {DT}
thermo 1000
thermo_style custom step atoms ke
thermo_modify lost error flush yes
"""
    if case.mode == "paper":
        text += f"""# Initialization not supplied by authors: expand overlap-free smaller spheres before equilibration.
variable grow equal ramp(1.0,{1 / scale:.12g})
fix growth all adapt 100 atom diameter v_grow scale yes mass yes
run 200000
unfix growth
run {case.warmup_steps}
"""
    else:
        text += "velocity all set 0 -0.2 0 units box\n"
    stride = max(1, case.steps // 20)
    text += f"""# Only measurement-window snapshots; image count provides exact crossing mass.
reset_timestep 0
dump track all custom {stride} trajectory.dump id x y z vx vy vz diameter mass iy
dump_modify track sort id format float %.12g
run {case.steps}
write_dump all custom final.dump id x y z vx vy vz diameter mass iy modify sort id format float %.12g
"""
    (folder / "hopper.in").write_text(text, encoding="utf-8")
    result = {
        "case": asdict(case),
        "sources": SOURCES,
        "geometry_si": {
            "height_m": HEIGHT,
            "depth_m": DEPTH,
            "half_angle_deg": ANGLE_DEG,
            "opening_m": half * 2,
            "periodic_axis": "y",
            "exit_y_m": 0,
        },
        "material_si": {
            "diameter_mean_m": D_MEAN,
            "diameter_std_m": D_SD,
            "density_kg_m3": DENSITY,
            "normal_stiffness_N_m": KN,
            "tangential_stiffness_N_m": KT,
            "normal_damping_s_inv": GAMMA_N,
            "glass_mu": 0.15,
            "side_mu": 0.4,
            "grain_mu": 0.4,
        },
        "timestep_s": DT,
        "initial_diameter_scale": scale,
        "data_sha256": _sha(folder / "hopper.data"),
        "initial_target_mass_kg": float(np.sum(np.pi / 6 * diameter**3 * DENSITY)),
        "deck_sha256": _sha(folder / "hopper.in"),
        "scope": "research_only",
        "qualification": "not_run",
        "initialization": "seeded lattice, truncated Gaussian sizes; original particle state unavailable",
        "known_difference": "Paper warmup and averaging configured for paper mode; initialization and unspecified tangential damping treatment inferred. PRE measurements below exit cannot be compared to periodic JFM rig.",
    }
    (folder / "hopper-config.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    return result


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_dump(path):
    """Stream LAMMPS dump, enforcing its exact column schema and finite data."""
    columns = "ITEM: ATOMS id x y z vx vy vz diameter mass iy"
    with Path(path).open() as f:
        while mark := f.readline():
            if mark.strip() != "ITEM: TIMESTEP":
                raise ValueError("unexpected dump section")
            step = int(f.readline())
            if f.readline().strip() != "ITEM: NUMBER OF ATOMS":
                raise ValueError("atom count header missing")
            count = int(f.readline())
            if not 1 <= count <= 120000 or not f.readline().startswith(
                "ITEM: BOX BOUNDS"
            ):
                raise ValueError("invalid dump bounds")
            for _ in range(3):
                f.readline()
            if f.readline().strip() != columns:
                raise ValueError("unexpected trajectory fields")
            data = np.loadtxt((f.readline() for _ in range(count)), ndmin=2)
            if data.shape != (count, 10) or not np.isfinite(data).all():
                raise ValueError("truncated or non-finite particle data")
            if np.any(data[:, 7:9] <= 0) or not np.array_equal(
                data[:, 9], np.rint(data[:, 9])
            ):
                raise ValueError(
                    "nonpositive particle diameter/mass or noninteger image count"
                )
            density = data[:, 8] / (np.pi / 6 * data[:, 7] ** 3)
            if not np.allclose(density, DENSITY, rtol=1e-9, atol=0):
                raise ValueError(
                    "particle mass and diameter disagree with declared density"
                )
            order = np.argsort(data[:, 0])
            data = data[order]
            if not np.array_equal(data[:, 0], np.arange(1, count + 1)):
                raise ValueError("particle IDs lost, duplicated or changed")
            yield step, data


def analyze(case, folder, provenance):
    """Compute true crossing mass from the complete particle population; export bounded frames."""
    folder = Path(folder)
    initial = prev_step = None
    times, masses, cross, frames, speed, radii = [], [], [], [], [], []
    min_side = math.inf
    min_glass = math.inf
    max_diameter = 0.0
    radial_sum = np.zeros((7, 10))
    radial_count = np.zeros_like(radial_sum, dtype=int)
    # Figure 23 radii (cm) and 2-degree bins; archive simulation only, not digitized references.
    radii_m = np.array([4.15, 4.75, 5.55, 6.55, 8.55, 11.55, 17.55]) / 100
    a = math.radians(ANGLE_DEG)
    half = case.opening_mm * 0.0005
    apex_offset = half / math.tan(a)
    for step, data in read_dump(folder / "trajectory.dump"):
        if len(data) != case.particles or (prev_step is not None and step <= prev_step):
            raise ValueError("trajectory count/timestep mismatch")
        if initial is None:
            initial = data.copy()
            sample = np.linspace(0, len(data) - 1, min(1200, len(data)), dtype=int)
        elif not np.array_equal(data[:, 7:9], initial[:, 7:9]):
            raise ValueError("mass or diameter changed in measurement window")
        prev_step = step
        x, y, z = data[:, 1:4].T
        vx, vy, _vz = data[:, 4:7].T
        min_side = min(
            min_side, float(np.min((half + y * math.tan(a) - np.abs(x)) * math.cos(a)))
        )
        min_glass = min(min_glass, float(np.min(DEPTH / 2 - np.abs(z))))
        max_diameter = max(max_diameter, float(data[:, 7].max()))
        times.append(step * DT)
        masses.append(float(data[:, 8].sum()))
        cross.append(float(np.dot(initial[:, 9] - data[:, 9], data[:, 8])))
        frames.append(data[sample, 1:4].copy())
        speed.append(np.linalg.norm(data[sample, 4:7], axis=1))
        radii = data[sample, 7] / 2
        # Only glass-adjacent grain centers as defined by the JFM study.
        theta = np.abs(np.arctan2(x, y + apex_offset))
        r = np.hypot(x, y + apex_offset)
        inward_v = -(vx * x + vy * (y + apex_offset)) / np.maximum(r, 1e-12)
        mask_z = (DEPTH / 2 - np.abs(z)) <= data[:, 7]
        for i, R in enumerate(radii_m):
            for j in range(10):
                m = (
                    mask_z
                    & (np.abs(r - R) < 0.001)
                    & (theta >= j * a / 10)
                    & (theta < (j + 1) * a / 10)
                )
                radial_sum[i, j] += inward_v[m].sum()
                radial_count[i, j] += int(m.sum())
    if initial is None or times[0] != 0 or len(times) < 2:
        raise ValueError("measurement window incomplete")
    # A final dump is always written; use it for the exact end crossing mass.
    last_step, last = next(read_dump(folder / "final.dump"))
    if last_step != case.steps or not np.array_equal(last[:, 7:9], initial[:, 7:9]):
        raise ValueError("final measurement snapshot mismatch")
    final_mass = float(last[:, 8].sum())
    target_mass = float(provenance["initial_target_mass_kg"])
    target_mass_defect = (
        max(abs(masses[0] - target_mass), abs(final_mass - target_mass)) / target_mass
    )
    if target_mass_defect > 1e-9:
        raise ValueError(
            "measured mass does not match target packing mass; diameter growth may be incomplete"
        )
    final_cross = float(np.dot(initial[:, 9] - last[:, 9], last[:, 8]))
    if times[-1] < last_step * DT - 1e-12:
        times.append(last_step * DT)
        masses.append(final_mass)
        cross.append(final_cross)
        frames.append(last[sample, 1:4].copy())
        speed.append(np.linalg.norm(last[sample, 4:7], axis=1))
    np.savez_compressed(
        folder / "hopper-fields.npz",
        time_s=times,
        position_m=frames,
        speed_m_s=speed,
        particle_radius_m=radii,
    )
    np.savetxt(
        folder / "hopper-flow.csv",
        np.column_stack((times, masses, cross)),
        delimiter=",",
        header="time_s,mass_kg,net_downward_crossing_mass_kg",
        comments="",
    )
    profile_rows = []
    for i, r in enumerate(radii_m):
        for j in range(10):
            count = int(radial_count[i, j])
            profile_rows.append(
                {
                    "r_m": float(r),
                    "theta_deg": float(j * 2 + 1),
                    "samples": count,
                    "radial_velocity_m_s": float(radial_sum[i, j] / count)
                    if count
                    else None,
                }
            )
    (folder / "hopper-radial-profile.json").write_text(
        json.dumps(profile_rows, allow_nan=False, indent=2) + "\n"
    )
    flux = final_cross / (case.steps * DT)
    ref_row = next(
        (
            row
            for row in jfm_reference()["rows"]
            if row["opening_mm"] == case.opening_mm
        ),
        None,
    )
    reference = (
        REFERENCE_MASS_FLOW
        if case.opening_mm == 25
        else ref_row["mass_flow_kg_s"]
        if ref_row
        else None
    )
    error = (
        abs(flux - reference) / reference
        if case.mode == "paper" and reference is not None
        else None
    )
    provenance.update(
        {
            "particle_count": len(last),
            "initial_mass_kg": masses[0],
            "final_mass_kg": final_mass,
            "target_mass_relative_defect": target_mass_defect,
            "net_crossing_mass_kg": final_cross,
            "net_flux_kg_s": flux,
            "reference_mass_flow_kg_s": reference,
            "mass_flow_rel_error": error,
            "reference_type": (
                "exact_caption_author_calibration"
                if case.opening_mm == 25
                else "figure_digitized_proposed_holdout"
                if ref_row
                else "not_available"
            ),
            "reference_digitization_bound_kg_s": (
                ref_row["digitization_half_width_kg_s"]
                if ref_row and case.opening_mm != 25
                else None
            ),
            "mass_relative_defect": max(abs(np.asarray(masses) - masses[0]))
            / masses[0],
            "min_center_side_clearance_m": min_side,
            "min_center_glass_clearance_m": min_glass,
            "profile_bin_count": int(np.count_nonzero(radial_count)),
            "status": "REVIEW",
            "qualification": "unvalidated",
            "limits": [
                "Smoke is a short transient with imposed initial velocity; never compare its flux to steady measurement."
                if case.mode == "smoke"
                else "Friction calibrated on 25mm: use separate apertures as proposed held-outs, without retuning.",
                "Independent held-out runs and timestep sensitivity required.",
                "PRE raw coordinate scaling must be confirmed before field comparison.",
            ],
        }
    )
    (folder / "hopper-result.json").write_text(
        json.dumps(provenance, indent=2, allow_nan=False) + "\n"
    )
    return provenance


def run(case, folder, *, executable="lmp", timeout=180):
    """Execute the real LAMMPS subprocess with fixed inputs; no shell and no silent fallback."""
    program = shutil.which(executable)
    if not program:
        raise RuntimeError("LAMMPS granular runtime unavailable")
    folder = Path(folder)
    manifest = prepare(case, folder)
    with (folder / "hopper-log.txt").open("w") as log:
        subprocess.run(
            [program, "-in", "hopper.in", "-log", "none"],
            cwd=folder,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            check=True,
        )
    manifest["solver"] = "LAMMPS granular Hooke/history"
    manifest["solver_executable_sha256"] = _sha(program)
    return analyze(case, folder, manifest)


def export_pre_profiles(source: Path, out: Path):
    """Extract the verified PRE experimental workbook's raw profile and map tables.

    Column values/signs retained verbatim, no guessed SI scaling. Requires optional
    numbers-parser; checksum prevents accidentally loading author simulation sheets.
    """
    source, out = Path(source), Path(out)
    if hashlib.md5(source.read_bytes()).hexdigest() != EXPT_MD5:
        raise ValueError("experimental workbook checksum mismatch")
    from numbers_parser import Document

    doc = Document(str(source))
    out.mkdir(parents=True, exist_ok=True)
    inventory = []
    for d in (2, 3):
        for kind, expected, rows in (
            ("Profiles", ["y", "phi", "dphi", "uy", "duy", "ay", "day"], 160),
            ("2D map", ["x", "y", "phi", "vx", "vy", "ay"], 25600),
        ):
            sheet = doc.sheets[f"D={d} cm: {kind}"]
            values = sheet.tables[0].rows(values_only=True)
            if values[0] != expected or len(values) != rows + 1:
                raise ValueError("unexpected workbook structure")
            # Source contains TextCells with split decimal tokens, so retain all originals
            # verbatim, never concatenate or reinterpret them as verified measurements.
            valid = [
                row
                for row in values[1:]
                if all(type(v) in (int, float) and math.isfinite(v) for v in row)
            ]
            name = f"pre-{d * 10}mm-{'profile' if kind == 'Profiles' else 'map'}.csv"
            with (out / name).open("w", newline="") as f:
                csv.writer(f).writerows(values)
            subset = f"numeric-only-{name}"
            with (out / subset).open("w", newline="") as f:
                csv.writer(f).writerows([expected, *valid])
            inventory.append(
                {
                    "file": name,
                    "rows": rows,
                    "columns": expected,
                    "sha256": _sha(out / name),
                    "source_sheet": sheet.name,
                    "numeric_rows": len(valid),
                    "non_numeric_rows": rows - len(valid),
                    "numeric_only_file": subset,
                    "numeric_only_sha256": _sha(out / subset),
                }
            )
    meta = {
        "doi": DATASET_DOI,
        "article": PRE_DOI,
        "license": "CC-BY-4.0",
        "authors": "Jeetram Yogi and Devang Vipin Khakhar",
        "source_md5": EXPT_MD5,
        "source_sha256": _sha(source),
        "kind": "measured workbook",
        "scaling": "raw numbers; confirm PRE nondimensionalization before comparing SI output",
        "split": "20 mm development; 30 mm held-out (not evaluated until data semantics and measurement operator are confirmed)",
        "status": "REVIEW: fragmented source cells; numeric subset only for inspection, not a validated benchmark",
        "tables": inventory,
    }
    (out / "pre-provenance.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def jfm_reference():
    """Measured flux reference, exact 25mm caption and digitized discrete measurements."""
    with Path(__file__).with_name("iit_bombay_jfm_flux.json").open() as f:
        return json.load(f)


def pre_audit():
    """Read the packaged audited numeric subset and provenance (not repaired)."""
    with Path(__file__).with_name("iit_bombay_pre_audit.json").open() as f:
        return json.load(f)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "extract-pre"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--opening-mm", type=float, default=25.0)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--particles", type=int, default=600)
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--paper", action="store_true")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--lmp", default="lmp")
    parser.add_argument("--timeout", type=int, default=180)
    p = parser.parse_args(argv)
    if p.action == "extract-pre":
        if p.source is None:
            parser.error("extract-pre requires --source")
        result = export_pre_profiles(p.source, p.out)
    else:
        c = (
            paper_case(p.opening_mm, p.seed)
            if p.paper
            else HopperCase(p.opening_mm, p.seed, p.particles, p.steps)
        )
        result = (
            prepare(c, p.out)
            if p.action == "prepare"
            else run(c, p.out, executable=p.lmp, timeout=p.timeout)
        )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
