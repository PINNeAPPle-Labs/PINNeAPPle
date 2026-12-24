"""Native local symmetric roll indentation, not a continuous rolling pass.

Sequential thermal preconditioning and finite-strain mechanical contact, no
rotation/feed, friction, plastic heating, thermal feedback or material calibration.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from .advanced_mechanics import _cells, _matched, _nodes, _set, read_coupon_integration_peeq
from .industrial_geometry import validate_hex

CASE_NAME = "metal_rolling_bite"
FIELDS = {"temperature_k": "K", "uz": "m", "equivalent_plastic_strain": "1", "sigma_zz": "Pa"}
LIMIT = (
    "Symmetric localized quasistatic curved roll indentation, sequential through-thickness "
    "thermal preconditioning and finite-strain plastic contact. No rotation, feed, friction, "
    "plastic dissipation heating, thermal expansion or validated constitutive data; not a rolling mill prediction."
)


def mesh_grid(grid):
    ids = np.arange(grid.size // 3).reshape(grid.shape[:-1])
    nx, ny, nz = np.array(ids.shape) - 1
    cells = [
        [
            ids[i, j, k],
            ids[i + 1, j, k],
            ids[i + 1, j + 1, k],
            ids[i, j + 1, k],
            ids[i, j, k + 1],
            ids[i + 1, j, k + 1],
            ids[i + 1, j + 1, k + 1],
            ids[i, j + 1, k + 1],
        ]
        for i in range(nx)
        for j in range(ny)
        for k in range(nz)
    ]
    return validate_hex(grid.reshape(-1, 3), cells), ids + 1


def geometry(g, resolution=(12, 2, 4)):
    """Positive octant roll/strip meshes, with actual circular tool curvature."""
    L, W, H, R = (
        g[k] for k in ("half_length_m", "half_width_m", "half_thickness_m", "roll_radius_m")
    )
    nx, ny, nz = resolution
    if min(L, W, H, R) <= 0 or L >= R or min(resolution) < 1:
        raise ValueError("invalid roll/strip geometry")
    x = np.linspace(0, L, nx + 1)
    y = np.linspace(0, W, ny + 1)
    z = np.linspace(0, H, nz + 1)
    strip, si = mesh_grid(np.stack(np.meshgrid(x, y, z, indexing="ij"), axis=-1))
    gap = 0.001 * H
    roll_base = H + gap + R - np.sqrt(R**2 - x**2)
    grid = np.stack(np.meshgrid(x, y, np.linspace(0, 0.3 * H, 2), indexing="ij"), axis=-1)
    grid[..., 2] += roll_base[:, None, None]
    roll, ri = mesh_grid(grid)
    return strip, si, roll, ri, gap


def element_faces(mesh, node_ids, offset=0):
    from pinneapple_simulation.external_solvers.calculix.contact.mesh import FACES

    ids = set(np.ravel(node_ids).tolist())
    return [
        f"{i + offset + 1}, S{k}"
        for i, row in enumerate(mesh.cells)
        for k, loc in FACES.items()
        if set((row[list(loc)] + 1).tolist()) <= ids
    ]


def thermal_deck(g, o, resolution=(12, 2, 4)):
    strip, si, _, _, _ = geometry(g, resolution)
    faces = element_faces(strip, si[:, :, -1])
    return (
        "\n".join(
            [
                "*HEADING",
                "Symmetric steel strip thermal preconditioning",
                "*NODE",
                *_nodes(strip),
                "*ELEMENT, TYPE=DC3D8, ELSET=STRIP",
                *_cells(strip),
                "*NSET, NSET=ALLSTRIP",
                *_set(np.arange(1, len(strip.nodes) + 1)),
                "*MATERIAL, NAME=STEEL",
                "*DENSITY",
                "7800",
                "*SPECIFIC HEAT",
                "600",
                "*CONDUCTIVITY",
                "35",
                "*SOLID SECTION, ELSET=STRIP, MATERIAL=STEEL",
                "*INITIAL CONDITIONS, TYPE=TEMPERATURE",
                f"ALLSTRIP, {o['initial_temperature_k']}",
                "*STEP, INC=1000",
                "*HEAT TRANSFER",
                f"{o['cooling_duration_s'] / 20:.12g}, {o['cooling_duration_s']:.12g}, 1e-8, {o['cooling_duration_s'] / 20:.12g}",
                "*FILM",
                *[
                    f"{f.replace('S', 'F')}, {o['roll_temperature_k']}, {o['heat_transfer_w_m2k']}"
                    for f in faces
                ],
                "*NODE FILE, FREQUENCY=1",
                "NT",
                "*EL FILE, FREQUENCY=1",
                "HFL",
                "*END STEP",
            ]
        )
        + "\n"
    )


def mechanical_deck(g, o, temperature, resolution=(12, 2, 4)):
    strip, si, roll, ri, gap = geometry(g, resolution)
    n = len(strip.nodes)
    e = len(strip.cells)
    T = np.asarray(temperature, dtype=float)
    if T.shape != (n,) or not np.isfinite(T).all():
        raise ValueError("invalid node temperatures")
    d = g["half_thickness_m"] * o["reduction_fraction"] + gap
    plastic = []
    elastic = []
    # Illustrative isotropic J2 material with temperature-dependent hardening.
    for temp, E, yield_, hard in (
        (300, 200e9, 300e6, 600e6),
        (700, 150e9, 180e6, 400e6),
        (1200, 85e9, 70e6, 180e6),
        (1500, 40e9, 25e6, 80e6),
    ):
        elastic.append(f"{E:.12g}, .3, {temp}")
        plastic.extend(
            f"{yield_ + hard * strain:.12g}, {strain}, {temp}"
            for strain in (0, 0.05, 0.15, 0.40, 1.0)
        )
    support = ["XSYM, 1, 1, 0", "YSYM, 2, 2, 0", "ZSYM, 3, 3, 0", "ROLL, 1, 2, 0"]
    lines = [
        "*HEADING",
        "Civil symmetric localized curved work-roll indentation",
        "*NODE",
        *_nodes(strip),
        *_nodes(roll, n),
        "*ELEMENT, TYPE=C3D8, ELSET=COUPON",
        *_cells(strip),
        "*ELEMENT, TYPE=C3D8, ELSET=TOOL",
        *_cells(roll, n, e),
        "*NSET, NSET=XSYM",
        *_set(si[0, :, :].ravel()),
        "*NSET, NSET=YSYM",
        *_set(si[:, 0, :].ravel()),
        "*NSET, NSET=ZSYM",
        *_set(si[:, :, 0].ravel()),
        "*NSET, NSET=ROLL",
        *_set(ri.ravel() + n),
        "*MATERIAL, NAME=STEEL",
        "*ELASTIC",
        *elastic,
        "*PLASTIC, HARDENING=ISOTROPIC",
        *plastic,
        "*MATERIAL, NAME=RIGIDTOOL",
        "*ELASTIC",
        "210e9, .3",
        "*SOLID SECTION, ELSET=COUPON, MATERIAL=STEEL",
        "*SOLID SECTION, ELSET=TOOL, MATERIAL=RIGIDTOOL",
        "*SURFACE, NAME=MASTER, TYPE=ELEMENT",
        *element_faces(roll, ri[:, :, 0], e),
        "*SURFACE, NAME=SLAVE, TYPE=ELEMENT",
        *element_faces(strip, si[:, :, -1]),
        "*SURFACE INTERACTION, NAME=LAW",
        "*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR",
        "2e13",
        "*CONTACT PAIR, INTERACTION=LAW, TYPE=SURFACE TO SURFACE",
        "SLAVE, MASTER",
        "*INITIAL CONDITIONS, TYPE=TEMPERATURE",
        *[f"{i + 1}, {t:.12g}" for i, t in enumerate(T)],
        f"ROLL, {o['roll_temperature_k']}",
        "*BOUNDARY",
        *support,
        "*STEP, NLGEOM, INC=1000",
        "*STATIC",
        ".025, 1., 1e-8, .05",
        "*BOUNDARY",
        f"ROLL, 3, 3, {-d:.12g}",
        "*TEMPERATURE",
        *[f"{i + 1}, {t:.12g}" for i, t in enumerate(T)],
        f"ROLL, {o['roll_temperature_k']}",
        "*NODE FILE, FREQUENCY=1",
        "U, RF",
        "*EL FILE, FREQUENCY=1",
        "S, PE",
        "*EL PRINT, ELSET=COUPON, FREQUENCY=1",
        "PEEQ",
        "*CONTACT FILE, FREQUENCY=1",
        "CDISP, CSTRESS",
        "*END STEP",
    ]
    return "\n".join(lines) + "\n", d


def energy_residual(strip, si, g, o, time, temps):
    """Integrate actual film flux and sensible inventory; trapezoid time quadrature."""
    if temps.shape != (len(time), len(strip.nodes)) or not np.isfinite(temps).all():
        raise ValueError("incomplete thermal history")
    energy = (temps[:, strip.cells].mean(2) * strip.volumes).sum(1) * 7800 * 600
    top = si[:, :, -1] - 1
    quads = np.asarray(
        [
            [top[i, j], top[i + 1, j], top[i + 1, j + 1], top[i, j + 1]]
            for i in range(top.shape[0] - 1)
            for j in range(top.shape[1] - 1)
        ]
    )
    area = g["half_length_m"] * g["half_width_m"] / len(quads)
    heat = (
        (temps[:, quads].mean(2) - o["roll_temperature_k"]).sum(1) * area * o["heat_transfer_w_m2k"]
    )
    flux = np.r_[0.0, np.cumsum(np.diff(time) * 0.5 * (heat[:-1] + heat[1:]))]
    return float(np.max(abs(energy - energy[0] + flux)) / max(flux[-1], 1e-12))


def audit_native_ledger(path, g, o, query, target):
    strip, si, _, _, gap = geometry(g)
    with np.load(path, allow_pickle=False) as a:
        t = a["thermal_time_s"]
        temp = a["thermal_temperature_k"]
        u = a["nodal_displacement_m"]
        f = a["nodal_force_n"]
        gp = a["peeq_integration"]
        cp = a["nodal_contact_pressure_pa"]
        stress = a["nodal_stress_pa"]
        reported = a["contact_reported"]
        components = a["stress_components"]
        if not np.allclose(a["query_m"], query, rtol=1e-6, atol=1e-8) or not np.allclose(
            a["target"], target, rtol=1e-7, atol=1e-7
        ):
            raise ValueError("misaligned roll-bite archive")
        if (
            not all(np.isfinite(v).all() for v in (u, f, gp, cp, stress))
            or gp.min() < 0
            or gp[-1].max() <= 0
            or cp.max() <= 0
        ):
            raise ValueError("inadmissible native fields")
        n = len(strip.nodes)
        if (
            t.ndim != 1
            or not np.isfinite(t).all()
            or not np.all(np.diff(t) > 0)
            or t[0] != 0
            or not np.isclose(t[-1], o["cooling_duration_s"], rtol=1e-5)
            or temp.shape != (len(t), n)
            or not np.isfinite(temp).all()
            or not np.allclose(temp[0], o["initial_temperature_k"])
            or (temp[-1] < o["roll_temperature_k"] - 1e-3).any()
            or (
                temp[-1]
                > o["initial_temperature_k"]
                + 0.002 * (o["initial_temperature_k"] - o["roll_temperature_k"])
            ).any()
            or cp.shape != (n,)
            or reported.shape != (n,)
            or reported.dtype != np.bool_
            or np.any(cp[~reported] != 0)
            or not np.any(cp[reported] > 0)
        ):
            raise ValueError("invalid native thermal or sparse contact history")
        if list(components).count("SZZ") != 1:
            raise ValueError("missing native normal stress component")
        expected_query = strip.nodes[strip.cells].mean(1)
        expected_target = np.column_stack(
            (
                temp[-1, strip.cells].mean(1),
                u[:n, 2][strip.cells].mean(1),
                gp[-1].mean(1),
                stress[:, list(components).index("SZZ")][strip.cells].mean(1),
            )
        )
        if not np.allclose(query, expected_query, rtol=1e-6, atol=1e-8) or not np.allclose(
            target, expected_target, rtol=1e-6, atol=1e-7
        ):
            raise ValueError("native roll-bite target reconstruction mismatch")
        if not np.allclose(
            u[n:, 2], -(gap + g["half_thickness_m"] * o["reduction_fraction"]), rtol=2e-4, atol=1e-9
        ):
            raise ValueError("native roll displacement mismatch")
        validate_hex(strip.nodes + u[:n], strip.cells)
        force = f[n:, 2].sum()
        if force >= 0:
            raise ValueError("invalid contact force sign")
        balance = float(abs(force + f[si[:, :, 0].ravel() - 1, 2].sum()) / max(abs(force), 1.0))
        return energy_residual(strip, si, g, o, t, temp), balance


def simulate_native(g, o, folder, resolution=(12, 2, 4)):
    from pinneapple_simulation.external_solvers.calculix.native import NativeCase, run_native_case

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    strip, si, roll, ri, gap = geometry(g, resolution)
    ids = np.arange(1, len(strip.nodes) + 1)
    thermal = run_native_case(
        NativeCase(thermal_deck(g, o, resolution), "SI", required_fields=("NDTEMP",)),
        folder / "thermal",
        timeout=180,
    )
    _matched(thermal, strip)
    therm_frames = [v for v in thermal.frd.fields if v.name == "NDTEMP"]
    therm_time = np.r_[0.0, [v.abscissa for v in therm_frames]]
    therm_temp = np.vstack(
        (
            np.full(len(ids), o["initial_temperature_k"]),
            [v.aligned(ids).ravel() for v in therm_frames],
        )
    )
    temp = therm_temp[-1]
    if not np.all(np.diff(therm_time) > 0) or not np.isclose(
        therm_time[-1], o["cooling_duration_s"], rtol=1e-5
    ):
        raise ValueError("thermal time incomplete")
    thermal_balance = energy_residual(strip, si, g, o, therm_time, therm_temp)
    if thermal_balance > 0.025:
        raise ValueError(f"native heat balance error {thermal_balance}")
    if not np.all(
        (temp >= o["roll_temperature_k"] - 1e-3)
        & (
            temp
            <= o["initial_temperature_k"]
            + 0.002 * (o["initial_temperature_k"] - o["roll_temperature_k"])
        )
    ):
        raise ValueError("native thermal maximum principle failed")
    if not temp[si[:, :, -1].ravel() - 1].mean() < temp[si[:, :, 0].ravel() - 1].mean():
        raise ValueError("native cooling direction failed")
    deck, d = mechanical_deck(g, o, temp, resolution)
    native = run_native_case(
        NativeCase(deck, "SI", required_fields=("DISP", "FORC", "STRESS", "PE", "CONTACT")),
        folder / "ccx",
        timeout=180,
    )
    _matched(native, strip, roll)
    all_ids = np.arange(1, len(strip.nodes) + len(roll.nodes) + 1)
    u = native.field("DISP").aligned(all_ids)
    f = native.field("FORC").aligned(all_ids)
    stress = native.field("STRESS").aligned(ids)
    contact = native.field("CONTACT")
    cp = contact.aligned(ids, require_complete=False)[:, contact.components.index("CPRESS")]
    contact_reported = np.isfinite(cp)
    cp = np.where(contact_reported, cp, 0.0)
    times = np.array([a.abscissa for a in native.frd.fields if a.name == "DISP"])
    gp = read_coupon_integration_peeq(
        (native.workdir / "job.dat").read_text(), len(strip.cells), times
    )
    tool_force = f[len(strip.nodes) :, 2].sum()
    support_force = f[si[:, :, 0].ravel() - 1, 2].sum()
    balance = abs(tool_force + support_force) / max(abs(tool_force), 1.0)
    if (
        not np.allclose(u[len(strip.nodes) :, 2], -d, rtol=2e-4, atol=1e-9)
        or not np.isclose(times[-1], 1.0)
        or gp[-1].max() <= 0
        or cp.max() <= 0
        or tool_force >= 0
        or balance > 0.03
    ):
        raise ValueError(
            f"native contact/plasticity/force screen failed: {tool_force=} {balance=} {cp.max()=}"
        )
    deformed = validate_hex(strip.nodes + u[: len(strip.nodes)], strip.cells)
    query = strip.nodes[strip.cells].mean(1)
    target = np.column_stack(
        (
            temp[strip.cells].mean(1),
            u[: len(strip.nodes), 2][strip.cells].mean(1),
            gp[-1].mean(1),
            stress[:, native.field("STRESS").components.index("SZZ")][strip.cells].mean(1),
        )
    )
    if not np.isfinite(target).all():
        raise ValueError("nonfinite native labels")
    strip.export(folder)
    roll.export(folder / "roll_geometry")
    deformed.export(folder / "deformed_strip")
    np.savez_compressed(
        folder / "native_fields.npz",
        query_m=query,
        target=target,
        node_temperature_k=temp,
        nodal_displacement_m=u,
        nodal_force_n=f,
        nodal_stress_pa=stress,
        nodal_contact_pressure_pa=cp,
        contact_reported=contact_reported,
        peeq_integration=gp,
        time=times,
        tool_force_n=tool_force,
        stress_components=np.asarray(native.field("STRESS").components),
        thermal_time_s=therm_time,
        thermal_temperature_k=therm_temp,
        thermal_balance_relative=thermal_balance,
        support_force_n=support_force,
        relative_force_residual=balance,
        assigned_tool_displacement_m=-d,
    )
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "solver": "CalculiX",
                "scope": LIMIT,
                "geometry_parameters": g,
                "operating_parameters": o,
                "thermal": thermal.manifest,
                "mechanical": native.manifest,
                "force_balance_relative": float(balance),
                "thermal_energy_balance_relative": thermal_balance,
                "quarter_tool_force_n": float(tool_force),
                "query": "Original strip element centres, nodal means and integration-point mean PEEQ",
                "production_approved": False,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    return strip, query, target


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Localized thermomechanical roll-bite",
        domain="civil metallurgy",
        fields=FIELDS,
        field_scale=(1000.0, 0.001, 0.1, 200e6),
        characteristic_length_m=0.04,
        geometry_params={
            "half_length_m": (0.025, 0.035),
            "half_width_m": (0.012, 0.018),
            "half_thickness_m": (0.004, 0.006),
            "roll_radius_m": (0.16, 0.25),
        },
        operating_params={
            "initial_temperature_k": (700.0, 1300.0),
            "roll_temperature_k": (300.0, 400.0),
            "cooling_duration_s": (0.1, 0.4),
            "heat_transfer_w_m2k": (3000.0, 7000.0),
            "reduction_fraction": (0.08, 0.15),
        },
        tolerance=0.2,
        reference={
            "name": "Native CalculiX DC3D8 + C3D8",
            "implements": "solver",
            "provenance": LIMIT,
            "licence": "Apache-2.0",
        },
    )

    def simulate(spec):
        p.validate_parameters(spec)
        if not re.fullmatch(r"custom-\d{7}", spec.label):
            raise ValueError("unsafe native label")
        m, q, t = simulate_native(spec.geometry, spec.operating, Path(native_dir) / spec.label)
        _, _, roll, _, _ = geometry(spec.geometry)
        return pp.lpm.case(
            spec,
            points=np.vstack((m.points, roll.points)),
            normals=np.vstack((m.normals, roll.normals)),
            query=q,
            target=t,
        )

    return p, simulate
