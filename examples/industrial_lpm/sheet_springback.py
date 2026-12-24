"""Civilian localized sheet bending with curved punch and free springback.

Clamped finite-width sheet; finite-strain quasi-static frictionless contact and
withdrawal on native CalculiX. Not die stamping, deep drawing or process
qualification; no anisotropy, friction, rate dependence, thinning failure,
temperature, residual material calibration or experimental validation.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from .advanced_mechanics import _cells, _matched, _nodes, _set, read_coupon_integration_peeq
from .industrial_geometry import validate_hex
from .rolling_bite import element_faces, mesh_grid

CASE_NAME = "sheet_punch_springback"
FIELDS = {
    "uz_loaded_m": "m",
    "uz_residual_m": "m",
    "equivalent_plastic_strain": "1",
    "sigma_xx": "Pa",
}
LIMIT = (
    "Localized finite-width clamped sheet bending, actual shaped punch, native nonlinear "
    "contact and complete tool withdrawal; no die or continuous press process, friction, "
    "material anisotropy, failure, experimental calibration or industrial qualification."
)


def geometry(g, resolution=(20, 3, 4)):
    L, W, H, R = (g[k] for k in ("length_m", "width_m", "thickness_m", "punch_radius_m"))
    nx, ny, nz = resolution
    if min(L, W, H, R) <= 0 or min(resolution) < 1 or 0.2 * L >= R:
        raise ValueError("invalid sheet/punch geometry")
    sheet, si = mesh_grid(
        np.stack(
            np.meshgrid(
                np.linspace(0, L, nx + 1),
                np.linspace(-W / 2, W / 2, ny + 1),
                np.linspace(-H / 2, H / 2, nz + 1),
                indexing="ij",
            ),
            axis=-1,
        )
    )
    centre = 0.85 * L
    # Curved bottom face across contact; tool wider than sheet, all its nodes translated.
    x = np.linspace(0.65 * L, 1.05 * L, max(8, nx // 2) + 1)
    y = np.linspace(-0.6 * W, 0.6 * W, ny + 1)
    gap = 0.03 * H
    z = H / 2 + gap + R - np.sqrt(R**2 - (x - centre) ** 2)
    grid = np.stack(np.meshgrid(x, y, [0, 0.3 * H], indexing="ij"), axis=-1)
    grid[..., 2] += z[:, None, None]
    punch, pi = mesh_grid(grid)
    return sheet, si, punch, pi, gap


def deck_for(g, o, resolution=(20, 3, 4)):
    sheet, si, punch, pi, gap = geometry(g, resolution)
    n = len(sheet.nodes)
    e = len(sheet.cells)
    E = o["young_modulus_pa"]
    ys = o["yield_stress_pa"]
    hard = o["hardening_modulus_pa"]
    d = g["length_m"] * o["punch_travel_fraction"] + gap
    if (
        min(E, ys, hard, d) <= 0
        or not 0 < o["poisson_ratio"] < 0.5
        or ys >= E
        or d >= 0.25 * g["length_m"]
    ):
        raise ValueError("invalid sheet material or travel")
    lines = [
        "*HEADING",
        "Civil clamped sheet curved-punch forming and withdrawal",
        "*NODE",
        *_nodes(sheet),
        *_nodes(punch, n),
        "*ELEMENT, TYPE=C3D8I, ELSET=COUPON",
        *_cells(sheet),
        "*ELEMENT, TYPE=C3D8, ELSET=TOOL",
        *_cells(punch, n, e),
        "*NSET, NSET=ROOT",
        *_set(si[0, :, :].ravel()),
        "*NSET, NSET=PUNCH",
        *_set(pi.ravel() + n),
        "*MATERIAL, NAME=SHEET",
        "*ELASTIC",
        f"{E:.12g}, {o['poisson_ratio']:.12g}",
        "*PLASTIC, HARDENING=ISOTROPIC",
        *[f"{ys + hard * s:.12g}, {s}" for s in (0.0, 0.03, 0.1, 0.4, 1.0)],
        "*MATERIAL, NAME=TOOL",
        "*ELASTIC",
        "210e9, .3",
        "*SOLID SECTION, ELSET=COUPON, MATERIAL=SHEET",
        "*SOLID SECTION, ELSET=TOOL, MATERIAL=TOOL",
        "*SURFACE, NAME=MASTER, TYPE=ELEMENT",
        *element_faces(punch, pi[:, :, 0], e),
        "*SURFACE, NAME=SLAVE, TYPE=ELEMENT",
        *element_faces(sheet, si[:, :, -1]),
        "*SURFACE INTERACTION, NAME=LAW",
        "*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR",
        f"{E / g['thickness_m'] * 2:.12g}",
        "*CONTACT PAIR, INTERACTION=LAW, TYPE=SURFACE TO SURFACE",
        "SLAVE, MASTER",
        "*BOUNDARY",
        "ROOT, 1, 3, 0",
        "PUNCH, 1, 2, 0",
        "*STEP, NLGEOM, INC=1000",
        "*STATIC",
        ".025, 1., 1e-8, .05",
        "*BOUNDARY",
        f"PUNCH, 3, 3, {-d:.12g}",
        "*NODE FILE, FREQUENCY=1",
        "U, RF",
        "*EL FILE, FREQUENCY=1",
        "S, PE",
        "*EL PRINT, ELSET=COUPON, FREQUENCY=1",
        "PEEQ",
        "*CONTACT FILE, FREQUENCY=1",
        "CDISP, CSTRESS",
        "*END STEP",
        "*STEP, NLGEOM, INC=1000",
        "*STATIC",
        ".025, 1., 1e-8, .05",
        "*BOUNDARY",
        "PUNCH, 3, 3, 0",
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


def audit_reactions(mesh, punch, root, u, f, peak):
    """Balance actual reactions and moments on the exposed constrained nodes."""
    n = len(mesh.nodes)
    nodes = np.vstack((mesh.nodes, punch.nodes))
    constraints = np.r_[root - 1, np.arange(n, len(nodes))]
    peak_force = f[peak, n:].sum(0)
    force_scale = np.linalg.norm(peak_force)
    p = nodes[None, :, :] + u
    reaction = f[:, constraints]
    combined_force = reaction.sum(1)
    combined_moment = np.cross(p[:, constraints], reaction).sum(1)
    length = np.ptp(mesh.nodes[:, 0])
    force_error = float(np.max(np.linalg.norm(combined_force, axis=1)) / max(force_scale, 1.0))
    moment_error = float(
        np.max(np.linalg.norm(combined_moment, axis=1)) / max(force_scale * length, 1e-12)
    )
    release_force = float(np.linalg.norm(f[-1, n:].sum(0)) / max(force_scale, 1.0))
    return force_error, moment_error, release_force, peak_force


def simulate_native(g, o, folder, resolution=(20, 3, 4)):
    from pinneapple_simulation.external_solvers.calculix.native import NativeCase, run_native_case

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    mesh, si, punch, pi, gap = geometry(g, resolution)
    deck, d = deck_for(g, o, resolution)
    native = run_native_case(
        NativeCase(deck, "SI", required_fields=("DISP", "FORC", "STRESS", "PE", "CONTACT")),
        folder / "ccx",
        timeout=240,
    )
    _matched(native, mesh, punch)
    n = len(mesh.nodes)
    ids = np.arange(1, n + 1)
    all_ids = np.arange(1, n + len(punch.nodes) + 1)
    disp = [v for v in native.frd.fields if v.name == "DISP"]
    times = np.array([v.abscissa for v in disp])
    if np.any(np.diff(times) <= 0) or not np.isclose(times[-1], 2.0):
        raise ValueError("native loading/release history incomplete")
    peak = np.argmin(abs(times - 1.0))
    if not np.isclose(times[peak], 1.0):
        raise ValueError("peak forming frame missing")
    u = np.stack([v.aligned(all_ids) for v in disp])
    rf = [v for v in native.frd.fields if v.name == "FORC"]
    if len(rf) != len(times) or not np.allclose([v.abscissa for v in rf], times, rtol=6e-6):
        raise ValueError("native reaction frames not aligned")
    f = np.stack([v.aligned(all_ids) for v in rf])
    stress = native.field("STRESS")
    stress_values = stress.aligned(ids)
    contacts = [v for v in native.frd.fields if v.name == "CONTACT"]
    if not contacts:
        raise ValueError("no contact data")
    contact_time = np.array([v.abscissa for v in contacts])
    cpeak = np.argmin(abs(contact_time - 1.0))
    if not np.isclose(contact_time[cpeak], 1.0):
        raise ValueError("missing native peak contact")
    cp = contacts[cpeak].aligned(ids, require_complete=False)[
        :, contacts[cpeak].components.index("CPRESS")
    ]
    reported = np.isfinite(cp)
    cp = np.where(reported, cp, 0.0)
    gp = read_coupon_integration_peeq(
        (native.workdir / "job.dat").read_text(), len(mesh.cells), times
    )
    root = si[0].ravel()
    force, moment, release, peak_force = audit_reactions(mesh, punch, root, u, f, peak)
    tip = si[-1].ravel() - 1
    loaded = float(u[peak, tip, 2].mean())
    residual = float(u[-1, tip, 2].mean())
    if (
        not np.allclose(u[peak, n:, 2], -d, rtol=1e-4, atol=1e-9)
        or not np.allclose(u[-1, n:, 2], 0.0, atol=1e-9)
        or not loaded < residual < 0
        or cp.max() <= 0
        or gp[-1].max() <= 0
        or peak_force[2] >= 0
        or max(force, moment, release) > 0.03
        or punch.nodes[:, 2].min() <= (mesh.nodes + u[-1, :n])[:, 2].max()
    ):
        raise ValueError(
            f"native forming screen rejected: {force=} {moment=} {release=} {peak_force=} {loaded=} {residual=}"
        )
    mesh.export(folder)
    punch.export(folder / "punch_geometry")
    validate_hex(mesh.nodes + u[peak, :n], mesh.cells).export(folder / "loaded_sheet")
    validate_hex(mesh.nodes + u[-1, :n], mesh.cells).export(folder / "released_sheet")
    query = mesh.nodes[mesh.cells].mean(1)
    target = np.column_stack(
        (
            u[peak, :n, 2][mesh.cells].mean(1),
            u[-1, :n, 2][mesh.cells].mean(1),
            gp[-1].mean(1),
            stress_values[:, stress.components.index("SXX")][mesh.cells].mean(1),
        )
    )
    if not np.isfinite(target).all():
        raise ValueError("invalid native fields")
    np.savez_compressed(
        folder / "native_fields.npz",
        time=times,
        peak_index=peak,
        query_m=query,
        target=target,
        displacement_m=u,
        reaction_n=f,
        integration_peeq=gp,
        nodal_stress_pa=stress_values,
        stress_components=np.array(stress.components),
        peak_contact_pressure_pa=cp,
        contact_reported=reported,
    )
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "solver": "CalculiX",
                "scope": LIMIT,
                "native": native.manifest,
                "geometry": g,
                "operating": o,
                "peak_punch_force_n": peak_force.tolist(),
                "force_residual": force,
                "moment_residual": moment,
                "release_force_relative": release,
                "loaded_tip_displacement_m": loaded,
                "residual_tip_displacement_m": residual,
                "springback_fraction": (residual - loaded) / (-loaded),
                "query": "Unloaded initial sheet cell centres; displacement/stress nodal shape-function centres, arithmetic mean of eight integration PEEQ values",
                "production_approved": False,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    return mesh, query, target


def audit_native(path, g, o, query, target):
    """Replay screens on saved histories; derive targets rather than trusting cached labels."""
    mesh, si, punch, _, gap = geometry(g)
    n = len(mesh.nodes)
    with np.load(path, allow_pickle=False) as a:
        t = a["time"]
        peak = int(a["peak_index"])
        u = a["displacement_m"]
        f = a["reaction_n"]
        gp = a["integration_peeq"]
        stress = a["nodal_stress_pa"]
        components = list(a["stress_components"])
        cp = a["peak_contact_pressure_pa"]
        reported = a["contact_reported"]
        if (
            t.ndim != 1
            or not np.isfinite(t).all()
            or np.any(np.diff(t) <= 0)
            or not 0 <= peak < len(t) - 1
            or not np.isclose(t[peak], 1.0)
            or not np.isclose(t[-1], 2.0)
            or not all(np.isfinite(v).all() for v in (u, f, gp, stress, cp))
            or u.shape != f.shape
            or u.shape != (len(t), n + len(punch.nodes), 3)
            or gp.shape != (len(t), len(mesh.cells), 8)
            or gp.min() < 0
            or gp[-1].max() <= 0
            or np.any(np.diff(gp, axis=0) < -1e-8)
            or cp.shape != (n,)
            or reported.shape != (n,)
            or reported.dtype != np.bool_
            or np.any(cp[~reported] != 0)
            or not np.any(cp[reported] > 0)
            or components.count("SXX") != 1
        ):
            raise ValueError("invalid native mechanical/contact histories")
        d = g["length_m"] * o["punch_travel_fraction"] + gap
        if not np.allclose(u[peak, n:, 2], -d, rtol=1e-4, atol=1e-9) or not np.allclose(
            u[-1, n:, 2], 0.0, atol=1e-9
        ):
            raise ValueError("native tool motion mismatch")
        validate_hex(mesh.nodes + u[peak, :n], mesh.cells)
        validate_hex(mesh.nodes + u[-1, :n], mesh.cells)
        if punch.nodes[:, 2].min() <= (mesh.nodes + u[-1, :n])[:, 2].max():
            raise ValueError("native withdrawal clearance absent")
        tip = si[-1].ravel() - 1
        if not u[peak, tip, 2].mean() < u[-1, tip, 2].mean() < 0:
            raise ValueError("native residual springback outside scope")
        expected_q = mesh.nodes[mesh.cells].mean(1)
        expected_t = np.column_stack(
            (
                u[peak, :n, 2][mesh.cells].mean(1),
                u[-1, :n, 2][mesh.cells].mean(1),
                gp[-1].mean(1),
                stress[:, components.index("SXX")][mesh.cells].mean(1),
            )
        )
        if not np.allclose(query, expected_q, rtol=1e-6, atol=1e-8) or not np.allclose(
            target, expected_t, rtol=1e-6, atol=1e-7
        ):
            raise ValueError("native sheet target reconstruction mismatch")
        force, moment, release, peak_force = audit_reactions(mesh, punch, si[0].ravel(), u, f, peak)
        if peak_force[2] >= 0:
            raise ValueError("invalid compression force sign")
        return force, moment, release


def elastic_cantilever_reference(g, o, folder):
    """Independent native linear solid cantilever vs Euler–Bernoulli tip deflection.

    Validation of basic mesh/elastic bending, not of nonlinear punch forming.
    Uniform nodal free-tip load .5 N; small-strain comparison for slender sheet.
    """
    from pinneapple_simulation.external_solvers.calculix.native import NativeCase, run_native_case

    mesh, si, _, _, _ = geometry(g)
    tip = si[-1].ravel()
    root = si[0].ravel()
    force = 0.5
    E = o["young_modulus_pa"]
    nu = o["poisson_ratio"]
    deck = (
        "\n".join(
            [
                "*HEADING",
                "Elastic sheet cantilever reference",
                "*NODE",
                *_nodes(mesh),
                "*ELEMENT, TYPE=C3D8I, ELSET=STRIP",
                *_cells(mesh),
                "*NSET, NSET=ROOT",
                *_set(root),
                "*MATERIAL, NAME=MAT",
                "*ELASTIC",
                f"{E}, {nu}",
                "*SOLID SECTION, ELSET=STRIP, MATERIAL=MAT",
                "*BOUNDARY",
                "ROOT, 1, 3, 0",
                "*STEP",
                "*STATIC",
                "1., 1.",
                "*CLOAD",
                *[f"{i}, 3, {-force / len(tip):.12g}" for i in tip],
                "*NODE FILE",
                "U, RF",
                "*END STEP",
            ]
        )
        + "\n"
    )
    r = run_native_case(
        NativeCase(deck, "SI", required_fields=("DISP", "FORC")), Path(folder), timeout=60
    )
    _matched(r, mesh)
    actual = float(r.field("DISP").aligned(tip)[:, 2].mean())
    expected = -force * g["length_m"] ** 3 / (3 * E * (g["width_m"] * g["thickness_m"] ** 3 / 12))
    error = abs(actual - expected) / abs(expected)
    return actual, expected, error


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Local sheet bending and springback",
        domain="civil metal forming",
        fields=FIELDS,
        field_scale=(0.005, 0.005, 0.02, 250e6),
        characteristic_length_m=0.04,
        geometry_params={
            "length_m": (0.035, 0.045),
            "width_m": (0.010, 0.014),
            "thickness_m": (0.0018, 0.0024),
            "punch_radius_m": (0.014, 0.020),
        },
        operating_params={
            "young_modulus_pa": (185e9, 210e9),
            "poisson_ratio": (0.27, 0.32),
            "yield_stress_pa": (250e6, 350e6),
            "hardening_modulus_pa": (700e6, 1.5e9),
            "punch_travel_fraction": (0.075, 0.10),
        },
        tolerance=0.20,
        reference={
            "name": "Native CalculiX finite-strain contact and release",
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
        _, _, tool, _, _ = geometry(spec.geometry)
        return pp.lpm.case(
            spec,
            points=np.vstack((m.points, tool.points)),
            normals=np.vstack((m.normals, tool.normals)),
            query=q,
            target=t,
        )

    return p, simulate
