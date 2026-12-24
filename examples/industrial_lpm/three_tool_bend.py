"""Native civilian three-tool sheet bending and free unloading."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from .advanced_mechanics import _cells, _nodes, _set, read_coupon_integration_peeq
from .industrial_geometry import validate_hex
from .rolling_bite import element_faces, mesh_grid

CASE_NAME = "sheet_three_tool_bending"
FRICTIONLESS_CASE = "sheet_three_tool_bending_frictionless"
FIELDS = {
    "uz_loaded_m": "m",
    "uz_residual_m": "m",
    "equivalent_plastic_strain": "1",
    "sigma_xx": "Pa",
}
LIMIT = (
    "Three-dimensional symmetric flat sheet across two rounded lower supports and a curved upper punch; "
    "native quasi-static finite-strain elastoplastic contact and complete withdrawal; weak vertical datum "
    "spring (reported and checked negligible), ideal rigid tool surfaces, no die cavity/deep drawing, "
    "anisotropy, fracture, rate/temperature effects, or material/plant calibration."
)
DEFAULT_RESOLUTION = (24, 2, 4)
DEFAULT_DT = 0.05
DATUM_K = 100.0


def geometry(g, resolution=DEFAULT_RESOLUTION):
    L, W, H, R, Rs, span = (
        float(g[k])
        for k in (
            "length_m",
            "width_m",
            "thickness_m",
            "punch_radius_m",
            "support_radius_m",
            "support_span_m",
        )
    )
    nx, ny, nz = resolution
    if (
        min(L, W, H, R, Rs, span) <= 0
        or not 0.4 * L < span < 0.85 * L
        or nx < 12
        or ny < 2
        or nz < 2
        or nx % 2
        or ny % 2
    ):
        raise ValueError("invalid bend geometry/resolution")
    s, si = mesh_grid(
        np.stack(
            np.meshgrid(
                np.linspace(-L / 2, L / 2, nx + 1),
                np.linspace(-W / 2, W / 2, ny + 1),
                np.linspace(-H / 2, H / 2, nz + 1),
                indexing="ij",
            ),
            axis=-1,
        )
    )

    def tool(cx, r, upper):
        half = min(0.62 * r, 0.18 * L)
        xt = np.linspace(cx - half, cx + half, max(12, nx // 2) + 1)
        yt = np.linspace(-0.65 * W, 0.65 * W, ny + 1)
        rise = r - np.sqrt(r * r - (xt - cx) ** 2)
        # Lower tool nominally tangent; small upper initial gap.
        face = (H / 2 + 0.025 * H + rise) if upper else (-H / 2 - rise)
        grid = np.stack(np.meshgrid(xt, yt, [0.0, 0.45 * H], indexing="ij"), axis=-1)
        grid[..., 2] += face[:, None, None] - (0.0 if upper else 0.45 * H)
        return mesh_grid(grid)

    punch, pi = tool(0, R, True)
    left, li = tool(-span / 2, Rs, False)
    right, ri = tool(span / 2, Rs, False)
    return s, si, (punch, left, right), (pi, li, ri)


def deck_for(g, o, resolution=DEFAULT_RESOLUTION, dt=DEFAULT_DT):
    s, si, tools, indices = geometry(g, resolution)
    E, nu, ys, hard, mu = (
        o[k]
        for k in (
            "young_modulus_pa",
            "poisson_ratio",
            "yield_stress_pa",
            "hardening_modulus_pa",
            "friction",
        )
    )
    H = g["thickness_m"]
    d = 0.025 * H + g["support_span_m"] * o["punch_travel_fraction"]
    if not (
        0 < ys < E
        and hard > 0
        and 0 < nu < 0.5
        and 0 <= mu <= 0.2
        and 0.005 <= dt <= 0.1
        and 0 < d < 0.2 * g["support_span_m"]
    ):
        raise ValueError("invalid material, contact or time parameters")
    offsets = np.cumsum([len(s.nodes), *[len(t.nodes) for t in tools]])
    es = np.cumsum([len(s.cells), *[len(t.cells) for t in tools]])
    anchor = int(si[len(si) // 2, si.shape[1] // 2, 0])
    lines = [
        "*HEADING",
        "Civil three-tool forming with separate die supports and free unloading",
        "*NODE",
        *_nodes(s),
    ]
    for i, t in enumerate(tools):
        lines.extend(_nodes(t, int(offsets[i])))
    lines.extend(["*ELEMENT, TYPE=C3D8I, ELSET=COUPON", *_cells(s)])
    for i, t in enumerate(tools):
        lines.extend(
            [f"*ELEMENT, TYPE=C3D8, ELSET=TOOL{i}", *_cells(t, int(offsets[i]), int(es[i]))]
        )
    lines.extend(
        [
            "*ELEMENT, TYPE=SPRING1, ELSET=DATUM",
            f"{es[-1] + 1}, {anchor}",
            "*SPRING, ELSET=DATUM",
            "3",
            str(DATUM_K),
            "*NSET, NSET=XSYM",
            *_set(si[si.shape[0] // 2].ravel()),
            "*NSET, NSET=YSYM",
            *_set(si[:, si.shape[1] // 2, :].ravel()),
        ]
    )
    for i, idx in enumerate(indices):
        lines.extend([f"*NSET, NSET=T{i}", *_set(idx.ravel() + offsets[i])])
    lines.extend(
        [
            "*MATERIAL, NAME=MAT",
            "*ELASTIC",
            f"{E}, {nu}",
            "*PLASTIC, HARDENING=ISOTROPIC",
            *[f"{ys + hard * x}, {x}" for x in (0.0, 0.01, 0.03, 0.1, 0.4, 1.0)],
            "*MATERIAL, NAME=RIGID",
            "*ELASTIC",
            "210e9, .3",
            "*SOLID SECTION, ELSET=COUPON, MATERIAL=MAT",
        ]
    )
    for i in range(3):
        lines.extend(
            [
                f"*SOLID SECTION, ELSET=TOOL{i}, MATERIAL=RIGID",
                f"*SURFACE, NAME=M{i}, TYPE=ELEMENT",
                *element_faces(tools[i], indices[i][:, :, 0 if i == 0 else -1], int(es[i])),
            ]
        )
    lines.extend(
        [
            "*SURFACE, NAME=TOP, TYPE=ELEMENT",
            *element_faces(s, si[:, :, -1]),
            "*SURFACE, NAME=BOTTOM, TYPE=ELEMENT",
            *element_faces(s, si[:, :, 0]),
            "*SURFACE INTERACTION, NAME=LAW",
            "*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR",
            f"{2 * E / H:.12g}",
        ]
    )
    if mu > 0:
        lines.extend(["*FRICTION", f"{mu}, 2e12"])
    for slave, master in (("TOP", "M0"), ("BOTTOM", "M1"), ("BOTTOM", "M2")):
        lines.extend(
            ["*CONTACT PAIR, INTERACTION=LAW, TYPE=SURFACE TO SURFACE", f"{slave}, {master}"]
        )
    lines.extend(
        ["*BOUNDARY", "XSYM, 1, 1, 0", "YSYM, 2, 2, 0", "T0, 1, 2, 0", "T1, 1, 2, 0", "T2, 1, 2, 0"]
    )
    outputs = [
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
    for punch, die in ((-d, 0.0), (0.0, 0.0), (0.0, -4 * H)):
        lines.extend(
            [
                "*STEP, NLGEOM, INC=1000",
                "*STATIC",
                f"{dt}, 1., 1e-8, {dt}",
                "*BOUNDARY",
                f"T0, 3, 3, {punch:.12g}",
                f"T1, 3, 3, {die:.12g}",
                f"T2, 3, 3, {die:.12g}",
                *outputs,
            ]
        )
    return "\n".join(lines) + "\n", d, anchor


def _native_fields(g, o, folder, resolution, dt):
    from pinneapple_simulation.external_solvers.calculix.native import NativeCase, run_native_case

    s, si, tools, indices = geometry(g, resolution)
    deck, d, anchor = deck_for(g, o, resolution, dt)
    r = run_native_case(
        NativeCase(deck, "SI", required_fields=("DISP", "FORC", "STRESS", "PE", "CONTACT")),
        folder / "ccx",
        timeout=480,
    )
    xyz = np.vstack([s.nodes, *[t.nodes for t in tools]])
    ids = np.arange(1, len(xyz) + 1)
    if not np.array_equal(np.sort(r.frd.node_ids), ids) or not np.allclose(
        r.frd.coordinates, xyz[r.frd.node_ids - 1], rtol=8e-6, atol=1e-8
    ):
        raise ValueError("native forming coordinates mismatch")
    n = len(s.nodes)
    expected_cells = []
    offset = 0
    for mesh in (s, *tools):
        expected_cells.extend(tuple(sorted(row + offset + 1)) for row in mesh.cells)
        offset += len(mesh.nodes)
    actual_cells = {tuple(sorted(e.node_ids)) for e in r.frd.elements if len(e.node_ids) == 8}
    if actual_cells != set(expected_cells):
        raise ValueError("native forming hex topology mismatch")
    disp = [x for x in r.frd.fields if x.name == "DISP"]
    force = [x for x in r.frd.fields if x.name == "FORC"]
    t = np.array([x.abscissa for x in disp])
    if len(force) != len(t) or not np.allclose([x.abscissa for x in force], t, rtol=6e-6):
        raise ValueError("native force timing mismatch")
    u = np.stack([x.aligned(ids) for x in disp])
    f = np.stack([x.aligned(ids) for x in force])
    peak = int(np.argmin(abs(t - 1)))
    contacts = [x for x in r.frd.fields if x.name == "CONTACT"]
    c = contacts[np.argmin(abs(np.array([x.abscissa for x in contacts]) - 1))]
    if not np.isclose(c.abscissa, 1.0):
        raise ValueError("native peak contact missing")
    cp = c.aligned(ids[:n], require_complete=False)[:, c.components.index("CPRESS")]
    reported = np.isfinite(cp)
    cp = np.where(reported, cp, 0.0)
    last = contacts[-1]
    if not np.isclose(last.abscissa, t[-1]):
        raise ValueError("native final contact frame missing")
    final_cp = last.aligned(ids[:n], require_complete=False)[:, last.components.index("CPRESS")]
    final_reported = np.isfinite(final_cp)
    final_cp = np.where(final_reported, final_cp, 0.0)
    stress = r.field("STRESS")
    st = stress.aligned(ids[:n])
    gp = read_coupon_integration_peeq((r.workdir / "job.dat").read_text(), len(s.cells), t)
    archive = dict(
        time=t,
        peak_index=peak,
        displacement_m=u,
        reaction_n=f,
        integration_peeq=gp,
        nodal_stress_pa=st,
        stress_components=np.array(stress.components),
        peak_contact_pressure_pa=cp,
        contact_reported=reported,
        resolution=np.asarray(resolution),
        dt=np.array(dt),
        final_contact_pressure_pa=final_cp,
        final_contact_reported=final_reported,
    )
    return s, si, tools, indices, archive, r.manifest


def replay(g, o, a):
    res = tuple(map(int, a["resolution"]))
    dt = float(a["dt"])
    s, si, tools, indices = geometry(g, res)
    _, d, anchor = deck_for(g, o, res, dt)
    n = len(s.nodes)
    ends = np.cumsum([n, *[len(x.nodes) for x in tools]])
    xyz = np.vstack([s.nodes, *[t.nodes for t in tools]])
    t = a["time"]
    p = int(a["peak_index"])
    u = a["displacement_m"]
    f = a["reaction_n"]
    gp = a["integration_peeq"]
    st = a["nodal_stress_pa"]
    cp = a["peak_contact_pressure_pa"]
    mask = a["contact_reported"]
    components = list(a["stress_components"])
    if (
        not np.isfinite(t).all()
        or np.any(np.diff(t) <= 0)
        or not 0 <= p < len(t) - 1
        or not np.isclose(t[p], 1)
        or not np.isclose(t[-1], 3)
        or u.shape != f.shape
        or u.shape != (len(t), len(xyz), 3)
        or gp.shape != (len(t), len(s.cells), 8)
        or cp.shape != (n,)
        or mask.shape != (n,)
        or mask.dtype != np.bool_
        or np.any(cp[~mask] != 0)
        or not all(np.isfinite(z).all() for z in (u, f, gp, cp, st))
        or gp.min() < 0
        or np.any(np.diff(gp, axis=0) < -1e-8)
        or gp[-1].max() <= 0
        or components.count("SXX") != 1
    ):
        raise ValueError("invalid native forming histories")
    for j, _tool in enumerate(tools):
        a0, b0 = ends[j : j + 2]
        v = u[:, a0:b0]
        expected = -d if j == 0 else 0
        final = 0 if j == 0 else -4 * g["thickness_m"]
        if not np.allclose(v[p, :, 2], expected, atol=1e-8, rtol=1e-5) or not np.allclose(
            v[-1, :, 2], final, atol=1e-8, rtol=1e-5
        ):
            raise ValueError("wrong native prescribed tool path")
    final_cp = a["final_contact_pressure_pa"]
    final_mask = a["final_contact_reported"]
    if (
        final_cp.shape != (n,)
        or final_mask.shape != (n,)
        or final_mask.dtype != np.bool_
        or not np.isfinite(final_cp).all()
        or np.any(final_cp[~final_mask] != 0)
        or np.max(abs(final_cp)) > 1e-6 * cp.max()
    ):
        raise ValueError("native residual contact after tool withdrawal")
    clearance = []
    for j, tool in enumerate(tools):
        face = si[:, :, -1 if j == 0 else 0].ravel() - 1
        surf = s.nodes[face] + u[-1, face]
        ix = indices[j][:, 0, 0 if j == 0 else -1] - 1
        surface = tool.nodes[ix] + u[-1, ends[j] + ix]
        keep = (
            (surf[:, 0] >= surface[0, 0])
            & (surf[:, 0] <= surface[-1, 0])
            & (abs(surf[:, 1]) <= 0.65 * g["width_m"])
        )
        if not keep.any():
            raise ValueError("native withdrawal footprint missing")
        clearance.append(
            float(
                np.min(
                    (1 if j == 0 else -1)
                    * (np.interp(surf[keep, 0], surface[:, 0], surface[:, 2]) - surf[keep, 2])
                )
            )
        )
    if min(clearance) <= 0:
        raise ValueError(f"native final nodal tool clearance absent: {clearance}")
    top = si[:, :, -1] - 1
    bottom = si[:, :, 0] - 1
    if cp[top].max() <= 0 or cp[bottom].max() <= 0:
        raise ValueError("both upper/lower contact required")
    # RF from CCX nodal internal forces also includes the weak grounding spring;
    # external spring force is explicitly assembled, not assumed zero.
    tool_f = np.stack([f[:, ends[j] : ends[j + 1]].sum(1) for j in range(3)], axis=1)
    scale = max(abs(tool_f[p, 0, 2]), 1.0)
    datum = -DATUM_K * u[:, anchor - 1, 2]
    external = np.zeros_like(f)
    external[:, ends[0] :] = f[:, ends[0] :]
    xids = si[si.shape[0] // 2].ravel() - 1
    yids = si[:, si.shape[1] // 2, :].ravel() - 1
    external[:, xids, 0] = f[:, xids, 0]
    external[:, yids, 1] = f[:, yids, 1]
    external[:, anchor - 1, 2] = datum
    force = float(np.max(np.linalg.norm(external.sum(1), axis=1)) / scale)
    moment = float(
        np.max(np.linalg.norm(np.cross(xyz[None] + u, external).sum(1), axis=1))
        / (scale * g["support_span_m"])
    )
    release = float(np.max(np.linalg.norm(tool_f[-1], axis=1)) / scale)
    fixture = float(np.max(abs(datum)) / scale)
    if tool_f[p, 0, 2] >= 0 or np.any(tool_f[p, 1:, 2] <= 0):
        raise ValueError("three tool reactions missing")
    # Translation-invariant rise of support station relative to the centre.
    xs = s.nodes[si[:, 0, 0] - 1, 0]
    centre = si[si.shape[0] // 2].ravel() - 1
    section = u[:, si - 1, 2].mean(axis=(2, 3))
    shape = np.array(
        [
            (np.interp(-g["support_span_m"] / 2, xs, v) + np.interp(g["support_span_m"] / 2, xs, v))
            / 2
            for v in section
        ]
    ) - u[:, centre, 2].mean(1)
    if not 0 < shape[-1] < shape[p]:
        raise ValueError(f"native residual shape not springback: {shape[p]} {shape[-1]}")
    validate_hex(s.nodes + u[p, :n], s.cells)
    validate_hex(s.nodes + u[-1, :n], s.cells)
    if max(force, moment, release) > 0.03 or fixture > 0.005:
        raise ValueError(f"native mechanical gate {force=} {moment=} {release=} {fixture=}")
    # Recenter the residual displacement to center-plane datum; this excludes
    # arbitrary global translation after both dies have retracted.
    rel = u[-1, :n, 2] - u[-1, centre, 2].mean()
    q = s.nodes[s.cells].mean(1)
    target = np.column_stack(
        (
            u[p, :n, 2][s.cells].mean(1),
            rel[s.cells].mean(1),
            gp[-1].mean(1),
            st[:, components.index("SXX")][s.cells].mean(1),
        )
    )
    evidence = {
        "force_residual": force,
        "moment_residual": moment,
        "release_force_relative": release,
        "datum_force_relative": fixture,
        "peak_punch_force_n": float(tool_f[p, 0, 2]),
        "peak_support_forces_n": tool_f[p, 1:, 2].tolist(),
        "loaded_bend_m": float(shape[p]),
        "residual_bend_m": float(shape[-1]),
        "springback_fraction": float(1 - shape[-1] / shape[p]),
        "peak_peeq": float(gp[-1].max()),
        "peak_contact_pressure_pa": float(cp.max()),
        "final_contact_pressure_pa": float(abs(final_cp).max()),
        "final_nodal_tool_clearance_m": clearance,
        "resolution": list(res),
        "max_step": dt,
    }
    return q, target, evidence


def simulate_native(g, o, folder, resolution=DEFAULT_RESOLUTION, dt=DEFAULT_DT):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    s, si, tools, indices, a, manifest = _native_fields(g, o, folder, resolution, dt)
    q, target, evidence = replay(g, o, a)
    s.export(folder)
    n = len(s.nodes)
    for name, m in zip(("punch", "left_support", "right_support"), tools, strict=True):
        m.export(folder / (name + "_geometry"))
    for name, i in (("loaded_sheet", int(a["peak_index"])), ("released_sheet", -1)):
        validate_hex(s.nodes + a["displacement_m"][i, :n], s.cells).export(folder / name)
    np.savez_compressed(folder / "native_fields.npz", **a, query_m=q, target=target)
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "solver": "CalculiX",
                "scope": LIMIT,
                "native": manifest,
                "geometry": g,
                "operating": o,
                **evidence,
                "production_approved": False,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    return s, q, target


def audit_native(path, g, o, query, target):
    with np.load(path, allow_pickle=False) as a:
        q, t, e = replay(g, {"friction": 0.0, **o}, a)
    if not np.allclose(q, query, atol=1e-8, rtol=1e-6) or not np.allclose(
        t, target, atol=1e-7, rtol=1e-6
    ):
        raise ValueError("native target reconstruction mismatch")
    return (
        e["force_residual"],
        e["moment_residual"],
        e["release_force_relative"],
        e["datum_force_relative"],
    )


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name not in (CASE_NAME, FRICTIONLESS_CASE):
        raise ValueError(case_name)
    frictionless = case_name == FRICTIONLESS_CASE
    p = pp.lpm.problem(
        case_name,
        dim=3,
        title="Three-tool sheet bending and springback",
        domain="civil metal forming",
        fields=FIELDS,
        field_scale=(0.004, 0.004, 0.03, 250e6),
        characteristic_length_m=0.05,
        geometry_params={
            "length_m": (0.048, 0.052),
            "width_m": (0.011, 0.013),
            "thickness_m": (0.0018, 0.0022),
            "punch_radius_m": (0.008, 0.011),
            "support_radius_m": (0.007, 0.010),
            "support_span_m": (0.030, 0.034),
        },
        operating_params={
            "young_modulus_pa": (185e9, 210e9),
            "poisson_ratio": (0.27, 0.32),
            "yield_stress_pa": (250e6, 350e6),
            "hardening_modulus_pa": (700e6, 1.5e9),
            "punch_travel_fraction": (0.075, 0.10),
            **({} if frictionless else {"friction": (0.01, 0.08)}),
        },
        tolerance=0.2,
        reference={
            "name": "Native CalculiX three-tool forming",
            "implements": "solver",
            "provenance": LIMIT + (" Separate frictionless limit; mu exactly zero." if frictionless else ""),
            "licence": "Apache-2.0",
        },
    )

    def simulate(spec):
        p.validate_parameters(spec)
        if not re.fullmatch(r"custom-\d{7}", spec.label):
            raise ValueError("unsafe native label")
        m, q, t = simulate_native(spec.geometry, {"friction": 0.0, **spec.operating}, Path(native_dir) / spec.label)
        _, _, tools, _ = geometry(spec.geometry)
        return pp.lpm.case(
            spec,
            points=np.vstack([m.points, *[x.points for x in tools]]),
            normals=np.vstack([m.normals, *[x.normals for x in tools]]),
            query=q,
            target=t,
        )

    return p, simulate


def elastic_reference(g, o, folder, resolution=(24, 2, 4)):
    """Independent simply supported linear solid, small point load beam limit."""
    from pinneapple_simulation.external_solvers.calculix.native import NativeCase, run_native_case

    from .advanced_mechanics import _matched

    s, si, _, _ = geometry(g, resolution)
    xs = s.nodes[si[:, 0, 0] - 1, 0]
    i = int(np.argmin(abs(xs - g["support_span_m"] / 2)))
    span = 2 * xs[i]
    support = np.r_[si[i, :, 0], si[-i - 1, :, 0]]
    center = si[len(xs) // 2, :, -1]
    xfix = si[len(xs) // 2].ravel()
    yfix = si[:, si.shape[1] // 2, :].ravel()
    F = 1.0
    weights = np.ones(len(center))
    weights[[0, -1]] = 0.5
    weights /= weights.sum()
    lines = [
        "*HEADING",
        "Civil linear three-point bend check",
        "*NODE",
        *_nodes(s),
        "*ELEMENT, TYPE=C3D8I, ELSET=COUPON",
        *_cells(s),
        "*NSET, NSET=SUPPORT",
        *_set(support),
        "*NSET, NSET=XSYM",
        *_set(xfix),
        "*NSET, NSET=YSYM",
        *_set(yfix),
        "*MATERIAL, NAME=MAT",
        "*ELASTIC",
        f"{o['young_modulus_pa']}, {o['poisson_ratio']}",
        "*SOLID SECTION, ELSET=COUPON, MATERIAL=MAT",
        "*BOUNDARY",
        "SUPPORT, 3, 3, 0",
        "XSYM, 1, 1, 0",
        "YSYM, 2, 2, 0",
        "*STEP",
        "*STATIC",
        "1., 1.",
        "*CLOAD",
        *[f"{node}, 3, {-F * w}" for node, w in zip(center, weights, strict=True)],
        "*NODE FILE",
        "U, RF",
        "*END STEP",
    ]
    r = run_native_case(
        NativeCase("\n".join(lines) + "\n", "SI", required_fields=("DISP", "FORC")),
        Path(folder),
        timeout=60,
    )
    _matched(r, s)
    actual = float(r.field("DISP").aligned(center)[:, 2] @ weights)
    expected = (
        -F * span**3 / (48 * o["young_modulus_pa"] * (g["width_m"] * g["thickness_m"] ** 3 / 12))
    )
    reaction = float(r.field("FORC").aligned(support)[:, 2].sum())
    return {
        "native_deflection_m": actual,
        "beam_deflection_m": expected,
        "relative_discrepancy": abs(actual - expected) / abs(expected),
        "support_span_m": span,
        "force_relative_discrepancy": abs(reaction - F) / F,
    }
