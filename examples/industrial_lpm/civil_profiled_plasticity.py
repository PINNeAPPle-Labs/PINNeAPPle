"""Civil material specimen, native C3D8 compression and complete free unload.

Same idealized rectangular profiled gauge, not a material test standard. No
fracture, buckling, calibrated material, or equipment/life/rating prediction.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import numpy as np

from .advanced_mechanics import simulate_native
from .industrial_geometry import profiled_material_coupon

CASE_NAME = "civil_profiled_plasticity"
FIELDS = {"ux": "m", "equivalent_plastic_strain": "1"}
RESOLUTION = dict(axial_refinement=2, cross_refinement=1, increment=0.025)
LIMITS = dict(
    force_balance_relative=0.005,
    free_residual_relative=0.005,
    final_tip_force_relative=0.01,
    displacement_error_relative=0.0002,
    yield_excess_relative=0.005,
    peeq_decrease=1e-8,
    peeq_negative=1e-12,
    negative_final_work_relative=0.005,
)


def parse_integration_stress(text, n, times):
    """Separate actual native stress tensor blocks and the existing PEEQ blocks."""
    pattern = re.compile(
        r"\bstresses\s+\(elem, integ\.pnt\.,.*\)\s*for set COUPON and time\s+([+\-0-9.Ee]+)"
    )
    frames = []
    when = []
    peeq_lines = []
    stress = None
    seen = None
    active = None

    def finish():
        if stress is not None:
            if not seen.all() or not np.isfinite(stress).all():
                raise ValueError("incomplete native stress tensor block")
            frames.append(stress.copy())

    for line in text.splitlines():
        match = pattern.search(line)
        if match:
            finish()
            when.append(float(match.group(1)))
            stress = np.empty((n, 8, 6))
            seen = np.zeros((n, 8), bool)
            active = "s"
            continue
        if "equivalent plastic strain" in line:
            active = "pe"
            peeq_lines.append(line)
            continue
        if active == "pe":
            peeq_lines.append(line)
        elif active == "s" and line.strip():
            fields = line.split()
            if len(fields) != 8:
                raise ValueError("unexpected native stress record")
            i, j = int(fields[0]) - 1, int(fields[1]) - 1
            if not 0 <= i < n or not 0 <= j < 8 or seen[i, j]:
                raise ValueError("duplicate/invalid native stress record")
            stress[i, j] = [float(v) for v in fields[2:]]
            seen[i, j] = True
    finish()
    a = np.asarray(frames)
    if a.shape != (len(times), n, 8, 6) or not np.allclose(when, times, rtol=6e-6, atol=1e-10):
        raise ValueError("native stress history time/topology mismatch")
    return a, "\n".join(peeq_lines)


def mises(s):
    a, b, c, d, e, f = np.moveaxis(s, -1, 0)
    return np.sqrt(0.5 * ((a - b) ** 2 + (b - c) ** 2 + (c - a) ** 2) + 3 * (d * d + e * e + f * f))


def audit_native(path, g, o, query=None, target=None, options=None):
    options = RESOLUTION if options is None else options
    mesh = profiled_material_coupon(
        g,
        axial_refinement=options["axial_refinement"],
        cross_refinement=options["cross_refinement"],
        uniform_control=options.get("uniform_control", False),
    )
    with np.load(path, allow_pickle=False) as z:
        times = z["time"]
        ids = z["native_node_ids"]
        u = z["displacement_m"]
        force = z["force_n"]
        gp = z["native_integration_peeq"]
        stress = z["native_integration_stress_pa"]
        q = z["query_m"]
        v = z["target"]
    if (
        set(ids.tolist()) != set(range(1, len(mesh.nodes) + 1))
        or len(set(ids.tolist())) != len(ids)
        or len(times) < 4
        or not np.isclose(times[-1], 2.0, rtol=1e-6)
        or np.any(np.diff(times) <= 0)
        or not np.isfinite(times).all()
        or u.shape != force.shape
        or u.shape != (len(times), len(ids), 3)
        or gp.shape != (len(times), len(mesh.cells), 8)
        or stress.shape != (*gp.shape, 6)
        or not all(np.isfinite(a).all() for a in (u, force, gp, stress, q, v))
    ):
        raise ValueError("invalid native coupon archive topology/history")
    order = np.argsort(ids)
    nodes = mesh.nodes[ids - 1]
    root = np.isclose(nodes[:, 0], 0)
    tip = np.isclose(nodes[:, 0], g["length_m"])
    internal = ~(root | tip)
    tip_u = u[:, tip, 0].mean(1)
    f_tip = force[:, tip, 0].sum(1)
    peak = int(np.argmin(tip_u))
    scale = max(float(np.max(abs(f_tip))), 1e-12)
    if not (
        peak < len(times) - 1
        and -g["length_m"] * o["peak_compression"] < tip_u[-1] < 0
        and gp[-1].max() > 0
    ):
        raise ValueError("native coupon missing compression/recovery/plasticity")
    q_expected = mesh.nodes[mesh.cells].mean(1)
    v_expected = np.column_stack((u[-1, order, 0][mesh.cells].mean(1), gp[-1].mean(1)))
    if not np.allclose(q, q_expected, rtol=1e-5, atol=1e-9) or not np.allclose(
        v, v_expected, rtol=1e-8, atol=1e-12
    ):
        raise ValueError("native coupon target differs from actual integration/nodal fields")
    if query is not None and (
        not np.allclose(query, q, rtol=2e-6, atol=1e-8)
        or not np.allclose(target, v, rtol=2e-6, atol=1e-8)
    ):
        raise ValueError("native coupon dataset mismatch")
    stress_vm = mises(stress)
    flow = o["yield_stress_pa"] + o["hardening_modulus_pa"] * gp
    # A quasi-static external-work quadrature only, not plastic dissipation or full energy closure.
    work = np.cumsum(
        np.r_[
            0.0,
            np.einsum(
                "ijk,ijk->i", 0.5 * (force[1:, tip] + force[:-1, tip]), np.diff(u[:, tip], axis=0)
            ),
        ]
    )
    total_work = work[-1] + 0.5 * np.sum(force[0, tip] * u[0, tip])
    loading_work = work[peak] + 0.5 * np.sum(force[0, tip] * u[0, tip])
    diag = dict(
        force_balance_relative=float(np.max(np.linalg.norm(force.sum(1), axis=1)) / scale),
        free_residual_relative=float(np.max(np.abs(force[:, internal])) / scale),
        final_tip_force_relative=float(abs(f_tip[-1]) / scale),
        displacement_error_relative=float(
            abs(tip_u[peak] + g["length_m"] * o["peak_compression"])
            / (g["length_m"] * o["peak_compression"])
        ),
        yield_excess_relative=float(np.maximum(stress_vm - flow, 0).max() / o["yield_stress_pa"]),
        peeq_decrease=float(max(0.0, -np.min(np.diff(gp, axis=0)))),
        peeq_negative=float(max(0.0, -gp.min())),
        negative_final_work_relative=float(max(0.0, -total_work) / max(abs(loading_work), 1e-12)),
        peak_force_n=scale,
        residual_shortening_m=float(-tip_u[-1]),
        peak_peeq=float(gp[-1].max()),
        mean_peeq=float(gp[-1].mean()),
        external_work_j=float(total_work),
        loading_work_j=float(loading_work),
        n_frames=len(times),
        n_cells=len(mesh.cells),
        n_nodes=len(mesh.nodes),
    )
    return diag


def execute(g, o, folder, **options):
    folder = Path(folder)
    opt = RESOLUTION | options
    m, q, v = simulate_native(
        "elastoplastic_profiled_coupon", g, o, folder, coupon_options=opt, integration_stress=True
    )
    diag = audit_native(folder / "native_fields.npz", g, o, options=opt)
    bad = {k: diag[k] for k, limit in LIMITS.items() if diag[k] > limit}
    record = json.loads((folder / "provenance.json").read_text())
    record.update(
        resolution=opt,
        independent_native_checks=diag,
        admission_limits=LIMITS,
        failed=bad,
        scope="Native idealized profiled C3D8 coupon; isotropic illustrative hardening, quasistatic load and free unload. No fracture, calibrated material or standard qualification; work quadrature is not energy closure.",
    )
    (folder / "provenance.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    if bad:
        raise ValueError(f"native civil coupon failed independent checks: {bad}")
    return m, q, v, diag


def preserve_initial_retry(folder, initial):
    """Preserve the rejected native branch and explicit chosen retry provenance."""
    folder, initial = Path(folder), Path(initial)
    if not initial.is_dir() or not folder.is_dir():
        raise ValueError("missing actual native initial/retry directories")
    shutil.move(str(initial), str(folder / "failed_increment_0.025"))
    provenance = folder / "provenance.json"
    if provenance.is_file():
        record = json.loads(provenance.read_text())
        record["numerical_retry"] = {
            "initial_increment": 0.025,
            "retry_increment": 0.0125,
            "reason": "Native original compression/free unload/plasticity screen failed; fixed smaller increment, identical physical inputs and limits.",
            "rejected_native_path": "failed_increment_0.025",
        }
        provenance.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


def execute_adaptive(g, o, folder):
    """One fixed numerical retry only for the native load/unload screen."""
    folder = Path(folder)
    try:
        return execute(g, o, folder)
    except ValueError as exc:
        if str(exc) != "native profile coupon compression/free unload/plasticity screen failed":
            raise
        initial = folder.with_name(folder.name + "-initial-failure")
        if initial.exists():
            raise FileExistsError(initial) from exc
        folder.rename(initial)
        try:
            return execute(g, o, folder, increment=0.0125)
        finally:
            if folder.is_dir():
                preserve_initial_retry(folder, initial)


def uniform_limit(g, o):
    """Independent small-strain uniaxial J2 bilinear law (not NLGEOM exact)."""
    e = o["peak_compression"]
    E = o["young_modulus_pa"]
    Y = o["yield_stress_pa"]
    H = o["hardening_modulus_pa"]
    ep = max(0.0, (E * e - Y) / (E + H))
    sig = E * (e - ep)
    return dict(
        peak_peeq=ep,
        residual_shortening_m=g["length_m"] * ep,
        peak_force_n=sig * g["grip_width_m"] * g["depth_m"],
    )


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    g = {
        "length_m": (0.045, 0.055),
        "grip_width_m": (0.009, 0.012),
        "depth_m": (0.008, 0.011),
        "gauge_ratio": (0.62, 0.78),
    }
    o = {
        "young_modulus_pa": (1.8e9, 2.2e9),
        "poisson_ratio": (0.25, 0.32),
        "yield_stress_pa": (9e6, 11e6),
        "hardening_modulus_pa": (80e6, 120e6),
        "peak_compression": (0.012, 0.016),
    }
    problem = pp.lpm.problem(
        case_name,
        dim=3,
        title="Civil profiled elastoplastic material specimen",
        domain="civil structural mechanics",
        fields=FIELDS,
        field_scale=(5e-4, 0.01),
        characteristic_length_m=0.05,
        geometry_params=g,
        operating_params=o,
        tolerance=0.2,
        reference={
            "name": "CalculiX native C3D8 full integration",
            "implements": "solver",
            "provenance": "Measured/native reaction replay and full integration-point strain/stress history, actual mesh and load path",
            "licence": "Apache-2.0",
        },
    )

    def simulate(spec):
        problem.validate_parameters(spec)
        if not re.fullmatch(r"custom-\d{7}", spec.label):
            raise ValueError("unsafe native label")
        m, q, v, _ = execute_adaptive(spec.geometry, spec.operating, Path(native_dir) / spec.label)
        return pp.lpm.case(spec, points=m.points, normals=m.normals, query=q, target=v)

    return problem, simulate
