"""Public NC50-inspired static research preset, no industrial qualification."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from pinneapple_presets.cases.nc50_reference import (
    LIMITATIONS,
    NC50Config,
    annular_patch,
    diagnostics,
    run_case,
    screens,
    surface_triangles,
)
from pinneapple_presets.core import Output, Param, Preset, Reference, check


def convergence_metrics(rows):
    """Predeclared 5% global and local sensitivity screen; not a safety rule."""
    keys = (
        "fixture_reaction_n",
        "bulk_energy_native_j",
        "vm_p95_pa",
        "thread_contact_axial_n",
        "shoulder_contact_axial_n",
        "vm_max_pa",
    )
    changes = {
        k: float(abs(rows[-1][k] - rows[-2][k]) / max(abs(rows[-1][k]), 1e-20)) for k in keys
    }
    return {
        "parameter": "3-D mesh: sectors / cells per pitch / radial cells",
        "values": [r["element_count"] for r in rows],
        "rel_change_last": max(changes.values()),
        "relative_changes": changes,
        "tolerance": 0.05,
        "pass": all(v <= 0.05 for v in changes.values()),
        "scope": "Global and local discretization sensitivity; native contact only.",
    }


class NC50CivilStaticResearch(Preset):
    name = "nc50_civil_static_research"
    title = "NC50-inspired: corpo de prova estático civil de conexão pino/caixa"
    title_en = "NC50-inspired civil static pin/box research specimen"
    sector = "Petróleo e gás civil / pesquisa numérica"
    sector_en = "Civil Oil & Gas / numerical research"
    problem = (
        "Geometria representativa independente de pino e caixa com hélice suave e um ombro; "
        "contato sem atrito em CalculiX, ensaio estático de deslocamento prescrito."
    )
    problem_en = (
        "Independent representative pin and box with smooth helical surface and one shoulder; "
        "frictionless CalculiX contact under prescribed static laboratory displacement."
    )
    question = "A malha e o balanço numérico reproduzem o ensaio representativo?"
    question_en = (
        "Does the numerical discretization and balance reproduce the representative specimen?"
    )
    validity = LIMITATIONS
    limitations = (
        LIMITATIONS,
        "No actual gauge dimensions, licensed CAD, measured material or field test.",
        "Contact penalty and local mesh sensitivity are numerical diagnostics.",
        "No surrogate model or inference claimed.",
    )
    pipeline = (
        "generate native hex mesh",
        "write independent CalculiX deck",
        "run native CCX",
        "strict result parse",
        "verify reaction and energy",
        "visualize actual fields",
    )
    library = (
        "pinneapple_presets.cases.nc50_reference",
        "pinneapple_simulation.external_solvers.calculix.native",
    )
    has_3d = True
    needs = ("ccx",)
    missing = {
        "surrogate": "Only representative native mesh studies; no approved training campaign.",
        "optimization": "Research specimen is not a design optimization problem.",
        "inversion": "No validated material or experimental observations.",
    }
    params = (
        Param("sectors", "1", 16, "Numerical circumferential mesh", choices=(12, 16, 24, 32, 48)),
        Param("cells_per_pitch", "1", 6, "Numerical axial refinement", choices=(4, 6, 8, 12)),
        Param("radial_cells", "1", 3, "Numerical radial refinement", choices=(2, 3, 4, 6)),
        Param("young_pa", "Pa", 200e9, "Illustrative elastic material", 150e9, 220e9),
        Param("poisson", "1", 0.3, "Illustrative elastic material", 0.24, 0.34),
        Param(
            "displacement_m",
            "m",
            -2e-6,
            "Small prescribed compression, not service limit",
            -5e-6,
            -0.5e-6,
        ),
        Param(
            "bore_m",
            "m",
            0.036,
            "Independent representative bore radius, not API data",
            0.034,
            0.038,
        ),
        Param(
            "outer_m",
            "m",
            0.081,
            "Independent representative outer radius, not API data",
            0.078,
            0.085,
        ),
        Param(
            "thread_amplitude_m",
            "m",
            0.0008,
            "Independent smooth helical proxy profile",
            0.0005,
            0.001,
        ),
        Param("gap_m", "m", 1e-7, "Illustrative numerical interface clearance", 0.0, 2e-7),
    )
    outputs = (
        Output("node_count", "1"),
        Output("element_count", "1"),
        Output("volume_m3", "m^3"),
        Output(
            "fixture_reaction_n", "N", "Reaction under prescribed lab displacement; not load rating"
        ),
        Output("thread_contact_axial_n", "N"),
        Output("shoulder_contact_axial_n", "N"),
        Output(
            "contact_pressure_max_pa",
            "Pa",
            "Native extrapolated nodal diagnostic, not sealing or rating",
        ),
        Output("bulk_energy_native_j", "J"),
        Output("bulk_energy_independent_j", "J"),
        Output("bulk_energy_relative", "1"),
        Output("force_balance_relative", "1"),
        Output("contact_balance_relative", "1"),
        Output("moment_balance_relative", "1"),
        Output("external_work_j", "J"),
        Output("penalty_energy_approx_j", "J"),
        Output("work_with_approx_penalty_relative", "1"),
        Output("vm_p95_pa", "Pa"),
        Output("vm_max_pa", "Pa", "Mesh-sensitive, not allowable stress"),
        Output("patch_max_relative_error", "1", "Independent affine uniaxial material patch check"),
    )

    def solve(self, p):
        c = NC50Config(**p)
        with tempfile.TemporaryDirectory(prefix="nc50-civil-") as temp:
            root = Path(temp)
            m, r = run_case(c, root / "native")
            o, f = diagnostics(c, m, r.frd, root / "native/job.dat")
            patch = annular_patch(c, root / "patch")
        o["patch_max_relative_error"] = max(
            patch["force_relative"], patch["displacement_relative"], patch["energy_relative"]
        )
        o["_fields"] = f
        return o

    def checks(self, p, out):
        checks = [
            check(
                n,
                ok,
                value=v,
                limit=lim,
                source="Native CCX and independent mesh/energy audit",
                critical=True,
            )
            for n, ok, v, lim in screens(out)
        ]
        checks.append(
            check(
                "annular_affine_patch",
                out["patch_max_relative_error"] < 1e-5,
                value=out["patch_max_relative_error"],
                limit=1e-5,
                critical=True,
            )
        )
        checks.append(
            check(
                "industrial/experimental qualification",
                None,
                reason="No measured industrial data or certified connection geometry.",
            )
        )
        return checks

    def decide(self, p, out):
        fails = [n for n, ok, _, _ in screens(out) if not ok]
        if out["patch_max_relative_error"] >= 1e-5:
            fails.append("annular_affine_patch")
        return {
            "verdict": "REJECT" if fails else "REVIEW",
            "reasons": fails
            or [
                "Numerical screens for this mesh only; separate convergence required.",
                "Representative NC50-inspired civil specimen, not API or field approval.",
            ],
        }

    def references(self):
        return [
            Reference(
                "annular affine uniaxial patch",
                {},
                "patch_max_relative_error",
                0.0,
                "1",
                "Exact affine isotropic linear elasticity in a polygonal annulus",
                "analytic",
                1e-5,
            )
        ]

    def convergence(self):
        rows = []
        for a, b, c in ((12, 4, 2), (16, 6, 3), (24, 8, 4)):
            rows.append(self.run(sectors=a, cells_per_pitch=b, radial_cells=c).outputs)
        return convergence_metrics(rows)

    def scene(self, result):
        from pinneapple_tools.visualization.studio.scene import Scene, Surface

        f = result.fields
        v, e = f["nodes"], f["elements"]
        cut = v[e].mean(1)[:, 1] >= 0
        parts = []
        for region, name, material in ((0, "pin cutaway", "steel"), (1, "box cutaway", "grey")):
            faces = surface_triangles(e[(f["regions"] == region) & cut])
            used, inv = np.unique(faces, return_inverse=True)
            field = {
                "von_mises_mpa": f["von_mises"][used] / 1e6,
                "displacement_um": np.linalg.norm(f["displacement"][used], axis=1) * 1e6,
            }
            parts.append(Surface(name, v[used], inv.reshape(faces.shape), material, field))
        return Scene(
            parts,
            title=self.title_en,
            labels={
                "von_mises_mpa": "Native von Mises [MPa]",
                "displacement_um": "Native |u| [µm]",
            },
        )

    def figures(self, result, out_dir):
        return render_fields(result.fields, Path(out_dir))


def render_fields(f, out_dir):
    """Actual undeformed mesh cutaway and exploded geometry, native scalar field."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import cm, colors
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    out_dir.mkdir(parents=True, exist_ok=True)
    v, e = f["nodes"], f["elements"]
    val = f["von_mises"] / 1e6
    cut = v[e].mean(1)[:, 1] >= 0
    fig = plt.figure(figsize=(12, 6), constrained_layout=True)
    ax = fig.add_subplot(121, projection="3d")
    norm = colors.Normalize(vmin=0, vmax=float(np.max(val)))
    for region in (0, 1):
        faces = surface_triangles(e[(f["regions"] == region) & cut])
        z = val[faces].mean(1)
        poly = Poly3DCollection(
            v[faces] * 1000, facecolors=cm.viridis(norm(z)), linewidth=0.04, edgecolor="none"
        )
        ax.add_collection3d(poly)
    ax.set(
        xlabel="x [mm]",
        ylabel="y [mm]",
        title="Native stress | undeformed cutaway",
    )
    ax.set_xlim(-85, 85)
    ax.set_ylim(-85, 85)
    ax.set_zlim(-15, 55)
    ax.set_box_aspect((1, 1, 0.42))
    ax.view_init(23, -52)
    fig.colorbar(
        cm.ScalarMappable(norm=norm, cmap="viridis"), ax=ax, shrink=0.60, label="von Mises [MPa]"
    )
    bx = fig.add_subplot(122, projection="3d")
    # Separate both parts horizontally. A half-box reveals its real meshed
    # interior and the full pin shows the smooth helical exterior.
    for region, color, offset in ((0, "#447da5", -0.095), (1, "#e39a55", 0.095)):
        selected = f["regions"] == region
        if region == 1:
            selected &= cut
        faces = surface_triangles(e[selected])
        points = v[faces].copy()
        points[..., 0] += offset
        normal = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-20)
        illumination = np.clip(0.58 + 0.42 * (normal @ np.array([0.1, -0.7, 0.7])), 0.25, 1)
        rgba = np.column_stack(
            (illumination[:, None] * np.array(colors.to_rgb(color)), np.ones(len(faces)))
        )
        bx.add_collection3d(Poly3DCollection(points * 1000, facecolors=rgba, edgecolor="none"))
    bx.set(xlabel="x [mm]", ylabel="y [mm]", title="Separated pin and half-box (display only)")
    bx.set_xlim(-180, 180)
    bx.set_ylim(-85, 85)
    bx.set_zlim(-15, 55)
    bx.set_box_aspect((2, 1, 0.42))
    bx.view_init(25, -65)
    fig.suptitle("NC50-inspired civil research specimen · not API-certified geometry")
    path = out_dir / "nc50_native_3d.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    ax.plot(f["t"], abs(f["fixture_history"][:, 2]), "-o", label="Fixture reaction")
    ax.plot(f["t"], abs(f["thread_history"][:, 2]), "-o", label="Helical interface")
    ax.plot(f["t"], abs(f["shoulder_history"][:, 2]), "-o", label="Shoulder")
    ax.set(
        xlabel="Normalized static step",
        ylabel="Native force magnitude [N]",
        title="Laboratory prescribed displacement, not load rating",
    )
    ax.legend()
    hist = out_dir / "nc50_native_reactions.png"
    fig.savefig(hist, dpi=160)
    plt.close(fig)
    return [str(path), str(hist)]
