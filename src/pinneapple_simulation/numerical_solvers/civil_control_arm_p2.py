"""Optional independent higher-order comparison for civilian A-arm laboratory.

Reuses existing isoparametric TetFEM P2 volume, surface and shape operators.
Separate from the P1 training labels, no refitting or locked selection.
"""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import splu

from .civil_control_arm_lab import LIMITATIONS, CivilArmConfig, cad_mesh, centers, damage
from .solid_fem import elasticity_matrix
from .tet_fem import _Bmat, _faces, _rule, _scatter, _volume


def solve_p2(c, *, beam=False):
    """Native conforming curved tet10 mesh and FE weak balance.

    P2 is an independent comparison, not a replacement label for the P1
    campaign. Reject nonpositive sampled Jacobians, unsupported face geometry,
    or false force/energy balance.
    """
    mesh, cad_volume = cad_mesh(c, beam=beam, order=2)
    nodes, tets = mesh.nodes, mesh.tets
    lam, _ = _rule(3, 3)
    jac = np.linalg.det(mesh._jacobians(lam))
    if np.any(jac <= 0):
        raise ValueError("nonpositive P2 quadrature Jacobian")
    vol = _volume(mesh)
    B = _Bmat(vol.G)
    D = elasticity_matrix(c.young_pa, c.poisson)
    # Existing tet_fem.py P2 isoparametric quadrature/B/scatter operators.
    DB = np.einsum("vw,mqwj->mqvj", D, B, optimize=True) * vol.w[..., None, None]
    ke = np.einsum("mqvi,mqvj->mij", B, DB, optimize=True)
    del DB
    conn = (3 * tets[:, :, None] + np.arange(3)).reshape(len(tets), -1)
    K = _scatter(conn, ke, 3 * len(nodes))
    del ke
    faces = _faces(mesh)
    p = nodes[faces.nodes[:, :3]]
    if beam:
        masks = [
            np.all(np.isclose(p[:, :, 0], 0.0, atol=1e-9), axis=1),
            np.zeros(len(p), bool),
            np.all(np.isclose(p[:, :, 0], c.length_m, atol=1e-9), axis=1),
        ]
    else:
        masks = []
        for ctr in centers(c):
            radial = np.linalg.norm(p[:, :, :2] - ctr[None, None, :], axis=2)
            masks.append(
                np.all(abs(radial - c.bore_radius_m) < 1e-7, axis=1)
                & (np.ptp(p[:, :, 2], axis=1) > 1e-10)
            )
    if not np.any(masks[0]) or not np.any(masks[2]) or (not beam and not np.any(masks[1])):
        raise ValueError("unresolved P2 support or load faces")
    fixed = np.unique(faces.nodes[masks[0] | masks[1]])
    fdof = (fixed[:, None] * 3 + np.arange(3)).ravel()
    free = np.setdiff1d(np.arange(3 * len(nodes)), fdof)
    vectors = np.array([[0.0, 0.0, c.vertical_n], [c.axial_n, c.lateral_n, 0.3 * c.vertical_n]])
    if beam:
        vectors = np.array([[0.0, 0.0, c.vertical_n], [0.0, 0.0, 0.5 * c.vertical_n]])
    mask = masks[2]
    loaded = faces.nodes[mask]
    area = faces.w[mask].sum()
    # Quadrature-consistent P2 forces; shape functions integrate exactly to
    # the prescribed total distal-face resultant.
    fw = np.einsum("fq,qb->fb", faces.w[mask], faces.N)
    f = np.zeros((2, len(nodes), 3))
    for i, v in enumerate(vectors):
        np.add.at(f[i], loaded, fw[:, :, None] * v[None, None, :] / area)
    lu = splu(K[free][:, free].tocsc())
    u = np.zeros((2, 3 * len(nodes)))
    for i in range(2):
        u[i, free] = lu.solve(f[i].ravel()[free])
    u = u.reshape(2, -1, 3)
    strain = np.einsum("mqij,amj->amqi", B, u[:, tets].reshape(2, len(tets), 30))
    stress = strain @ D.T
    # Report Gauss-wise and volume-weighted element-average tensors separately.
    weights = vol.w
    volume = weights.sum(1)
    averaged = (stress * weights[None, :, :, None]).sum(2) / volume[None, :, None]
    amp, blocks, index = damage(c, averaged)
    amp_gp, block_gp, index_gp = damage(c, stress.reshape(2, -1, 6))
    amp_gp = amp_gp.reshape(2, *weights.shape)
    index_gp = index_gp.reshape(weights.shape)
    reaction = []
    led = []
    for i in range(2):
        res = K @ u[i].ravel() - f[i].ravel()
        reaction.append(res.reshape(-1, 3))
        support = np.zeros_like(res)
        support[fdof] = res[fdof]
        total = support.reshape(-1, 3) + f[i]
        scale = np.linalg.norm(vectors[i])
        energy = 0.5 * np.sum(np.einsum("mqi,mqi->mq", strain[i], stress[i]) * weights)
        work = 0.5 * np.sum(f[i] * u[i])
        led.append(
            [
                np.linalg.norm(total.sum(0)) / scale,
                np.linalg.norm(np.cross(nodes, total).sum(0)) / (scale * c.length_m),
                np.linalg.norm(res[free]) / scale,
                abs(energy - work) / max(abs(energy), 1e-30),
            ]
        )
    led = np.array(led)
    tip = float(np.sum(fw * u[0, loaded, 2]) / area)
    expected_area = (
        c.leg_width_m * c.thickness_m if beam else 2 * np.pi * c.bore_radius_m * c.thickness_m
    )
    ar = [faces.w[m].sum() for m in masks if np.any(m)]
    diag = {
        "elements": len(tets),
        "nodes": len(nodes),
        "min_sampled_jacobian": float(jac.min()),
        "cad_volume_relative": float(abs(volume.sum() - cad_volume) / cad_volume),
        "bore_or_beam_area_relative": float(
            max(abs(a - expected_area) / expected_area for a in ar)
        ),
        "force_relative": float(led[:, 0].max()),
        "moment_relative": float(led[:, 1].max()),
        "weak_relative": float(led[:, 2].max()),
        "energy_relative": float(led[:, 3].max()),
        "constraint_error_m": float(np.max(abs(u.reshape(2, -1)[:, fdof]))),
        "loaded_mean_displacement_m": tip,
        "max_averaged_amplitude_pa": float(amp.max()),
        "max_gauss_amplitude_pa": float(amp_gp.max()),
        "max_averaged_index": float(index.max()),
        "max_gauss_index": float(index_gp.max()),
        "volume_weighted_averaged_index": float(volume @ index / volume.sum()),
        "volume_weighted_gauss_index": float(np.sum(index_gp * weights) / volume.sum()),
    }
    if (
        max(
            diag[k]
            for k in (
                "force_relative",
                "moment_relative",
                "weak_relative",
                "energy_relative",
                "constraint_error_m",
            )
        )
        > 1e-7
    ):
        raise ValueError("P2 physical ledger failed")
    if (
        max(diag[k] for k in ("cad_volume_relative", "bore_or_beam_area_relative")) > 0.05
        or tip <= 0
        or np.max(abs(strain)) > 0.005
    ):
        raise ValueError("P2 geometry or small elastic domain failed")
    if beam:
        inertia = c.leg_width_m * c.thickness_m**3 / 12
        exact = c.vertical_n * c.length_m**3 / (3 * c.young_pa * inertia)
        diag["beam_exact_tip_m"] = float(exact)
        diag["beam_tip_relative_error"] = float(abs(tip / exact - 1))
    fields = {
        "nodes_m": nodes,
        "tet10": tets,
        "boundary_face_nodes": faces.nodes,
        "boundary_group": np.sum(np.stack([(j + 1) * m for j, m in enumerate(masks)]), axis=0),
        "fixed_dofs": fdof,
        "displacement_m": u,
        "gauss_weights_m3": weights,
        "gauss_position_m": vol.X,
        "gauss_strain": strain,
        "gauss_stress_pa": stress,
        "element_mean_stress_pa": averaged,
        "element_mean_amplitude_pa": amp,
        "element_index": index,
        "gauss_index": index_gp,
        "reaction_n": np.array(reaction),
        "applied_n": f,
    }
    return fields, diag


def compare_p2(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    out = {}
    c = CivilArmConfig()
    # Nominal mesh controls fixed independently of all learned scores.
    for family, sizes in (("arm", (0.013, 0.009)), ("beam", (0.012, 0.007))):
        out[family] = {}
        for level, h in zip(("coarse", "medium"), sizes, strict=True):
            conf = replace(c, mesh_size_m=h)
            child = folder / (family + "_" + level)
            child.mkdir()
            r, d = solve_p2(conf, beam=family == "beam")
            np.savez_compressed(child / "native_p2.npz", **r)
            (child / "provenance.json").write_text(
                json.dumps(
                    {
                        "configuration": asdict(conf),
                        "beam": family == "beam",
                        "diagnostics": d,
                        "solver": "Existing TetMesh P2 curved tetrahedral operators",
                        "scope": LIMITATIONS,
                        "production_approved": False,
                    },
                    indent=2,
                    allow_nan=False,
                )
                + "\n"
            )
            out[family][level] = d
    d = {}
    for key in (
        "loaded_mean_displacement_m",
        "max_averaged_amplitude_pa",
        "max_gauss_amplitude_pa",
        "volume_weighted_averaged_index",
        "volume_weighted_gauss_index",
    ):
        x, y = [out["arm"][level][key] for level in ("coarse", "medium")]
        change = abs(x - y) / max(abs(y), 1e-30)
        d[key] = {"relative_change": change, "threshold": 0.05, "passed": bool(change <= 0.05)}
    result = {
        "p2": out,
        "coarse_medium_sensitivity": d,
        "scope": LIMITATIONS,
        "note": "Independent two-level P2 comparison only; no claim of asymptotic convergence or P1 surrogate improvement.",
    }
    (folder / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result
