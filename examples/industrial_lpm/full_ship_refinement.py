"""Ordinary civil cargo-hull axial mesh refinement and independent static FE audit.

Same generic supported shell-volume geometry, no floating equilibrium,
hydrodynamics, material qualification, naval/military platform or class approval.
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .advanced_mechanics import _lumped_mass
from .full_car_refinement import axial_subdivide
from .industrial_geometry import HEX_FACES

KEYS = (
    "force_relative",
    "moment_relative",
    "energy_relative",
    "weak_relative",
    "support_displacement_relative",
    "independent_reaction_relative",
    "vm_relative",
    "mass_relative",
)


def refine_hull(mesh, regions, wet, deck, support, factor):
    """Exactly subdivide original axial parameter, transfer face/load semantics."""
    if factor in (4, 6):
        first = refine_hull(mesh, regions, wet, deck, support, 2)
        return refine_hull(*first, factor // 2)
    refined, tags = axial_subdivide(mesh, regions, factor)

    def side(cell, face):
        match = [j for j, loc in enumerate(HEX_FACES) if set(cell[list(loc)]) == set(face)]
        if len(match) != 1:
            raise ValueError("Boundary face side mismatch")
        return match[0]

    classes = {}
    for face, owner, w, d in zip(mesh.surface_faces, mesh.surface_owner, wet, deck, strict=True):
        classes[(owner, side(mesh.cells[owner], face))] = (bool(w), bool(d))
    wet2 = []
    deck2 = []
    for face, owner in zip(refined.surface_faces, refined.surface_owner, strict=True):
        key = (owner // factor, side(refined.cells[owner], face))
        if key not in classes:
            raise ValueError("Refinement introduced an exterior face")
        w, d = classes[key]
        wet2.append(w)
        deck2.append(d)
    fixed = np.zeros_like(refined.nodes, dtype=bool)
    fixed[: len(mesh.nodes)] = support
    return refined, tags, np.array(wet2), np.array(deck2), fixed


def independent_hex(mesh, u, young, nu):
    """Reassemble dimensional Gauss-point constitutive work and internal force from nodal displacements."""
    signs = np.array(
        [
            [-1, -1, -1],
            [1, -1, -1],
            [1, 1, -1],
            [-1, 1, -1],
            [-1, -1, 1],
            [1, -1, 1],
            [1, 1, 1],
            [-1, 1, 1],
        ]
    )
    p = mesh.nodes[mesh.cells]
    ue = np.asarray(u)[mesh.cells]
    internal = np.zeros_like(mesh.nodes)
    energy = 0.0
    volume = 0.0
    mu = young / (2 * (1 + nu))
    lam = young * nu / ((1 + nu) * (1 - 2 * nu))
    for a in (-1 / np.sqrt(3), 1 / np.sqrt(3)):
        for b in (-1 / np.sqrt(3), 1 / np.sqrt(3)):
            for c in (-1 / np.sqrt(3), 1 / np.sqrt(3)):
                fac = 1 + signs * np.array([a, b, c])
                dn = np.column_stack(
                    [
                        signs[:, k] * np.prod(fac[:, [j for j in range(3) if j != k]], axis=1) / 8
                        for k in range(3)
                    ]
                )
                J = p.transpose(0, 2, 1) @ dn
                det = np.linalg.det(J)
                if np.min(det) <= 0:
                    raise ValueError("Invalid independent Gauss Jacobian")
                grad = dn[None, :, :] @ np.linalg.inv(J)
                gu = ue.transpose(0, 2, 1) @ grad
                eps = 0.5 * (gu + gu.transpose(0, 2, 1))
                stress = 2 * mu * eps + lam * np.trace(eps, axis1=1, axis2=2)[
                    :, None, None
                ] * np.eye(3)
                local = np.einsum("eij,eaj,e->eai", stress, grad, det)
                np.add.at(internal, mesh.cells.ravel(), local.reshape(-1, 3))
                energy += 0.5 * float(np.sum(np.sum(eps * stress, axis=(1, 2)) * det))
                volume += float(det.sum())
    return internal, energy, volume


def independent_vm(s):
    n = len(s)
    a, b, c, d, e, f = s.T
    tensor = np.zeros((n, 3, 3))
    tensor[:, 0, 0] = a
    tensor[:, 1, 1] = b
    tensor[:, 2, 2] = c
    tensor[:, 0, 1] = tensor[:, 1, 0] = d
    tensor[:, 1, 2] = tensor[:, 2, 1] = e
    tensor[:, 2, 0] = tensor[:, 0, 2] = f
    eig = np.linalg.eigvalsh(tensor)
    return np.sqrt(1.5 * np.sum((eig - eig.mean(axis=1, keepdims=True)) ** 2, axis=1))


def dat_displacement(path, n, frd):
    """CCX native NODE PRINT provides one additional significant digit."""
    lines = Path(path).read_text().splitlines()
    if (
        len(lines) < 3
        or "displacements" not in lines[1]
        or "ALLNODES" not in lines[1]
        or float(lines[1].split()[-1]) != 1.0
    ):
        raise ValueError("Unexpected native static NODE PRINT header")
    rows = np.loadtxt(lines[3:])
    if (
        rows.shape != (n, 4)
        or not np.array_equal(rows[:, 0], np.arange(1, n + 1))
        or not np.isfinite(rows).all()
    ):
        raise ValueError("Native DAT displacement node identities mismatch")
    u = rows[:, 1:]
    if not np.allclose(u, frd, rtol=6e-6, atol=1e-10):
        raise ValueError("Native DAT and FRD disagree beyond print rounding")
    return u


def audit_fields(g, o, fields, geometry, regions, *, factor=1):
    from .full_ship import DENSITY, G, design

    _, mesh, tags, wet, deck, support, load, water, cargo, weight, _ = design(
        g, o, axial_refinement=factor
    )
    for key, val in (
        ("hex_cells", mesh.cells),
        ("vertices_m", mesh.nodes),
        ("surface_quad_faces", mesh.surface_faces),
    ):
        if not np.array_equal(geometry[key], val):
            raise ValueError(f"Archived {key} mismatch")
    for key, val in (
        ("cell_region", tags),
        ("exterior_pressure_faces", wet),
        ("main_deck_cargo_faces", deck),
    ):
        if not np.array_equal(regions[key], val):
            raise ValueError(f"Archived {key} mismatch")
    for key, val in (
        ("applied_load_n", load),
        ("water_load_n", water),
        ("cargo_load_n", cargo),
        ("gravity_load_n", weight),
        ("support_dofs", support),
    ):
        if not np.array_equal(fields[key], val):
            raise ValueError(f"Archived {key} mismatch")
    u = fields["displacement_m"]
    s = fields["stress_pa"]
    r = fields["reaction_n"]
    if (
        any(not np.isfinite(a).all() for a in (u, s, r))
        or u.shape != mesh.nodes.shape
        or s.shape != (len(u), 6)
        or r.shape != u.shape
    ):
        raise ValueError("Incomplete native fields")
    if not np.allclose(fields["query_m"], mesh.nodes, rtol=8e-6, atol=1e-8):
        raise ValueError("Native coordinate mismatch")
    vm = independent_vm(s)
    if not np.allclose(fields["target"], np.column_stack((u, vm)), rtol=1e-6, atol=1e-8):
        raise ValueError("Native target mismatch")
    raw_force, _, _ = independent_hex(mesh, u, o["young_modulus_pa"], o["poisson_ratio"])
    replay = fields.get("displacement_dat_m", u)
    if replay.shape != u.shape or not np.allclose(replay, u, rtol=6e-6, atol=1e-10):
        raise ValueError("Native printed displacement mismatch")
    force, energy, volume = independent_hex(mesh, replay, o["young_modulus_pa"], o["poisson_ratio"])
    work = 0.5 * float(np.sum(load * replay))
    scale = float(sum(np.linalg.norm(a, axis=1).sum() for a in (water, cargo, weight)))
    residual = force - load
    resultant = (load + r).sum(0)
    mom = np.cross(mesh.nodes - [g["length_m"] / 2, 0, 0], load + r).sum(0)
    mass = -weight[:, 2].sum() / G
    return {
        "nodes": len(u),
        "cells": len(mesh.cells),
        "force_relative": float(np.linalg.norm(resultant) / scale),
        "moment_relative": float(np.linalg.norm(mom) / (scale * g["length_m"])),
        "energy_relative": float(abs(energy - work) / max(abs(work), abs(energy), 1e-12)),
        "weak_relative": float(np.linalg.norm(residual[~support]) / scale),
        "raw_frd_weak_relative": float(np.linalg.norm((raw_force - load)[~support]) / scale),
        "dat_used": "displacement_dat_m" in fields,
        "dat_frd_relative_l2": float(np.linalg.norm(replay - u) / max(np.linalg.norm(u), 1e-12)),
        "independent_reaction_relative": float(
            np.linalg.norm(residual[support] - r[support]) / scale
        ),
        "support_displacement_relative": float(
            np.max(abs(u[support])) / max(np.max(abs(u)), 1e-12)
        ),
        "vm_relative": float(
            np.linalg.norm(vm - fields["target"][:, 3]) / max(np.linalg.norm(vm), 1e-12)
        ),
        "mass_relative": float(abs(mass - DENSITY * volume) / mass),
        "mass_kg": float(mass),
        "water_force_z_n": float(water[:, 2].sum()),
        "cargo_force_z_n": float(cargo[:, 2].sum()),
        "steel_weight_z_n": float(weight[:, 2].sum()),
        "elastic_energy_j": energy,
        "external_half_work_j": work,
        "max_displacement_m": float(np.linalg.norm(u, axis=1).max()),
        "mass_weighted_mean_vm_pa": float(np.dot(vm, _lumped_mass(mesh, DENSITY)) / mass),
    }


def native_check(d):
    # Original force/moment and independent dimensional replay with FRD rounding.
    limits = {
        "force_relative": 2e-4,
        "moment_relative": 2e-4,
        "energy_relative": 0.005,
        "weak_relative": 0.01,
        "support_displacement_relative": 1e-8,
        "independent_reaction_relative": 0.01,
        "vm_relative": 1e-6,
        "mass_relative": 1e-10,
    }
    if any(d[k] > v for k, v in limits.items()):
        raise ValueError(f"Native static hull independent audit failed: {d}")


def read_npz(data):
    with np.load(io.BytesIO(data), allow_pickle=False) as a:
        return {k: a[k] for k in a.files}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def audit_archive(path):
    from .full_ship import design

    result = {}
    with ZipFile(path) as z:
        base = "lpm_ship/"
        man = json.loads(z.read(base + "native_manifest.json"))["cases"]
        dataset = json.loads(z.read(base + "dataset/manifest.json"))
        prob = json.loads(z.read(base + "configuration.json"))["problem"]
        records = {d["label"]: d for d in dataset["designs"]}
        if set(records) != set(man) or len(records) != 12:
            raise ValueError("Expected original twelve cases")
        for label, rec in man.items():
            prefix = base + f"native/{label}/"
            for name, meta in rec["files"].items():
                data = z.read(prefix + name)
                if sha(data) != meta["sha256"] or len(data) != meta["bytes"]:
                    raise ValueError(f"Native archive hash mismatch: {label}/{name}")
            d = records[label]
            data = z.read(base + "dataset/" + d["file"])
            if sha(data) != d["sha256"]:
                raise ValueError("Dataset archive hash mismatch")
            archived = json.loads(z.read(prefix + "provenance.json"))
            g, o = d["geometry"], d["operating"]
            if g != archived["geometry_parameters"] or o != archived["operating_parameters"]:
                raise ValueError("Native parameters mismatch")
            if design(g, o)[0].encode() != z.read(prefix + "ccx/job.inp"):
                raise ValueError("Deck bytes mismatch")
            f = read_npz(z.read(prefix + "native_fields.npz"))
            geom = read_npz(z.read(prefix + "geometry.npz"))
            reg = read_npz(z.read(prefix + "structural_regions.npz"))
            ds = read_npz(data)
            if not np.allclose(
                ds["query"], f["query_m"] / prob["characteristic_length_m"], rtol=1e-6, atol=1e-8
            ) or not np.allclose(
                ds["target"], f["target"] / np.asarray(prob["field_scale"]), rtol=1e-6, atol=1e-8
            ):
                raise ValueError("Native dataset mismatch")
            result[label] = audit_fields(g, o, f, geom, reg)
            result[label].update(geometry=g, operating=o)
        return {
            "cases": result,
            "model_sha256": sha(z.read(base + "model/model.pt")),
            "dataset_manifest_sha256": sha(z.read(base + "dataset/manifest.json")),
            "split": json.loads(z.read(base + "split_audit.json")),
            "scope": "Actual archived 12 original civil restrained hull cases; independent displacement work, force and constitutive replay, original data preserved.",
        }


def run_case(g, o, folder, *, factor=2, screen=True):
    from .full_ship import simulate_native

    folder = Path(folder)
    mesh, q, y = simulate_native(g, o, folder, axial_refinement=factor, precision_print=True)
    with np.load(folder / "native_fields.npz", allow_pickle=False) as f:
        arrays = {k: f[k] for k in f.files}
    arrays["displacement_dat_m"] = dat_displacement(
        folder / "ccx/job.dat", len(mesh.nodes), arrays["displacement_m"]
    )
    np.savez_compressed(folder / "native_fields.npz", **arrays)
    with (
        np.load(folder / "native_fields.npz", allow_pickle=False) as f,
        np.load(folder / "geometry.npz", allow_pickle=False) as geom,
        np.load(folder / "structural_regions.npz", allow_pickle=False) as reg,
    ):
        d = audit_fields(g, o, f, geom, reg, factor=factor)
    (folder / "independent_audit.json").write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
    if screen:
        native_check(d)
    return mesh, q, y, d


CASE_NAME = "civil_full_ship_axial_refined"
CAMPAIGN_FACTOR = 6
QUERY_STRIDE = 12
NATIVE_LIMITS = {
    "force_relative": 2e-4,
    "moment_relative": 2e-4,
    "energy_relative": 0.005,
    "weak_relative": 0.01,
    "support_displacement_relative": 1e-8,
    "independent_reaction_relative": 0.01,
    "vm_relative": 1e-6,
    "mass_relative": 1e-10,
}


def make(case_name, native_dir):
    import re

    import pinneapple as pp

    from .full_ship import GEOMETRY, OPERATING

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Civil whole cargo hull axial-refined static reference",
        domain="ordinary civil commercial vessel restrained static structural research",
        fields={"ux": "m", "uy": "m", "uz": "m", "von_mises": "Pa"},
        field_scale=(0.01, 0.01, 0.03, 5e7),
        characteristic_length_m=100.0,
        geometry_params=GEOMETRY,
        operating_params=OPERATING,
        tolerance=0.15,
        reference={
            "name": "Actual native axial-refined hexahedral CalculiX and independent strain energy/work audit",
            "implements": "solver",
            "provenance": "Same generic supported commercial ship geometry, fixed sixfold axial subdivision, still mesh-sensitive; no floating, class, failure or experimental qualification.",
            "licence": "Apache-2.0",
        },
    )

    def simulate(spec):
        p.validate_parameters(spec)
        if not re.fullmatch(r"custom-\d{7}", spec.label):
            raise ValueError("Unsafe native label")
        mesh, q, y, d = run_case(
            spec.geometry, spec.operating, Path(native_dir) / spec.label, factor=CAMPAIGN_FACTOR
        )
        folder = Path(native_dir) / spec.label
        prov = json.loads((folder / "provenance.json").read_text())
        prov["axial_refinement"] = CAMPAIGN_FACTOR
        prov["independent_audit"] = d
        prov["representation"] = (
            "Full actual native fields and mesh archived. Fixed stride-12 surface and native node queries before training; no claim of complete learned structural field or mesh convergence."
        )
        (folder / "provenance.json").write_text(json.dumps(prov, indent=2, allow_nan=False) + "\n")
        return pp.lpm.case(
            spec,
            points=mesh.points[::QUERY_STRIDE],
            normals=mesh.normals[::QUERY_STRIDE],
            query=q[::QUERY_STRIDE],
            target=y[::QUERY_STRIDE],
        )

    return p, simulate


def audit_native(path, g, o, q, target):
    folder = Path(path).parent
    with (
        np.load(path, allow_pickle=False) as f,
        np.load(folder / "geometry.npz", allow_pickle=False) as geom,
        np.load(folder / "structural_regions.npz", allow_pickle=False) as reg,
    ):
        if not np.allclose(
            q, f["query_m"][::QUERY_STRIDE], rtol=1e-6, atol=1e-8
        ) or not np.allclose(target, f["target"][::QUERY_STRIDE], rtol=1e-6, atol=1e-8):
            raise ValueError("Sampled native dataset mismatch")
        if not np.array_equal(
            f["displacement_dat_m"],
            dat_displacement(folder / "ccx/job.dat", len(f["displacement_m"]), f["displacement_m"]),
        ):
            raise ValueError("Archived DAT source mismatch")
        d = audit_fields(g, o, f, geom, reg, factor=CAMPAIGN_FACTOR)
    native_check(d)
    return d
