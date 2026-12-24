"""Resolved civilian power PCB/package steady thermal reference.

A 3-D orthogonal finite-volume model with explicitly meshed silicon dies,
die attach, copper leadframe, solder, four-layer board and idealized vias.
Robin films represent prescribed ambient convection, not resolved airflow.
"""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

LIMITATIONS = (
    "Civil stationary power electronics thermal research; explicit two idealized "
    "package blocks, silicon dice, mold, solder, copper leadframes, die attach "
    "and four copper/FR4 layers with square equivalent filled thermal vias. "
    "Nominal material coefficients, explicit areal interface resistance, "
    "prescribed ambient films; no switching/electrical simulation, radiation, "
    "measured package calibration, cabinet airflow/PCB certification or junction rating."
)
MATERIALS = {1: "FR4", 2: "copper", 3: "solder", 4: "die_attach", 5: "silicon", 6: "mold"}
K = np.array(
    [
        [0.0, 0.0, 0.0],
        [0.7, 0.7, 0.3],
        [390.0, 390.0, 390.0],
        [45.0, 45.0, 45.0],
        [2.5, 2.5, 2.5],
        [125.0, 125.0, 125.0],
        [0.85, 0.85, 0.85],
    ]
)


@dataclass(frozen=True)
class ResolvedPCBConfig:
    board_width_m: float = 0.08
    board_depth_m: float = 0.05
    board_thickness_m: float = 0.0016
    copper_thickness_m: float = 0.000035
    package_width_m: float = 0.012
    package_depth_m: float = 0.010
    die_width_m: float = 0.005
    package_spacing_fraction: float = 0.36
    via_diameter_m: float = 0.0005
    solder_thickness_m: float = 0.00008
    die_attach_thickness_m: float = 0.00004
    leadframe_thickness_m: float = 0.00035
    die_thickness_m: float = 0.00035
    mold_cap_thickness_m: float = 0.0005
    power_left_w: float = 2.0
    power_right_w: float = 1.5
    ambient_k: float = 300.0
    h_top_w_m2_k: float = 12.0
    h_bottom_w_m2_k: float = 8.0
    h_side_w_m2_k: float = 10.0
    solder_contact_m2_k_w: float = 2e-6
    die_contact_m2_k_w: float = 5e-6
    xy_refine: int = 1
    z_refine: int = 1


def validate(c):
    v = np.asarray(
        [
            c.board_width_m,
            c.board_depth_m,
            c.board_thickness_m,
            c.copper_thickness_m,
            c.package_width_m,
            c.package_depth_m,
            c.die_width_m,
            c.package_spacing_fraction,
            c.via_diameter_m,
            c.solder_thickness_m,
            c.die_attach_thickness_m,
            c.leadframe_thickness_m,
            c.die_thickness_m,
            c.mold_cap_thickness_m,
            c.ambient_k,
            c.h_top_w_m2_k,
            c.h_bottom_w_m2_k,
            c.h_side_w_m2_k,
            c.solder_contact_m2_k_w,
            c.die_contact_m2_k_w,
            c.power_left_w,
            c.power_right_w,
        ]
    )
    if not np.isfinite(v).all() or np.any(v[:18] <= 0) or np.any(v[18:] < 0):
        raise ValueError("Nonfinite, nonpositive geometry/material or invalid thermal forcing")
    if (
        c.board_thickness_m <= 4 * c.copper_thickness_m
        or not 0 < c.die_width_m < min(c.package_width_m, c.package_depth_m)
        or not 0.2 < c.package_spacing_fraction < 0.55
        or c.package_width_m
        >= min(c.package_spacing_fraction, 1 - c.package_spacing_fraction) * c.board_width_m
        or c.package_depth_m >= 0.8 * c.board_depth_m
        or c.via_diameter_m >= c.die_width_m / 4
        or c.xy_refine < 1
        or c.z_refine < 1
        or c.power_left_w + c.power_right_w <= 0
    ):
        raise ValueError("Invalid board/package geometry, refinement or thermal forcing")


def _refined_edges(edges, n):
    edges = np.unique(np.round(edges, 14))
    return np.concatenate(
        [np.linspace(a, b, n + 1)[:-1] for a, b in zip(edges[:-1], edges[1:], strict=True)]
        + [edges[-1:]]
    )


def mesh(c):
    """Exact alignment to every material footprint and layer interface."""
    validate(c)
    W, D, H = c.board_width_m, c.board_depth_m, c.board_thickness_m
    centres = np.array(
        [
            [(0.5 - c.package_spacing_fraction / 2) * W, D / 2],
            [(0.5 + c.package_spacing_fraction / 2) * W, D / 2],
        ]
    )
    via_width = c.via_diameter_m * np.sqrt(np.pi) / 2  # equal circular cross-sectional area
    via_centres = np.concatenate(
        [
            q
            + np.array(
                [
                    [a, b]
                    for a in (-c.die_width_m / 4, c.die_width_m / 4)
                    for b in (-c.die_width_m / 4, c.die_width_m / 4)
                ]
            )
            for q in centres
        ]
    )
    xe = [0, W]
    ye = [0, D]
    for x, y in centres:
        xe.extend(
            [
                x - c.package_width_m / 2,
                x + c.package_width_m / 2,
                x - c.die_width_m / 2,
                x + c.die_width_m / 2,
            ]
        )
        ye.extend(
            [
                y - c.package_depth_m / 2,
                y + c.package_depth_m / 2,
                y - c.die_width_m / 2,
                y + c.die_width_m / 2,
            ]
        )
    for x, y in via_centres:
        xe.extend([x - via_width / 2, x + via_width / 2])
        ye.extend([y - via_width / 2, y + via_width / 2])
    # Introduce extra exterior board lines so coarse cells do not span entire long free regions.
    xe.extend(np.linspace(0, W, 9))
    ye.extend(np.linspace(0, D, 7))
    dielect = (H - 4 * c.copper_thickness_m) / 3
    board_edges = [-H]
    board_mats = []
    for i in range(4):
        board_edges.append(board_edges[-1] + c.copper_thickness_m)
        board_mats.append(2)
        if i < 3:
            board_edges.append(board_edges[-1] + dielect)
            board_mats.append(1)
    board_edges[-1] = 0.0
    stack = np.cumsum(
        [
            0.0,
            c.solder_thickness_m,
            c.leadframe_thickness_m,
            c.die_attach_thickness_m,
            c.die_thickness_m,
            c.mold_cap_thickness_m,
        ]
    )
    xe = _refined_edges(xe, c.xy_refine)
    ye = _refined_edges(ye, c.xy_refine)
    ze = _refined_edges([*board_edges, *stack], c.z_refine)
    dx, dy, dz = np.diff(xe), np.diff(ye), np.diff(ze)
    x, y, z = [(a[1:] + a[:-1]) / 2 for a in (xe, ye, ze)]
    X, Y = np.meshgrid(x, y, indexing="ij")
    package = np.zeros_like(X, dtype=np.int8)
    die = np.zeros_like(X, dtype=np.int8)
    vias = np.zeros_like(X, dtype=bool)
    for i, (cx, cy) in enumerate(centres, 1):
        mask = (abs(X - cx) < c.package_width_m / 2) & (abs(Y - cy) < c.package_depth_m / 2)
        package[mask] = i
        die[(abs(X - cx) < c.die_width_m / 2) & (abs(Y - cy) < c.die_width_m / 2)] = i
    for cx, cy in via_centres:
        vias |= (abs(X - cx) < via_width / 2) & (abs(Y - cy) < via_width / 2)
    material = np.zeros((len(x), len(y), len(z)), np.int8)
    die_id = np.zeros_like(material)
    for k, zz in enumerate(z):
        if zz < 0:
            lay = int(np.searchsorted(board_edges, zz, side="right") - 1)
            mat = board_mats[lay]
            material[:, :, k] = mat
            # Top copper only under packages; other top-board cells are FR4.
            if lay == len(board_mats) - 1:
                material[:, :, k] = np.where(package > 0, 2, 1)
            if mat == 1:
                material[:, :, k][vias] = 2
        else:
            lay = np.searchsorted(stack, zz, side="right") - 1
            if lay == 0:
                material[:, :, k] = np.where(package > 0, 3, 0)
            elif lay == 1:
                material[:, :, k] = np.where(package > 0, 2, 0)
            elif lay == 2:
                material[:, :, k] = np.where(die > 0, 4, np.where(package > 0, 6, 0))
            elif lay == 3:
                material[:, :, k] = np.where(die > 0, 5, np.where(package > 0, 6, 0))
                die_id[:, :, k] = die
            else:
                material[:, :, k] = np.where(package > 0, 6, 0)
    vol = dx[:, None, None] * dy[None, :, None] * dz[None, None, :]
    heat = np.zeros_like(vol)
    for i, power in enumerate((c.power_left_w, c.power_right_w), 1):
        m = die_id == i
        heat[m] = power * vol[m] / vol[m].sum()
    return (xe, ye, ze), material, die_id, heat


def operators(edges, material, heat, ambient, films, contacts, *, bottom_only=False):
    """Face conductance and boundary operators; all power terms in watts.

    Internal face resistance is half-cell conduction plus an explicit areal
    interface resistance. Boundary resistance is half-cell conduction plus
    prescribed Robin resistance. Shared face power uses one conductance.
    """
    ids = np.full(material.shape, -1, int)
    active = material > 0
    ids[active] = np.arange(active.sum())
    n = int(active.sum())
    widths = [np.diff(e) for e in edges]
    shape = material.shape
    ii = []
    jj = []
    gg = []
    face_axis = []
    face_area = []
    bi = []
    bg = []
    ba = []
    bs = []
    barea = []
    for axis in range(3):
        area = np.ones(shape)
        for other in range(3):
            if other != axis:
                sh = [1, 1, 1]
                sh[other] = -1
                area *= widths[other].reshape(sh)
        sh = [1, 1, 1]
        sh[axis] = -1
        half = np.broadcast_to(widths[axis].reshape(sh) / 2, shape)
        kk = K[material, axis]
        sl = [slice(None)] * 3
        sr = [slice(None)] * 3
        sl[axis] = slice(0, -1)
        sr[axis] = slice(1, None)
        sl = tuple(sl)
        sr = tuple(sr)
        both = active[sl] & active[sr]
        m1 = material[sl][both]
        m2 = material[sr][both]
        resistance = half[sl][both] / kk[sl][both] + half[sr][both] / kk[sr][both]
        if axis == 2:
            for pair, res in contacts.items():
                resistance += res * (
                    (m1 == pair[0]) & (m2 == pair[1]) | (m1 == pair[1]) & (m2 == pair[0])
                )
        ar = area[sl][both]
        ii.append(ids[sl][both])
        jj.append(ids[sr][both])
        gg.append(ar / resistance)
        face_axis.append(np.full(both.sum(), axis, int))
        face_area.append(ar)
        for sign in (-1, 1):
            neighbour = np.zeros(shape, bool)
            if sign == 1:
                neighbour[sl] = active[sr]
            else:
                neighbour[sr] = active[sl]
            exposed = active & ~neighbour
            h = films[2] if axis != 2 else films[1 if sign < 0 else 0]
            if bottom_only and (axis != 2 or sign > 0):
                h = 0.0
            if h == 0:
                continue
            ar = area[exposed]
            bi.append(ids[exposed])
            bg.append(ar / (half[exposed] / kk[exposed] + 1 / h))
            ba.append(np.full(exposed.sum(), axis, int))
            bs.append(np.full(exposed.sum(), sign, int))
            barea.append(ar)
    i, j, g, ax, ar = map(np.concatenate, (ii, jj, gg, face_axis, face_area))
    b, bg, bax, bsgn, bar = map(np.concatenate, (bi, bg, ba, bs, barea))
    diagonal = np.bincount(np.r_[i, j, b], weights=np.r_[g, g, bg], minlength=n)
    A = coo_matrix(
        (np.r_[-g, -g, diagonal], (np.r_[i, j, np.arange(n)], np.r_[j, i, np.arange(n)])),
        shape=(n, n),
    ).tocsr()
    rhs = heat[active] + np.bincount(b, weights=bg * ambient, minlength=n)
    return A, rhs, ids, (i, j, g, ax, ar), (b, bg, bax, bsgn, bar)


def flux_replay(T, heat, ambient, internal, boundary):
    i, j, g, ax, ar = internal
    b, bg, bax, bsgn, bar = boundary
    power = g * (T[i] - T[j])
    loss = bg * (T[b] - ambient)
    residual = heat.copy()
    np.add.at(residual, i, -power)
    np.add.at(residual, j, power)
    np.add.at(residual, b, -loss)
    q = np.zeros((len(T), 3))
    # Arithmetic mean of two oriented face fluxes on each cell axis.
    # Zero-flux adiabatic faces contribute zero.
    np.add.at(q, (i, ax), power / ar / 2)
    np.add.at(q, (j, ax), power / ar / 2)
    np.add.at(q, (b, bax), bsgn * loss / bar / 2)
    return residual, q, loss, power


def setup(c):
    edges, material, die, heat = mesh(c)
    films = (c.h_top_w_m2_k, c.h_bottom_w_m2_k, c.h_side_w_m2_k)
    contacts = {(2, 3): c.solder_contact_m2_k_w, (4, 5): c.die_contact_m2_k_w}
    op = operators(edges, material, heat, c.ambient_k, films, contacts)
    return edges, material, die, heat, op


def solve(c=ResolvedPCBConfig()):
    edges, material, die, heat, op = setup(c)
    A, rhs, ids, internal, boundary = op
    # Solve temperature rise instead of absolute T to avoid cancellation.
    active = material > 0
    T = spsolve(A, heat[active]) + c.ambient_k
    residual, q, loss, power = flux_replay(T, heat[active], c.ambient_k, internal, boundary)
    return dict(
        x_edges_m=edges[0],
        y_edges_m=edges[1],
        z_edges_m=edges[2],
        material=material,
        die_id=die,
        cell_ids=ids,
        heat_w=heat[active],
        temperature_k=T,
        heat_flux_w_m2=q,
        internal_face_power_w=power,
        boundary_face_power_w=loss,
        cell_residual_w=residual,
    )


def expected_query(r):
    edges = (r["x_edges_m"], r["y_edges_m"], r["z_edges_m"])
    x, y, z = [(a[1:] + a[:-1]) / 2 for a in edges]
    return np.stack(np.meshgrid(x, y, z, indexing="ij"), axis=-1)[r["material"] > 0]


def audit(c, r):
    edges, material, die, heat, op = setup(c)
    A, rhs, ids, internal, boundary = op
    mask = material > 0
    for key, value in (
        ("x_edges_m", edges[0]),
        ("y_edges_m", edges[1]),
        ("z_edges_m", edges[2]),
        ("material", material),
        ("die_id", die),
        ("cell_ids", ids),
        ("heat_w", heat[mask]),
    ):
        if not np.array_equal(r[key], value):
            raise ValueError(f"Native geometry/source mismatch: {key}")
    T = r["temperature_k"]
    if T.shape != (mask.sum(),) or not np.isfinite(T).all():
        raise ValueError("Invalid native temperature")
    residual, q, loss, power = flux_replay(T, heat[mask], c.ambient_k, internal, boundary)
    for key, value in (
        ("heat_flux_w_m2", q),
        ("internal_face_power_w", power),
        ("boundary_face_power_w", loss),
        ("cell_residual_w", residual),
    ):
        if not np.allclose(r[key], value, rtol=1e-9, atol=1e-11):
            raise ValueError(f"Native flux/ledger mismatch: {key}")
    total = c.power_left_w + c.power_right_w
    global_error = abs(float(loss.sum()) - total) / total
    local = float(np.max(abs(residual))) / total
    if max(global_error, local) > 1e-7 or T.min() < c.ambient_k - 1e-7:
        raise ValueError("Native energy or passive temperature bound failed")
    vol = (
        np.diff(edges[0])[:, None, None]
        * np.diff(edges[1])[None, :, None]
        * np.diff(edges[2])[None, None, :]
    )
    junction = []
    for i in (1, 2):
        m = die[mask] == i
        junction.append(float(np.average(T[m], weights=vol[mask][m])))
    p = [c.power_left_w, c.power_right_w]
    return {
        "cells": int(mask.sum()),
        "die_cells": [int((die == i).sum()) for i in (1, 2)],
        "heat_input_w": total,
        "ambient_power_w": float(loss.sum()),
        "global_energy_relative": global_error,
        "max_cell_energy_relative": local,
        "top_loss_w": float(loss[(boundary[2] == 2) & (boundary[3] == 1)].sum()),
        "bottom_loss_w": float(loss[(boundary[2] == 2) & (boundary[3] == -1)].sum()),
        "side_loss_w": float(loss[boundary[2] != 2].sum()),
        "minimum_temperature_k": float(T.min()),
        "maximum_temperature_k": float(T.max()),
        "junction_mean_k": junction,
        "junction_peak_k": [float(T[die[mask] == i].max()) for i in (1, 2)],
        "apparent_junction_rise_per_own_power_k_w": [
            (v - c.ambient_k) / pp if pp > 0 else None for v, pp in zip(junction, p, strict=True)
        ],
        "board_peak_k": float(T[(expected_query(r)[:, 2] < 0)].max()),
    }


def column_reference(c=ResolvedPCBConfig()):
    """Independent 1-D layered series resistance with imposed top heat.

    Same FV assembly, all side and top films off, bottom film only. Exact
    top-face temperature from the discrete cell centre plus half-cell drop.
    Contacts use the same areal term; no fitted reference values.
    """
    edges = (
        np.array([0.0, c.board_width_m]),
        np.array([0.0, c.board_depth_m]),
        _refined_edges(
            [
                0.0,
                c.board_thickness_m,
                c.board_thickness_m + c.solder_thickness_m,
                c.board_thickness_m + c.solder_thickness_m + c.leadframe_thickness_m,
            ],
            c.z_refine,
        ),
    )
    z = (edges[2][1:] + edges[2][:-1]) / 2
    mat = np.where(
        z < c.board_thickness_m, 1, np.where(z < c.board_thickness_m + c.solder_thickness_m, 3, 2)
    ).reshape(1, 1, -1)
    heat = np.zeros_like(mat, dtype=float)
    heat[:, :, -1] = c.power_left_w + c.power_right_w
    A, _, ids, intf, bnd = operators(
        edges,
        mat,
        heat,
        c.ambient_k,
        (0.0, c.h_bottom_w_m2_k, 0.0),
        {(2, 3): c.solder_contact_m2_k_w},
        bottom_only=True,
    )
    theta = spsolve(A, heat.ravel())
    power = float(heat.sum())
    area = c.board_width_m * c.board_depth_m
    exact = (
        c.board_thickness_m / K[1, 2]
        + c.solder_thickness_m / K[3, 2]
        + c.leadframe_thickness_m / K[2, 2]
        + c.solder_contact_m2_k_w
        + 1 / c.h_bottom_w_m2_k
    ) / area
    # Top source is concentrated in the top centre (FV equivalent of boundary input
    # with a prescribed half-cell extrapolation), so add the missing half layer.
    numerical = (theta[-1] + power * np.diff(edges[2])[-1] / (2 * K[2, 2] * area)) / power
    return {
        "analytic_thermal_resistance_k_w": float(exact),
        "numerical_thermal_resistance_k_w": float(numerical),
        "relative_error": float(abs(numerical / exact - 1)),
    }
