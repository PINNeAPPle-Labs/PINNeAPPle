"""3-D civilian acoustic LPM: physical probe coordinates and native replay."""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.acoustic3d import (
    SCOPE,
    Acoustic3DConfig,
    echo_features,
    material,
    solve_shot,
    timestep,
    waveform,
)

CASE_NAME = "civil_virtual_pulse_echo_3d"
FIELDS = {
    "echo_peak_pa": "Pa",
    "echo_peak_time_s": "s",
    "echo_rms_pa": "Pa",
    "sound_mismatch_rms_pa": "Pa",
}


def config_for(g, o):
    return Acoustic3DConfig(**g, **o)


def geometry(c):
    """Exact box surface plus actual stair-step voxel inclusion interfaces."""
    _, _, mask = material(c)
    ds = c.spacing
    faces = []
    normals = []

    def face(center, axis, sign, halfwidths):
        u, v = [i for i in range(3) if i != axis]
        p = np.zeros((4, 3))
        p[:] = center
        p[:, u] += np.array([-1.0, 1.0, 1.0, -1.0]) * halfwidths[u]
        p[:, v] += np.array([-1.0, -1.0, 1.0, 1.0]) * halfwidths[v]
        if np.cross(p[1] - p[0], p[2] - p[0])[axis] * sign < 0:
            p = p[::-1]
        n = np.zeros(3)
        n[axis] = sign
        faces.append(p)
        normals.append(n)

    lengths = np.array([c.length_m, c.width_m, c.depth_m])
    for axis in range(3):
        u, v = [i for i in range(3) if i != axis]
        for sign in (-1, 1):
            for j in range(8):
                for k in range(8):
                    center = np.zeros(3)
                    center[axis] = lengths[axis] if sign == 1 else 0.0
                    center[u] = lengths[u] * (j + 0.5) / 8
                    center[v] = lengths[v] * (k + 0.5) / 8
                    face(center, axis, sign, lengths / 16)
    for index in np.argwhere(mask):
        for axis in range(3):
            for sign in (-1, 1):
                other = index.copy()
                other[axis] += sign
                if not mask[tuple(other)]:
                    center = (index + 0.5) * ds
                    center[axis] += sign * ds[axis] / 2
                    face(center, axis, sign, ds / 2)
    faces = np.asarray(faces)
    normals = np.asarray(normals)
    return faces, faces.mean(1), normals


def features(c, t, d, b, m):
    f = echo_features(c, t, d, b)
    rms = np.sqrt(np.mean((m[:, t >= c.blank_until_s] - b[:, t >= c.blank_until_s]) ** 2, axis=1))
    return np.column_stack([f, rms])


def simulate_native(g, o, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    c = config_for(g, o)
    q = c.probes
    centre = len(q) // 2
    groups = [[], [], []]
    for j, p in enumerate(q):
        for kind, (hom, mismatch) in enumerate(((False, False), (True, False), (True, True))):
            groups[kind].append(
                solve_shot(
                    c,
                    p,
                    [p],
                    homogeneous=hom,
                    mismatch=mismatch,
                    snapshot_stride=20 if j == centre and kind < 2 else 0,
                )
            )
    t = groups[0][0].time_s
    traces = np.stack([[s.receiver_pa[:, 0] for s in group] for group in groups])
    eng = np.stack([[s.mixed_wave_energy_j_s2 for s in group] for group in groups])
    work = np.stack([[s.source_work_j_s2 for s in group] for group in groups])
    loss = np.stack([[s.dissipated_j_s2 for s in group] for group in groups])
    y = features(c, t, *traces)
    f, points, normals = geometry(c)
    rho, K, mask = material(c)
    np.savez_compressed(
        folder / "geometry.npz",
        faces_m=f,
        points_m=points,
        normals=normals,
        density_kg_m3=rho,
        bulk_modulus_pa=K,
        inclusion_mask=mask,
    )
    np.savez_compressed(
        folder / "native_fields.npz",
        time_s=t,
        query_m=q,
        target=y,
        receiver_pa=traces,
        mixed_wave_energy_j_s2=eng,
        source_work_j_s2=work,
        dissipated_j_s2=loss,
        source_pa_s2=groups[0][0].source_pa_s2,
        centre_snapshot_indices=groups[0][centre].snapshot_indices,
        centre_pressure_pa=groups[0][centre].pressure_snapshots_pa,
        centre_reference_pressure_pa=groups[1][centre].pressure_snapshots_pa,
    )
    error = max(s.residual() for group in groups for s in group)
    contrast = y[:, 2] / np.maximum(y[:, 3], 1e-30)
    diagnostics = {
        "max_relative_discrete_energy_residual": error,
        "min_dissipation_fraction": float(
            np.min(loss[:, :, -1] / np.maximum(work[:, :, -1], 1e-30))
        ),
        "measured_voxel_inclusion_volume_m3": float(mask.sum() * np.prod(c.spacing)),
        "analytic_ellipsoid_volume_m3": float(4 * np.pi * np.prod(c.defect_radii) / 3),
        "echo_rms_to_sound_mismatch_rms": contrast.tolist(),
        "sound_mismatch_fraction": c.speed_mismatch_fraction,
    }
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "solver": "PINNeAPPle actual 3-D heterogeneous scalar pressure FV",
                "configuration": asdict(c),
                "scope": SCOPE,
                "diagnostics": diagnostics,
                "query": "Physical virtual interior probe aperture centres, one vector per monostatic shot.",
                "feature_window": "Post-blank differential absolute peak, peak time and RMS relative to perfectly matched homogeneous sample; sound-mismatch RMS uses prescribed small background velocity perturbation and no inclusion. Contrast is not calibrated probability of detection or false alarms.",
                "production_approved": False,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    return points, normals, q, y


def audit_native(path, g, o, q, target):
    c = config_for(g, o)
    with np.load(path, allow_pickle=False) as a:
        t = a["time_s"]
        d = a["receiver_pa"]
        e = a["mixed_wave_energy_j_s2"]
        w = a["source_work_j_s2"]
        loss = a["dissipated_j_s2"]
        source = a["source_pa_s2"]
        dt, n = timestep(c)
        expected_shape = (3, len(c.probes), n + 1)
        if (
            t.shape != (n + 1,)
            or not np.allclose(t, np.arange(n + 1) * dt, rtol=1e-10, atol=1e-15)
            or any(z.shape != expected_shape for z in (d, e, w, loss))
            or source.shape != (n,)
            or not all(np.isfinite(z).all() for z in (d, e, w, loss, source))
            or not np.allclose(source, waveform(c, t[:-1]), rtol=1e-10, atol=1e-6)
        ):
            raise ValueError("invalid 3D native acoustic histories")
        # Independent work from measured finite aperture traces; source pressure
        # forcing uses normalized same receiver weights with constant source K.
        factor = (
            np.pi
            * c.aperture_radius_m**2
            * c.aperture_depth_m
            / (c.background_density_kg_m3 * c.background_speed_m_s**2)
        )
        coefficient = np.array([factor, factor, factor / (1 + c.speed_mismatch_fraction) ** 2])[
            :, None, None
        ]
        prev = np.concatenate((np.zeros((*d.shape[:2], 1)), d[:, :, :-2]), axis=-1)
        increments = 0.5 * coefficient * source[None, None, :] * (d[:, :, 1:] - prev)
        ledger = np.concatenate(
            (np.zeros((*d.shape[:2], 1)), np.cumsum(increments, axis=-1)), axis=-1
        )
        scale = np.maximum(np.max(abs(ledger), axis=-1), 1e-30)
        err_work = float(np.max(np.max(abs(w - ledger), axis=-1) / scale))
        err_energy = float(np.max(np.max(abs(e + loss - ledger), axis=-1) / scale))
        if (
            np.min(np.diff(loss, axis=-1) / scale[:, :, None]) < -1e-12
            or np.min(e / scale[:, :, None]) < -1e-10
            or max(err_work, err_energy) > 2e-9
        ):
            raise ValueError("native acoustic work/damping energy replay failed")
        # Reconstruction uses the independently known sample window and raw traces.
        mask = t >= c.blank_until_s
        diff = d[0, :, mask].T - d[1, :, mask].T
        peak = np.argmax(np.abs(diff), axis=1)
        expected = np.column_stack(
            [
                np.abs(diff[np.arange(len(q)), peak]),
                t[mask][peak],
                np.sqrt(np.mean(diff**2, axis=1)),
                np.sqrt(np.mean((d[2, :, mask].T - d[1, :, mask].T) ** 2, axis=1)),
            ]
        )
        if not np.allclose(q, c.probes, rtol=1e-6, atol=1e-8) or not np.allclose(
            target, expected, rtol=1e-6, atol=1e-10
        ):
            raise ValueError("native acoustic 3D target reconstruction mismatch")
        # Recompute actual center fields for all three independent acoustic cases.
        centre = len(c.probes) // 2
        p = c.probes[centre]
        for i, (hom, mismatch, key) in enumerate(
            (
                (False, False, "centre_pressure_pa"),
                (True, False, "centre_reference_pressure_pa"),
                (True, True, None),
            )
        ):
            r = solve_shot(
                c, p, [p], homogeneous=hom, mismatch=mismatch, snapshot_stride=20 if key else 0
            )
            if not np.allclose(
                r.receiver_pa[:, 0], d[i, centre], rtol=1e-9, atol=1e-9
            ) or not np.allclose(r.dissipated_j_s2, loss[i, centre], rtol=1e-9, atol=1e-9):
                raise ValueError("native acoustic center trace or damping replay mismatch")
            if key and (
                not np.array_equal(r.snapshot_indices, a["centre_snapshot_indices"])
                or not np.allclose(r.pressure_snapshots_pa, a[key], rtol=1e-9, atol=1e-9)
            ):
                raise ValueError("native acoustic center 3D field replay mismatch")
        return err_work, err_energy


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Civil 3D finite aperture virtual pulse-echo",
        domain="civil non-destructive inspection",
        fields=FIELDS,
        field_scale=(1e4, 20e-6, 1e4, 1e4),
        characteristic_length_m=0.05,
        geometry_params={
            "length_m": (0.046, 0.050),
            "width_m": (0.032, 0.036),
            "depth_m": (0.034, 0.038),
            "defect_x_fraction": (0.40, 0.60),
            "defect_y_fraction": (0.40, 0.60),
            "defect_z_fraction": (0.53, 0.58),
            "defect_radius_m": (0.0033, 0.0042),
            "defect_aspect_y": (0.8, 1.2),
            "defect_aspect_z": (0.65, 0.85),
        },
        operating_params={
            "background_speed_m_s": (4900.0, 5300.0),
            "inclusion_speed_ratio": (0.70, 0.85),
            "inclusion_density_ratio": (0.40, 0.60),
            "frequency_hz": (580000.0, 660000.0),
            "source_amplitude_pa": (8e4, 1.2e5),
            "aperture_radius_m": (0.0027, 0.0032),
            "speed_mismatch_fraction": (0.005, 0.015),
        },
        tolerance=0.20,
        reference={
            "name": "Native 3-D scalar pressure FV",
            "implements": "solver",
            "provenance": SCOPE,
            "licence": "Apache-2.0",
        },
    )

    def simulate(spec):
        p.validate_parameters(spec)
        if not re.fullmatch(r"custom-\d{7}", spec.label):
            raise ValueError("unsafe native label")
        points, normals, q, y = simulate_native(
            spec.geometry, spec.operating, Path(native_dir) / spec.label
        )
        return pp.lpm.case(spec, points=points, normals=normals, query=q, target=y)

    return p, simulate
