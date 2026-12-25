"""Civil stationary car scale-model geometry, native work/flux and archive."""

from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.civil_car_scale_tunnel import (
    audit_native,
    predicted_ledger,
    simulate_native,
    surfaces,
    targets,
)
from pinneapple_simulation.numerical_solvers.civil_car_scale_tunnel import (
    CarScaleTunnelConfig,
    audit,
    geometry,
    solve,
    voxel_volume_reference,
)
from pinneapple_simulation.numerical_solvers.civil_stationary_flow_distributor import (
    audit as duct_audit,
)
from pinneapple_simulation.numerical_solvers.civil_stationary_flow_distributor import (
    solve as duct_solve,
)


@pytest.fixture(scope="module")
def native():
    c = CarScaleTunnelConfig()
    return c, solve(c)


def test_real_native_parts(native):
    c, r = native
    ids = r["car_part_id"]
    assert ids.shape == (c.nx, c.ny, c.nz)
    assert set(np.unique(ids)) == set(range(7))
    assert np.array_equal(r["fluid"], ids == 0)
    assert np.all(r["fluid"][0]) and np.all(r["fluid"][-1])
    assert np.array_equal(ids > 0, (ids > 0)[:, ::-1, :])
    assert np.max(abs(r["velocity_dimensionless"][..., 1])) > 0
    assert np.max(abs(r["velocity_dimensionless"][..., 2])) > 0


def test_native_conservation_and_part_evidence(native):
    c, r = native
    d = audit(c, r)
    for key in (
        "continuity_max",
        "momentum_relative",
        "wall_face_error",
        "cell_velocity_replay",
        "work_relative",
        "global_flux_relative",
    ):
        assert d[key] < 1e-7, key
    assert min(d["body_voxels"], d["cabin_voxels"], *d["wheel_voxels"]) > 0
    assert d["inlet_volume_m3_s"] > 0
    assert d["dissipation_w"] > 0
    assert "upper_flow_fraction" not in d


def test_independent_empty_duct(native):
    c, _ = native
    base = c.base()
    d = duct_audit(base, duct_solve(base))
    assert d["straight_duct_relative"] < 0.05
    assert d["work_relative"] < 1e-7


@pytest.mark.parametrize(
    "alterations",
    [{"car_length_m": 0.5}, {"car_width_m": 0.19}, {"inlet_pressure_pa": 5.0}, {"nx": 11}],
)
def test_scope_rejected(alterations):
    with pytest.raises(ValueError):
        solve(replace(CarScaleTunnelConfig(), **alterations))


def test_mask_rejects_nonboolean_and_blocked_opening(native):
    c, r = native
    with pytest.raises(ValueError):
        duct_solve(c.base(), fluid_mask=r["car_part_id"])
    bad = r["fluid"].copy()
    bad[0, 0, 0] = False
    with pytest.raises(ValueError):
        duct_solve(c.base(), fluid_mask=bad)


def test_native_tamper(native):
    c, r = native
    altered = {k: v.copy() for k, v in r.items()}
    altered["face_x"][2, 2, 2] += 0.01
    d = audit(c, altered)
    assert d["continuity_max"] > 0.01
    assert d["cell_velocity_replay"] > 0.001


def test_predicted_section_replay(native):
    c, r = native
    _, y = targets(c, r)
    d = predicted_ledger(c, y)
    assert max(d.values()) < 1e-8
    y[0, 1] += 0.001
    d = predicted_ledger(c, y)
    assert d["section_flux_relative"] > 0.1
    assert d["speed_identity_m_s"] > 0.0001


def test_exact_voxel_surface_and_volume(native):
    c, r = native
    p, n, g, v, t = surfaces(c, r["car_part_id"])
    assert set(g) == set(range(7))
    normal = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    assert np.all(np.einsum("ij,ij->i", normal, np.repeat(n, 2, axis=0)) > 0)
    assert np.all(v >= 0)
    assert np.all(v <= np.array([c.tunnel_length_m, c.tunnel_width_m, c.tunnel_height_m]) + 1e-12)
    ref = voxel_volume_reference(c)
    assert ref > 0
    assert abs(audit(c, r)["voxel_solid_volume_m3"] - ref) / ref < 0.4


def test_archive_data_tamper(tmp_path, native):
    c, _ = native
    folder = tmp_path / "native"
    _, _, q, y = simulate_native({}, {}, folder, config=c)
    assert (
        audit_native(folder / "native_fields.npz", {}, {}, q, y, config=c)["work_relative"] < 1e-7
    )
    y[0, 0] += 0.01
    with pytest.raises(ValueError, match="mismatch"):
        audit_native(folder / "native_fields.npz", {}, {}, q, y, config=c)


def test_actual_mesh_groups_distinguishable():
    c = CarScaleTunnelConfig()
    cc = replace(c, tunnel_length_m=0.365)
    a, an, *_ = surfaces(c, geometry(c))
    b, bn, *_ = surfaces(cc, geometry(cc))
    assert not np.array_equal(a.astype(np.float32), b.astype(np.float32))
