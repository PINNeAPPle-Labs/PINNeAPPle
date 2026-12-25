from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.civil_room_acoustic_pressure import (
    audit_native,
    predicted_ledger,
    simulate_native,
)
from pinneapple_simulation.numerical_solvers.civil_room_acoustic_pressure import (
    RoomAcousticConfig,
    audit,
    mesh,
    solve,
)


def test_actual_passive_complex_balance():
    c = RoomAcousticConfig()
    r = solve(c)
    d = audit(c, r)
    assert (
        max(
            d[k]
            for k in (
                "local_helmholtz_relative",
                "global_flux_relative",
                "complex_identity_relative",
                "passive_power_relative",
                "face_archive_relative",
            )
        )
        < 1e-8
    )
    assert d["source_work_w"] == pytest.approx(
        d["wall_dissipation_w"] + d["bulk_dissipation_w"], rel=1e-9
    )
    assert d["wall_dissipation_w"] > 0
    assert d["bulk_dissipation_w"] > 0
    assert d["pressure_rms_max_pa"] < 0.1


def test_rigid_analytic_cosine_refinement():
    errs = []
    for n in (1, 2, 3):
        c = RoomAcousticConfig(nx=8 * n, ny=6 * n, nz=6 * n, manufactured=True, wall_admittance=0.0)
        r = solve(c)
        d = audit(c, r)
        errs.append(d["analytic_relative_l2"])
        assert d["wall_dissipation_w"] == 0.0
        assert np.max(abs(r["flux_x_pa_m"][[0, -1]])) == 0.0
    assert errs[1] < 0.3 * errs[0]
    assert errs[2] < 0.5 * errs[1]


def test_linear_source_response():
    c = RoomAcousticConfig()
    r = solve(c)
    half = solve(replace(c, source_pa_m2=c.source_pa_m2 / 2))
    np.testing.assert_allclose(
        r["pressure_rms_pa"], 2 * half["pressure_rms_pa"], rtol=1e-10, atol=1e-12
    )
    assert audit(c, r)["wall_dissipation_w"] == pytest.approx(
        4 * audit(replace(c, source_pa_m2=c.source_pa_m2 / 2), half)["wall_dissipation_w"],
        rel=1e-10,
    )


@pytest.mark.parametrize(
    "key,val",
    [
        ("frequency_hz", 2000.0),
        ("source_pa_m2", 1.0),
        ("bulk_loss", 0.0),
        ("wall_admittance", -0.01),
        ("nx", 4),
    ],
)
def test_scope_bounds(key, val):
    with pytest.raises(ValueError):
        mesh(replace(RoomAcousticConfig(), **{key: val}))


def test_native_archive_and_prediction_tamper(tmp_path):
    _, _, q, y = simulate_native({}, {}, tmp_path / "case")
    f = tmp_path / "case" / "native_fields.npz"
    assert audit_native(f, {}, {}, q, y)["face_archive_relative"] == 0.0
    assert predicted_ledger(RoomAcousticConfig(), y)["local_helmholtz_relative"] < 1e-8
    wrong = y.copy()
    wrong[0, 0] += 0.02
    assert predicted_ledger(RoomAcousticConfig(), wrong)["local_helmholtz_relative"] > 0.001
    with np.load(f) as a:
        r = {k: a[k] for k in a.files}
    r["wall_x_rms_pa"][0, 0, 0] += 0.1
    np.savez_compressed(f, **r)
    assert audit_native(f, {}, {}, q, y)["face_archive_relative"] > 0
    r["source_pa_m2"][0, 0, 0] += 0.1
    np.savez_compressed(f, **r)
    with pytest.raises(ValueError, match="mismatch"):
        audit_native(f, {}, {}, q, y)


def test_legacy_scalar_dirichlet_api():
    from pinneapple_physics.pde_environment.presets.industry import helmholtz_acoustics_3d_default

    p = helmholtz_acoustics_3d_default()
    assert p.pde.kind == "helmholtz"
    assert p.fields == ("u",)
