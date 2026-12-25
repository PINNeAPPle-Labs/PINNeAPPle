from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.heterogeneous_darcy3d import (
    audit_native,
    predicted_ledger,
    simulate_native,
)
from pinneapple_simulation.numerical_solvers.heterogeneous_darcy3d import (
    DarcyConfig,
    audit,
    ledger,
    mesh,
    solve,
)


@pytest.mark.parametrize("mode", ["uniform", "layered"])
def test_exact_pressure_and_flow(mode):
    c = DarcyConfig(mode=mode)
    d = audit(c, solve(c))
    assert d["analytic_pressure_relative_l2"] < 1e-11
    assert d["analytic_flow_relative"] < 1e-11


def test_manufactured_refinement():
    err = []
    for n in (1, 2, 3):
        c = DarcyConfig(mode="manufactured", nx=8 * n, ny=6 * n, nz=4 * n)
        d = audit(c, solve(c))
        err.append(d["analytic_pressure_relative_l2"])
        assert d["local_mass_relative"] < 1e-9
        assert d["pressure_work_relative"] < 1e-9
    assert err[1] < 0.3 * err[0]
    assert err[2] < 0.5 * err[1]


def test_heterogeneous_nontrivial_transverse_and_flux():
    c = DarcyConfig()
    r = solve(c)
    d = audit(c, r)
    assert d["transverse_flux_l1_m3_s"] > 0.0
    assert d["inflow_m3_s"] > 0.0
    assert d["dissipation_w"] == pytest.approx(c.pressure_drop_pa * d["inflow_m3_s"], rel=1e-10)
    assert (
        max(
            d[k]
            for k in (
                "local_mass_relative",
                "global_mass_relative",
                "pressure_work_relative",
                "lateral_flux_relative",
                "flux_archive_relative",
            )
        )
        < 1e-9
    )
    assert d["pressure_range_excess_scaled"] == 0.0
    wrong = r["pressure_pa"].copy()
    wrong[2, 2, 2] += c.pressure_drop_pa * 0.2
    assert ledger(c, wrong)["local_mass_relative"] > 1e-3


@pytest.mark.parametrize(
    "arg,val",
    [
        ("permeability_m2", 0.0),
        ("anisotropy_z", -1.0),
        ("contrast", 0.1),
        ("viscosity_pa_s", np.nan),
        ("nx", 3),
    ],
)
def test_invalid(arg, val):
    with pytest.raises(ValueError):
        mesh(replace(DarcyConfig(), **{arg: val}))


def test_archive_tamper(tmp_path):
    _, _, q, y = simulate_native({}, {}, tmp_path / "case")
    f = tmp_path / "case" / "native_fields.npz"
    d = audit_native(f, {}, {}, q, y)
    assert d["flux_archive_relative"] == 0.0
    assert predicted_ledger(DarcyConfig(), y)["local_mass_relative"] < 1e-9
    with np.load(f) as a:
        records = {k: a[k] for k in a.files}
    records["flux_x_m3_s"][1, 1, 1] += 0.0001
    np.savez_compressed(f, **records)
    assert audit_native(f, {}, {}, q, y)["flux_archive_relative"] > 1e-4
    records["permeability_m2"][0, 0, 0, 0] *= 2
    np.savez_compressed(f, **records)
    with pytest.raises(ValueError, match="mismatch"):
        audit_native(f, {}, {}, q, y)


def test_legacy_api_contract():
    from pinneapple_physics.pde_environment.presets.industry import darcy_pressure_only_3d_default

    p = darcy_pressure_only_3d_default()
    assert p.fields == ("p",)
    assert p.pde.params == {"k": 1.0, "mu": 1.0}
