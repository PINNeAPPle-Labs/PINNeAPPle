from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.synthetic_passive_tracer_sheet import (
    audit_native,
    predicted_ledger,
    simulate_native,
)
from pinneapple_simulation.numerical_solvers.synthetic_passive_tracer_sheet import (
    TracerConfig,
    analytic_cell_average,
    audit,
    mesh,
    solve,
)


@pytest.mark.parametrize("removal", [0.0, 0.18])
def test_exact_fourier_control(removal):
    c = TracerConfig(homogeneous=True, removal=removal, nx=48, ny=8, n_steps=240)
    r = solve(c)
    d = audit(c, r)
    assert d["analytic_relative_l2"] < 0.01
    ref = analytic_cell_average(c, np.array([0.0, c.duration]))
    assert np.max(abs(ref[0])) == 0.0
    assert np.max(abs(np.diff(r["concentration"], axis=2))) < 1e-10
    assert d["removed_inventory"] == 0.0 if removal == 0 else d["removed_inventory"] > 0.0


def test_heterogeneous_inventory():
    c = TracerConfig()
    r = solve(c)
    d = audit(c, r)
    assert d["mean_transverse_gradient"] > 1e-3
    assert d["injected_inventory"] == pytest.approx(
        d["final_inventory"] + d["removed_inventory"], rel=1e-10
    )
    assert (
        max(
            d[k]
            for k in (
                "local_inventory_relative",
                "global_inventory_relative",
                "range_excess_scaled",
                "impermeable_flux_relative",
            )
        )
        < 1e-9
    )
    assert np.min(np.diff(r["concentration"], axis=0)) >= -1e-10


def test_time_refinement():
    err = []
    for n in (40, 80, 160):
        c = TracerConfig(homogeneous=True, nx=64, ny=8, n_steps=n)
        err.append(audit(c, solve(c))["analytic_relative_l2"])
    assert err[-1] < err[1] < err[0]


@pytest.mark.parametrize(
    "key,v",
    [("contrast", 1.0), ("diffusivity", 0.0), ("removal", -1.0), ("width", np.nan), ("n_steps", 5)],
)
def test_invalid(key, v):
    with pytest.raises(ValueError):
        mesh(replace(TracerConfig(), **{key: v}))


def test_archive_and_prediction_tamper(tmp_path):
    _, _, q, y = simulate_native({}, {}, tmp_path / "case")
    path = tmp_path / "case" / "native_fields.npz"
    d = audit_native(path, {}, {}, q, y)
    assert d["flux_archive_relative"] == 0.0
    assert predicted_ledger(TracerConfig(), y)["startup_monotone_excess_scaled"] == 0.0
    wrong = y.copy()
    wrong[2, 0] = 2.0
    assert predicted_ledger(TracerConfig(), wrong)["range_excess_scaled"] > 0.0
    with np.load(path) as a:
        r = {k: a[k] for k in a.files}
    r["flux_x"][0, 0, 0] += 0.1
    np.savez_compressed(path, **r)
    assert audit_native(path, {}, {}, q, y)["flux_archive_relative"] > 0.0
    r["diffusivity"][0, 0, 0] *= 2
    np.savez_compressed(path, **r)
    with pytest.raises(ValueError, match="mismatch"):
        audit_native(path, {}, {}, q, y)
