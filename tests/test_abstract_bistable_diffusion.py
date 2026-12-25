"""Mathematical Allen–Cahn FV verification without any real population interpretation."""

from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.abstract_bistable_diffusion import (
    audit_native,
    predicted_ledger,
    run_convergence,
    simulate_native,
)
from pinneapple_simulation.numerical_solvers.abstract_bistable_diffusion import (
    BistableConfig,
    audit,
    exact,
    flux,
    solve,
)


def test_exact_limits_and_reaction_budget():
    c = BistableConfig()
    pure = replace(c, alpha=0)
    r = solve(pure)
    d = audit(pure, r)
    assert d["analytic_relative_l2"] < 0.005
    assert np.allclose(r["mass_history"], r["mass_history"][0], atol=1e-12, rtol=0)
    homogeneous = replace(c, amplitude=0, bias=0.3)
    r = solve(homogeneous)
    d = audit(homogeneous, r)
    assert np.allclose(r["history"][-1], exact(homogeneous, c.duration), rtol=1e-5)
    assert d["mass_final"] > d["mass_initial"]
    assert d["global_source_balance_relative"] < 1e-12


def test_nontrivial_local_balance_bounds_and_symmetry():
    c = BistableConfig()
    r = solve(c)
    d = audit(c, r)
    assert (
        max(
            d[k]
            for k in (
                "local_update_max",
                "reaction_archive_relative",
                "global_source_balance_relative",
                "bound_violation",
                "wall_flux_max",
                "energy_increase_relative",
            )
        )
        < 1e-12
    )
    assert d["energy_final"] < d["energy_initial"]
    assert d["integrated_reaction"] > 0
    u = r["history"][-1]
    assert np.allclose(u, u[::-1, ::-1], atol=1e-12)
    fx, fy = flux(c, u)
    assert np.all(fx[[0, -1]] == 0) and np.all(fy[:, [0, -1]] == 0)
    with pytest.raises(ValueError, match="CFL"):
        BistableConfig(n=96, steps=20)


def test_mesh_and_time(tmp_path):
    d = run_convergence(tmp_path / "study")
    assert 1.9 < d["diffusion_observed_order"] < 2.1
    assert d["nonlinear_mesh_relative_to_48"]["24"] < d["nonlinear_mesh_relative_to_48"]["12"]
    assert d["time_relative_to_640"]["320"] < d["time_relative_to_640"]["40"]


def test_archive_and_snapshot_gates(tmp_path):
    c = BistableConfig()
    folder = tmp_path / "native"
    _, _, q, y = simulate_native({}, {}, folder, config=c)
    assert (
        audit_native(folder / "native_fields.npz", {}, {}, q, y, config=c)[
            "global_source_balance_relative"
        ]
        < 1e-12
    )
    assert max(predicted_ledger(c, q, y).values()) < 1e-12
    bad = y.copy()
    bad[:, 1] = 2
    assert predicted_ledger(c, q, bad)["bound_violation"] == 1
    with np.load(folder / "native_fields.npz", allow_pickle=False) as a:
        r = {k: a[k] for k in a.files}
    r["reaction_integral"][1] += 0.01
    np.savez_compressed(folder / "native_fields.npz", **r)
    with pytest.raises(ValueError, match="reaction_archive_relative"):
        audit_native(folder / "native_fields.npz", {}, {}, q, y, config=c)
