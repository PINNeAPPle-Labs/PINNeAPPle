from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.abstract_three_body_equilibrium import (
    audit_native,
    predicted_ledger,
    run_convergence,
    simulate_native,
)
from pinneapple_simulation.numerical_solvers.abstract_three_body_equilibrium import (
    EquilibriumConfig,
    audit,
    jacobi,
    rhs,
    solve,
)


def test_exact_equilateral_equilibrium():
    c = EquilibriumConfig(dx=0.0, dy=0.0)
    assert np.max(abs(rhs(c, np.zeros(4)))) < 1e-14
    r = solve(c)
    assert np.max(abs(r["state"])) < 1e-13
    assert abs(jacobi(c, np.zeros(4)) - (3 - c.mass_fraction + c.mass_fraction**2)) < 1e-14


def test_step_refinement_and_invariant():
    errors = []
    for n in (20, 40, 80, 160):
        c = EquilibriumConfig(n_steps=n)
        d = audit(c, solve(c))
        assert d["midpoint_residual_scaled"] < 1e-8
        assert d["jacobi_drift_scaled"] < 0.001
        errors.append(d["reference_relative_l2"])
    assert np.all(np.array(errors[1:]) < 0.3 * np.array(errors[:-1]))


@pytest.mark.parametrize(
    "arg,value",
    [("duration", 12.0), ("mass_fraction", 0.1), ("dx", 0.1), ("dy", np.nan), ("n_steps", 4)],
)
def test_outside_local_scope(arg, value):
    with pytest.raises(ValueError):
        solve(replace(EquilibriumConfig(), **{arg: value}))


def test_native_tamper_and_prediction(tmp_path):
    c = EquilibriumConfig()
    _, _, q, y = simulate_native({}, {}, tmp_path / "case")
    f = tmp_path / "case" / "native_fields.npz"
    d = audit_native(f, {}, {}, q, y)
    assert d["initial_relative"] == 0.0
    assert predicted_ledger(c, y)["initial_relative"] == 0.0
    wrong = y.copy()
    wrong[0, 0] += 0.01
    assert predicted_ledger(c, wrong)["initial_relative"] > 0.05
    with pytest.raises(ValueError, match="mismatch"):
        audit_native(f, {}, {}, q, wrong)
    with np.load(f) as a:
        arrays = {k: a[k] for k in a.files}
    arrays["jacobi"][4] += 0.1
    np.savez_compressed(f, **arrays)
    assert audit_native(f, {}, {}, q, y)["jacobi_archive_error"] > 0.09


def test_convergence_archive(tmp_path):
    r = run_convergence(tmp_path / "study")
    assert r["steps_160"]["reference_relative_l2"] < r["steps_80"]["reference_relative_l2"]
