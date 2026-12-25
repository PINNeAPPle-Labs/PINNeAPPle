"""Independent mathematical Volterra causality checks."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import quad

from examples.industrial_lpm.volterra_unit_exp import (
    audit_native,
    predicted_ledger,
    run_convergence,
    simulate_native,
)
from pinneapple_physics.closed_form.integral_equations import volterra_unit_exp_source
from pinneapple_simulation.numerical_solvers.volterra_unit_exp import (
    VolterraConfig,
    audit,
    exact,
    solve,
    source,
)


def test_legacy_and_exact_independent_integral():
    c = VolterraConfig()
    x = np.linspace(0, 1, 129)
    assert np.allclose(source(c, x), volterra_unit_exp_source(x), rtol=0, atol=5e-16)
    assert np.array_equal(exact(c, x), np.exp(x))
    for lam in (-1.5, 0.0, 1.6):
        conf = replace(c, length=1.1, amplitude=1.2, exponent=1.35, lam=lam, perturbation=0.1)
        for point in (0.0, 0.23, 0.55, 0.73, 1.1):
            m = quad(
                lambda s, conf=conf: float(exact(conf, s)),
                0,
                point,
                points=[0.55] if point > 0.55 else None,
            )[0]
            assert np.isclose(
                exact(conf, point), source(conf, point) + lam * m, rtol=1e-12, atol=1e-12
            )
    assert audit(c, solve(c))["exact_relative_l2"] < 1e-5


def test_causality_and_zero_lambda():
    c = VolterraConfig(length=1.1, lam=1.6, perturbation=0.12)
    a = solve(c)
    b = solve(replace(c, perturbation=0))
    m = c.panels // 2
    assert np.array_equal(a["nodal_solution"][: m + 1], b["nodal_solution"][: m + 1])
    assert np.max(abs(a["nodal_solution"][m + 1 :] - b["nodal_solution"][m + 1 :])) > 0.01
    z = solve(replace(c, lam=0))
    assert np.array_equal(z["nodal_solution"], z["forcing"])


def test_convergence(tmp_path):
    s = run_convergence(tmp_path / "study")
    assert 1.95 < s["observed_order"] < 2.05
    assert s["causal_prefix_max_difference"] == 0
    assert s["resolutions"]["panels_8"]["native_screen"] == "REJECT"
    assert s["resolutions"]["panels_128"]["native_screen"] == "PASS"


def test_archive_and_learned(tmp_path):
    c = VolterraConfig(perturbation=0.08)
    folder = tmp_path / "native"
    _, _, q, y = simulate_native({}, {}, folder, config=c)
    assert (
        audit_native(folder / "native_fields.npz", {}, {}, q, y, config=c)[
            "native_residual_relative"
        ]
        < 1e-12
    )
    assert max(predicted_ledger(c, q, y).values()) < 1e-10
    assert predicted_ledger(c, q, y + 0.2)["initial_value_relative"] > 0.19
    assert predicted_ledger(c, q, y + 0.2)["causal_integral_residual"] > 0.01
    with np.load(folder / "native_fields.npz", allow_pickle=False) as f:
        r = {k: f[k] for k in f.files}
    r["prefix_integral"][30] += 0.1
    np.savez_compressed(folder / "native_fields.npz", **r)
    with pytest.raises(ValueError, match="Causal ledger invalid"):
        audit_native(folder / "native_fields.npz", {}, {}, q, y, config=c)
