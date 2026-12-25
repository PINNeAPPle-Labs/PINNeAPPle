import numpy as np
import pytest

from examples.industrial_lpm.advanced_mechanics import coupon_deck
from examples.industrial_lpm.civil_profiled_plasticity import (
    LIMITS,
    audit_native,
    execute,
    mises,
    uniform_limit,
)
from pinneapple_simulation.external_solvers.calculix.runner import ccx_executable

G = dict(length_m=0.05, grip_width_m=0.0105, depth_m=0.0095, gauge_ratio=0.7)
OPERATING = dict(
    young_modulus_pa=2e9,
    poisson_ratio=0.285,
    yield_stress_pa=1e7,
    hardening_modulus_pa=1e8,
    peak_compression=0.014,
)


def test_mesh_increment_and_legacy_contract():
    a, m, _, _ = coupon_deck(G, OPERATING)
    b, n, _, _ = coupon_deck(G, OPERATING, axial_refinement=2, cross_refinement=2, increment=0.025)
    assert len(n.cells) == 8 * len(m.cells)
    assert ".025, 1., 1e-8, .05" in a and "0.0125, 1., 1e-8, 0.025" in b
    assert np.allclose(n.nodes.min(0), m.nodes.min(0)) and np.allclose(
        n.nodes.max(0), m.nodes.max(0)
    )
    with pytest.raises(ValueError):
        coupon_deck(G, OPERATING, increment=0.1)


def test_independent_constitutive_controls():
    e = uniform_limit(G | {"gauge_ratio": 1.0}, OPERATING)
    assert 0 < e["peak_peeq"] < OPERATING["peak_compression"]
    np.testing.assert_allclose(
        mises(np.array([[3.0, 3.0, 3.0, 0, 0, 0], [1.0, 0, 0, 0, 0, 0], [0, 0, 0, 2.0, 0, 0]])),
        [0.0, 1.0, 2 * np.sqrt(3)],
    )


@pytest.mark.skipif(not ccx_executable(), reason="native CalculiX unavailable")
def test_native_refined_audit_and_tamper(tmp_path):
    opts = dict(axial_refinement=1, cross_refinement=1, increment=0.05)
    folder = tmp_path / "native"
    _, q, v, diag = execute(G, OPERATING, folder, **opts)
    assert all(diag[k] <= limit for k, limit in LIMITS.items())
    assert diag["peak_peeq"] > 0 and diag["residual_shortening_m"] > 0
    assert audit_native(folder / "native_fields.npz", G, OPERATING, q, v, opts) == diag
    with pytest.raises(ValueError):
        audit_native(folder / "native_fields.npz", G, OPERATING, q, v + 1, opts)


def test_fixed_retry_preserves_rejected_native_branch(tmp_path, monkeypatch):
    from examples.industrial_lpm import civil_profiled_plasticity as mod

    calls = []
    folder = tmp_path / "coupon"

    def fake(g, o, where, **options):
        where.mkdir()
        calls.append((g, o, options))
        if not options:
            (where / "native_rejected.txt").write_text("actual failure marker")
            raise ValueError(
                "native profile coupon compression/free unload/plasticity screen failed"
            )
        (where / "provenance.json").write_text("{}")
        return "success"

    monkeypatch.setattr(mod, "execute", fake)
    assert mod.execute_adaptive(G, OPERATING, folder) == "success"
    assert calls == [(G, OPERATING, {}), (G, OPERATING, {"increment": 0.0125})]
    assert (folder / "failed_increment_0.025" / "native_rejected.txt").is_file()
