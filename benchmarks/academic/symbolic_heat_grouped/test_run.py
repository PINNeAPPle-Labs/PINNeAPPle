import itertools

import numpy as np
import torch

from pinneapple_physics.symbolic_pde.text import compile_expr, derivative_keys
from run import GROUPS, Surrogate, exact, native, residual, study, symbolic


def test_original_symbolic_equation_and_manufactured_terms():
    s = symbolic()
    assert not s.issues()
    assert set(derivative_keys(s.pdes[0].residual)) == {"u__t", "u__xx", "u__yy"}
    x, y, t = np.array([0.2, 0.6]), np.array([0.3, 0.7]), np.array([0.01, 0.02])
    alpha = 0.1
    a = 0.15
    first = exact(x, y, t, alpha, 0.0)
    second = exact(x, y, t, alpha, a) - first
    env = {
        "u__t": -alpha * np.pi**2 * (2 * first + 5 * second),
        "u__xx": -(np.pi**2) * (first + 4 * second),
        "u__yy": -(np.pi**2) * (first + second),
        "alpha": alpha,
    }
    np.testing.assert_allclose(compile_expr(s.pdes[0].residual)(env), 0.0, atol=1e-12)


def test_independent_mesh_time_and_energy():
    r = study()
    for key in ("space", "time"):
        err = [v["relative_l2"] for v in r[key]]
        assert all(a > b for a, b in itertools.pairwise(err))
        assert all(
            v["energy_relative"] < 1e-10 and v["cn_residual_relative"] < 1e-9
            for v in r[key]
        )
    _, _, u, _ = native(0.1, 0.15)
    assert np.max(np.abs(u[:, 0, :])) == 0.0
    assert np.max(np.abs(u[:, -1, :])) == 0.0


def test_hard_conditions_and_gradients():
    net = Surrogate()
    q = torch.tensor(
        [
            [0.0, 0.3, 0.01, 0.1, 0.15],
            [0.3, 0.4, 0.0, 0.1, 0.15],
            [0.4, 0.5, 0.02, 0.15, -0.1],
        ],
        dtype=torch.float32,
    )
    assert abs(float(net(q)[0].detach())) < 1e-6
    assert abs(float(net(q)[1].detach()) - exact(0.3, 0.4, 0.0, 0.1, 0.15)) < 1e-6
    r, _, _ = residual(net, q, compile_expr(symbolic().pdes[0].residual, "torch"))
    assert torch.isfinite(r).all()
    r.square().mean().backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters()
    )
    assert (
        len(set().union(*map(set, GROUPS.values())))
        == sum(map(len, GROUPS.values()))
        == 20
    )
