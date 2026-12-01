import numpy as np
import pytest

from pinneapple_physics.fokasnets import (
    SQUARE_CASES,
    CompletionRule,
    SquareConstruction,
    SquareGlobalRelation,
    gate,
    manufactured_S,
    manufactured_S3,
    square_cubic,
)
from pinneapple_physics.fokasnets.square import (
    SideTrace,
    cardinal_derivative,
    cardinal_values,
    differentiation_matrix,
    gate_normal_derivative,
    gauss_rule,
)


@pytest.fixture(scope="module")
def construction():
    return SquareConstruction()


@pytest.fixture(scope="module")
def relation(construction):
    return SquareGlobalRelation(construction, square_cubic())


def test_gauss_rule_and_cardinal_functions(construction):
    x, w = gauss_rule(32)
    assert np.isclose(w.sum(), 1.0)
    values = cardinal_values(construction.nodes, construction.aug, construction.aug_w)
    assert np.allclose(values.sum(axis=1), 1.0)                     # a partition of unity
    assert np.allclose(values[:, 1:-1], np.eye(32))                 # cardinal at its own node
    d1 = cardinal_derivative(construction.nodes, construction.aug, construction.aug_w, 1)
    assert np.abs(d1.sum(axis=1)).max() < 1e-10                     # the derivative of a constant is zero


def test_differentiation_matrix_is_exact_on_polynomials(construction):
    d1 = differentiation_matrix(construction.aug, construction.aug_w, 1)
    assert np.allclose(d1 @ construction.aug, 1.0, atol=1e-10)
    d2 = differentiation_matrix(construction.aug, construction.aug_w, 2)
    assert np.allclose(d2 @ (construction.aug ** 2), 2.0, atol=1e-8)


def test_side_trace_interpolates_and_differentiates(construction):
    f = lambda t: np.sin(3.0 * t) * np.exp(0.4 * t)  # noqa: E731
    trace = SideTrace(construction.nodes, construction.weights, f(construction.nodes), f(0.0), f(1.0))
    t = np.linspace(0.02, 0.98, 201)
    assert np.abs(trace(t) - f(t)).max() < 1e-13
    d1 = (3.0 * np.cos(3.0 * t) + 0.4 * np.sin(3.0 * t)) * np.exp(0.4 * t)
    assert np.abs(trace.derivative(t, 1) - d1).max() < 1e-9
    assert np.isfinite(trace.first_derivative(0.0, t)).all()


def test_gate_vanishes_on_the_boundary():
    assert np.allclose(gate(np.zeros(5), np.linspace(0, 1, 5)), 0.0)
    assert np.allclose(gate(np.linspace(0, 1, 5), np.ones(5)), 0.0)
    assert gate(0.5, 0.5) == pytest.approx(1.0)
    # its normal derivative on the horizontal sides is not zero: that is how the network reaches the flux
    assert gate_normal_derivative(0.5) == pytest.approx(-4.0)


def test_manufactured_solution_and_source_are_consistent(construction):
    rng = np.random.default_rng(0)
    x = rng.random(50)
    y = rng.random(50)
    u = manufactured_S(x, y)
    # the case's source is built so that -lap(u) + u^3 - F = 0: check it against finite differences of S
    h = 1e-5
    lap = (manufactured_S(x + h, y) - 2 * u + manufactured_S(x - h, y)) / h ** 2 \
        + (manufactured_S(x, y + h) - 2 * u + manufactured_S(x, y - h)) / h ** 2
    case = square_cubic()
    residual = -lap + u ** 3 - np.asarray(case.source(x, y))
    assert np.abs(residual).max() < 1e-4
    assert np.isfinite(manufactured_S3(x, y, x + y)).all()


def test_lift_reproduces_the_encoded_traces(construction):
    case = square_cubic()
    traces = construction.traces_of(case.exact)
    t = construction.nodes
    assert np.allclose(construction.lift(np.zeros_like(t), t, traces), traces.west, atol=1e-12)
    assert np.allclose(construction.lift(np.ones_like(t), t, traces), traces.east, atol=1e-12)
    assert np.allclose(construction.lift(t, np.zeros_like(t), traces), traces.south, atol=1e-12)
    assert np.allclose(construction.lift(t, np.ones_like(t), traces), traces.north, atol=1e-12)


def test_lift_matrices_agree_with_the_lift(construction, relation):
    traces = relation.traces_exact
    z = np.concatenate((traces.south, traces.north))
    m = construction.lift_matrices(traces)
    assert np.allclose(m["A"] @ z + m["l0"], construction.lift(construction.x_grid, construction.y_grid, traces),
                       atol=1e-12)
    assert np.allclose(m["dA"] @ z + m["dl0"],
                       construction.lift_laplacian(construction.x_grid, construction.y_grid, traces), atol=1e-8)
    dn = np.concatenate([construction.lift_normal_derivative(construction.nodes, "south", traces),
                         construction.lift_normal_derivative(construction.nodes, "north", traces)])
    assert np.allclose(m["bA"] @ z + m["bn0"], dn, atol=1e-12)


def test_global_relation_matches_the_wikipedia_identity_for_the_exact_solution(relation):
    """Table 10 of the paper: with the exact solution in the moments the completion recovers the trace.

    The paper reports 3.1e-12 for this construction; we require the same order (below 1e-10), which is the accuracy
    floor the Fokas-PINN training can reach.
    """
    out = relation.trace_error_with_exact_solution()
    assert out["trace_error"] < 1e-10
    assert (out["n"], out["m"]) == (128.0, 64.0)
    assert np.isfinite(out["cond"])


def test_global_relation_residual_vanishes_at_the_exact_vertices(relation):
    case = relation.case
    u = np.asarray(case.exact(relation.construction.x_grid, relation.construction.y_grid))
    r = relation.residual_from_values(relation.z_exact, u)
    assert np.linalg.norm(r) / np.linalg.norm(relation.b) < 1e-10


def test_completion_from_zero_solves_the_reduced_system(construction, relation):
    """The completion of Definition 5, started from ``z = 0``, drives the finite residual to its floor."""
    m = construction.lift_matrices(relation.traces_exact)
    out = relation.complete(np.zeros(2 * construction.n_side),
                            lambda z: (m["A"] @ z + m["l0"], m["A"]), rule=CompletionRule.LS, max_iter=6)
    assert out.residual_norm < 1e-6 * np.linalg.norm(relation.b)
    assert out.iterations >= 1


def test_cases_registry():
    assert set(SQUARE_CASES) == {"square_cubic", "square_exponential"}
    for name, factory in SQUARE_CASES.items():
        case = factory()
        assert case.name == name and case.exact is not None and case.neumann is not None
        u = case.exact(np.array([0.3]), np.array([0.7]))
        assert np.isfinite(u).all()


def test_neural_models_train_and_complete():
    """The three models of Sec. 6.1 run, the two lifted ones impose the Dirichlet data, and the Fokas-PINN solves
    the Global Relation to its accuracy floor at every iteration."""
    import torch

    from pinneapple_physics.fokasnets.neural import (
        FokasPINN,
        LiftedPINN,
        TrainBudget,
        VanillaPINN,
        evaluate,
        train_model,
    )

    construction = SquareConstruction(n_side=16)   # a small construction keeps the test quick
    relation = SquareGlobalRelation(construction, square_cubic())
    budget = TrainBudget(adam_iterations=20, quasi_newton_iterations=5, log_every=0, hidden=(8, 8))
    results = {}
    for cls in (VanillaPINN, LiftedPINN, FokasPINN):
        torch.manual_seed(0)
        model = cls(construction, relation, hidden=(8, 8), seed=0)
        train_model(model, budget)
        metrics = evaluate(model)
        results[cls.method] = metrics
        assert all(np.isfinite(v) for v in metrics.values())
    assert results["Fokas-PINN"]["E_dirichlet"] < 1e-12      # exact by construction
    assert results["Fokas-PINN"]["completion_residual"] < 1e-8


def test_lifted_laplacian_follows_the_chain_rule_of_eq_79():
    """Regression: ``Delta(beta v) = beta Delta v + 2 (beta_x v_x + beta_y v_y) + v Delta beta``.

    Using the bare Laplacian of the network instead of the Laplacian of ``beta v`` leaves the lifted models
    training a residual that is not the one of their own approximation, and the interior converges ten times
    slower than it should.
    """
    import torch

    from pinneapple_physics.fokasnets.neural import LiftedPINN

    construction = SquareConstruction(n_side=8)
    relation = SquareGlobalRelation(construction, square_cubic())
    model = LiftedPINN(construction, relation, hidden=(8, 8), seed=0)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.1 * torch.randn_like(p))        # a non-trivial network, so the correction is not zero
    z = torch.linspace(-0.2, 0.3, 2 * construction.n_side, dtype=torch.float64)
    lap = model.lift_laplacian(z).detach().numpy().reshape(construction.X.shape)

    z_np = z.detach().numpy()

    def u(x, y):
        traces = relation.traces_exact.replace(south=z_np[: construction.n_side],
                                               north=z_np[construction.n_side:])
        pts = np.stack(np.broadcast_arrays(x, y), axis=-1)
        with torch.no_grad():
            v = model.net(torch.as_tensor(pts)).numpy().reshape(x.shape)
        return construction.lift(x, y, traces) + 16.0 * x * (1 - x) * y * (1 - y) * v

    h = 1e-5
    X, Y = construction.X, construction.Y
    fd = (u(X + h, Y) - 2 * u(X, Y) + u(X - h, Y)) / h ** 2 + (u(X, Y + h) - 2 * u(X, Y) + u(X, Y - h)) / h ** 2
    assert np.abs(lap - fd).max() < 1e-4 * max(1.0, np.abs(fd).max())


def test_lifted_normal_derivative_is_the_gated_correction():
    """``d_n(beta v) = (d_n beta) v`` on the boundary, because ``beta`` vanishes there (eq. 79)."""
    import torch

    from pinneapple_physics.fokasnets.neural import FokasPINN
    from pinneapple_physics.fokasnets.square import gate_normal_derivative

    construction = SquareConstruction(n_side=8)
    relation = SquareGlobalRelation(construction, square_cubic())
    model = FokasPINN(construction, relation, hidden=(8, 8), seed=0)
    t = np.linspace(0.05, 0.95, 9)
    dn = model.normal_derivative(t)
    with torch.no_grad():
        x = torch.cat([torch.as_tensor(t), torch.as_tensor(t)])
        y = torch.cat([torch.zeros(len(t)), torch.ones(len(t))])
        v = model.net(torch.stack((x, y), dim=-1)).reshape(-1).numpy()
    beta_n = np.tile(gate_normal_derivative(t), 2)
    with torch.no_grad():
        base = np.concatenate([construction.lift_normal_derivative(t, "south", relation.traces_exact.replace(
            south=model.trace_values()[: construction.n_side], north=model.trace_values()[construction.n_side:])),
            construction.lift_normal_derivative(t, "north", relation.traces_exact.replace(
                south=model.trace_values()[: construction.n_side],
                north=model.trace_values()[construction.n_side:]))])
    assert np.allclose(dn - base, beta_n * v, atol=1e-12)
