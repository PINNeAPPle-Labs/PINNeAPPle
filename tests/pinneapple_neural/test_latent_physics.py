"""Physics-informed training in latent space (issue #472), on problems with a closed-form answer.

Each of the three pieces is checked twice over: once against the closed form it is supposed to reproduce, and once
against its own data-only baseline at the same budget -- same architecture, same initialisation, same number of
optimiser steps, same collocation or measurement points. The measured numbers and what they say are in
``docs/guides/latent_physics.md``; where a case does *not* show the expected benefit, the test asserts the measured
relation instead of a tolerance loosened to make it look better.
"""
from __future__ import annotations

import math

import pytest
import sympy as sp
import torch

from pinneapple_neural.architectures.latent_physics import (
    GridResidual,
    LatentPINN,
    MeshLaplacianResidual,
    PhysicsInformedMeshGraphNet,
    anchor_condition,
    fit_autoencoder,
    fit_latent_pinn,
    mesh_laplacian,
    search_latent_code,
    value_condition,
)
from pinneapple_neural.architectures.latent_physics.registry import LatentPhysicsCatalog
from pinneapple_neural.architectures.registry import ModelRegistry
from pinneapple_neural.architectures.rom import POD, fit_physics_informed_rom
from pinneapple_physics.symbolic_pde import GridAxisSpec, SymbolicPDE

torch.set_num_threads(1)          # these models are small; the thread pool costs more than it saves

K = 0.1                           # diffusivity shared by every heat-equation case below
NX = 32                           # interior grid points the initial condition is sampled at
MODES = 4                         # the family is the span of four sine modes
DT = 0.05


# ---------------------------------------------------------------------------
# The reference fields
# ---------------------------------------------------------------------------

def _sines() -> torch.Tensor:
    """(NX, MODES) values of sin(m pi x) at the interior grid points."""
    x = torch.linspace(0.0, 1.0, NX + 2)[1:-1]
    return torch.stack([torch.sin(m * math.pi * x) for m in range(1, MODES + 1)], dim=1)


SINES = _sines()


def sample_coefficients(n: int, generator: torch.Generator) -> torch.Tensor:
    """The four mode amplitudes of ``n`` instances of the family (a fixed per-mode scale keeps them comparable)."""
    scale = torch.tensor([1.0, 0.6, 0.45, 0.35])
    return torch.randn(n, MODES, generator=generator) * scale


def initial_condition(coefficients: torch.Tensor) -> torch.Tensor:
    """(n, MODES) mode amplitudes -> (n, NX) initial condition on the interior grid."""
    return coefficients @ SINES.t()


def coefficients_of(initial: torch.Tensor) -> torch.Tensor:
    """(n, NX) -> (n, MODES): exact, because the initial condition *is* a sum of these modes."""
    return torch.linalg.lstsq(SINES, initial.t()).solution.t()


def heat_solution(coefficients: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """The closed-form solution of u_t = K u_xx with u(0)=u(1)=0 and a four-mode initial condition.

    ``coefficients`` is ``(n, MODES)`` and ``x``, ``t`` are ``(M,)``: returns ``(n, M)``.
    """
    x = x.reshape(-1)
    t = t.reshape(-1)
    out = torch.zeros(coefficients.shape[0], x.shape[0], dtype=x.dtype)
    for m in range(1, MODES + 1):
        decay = torch.exp(-K * m**2 * math.pi**2 * t)
        out = out + coefficients[:, m - 1:m] * decay.unsqueeze(0) * torch.sin(m * math.pi * x).unsqueeze(0)
    return out


def heat_pde() -> SymbolicPDE:
    """u_t - K u_xx = 0, differentiated through the model at scattered collocation points."""
    x, t = sp.symbols("x t")
    u = sp.Function("u")
    return SymbolicPDE(u(t, x).diff(t) - K * u(t, x).diff(x, 2), coord_syms=[x, t], field_syms=[u])


# ---------------------------------------------------------------------------
# The residual itself: a known-answer check before anything is trained on it
# ---------------------------------------------------------------------------

def _heat_trajectory(n_steps: int = 40, coefficients: torch.Tensor | None = None) -> torch.Tensor:
    """(1, n_steps, NX) exact trajectory of one instance on an interior grid."""
    if coefficients is None:
        coefficients = torch.tensor([[1.0, 0.6, 0.0, 0.0]])
    x = torch.linspace(0.0, 1.0, NX + 2)[1:-1]
    t = torch.arange(n_steps) * DT
    grid_x, grid_t = torch.meshgrid(x, t, indexing="ij")     # both (NX, n_steps), x varying along rows
    field = heat_solution(coefficients, grid_x.reshape(-1), grid_t.reshape(-1))
    return field.reshape(1, NX, n_steps).permute(0, 2, 1)    # (1, n_steps, NX)


def _grid_residual(n_steps: int) -> GridResidual:
    x, t = sp.symbols("x t")
    u = sp.Function("u")
    pde = SymbolicPDE(
        u(t, x).diff(t) - K * u(t, x).diff(x, 2), coord_syms=[x, t], field_syms=[u],
        grad_method="finite_difference",
        # L is the extent the n grid points span: n cells of width dx, so L = n * dx = n / (NX + 1)
        grid=GridAxisSpec(coord_names=("x", "t"), dims=(-1, -2), L=(NX / (NX + 1), n_steps * DT)),
    )
    return GridResidual(pde, field="u", border=1)


def test_the_grid_residual_vanishes_on_the_closed_form_and_not_off_it():
    trajectory = _heat_trajectory()
    residual = _grid_residual(trajectory.shape[1])

    # the residual is measured against the size of the terms it compares: u_t is of order K pi^2 u
    scale = K * math.pi**2 * float(trajectory.abs().max())
    exact = float(residual({"u": trajectory}).sqrt())
    assert exact / scale < 1e-2, f"residual of the exact solution {exact:.3e} against a term scale of {scale:.3e}"

    perturbed = trajectory + 0.02 * torch.randn(trajectory.shape, generator=torch.Generator().manual_seed(0))
    off = float(residual({"u": perturbed}).sqrt())
    assert off > 100 * exact, "a 2 % perturbation of the field must show up in the residual"


def test_the_mesh_laplacian_is_the_five_point_stencil():
    n = 17
    step = 1.0 / (n - 1)
    axis = torch.linspace(0.0, 1.0, n)
    pos = torch.stack(torch.meshgrid(axis, axis, indexing="ij"), dim=-1).reshape(-1, 2)

    edges = []
    for i in range(n):
        for j in range(n):
            node = i * n + j
            if i + 1 < n:
                edges += [[node, node + n], [node + n, node]]
            if j + 1 < n:
                edges += [[node, node + 1], [node + 1, node]]
    edge_index = torch.tensor(edges).t()

    field = (torch.sin(math.pi * pos[:, 0]) * torch.sin(math.pi * pos[:, 1]))
    laplacian = mesh_laplacian(field[None, :, None], edge_index, pos[None])[0, :, 0]

    # the same operator written out by hand on the interior of the grid
    grid = field.reshape(n, n)
    stencil = torch.zeros_like(field).reshape(n, n)
    stencil[1:-1, 1:-1] = (grid[2:, 1:-1] + grid[:-2, 1:-1] + grid[1:-1, 2:] + grid[1:-1, :-2]
                           - 4.0 * grid[1:-1, 1:-1]) / step**2
    interior = torch.zeros(n, n, dtype=torch.bool)
    interior[1:-1, 1:-1] = True
    interior = interior.reshape(-1)

    assert float((laplacian - stencil.reshape(-1))[interior].abs().max()) < 1e-4

    # and the stencil is a second-order discretisation of the continuous Laplacian, not an exact one
    analytic = -2.0 * math.pi**2 * field
    relative = float((laplacian - analytic)[interior].abs().max()) / float(analytic[interior].abs().max())
    assert 1e-3 < relative < 5e-2, f"the 5-point truncation error should be O(h^2) here, measured {relative:.3e}"


def test_the_residual_refuses_an_autograd_pde():
    with pytest.raises(ValueError, match="finite_difference"):
        GridResidual(heat_pde())


# ---------------------------------------------------------------------------
# Item 3 -- the residual on the decoded trajectory of a latent ROM
# ---------------------------------------------------------------------------

def _rom_case(n_steps: int = 40):
    trajectory = _heat_trajectory(n_steps)
    pod = POD(r=2, center=False).fit(trajectory.reshape(-1, NX))
    residual = _grid_residual(n_steps)
    return trajectory, pod, residual


@pytest.mark.parametrize("kind", ["pod", "opinf"])
def test_the_rom_residual_does_not_beat_the_data_it_is_fitted_to(kind):
    """The finding, measured: on a case the snapshots resolve, the residual does not improve the trajectory.

    Fitted on 40 exact snapshots, the data-only ROM reproduces the closed form to 1e-5 relative for both the linear
    (``pod``) and the quadratic (``opinf``) operator -- there is nothing left for a physical constraint to add, and
    where the data does determine the operator the finite-difference residual is the *less* accurate of the two (its
    own time-stencil truncation is around 1e-3 relative). What the residual does do is push the decoded trajectory
    towards the governing equation, which is the mechanism working; the trajectory error then comes out 24x worse on
    the linear path and 7 % better on the quadratic one -- the noise of a fit that is already at 1e-5, not a gain. The
    guide records the one regime where the term did earn its keep (noisy snapshots, an operator the data alone leaves
    unstable), which is too sensitive to the weight to pin down in a test.

    The last assertion is a recorded finding, not a tolerance: when a future change makes the physics term pay off
    here, that line is what should be updated, with the new number.
    """
    trajectory, pod, residual = _rom_case()
    a0 = pod.encode(trajectory[0, 0][None])

    rom = fit_physics_informed_rom(
        trajectory, pod=pod, residual=residual, field_shape=(NX,), kind=kind, weight_residual=1e-2, epochs=200,
    )
    steps = trajectory.shape[1] - 1
    data_only = rom.predict(a0, steps, refined=False)[0]
    refined = rom.predict(a0, steps, refined=True)[0]

    def relative(field):
        return float((field - trajectory[0]).norm() / trajectory[0].norm())

    # the mechanism works: the refined operator's trajectory satisfies the equation better than the fitted one
    assert float(rom.residual_of(rom.rollout(a0, steps, refined=True))) < \
        float(rom.residual_of(rom.rollout(a0, steps, refined=False)))

    # the fit is good enough for the comparison to mean something
    assert relative(data_only) < 1e-3, "the data-only ROM must reproduce the closed form"

    # the finding: the physics term does not improve it here
    assert relative(refined) >= 0.9 * relative(data_only), (
        f"measured ratio {relative(refined) / relative(data_only):.2f}: the finding in docs/guides/"
        f"latent_physics.md says the residual does not improve a data-resolved ROM; if it now does, update that"
    )


# ---------------------------------------------------------------------------
# Item 1 -- LatentPINN: the residual over a distribution of latent codes
# ---------------------------------------------------------------------------

N_INSTANCES = 8
N_POINTS = 256
EPOCHS = 1500
ANCHOR = torch.stack([torch.linspace(0.0, 1.0, NX + 2)[1:-1], torch.zeros(NX)], dim=1)   # the grid at t = 0
WALLS = torch.stack([torch.tensor([0.0, 1.0]).repeat(8), torch.rand(16, generator=torch.Generator().manual_seed(5))],
                    dim=1)
WALL_VALUES = torch.zeros(16)


def _latent_case():
    """The shared budget: one autoencoder (stage 1), and one trunk (stage 2) per training run."""
    torch.manual_seed(0)
    model = LatentPINN(input_dim=NX, latent_dim=MODES, coord_dim=2, hidden_dim=32, n_layers=3)
    pool = initial_condition(sample_coefficients(512, torch.Generator().manual_seed(1)))
    fit_autoencoder(model.encoder, pool, epochs=400, lr=3e-3, seed=2)
    with torch.no_grad():
        reconstruction = float((model.decode(model.encode(pool)) - pool).norm() / pool.norm())
    return model, reconstruction


def _sample_instance(generator):
    return initial_condition(sample_coefficients(N_INSTANCES, generator))


def _collocation(generator):
    return torch.stack([torch.rand(N_POINTS, generator=generator), torch.rand(N_POINTS, generator=generator)], dim=1)


def _solution_at(inputs, points):
    """The known solution at those points for those instances -- what the data-only baseline is trained on."""
    coefficients = coefficients_of(inputs)
    x, t = points[:, 0], points[:, 1]
    out = torch.zeros(x.shape[0])
    for m in range(1, MODES + 1):
        out = out + coefficients[:, m - 1] * torch.exp(-K * m**2 * math.pi**2 * t) * torch.sin(m * math.pi * x)
    return out.reshape(-1, 1)


_TRAINED: dict[float, torch.nn.Module] = {}


def _trained(residual_weight: float):
    """One trained trunk per setting, kept for the whole module: two tests look at the same model."""
    if residual_weight not in _TRAINED:
        encoder_state = {k: v.clone() for k, v in _latent_case()[0].encoder.state_dict().items()}
        _TRAINED[residual_weight] = _train_latent(encoder_state, residual_weight=residual_weight)
    return _TRAINED[residual_weight]


def _train_latent(encoder_state, *, residual_weight: float, seed: int = 0):
    model = LatentPINN(input_dim=NX, latent_dim=MODES, coord_dim=2, hidden_dim=32, n_layers=3)
    model.encoder.load_state_dict(encoder_state)
    conditions = (anchor_condition(ANCHOR, model.decode), value_condition(WALLS, WALL_VALUES, name="bc"))
    torch.manual_seed(seed)
    fit_latent_pinn(
        model, heat_pde(), _sample_instance, collocation=_collocation, conditions=conditions,
        n_instances=N_INSTANCES, epochs=EPOCHS, lr=3e-3, weight_residual=residual_weight,
        sample_solution=None if residual_weight else _solution_at, weight_solution=1.0, seed=seed,
    )
    return model


def _held_out_error(model, n: int = 8, seed: int = 9):
    """Relative L2 of ``model.solve`` on instances it never saw, against the closed form."""
    coefficients = sample_coefficients(n, torch.Generator().manual_seed(seed))
    x = torch.linspace(0.0, 1.0, 33)
    t = torch.linspace(0.0, 1.0, 33)
    grid_x, grid_t = torch.meshgrid(x, t, indexing="ij")
    points = torch.stack([grid_x.reshape(-1), grid_t.reshape(-1)], dim=1)
    exact = heat_solution(coefficients, points[:, 0], points[:, 1])
    errors = []
    for i in range(n):
        predicted = model.solve(initial_condition(coefficients[i:i + 1])[0], points).reshape(-1)
        errors.append(float((predicted - exact[i]).norm() / exact[i].norm()))
    return torch.tensor(errors)


def test_the_autoencoder_learns_the_code_of_the_family():
    _, reconstruction = _latent_case()
    assert reconstruction < 0.05, f"the autoencoder reproduces the initial conditions to {reconstruction:.3f}"


def test_latent_pinn_solves_an_instance_it_never_saw_without_retraining():
    """Encode, then predict -- and compare with the same model trained on solutions instead of on the residual.

    Both runs get the same architecture, the same encoder, the same optimiser, the same epochs, the same collocation
    points and the same number of instances per step. The difference is what the trunk is trained on: the physics
    version only ever sees the governing equation (it needs no solution of the PDE), the baseline sees the closed
    form sampled at exactly those points.
    """
    physics = _trained(0.1)
    data_only = _trained(0.0)

    physics_error = _held_out_error(physics)
    data_error = _held_out_error(data_only)

    # both reproduce the family on instances they never saw
    assert float(physics_error.mean()) < 0.35, f"physics-trained held-out error {float(physics_error.mean()):.3f}"
    assert float(data_error.mean()) < 0.35, f"data-trained held-out error {float(data_error.mean()):.3f}"

    # the comparison the issue asks for: the same order of accuracy, from a run that used no solution data at all
    assert float(physics_error.mean()) < 2.0 * float(data_error.mean()), (
        f"physics {float(physics_error.mean()):.3f} against data-only {float(data_error.mean()):.3f}: the measured "
        f"ratio is reported in docs/guides/latent_physics.md"
    )


def test_the_latent_space_can_be_searched_for_the_instance_behind_observations():
    """An inverse problem: fit the code to a handful of observations, then decode it back to the input itself.

    The code is the only unknown -- ``latent_dim`` numbers, whatever the size of the field -- and the recovered input
    is then the answer. Its accuracy is bounded by the forward model's own (about 20 % on a held-out instance), so the
    observation residual and the recovered input are both reported.
    """
    model = _trained(0.1)
    coefficients = sample_coefficients(1, torch.Generator().manual_seed(21))
    x = torch.linspace(0.05, 0.95, 60)
    t = torch.linspace(0.0, 0.9, 15)
    grid_x, grid_t = torch.meshgrid(x, t, indexing="ij")
    points = torch.stack([grid_x.reshape(-1), grid_t.reshape(-1)], dim=1)
    observed = heat_solution(coefficients, points[:, 0], points[:, 1])[0]

    solution = search_latent_code(model, points, observed, n_starts=3, steps=250, lr=0.05, seed=1)
    truth = initial_condition(coefficients)[0]
    recovered = float((solution.instance - truth).norm() / truth.norm())
    assert solution.mismatch < 1e-2, f"the recovered code reproduces the observations to {solution.mismatch:.2e}"
    assert recovered < 0.4, f"recovered initial condition is {recovered:.3f} away from the true one"


# ---------------------------------------------------------------------------
# Item 2 -- the residual on the decoded field of a MeshGraphNet
# ---------------------------------------------------------------------------

MESH_N = 9                        # nodes per side: 81 nodes, 49 interior


def _square_mesh(n: int = MESH_N):
    """A structured mesh as a graph: 4-neighbour edges both ways, plus the interior-node mask."""
    axis = torch.linspace(0.0, 1.0, n)
    pos = torch.stack(torch.meshgrid(axis, axis, indexing="ij"), dim=-1).reshape(-1, 2)
    edges = []
    for i in range(n):
        for j in range(n):
            node = i * n + j
            if i + 1 < n:
                edges += [[node, node + n], [node + n, node]]
            if j + 1 < n:
                edges += [[node, node + 1], [node + 1, node]]
    boundary = torch.zeros(n * n, dtype=torch.bool)
    boundary[[i * n + j for i in range(n) for j in range(n) if i in (0, n - 1) or j in (0, n - 1)]] = True
    return pos, torch.tensor(edges).t(), boundary


MESH_POS, MESH_EDGES, MESH_BOUNDARY = _square_mesh()
MESH_NODES = MESH_POS.shape[0]
TRAIN_AMPLITUDES = (0.5, 0.75, 1.0)
TEST_AMPLITUDES = (0.625, 1.0, 1.25)      # interpolated, trained, and outside the training box


def poisson_solution(amplitude: float):
    """``∇²u = f`` on the unit square with u = sin(pi x) sin(pi y) and zero Dirichlet data: the source is f = -2 pi² u."""
    field = amplitude * torch.sin(math.pi * MESH_POS[:, 0]) * torch.sin(math.pi * MESH_POS[:, 1])
    return field, -2.0 * math.pi**2 * field


SOURCE_SCALE = float((poisson_solution(1.0)[1][~MESH_BOUNDARY] ** 2).mean())


def _graph(amplitude: float):
    from pinneapple_neural.architectures.graphnn.base import GraphBatch

    return GraphBatch(x=torch.full((1, MESH_NODES, 1), float(amplitude)), edge_index=MESH_EDGES, pos=MESH_POS[None])


def _train_mgn(weight: float, seed: int, steps: int = 400):
    """One training run: dense data on three amplitudes, plus the residual at ``weight`` (0 = data-only)."""
    model = PhysicsInformedMeshGraphNet(
        node_in_dim=1, out_dim=1, residual=MeshLaplacianResidual(scale=SOURCE_SCALE), weight=weight,
        pos_dim=2, use_pos=True, hidden_dim=24, n_message_passing=3, decoder_layers=1,
    )
    torch.manual_seed(seed)
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-2)
    schedule = torch.optim.lr_scheduler.ExponentialLR(optimiser, 0.01 ** (1.0 / steps))
    boundary_mask = MESH_BOUNDARY[None, :, None]
    order = list(range(len(TRAIN_AMPLITUDES)))
    for step in range(steps):
        amplitude = TRAIN_AMPLITUDES[order[step % len(order)]]
        field, source = poisson_solution(amplitude)
        model.source = source[None, :, None]
        graph = _graph(amplitude)
        prediction = model(graph).y
        loss = ((prediction - field[None, :, None]) ** 2).mean()
        loss = loss + ((prediction * boundary_mask.to(prediction.dtype)) ** 2).sum() / boundary_mask.sum()
        if weight:
            loss = loss + weight * model.physics_loss(graph, prediction)
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        optimiser.step()
        schedule.step()
    return model


def _mgn_error(model, amplitude: float) -> float:
    field, source = poisson_solution(amplitude)
    model.source = source[None, :, None]
    with torch.no_grad():
        predicted = model(_graph(amplitude)).y[0, :, 0]
    return float((predicted - field).norm() / field.norm())


def test_physics_informed_mesh_graph_net_beats_its_data_only_baseline():
    """Same network, same data, same steps; the only difference is the residual of the decoded field.

    Measured at weight 1e-2 (the guide reports the sweep: 1e-2 helps, 1e-1 and above hurt), over two seeds and three
    amplitudes -- one inside the training box, one trained on, one outside it. Most of the gain is on the seed that
    trained badly without the residual, which is what a physics prior is for; the guide has the per-seed numbers.
    """
    rows = {"data": [], "physics": []}
    for seed in (0, 1):
        rows["data"].append([_mgn_error(_train_mgn(0.0, seed), a) for a in TEST_AMPLITUDES])
        rows["physics"].append([_mgn_error(_train_mgn(1e-2, seed), a) for a in TEST_AMPLITUDES])

    data = torch.tensor(rows["data"]).mean(dim=0)
    physics = torch.tensor(rows["physics"]).mean(dim=0)
    for index, amplitude in enumerate(TEST_AMPLITUDES):
        assert float(physics[index]) < float(data[index]), (
            f"amplitude {amplitude}: physics-informed {float(physics[index]):.3f} against data-only "
            f"{float(data[index]):.3f}"
        )


def test_the_mesh_residual_refuses_a_graph_without_positions():
    from pinneapple_neural.architectures.graphnn.base import GraphBatch

    model = PhysicsInformedMeshGraphNet(node_in_dim=1, out_dim=1, weight=1.0, hidden_dim=8, n_message_passing=1)
    graph = GraphBatch(x=torch.zeros(1, MESH_NODES, 1), edge_index=MESH_EDGES)
    with pytest.raises(ValueError, match="needs g.pos"):
        model(graph, y_true=torch.zeros(1, MESH_NODES, 1), return_loss=True)


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------

def test_both_new_models_are_registered_like_the_rest_of_the_zoo():
    import pinneapple_neural.architectures  # noqa: F401  populates the registry

    for name in ("latent_pinn", "physics_mgn"):
        spec = ModelRegistry.spec(name)
        assert spec.family == "latent_physics"
        assert spec.supports_physics_loss
    assert set(LatentPhysicsCatalog().list()) >= {"latent_pinn", "physics_mgn"}
    assert ModelRegistry.build("latent_pinn", input_dim=NX, latent_dim=MODES).latent_dim == MODES


def test_the_code_is_paired_with_the_coordinates_the_way_the_caller_asks():
    """The three readings of ``z`` in ``LatentPINN.forward``, including the one the sizes cannot decide."""
    torch.manual_seed(0)
    model = LatentPINN(input_dim=NX, latent_dim=MODES, coord_dim=2, hidden_dim=8, n_layers=2)
    coords = torch.rand(5, 2)
    codes = torch.randn(5, MODES)

    assert model(coords, torch.zeros(MODES)).shape == (5, 1)          # one code, every coordinate
    assert model(coords, codes).shape == (5, 1)                       # one code per coordinate
    assert model(coords, codes, broadcast=True).shape == (5, 5, 1)    # every code against every coordinate
    with pytest.raises(ValueError, match="broadcast=False"):
        model(coords, torch.randn(3, MODES), broadcast=False)
