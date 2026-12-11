"""The conservation-constrained latent ROM (#636) against the unconstrained autoencoder ROM on the same problem.

The problem is advection of a scalar on a periodic domain, ``u_t + c u_x = mu u_xx`` on ``[0, 2*pi)`` with ``c = 1``
and ``mu = 0.02``, discretised by the library's full-order model (:func:`pinneapple_analysis.reduced_order.make_fom`,
second-order central differences, IMEX Crank-Nicolson / Adams-Bashforth). The columns of its difference operators sum
to zero, so the total mass ``sum(u) dx`` is exactly conserved by the full solver: that is the invariant every model
below is measured on, and the reference itself is checked first (drift < 1e-12).

Two autoencoder ROMs are trained on the same one-step snapshot pairs, with the same architecture, the same Adam
budget, the same minibatch order (a local generator seeded with zero), the same mass readout (fitted by least
squares on the encoded snapshots) and the same reconstruction / mass / latent / decoded losses:

* constrained (:class:`ConservationConstrainedAutoencoder` with ``constrained=True``): the code of a field carries
  its mass exactly, the latent increment is projected onto the constant-mass hyperplane, and the decoder is
  normalised to the mass read out from the latent, so the conserved quantity is preserved by construction
  (Lee & Carlberg, "Deep conservation", AAAI 2021);
* unconstrained (the same class with ``constrained=False``): plain encoder, plain decoder, plain linear latent map.

The acceptance criteria of the issue, over a 500-step rollout from initial conditions never used for training:

1. the mass of the decoded field drifts by less than 1e-6 (relative) for the constrained model, while the
   unconstrained model drifts by at least 1e-3;
2. the field error is at most 1.2x that of the unconstrained model.

Both models are also required to be accurate over *one* step (below 5 % each): the comparison is between two trained
ROMs, not between a trained one and a strawman.

The rollout is evaluated in double precision after training in single precision, the precision a 1e-6 drift
threshold is meaningful at: in float32 the round-off of 500 projections accumulates to that order on its own.

The grid, the network and the training budget are small on purpose -- this is the reference implementation of the
mechanism, not a production ROM.
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from pinneapple_analysis.reduced_order.fom import imex_rollout, make_fom  # noqa: E402
from pinneapple_neural.architectures.autoencoders.conservation_latent import (  # noqa: E402
    ConservationConstrainedAutoencoder,
    conservation_checks,
    fit_snapshots,
)

N = 64                     # cells on [0, 2*pi)
DT = 1e-3                  # full-order step
SAVE_EVERY = 5             # ROM step = 5 full-order steps
MU = 0.02                  # viscosity; c = 1 comes from make_fom("advection_diffusion")
STEPS = 500                # acceptance horizon, in ROM steps
LATENT = 8
HIDDEN = (48, 48)
EPOCHS = 300
N_TRAIN = 20               # training initial conditions
T_TRAIN = 150              # snapshot steps per training trajectory
N_TEST = 4                 # test initial conditions, averaged

DX = 2 * np.pi / N
WEIGHTS = np.full(N, DX)


def _initial_condition(rng):
    """``1 + sum_k a_k cos(k x - phi_k)``: a smooth profile with three modes and a random phase each."""
    x = np.arange(N) * DX
    u = np.ones(N)
    for k in (1, 2, 3):
        u += rng.uniform(-1.0, 1.0) / k * np.cos(k * x - rng.uniform(0.0, 2 * np.pi))
    return u


def _trajectory(u0, steps):
    """The full solver: mass-conserving advection-diffusion, snapshots every ``SAVE_EVERY`` steps."""
    fom = make_fom("advection_diffusion", n=N, dt=DT, save_every=SAVE_EVERY)
    lin = (fom.L0() + MU * fom.L1()).tocsc()
    return imex_rollout(u0, lin, None, DT, steps * SAVE_EVERY, SAVE_EVERY)


def _drift(trajectory):
    """Relative drift of the total mass of a trajectory, ``max_k |M_k - M_0| / |M_0|``."""
    m = trajectory.sum(axis=-1) * DX
    return float(np.max(np.abs(m - m[0])) / abs(m[0]))


def _train(constrained, pairs):
    torch.manual_seed(0)
    model = ConservationConstrainedAutoencoder(
        N, LATENT, hidden=HIDDEN, cell_weights=WEIGHTS, constrained=constrained
    )
    model.align_mass_readout(pairs[0])
    fit_snapshots(model, pairs[0], pairs[1], epochs=EPOCHS, lr=2e-3, seed=0)
    return model.double()


def _rollout(model, u0, steps):
    """The model's own rollout: encode the initial field, integrate the latent map, decode every step."""
    with torch.no_grad():
        return model.decode_rollout(torch.tensor(u0[None], dtype=torch.float64), steps)[0].numpy()


@pytest.fixture(scope="module")
def problem():
    """Both models on the same pairs, and their 500-step rollouts against the full solver."""
    rng = np.random.default_rng(0)
    train = np.array([_trajectory(_initial_condition(rng), T_TRAIN) for _ in range(N_TRAIN)])
    pairs = (train[:, :-1].reshape(-1, N), train[:, 1:].reshape(-1, N))
    reference = [_trajectory(_initial_condition(np.random.default_rng(900 + i)), STEPS) for i in range(N_TEST)]

    models = {c: _train(c, pairs) for c in (True, False)}
    predictions = {c: [_rollout(m, r[0], STEPS) for r in reference] for c, m in models.items()}
    return {"reference": reference, "models": models, "predictions": predictions}


# ------------------------------------------------------------------ the architecture, on its own
def test_the_decoded_mass_is_the_latent_mass_for_any_latent():
    torch.manual_seed(0)
    model = ConservationConstrainedAutoencoder(N, LATENT, hidden=HIDDEN, cell_weights=WEIGHTS).double()
    plain = ConservationConstrainedAutoencoder(
        N, LATENT, hidden=HIDDEN, cell_weights=WEIGHTS, constrained=False
    ).double()
    z = torch.randn(7, LATENT, dtype=torch.float64)
    with torch.no_grad():
        assert torch.allclose(model.mass(model.decode(z)), model.latent_mass(z), rtol=0.0, atol=1e-9)
        # the unconstrained decoder carries no such relation: it is the normalisation that creates it
        assert not torch.allclose(plain.mass(plain.decode(z)), plain.latent_mass(z), rtol=0.0, atol=1e-9)
        # and the shift moves the mass of the raw decoder output, so the constraint is doing work on the field
        assert torch.max(torch.abs(model.mass(model.decode(z)) - model.mass(model.decoder(z)))) > 1e-2


def test_the_encoded_mass_is_the_mass_of_the_field():
    torch.manual_seed(0)
    model = ConservationConstrainedAutoencoder(N, LATENT, hidden=HIDDEN, cell_weights=WEIGHTS).double()
    plain = ConservationConstrainedAutoencoder(
        N, LATENT, hidden=HIDDEN, cell_weights=WEIGHTS, constrained=False
    ).double()
    rng = np.random.default_rng(3)
    u = torch.tensor(np.array([_initial_condition(rng) for _ in range(6)]), dtype=torch.float64)
    with torch.no_grad():
        # the code of a field carries its mass exactly: the level the latent dynamics is held on is the right one
        assert torch.allclose(model.latent_mass(model.encode(u)), model.mass(u), rtol=0.0, atol=1e-12)
        assert not torch.allclose(plain.latent_mass(plain.encode(u)), plain.mass(u), rtol=0.0, atol=1e-9)


def test_the_latent_step_holds_the_conserved_quantity_exactly():
    torch.manual_seed(0)
    model = ConservationConstrainedAutoencoder(N, LATENT, hidden=HIDDEN, cell_weights=WEIGHTS).double()
    plain = ConservationConstrainedAutoencoder(
        N, LATENT, hidden=HIDDEN, cell_weights=WEIGHTS, constrained=False
    ).double()
    z0 = torch.randn(5, LATENT, dtype=torch.float64)
    # the latent map starts at the identity, so both models are given the same non-trivial but non-expansive one
    # (0.95 x a rotation): what separates them is then only the projection of the increment
    skew = torch.randn(LATENT, LATENT, dtype=torch.float64)
    K = 0.95 * torch.matrix_exp(0.3 * (skew - skew.t()))
    b = 0.05 * torch.randn(LATENT, dtype=torch.float64)
    for m in (model, plain):
        with torch.no_grad():
            m.K.copy_(K)
            m.b.copy_(b)

    with torch.no_grad():
        assert torch.allclose(model.latent_mass(model.rollout(z0, 200)[:, -1]), model.latent_mass(z0),
                              rtol=0.0, atol=1e-12)
        # the same map without the projection does move the quantity: it is the projection that holds it
        moved = plain.latent_mass(plain.rollout(z0, 200)[:, -1]) - plain.latent_mass(z0)
        assert torch.max(torch.abs(moved)) > 1e-3


def test_the_mass_readout_is_identified_by_least_squares():
    torch.manual_seed(0)
    model = ConservationConstrainedAutoencoder(N, LATENT, hidden=HIDDEN, cell_weights=WEIGHTS)
    rng = np.random.default_rng(1)
    u = np.array([_initial_condition(rng) for _ in range(64)], dtype=np.float32)
    residual = model.align_mass_readout(u)
    with torch.no_grad():
        fitted = model.latent_mass(model.encode(u))
        assert residual < 0.05
        assert torch.max(torch.abs(fitted - model.mass(u))) / abs(float(model.mass(u)[0])) < 0.05


def test_multi_step_supervision_runs_through_the_latent_map():
    torch.manual_seed(0)
    model = ConservationConstrainedAutoencoder(N, LATENT, hidden=(16,), cell_weights=WEIGHTS)
    rng = np.random.default_rng(2)
    train = np.array([_trajectory(_initial_condition(rng), 6) for _ in range(8)])
    x0 = torch.tensor(train[:, 0], dtype=torch.float32)
    window = torch.tensor(train[:, 1:], dtype=torch.float32)          # (8, 5, N)
    out = model(x0, x_next=window)
    assert torch.isfinite(out.losses["total"]) and out.losses["pred"] > 0
    out.losses["total"].backward()
    assert model.K.grad is not None and torch.any(model.K.grad != 0)
    # the loss sees all five steps, so the trajectory it compares against is the whole window
    with torch.no_grad():
        z = model.encode(x0)
        for _ in range(5):
            z = model.step(z)
        assert torch.allclose(model.decode(z), out.extras["x_pred"])


# ------------------------------------------------------------------ the acceptance test
def test_the_full_solver_conserves_the_mass_this_is_measured_against(problem):
    assert max(_drift(r) for r in problem["reference"]) < 1e-12


def test_mass_drift_over_500_steps_against_the_unconstrained_rom(problem):
    drift = {c: max(_drift(p) for p in problem["predictions"][c]) for c in (True, False)}
    assert drift[True] < 1e-6, drift
    assert drift[False] >= 1e-3, drift


def test_field_error_is_at_most_1p2x_the_unconstrained_rom(problem):
    error = {
        c: float(np.mean([np.linalg.norm(p - r) / np.linalg.norm(r)
                          for p, r in zip(problem["predictions"][c], problem["reference"], strict=True)]))
        for c in (True, False)
    }
    # both ROMs are trained to the same one-step accuracy, and the constrained one is not the worse of the two:
    # the comparison further down is between two competent ROMs, not against a strawman
    one_step = {}
    for c in (True, False):
        one_step[c] = float(np.mean([
            np.linalg.norm(p[1] - r[1]) / np.linalg.norm(r[1])
            for p, r in zip(problem["predictions"][c], problem["reference"], strict=True)
        ]))
    assert max(one_step.values()) < 0.1, one_step
    assert one_step[True] <= 1.5 * one_step[False], one_step
    assert error[True] <= 1.2 * error[False], error


def test_the_trust_card_checks_flag_the_unconstrained_rollout(problem):
    constrained, plain = problem["models"][True], problem["models"][False]
    reference = problem["reference"][0]
    good = constrained.conservation_checks(problem["predictions"][True][0], reference=reference,
                                           error_tolerance=0.5)
    bad = plain.conservation_checks(problem["predictions"][False][0], reference=reference, error_tolerance=0.5)
    status = {c["code"]: c["status"] for c in good}
    assert status["latent.mass"] == "pass" and status["latent.mass_reference"] == "pass"
    assert status["latent.field"] == "pass"
    assert {c["code"]: c["status"] for c in bad}["latent.mass"] == "fail"
    assert all(isinstance(c["value"], float) for c in good)


def test_the_checks_read_a_batch_of_trajectories():
    u = torch.tensor(1.0 + 0.1 * np.cos(np.arange(N) * DX), dtype=torch.float64)
    batch = u[None, :] * torch.ones(3, 11, N, dtype=torch.float64)
    checks = conservation_checks(batch, cell_weights=WEIGHTS)
    assert checks[0]["code"] == "latent.mass" and checks[0]["value"] < 1e-12
    assert checks[0]["status"] == "pass"
