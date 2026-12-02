"""Can you trust your neural material model?

Two models of the same elastoplastic material are loaded the same way, and then loaded in a way they were not
trained on:

* **A -- the surrogate.** A stateless linear map from strain to stress, fitted on the training path. It is the
  situation most neural constitutive models start in: excellent agreement where the data is, no notion of history.
* **B -- the reference law.** Small-strain J2 with combined hardening, integrated incrementally, carrying plastic
  strain, accumulated plastic strain and backstress in its state.

Both are put through the same verification layer: the stress on a held-out, cyclic, non-proportional path; the
dissipation inequality from each model's *declared* free energy; and the history-aware domain, which asks not only
whether the states were seen but whether the path was.

The point of the example is what the numbers say, not the story: a model can be thermodynamically consistent and
still unvalidated off its evidence, and a model can look accurate on a path and be inadmissible on the same path.

Run: ``python examples/constitutive_trust/01_neural_material_trust.py``
"""
from __future__ import annotations

import numpy as np

from pinneapple_veriphysics import thermodynamics as thermo
from pinneapple_veriphysics.constitutive_reference import J2Material
from pinneapple_veriphysics.history_domain import (
    HistoryAwareDomain,
    HistoryPolicy,
    Trajectory,
    TrajectoryEvidence,
)
from pinneapple_veriphysics.model_adapter import check_model, from_callable

MATERIAL = J2Material(E=210e9, nu=0.3, sigma_y0=250e6, H=5e9, C_kin=10e9)
STEP, STEPS = 3e-4, 40


# ---------------------------------------------------------------------------------------------- the paths
def monotonic_path() -> tuple[np.ndarray, np.ndarray]:
    """Strains and the state variables a history-aware domain is built from: the axial strain and p."""
    state, strains, plastic = MATERIAL.initial_state(), [], []
    for _ in range(STEPS):
        state, _ = MATERIAL.uniaxial_stress_step(state, STEP)
        strains.append(state["strain"].copy())
        plastic.append(float(state["p"][0]))
    return np.array(strains), np.array(plastic)


def non_proportional_path() -> tuple[np.ndarray, np.ndarray]:
    """A path of the kind a surrogate is never trained on: unload, reverse, and add shear on the way."""
    state, strains, plastic = MATERIAL.initial_state(), [], []
    for i in range(STEPS):
        axial = STEP * (1.0 if i < STEPS // 2 else -1.0)
        shear = 1e-5 * i if i >= STEPS // 4 else 0.0
        state, _ = MATERIAL.uniaxial_stress_step(state, axial)
        increment = np.zeros((3, 3))
        increment[0, 1] = increment[1, 0] = shear
        state, _ = MATERIAL.integrate(state, increment)
        strains.append(state["strain"].copy())
        plastic.append(float(state["p"][0]))
    return np.array(strains), np.array(plastic)


# ---------------------------------------------------------------------------------------------- the models
def fit_surrogate(strains: np.ndarray, stresses: np.ndarray) -> np.ndarray:
    """Least squares from the nine strain components to the nine stresses: the simplest black box that fits."""
    x = strains.reshape(len(strains), 9)
    y = stresses.reshape(len(stresses), 9)
    return np.linalg.lstsq(np.column_stack([x, np.ones(len(x))]), y, rcond=None)[0]


def surrogate_model(weights: np.ndarray):
    def predict(x: np.ndarray) -> np.ndarray:
        return np.column_stack([x, np.ones(len(x))]) @ weights

    return from_callable(predict, input_names=[f"strain{i}" for i in range(9)],
                         output_names=[f"stress{i}" for i in range(9)],
                         units={f"strain{i}": "-" for i in range(9)} | {f"stress{i}": "Pa" for i in range(9)},
                         framework="linear surrogate", source="least squares on the training path")


def elastic_free_energy(strain: np.ndarray, _state=None) -> float:
    """The free energy the surrogate declares: purely elastic, oblivious to the plastic strain it never learnt."""
    e = np.asarray(strain, dtype=float)
    return float(0.5 * (MATERIAL.lam * np.trace(e) ** 2 + 2.0 * MATERIAL.mu * np.sum(e * e)))


# ---------------------------------------------------------------------------------------------- the run
def main() -> None:
    train, train_plastic = monotonic_path()
    state, train_stresses = MATERIAL.initial_state(), []
    for strain in train:
        state, sigma = MATERIAL.integrate(state, strain - state["strain"])
        train_stresses.append(sigma)
    train_stresses = np.array(train_stresses)
    weights = fit_surrogate(train, train_stresses)

    reference = MATERIAL.as_model()
    surrogate = surrogate_model(weights)

    held_out, held_out_plastic = non_proportional_path()
    truth, state = [], MATERIAL.initial_state()
    for strain in held_out:
        state, sigma = MATERIAL.integrate(state, strain - state["strain"])
        truth.append(sigma)
    truth = np.array(truth)

    rows = []
    for name, model, free_energy, stateful in (
            ("A linear surrogate", surrogate, elastic_free_energy, False),
            ("B J2 reference + Veriphysics", reference, MATERIAL.free_energy, True)):
        if stateful:
            scan = thermo.scan_path(model, held_out, free_energy=free_energy, state=MATERIAL.initial_state(),
                                    monotone=("p",))
            on_training = thermo.scan_path(model, train, free_energy=free_energy, state=MATERIAL.initial_state())
            predicted = scan.stress
        else:
            scan = thermo.scan_path(model, held_out, free_energy=free_energy)
            on_training = thermo.scan_path(model, train, free_energy=free_energy)
            predicted = scan.stress
        training_rmse = float(np.sqrt(np.mean((on_training.stress - train_stresses[1:]) ** 2))) / 1e6
        # the scan reports the state at the end of each increment, so the comparison starts at the second
        rmse = float(np.sqrt(np.mean((predicted - truth[1:]) ** 2))) / 1e6
        violations = 0 if scan.dissipation is None else int(np.sum(scan.dissipation < 0))
        report = scan.report()
        rows.append((name, training_rmse, rmse, violations, report.status, f"{report.coverage:.0%}"))

    # the history domain: what the model saw is the training path, and one path was independently checked
    seen = Trajectory.from_array(np.stack([train[:, 0, 0], train_plastic], axis=1))
    query = Trajectory.from_array(np.stack([held_out[:, 0, 0], held_out_plastic], axis=1))
    domain = HistoryAwareDomain(
        {"eps11": (-0.02, 0.02), "p": (0.0, 0.02)}, "v1",
        HistoryPolicy(reference_tol=0.05, physics_tols=(0.01,), uncertainty_tol=0.1,
                      state_radius=0.35, history_radius=0.05, metric="dtw", min_neighbors=1),
        [seen], [TrajectoryEvidence(seen, "v1", "uniaxial-reference", True, 0.01, (0.001,), 0.02)])
    verdict = domain.assess(query)

    adapter = check_model(surrogate, train[:5].reshape(5, 9))

    print("## Can you trust your neural material model?\n")
    print(f"Training path: {len(train)} states of monotonic uniaxial stress. "
          f"Held-out path: {len(held_out)} states, cyclic and non-proportional.\n")
    print("| Model | Stress RMSE, training path [MPa] | Stress RMSE, held-out path [MPa] | States violating "
          "dissipation | Thermodynamic report | Coverage |")
    print("|---|---|---|---|---|---|")
    for name, training_rmse, rmse, violations, status, coverage in rows:
        print(f"| {name} | {training_rmse:.2f} | {rmse:.2f} | {violations} | {status} | {coverage} |")
    print()
    print(f"History-aware domain on the held-out path: **{verdict['status']}** ({verdict['reason']})")
    print(f"Adapter audit of the surrogate: {adapter.status} at {adapter.coverage:.0%} coverage, "
          f"{len(adapter.not_run)} check(s) not run")
    print("\nWhat the numbers say: the surrogate is accurate where it was fitted and inadmissible where it was not; "
          "the reference law is admissible everywhere it was scanned and still outside the domain its evidence "
          "covers. Neither column is a verdict on which model to use -- together they are the question.")


if __name__ == "__main__":
    main()
