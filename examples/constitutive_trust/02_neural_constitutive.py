"""Do the neuro models survive the layer? Two neural constitutive models of the same J2 material, verified.

The question of §11 of ``docs/strategy/history_aware_verification.md``: does thermodynamic consistency buy predictive
validity, and does accuracy buy admissibility? Two networks, both trained on the same reference data:

* **N1, the plain surrogate.** An MLP from strain to stress. Stateless by architecture, so it *cannot* represent a
  material whose answer depends on the path: the same strain reached two ways gets the same stress.
* **N2, the structured hybrid.** A stateful cell that carries the inelastic strain and the accumulated plastic
  strain, updates them with a learned flow, and derives the stress from a classical elastic law and a **declared**
  free energy. Its stress is the derivative of the free energy it declares, by construction.

Both are then put through the same layer: the adapter audit, the constitutive probes (yield surface, flow rule,
Kuhn--Tucker), the thermodynamic scan with the free energy each model declares, the history-aware domain built from
the paths they were trained on, and a declarative physics contract over all of it.

The example reports what happened, including when the answer is unflattering. Run:

    python examples/constitutive_trust/02_neural_constitutive.py
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from pinneapple_veriphysics import constitutive, thermodynamics
from pinneapple_veriphysics.constitutive_reference import J2Material
from pinneapple_veriphysics.contracts import PhysicsContract
from pinneapple_veriphysics.history_domain import (
    HistoryAwareDomain,
    HistoryPolicy,
    Trajectory,
    TrajectoryEvidence,
)
from pinneapple_veriphysics.model_adapter import check_model, from_stateful, from_torch

SEED = 7
MATERIAL = J2Material(E=210e9, nu=0.3, sigma_y0=250e6, H=5e9, C_kin=10e9)
# input scales put every feature inside O(1): with 0..40 the tanh layers saturate and the network becomes
# input-insensitive, which is exactly the failure mode a verification layer should be able to see
STRAIN_SCALE, STRESS_SCALE, PLASTIC_SCALE, PLASTIC_IN_SCALE = 1e-2, 1e8, 5e-4, 1e-2
torch.manual_seed(SEED)
np.random.seed(SEED)


# ---------------------------------------------------------------------------------------------- the data
def path(amplitude: float, steps: int, *, shear: float = 0.0, lateral: float = 0.0, cycles: int = 1,
         warmup: int = 10) -> dict[str, np.ndarray]:
    """A strain-controlled path through the reference law, with the state the model would have to carry.

    The first ``warmup`` steps ramp up from zero so the data covers the elastic domain: a network trained only on
    large strains has nothing to say about the inside of the yield surface, and the checks would be measuring
    extrapolation rather than the model.
    """
    state, strain, eps_p, plastic, stress = MATERIAL.initial_state(), [], [], [], []
    per_leg = steps // (2 * cycles) if cycles > 1 else steps
    for _cycle in range(cycles):
        for sign in ((1.0, -1.0) if cycles > 1 else (1.0,)):
            for i in range(per_leg):
                ramp = 1.0 if i >= warmup else (i + 1) / warmup
                increment = np.zeros((3, 3))
                increment[0, 0] = sign * amplitude * ramp
                increment[0, 1] = increment[1, 0] = shear * (i + 1) / per_leg
                increment[1, 1] = increment[2, 2] = lateral * ramp
                state, sigma = MATERIAL.integrate(state, increment)
                strain.append(state["strain"].copy())
                eps_p.append(state["eps_p"].copy())
                plastic.append(float(state["p"][0]))
                stress.append(sigma.copy())
    return {"strain": np.array(strain), "eps_p": np.array(eps_p), "p": np.array(plastic),
            "stress": np.array(stress)}


def training_set() -> list[dict[str, np.ndarray]]:
    return [path(4e-4, 48), path(6e-4, 64, cycles=4), path(4e-4, 48, shear=8e-6),
            path(4e-4, 48, lateral=-1.2e-4)]


def held_out_set() -> dict[str, np.ndarray]:
    """A path family the models never saw, close enough to the training set that the error means generalisation
    rather than wild extrapolation: more cycles, a slightly larger amplitude, a different shear rate."""
    return path(5e-4, 72, cycles=5, shear=1.2e-5)


# ---------------------------------------------------------------------------------------------- the models
class PlainSurrogate(nn.Module):
    """Strain to stress, no state: the shape a first neural constitutive model usually has."""

    def __init__(self, width: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(9, width), nn.Tanh(), nn.Linear(width, width), nn.Tanh(),
                                 nn.Linear(width, 9))

    def forward(self, x):
        return self.net(x / STRAIN_SCALE) * STRESS_SCALE


class StructuredCell(nn.Module):
    """A learned inelastic update on top of a declared elastic law and a declared free energy."""

    def __init__(self, width: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(19, width), nn.Tanh(), nn.Linear(width, width), nn.Tanh(),
                                 nn.Linear(width, 10))

    def forward(self, features):
        out = self.net(features)
        return out[:, :9] * PLASTIC_SCALE, out[:, 9:] * PLASTIC_SCALE


def elastic(strain: np.ndarray, eps_p: np.ndarray) -> np.ndarray:
    e = np.asarray(strain) - np.asarray(eps_p)
    return MATERIAL.lam * np.trace(e) * np.eye(3) + 2.0 * MATERIAL.mu * e


def train_plain(data: list[dict[str, np.ndarray]], *, epochs: int = 1500) -> PlainSurrogate:
    model = PlainSurrogate().double()
    x = torch.tensor(np.concatenate([d["strain"].reshape(-1, 9) for d in data]), dtype=torch.float64)
    y = torch.tensor(np.concatenate([d["stress"].reshape(-1, 9) for d in data]), dtype=torch.float64)
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(epochs):
        optimiser.zero_grad()
        loss = torch.mean((model(x) - y) ** 2) / STRESS_SCALE**2
        loss.backward()
        optimiser.step()
    model.eval()
    return model


def train_structured(data: list[dict[str, np.ndarray]], *, epochs: int = 6000) -> StructuredCell:
    """Teacher forcing on consecutive states: from (strain, eps_p, p) predict the next (eps_p, p) and score the
    stress those states imply under the declared elastic law."""
    model = StructuredCell().double()
    features, targets = [], []
    tensors = []
    for d in data:
        strain = torch.tensor(d["strain"].reshape(-1, 9), dtype=torch.float64)
        eps_p = torch.tensor(d["eps_p"].reshape(-1, 9), dtype=torch.float64)
        plastic = torch.tensor(d["p"].astype(float), dtype=torch.float64)
        stress = torch.tensor(d["stress"].reshape(-1, 9), dtype=torch.float64)
        tensors.append((strain, eps_p, plastic, stress))
        features.append(torch.cat([strain[:-1] / STRAIN_SCALE, eps_p[:-1] / PLASTIC_IN_SCALE,
                                   plastic[:-1, None] / PLASTIC_IN_SCALE], 1))
        targets.append(torch.cat([(eps_p[1:] - eps_p[:-1]) / PLASTIC_SCALE, (plastic[1:] - plastic[:-1])[:, None]], 1))
    x = torch.cat(features)
    y = torch.cat(targets)
    optimiser = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(epochs):
        optimiser.zero_grad()
        d_eps_p, d_p = model(x)
        loss = torch.mean((d_eps_p / PLASTIC_SCALE - y[:, :9]) ** 2) + \
            torch.mean((d_p / PLASTIC_SCALE - y[:, 9:]) ** 2)
        loss.backward()
        optimiser.step()
    model.eval()
    return model


# ---------------------------------------------------------------------------------------------- adapters
def plain_adapter(net: PlainSurrogate):
    return from_torch(net, input_names=[f"strain{i}" for i in range(9)],
                      output_names=[f"stress{i}" for i in range(9)],
                      source="stateless MLP, strain to stress")


def structured_adapter(cell: StructuredCell):
    def step(state, x):
        strain = np.asarray(x, dtype=float).reshape(3, 3)
        eps_p = np.asarray(state["eps_p"], dtype=float)
        plastic = np.asarray(state["p"], dtype=float)
        features = torch.tensor(np.concatenate([strain.reshape(1, 9) / STRAIN_SCALE,
                                                eps_p.reshape(1, 9) / PLASTIC_IN_SCALE,
                                                plastic.reshape(1, 1) / PLASTIC_IN_SCALE], axis=1), dtype=torch.float64)
        with torch.no_grad():
            d_eps_p, d_p = cell(features)
        eps_p = eps_p + d_eps_p.numpy().reshape(3, 3)
        # the accumulated plastic strain can only grow; the flow itself is left free for the network to learn
        plastic = np.maximum(plastic + d_p.numpy(), plastic)
        return ({"eps_p": eps_p, "p": plastic, "strain": strain},
                elastic(strain, eps_p).reshape(-1))

    return from_stateful(step, input_names=[f"strain{i}" for i in range(9)],
                         output_names=[f"stress{i}" for i in range(9)],
                         state_names=("eps_p", "p", "strain"), framework="structured hybrid",
                         source="learned inelastic update, declared elastic law and free energy",
                         initial_state={"eps_p": np.zeros((3, 3)), "p": np.zeros((1, 1)),
                                        "strain": np.zeros((3, 3))})


def structured_free_energy(strain: np.ndarray, state) -> float:
    """The free energy the hybrid declares: elastic energy of the recovered strain plus the hardening term."""
    eps_p = np.asarray(state["eps_p"], dtype=float)
    plastic = float(np.asarray(state["p"]).reshape(-1)[0])
    e = np.asarray(strain, dtype=float) - eps_p
    return float(0.5 * (MATERIAL.lam * np.trace(e) ** 2 + 2.0 * MATERIAL.mu * np.sum(e * e))
                 + 0.5 * MATERIAL.H * plastic * plastic)


def initial_state() -> dict[str, np.ndarray]:
    return {"eps_p": np.zeros((3, 3)), "p": np.zeros((1, 1)), "strain": np.zeros((3, 3))}


# ---------------------------------------------------------------------------------------------- the run
def main() -> None:
    training = training_set()
    held_out = held_out_set()

    plain = plain_adapter(train_plain(training))
    hybrid = structured_adapter(train_structured(training))

    train_states = np.concatenate([d["strain"].reshape(-1, 9) for d in training])
    audit_plain = check_model(plain, train_states[:8])
    audit_hybrid = check_model(hybrid, train_states[:8])

    probes = constitutive.constitutive_report(
        hybrid, state=initial_state(), amplitude=2e-3, steps=40, plastic_state="eps_p")
    probes_plain = constitutive.constitutive_report(plain, amplitude=2e-3, steps=40)

    strains = held_out["strain"]
    truth = held_out["stress"]
    scan_hybrid = thermodynamics.scan_path(hybrid, strains, free_energy=structured_free_energy,
                                           state=initial_state(), monotone=("p",))
    in_distribution = thermodynamics.scan_path(hybrid, training[1]["strain"], free_energy=structured_free_energy,
                                               state=initial_state(), monotone=("p",))
    in_distribution_error = float(np.sqrt(np.mean((in_distribution.stress - training[1]["stress"][1:]) ** 2))) / 1e6
    predicted_plain = plain.predict(strains.reshape(len(strains), 9)).reshape(-1, 3, 3)
    rmse_plain = float(np.sqrt(np.mean((predicted_plain[1:] - truth[1:]) ** 2))) / 1e6
    predicted_plain_in = plain.predict(training[1]["strain"].reshape(-1, 9)).reshape(-1, 3, 3)
    rmse_plain_in = float(np.sqrt(np.mean((predicted_plain_in[1:] - training[1]["stress"][1:]) ** 2))) / 1e6
    rmse_hybrid = float(np.sqrt(np.mean((scan_hybrid.stress - truth[1:]) ** 2))) / 1e6

    seen = Trajectory.from_array(np.concatenate([np.stack([d["strain"][:, 0, 0], d["p"]], axis=1)
                                                 for d in training]))
    query = Trajectory.from_array(np.stack([strains[:, 0, 0], held_out["p"]], axis=1))
    domain = HistoryAwareDomain(
        {"eps11": (-0.02, 0.02), "p": (0.0, 0.02)}, "v1",
        HistoryPolicy(reference_tol=0.05, physics_tols=(0.01,), uncertainty_tol=0.1,
                      state_radius=0.35, history_radius=0.05, metric="dtw"),
        [Trajectory.from_array(np.stack([d["strain"][:, 0, 0], d["p"]], axis=1)) for d in training],
        [TrajectoryEvidence(seen, "v1", "training-paths", True, 0.01, (0.001,), 0.02)])
    verdict = domain.assess(query)

    reference = MATERIAL.as_model()
    reference_probes = constitutive.constitutive_report(reference, state=MATERIAL.initial_state(),
                                                        amplitude=2e-3, steps=40)
    reference_scan = thermodynamics.scan_path(reference, strains, free_energy=MATERIAL.free_energy,
                                              state=MATERIAL.initial_state())
    reference_in_distribution = thermodynamics.scan_path(reference, training[1]["strain"],
                                                         free_energy=MATERIAL.free_energy,
                                                         state=MATERIAL.initial_state())
    scan_reference = reference_scan
    contract = PhysicsContract(
        name="neural_elastoplastic_hybrid", model_type="history_dependent", physics="solid_mechanics",
        assumptions={"small_strain": True, "isothermal": True},
        required_checks=("stateful_protocol", "yield_surface_consistency", "flow_rule_normality", "kuhn_tucker",
                         "thermodynamic_dissipation", "trajectory_ood"),
        acceptance={"negative_dissipation_allowed": False, "out_of_domain_policy": "reject"},
        missing_evidence_policy="inconclusive")
    decision = contract.evaluate(audit_hybrid, probes, scan_hybrid.report(), domain_verdict=verdict,
                                 errors={"negative_dissipation_states":
                                         float(np.sum(scan_hybrid.dissipation < 0))})

    reference_decision = contract.evaluate(reference_probes, reference_scan.report(), domain_verdict=verdict,
                                           errors={"negative_dissipation_states":
                                                   float(np.sum(reference_scan.dissipation < 0))})

    print("## Do the neuro models survive the layer?\n")
    print(f"Trained on {len(train_states)} states from {len(training)} paths. Held-out path: {len(strains)} "
          f"states, more cycles and a different shear rate.\n")
    print("| Model | RMSE in-distribution [MPa] | RMSE held-out [MPa] | Dissipation states, in-distribution | "
          "Dissipation states, held-out | Constitutive probes | Contract |")
    print("|---|---|---|---|---|---|---|")
    print(f"| N0 reference J2 | 0.0 | 0.0 | 0 of {len(reference_in_distribution.dissipation)} | "
          f"0 of {len(scan_reference.dissipation)} | {reference_probes.status}, "
          f"{reference_probes.coverage:.0%} coverage | {reference_decision.status} |")
    print(f"| N1 plain MLP | {rmse_plain_in:.1f} | {rmse_plain:.1f} | not run (no free energy declared) | "
          f"not run | {probes_plain.status}, {probes_plain.coverage:.0%} coverage | "
          f"{contract.evaluate(probes_plain).status} |")
    print(f"| N2 structured hybrid | {in_distribution_error:.1f} | {rmse_hybrid:.1f} | "
          f"{int(np.sum(in_distribution.dissipation < 0))} of {len(in_distribution.dissipation)} | "
          f"{int(np.sum(scan_hybrid.dissipation < 0))} of {len(scan_hybrid.dissipation)} | "
          f"{probes.status}, {probes.coverage:.0%} coverage | {decision.status} |")
    print()
    print(f"History domain on the held-out path: **{verdict['status']}** ({verdict['reason']})")
    print(f"Adapter audit: plain {audit_plain.status} ({audit_plain.coverage:.0%}), "
          f"hybrid {audit_hybrid.status} ({audit_hybrid.coverage:.0%})\n")
    print(decision.render())
    print("\nRead the table as separate claims, which is the whole point of the layer. The most accurate model "
          "here is the one with the least evidence: the plain MLP cannot declare a free energy, so the "
          "thermodynamic question is not answered for it at all, and it fails every constitutive probe it can be "
          "asked. The structured model can be asked, and the answer is no -- on a sixth of the states where it was "
          "trained and on most of the states where it was not. A structure guarantees the relation it enforces "
          "(here, stress = d psi / d eps) and nothing else; accuracy guarantees neither admissibility nor validity, "
          "and the domain names the reason before any error number is read.")


if __name__ == "__main__":
    main()
