"""01_mass_spring_damper.py -- the component, its two numerical references, and the two inverse problems.

What this example shows
-----------------------
1. **The closed form in the three regimes**, with the response the component computes and its exact derivatives.
2. **The two numerical references**: RK4 (fourth order) and Newmark-beta (second order, unconditionally stable) against
   the closed form, with their convergence orders measured rather than assumed.
3. **The verification report** on each response: the equation of motion, the energy balance (with the note that it is
   the residual weighted by the velocity, not independent evidence), passivity, and the agreement with a method that is
   not the one being checked.
4. **The inverse problem, identifiable**: ``K`` and ``C`` from a noisy displacement record, with the interval the data
   supports, given the mass.
5. **The inverse problem, not identifiable**: the same data with ``M``, ``C`` and ``K`` all free. The three are only
   seen as ratios, and the analysis says so instead of quoting three confident intervals.
6. **Damage localisation in a chain**: a 20 % stiffness loss in one element, identified from the measured modes. The
   natural frequencies alone leave the mirror element in the answer; adding the mode shapes at three sensors localises
   it.
7. **A learned response, held to the same checks**: the inverse PINN identifies stiffness and damping from the same
   kind of record, and the forward PINN produces a response the same report rejects at this budget -- which is the
   report working, not a defect.
8. **The evidence graph**: every entity above verified at its own content hash, the junctions between the chain's
   elements as entities of their own, a dataset that carries the time window it covers, and the same evidence asked at
   four scopes -- and what goes stale when the chain moves.

Tier 2 -- Engineer. Runs in under a minute on a CPU; no GPU, no solver, no external dependency beyond numpy and
matplotlib.
"""
from __future__ import annotations

import math

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from pinneapple_analysis.inverse_problems import (  # noqa: E402
    MassSpringDamperModel,
    identify_damage,
    identify_mass_spring_damper,
    modal_signature,
    synthetic_observations,
)
from pinneapple_physics.mechanical import ChainSystem, MassSpringDamper, forward_pinn, inverse_pinn  # noqa: E402
from pinneapple_tools.visualization.style import use_theme  # noqa: E402
from pinneapple_veriphysics.evidence_graph import EvidenceGraph, IncompleteEvidence  # noqa: E402
from pinneapple_veriphysics.structural_dynamics import verify, verify_observations  # noqa: E402

use_theme("report")

OUT = {}


# --------------------------------------------------------------------------- 1-3: the component and its references
def forward_and_verify() -> dict:
    print("\n=== 1. the closed form, the two references, and the report ===")
    system = MassSpringDamper(mass=1.0, damping=0.5, stiffness=10.0, initial_displacement=1.0)
    print(f"  {system}")
    t = np.linspace(0.0, 10.0, 4001)
    exact = system.free_response(t)
    rk = system.response(t, method="rk4")
    nm = system.response(t, method="newmark")
    for response in (rk, nm):
        print(f"\n  -- {response.label} against the closed form")
        print(verify(response, system=system, reference=exact).render().replace("\n", "\n  "))

    # measured convergence orders: the error against the closed form as the step is halved
    steps = np.array([101, 201, 401, 801, 1601, 3201])
    errors = {"rk4": [], "newmark": []}
    for n in steps:
        tt = np.linspace(0.0, 10.0, n)
        reference = system.free_response(tt)
        for method in errors:
            numeric = system.response(tt, method=method)
            errors[method].append(float(np.max(np.abs(numeric.displacement - reference.displacement))))
    orders = {}
    for method, values in errors.items():
        values = np.asarray(values)
        slope = -np.polyfit(np.log(steps), np.log(values), 1)[0]
        orders[method] = float(slope)
        print(f"  measured order of {method}: {slope:.2f}")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for zeta, style in ((0.05, "-"), (1.0, "--"), (2.0, ":")):
        s = MassSpringDamper(1.0, zeta * 2 * math.sqrt(10.0), 10.0, 1.0)
        r = s.free_response(t)
        axes[0].plot(t, r.displacement, style, lw=1.6, label=f"zeta = {zeta:g} ({s.regime})")
    axes[0].set(xlabel="time [s]", ylabel="displacement [m]", title="the three regimes, closed form")
    axes[0].legend(frameon=False, fontsize=8)

    for method, marker in (("rk4", "o"), ("newmark", "s")):
        axes[1].loglog(steps, errors[method], marker + "-", lw=1.2,
                       label=f"{method}: order {orders[method]:.2f}")
    axes[1].loglog(steps, errors["rk4"][0] * (steps / steps[0]) ** -4.0, "k--", lw=0.8, label="slope -4")
    axes[1].loglog(steps, errors["newmark"][0] * (steps / steps[0]) ** -2.0, "k:", lw=0.8, label="slope -2")
    axes[1].set(xlabel="time steps", ylabel="max |u - u_exact| [m]", title="the measured convergence order")
    axes[1].legend(frameon=False, fontsize=8)

    energy = system.energy(exact)
    fitted = exact.energy_decay_rate(system.mass, system.stiffness)
    axes[2].semilogy(t, energy, lw=1.6, label="mechanical energy")
    axes[2].semilogy(t, energy[0] * np.exp(-2 * fitted * t), "k--", lw=0.9,
                     label=f"exp(-2 zeta w_n t), zeta w_n = {fitted:.4f} 1/s")
    axes[2].set(xlabel="time [s]", ylabel="energy [J]", title="the energy and its fitted decay")
    axes[2].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig("01_forward_references.png", dpi=150)
    plt.close(fig)

    return {"frequency_hz": system.natural_frequency_hz, "damping_ratio": system.damping_ratio,
            "order_rk4": orders["rk4"], "order_newmark": orders["newmark"],
            "residual_rk4": system.relative_residual(rk), "residual_newmark": system.relative_residual(nm),
            "reference_relative_l2_newmark": float(nm.compare(exact)["displacement_relative_l2"])}


# --------------------------------------------------------------------------- 4-5: the inverse problem
def inverse_parameters() -> dict:
    print("\n=== 2. the inverse problem: what the data can and cannot fix ===")
    truth = MassSpringDamper(mass=1.0, damping=0.5, stiffness=10.0, initial_displacement=0.02)
    guess = MassSpringDamper(mass=1.0, damping=1.0, stiffness=5.0, initial_displacement=0.02)
    t = np.linspace(0.0, 20.0, 2001)
    observations = synthetic_observations(truth, t, noise=0.01, seed=0)

    known_mass = identify_mass_spring_damper(
        observations, unknown=("stiffness", "damping"),
        model=MassSpringDamperModel(guess, unknown=("stiffness", "damping")))
    print("\n  -- stiffness and damping, mass known from the drawing")
    print(known_mass.to_markdown().replace("\n", "\n  "))

    three = identify_mass_spring_damper(
        observations, unknown=("mass", "damping", "stiffness"),
        model=MassSpringDamperModel(guess, unknown=("mass", "damping", "stiffness")))
    print("\n  -- mass, damping and stiffness all free")
    print(three.to_markdown().replace("\n", "\n  "))
    print(f"  unidentifiable: {three.unidentifiable}")

    fitted = MassSpringDamper(known_mass.interval("stiffness").estimate, known_mass.interval("damping").estimate,
                              truth.stiffness, truth.initial_displacement).free_response(t)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    axes[0].plot(t, observations.values[: t.size], ".", ms=2, alpha=0.4, label="measured (1 % noise)")
    axes[0].plot(t, fitted.displacement, lw=1.6, label="fit")
    axes[0].set(xlabel="time [s]", ylabel="displacement [m]", title="the record and the fit")
    axes[0].legend(frameon=False, fontsize=8)

    names = ["stiffness", "damping", "mass"]
    for row, (label, result, colour) in enumerate((("mass known", known_mass, "tab:blue"),
                                                   ("mass free", three, "tab:red"))):
        for k, name in enumerate(names):
            if name not in [p.name for p in result.intervals]:
                axes[1].barh(row * 4 + k, 0.0, color=colour)
                continue
            rel = result.interval(name).relative_std
            axes[1].barh(row * 4 + k, min(rel, 10.0), color=colour,
                         label=label if k == 0 else None)
    axes[1].set_yticks([k for r in range(2) for k in (r * 4, r * 4 + 1, r * 4 + 2)])
    axes[1].set_yticklabels(names * 2, fontsize=8)
    axes[1].set(xlabel="relative standard deviation (clipped at 10)", title="what the data fixes")
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig("02_inverse_parameters.png", dpi=150)
    plt.close(fig)

    return {"stiffness_estimate": known_mass.interval("stiffness").estimate,
            "stiffness_relative_std": known_mass.interval("stiffness").relative_std,
            "damping_estimate": known_mass.interval("damping").estimate,
            "damping_relative_std": known_mass.interval("damping").relative_std,
            "unidentifiable_when_all_free": len(three.unidentifiable)}


# --------------------------------------------------------------------------- 6: damage localisation
def damage_localisation() -> dict:
    print("\n=== 3. damage localisation in a chain ===")
    base = ChainSystem.uniform(8, mass=1.0, stiffness=100.0, damping_ratios=(0.02, 0.02))
    damaged = base.with_damage(2, 0.20)
    frequencies, shapes = modal_signature(damaged, 4)
    sensors = (0, 3, 7)

    print(f"  undamaged first mode {base.omega_n()[0] / (2 * math.pi):.4f} Hz, "
          f"damaged {damaged.omega_n()[0] / (2 * math.pi):.4f} Hz "
          f"({damaged.frequency_shift(base)[0]:+.2%})")
    only_frequencies = identify_damage(base, frequencies)
    print("\n  -- from the natural frequencies alone")
    print(only_frequencies.to_markdown(top=4).replace("\n", "\n  "))
    with_shapes = identify_damage(base, frequencies, measured_shapes=shapes, sensors=sensors)
    print("\n  -- with the mode shapes at three sensors")
    print(with_shapes.to_markdown(top=4).replace("\n", "\n  "))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    x = np.arange(1, base.n_dof + 1)
    phi_base = base.mode_shapes()[:, :3]
    phi_dmg = damaged.mode_shapes()[:, :3]
    for mode, colour in ((0, "tab:blue"), (2, "tab:green")):
        scale = np.max(np.abs(phi_base[:, mode]))
        sign = 1.0 if float(phi_dmg[:, mode] @ phi_base[:, mode]) >= 0 else -1.0   # an eigenvector has no sign
        axes[0].plot(x, phi_base[:, mode] / scale, "o-", color=colour, alpha=0.45,
                     label=f"undamaged, mode {mode + 1}")
        axes[0].plot(x, sign * phi_dmg[:, mode] / scale, "s--", color=colour,
                     label=f"damaged (spring 3), mode {mode + 1}")
    axes[0].set(xlabel="mass index", ylabel="mode shape (unit peak)", title="what the damage does to the shapes")
    axes[0].legend(frameon=False, fontsize=8)

    for ax, result, title in ((axes[1], only_frequencies, "frequency only"),
                              (axes[2], with_shapes, "frequency + 3 sensors")):
        top = result.ranking[:8]
        labels = [f"{f.damage.element + 1} @ {f.damage.severity:.0%}" for f in top]
        colours = ["tab:red" if f.damage.element == 2 else "tab:blue" for f in top]
        ax.barh(range(len(top)), [100 * f.misfit for f in top], color=colours)
        ax.set_yticks(range(len(top)))
        ax.set_yticklabels(labels, fontsize=8)
        ax.invert_yaxis()
        ax.set(xlabel="misfit [%]", title=title)
    fig.tight_layout()
    fig.savefig("03_damage_localisation.png", dpi=150)
    plt.close(fig)

    return {"frequency_only_best_element": only_frequencies.best.element + 1,
            "frequency_only_unambiguous": only_frequencies.unambiguous,
            "frequency_only_alternatives": len(only_frequencies.alternatives),
            "with_shapes_best_element": with_shapes.best.element + 1,
            "with_shapes_best_severity": with_shapes.best.severity,
            "with_shapes_unambiguous": with_shapes.unambiguous,
            "frequency_shift_first_mode": float(damaged.frequency_shift(base)[0])}


def learned_response() -> dict:
    print("\n=== 4. a learned response, held to the same checks ===")
    system = MassSpringDamper(mass=1.0, damping=0.5, stiffness=10.0, initial_displacement=1.0)
    t = np.linspace(0.0, 6.0, 300)
    measured = system.free_response(t).displacement

    inverse = inverse_pinn(system, t, measured, epochs=800)
    print(f"  {inverse}")
    print(f"  error against the truth: { {k: f'{v:.1%}' for k, v in inverse.errors_against(system).items()} }")
    print(verify(inverse.response, system=system, reference=system.free_response(inverse.response.t))
          .render().replace("\n", "\n  "))

    forward = forward_pinn(system, 6.0, epochs=600, n_collocation=512, hidden_dim=48, n_layers=3)
    print(f"\n  {forward}")
    print(f"  relative residual of the learned response: {system.relative_residual(forward.response):.3%}")
    print(verify(forward.response, system=system, reference=system.free_response(forward.response.t))
          .render().replace("\n", "\n  "))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    axes[0].plot(t, measured, ".", ms=3, alpha=0.5, label="measured")
    axes[0].plot(inverse.response.t, inverse.response.displacement, lw=1.6, label="inverse PINN")
    axes[0].set(xlabel="time [s]", ylabel="displacement [m]", title="the record and the learned field")
    axes[0].legend(frameon=False, fontsize=8)

    path = inverse.history["param_path"]
    if path:
        for name, colour in (("stiffness", "tab:blue"), ("damping", "tab:orange")):
            if name in path:
                values = np.asarray(path[name], dtype=float)
                axes[1].plot(values, color=colour, lw=1.4, label=f"{name} (truth {getattr(system, name):g})")
                axes[1].axhline(getattr(system, name), color=colour, ls="--", lw=0.9)
        axes[1].set(xlabel="epoch", ylabel="value", title="what the optimiser walked to")
        axes[1].legend(frameon=False, fontsize=8)

    labels = ["rk4", "newmark", "forward PINN", "inverse PINN"]
    responses = [system.response(t, method="rk4"), system.response(t, method="newmark"),
                 forward.response, inverse.response]
    residuals = [system.relative_residual(r) for r in responses]
    axes[2].bar(labels, np.maximum(residuals, 1e-18), color=["tab:green", "tab:green", "tab:red", "tab:red"])
    axes[2].set_yscale("log")
    axes[2].set(ylabel="relative residual of the equation of motion", title="the same check on every method")
    axes[2].tick_params(axis="x", rotation=15)
    fig.tight_layout()
    fig.savefig("04_learned_response.png", dpi=150)
    plt.close(fig)

    return {"inverse_pinn_stiffness": inverse.identified["stiffness"],
            "inverse_pinn_damping": inverse.identified["damping"],
            "inverse_pinn_stiffness_error": inverse.errors_against(system)["stiffness"],
            "inverse_pinn_damping_error": inverse.errors_against(system)["damping"],
            "forward_pinn_relative_residual": system.relative_residual(forward.response),
            "exact_response_relative_residual": system.relative_residual(system.response(t, method="rk4"))}


def evidence_graph() -> dict:
    print("\n=== 5. the evidence graph: what was verified, on which version, approved as what ===")
    system = MassSpringDamper(mass=1.0, damping=0.5, stiffness=10.0, initial_displacement=1.0)
    chain = ChainSystem.uniform(6, mass=1.0, stiffness=100.0, damping_ratios=(0.02, 0.03))
    measured = synthetic_observations(system, np.linspace(0.0, 3.0, 601), noise=0.02)

    graph = EvidenceGraph()
    graph.verify(system)
    graph.verify(chain)
    for coupling in chain.couplings():          # the junctions are entities of their own, children of the chain
        graph.verify(coupling)
    dataset = graph.verify(measured)
    print(graph.report().replace("\n", "\n  "))

    print("\n  -- the same evidence, asked at four scopes")
    for scope in ("self", "components", "interfaces", "recursive"):
        report = graph.validate(chain.name, scope=scope)
        print(f"    {scope:<12} {report.status:<10} ({len(report.checked)} checked, "
              f"{len(report.blocking)} blocking)")
    runtime = graph.validate(chain.name, scope="runtime", inputs={"time": 1.0})
    print(f"    {'runtime':<12} {runtime.status:<10} ({runtime.message})")

    print(f"\n  -- the dataset carries the window it covers: {dataset.entity_id} "
          f"-> {dataset.validity_domain}")
    print(f"    inside  (t = 2 s): {graph.require(dataset.entity_id, inputs={'time': 2.0}).status}")
    try:
        graph.require(dataset.entity_id, inputs={"time": 9.0})
    except IncompleteEvidence as err:
        print(f"    outside (t = 9 s): refused -- {err}")

    print("\n  -- the chain moves (element 3 loses 20 %): what it was built on goes stale")
    graph.verify(chain.with_damage(2, 0.2))
    stale = graph.stale()
    after = graph.validate(chain.name, scope="interfaces")
    print(f"    {len(stale)} entities stale: {', '.join(sorted(stale))[:80]}...")
    print(f"    interfaces scope: {after.status} ({len(after.blocking)} blocking)")
    print("    a junction verified against the old chain is not evidence about the new one -- that is why the")
    print("    hashes are pinned, and why re-verifying is a per-entity decision rather than a rebuild")

    junctions = [c.node for c in chain.couplings()]
    balances = {c.node: c.relative_residual(chain.modal_response(np.linspace(0.0, 1.0, 401),
                                                                 u0=np.eye(chain.n_dof)[0]))
                for c in chain.couplings()}
    return {"graph_entities": len(graph.entities),
            "junctions_verified": len(junctions),
            "junction_balance_max": max(balances.values()),
            "dataset_samples_per_period": next(r.value for r in verify_observations(measured).ran
                                               if r.name == "sampling resolves the oscillation"),
            "stale_after_the_chain_moved": len(stale),
            "interfaces_scope_after_the_chain_moved": after.status}


def main() -> None:
    OUT.update(forward_and_verify())
    OUT.update(inverse_parameters())
    OUT.update(damage_localisation())
    OUT.update(learned_response())
    OUT.update(evidence_graph())
    print("\n=== summary ===")
    for key, value in OUT.items():
        shown = f"{value:.4g}" if isinstance(value, float) else value
        print(f"  {key}: {shown}")
    print("\nfigures: 01_forward_references.png, 02_inverse_parameters.png, 03_damage_localisation.png, "
          "04_learned_response.png")


if __name__ == "__main__":
    main()
