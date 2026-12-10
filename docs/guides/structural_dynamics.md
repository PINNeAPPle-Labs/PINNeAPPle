# Structural dynamics: the component, its references, and the two inverse problems

A mass on a spring and a dashpot is the smallest structural-dynamics problem there is, and the reason to have it in
the library is not to hand a differential equation to a network. It is that **every number has a reference to be
measured against**: the one-degree-of-freedom response has a closed form, a chain of them has modal superposition of
those closed forms, and Runge-Kutta and Newmark-beta are two numerical methods that are not the one being checked. A
PINN, a surrogate or a measured signal is then compared with all three, and the comparison is a report instead of a
claim.

```python
import numpy as np
import pinneapple as pp

system = pp.physics.MassSpringDamper(mass=1.0, damping=0.5, stiffness=10.0, initial_displacement=1.0)
print(system)          # MassSpringDamper(M=1 kg, C=0.5 N.s/m, K=10 N/m) -- 0.5033 Hz, zeta=0.07906, underdamped
t = np.linspace(0.0, 10.0, 4001)
exact = system.free_response(t)                   # exact: u, v and a, differentiated analytically
newmark = system.response(t, method="newmark")    # one of the two independent references
print(exact.compare(newmark)["displacement_relative_l2"])
```

## The component

`MassSpringDamper` is immutable and carries the parameters in SI units (`kg`, `N·s/m`, `N/m`, `m`, `m/s`). It reports
the three regimes and the quantities an engineer reads off them -- `natural_frequency`, `damped_frequency`,
`damping_ratio`, `critical_damping`, `logarithmic_decrement` -- and `with_parameters(**changes)` returns a revised copy,
so an evidence record can point at the version it used.

`free_response(t)` returns the closed form in all three regimes, including `zeta = 1` exactly, where the underdamped
and overdamped forms both divide by zero. It returns `u`, `v` and `a` with `v` and `a` differentiated analytically: a
response built by differencing the displacement twice measures the difference scheme, not the solution, and the
residual check below would be measuring the wrong thing.

`ChainSystem` is the same element repeated `n` times -- `n` masses in series with `n + 1` springs, both ends fixed, a
shear frame:

```python
chain = pp.structure.ChainSystem.uniform(8, mass=1.0, stiffness=100.0, damping_ratios=(0.02, 0.02))
print(chain.omega_n()[:3] / (2 * np.pi))       # the first three natural frequencies, in Hz
print(chain.modal_damping_ratios())            # what the Rayleigh fit actually produces, mode by mode
```

The closed-form spectrum of the undamped chain is `omega_k = 2 sqrt(k/m) sin(k pi / (2 (n + 1)))` (Clough and Penzien,
ch. 12), which the tests check to machine precision. Damping is proportional, `C = alpha M + beta K` (Caughey and
O'Kelly), fitted to the modal damping ratios you give -- which is why the modes decouple and the exact reference can be
a superposition of one-degree-of-freedom closed forms:

```python
u0 = np.zeros(8); u0[0] = 0.01
reference = chain.modal_response(t, u0=u0)      # exact for proportional damping
numeric = chain.integrate(t, method="rk4", u0=u0)
```

A chain whose damping does not commute with `M` and `K` would need the complex modes, and `modal_response` says so in
its docstring rather than pretending.

## The two numerical references

```python
from pinneapple_physics.mechanical import newmark_beta, rk4
```

Both take `M`, `C` and `K` as scalars or dense arrays of any size and return `u`, `v` and `a` on the grid that
produced them. `rk4` is the general-purpose baseline (fourth order); `newmark_beta` with `beta=1/4, gamma=1/2`
(average acceleration) is what a structural engineer would run (second order, unconditionally stable for a linear
system), and the pair is recorded in the result's `meta` so a number is never quoted as "Newmark" without saying which
member of the family ran.

The orders are measured, not assumed -- `examples/structural_dynamics/01_mass_spring_damper.py` fits the error against
the step and gets **4.01** and **2.00**:

| method | max &#124;u - u_exact&#124; at 4001 points | measured order |
|---|---|---|
| closed form | 0 (it is the reference) | -- |
| `rk4` | 2.7e-10 (relative L2) | 4.01 |
| `newmark` | 4.3e-05 (relative L2) | 2.00 |

## The verification report

```python
from pinneapple_veriphysics.structural_dynamics import verify

report = verify(newmark, system=system, reference=exact)
print(report.render())
```

The report is the library's usual vocabulary (`CheckResult` / `CheckReport`), so it sits next to the other VeriPhysics
checks without a translation table. What each check can and cannot see:

| check | what it measures | what it does **not** see |
|---|---|---|
| equation of motion | `max abs(M a + C v + K u - F)` over the largest force term | nothing about the solution: a response can satisfy it exactly and be the wrong amplitude |
| energy balance | `dE/dt - (F v - C v^2)`, in watts | **it is not independent evidence**: substituting the equation of motion gives `dE/dt = -v (M a + C v + K u - F)`, the residual weighted by the velocity, and it vanishes where the velocity does |
| passivity | the mechanical energy of a passive system cannot grow | anything about a loaded system, where growth is the point -- the check is then `not run` |
| reference agreement | relative L2 of the displacement against an independent method | nothing if the "reference" is the method itself |
| frequency agreement | the damped frequency from the zero crossings of both signals | the undamped frequency, when the damping is high: at `zeta = 0.3` the difference is 4.6 % |
| amplitude and phase | peak ratio, and the lag from the cross-correlation | a phase finer than one grid step, and the check refuses rather than quoting it |
| identification | the widest relative standard deviation of a recovered parameter | whether the model is right -- only whether the data pins the parameters |

Three rules the report keeps: a check whose input is missing is `not run` with its reason and it lowers the coverage; a
response is never its own reference; and the criteria come from `StructuralCriteria`, whose defaults are a development
policy, not universal engineering limits (`residual=1e-3`, `energy_balance=1e-3`, `passivity=1e-6`, `reference=1e-2`,
`frequency=1e-2`, `amplitude=1e-2`, `phase_degrees=5`, `identifiability=0.1`).

The report is identical for a chain: pass the `IntegrationResult` and the `ChainSystem`.

## The parameters of the component

```python
from pinneapple_analysis.inverse_problems import (MassSpringDamperModel, identify_mass_spring_damper,
                                                  synthetic_observations)

truth = pp.physics.MassSpringDamper(1.0, 0.5, 10.0, initial_displacement=0.02)
observations = synthetic_observations(truth, np.linspace(0.0, 20.0, 2001), noise=0.01, seed=0)
result = identify_mass_spring_damper(observations, unknown=("stiffness", "damping"),
                                     model=MassSpringDamperModel(truth.with_parameters(stiffness=5.0, damping=1.0),
                                                                 unknown=("stiffness", "damping")))
print(result.to_markdown())
```

With the mass known -- from the drawing, or a weighing -- the fit returns `K = 9.999 [9.995, 10.003]` and
`C = 0.5002 [0.4988, 0.5016]` for a system built with 10 and 0.5, and the Cramer-Rao bound is 0.02 % and 0.1 %.

**What it cannot do, said before anyone fits anything.** With `M`, `C` and `K` all free the same record reports all
three as unidentifiable and gives unbounded intervals. The response depends on them only through
`omega_n = sqrt(K/M)` and `zeta = C / (2 sqrt(K M))`: multiplying all three by any factor leaves every measured number
identical, so the Fisher information has an exact zero eigenvalue along `(ln M, ln C, ln K) = (1, 1, 1)`. The analysis
finds it, and `pinneapple_veriphysics.structural_dynamics.identification_agreement` fails on it. What separates the
three is information the displacement does not carry: a known mass, a load cell, or two tests at different amplitudes
in a nonlinear fixture.

## Localised damage in a chain

A localised loss of stiffness -- a cracked weld, a loosened bolt, a fatigued storey -- is modelled as the literature
models it: element `e` keeps `1 - severity` of its stiffness and the mass does not change (Doebling et al., 1996).
That is a model, with its assumptions stated: no added mass, no change of damping, no nonlinearity.

```python
from pinneapple_analysis.inverse_problems import identify_damage, modal_signature

baseline = pp.structure.ChainSystem.uniform(8, mass=1.0, stiffness=100.0, damping_ratios=(0.02, 0.02))
damaged = baseline.with_damage(2, 0.20)                 # spring 3 lost 20 % of its stiffness
frequencies, shapes = modal_signature(damaged, 4)       # four measured modes

print(identify_damage(baseline, frequencies).to_markdown())                                  # frequencies only
print(identify_damage(baseline, frequencies, measured_shapes=shapes, sensors=(0, 3, 7)).to_markdown())
```

Two answers, and the second is the interesting one:

* **From the natural frequencies alone**, 62 of the 63 candidates fit within 5 % of the best one, and the true element
  is tied with its mirror: a chain that is symmetric about its centre produces *identical* frequencies when you damage
  element `e` or element `n - e` (the tests assert the equality, not a resemblance). A frequency-only identification of
  a symmetric structure cannot localise damage to one side, whatever the algorithm.
* **With the mode shapes at three sensors**, the answer is element 3 at 20 % with no alternative inside the 5 %
  resolution -- the shapes break the symmetry that the frequencies cannot.

`identify_damage` never returns only the best candidate: `alternatives` is every candidate within `resolution` of the
best misfit, `unambiguous` is true only when there is none, and the notes say what the search covered and what it did
not.

## The learned response

A network is not the right tool for a linear oscillator -- the closed form costs microseconds -- but the verification
layer should be able to say what a learned response is worth in the same terms as the numerical ones. Both routes are
library calls and neither is a training loop written here:

```python
from pinneapple_physics.mechanical import forward_pinn, inverse_pinn

t = np.linspace(0.0, 6.0, 300)
measured = system.free_response(t).displacement
fit = inverse_pinn(system, t, measured, epochs=800)     # the trainer's InversePINN
print(fit.identified, fit.errors_against(system))      # {'stiffness': 10.17, 'damping': 0.51} -> 1.7 % and 2.0 %
print(verify(fit.response, system=system, reference=system.free_response(fit.response.t)).render())

learned = forward_pinn(system, 6.0, epochs=600)        # pp.solve on the ODE as a reaction_kinetics_network problem
print(verify(learned.response, system=system, reference=system.free_response(learned.response.t)).status)
```

`forward_pinn` builds the component as the library's symbolic `ODESystem` and solves it with `pp.solve(problem,
"pinn")`; velocity is the second state the network predicts and acceleration is its derivative, taken by autograd --
not recomputed from the equation, which would make the residual check vacuous. `inverse_pinn` hands the physics to
`pinneapple_neural.trainer.inverse_pinn.InversePINN`, which optimises the weights and the unknown parameters together
against the readings.

What the two return is a response, so the report above is the same one the numerical methods get. Measured on this
machine:

| budget | what happens |
|---|---|
| inverse PINN, 800 epochs, 300 readings | `K = 10.17` (1.7 %), `C = 0.51` (2.0 %) against 10 and 0.5 |
| forward PINN, 600 epochs | relative residual 5.1 % of the force scale, and the report **fails** the reference, frequency and phase checks |
| closed form / RK4 | residual 8.9e-17, every check passes |

The third line is not a defect of the module: an under-trained network is not the closed form, and the report says so
rather than reporting a pass. The default architecture is `modified_mlp` because it was measured: on the same problem a
plain tanh MLP reaches `K = 8.63` and `C = 1.14` at 2000 epochs and a SIREN does not converge, while `modified_mlp`
reaches `K = 10.21` and `C = 0.46`. And the inverse PINN quotes a point estimate with no interval -- a network has no
Cramer-Rao bound -- so when both are available, the interval from
`identify_mass_spring_damper` is the number to quote and this one is the cross-check.

## The evidence graph: is the evidence still about the thing I am about to use?

A report answers "do these checks pass". An engineering decision needs the other question, and that is what
`pinneapple_veriphysics.evidence_graph` carries: every piece of evidence is pinned to the **content hash** of the
entity it is about, and to the hashes of the dependencies it was verified against. Change the component and everything
downstream is stale, whether or not anyone edited it.

```python
from pinneapple_veriphysics.evidence_graph import EvidenceGraph

graph = EvidenceGraph()
component = graph.verify(pp.structure.MassSpringDamper(1.0, 0.5, 10.0, initial_displacement=1.0))
print(component)          # approved at the hash of these parameters, with the metrics and their thresholds
print(graph.require(component.entity_id).status)       # the pipeline gate
```

The verifiers for the component and for the chain ship with the library
(`pinneapple_veriphysics.verifiers`), and a kind joins the graph with `@register_verifier("<kind>")`. What the graph
adds, and what it does not:

| it does | it does not |
|---|---|
| propagate staleness along the dependency edges when a hash moves | decide anything: every status came from a verifier |
| re-verify only what is stale (`verify(..., incremental=True)`) | re-verify something whose hash has not moved, unless `force=True` |
| refuse a pipeline step whose evidence is stale, rejected or `not run`, naming what blocks it (`require`) | claim that evidence transfers between entities, or that a passed check holds across a domain |
| answer `Evidence.covers(inputs)` against a declared validity domain, and treat *no declared domain* as *not covered* | invent a domain: a component whose domain was never measured covers nothing until someone measures it |

The last row is the one that matters in practice. `covers` is deliberately pessimistic: an undeclared domain is not a
wide one. `Evidence.to_dict()` / `EvidenceGraph.from_dict()` round-trip the whole thing, so the graph of a run can be
stored next to its result and diffed against the next run's.

### The junction between two elements is an entity too

`ChainSystem.couplings()` returns one `NodeCoupling` per degree of freedom: the spring coming in from the left, the
spring going out to the right, and the node's own inertia and ground damper between them. Its balance is

```
m_i a_i + alpha m_i v_i + sum_e [ k_e (u_i - u_j) + beta k_e (v_i - v_j) ] = 0
```

which is row `i` of the assembled residual -- so it is **not** a second opinion on the chain, and the report says so.
It is the same equation, cut where a substructure model, a coupling scheme or a damage localisation actually cuts it,
which buys two things: each junction can be approved or refused on its own, and a stiffness lost in one element shows
at the two junctions that element touches before it shows anywhere global. Hand the check a response from a chain whose
element 3 lost 30 % and all four junctions of the undamaged chain fail, the two worst being the ones element 3 is part
of (0.30 and 0.18 against 1.4e-3 at the far end).

```python
from pinneapple_veriphysics.structural_dynamics import verify_coupling

for coupling in chain.couplings():
    graph.verify(coupling)                       # each junction carries the chain as its dependency
print(graph.validate(chain.name, scope="interfaces"))
```

### A dataset is an entity, and it declares the window it covers

`synthetic_observations` (and any `Observations`) is verified as what it is: a record. Four checks, all read from the
record itself -- the frequency from its own zero crossings, never from the model that generated it -- plus the sigma
column against the noise level the dataset declares:

| check | what it catches |
|---|---|
| sampling resolves the oscillation | fewer than four samples per period is aliasing and fails outright; ten is the policy |
| record spans the decay | a decay cannot be measured over less than one period; two is the policy |
| noise leaves room | a record so noisy the fit is asked to recover what it cannot see |
| declared noise matches sigma | a sigma column that was overwritten, or a noise level that was |

Its validity domain is the time window it actually covers and nothing else -- a dataset says nothing about a parameter
range, so it cannot vouch for one. `graph.require(dataset_id, inputs={"time": 9.0})` refuses a query outside `[0, 3]`.

### Scopes: approved *as what*

"Approved" is never absolute. The same graph answers the question at six scopes, and walking further can only find
more that blocks:

| scope | what must be current |
|---|---|
| `self` | this entity alone |
| `components` | this entity and what it directly depends on |
| `interfaces` | this entity and the couplings recorded against it (its children of an interface kind) |
| `recursive` | this entity and its whole transitive dependency chain |
| `full_pipeline` | everything the graph holds -- the release gate |
| `runtime` | the recursive chain, inside its validity domain, with a stated uncertainty |

```python
print(graph.validate(chain.name, scope="interfaces"))     # 7 checked: the chain and its 6 junctions
print(graph.validate(chain.name, scope="runtime", inputs={"time": 1.0}))
# not run -- the evidence states no uncertainty; no validity domain is declared
```

`runtime` is the strictest on purpose: a bare point estimate with no domain is not something to run a control loop on,
and the scope says so instead of returning `approved` and letting the caller find out. A kind joins the scope
machinery by being registered as a coupling -- `@register_verifier("<kind>", interface=True)` -- which is what keeps
"the pieces are approved" from being mistaken for "the pieces joined are approved".

One consequence worth knowing: when an entity's evidence is replaced by a **rejection at the same content hash**, the
entities that depended on it are not staled, because their content did not change. Their own evidence is still true
about that content; it is the *scope* that refuses, which is exactly what the scope is for.

## What is not here yet

The component, the verification, the two inverse problems and the evidence graph are the base; these are the pieces of
the same programme that this release does not include, so nobody reads a gap as a guarantee:

* operator-learning surfaces (DeepONet, FNO) and graph networks for connected mechanical components;
* remaining useful life, continuous runtime monitoring and the digital-twin loop on top of the identified parameters;
* the per-kind verifiers for **geometry, mesh and solver**: dataset and junction are registered (and the dataset one is
  generic to any time history), but a mesh quality entity belongs with the simulation entities rather than here. The
  registry takes them the same way: `@register_verifier("...")`, no change to the graph.

## References

* Thomson, W.T. and Dahleh, M.D., *Theory of Vibration with Applications*, 5th ed., Prentice Hall, 1998, ch. 2.
* Craig, R.R. and Kurdila, A.J., *Fundamentals of Structural Dynamics*, 2nd ed., Wiley, 2006, ch. 2-4.
* Clough, R.W. and Penzien, J., *Dynamics of Structures*, 2nd ed., McGraw-Hill, 1993, ch. 11-13.
* Caughey, T.K. and O'Kelly, M.E.J., "Classical normal modes in damped linear dynamic systems", *Journal of Applied
  Mechanics* 32(3), 1965, 583-588.
* Newmark, N.M., "A method of computation for structural dynamics", *Journal of the Engineering Mechanics Division*
  (ASCE) 85(3), 1959, 67-94.
* Chopra, A.K., *Dynamics of Structures*, 4th ed., Prentice Hall, 2012, ch. 2 and ch. 5.
* Butcher, J.C., *Numerical Methods for Ordinary Differential Equations*, 3rd ed., Wiley, 2016.
* Doebling, S.W., Farrar, C.R., Prime, M.B. and Shevitz, D.W., "Damage identification and health monitoring of
  structural and mechanical systems from changes in their vibration characteristics: a literature review", LA-13070-MS,
  Los Alamos National Laboratory, 1996.
* Farrar, C.R. and Worden, K., *Structural Health Monitoring: A Machine Learning Perspective*, Wiley, 2013.
* Salawu, O.S., "Detection of structural damage through changes in frequency: a review", *Engineering Structures*
  19(9), 1997, 718-723.
* Raue, A., Kreutz, C., Maiwald, T., Bachmann, J., Schilling, M., Klingmüller, U. and Timmer, J., "Structural and
  practical identifiability analysis of partially observed dynamical models by exploiting the profile likelihood",
  *Bioinformatics* 25(15), 2009, 1923-1929.
* ASME V&V 20-2009, *Standard for Verification and Validation in Computational Fluid Dynamics and Heat Transfer*.
