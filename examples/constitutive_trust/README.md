# Can you trust your neural material model?

Two experiments on the same elastoplastic material, both run through the verification layer of
`pinneapple_veriphysics`: the models are adapted (`model_adapter`), probed (`constitutive`), scanned against the
thermodynamic inequalities (`thermodynamics`), placed against the histories they were trained on (`history_domain`)
and judged by a declarative contract (`contracts`). Neither script proves anything about a particular architecture.
Both show what the layer finds when it is pointed at models nobody has verified yet.

```
python examples/constitutive_trust/01_neural_material_trust.py
python examples/constitutive_trust/02_neural_constitutive.py
```

## 01 — a surrogate against the reference law

A stateless linear map from strain to stress, fitted on a monotonic uniaxial-stress path, against the J2 reference
law, both on a held-out cyclic non-proportional path.

| Model | RMSE training [MPa] | RMSE held-out [MPa] | States violating dissipation | Thermodynamic report |
|---|---|---|---|---|
| Linear surrogate | 0.00 | 55.75 | 28 | fail |
| J2 reference + VeriPhysics | 0.00 | 0.00 | 0 | pass |

A linear-hardening uniaxial path is exactly a straight line, so a linear fit is *exactly* right on it and 55.75 MPa
wrong off it. The 28 violations come from the elastic free energy the surrogate declares: the check never looks
inside it.

## 02 — two neural constitutive models

Both trained on four reference paths (monotonic, cyclic, shear, biaxial, with an elastic ramp at the start of each).
Held-out path: five cycles at a slightly different amplitude and shear rate. Measured 2026-11-28, one run, CPU.

| Model | RMSE in-distribution [MPa] | RMSE held-out [MPa] | Dissipation states, in-distribution | Dissipation states, held-out | Constitutive probes | Contract |
|---|---|---|---|---|---|---|
| N0 reference J2 | 0.0 | 0.0 | 0 of 63 | 0 of 69 | pass, 100 % coverage | rejected (outside the domain) |
| N1 plain MLP | 10.7 | 27.2 | not run (no free energy declared) | not run | fail, 33 % coverage | rejected |
| N2 structured hybrid | 52.7 | 426.9 | 11 of 63 | 54 of 69 | fail, 100 % coverage | rejected |

- **N1** is a stateless MLP from strain to stress. It is the *most accurate* model in the table and the one with
  the least evidence: without a declared free energy the dissipation question is not answered at all for it.
- **N2** is a hybrid: a learned inelastic update on top of a classical elastic law and a **declared** free energy,
  so its stress is the derivative of its free energy by construction. It can be asked the thermodynamic question,
  and the answer is no: 11 negative-dissipation states where it was trained, 54 of 69 where it was not.
- The constitutive probes are the three a solver asks at every integration point: one yield surface (spread of the
  onset deviatoric stress across six directions), associated flow (angle between the inelastic strain and the
  deviatoric stress), and complementarity (no flow inside the surface). N2 fails all three; N1 cannot even be asked
  two of them, and those two are reported `not run`, not passed.
- The history-aware domain marks the held-out path unsupported for every model, the reference law included: a
  supported path is not a validated one, and neither is a converged one.

## What the numbers mean

- Accuracy and admissibility are different measurements, and the most accurate model here is the least examined.
- A declared free energy makes the thermodynamic checks **run**; it does not make them pass. Structure guarantees
  the relation it enforces and nothing else.
- A check that did not run is reported as `not run` and lowers the coverage. Nothing in the tables is a pass by
  absence.

## Limits

- Two scripts, one material, small networks (a 64-unit MLP, ~6000 full-batch epochs, CPU, seconds to run). These are
  demonstrations of the *layer*, not benchmarks of neural constitutive modelling.
- The reference law is itself simple: small strains, isothermal, linear hardening.
- The held-out path is near the training distribution on purpose; a further path would measure extrapolation, which
  the domain already refuses to support.

Packages: `pinneapple_veriphysics.{model_adapter, constitutive, thermodynamics, history_domain, contracts,
constitutive_reference}`. The design behind them is in
[docs/strategy/history_aware_verification.md](../../docs/strategy/history_aware_verification.md).
