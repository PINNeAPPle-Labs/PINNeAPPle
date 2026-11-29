# Can you trust your neural material model?

Two models of the same elastoplastic material, loaded the same way, then loaded in a way they were not trained on.

| Model | What it is |
|---|---|
| A | A stateless linear map from strain to stress, fitted by least squares on the training path: the shape most neural constitutive models start in |
| B | Small-strain J2 with combined hardening, integrated incrementally, carrying plastic strain, accumulated plastic strain and backstress in its state |

Both go through the same verification layer: the stress on a held-out cyclic, non-proportional path; the dissipation
inequality computed from each model's **declared** free energy; the adapter audit; and the history-aware domain,
which asks not only whether the states were seen but whether the path was.

```
python examples/constitutive_trust/01_neural_material_trust.py
```

Measured on 2026-11-28 (`python3.11`, one run):

| Model | Stress RMSE, training path [MPa] | Stress RMSE, held-out path [MPa] | States violating dissipation | Thermodynamic report |
|---|---|---|---|---|
| A linear surrogate | 0.00 | 55.75 | 28 | fail |
| B J2 reference + Veriphysics | 0.00 | 0.00 | 0 | pass |

The held-out path is outside the history-aware domain for both: **UNSUPPORTED** (`history_coverage_gap`). Model B is
admissible everywhere it was scanned and still unvalidated off its evidence, which is the distinction the layer
exists to keep.

## What the numbers mean

- A linear-hardening uniaxial path is exactly a straight line, so a linear surrogate is *exactly* right on it
  (RMSE 0.00 MPa over 40 states) and 55.75 MPa wrong on a non-proportional path. Training-path agreement is not a
  small claim here; it is an artefact of the protocol.
- The 28 states violating the dissipation inequality are not a modelling opinion: with the elastic free energy the
  surrogate declares, `σ:ε̇ − ψ̇` goes negative. The check never looks inside the surrogate.
- Model B passes because its declared free energy is the one its stress is derived from. It still fails the history
  domain on the held-out path, because a supported model is not a validated one.

## Limits

- The demo is small and synthetic: one material, two models, unit time steps. It shows the mechanism, not a
  production assessment.
- The linear surrogate stands in for a neural constitutive model; a trained network would be a harder test, and it
  has not been run yet.
- The reference law is a reference: one linear hardening law, small strains, isothermal.

Packages: `pinneapple_veriphysics.model_adapter`, `pinneapple_veriphysics.thermodynamics`,
`pinneapple_veriphysics.history_domain`, `pinneapple_veriphysics.constitutive_reference`. The design behind them is in
[docs/strategy/history_aware_verification.md](../../docs/strategy/history_aware_verification.md).
