# 35 — Design space exploration

One study object carries the four things a design decision needs: the design of experiments, the Sobol' indices of
each output, the Pareto front, and a feasibility label on every front member. It comes from
`pinneapple_analysis.design_study` and is run by `run_study(spec, evaluator)`. Reach for it when the question is "what
should I change, what does the answer depend on, and which of these designs am I allowed to build".

## Template

```python
from pinneapple_analysis.design_study import run_study
from pinneapple_analysis.design_study.examples import wing_study, wing_vlm

study = wing_study()
run = run_study(study, wing_vlm)                    # the evaluator is the wing model, not a solver: every number
print(sorted({row["tag"] for row in run.rows}))     # is a measurement of that model
print("sensitivity:", run.sensitivity["source"], run.sensitivity["n_evals"])
for output, data in run.sensitivity["outputs"].items():
    print(" ", output, [round(float(index), 3) for index in data["ST"]], data["ranking"])

front = run.pareto[0]
print({key: front[key] for key in ("source", "verified", "feasible", "violated")})
again = wing_vlm({**front["params"], **study.base.fixed, "alpha_deg": 5.0})
print("reproduces:", again == front["outputs"])
print(run.summary()["evaluations"], run.summary()["n_pareto"], len(run.rejected))
```

**What to expect.** `['baseline', 'doe', 'verification']` — the baseline, the DOE and the round that spent the budget
on front members. The sensitivity reads `surrogate 1024` and, per output, the total-order index per variable with the
ranking: `cd [0.971, 0.028] ['aspect_ratio', 'taper_ratio']` — the indices are computed on the fitted surrogate and the
record says `source='surrogate'`, because an index of a model is a statement about that model, not about the physics.
Each front member says `{'source': 'solver', 'verified': True, 'feasible': True, 'violated': []}`: the front was
re-evaluated on the reference evaluator, and the member is labelled `feasible` / `violated` / `checked` against the
limits, with a violating member also listed in `rejected` and the rule it broke. `reproduces: True` is the check that
the recorded outputs are what the evaluator says now. `summary()["evaluations"]` prints the budget as spent:
`{'used': 14, 'baseline': 1, 'doe': 10, 'verify': 3, 'search': 6, 'max': 20}`, then `8` front members and `8`
rejections.

The example evaluators are closed-form models with a stated validity limit (`beam_study`/`beam_fdm` is the one whose
reference is a numerical solve). A real study replaces the evaluator and not the spec: the `Evaluator` section names a
catalog tool and the adapter the app builds from it.

## Where it lives

- `pinneapple_analysis/design_study/spec.py` — `DesignStudy` (schema `pinneapple-design-study/v1`), `Variable`,
  `Evaluator`, `Objective`, `Limit`, `Budget`, `Verifier`, and the refusals (an output with no unit, a limit that
  bounds nothing, an unknown field).
- `pinneapple_analysis/design_study/study.py` — `run_study`, `StudyRun`, `_classify` (feasibility), `_sensitivity`
  (Sobol' on the surrogate, `NaN` rather than `0.0` where variance is absent).
- `pinneapple_analysis/design_study/examples.py` — `wing_study`/`wing_vlm`, `heatsink_study`/`heatsink_model`,
  `polar_study` (surrogate), `beam_study`/`beam_fdm` (solver), `slab_study` (pinn).
- Tests: `tests/test_design_space_exploration.py` (28), `tests/test_design_study_workflow.py`.
