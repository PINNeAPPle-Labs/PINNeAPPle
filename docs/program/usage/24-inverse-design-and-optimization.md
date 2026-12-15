# 24 — Inverse design and optimization

A design study whose answer is the **reference's** measurement, not the surrogate's guess, and whose feasibility
includes what the shop floor can build. Reach for it when a front of candidates has to become a design you can
defend: the surrogate proposes, a higher-fidelity evaluator measures, and a candidate survives only if that
evaluator found it feasible. The namespace is `pp.design_opt` (the door onto `pinneapple_design.design_optimizer`);
`pp.design(text, answers=...)` is the same engine reached from a sentence through a deterministic parser, with an
optional `IntentLLM` behind it.

## Template

```python
import numpy as np

import pinneapple as pp
from pinneapple_design.design_optimizer.manufacturing import Manufacturing, Rule

space = pp.design_opt.DesignSpace([pp.design_opt.Variable("wall", 0.0005, 0.006, unit="m"),
                                   pp.design_opt.Variable("length", 0.05, 0.4, unit="m")])

# the surrogate under-predicts stress by half, so its idea of feasible is optimistic
surrogate = pp.design_opt.FunctionEvaluator(
    lambda X: {"mass": X[:, 0] * X[:, 1] * 7800.0 * 1.1,
               "deflection": X[:, 1] ** 3 / X[:, 0],
               "stress": 5e4 / X[:, 0]},
    ["mass", "deflection", "stress"], name="surrogate", fidelity="surrogate")
reference = pp.design_opt.FunctionEvaluator(
    lambda X: {"mass": X[:, 0] * X[:, 1] * 7800.0,
               "deflection": X[:, 1] ** 3 / X[:, 0],
               "stress": 1e5 / X[:, 0]},
    ["mass", "deflection", "stress"], name="reference", fidelity="reference")

shop = Manufacturing((Rule("minimum", ("wall",), value=0.0005, unit="m", label="minimum wall"),))
problem = pp.design_opt.DesignProblem(
    "bracket", space, [pp.design_opt.Objective("mass"), pp.design_opt.Objective("deflection")],
    [pp.design_opt.Constraint("stress", upper=5e7)], surrogate, manufacturing=shop)
evaluations = problem.evaluate(space.sample(200, seed=3))

selection = pp.design_opt.verify.select_verified(problem, evaluations, reference, n=3)
for design in selection.designs:
    print("selected", {k: round(v, 5) for k, v in design["params"].items()},
          "reference", {k: round(v, 3) for k, v in design["reference"].items()},
          "surrogate mass", round(design["surrogate"]["mass"], 3))
for design in selection.rejected:
    print("rejected", round(design["params"]["wall"], 5), "-", design["status"], "-", design["why"])
```

**What to expect.** One selected design and two rejected ones over 200 sampled candidates: `selected {'wall':
0.00527, 'length': 0.05503} reference {'mass': 2.263, 'deflection': 0.032, 'stress': 18970356.051} surrogate mass
2.489` — the entry carries `reference`'s own outputs with the surrogate's beside them, so the 10 % mass gap is on
the answer rather than hidden by it — then two `rejected ... rejected by reference ... the reference found this
design infeasible`: the thin walls the surrogate called feasible. Nothing in `designs` was not measured by the
reference.

A rule the shop cannot meet is a constraint, not a penalty, and a reference that fails selects nothing:

```python
import pinneapple as pp
from pinneapple_design.design_optimizer.manufacturing import Manufacturing, Rule
from pinneapple_design.design_optimizer.verify import SelectionRefused

shop = Manufacturing((Rule("minimum", ("wall",), value=0.002, unit="m", label="minimum wall"),
                      Rule("step", ("wall",), value=0.001, unit="m", label="plate comes in 1 mm steps")))
for wall in (0.001, 0.0025, 0.003):
    print(wall, "->", shop.reasons({"wall": wall, "length": 0.1}) or ["makeable"])

space = pp.design_opt.DesignSpace([pp.design_opt.Variable("wall", 0.002, 0.006, unit="m")])
surrogate = pp.design_opt.FunctionEvaluator(lambda X: {"mass": 780.0 * X[:, 0]}, ["mass"],
                                            name="surrogate", fidelity="surrogate")
problem = pp.design_opt.DesignProblem("wall only", space, [pp.design_opt.Objective("mass")], [], surrogate)
evaluations = problem.evaluate(space.sample(20, seed=0))


def solver_did_not_start(X):
    raise RuntimeError("the solver did not start")


broken = pp.design_opt.FunctionEvaluator(solver_did_not_start, ["mass"], name="broken reference",
                                         fidelity="reference")
try:
    pp.design_opt.verify.require_verified(problem, evaluations, broken)
except SelectionRefused as refused:
    print("refused:", refused.reasons[0].split(": ")[-1])
```

**What to expect.** `0.001 -> ['minimum wall: wall >= 0.002 m — 0.001m is 0.001 below the minimum']`,
`0.0025 -> ['plate comes in 1 mm steps: wall on a 0.001 m step — 0.0025m is between 0.002 and 0.003']` and
`0.003 -> ['makeable']`, then `refused: RuntimeError: the solver did not start`. The refusal is the point: a
reference that fails never falls back to what the surrogate liked.

## Where it lives

- `pinneapple_design/design_optimizer/study.py` — `DesignProblem` (with `manufacturing=`), `DesignSpace`,
  `Variable`, `Objective`, `Constraint`, `FunctionEvaluator`, `Evaluations.feasible`.
- `pinneapple_design/design_optimizer/manufacturing.py` — `Rule` (`minimum`, `maximum`, `step`, `ratio`,
  `smoothness`) and `Manufacturing`; each rule returns a normalised violation for the optimiser and a sentence in
  its own words for a reader.
- `pinneapple_design/design_optimizer/verify.py` — `select_candidates`, `verify_candidates`, `select_verified`,
  `require_verified`, `SelectionRefused`, `GPSurrogate`, `surrogate_assisted` (active learning against the
  reference).
- `pinneapple/__init__.py` — `pp.design_opt` (this engine) and `pp.design` (the text door, onto
  `pinneapple_design.intent`).
- Tests: `tests/test_inverse_design.py` (19 tests: the two criteria and the five rule kinds).
