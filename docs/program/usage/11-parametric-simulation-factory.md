# 11 — Parametric simulation factory

One campaign, five steps, in one call: **CAD → DOE → solver → dataset → quality control**. `run_factory` lives in
`pinneapple_autolab.factory` and takes a `DesignStudy` (the same spec `run_study` uses), a `Simulator`, and a folder
to write to. It evaluates the reference design first, then the designs the DOE planned, on a **thread** pool
(`workers=N`) — a solver is a subprocess or a caller's function and neither survives being pickled into a process
pool. The rows keep the order the DOE planned them in whatever order they finish, a failing case is a rejected row
with its reason, and every row carries its own provenance.

## Template

```python
import tempfile
from pathlib import Path

from pinneapple_analysis.design_study import Base, Budget, DesignStudy, Evaluator, Objective, Quantity, Variable
from pinneapple_autolab import FunctionSimulator
from pinneapple_autolab.factory import MaximinDoe, TemplateGeometry, run_factory

spec = DesignStudy(
    kind="surrogate", title="bend",
    base=Base(kind="geometry", ref="pp.geometries:pipe_bend_90",
              variables=[Variable("diameter", 0.05, 0.2, unit="m"),
                         Variable("bend_ratio", 1.0, 3.0, unit="R/D")],
              baseline={"diameter": 0.0762, "bend_ratio": 1.5}),
    evaluator=Evaluator(tool="toy.bend", inputs={"diameter": "diameter", "bend_ratio": "bend_ratio"},
                        outputs=[Quantity("dp", "Pa"), Quantity("er", "mm/year")],
                        conditions={"speed_m_s": 20.0}),
    objectives=[Objective("dp", "min")],
    budget=Budget(max_evaluations=7, n_doe=6, n_verify=0, seed=0))


def model(design):
    """A model, not a solver: both outputs are toy functions and are declared as such."""
    return {"dp": 900.0 * float(design["bend_ratio"]) / float(design["diameter"]),
            "er": 0.1 * float(design["bend_ratio"])}


def diverges(design):
    return "diverged" if float(design["bend_ratio"]) > 2.5 else None


run = run_factory(spec, FunctionSimulator(model, ["dp", "er"], fail=diverges),
                  out=str(Path(tempfile.mkdtemp()) / "run"), workers=4, doe=MaximinDoe(),
                  geometry=TemplateGeometry("pipe_bend_90", build=False))

print(run.status, run.decision, len(run.rows), len(run.accepted), run.dataset["n_rows"])
print(run.budget["planned"], run.budget["spent"]["accepted"], run.budget["spent"]["rejected"],
      run.budget["spent"]["workers"])
print([row.purpose for row in run.rows], run.rows[0].params)
print(run.rejected[0].reasons)
```

**What to expect.**

```
inconclusive REVIEW 7 5 5
{'doe': 6, 'max_evaluations': 7, 'cases': 7} 5 2 4
['baseline', 'doe', 'doe', 'doe', 'doe', 'doe', 'doe'] {'diameter': 0.0762, 'bend_ratio': 1.5}
['simulation ran: diverged', 'outputs complete: missing dp, er; ']
```

Seven rows for a budget of `1 + 6`, five written to the dataset and two rejected — the campaign finished, it did
not lose an hour to the case that failed. `inconclusive` / `REVIEW` is the honest verdict here and not a failure:
the simulator is a declared model recording no convergence, mesh or conservation evidence, so the data is real and
the evidence behind it is not complete. `done` / `APPROVED` requires `SimOutcome.meta` to carry the residuals, the
mesh and a GCI; `refused` means nothing was written at all. The status vocabulary has no fourth word for "fine".

`build=False` above is deliberate: it asks only for the parametric definition and its published validity limits —
the exact volume, the smallest feature, the boundary patches and a point inside the fluid, with the solid checks
`not_run` and saying so. Nothing about the run changes; the geometry checks that need a kernel are simply not run.

The campaign's own budget, planned against spent, is a field on the run:

```python
import tempfile
from pathlib import Path

from pinneapple_analysis.design_study import Budget, DesignStudy
from pinneapple_autolab import FunctionSimulator
from pinneapple_autolab.factory import GivenDesigns, TemplateGeometry, run_factory

spec = DesignStudy(
    kind="surrogate", title="bend, fixed designs",
    base={"kind": "geometry", "ref": "pp.geometries:pipe_bend_90",
          "variables": [{"name": "diameter", "lower": 0.05, "upper": 0.2, "unit": "m"},
                        {"name": "bend_ratio", "lower": 1.0, "upper": 3.0, "unit": "R/D"}],
          "baseline": {"diameter": 0.0762, "bend_ratio": 1.5}},
    evaluator={"tool": "toy.bend", "inputs": {"diameter": "diameter", "bend_ratio": "bend_ratio"},
               "outputs": [{"name": "dp", "unit": "Pa"}], "conditions": {"speed_m_s": 20.0}},
    objectives=[{"output": "dp", "sense": "min"}],
    budget=Budget(max_evaluations=4, n_doe=2, n_verify=0, seed=0))

run = run_factory(spec, FunctionSimulator(lambda design: {"dp": 900.0 / float(design["diameter"])}, ["dp"]),
                  out=str(Path(tempfile.mkdtemp()) / "run"), workers=2,
                  doe=GivenDesigns([{"diameter": 0.1, "bend_ratio": 2.0}]),
                  geometry=TemplateGeometry("pipe_bend_90", build=False))
print(len(run.rows), run.dataset["n_rows"], [row.purpose for row in run.rows])
print([round(row.params["diameter"], 4) for row in run.rows], [round(row.outputs["dp"], 3) for row in run.accepted])
print(run.budget["planned"]["doe"], run.budget["spent"]["wall_s"] > 0.0, run.status, run.decision)
```

**What to expect.**

```
2 2 ['baseline', 'doe']
[0.0762, 0.1] [11811.024, 9000.0]
2 True inconclusive REVIEW
```

The spec here is a plain dict rather than a `DesignStudy` — the factory accepts either, and `DesignStudy.from_dict`
validates the mapping into the same object (the keys are the dataclass field names: `lower`/`upper` for a variable,
`output`/`sense` for an objective). `GivenDesigns` replaces the DOE with designs you hand it, so the budget's two
planned designs are the baseline and the one given. `wall_s > 0.0` is the only wall-clock claim worth printing;
`solver_s / wall_s` is the parallel-efficiency ratio the budget also carries, and on a toy model that takes
microseconds it is noise rather than a speedup.

## Where it lives

- `pinneapple_autolab/factory/factory.py` — `run_factory`, `FactoryRun`, `FactoryRow`, `Status`,
  `default_geometry`, `_budget`.
- `pinneapple_autolab/factory/interfaces.py` — `Geometry`, `TemplateGeometry`, `AsIsGeometry`, `Doe`,
  `MaximinDoe`, `GivenDesigns`, `DatasetWriter`, `StudyDatasetWriter`.
- `pinneapple_autolab/factory/qc.py` — `FactoryQc`, `row_verdict`, `KEPT`/`REJECTED`.
- `pinneapple_analysis/design_study` — `DesignStudy`, `Base`, `Budget`, `Evaluator`, `Objective`, `Quantity`,
  `Variable`, `Budget.planned`.
- `pinneapple_design/fitmesh` — the templates (`TEMPLATES`, `pipe_bend_90`) and the CAD arrow (`cad.build_variant`).
- Tests: `tests/test_autolab_factory.py` (34).
