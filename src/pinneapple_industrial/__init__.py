"""Industrial Intelligence: engineering models, automation and decision acceleration on the library's own solvers.

Four studies, each driven by a model or a solver that already exists in the library, and none of them a simulation
of its own:

* :mod:`.process` (#1836) — **process optimisation**. The shell-and-tube cooler of ``pinneapple_presets`` rated by
  epsilon-NTU (Kern, Gnielinski, TEMA fouling, every input with its source) is the plant; this module adds the
  operating envelope, the hard process / safety / validity constraints, the baseline operating point, a constrained
  optimiser that rejects what it cannot make feasible, the Pareto record, an uncertainty statement, and the re-run of
  the winner through the preset itself.
* :mod:`.multiobjective` (#1840) — **multiobjective design**. Tube count, standard tube length, baffle ratio and
  cooling-water flow searched for the Pareto front of heat duty, area (capital-cost proxy) and pumping power, every
  point a rating of the same preset, every pick re-solved by it with its checks.
* :mod:`.automation` (#1837) — **engineering automation**. A CAD -> mesh -> solve -> dataset -> model -> report
  pipeline whose steps are content-addressed (a re-run recomputes nothing), whose failures are recorded with their
  reason instead of being swallowed, whose retries are bounded and named, and which stops at a human approval point
  until a role allowed to sign it does.
* :mod:`.acceleration` (#1838) — **simulation and decision acceleration**. A heat-spreading base plate solved by the
  library's P1 finite elements, measured wall time per design, a surrogate trained on a leakage-safe split with a
  conformal interval, physical gates on the predicted field, and a domain gate that refuses what it was not trained
  for. The plate's closed form is the independent reference for both the solver's and the surrogate's error.

    import pinneapple_industrial as ind
    r = ind.optimize_process()          # baseline vs optimised pumping power under the process spec
    print(r.summary())
    d = ind.design_front(seed=0)        # Pareto front of duty, area and pumping power
    print(d.summary())
    study = ind.run_study(n_doe=48, out="runs/plate")     # measured: solver time, surrogate latency, error
    print(study.summary())

    run = ind.run_pipeline(ind.plate_pipeline(), ind.default_inputs(), out="runs/automation")   # stops unsigned
    ind.approve(run.folder, "report", role=ind.APPROVER, user="head of engineering")
    run = ind.run_pipeline(ind.plate_pipeline(), ind.default_inputs(), out="runs/automation")   # cached, done
    run.status, run.artifact("report")["digest"]

Labels: ``ind.LABEL`` is ``"MVP"`` and ``ind.VALIDATED`` is ``False``. Each result carries ``label``,
``validated=False`` and its ``limitations``, and no number in it is claimed beyond what was measured with the model
it came from: no gain without a recorded comparison, no speedup, no accuracy claim, and nothing validated against
plant data, a built exchanger or a measurement of a real part.

Merging note (both branches off the same base)
----------------------------------------------
:mod:`pinneapple_industrial` was created by two branches at once. They touched this file in the import list and
``__all__`` only, and both define ``LABEL``: the merge keeps the union of the four modules and one ``LABEL`` (both
were ``"MVP"``). Nothing else collided — the module names are disjoint.
"""
from __future__ import annotations

from .acceleration import (
    CASE,
    FIELD,
    INPUTS,
    LIMITATIONS,
    OUTPUTS,
    SCALARS,
    AccelerationStudy,
    ConductionPlateSimulator,
    DecisionSurface,
    PlateCase,
    case_contract,
    exact_rise,
    run_study,
    solve_design,
)
from .automation import (
    APPROVER,
    AUTOMATION_LIMITATIONS,
    ENGINEER,
    PIPELINE_VERSION,
    VIEWER,
    Context,
    Pipeline,
    Role,
    Run,
    Step,
    StepFailure,
    TransientFailure,
    approve,
    default_inputs,
    plate_pipeline,
    refuse,
    run_pipeline,
)
from .multiobjective import DesignResult, DesignSpec, design_front, plot_front
from .process import (
    Envelope,
    ProcessResult,
    ProcessSpec,
    Quantity,
    constraints,
    constraints_of,
    operating_point,
    optimize_process,
    pareto_record,
    scan,
    with_supply,
    with_target,
)

LABEL = "MVP"
#: ``False`` on purpose: no measurement of a real part and no plant data were used anywhere in this package.
VALIDATED = False
#: The acceleration case's limitations, re-exported under a name that says which module they belong to.
ACCELERATION_LIMITATIONS = LIMITATIONS

__all__ = [
    # labels
    "LABEL", "VALIDATED",
    # #1836 — process optimisation
    "Envelope", "Quantity", "ProcessSpec", "ProcessResult", "constraints", "constraints_of", "operating_point",
    "scan", "pareto_record", "optimize_process", "with_supply", "with_target",
    # #1840 — multiobjective design
    "DesignSpec", "DesignResult", "design_front", "plot_front",
    # #1837 — engineering automation
    "APPROVER", "AUTOMATION_LIMITATIONS", "ENGINEER", "PIPELINE_VERSION", "VIEWER", "Context", "Pipeline", "Role",
    "Run", "Step", "StepFailure", "TransientFailure", "approve", "default_inputs", "plate_pipeline", "refuse",
    "run_pipeline",
    # #1838 — simulation and decision acceleration
    "AccelerationStudy", "CASE", "ConductionPlateSimulator", "DecisionSurface", "FIELD", "INPUTS", "LIMITATIONS",
    "OUTPUTS", "PlateCase", "SCALARS", "case_contract", "exact_rise", "run_study", "solve_design",
    "ACCELERATION_LIMITATIONS",
]
