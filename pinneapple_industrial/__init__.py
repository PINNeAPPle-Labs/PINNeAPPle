"""Industrial Intelligence: constrained optimisation on the library's own engineering models — concept / MVP.

Two studies, both driven by a model that already exists in the library and neither of them a simulation of its own:

* :mod:`.process` (#1836) — **process optimisation**. The shell-and-tube cooler of ``pinneapple_presets`` rated by
  epsilon-NTU (Kern, Gnielinski, TEMA fouling, every input with its source) is the plant; this module adds the
  operating envelope, the hard process / safety / validity constraints, the baseline operating point, a constrained
  optimiser that rejects what it cannot make feasible, the Pareto record, an uncertainty statement, and the re-run of
  the winner through the preset itself.
* :mod:`.multiobjective` (#1840) — **multiobjective design**. Tube count, standard tube length, baffle ratio and
  cooling-water flow searched for the Pareto front of heat duty, area (capital-cost proxy) and pumping power, every
  point a rating of the same preset, every pick re-solved by it with its checks.

    import pinneapple_industrial as ind
    r = ind.optimize_process()          # baseline vs optimised pumping power under the process spec
    print(r.summary())
    d = ind.design_front(seed=0)        # Pareto front of duty, area and pumping power
    print(d.summary())

Labels: ``ind.LABEL`` is ``"MVP"``. Each result carries ``label``, ``validated=False`` and its ``limitations``, and
no number in it is claimed beyond what was measured with the model it came from: no gain without a recorded
comparison, no speedup, no accuracy claim, and nothing validated against plant data or a built exchanger.
"""
from __future__ import annotations

from .multiobjective import DesignResult, DesignSpec, design_front, plot_front
from .process import (
    LABEL,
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

__all__ = [
    # labels
    "LABEL",
    # #1836 — process optimisation
    "Envelope", "Quantity", "ProcessSpec", "ProcessResult", "constraints", "constraints_of", "operating_point",
    "scan", "pareto_record", "optimize_process", "with_supply", "with_target",
    # #1840 — multiobjective design
    "DesignSpec", "DesignResult", "design_front", "plot_front",
]
