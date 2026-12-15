# 27 — Hierarchical and multiphysics twins

Components joined through ports that carry a quantity and a unit, each stepping at its own rate, each keeping the
validation record it arrived with, and the interface measured rather than assumed. Reach for it when two solvers of
different kinds have to be one model: the failure mode of a coupled run is not a wrong number on either side, it
is a flux that does not balance at the seam. The namespace is `pp.multiphysics` (`pinneapple.multiphysics`), a
door onto `pinneapple_simulation.multiphysics`.

## Template

```python
import numpy as np

import pinneapple as pp

pipe = pp.multiphysics.Component(
    "pipe", [pp.multiphysics.Port("q", "heat flux", "W/m2", "out")],
    step=lambda dt, inputs: {"q": 100.0}, rate=0.5,                  # steps every 0.5 s
    evidence={"bench": "ASTM C177", "error": 0.3})
wall = pp.multiphysics.Component(
    "wall", [pp.multiphysics.Port("q_in", "heat flux", "W/m2", "in"),
             pp.multiphysics.Port("T", "temperature", "K", "out")],
    step=lambda dt, inputs: {"T": 300.0 + 2.0 * inputs["q_in"]}, rate=1.0)

system = pp.multiphysics.System([pipe, wall], [("pipe.q", "wall.q_in")])
print(system.problems)                       # the wiring, before anything runs
print(system.order())                        # producers before consumers
result = system.run(until=2.0)
print(result["dt_base"], result["calls"], {name: round(value, 2) for name, value in result["state"].items()})
print(system.evidence(), system.validated())  # kept untouched -- composition validates nothing

measured = pp.multiphysics.System.conservation(
    np.array([0.0, 1.0, 2.0, 3.0]),          # 3 source cells
    np.linspace(0.0, 3.0, 7),                # 6 target cells: not a refinement of the source
    np.array([2.0, 5.0, 1.0]))
print(measured["conserved"], measured["conservation_error"], measured["integral_before"],
      measured["integral_after"], measured["linear_l1"])
```

**What to expect.** `[]` for the wiring, `['pipe', 'wall']` for the order, then `0.5 {'pipe': 4, 'wall': 2}
{'pipe.q': 100.0, 'wall.q_in': 100.0, 'wall.T': 500.0}`: the run advances on the smallest component rate and each
component steps when its own interval is due, so the wall that steps at 1 s is called twice in 2 s. `evidence()`
hands back `{'pipe': {'bench': 'ASTM C177', 'error': 0.3}, 'wall': None}` and `validated()` says
`{'pipe': True, 'wall': False}` — a component nobody validated stays visible through composition. The interface
report is `True 0.0 8.0 8.0 0.25`: the integral is conserved exactly across two discretisations that share no
interior boundary, and the first-order error is stated rather than promised.

A port that does not match is refused by name, before the run:

```python
import pinneapple as pp

pipe = pp.multiphysics.Component("pipe", [pp.multiphysics.Port("q", "heat flux", "W/m2", "out")],
                                 step=lambda dt, inputs: {"q": 100.0})
imperial = pp.multiphysics.Component("wall", [pp.multiphysics.Port("q_in", "heat flux", "BTU/(h ft2)", "in")])
for problem in pp.multiphysics.System([pipe, imperial], [("pipe.q", "wall.q_in")]).problems:
    print(problem)

starved = pp.multiphysics.System([pp.multiphysics.Component(
    "wall", [pp.multiphysics.Port("q_in", "heat flux", "W/m2", "in")],
    step=lambda dt, inputs: {"T": inputs["q_in"]})], [])
print(starved.problems, starved.traces["unused_outputs"])
```

**What to expect.** The unit mismatch is named rather than averaged away:
`connection pipe.q -> wall.q_in: 'q' is in 'W/m2', 'q_in' is in 'BTU/(h ft2)'`. The second system has an input
nothing feeds — `['wall.q_in is an input with nothing feeding it']` — and no output, so `unused_outputs` is `[]`.
An unwired port is a report entry, not a silent zero and not a run that starts.

## Where it lives

- `pinneapple_simulation/multiphysics/components.py` — `Port` (quantity, unit, direction, `matches()`),
  `Component` (ports, step, rate, evidence), `System` (`check`, `order`, `run`, `evidence`, `validated`,
  `conservation`), `PortMismatch`.
- `pinneapple_simulation/multiphysics/transfer.py` — the conservative overlap transfer `conservation()` wraps.
- `pinneapple_systems/cosimulation/` — the graph and engine for the cases that need a co-simulation loop.
- `pinneapple/multiphysics.py` — the `pp.multiphysics` namespace.
- Tests: `tests/test_multiphysics_components.py` (15).
