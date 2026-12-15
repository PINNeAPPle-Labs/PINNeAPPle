# 42 — Engineering component library

A component is one bundle — geometry, parameters, equations, typed ports, compatible solvers, its solve and its own
check — so it can be validated before it is placed in anything, and then compose in a multiphysics `System` through the
ports it declares. `pinneapple_systems.process_components.catalog`, exposed on `pp.components`.

## Template

```python
import pinneapple as pp
from pinneapple_systems.process_components.catalog import (
    CATALOG, EngineeringComponent, Geometry, get, list_components,
)

print(list_components())
pipe = get("pipe")
described = pipe.describe()
print(described["geometry"]["dimensions"])
print(described["equations"], described["solvers"])
print([(port["name"], port["unit"], port["direction"]) for port in described["ports"]])

evidence = pipe.evidence()                            # the component alone: no system is built to obtain this
print(evidence.ok, {name: round(float(value), 6) for name, value in evidence.checks.items()})
print({name: round(float(value), 4) for name, value in pipe.run(m_dot=1.0).items()})

try:
    EngineeringComponent(name="blank", kind="pipe", geometry=Geometry("cylinder", {"diameter": 0.1}),
                         equations=("Darcy-Weisbach",), ports=pipe.ports, solvers=(), solve=pipe.solve)
except ValueError as exc:
    print("refused:", exc)
```

**What to expect.** `['pipe', 'heat_exchanger', 'control_valve']` — three entries, a demonstration of the bundle rather
than the whole process library wrapped. The pipe declares `{'length': 60.0, 'diameter': 0.1, 'roughness': 4.5e-05}`,
its equations (`Darcy-Weisbach`, `Colebrook-White`, `continuity`), its solvers, and ports carrying quantity *and* unit:
`[('m_dot', 'kg/s', 'in'), ('pressure_drop', 'Pa', 'out'), ('velocity', 'm/s', 'out')]`.

`evidence()` prints `True {'laminar_f': 0.064, 'turbulent_vs_swamee_jain': 0.003733, 'darcy_weisbach_vs_hand': 0.0}` —
the friction factor against the laminar closed form 64/Re exactly, against Swamee-Jain within the 0.37 % that
approximation claims, and the pressure drop against the Darcy-Weisbach arithmetic on its own outputs. The checks are
independent references, not the component repeated; the exchanger is checked on its energy balance at three operating
points and the valve against the IEC 60534 sizing worked out by hand. `run(m_dot=1.0)` returns
`{'velocity': 0.1276, 'reynolds': 12706.98, 'friction_factor': 0.0298, 'pressure_drop': 145.0865}`.

The refusal is the reason the bundle is worth building: a part that declares no solver is refused at construction
rather than failing later — `refused: blank: no compatible solver is declared, so nothing can run it`. The same
refusal covers no equations, no input or output port, a duplicated port and a zero dimension.

## Where it lives

- `pinneapple_systems/process_components/catalog.py` — `Geometry`, `EngineeringComponent` (`describe`, `run`,
  `step`, `port`, `evidence`), `ComponentEvidence`, `CATALOG`, `get`, `list_components`.
- `pinneapple_simulation/multiphysics/components.py` — `Port`, `System`, the protocol a catalogue entry implements.
- `pinneapple_systems/process_components/` — the solvers each entry wraps (`PipeSpec`, `HeatExchangerSpec`, the IEC
  60534 valve), and `experimental_validation` for comparing against measurements.
- `pinneapple/components.py` — the namespace.
- Tests: `tests/test_component_catalog.py` (9), `tests/test_process_components.py`,
  `tests/test_multiphysics_components.py`.
