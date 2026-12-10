# Two analyses end to end: friction factor to pressure drop

The Darcy friction factor of a pipe at Reynolds 45 000 and relative roughness 4.5e-4, wired by name into the Darcy-Weisbach pressure drop over 120 m of 52.5 mm pipe carrying water at 2 m/s. Two analyses of the registry: the f the first one returns travels to the f the second one takes, and each node carries the sentence the analysis wrote for its own answer.

Flow: `pinneapple_flow/flows/analysis_chain.json` (as the example flow `analyses/analysis_chain`). Run it with `python -m pinneapple_flow example-flows run analyses/analysis_chain [--quick]`; regenerate this folder with `python -m pinneapple_flow example-flows gallery analyses --entries analysis_chain`.

Quick configuration (parameter overrides per node): `{}`.

Every number below was measured by a run of the flow on the commit and date stated; none is typed in.

## quick

done in 1.6 s (commit d55cf500f, 2026-12-10).

| metric | value | how |
|---|---|---|
| `friction.f` | 0.0228305 | friction factor |
| `friction.Re` | 45000 | Reynolds number |
| `friction.rel_rough` | 0.00045 | relative roughness ε/D |
| `drop.dp` | 104159 | pressure drop [Pa] |
| `drop.f` | 0.0228305 | friction factor |
| `drop.L` | 120 | length [m] |
| `drop.D` | 0.0525 | internal diameter [m] |
| `drop.rho` | 998 | density [kg/m³] |
| `drop.U` | 2 | mean velocity [m/s] |
| `report.decisions` | 0 |  |
| `report.decisions_without_reference` | 0 |  |
| `report.items` | 2 |  |

## full

done in 0.1 s (commit d55cf500f, 2026-12-10).

| metric | value | how |
|---|---|---|
| `friction.f` | 0.0228305 | friction factor |
| `friction.Re` | 45000 | Reynolds number |
| `friction.rel_rough` | 0.00045 | relative roughness ε/D |
| `drop.dp` | 104159 | pressure drop [Pa] |
| `drop.f` | 0.0228305 | friction factor |
| `drop.L` | 120 | length [m] |
| `drop.D` | 0.0525 | internal diameter [m] |
| `drop.rho` | 998 | density [kg/m³] |
| `drop.U` | 2 | mean velocity [m/s] |
| `report.decisions` | 0 |  |
| `report.decisions_without_reference` | 0 |  |
| `report.items` | 2 |  |
