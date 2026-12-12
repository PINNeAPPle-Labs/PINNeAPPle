# Physics Library (experimental)
Related: #3319, #3320, #3327, #3328, #3331, #3337.

Reuse PhysicalProblem as the problem IR, PDETermSpec and SymbolicPDE as equation representations, catalog.methods as provenance, industrial presets as executable assemblies, and CoSimGraph for composition. Do not duplicate implementations.

```python
from pinneapple_physics.library import inventory, search, load_problem
import pinneapple as pp
print(inventory("equation"))
print(search("heat"))
problem = load_problem("pde:burgers_1d")
result = pp.solve(problem, "analytic")
preset = load_problem("industrial:water_hammer_valve_closure")
result = preset.run(t_close=4.0)
```

Inventory combines existing catalog entries and live registered preset names; aliases are intentionally retained with separate IDs. Status is historical catalog metadata, not new test evidence. Industrial presets retain their native contract.

## Migration
1. Scan all source packages, examples, tests, lab and notebooks for uncatalogued algebraic, ODE, DAE, PDE, integral, stochastic and discrete models; record exact symbols and source paths, aliases and evidence.
2. Add canonical equation descriptors (variables, units, assumptions, residual, parameters, references, applicable boundary conditions) referencing existing code.
3. Add model descriptors linking equations, geometry, conditions and quantities to PhysicalProblem or native component adapters.
4. Build explicit solver capability matrix by equation form, dimension, boundary conditions, dependencies and evidence. Reject unsupported combinations rather than guess.
5. Reuse CoSimGraph, symbolic compiler and process components for typed composition and conservation.
6. Expose stable pp.physics discovery/build API after tests; integrate VeriPhysics and Studio. Keep existing imports compatible.

This initial facade does not compile new equations, implement solver adapters, or establish full repository coverage. Run inventory and reconcile uncatalogued entries before declaring completeness.
