# 34 — Engineering knowledge engine

Two namespaces over the reference knowledge a model needs before it needs a solver: `pp.materials`
(`pinneapple_data.materials`) hands out a property with its unit, the handbook it was read from and the range over
which that handbook states it, and refuses a property nobody sourced instead of returning a plausible float;
`pp.equations` (`pinneapple_physics.symbolic_pde`) turns an equation written as SymPy into a residual a network can be
trained against. Reach for this when a number is about to enter a model and you need to be able to say where the
number came from.

## Template

```python
import sympy as sp
import torch

import pinneapple as pp

steel = pp.materials.get("304")                         # the alias resolves to AISI 304
k = steel["k"]
print(k.value, k.unit, "|", k.source, "|", k.validity, k.condition)
try:
    steel["yield_strength"]
except pp.materials.UnsourcedProperty as exc:
    print("refused:", exc)
print(pp.materials.list_materials())

x, y = sp.symbols("x y")
u = sp.Function("u")
laplace = k.value * (u(x, y).diff(x, 2) + u(x, y).diff(y, 2))    # conductivity times the Laplacian
pde = pp.equations.pde_from_sympy(laplace, [x, y], [u])
model = torch.nn.Sequential(torch.nn.Linear(2, 8), torch.nn.Tanh(), torch.nn.Linear(8, 1))
residual = pde.to_residual_fn(model)(torch.rand(16, 2, requires_grad=True))
print("residual:", tuple(residual.shape))
print(pde.expr)
```

**What to expect.** `16.2 W/(m K) | ASM Handbook Vol. 2, stainless steels (nominal, 20 degC) | (20.0, 20.0) degC` —
value, unit, citation and the condition the value holds at, in one object. Then the refusal, which names what the
material does have rather than only what it lacks: `"AISI 304 has no sourced 'yield_strength': it has ['E', 'cp',
'density', 'k', 'nu']"`. `list_materials()` is four rows — `AISI 304`, `Al 6061-T6`, `carbon steel A36`, `water` — on
purpose; it replaces the small tables the closed-form modules each carried (`docs/program/DUPLICATION.md` #4), it is
not a material database. The values are nominal handbook figures at the stated condition, not certified properties: a
design that leans on the last digit needs the mill certificate.

The equation half prints `residual: (16, 1)` and `16.2*Derivative(u(x, y), (x, 2)) + 16.2*Derivative(u(x, y), (y, 2))`
— the material's `k` substituted into the expression, compiled against a torch model at 16 scattered points. The
parsing path (`pp.equations` over `symbolic_pde.text`) is a restricted grammar and not `eval`: an equation that arrives
from a file or a model is untrusted input.

## Where it lives

- `pinneapple_data/materials.py` — `Sourced` (value, unit, source, validity, condition), `MaterialRecord`,
  `LIBRARY`, `get`, `list_materials`, `UnsourcedProperty`.
- `pinneapple_core/ontology.py` — `Material`, `Parameter`, `ConstitutiveLaw`: the ontology that already refused a
  property without a unit.
- `pinneapple_physics/symbolic_pde/compiler.py` — `SymbolicPDE`, `pde_from_sympy`, `to_residual_fn`,
  `auto_residual`; `symbolic_pde/text.py` — `parse_system`, `EquationSyntaxError`.
- `pinneapple/materials.py`, `pinneapple/equations.py` — the facades, resolving lazily.
- Tests: `tests/test_materials_library.py` (8), `tests/test_gradient_backend_consistency.py`,
  `tests/test_flow_equations.py`, `tests/test_namespace_facades.py`.
