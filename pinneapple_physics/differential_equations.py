"""Explicit derivative bindings for versioned scalar ODE/PDE descriptors."""
from .equation_tools import symbolic_residual


def compile_differential(entity, *, coordinates, fields, derivatives,
                         grad_method="autograd", grid=None):
    import sympy as sp

    from .symbolic_pde import SymbolicPDE
    definition = entity.describe()["definition"]
    variables = set(definition["variables"])
    parameters = set(definition["parameters"])
    coordinates, fields = tuple(coordinates), tuple(fields)
    groups = [set(coordinates), set(fields), set(derivatives), parameters]
    if not coordinates or not fields or len(set(coordinates)) != len(coordinates) or len(set(fields)) != len(fields):
        raise ValueError("Unique coordinates and fields required")
    if any(a & b for i,a in enumerate(groups) for b in groups[i+1:]):
        raise ValueError("Symbol roles overlap")
    if variables != set(coordinates) | set(fields) | set(derivatives):
        raise ValueError("Every variable must have an explicit differential role")
    coords = {n: sp.Symbol(n) for n in coordinates}
    funcs = {n: sp.Function(n) for n in fields}
    applied = {n: f(*coords.values()) for n,f in funcs.items()}
    substitutions = {sp.Symbol(n): f for n,f in applied.items()}
    for alias, binding in derivatives.items():
        field, axes = binding
        if field not in applied or not axes or any(a not in coords for a in axes):
            raise ValueError("Invalid derivative binding: " + alias)
        substitutions[sp.Symbol(alias)] = applied[field].diff(*(coords[a] for a in axes))
    expr = symbolic_residual(entity).xreplace(substitutions)
    return SymbolicPDE(expr, coord_syms=list(coords.values()),
                       field_syms=list(funcs.values()),
                       param_syms=[sp.Symbol(n) for n in sorted(parameters)],
                       grad_method=grad_method, grid=grid)
