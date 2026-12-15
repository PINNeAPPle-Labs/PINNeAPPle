"""Dimension checking for restricted scalar expressions; values must use consistent units."""
import ast

from .equation_tools import _definition, _parse


def check_dimensions(entity):
    from pinneapple_data.physical_units import DIMLESS, parse_unit
    d, names = _definition(entity)
    units = {}
    for name, spec in {**d["variables"], **d["parameters"]}.items():
        unit = parse_unit(spec if isinstance(spec, str) else spec["unit"])
        if unit.offset or unit.gauge:
            raise ValueError("Convert affine/gauge units to absolute SI first")
        units[name] = unit.dim
    def dim(n):
        if isinstance(n, ast.Name):
            return units[n.id]
        if isinstance(n, ast.Constant):
            return DIMLESS
        if isinstance(n, ast.UnaryOp):
            return dim(n.operand)
        a, b = dim(n.left), dim(n.right)
        if isinstance(n.op, (ast.Add, ast.Sub)):
            if a != b:
                raise ValueError("Incompatible dimensions in sum")
            return a
        if isinstance(n.op, ast.Mult):
            return tuple(x+y for x,y in zip(a,b, strict=False))
        if isinstance(n.op, ast.Div):
            return tuple(x-y for x,y in zip(a,b, strict=False))
        if isinstance(n.op, ast.Pow):
            if b != DIMLESS:
                raise ValueError("Exponent must be dimensionless")
            if a == DIMLESS:
                return DIMLESS
            if not isinstance(n.right, ast.Constant) or type(n.right.value) is not int:
                raise ValueError("Dimensional powers require literal integer exponents")
            return tuple(x*n.right.value for x in a)
        raise ValueError("Unsupported operator")
    lhs, rhs = (dim(_parse(d[k], names)) for k in ("lhs", "rhs"))
    if lhs != rhs:
        raise ValueError("Equation sides have incompatible dimensions")
    return lhs
