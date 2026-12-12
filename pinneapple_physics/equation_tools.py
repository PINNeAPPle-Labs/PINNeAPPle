"""Restricted scalar algebra. Derivative values are explicit inputs, not inferred."""
import ast
import operator
import math

_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Div: operator.truediv, ast.Pow: operator.pow}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}

def _parse(expression, names):
    tree = ast.parse(expression, mode="eval").body
    def check(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            if not math.isfinite(node.value):
                raise ValueError("Nonfinite constant")
        elif isinstance(node, ast.Name) and node.id in names:
            pass
        elif isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            check(node.left)
            check(node.right)
        elif isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            check(node.operand)
        else:
            raise ValueError("Unsupported expression or undeclared symbol: " + ast.dump(node))
    check(tree)
    return tree

def _definition(entity):
    if entity.kind != "equation":
        raise TypeError("Expected equation")
    d = entity.describe()["definition"]
    names = set(d["variables"]) | set(d["parameters"])
    return d, names

def compile_residual(entity):
    d, names = _definition(entity)
    lhs, rhs = (_parse(d[k], names) for k in ("lhs", "rhs"))
    def evaluate(node, values):
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            return values[node.id]
        if isinstance(node, ast.UnaryOp):
            return _UNARY[type(node.op)](evaluate(node.operand, values))
        return _BINARY[type(node.op)](evaluate(node.left, values), evaluate(node.right, values))
    def residual(**values):
        return evaluate(lhs, values) - evaluate(rhs, values)
    return residual

def add_term(entity, *, version, term, side="rhs", variables=None, parameters=None):
    d, _ = _definition(entity)
    if side not in ("lhs", "rhs"):
        raise ValueError("Invalid equation side")
    d["variables"].update(variables or {})
    d["parameters"].update(parameters or {})
    if set(d["variables"]) & set(d["parameters"]):
        raise ValueError("Variable and parameter names overlap")
    d[side] = "(" + d[side] + ") + (" + term + ")"
    revised = entity.revise(version=version, definition=d)
    compile_residual(revised)
    return revised

def symbolic_residual(entity):
    """Translate validated AST to SymPy without parsing executable strings."""
    import sympy as sp
    d, names = _definition(entity)
    symbols = {name: sp.Symbol(name) for name in names}
    def convert(node):
        if isinstance(node, ast.Constant):
            return sp.sympify(node.value)
        if isinstance(node, ast.Name):
            return symbols[node.id]
        if isinstance(node, ast.UnaryOp):
            return _UNARY[type(node.op)](convert(node.operand))
        return _BINARY[type(node.op)](convert(node.left), convert(node.right))
    return convert(_parse(d["lhs"], names)) - convert(_parse(d["rhs"], names))
