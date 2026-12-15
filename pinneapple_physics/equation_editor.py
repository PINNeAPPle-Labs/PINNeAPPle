"""Versioned algebraic edits. No arbitrary string evaluation."""
import ast

from .equation_tools import _definition, _parse, compile_residual, symbolic_residual


def substitute(entity, *, version, symbol, expression, variables=None, parameters=None):
    d,names=_definition(entity)
    if symbol not in names:
        raise ValueError("Unknown symbol")
    d["variables"].update(variables or {})
    d["parameters"].update(parameters or {})
    if set(d["variables"]) & set(d["parameters"]):
        raise ValueError("Overlapping symbol roles")
    names=set(d["variables"])|set(d["parameters"])
    replacement=_parse(expression,names)
    class Replace(ast.NodeTransformer):
        def visit_Name(self,node):
            return replacement if node.id==symbol else node
    for side in ("lhs","rhs"):
        d[side]=ast.unparse(Replace().visit(_parse(d[side],names)))
    revised=entity.revise(version=version,definition=d)
    compile_residual(revised)
    return revised

def remove_term(entity, *, version, index, side="rhs"):
    d,names=_definition(entity)
    if side not in ("lhs","rhs"):
        raise ValueError("Invalid side")
    tree=_parse(d[side],names)
    terms=[]
    def flatten(node,sign=1):
        if isinstance(node,ast.BinOp) and isinstance(node.op,(ast.Add,ast.Sub)):
            flatten(node.left,sign)
            flatten(node.right,sign if isinstance(node.op,ast.Add) else -sign)
        else:
            terms.append((sign,ast.unparse(node)))
    flatten(tree)
    if len(terms)<2 or not 0<=index<len(terms):
        raise ValueError("Cannot remove term")
    terms.pop(index)
    d[side]=" + ".join(("(-1)*" if s<0 else "")+"("+t+")" for s,t in terms)
    revised=entity.revise(version=version,definition=d)
    compile_residual(revised)
    return revised

def simplify(entity):
    import sympy as sp
    return sp.simplify(symbolic_residual(entity))

def differentiate(entity,symbol):
    import sympy as sp
    _,names=_definition(entity)
    if symbol not in names:
        raise ValueError("Unknown symbol")
    return sp.diff(symbolic_residual(entity),sp.Symbol(symbol))
