"""Bounded structured queries for measurements and small integer matrices."""
import json
import math
import re

import sympy as sp


def _conversion(text):
    match = re.fullmatch(
        r"(?i:converta|converter|convert)\s+([+-]?(?:\d+[.,]?\d*|[.,]\d+)(?:[eE][+-]?\d{1,3})?)"
        r"\s+([^\s]{1,32})\s+(?i:para|em|to)\s+([^\s]{1,32})", text)
    if not match:
        return None
    from pinneapple_data.physical_units import convert, dim_str, parse_unit

    number, src, dst = match.groups()
    value = float(number.replace(",", "."))
    if not math.isfinite(value) or re.search(r"\d{3}", src + " " + dst):
        raise ValueError("invalid magnitude or unit exponent")
    unit = parse_unit(src)
    si = unit.to_si(value)
    result = float(convert(value, src, dst))
    if not math.isfinite(result) or not math.isfinite(si):
        raise ValueError("conversion overflow")
    dimension = dim_str(unit.dim)
    return dict(method="SI", result=result, units=dst, domain=dimension,
                inputs=dict(value=value, source=src, target=dst),
                steps=[f"{value:g} {src}", f"{si:.12g} {dimension}", f"{result:.12g} {dst}"])


_CONSTANTS = {
    "c": "speed of light in vacuum", "G": "Newtonian constant of gravitation",
    "h": "Planck constant", "hbar": "reduced Planck constant",
    "k_B": "Boltzmann constant", "N_A": "Avogadro constant",
    "e": "elementary charge", "m_e": "electron mass", "m_p": "proton mass",
    "alpha": "fine-structure constant", "epsilon_0": "vacuum electric permittivity",
    "mu_0": "vacuum mag. permeability",
}


def _constant(symbol):
    import scipy
    from scipy.constants import physical_constants

    if symbol not in _CONSTANTS:
        raise ValueError("symbols: " + ", ".join(_CONSTANTS))
    name = _CONSTANTS[symbol]
    value, unit, uncertainty = physical_constants[name]
    return dict(method=name, result=value, units=unit or "1", domain="SI",
                uncertainty=uncertainty, inputs=dict(symbol=symbol),
                reference=f"SciPy {scipy.__version__} · scipy.constants.physical_constants",
                steps=[f"{symbol} = {value} {unit}", f"u({symbol}) = {uncertainty} {unit}"])


def _matrix(operation, source):
    data = json.loads(source)
    if (not isinstance(data, list) or not 1 <= len(data) <= 4
            or any(not isinstance(row, list) or len(row) != len(data)
                   or any(type(n) is not int or abs(n) > 10000 for n in row) for row in data)):
        raise ValueError("expected a square integer matrix of order 1..4")
    a = sp.Matrix(data)
    det = a.det()
    answer = dict(method=operation, inputs=dict(matrix=data), domain=f"ℤ · {a.rows} × {a.cols}",
                  steps=[f"A = {data}", f"det(A) = {det}"])
    if operation in ("det", "determinante", "determinant"):
        answer.update(result=int(det), latex=sp.latex(det))
    elif operation in ("inversa", "inverse"):
        if not det:
            raise ValueError("singular matrix")
        inv = a.inv()
        answer.update(result=str(inv.tolist()), latex=sp.latex(inv))
        answer["steps"].append(f"A A⁻¹ = {(a*inv).tolist()}")
    else:
        poly = a.charpoly()
        roots = poly.all_roots()
        answer.update(result=str(roots), latex=sp.latex(roots),
                      eigenvalues=[str(v) for v in roots])
        answer["steps"].extend([f"det(λI−A) = {poly.as_expr()}", f"λ = {roots}"])
    return answer


def science_query(text):
    """Keep the original case of SI prefixes and physical symbols."""
    text = text.strip().rstrip("?").strip()
    if len(text.split()) == 2 and text.split()[0].lower() in ("constante", "constant"):
        return _constant(text.split()[1])
    matrix = re.fullmatch(r"(det|determinante|determinant|autovalores|eigenvalues|inverse|inversa)"
                          r"\s+(.+)", text, re.I)
    if matrix:
        return _matrix(matrix[1].lower(), matrix[2])
    return _conversion(text)
