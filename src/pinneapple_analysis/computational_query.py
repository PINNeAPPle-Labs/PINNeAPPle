"""Local structured answers for a small Portuguese/English query grammar."""
import ast
import re
import unicodedata

import numpy as np
import sympy as sp

from .colliding_waves import polarization

_X = sp.Symbol("x", real=True)


def _expression(source, *, trig=False):
    """Build from a restricted AST. User strings never reach a symbolic parser."""
    tree = ast.parse(source.strip().replace("^", "**"), mode="eval")
    if sum(1 for _ in ast.walk(tree)) > 48:
        raise ValueError("expression too long")

    def visit(node, allow_power=True):
        if isinstance(node, ast.Constant) and type(node.value) is int and abs(node.value) <= 1000000:
            return sp.Integer(node.value)
        if isinstance(node, ast.Name) and node.id == "x":
            return _X
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -visit(node.operand, allow_power)
        if isinstance(node, ast.Call) and trig and isinstance(node.func, ast.Name):
            if node.func.id in ("sin", "sen", "cos") and len(node.args) == 1 and not node.keywords:
                fn = sp.cos if node.func.id == "cos" else sp.sin
                return fn(visit(node.args[0], allow_power))
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Pow):
                if (allow_power and isinstance(node.right, ast.Constant)
                        and type(node.right.value) is int and 0 <= node.right.value <= 8):
                    return visit(node.left, False) ** node.right.value
                raise ValueError("use simple integer powers 0..8")
            a, b = visit(node.left, allow_power), visit(node.right, allow_power)
            if isinstance(node.op, ast.Add):
                return a+b
            if isinstance(node.op, ast.Sub):
                return a-b
            if isinstance(node.op, ast.Mult):
                return a*b
            if isinstance(node.op, ast.Div) and b.is_Rational and b != 0:
                return a/b
        raise ValueError("use x, integers, + - * / ^ and numeric denominators")

    return visit(tree.body)


def ask(query: str, *, csv_text: str | None = None) -> dict:
    """Try 'resolva x^2=4', 'derive sin(x)', 'integrate x^2' or 'khan-penrose 0.2 0.3'."""
    if not isinstance(query, str) or not 0 < len(query) <= 160:
        raise ValueError("expected a short query")
    from .ask_science import science_query

    if csv_text is not None:
        if query.strip().lower() != "sindy csv":
            raise ValueError("CSV requires sindy csv")
        from .ask_learning import discover_csv

        return Answer(query=query, **discover_csv(csv_text))
    science = science_query(query)
    if science is not None:
        return Answer(query=query, **science)
    q = unicodedata.normalize("NFKD", query.lower())
    q = " ".join("".join(c for c in q if not unicodedata.combining(c)).strip(" ?").split())
    if q.startswith(("edo ", "ode ")):
        return _trajectory(query, q)
    if q.startswith(("pinn ", "sindy ", "difusividade ", "diffusivity ")):
        from .ask_learning import learning_query

        return Answer(query=query, **learning_query(q))
    if q.startswith(("lorenz ", "rossler ", "bifurcacao ", "logistic ")):
        from .ask_chaos import chaos_query

        return Answer(query=query, **chaos_query(q))
    if q.startswith(("sistema ", "system ", "calor ", "heat ", "rabi ", "onda ", "wave 1d ", "wave 2d ", "schrodinger ", "burgers ")):
        from .ask_dynamics import dynamics_query

        result = dynamics_query(q)
        if result is None:
            raise ValueError("invalid dynamics query")
        return Answer(query=query, **result)
    physics = _physics(query, q)
    if physics is not None:
        return physics
    match = re.fullmatch(r"(?:khan-penrose|colisao de ondas|wave collision) (\d*\.?\d+) (\d*\.?\d+)", q)
    if match:
        u, v = map(float, match.groups())
        value = float(polarization(u, v))
        grid = np.linspace(0, 1, 101)
        return Answer(query=query, method="Khan-Penrose", result=value,
                    plot=dict(x=grid.tolist(), y=polarization(grid*u, grid*v).tolist(),
                              label="V(su, sv), 0 ≤ s ≤ 1"),
                    quantity="V = log(g_xx/D)", units="1", inputs=dict(u=u, v=v),
                    steps=[f"D = 1-u²-v² = {1-u*u-v*v}", "V = 2 log((√(1-u²)+v)(√(1-v²)+u)/D)"],
                    domain="u,v >= 0; u²+v² < 1", reference="doi:10.1088/2399-6528/aaaa7f")
    op, _, source = q.partition(" ")
    source = source.removeprefix("de ").removeprefix("of ")
    try:
        if op in ("solve", "resolva", "resolver"):
            left, right = source.split("=")
            f = sp.expand(_expression(left)-_expression(right))
            poly = sp.Poly(f, _X)
            if poly.degree() > 4:
                raise ValueError("maximum equation degree is four")
            ans = sp.S.Reals if poly.is_zero else sp.FiniteSet(*poly.real_roots())
            steps = [f"{f} = 0", f"{sp.factor(f)} = 0", f"x ∈ {ans}"]
        elif op in ("derivada", "derive", "differentiate", "derivative"):
            f = _expression(source, trig=True)
            ans = f.diff(_X)
            steps = [f"d/dx ({f})", str(ans)]
        elif op in ("integral", "integre", "integrate"):
            f = sp.expand(_expression(source))
            ans = sp.Poly(f, _X).integrate().as_expr() + sp.Symbol("C")
            steps = [f"∫ ({f}) dx", str(ans), f"d/dx = {ans.diff(_X)}"]
        else:
            raise ValueError("try: resolva x^2=4 | derive sin(x) | integral x^2 | khan-penrose 0.2 0.3")
    except SyntaxError as exc:
        raise ValueError("invalid expression") from exc
    grid = np.linspace(-3, 3, 101)
    with np.errstate(all="ignore"):
        samples = np.broadcast_to(sp.lambdify(_X, f, "numpy")(grid), grid.shape).astype(float)
    plot = {}
    if np.isfinite(samples).all():
        plot["plot"] = dict(x=grid.tolist(), y=samples.tolist(), label=f"f(x) = {f}, −3 ≤ x ≤ 3")
    return Answer(query=query, method=op, expression=str(f), result=str(ans), **plot,
                latex=sp.latex(ans), steps=steps, domain="x ∈ ℝ")


class Answer(dict):
    """JSON-compatible result with an inline notebook view."""

    def _repr_html_(self):
        from html import escape

        title = escape(self["query"])
        steps = "".join(f"<li>{escape(step)}</li>" for step in self["steps"])
        chart = ""
        if "plot" in self:
            plot = self["plot"]
            series = [plot["y"]] + ([plot["second"]] if "second" in plot else [])
            lo, hi = min(map(min, series)), max(map(max, series))
            lines = ""
            for y, color in zip(series, ("#08776c", "#db6b22")):
                points = " ".join(f"{400*i/(len(y)-1)},{120-110*(v-lo)/(hi-lo or 1)}"
                                  for i, v in enumerate(y))
                lines += f'<polyline points="{points}" stroke="{color}" stroke-width="2" fill="none"/>'
            chart = (
                f'<figure><figcaption>{escape(plot["label"])} · [{lo:.4g}, {hi:.4g}]</figcaption>'
                f'<svg viewBox="0 0 400 130" width="100%" role="img" aria-label="{escape(plot["label"])}">'
                f'{lines}</svg></figure>'
            )
        return (
            '<section style="max-width:640px;padding:16px;border:1px solid #7896aa;border-radius:12px">'
            f'<strong>PINNeAPPle · {title}</strong><h2>{escape(str(self["result"]))} {escape(self.get("units", ""))}</h2>'
            f'<small>{escape(self["domain"])}</small>{chart}<ol>{steps}</ol>'
            f'<small>{escape(self.get("reference", ""))}</small></section>'
        )


def _physics(query, q):
    if q in ("compare ondas", "compare waves", "compare khan-penrose"):
        from .colliding_waves import compare_polarization

        study = compare_polarization()
        fd, net = study["metrics"]
        return Answer(query=query, method="Khan–Penrose · max |ΔV|",
                      result=f"FD {fd['max_abs']:.4g} · PINN {net['max_abs']:.4g}",
                      domain="0 ≤ u,v ≤ 0.5 · 63 × 63 · V = log(g_xx/D)",
                      inputs=dict(seed=42, cells=64, training_cells=16, width=64),
                      metrics=study["metrics"],
                      steps=[f"{m['method']} · RMSE = {m['rmse']:.5g}" for m in study["metrics"]],
                      plot=dict(x=study["axis"], y=fd["diagonal"], second=net["diagonal"],
                                label="|ΔV| · u = v · FD (verde) / PINN (laranja)"),
                      reference="doi:10.1088/2399-6528/aaaa7f")
    number = r"(\d+(?:[.,]\d+)?)"
    pendulum = re.fullmatch(
        r"(?:periodo (?:de um |do )?)?(?:pendulo|pendulum) (?:de )?" + number
        + r"\s*(cm|m) (?:a |at )?" + number + r"\s*(?:graus|deg|degrees|°)", q)
    if pendulum:
        from scipy.special import ellipk, ellipj

        length, unit, angle = pendulum.groups()
        length = float(length.replace(",", ".")) / (100 if unit == "cm" else 1)
        angle = float(angle.replace(",", "."))
        if not 0 < length <= 1e6 or not 0 < angle <= 179.99:
            raise ValueError("0 < L ≤ 10⁶ m; 0 < θ ≤ 179.99°")
        k = np.sin(np.deg2rad(angle)/2)
        omega = np.sqrt(9.80665 / length)
        quarter = ellipk(k*k)
        period = float(4*quarter/omega)
        grid = np.linspace(0, 2*period, 101)
        sn = ellipj(quarter - omega*grid, k*k)[0]
        angles = np.rad2deg(2*np.arcsin(np.clip(k*sn, -1, 1)))
        return Answer(query=query, method="Elliptic integral", result=period, units="s",
                      inputs=dict(length_m=length, amplitude_deg=angle, gravity=9.80665),
                      steps=[f"k = sin(θ₀/2) = {k:.7g}", "T = 4 √(L/g) K(k²)",
                             f"T (θ₀ → 0) = {2*np.pi/omega:.7g} s"],
                      domain="Ideal · g = 9.80665 m/s² · θ′(0) = 0",
                      plot=dict(x=grid.tolist(), y=angles.tolist(), label="θ (°) × t (s)"))
    light = re.fullmatch(r"(?:luz radial|radial light) " + number + r"\s*m (?:ate|to) " + number + r"\s*m", q)
    if light:
        from .relativity import geodesic, schwarzschild

        start, end = (float(z.replace(",", ".")) for z in light.groups())
        if not 2.01 <= start < end <= 1000:
            raise ValueError("2.01 ≤ r₀/M < r₁/M ≤ 1000")
        coords = sp.symbols("t r theta phi", real=True)
        grid = np.linspace(0, end-start, 101)
        points, _, norms = geodesic(schwarzschild(coords, 1), coords, [0, start, np.pi/2, 0],
                                    [1/(1-2/start), 1, 0, 0], grid, kind="null",
                                    domain=lambda p: p[1] > 2)
        exact = grid + 2*np.log1p(grid/(start-2))
        error = float(np.max(abs(points[:, 0] - exact)))
        return Answer(query=query, method="Schwarzschild · DOP853", result=float(points[-1, 0]),
                      units="GM/c³", inputs=dict(r0_over_M=start, r1_over_M=end),
                      domain="r > 2M · M = GM/c² · Schwarzschild t",
                      steps=["dt/dr = 1/(1−2M/r)", "Δt/M = Δr/M + 2 ln((r₁−2M)/(r₀−2M))",
                             f"max |δt/M| = {error:.3g}", f"max |g(v,v)| = {max(abs(norms)):.3g}"],
                      max_abs_error=error,
                      plot=dict(x=points[:, 1].tolist(), y=points[:, 0].tolist(), label="t/M × r/M"))
    return None


def _trajectory(query, q):
    """Solve a scalar autonomous polynomial initial value problem."""
    from scipy.integrate import solve_ivp

    number = r"([+-]?(?:\d+(?:\.\d*)?|\.\d+))"
    match = re.fullmatch(r"(?:edo|ode)\s+dx/dt\s*=\s*([^;]+);\s*x\(0\)\s*=\s*"
                         + number + r";\s*t\s*=\s*" + number, q)
    if not match:
        raise ValueError("EDO dx/dt=x*(1-x); x(0)=0.1; t=10")
    try:
        poly = sp.Poly(_expression(match[1]), _X)
    except SyntaxError as exc:
        raise ValueError("invalid polynomial") from exc
    initial, end = map(float, match.groups()[1:])
    if (poly.degree() > 4 or abs(initial) >= 1e4 or not 1e-6 <= end <= 100
            or any(abs(c) > 1e3 for c in poly.all_coeffs())):
        raise ValueError("outside scalar ODE limits")
    coefficients = list(map(float, poly.all_coeffs()))
    evaluations = 0

    def rhs(t, state):
        nonlocal evaluations
        evaluations += 1
        if evaluations > 20000 or not np.isfinite(state[0]) or abs(state[0]) > 1e8:
            raise ValueError("integration limits exceeded")
        result = 0.0
        for c in coefficients:
            result = result*state[0] + c
        return [result]

    grid = np.linspace(0, end, 101)
    sol = solve_ivp(rhs, (0, end), [initial], method="DOP853", t_eval=grid, rtol=1e-9, atol=1e-11)
    if not sol.success or not np.isfinite(sol.y).all():
        raise ValueError("integration failed")
    return Answer(query=query, method="DOP853", domain=f"0 ≤ t ≤ {end:g}",
                  result=float(sol.y[0, -1]), quantity=f"x({end:g})",
                  inputs=dict(rhs=str(poly.as_expr()), x0=initial, end=end),
                  steps=[f"dx/dt = {poly.as_expr()}", f"x(0) = {initial:g}",
                         f"rtol = 10⁻⁹ · atol = 10⁻¹¹ · nfev = {sol.nfev}",
                         f"x({end:g}) = {sol.y[0,-1]:.10g}"],
                  plot=dict(x=grid.tolist(), y=sol.y[0].tolist(), label="x(t)"))
