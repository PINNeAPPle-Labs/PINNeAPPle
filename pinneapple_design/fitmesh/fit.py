"""Fit a catalogue template to an uploaded part, and report where the two depart (#551).

Up to here "close to reality" meant close to the *published reference object* of a template. When the client has the
real part — a STEP, an STL or a 3-D scan — the useful question is the other way round: which parameters of the
template reproduce *that* geometry, and how far do they leave it. This module answers it without a solver, on the
triangle surface and the point cloud.

The procedure, in the order the issue asks for it:

1. **align.** Principal axes of both surfaces give the frame without a guess, the three sign ambiguities of an
   eigenvector basis are resolved by the distance each leaves, and ICP closes what the frame cannot (a scan never
   arrives in the model's frame, and its principal axes are perturbed by whatever is missing from it);
2. **minimise** a surface distance over the template parameters inside their validity limits — symmetric Chamfer by
   default, one-sided Hausdorff on request — with bounded Nelder-Mead (or L-BFGS-B) from several starts around the
   reference values, because the distance is not convex in the parameters;
3. **report** per fit: the fitted parameters, RMS and maximum surface deviation in metres and against the smallest
   feature, the volume and bounding-box differences, the regions that diverge, and a verdict whose tolerance is the
   chord tolerance of the study purpose (``cad.TESSELLATION``) — the resolution the surface was measured at.

Nothing but the template mesh needs OpenCascade: a caller with its own mesh builder passes ``sampler=`` and the fit
runs on numpy and SciPy alone. Without one, the template is built with CadQuery and tessellated at the chord
tolerance of the purpose, so a fit is never sharper than the tessellation it is measured on.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .cad import TESSELLATION, _row
from .catalog import TEMPLATES, Template

# a fit is judged against the chord tolerance of the purpose: the RMS must be inside it, the maximum (the one-sided
# Hausdorff, which a single corner decides) is allowed five times as much, and anything up to three times the limit is
# a warning rather than a refusal — a template is a starting point, not the part
MAX_DEVIATION_SCALE = 5.0
WARN_FACTOR = 3.0
CAD_SUFFIXES = (".step", ".stp")


@dataclass
class FitResult:
    """One template fitted to one part: the parameters found, how far the surface is, and where it diverges.

    ``checks`` are rows in the shape the CAD stage uses (``check``/``status``/``value``/``limit``/``note``), so a fit
    prints next to the variants without a second renderer; ``verdict`` is the worst of them. ``rms`` and
    ``max_deviation`` are in metres, and their ratio to ``min_feature`` is what the checks judge, because a hundredth
    of a millimetre means nothing until it is put against the smallest feature of the body.
    """
    template: str
    params: dict[str, float]
    start: dict[str, float]
    purpose: str
    rms: float
    max_deviation: float
    min_feature: float
    checks: list[dict[str, Any]] = field(default_factory=list)
    alignment: dict[str, Any] = field(default_factory=dict)
    volume: dict[str, Any] = field(default_factory=dict)
    bbox: dict[str, Any] = field(default_factory=dict)
    diverging: list[dict[str, Any]] = field(default_factory=list)
    histogram: dict[str, Any] = field(default_factory=dict)
    evaluations: int = 0
    metric: str = "chamfer"
    note: str = ""

    @property
    def verdict(self) -> str:
        st = {c["status"] for c in self.checks}
        return "fail" if "fail" in st else "warn" if "warn" in st else "pass"

    @property
    def rms_relative(self) -> float:
        """The RMS deviation as a fraction of the smallest feature: the number that ranks two fits."""
        return self.rms / self.min_feature if self.min_feature else float("nan")

    def as_dict(self) -> dict[str, Any]:
        return {"template": self.template, "verdict": self.verdict, "purpose": self.purpose, "metric": self.metric,
                "params": dict(self.params), "start": dict(self.start), "rms_m": self.rms,
                "max_deviation_m": self.max_deviation, "rms_relative": self.rms_relative,
                "checks": self.checks, "alignment": self.alignment, "volume": self.volume, "bbox": self.bbox,
                "diverging": self.diverging, "histogram": self.histogram, "evaluations": self.evaluations,
                "note": self.note}


# ----------------------------------------------------------------------------------------------- the two surfaces
def load_part(part: Any) -> tuple[np.ndarray, np.ndarray | None]:
    """The uploaded geometry as ``(points, faces)``: a file, a ``(vertices, faces)`` pair, a mesh or a scan cloud.

    Faces come back as ``None`` for a scan: the distances only need points, and the volume and the bounding box of the
    part are then reported as not measurable instead of as a number measured on a shell that is not closed."""
    from pinneapple_design.geometry.morph import as_surface

    if isinstance(part, (str, Path)):
        path = Path(part)
        if path.suffix.lower() in CAD_SUFFIXES:
            return _load_step(path)
    try:
        return as_surface(part)
    except TypeError:                                   # not a mesh: a scan, if it is a cloud of 3-D points
        P = np.asarray(part, dtype=np.float64)
        if P.ndim != 2 or P.shape[1] != 3 or len(P) < 4:
            raise ValueError("load_part: expected a geometry file, a (vertices, faces) pair, a mesh or an "
                             f"(n, 3) point cloud, got {type(part).__name__}") from None
        return P, None


def _load_step(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """A STEP part through CadQuery, tessellated at a thousandth of its size (the reader has no other way in)."""
    import cadquery as cq

    shape = cq.importers.importStep(str(path)).val()
    bb = shape.BoundingBox()
    return _tessellate(shape, 1e-3 * math.sqrt(bb.xlen ** 2 + bb.ylen ** 2 + bb.zlen ** 2))


def _tessellate(shape: Any, tol: float) -> tuple[np.ndarray, np.ndarray]:
    """``(vertices, faces)`` of an OCC shape at a chord tolerance — no STL file in between, so no trimesh either."""
    verts, tris = shape.tessellate(tol, 0.1)
    V = np.array([[p.x, p.y, p.z] for p in verts], dtype=np.float64)
    return V, np.asarray(tris, dtype=np.int64)


def template_mesh(template: Template, params: dict[str, float], *, purpose: str = "design",
                  sampler: Callable[[dict[str, float]], Any] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The template at ``params`` as a triangle surface, from ``sampler`` or from the CAD build.

    ``sampler`` is ``callable(complete_params) -> surface`` — anything :func:`load_part` reads except a bare cloud,
    since the volume and the deviation regions need faces. Without it the template is built with CadQuery and
    tessellated at the chord tolerance of the purpose, which is the only step here that needs OpenCascade."""
    v = template.complete(params)
    if sampler is not None:
        V, F = load_part(sampler(v))
        if F is None:
            raise ValueError("template_mesh: the sampler must return a surface (a mesh, a pair or a file), not a cloud")
        return V, F
    try:
        import cadquery  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("template_mesh: building the template needs CadQuery; pass sampler= with a mesh builder "
                           "of your own to fit without OpenCascade") from exc
    tol = TESSELLATION.get(purpose, TESSELLATION["design"])[0] * template.min_feature(v)
    return _tessellate(template.build(v).val(), tol)


# ----------------------------------------------------------------------------------------------- alignment
def principal_axes(points: np.ndarray) -> np.ndarray:
    """The rotation whose columns are the principal directions of the point set, widest spread first."""
    c = np.asarray(points, dtype=np.float64) - np.asarray(points, dtype=np.float64).mean(0)
    U, _, _ = np.linalg.svd(c.T @ c)
    return U


def _kabsch(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The rotation and translation taking ``source`` onto ``target`` for a given point-to-point correspondence."""
    cs, ct = source.mean(0), target.mean(0)
    U, _, Vt = np.linalg.svd((source - cs).T @ (target - ct))
    sign = 1.0 if np.linalg.det(Vt.T @ U.T) >= 0 else -1.0
    R = Vt.T @ np.diag([1.0, 1.0, sign]) @ U.T
    return R, ct - R @ cs


def align(template_points: np.ndarray, part_points: np.ndarray, *, iterations: int = 30
          ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """``(R, t, info)``: the rigid transform that puts the template on the part — principal axes, then ICP.

    The eigenvector basis of a symmetric part is not unique (a cylinder has two equal variances) and its signs are
    free, so the four proper sign assignments are tried and the one with the smallest distance kept. ICP then removes
    what the frame cannot: the reference object is not the part, so even a correctly framed template is a few degrees
    and a few millimetres off."""
    from scipy.spatial import cKDTree

    A = np.asarray(template_points, dtype=np.float64)
    B = np.asarray(part_points, dtype=np.float64)
    tree = cKDTree(B)
    Ua, Ub = principal_axes(A), principal_axes(B)
    ca, cb = A.mean(0), B.mean(0)
    best: tuple[float, np.ndarray, np.ndarray, tuple[int, int, int]] | None = None
    for signs in ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)):
        R = Ub @ np.diag(signs) @ Ua.T
        t = cb - R @ ca
        value = float(np.mean(tree.query(A @ R.T + t)[0] ** 2))
        if best is None or value < best[0]:
            best = (value, R, t, signs)
    _, R, t, signs = best
    before = math.sqrt(max(float(best[0]), 0.0))
    for iteration in range(iterations):  # noqa: B007 - reported after the loop, not read inside it
        P = A @ R.T + t
        j = tree.query(P)[1]
        Rk, tk = _kabsch(P, B[j])
        R, t = Rk @ R, Rk @ t + tk
        if float(np.abs(Rk - np.eye(3)).max()) + float(np.linalg.norm(tk)) < 1e-12 * (1.0 + float(np.linalg.norm(t))):
            break
    after = float(np.sqrt(np.mean(tree.query(A @ R.T + t)[0] ** 2)))
    return R, t, {"rms_before": before, "rms_after": after, "iterations": iteration + 1, "axes_signs": list(signs)}


# ----------------------------------------------------------------------------------------------- distances
def _distance(points: np.ndarray, target: np.ndarray, tree: Any, metric: str) -> float:
    """The surface distance one way (Hausdorff) or both ways (symmetric Chamfer RMS) to the target cloud."""
    d = tree.query(points)[0]
    if metric == "hausdorff":
        return float(d.max()) if d.size else float("inf")
    from scipy.spatial import cKDTree

    back = cKDTree(points).query(target)[0]
    return float(math.sqrt(0.5 * (np.mean(d ** 2) + np.mean(back ** 2))))


def _status(value: float, limit: float) -> str:
    """pass inside the limit, warn up to three times it, fail beyond — the three-way verdict of the other stages."""
    if not np.isfinite(value):
        return "fail"
    return "pass" if value <= limit else "warn" if value <= WARN_FACTOR * limit else "fail"


def _surface_numbers(V: np.ndarray, F: np.ndarray) -> dict[str, Any]:
    """Enclosed volume and closure of a triangle surface, from the CAE layer's own surface checks.

    A part that arrives as an open shell or with a face wound the wrong way has no volume, and the divergence theorem
    over its faces returns a number anyway; the topological checks here say so instead, and the report then leaves the
    volume row out of the verdict rather than judging the fit on it."""
    from pinneapple_data.cae.model import CellBlock, Mesh
    from pinneapple_data.cae.quality import surface_checks

    sc = surface_checks(Mesh(points=V, blocks=[CellBlock("triangle", F)]))
    volume = sc.get("enclosed_volume")
    return {"volume": float(volume) if volume is not None else float("nan"), "watertight": bool(sc.get("watertight")),
            "open_edges": sc.get("open_edges")}


def _diverging(V: np.ndarray, F: np.ndarray, distance: np.ndarray, tolerance: float, *, groups: int = 5
               ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The regions of the template that are further from the part than the tolerance, worst first.

    Per-face histogram of the mean deviation, plus the worst faces grouped into coarse cells of the body so the report
    says *where* (a nose, a fillet, the rim of a hole) and not only *how much*."""
    face_d = distance[F].mean(1)
    edges = np.linspace(0.0, float(face_d.max()) or 1.0, 9)
    counts, _ = np.histogram(face_d, bins=edges)
    histogram = {"edges": [float(x) for x in edges], "faces": [int(c) for c in counts],
                 "note": "mean surface deviation of each template face, in metres"}
    bad = np.nonzero(face_d > tolerance)[0]
    if not len(bad):
        return [], histogram
    centre = V[F[bad]].mean(1)
    cell = max(0.05 * float(np.linalg.norm(V.max(0) - V.min(0))), 4.0 * tolerance, 1e-12)
    keys = np.floor(centre / cell).astype(np.int64)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    rows = []
    for group in range(int(inverse.max()) + 1):
        faces = bad[inverse == group]
        d = face_d[faces]
        rows.append({"faces": int(len(faces)), "mean_deviation": float(d.mean()), "max_deviation": float(d.max()),
                     "centre": [float(x) for x in centre[inverse == group].mean(0)]})
    rows.sort(key=lambda r: -r["mean_deviation"])
    return rows[:groups], histogram


# ----------------------------------------------------------------------------------------------- the fit
def fit_template(template: Template, part: Any, *, sampler: Callable[[dict[str, float]], Any] | None = None,
                 vary: Sequence[str] | None = None, parameters: dict[str, float] | None = None,
                 metric: str = "chamfer", purpose: str = "design", starts: int = 3, seed: int = 0,
                 optimizer: str = "nelder-mead", max_evaluations: int | None = None,
                 start_jitter: float = 0.05) -> FitResult:
    """Fit ``template`` to ``part`` and report the fitted parameters and the deviation that is left.

    Parameters
    ----------
    template: the catalogue template whose parameters are searched.
    part: the uploaded geometry — a path (STL, or STEP where OpenCascade is available), a ``(vertices, faces)`` pair, a
        mesh, or an ``(n, 3)`` scan.
    sampler: how to build the template at a parameter vector, ``callable(params) -> surface``. Without it the template
        is built with CadQuery; with it the whole fit runs without OpenCascade.
    vary: the parameters to fit (default: all of the template's). Each is searched inside its validity limits, so a fit
        can never leave the range the template and its references stand for.
    parameters: where to start reading the template (default: the reference values of the template).
    metric: ``"chamfer"`` (symmetric RMS) or ``"hausdorff"`` (one-sided maximum, which chases the single worst point
        and is therefore usually a check rather than a search objective).
    purpose: screening / design / verification — sets the tolerance the verdict uses.
    starts: multi-starts around the reference values; the distance is not convex in the parameters, and a single start
        on a scan whose reference object is 20 % smaller lands in the wrong basin.
    start_jitter: the multi-starts are drawn within this fraction of each parameter's validity range.
    max_evaluations: template builds allowed per start; default 80 per parameter, which is what a simplex on three
        parameters needs to close on a surface distance. Each one is a CAD build when no ``sampler`` is given.
    """
    if metric not in ("chamfer", "hausdorff"):
        raise ValueError(f"fit_template: unknown metric {metric!r} (chamfer or hausdorff)")
    from scipy import optimize
    from scipy.spatial import cKDTree

    part_points, part_faces = load_part(part)
    ref = template.complete(parameters or {})
    names = list(vary) if vary is not None else [p.name for p in template.params]
    unknown = [n for n in names if n not in {p.name for p in template.params}]
    if unknown:
        raise ValueError(f"fit_template: {template.key} has no parameter {', '.join(unknown)}; it has "
                         f"{', '.join(p.name for p in template.params)}")
    lo = np.array([template.param(n).limits[0] for n in names], dtype=float)
    hi = np.array([template.param(n).limits[1] for n in names], dtype=float)
    x0 = np.clip(np.array([ref[n] for n in names], dtype=float), lo, hi)
    size = float(np.linalg.norm(part_points.max(0) - part_points.min(0))) or 1.0
    budget = int(max_evaluations) if max_evaluations is not None else 80 * len(names)
    tree = cKDTree(part_points)
    evaluations = [0]

    def build(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
        values = {**ref, **{n: float(v) for n, v in zip(names, x, strict=True)}}
        V, F = template_mesh(template, values, purpose=purpose, sampler=sampler)
        evaluations[0] += 1
        return V, F, values

    rng = np.random.default_rng(seed)
    starts_x = [x0] + [np.clip(x0 + rng.uniform(-1.0, 1.0, x0.size) * start_jitter * (hi - lo), lo, hi)
                       for _ in range(max(0, starts - 1))]
    best: tuple[float, np.ndarray] | None = None
    for x_start in starts_x:
        V, _, _ = build(x_start)
        R, t, _info = align(V, part_points)

        def objective(x: np.ndarray, R=R, t=t) -> float:
            if np.any(x < lo) or np.any(x > hi):
                return 1e6 * size
            V, _, _ = build(x)
            return _distance(V @ R.T + t, part_points, tree, metric)

        options = {"maxfev": budget, "xatol": 1e-7 * size, "fatol": 1e-10 * size}
        if optimizer == "l-bfgs-b":
            result = optimize.minimize(objective, x_start, method="L-BFGS-B", bounds=list(zip(lo, hi, strict=True)),
                                       options={"maxfun": budget})
        else:
            result = optimize.minimize(objective, x_start, method="Nelder-Mead",
                                       bounds=list(zip(lo, hi, strict=True)), options=options)
        value = float(result.fun)
        if best is None or value < best[0]:
            best = (value, np.asarray(result.x, dtype=float))
    _, x_best = best
    V, F, fitted = build(x_best)
    # the parameters moved, so the alignment is redone at the fitted values before the numbers are reported
    R, t, info = align(V, part_points)
    V = V @ R.T + t
    d_template = tree.query(V)[0]
    d_part = cKDTree(V).query(part_points)[0]
    rms = float(math.sqrt(0.5 * (np.mean(d_template ** 2) + np.mean(d_part ** 2))))
    max_deviation = float(max(d_template.max(), d_part.max()))
    return _result(template, fitted, ref, names, purpose, metric, rms, max_deviation, V, F, part_points, part_faces,
                   R, t, info, d_template, evaluations[0])


def _result(template: Template, fitted: dict[str, float], ref: dict[str, float], names: list[str], purpose: str,
            metric: str, rms: float, max_deviation: float, V: np.ndarray, F: np.ndarray, part_points: np.ndarray,
            part_faces: np.ndarray | None, R: np.ndarray, t: np.ndarray, info: dict[str, Any],
            d_template: np.ndarray, evaluations: int) -> FitResult:
    """The report of one fit: the tolerance rows, the volume and box compared, and the regions that diverge."""
    min_feature = float(template.min_feature(fitted))
    frac, volume_tol = TESSELLATION.get(purpose, TESSELLATION["design"])
    tolerance = frac * min_feature
    rms_relative = rms / min_feature if min_feature else float("nan")
    max_relative = max_deviation / min_feature if min_feature else float("nan")
    checks = [
        _row("RMS surface deviation", _status(rms, tolerance), rms_relative, frac,
             f"{rms:.4g} m over {len(d_template)} template and {len(part_points)} part points"
             f" ({100 * rms_relative:.3g} % of the smallest feature)"),
        _row("maximum surface deviation", _status(max_deviation, MAX_DEVIATION_SCALE * tolerance), max_relative,
             MAX_DEVIATION_SCALE * frac, f"{max_deviation:.4g} m at the worst point (one-sided Hausdorff)"),
    ]

    if template.volume is not None:
        template_volume, source = float(template.volume(fitted)), "the template's exact volume formula"
    else:                                                       # no formula (the Ahmed body): measure the tessellation
        template_volume, source = _surface_numbers(V, F)["volume"], "the tessellated template"
    part_volume = _surface_numbers(part_points, part_faces)["volume"] if part_faces is not None else float("nan")
    # magnitudes: an STL whose faces are wound inward encloses the same body, with the opposite sign
    template_volume, part_volume = abs(template_volume), abs(part_volume)
    dv = (part_volume - template_volume) / template_volume if template_volume else float("nan")
    volume = {"template_m3": template_volume, "part_m3": part_volume, "difference_m3": part_volume - template_volume,
              "relative": dv, "note": source + ("" if np.isfinite(part_volume) else
                                                "; the part is a point cloud or an open shell, so it has no volume")}
    checks.append(_row("volume difference", _status(abs(dv), volume_tol) if np.isfinite(dv) else "warn",
                       abs(dv) if np.isfinite(dv) else float("nan"), volume_tol,
                       f"template {template_volume:.6g} m3, part {part_volume:.6g} m3" if np.isfinite(part_volume)
                       else "the volume of the part is not measurable, so the box is the only size check"))

    extents = np.sort(V.max(0) - V.min(0))
    part_extents = np.sort(part_points.max(0) - part_points.min(0))
    rel = np.where(extents > 0, (part_extents - extents) / np.maximum(extents, 1e-300), 0.0)
    worst = float(np.abs(rel).max()) if rel.size else float("nan")
    bbox = {"template_m": [float(x) for x in extents], "part_m": [float(x) for x in part_extents],
            "difference_m": [float(x) for x in part_extents - extents], "relative": [float(x) for x in rel],
            "worst_relative": worst, "note": "sorted extents, so a permutation of the axes does not count as a "
                                             "difference (the alignment is reported separately)"}
    checks.append(_row("bounding box difference", _status(worst, volume_tol), worst, volume_tol,
                       f"template {', '.join(f'{x:.4g}' for x in extents)} m, part "
                       f"{', '.join(f'{x:.4g}' for x in part_extents)} m"))

    diverging, histogram = _diverging(V, F, d_template, tolerance)
    result = FitResult(template=template.key, params={n: float(fitted[n]) for n in names},
                       start={n: float(ref[n]) for n in names}, purpose=purpose, rms=rms,
                       max_deviation=max_deviation, min_feature=min_feature, checks=checks,
                       alignment={"rotation": R.tolist(), "translation": [float(x) for x in t],
                                  "rms_before": info.get("rms_before"), "rms_after": info.get("rms_after"),
                                  "iterations": info.get("iterations")},
                       volume=volume, bbox=bbox, diverging=diverging, histogram=histogram,
                       evaluations=evaluations, metric=metric)
    result.note = (f"the fitted {template.key} is within the {purpose} tolerance of the part: it may stand in for it"
                   if result.verdict != "fail" else
                   f"no variant of {template.key} reproduces this part within the {purpose} tolerance (RMS "
                   f"{rms:.3g} m = {100 * rms_relative:.3g} % of the smallest feature): use the uploaded geometry "
                   "directly instead of a template")
    return result


def fit_templates(part: Any, keys: Sequence[str] | None = None, *, physics: str | None = None,
                  sampler: Callable[[dict[str, float]], Any] | dict[str, Callable[[dict[str, float]], Any]] | None = None,
                  **kwargs: Any) -> list[FitResult]:
    """Fit several templates to one part and rank them: the first result is the one that reproduces it best.

    ``keys`` names the templates (default: every template of the catalogue whose physics matches, or all of them);
    ``sampler`` is a callable used for all of them or a dict keyed by template name. The ranking is by relative RMS,
    which is the only one comparable across templates: a millimetre of a 10 mm feature and a millimetre of a 1 m
    body are not the same fit."""
    chosen = list(keys) if keys is not None else [k for k, t in TEMPLATES.items()
                                                  if physics is None or physics in t.physics]
    results = []
    for key in chosen:
        own = sampler.get(key) if isinstance(sampler, dict) else sampler
        results.append(fit_template(TEMPLATES[key], part, sampler=own, **kwargs))
    results.sort(key=lambda r: r.rms_relative if np.isfinite(r.rms_relative) else float("inf"))
    return results


def fit_table(results: Sequence[FitResult]) -> list[dict[str, Any]]:
    """The fits as rows to rank templates in a report: verdict, relative error and the parameters that moved."""
    return [{"template": r.template, "verdict": r.verdict, "rms_relative": r.rms_relative,
             "max_deviation_m": r.max_deviation, "moved": {k: [r.start[k], v] for k, v in r.params.items()
                                                           if k in r.start and abs(v - r.start[k]) > 0},
             "note": r.note} for r in results]


__all__ = ["FitResult", "fit_table", "fit_template", "fit_templates", "load_part", "align", "principal_axes",
           "template_mesh"]
