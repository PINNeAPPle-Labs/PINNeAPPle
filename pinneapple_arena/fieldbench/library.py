"""The architecture library: every row a field experiment may put on the table, and where each one comes from.

Two sources, one table. The models this repository implements live in ``pinneapple_neural`` and are turned into rows
by :func:`models.build_model_specs`; the published architectures that already have a maintained implementation
elsewhere are bridged from **PhysicsNeMo** by :mod:`external`, not reimplemented. A row says which source it is, so a
leaderboard never has to be trusted about it:

* ``transolver`` — **pinneapple**: slice attention over the point set (our implementation).
* ``transolver_pm`` — **physicsnemo**: their Transolver, the same paper and their code.
* ``geotransolver`` — **physicsnemo**: their GeoTransolver, geometry-aware queries.
* ``transolver_lite`` — **pinneapple**: the small slice-attention variant kept for reproduction studies.
* ``transolver_large`` — **pinneapple**: the width the vehicle-aerodynamics benchmark reports (paper scale only).
* ``pointnet``, ``pointnet_wide``, ``edgeconv`` — **pinneapple**: point baselines (Qi 2017, Wang 2019).
* ``part_pointnet`` — **pinneapple**: PointNet with a learned embedding per semantic part.
* ``crash_solver`` — **pinneapple**: per-part attention, part tokens, interface messages.

``scale`` picks the width: ``"small"`` fits a laptop, ``"paper"`` is the width the published model reports. Choosing
an architecture is a data question first — a grid field takes the grid rows, a point cloud takes the point and
operator rows — so :func:`catalog` prints what each row needs before anything is trained.

    >>> from pinneapple_arena.fieldbench.library import catalog, resolve
    >>> [row["name"] for row in catalog() if row["available"]][:3]     # doctest: +SKIP
    ['transolver', 'transolver_lite', 'pointnet']
    >>> specs = resolve(["geotransolver", "transolver"])               # doctest: +SKIP
"""
from __future__ import annotations

from typing import Any

__all__ = ["catalog", "resolve", "known_names", "NATIVE_META", "SCALES"]

SCALES = ("small", "paper")

#: What the library adds to a row it did not write: what the architecture is for, and the paper to read. The rows
#: themselves come from ``models.build_model_specs`` / ``external.build_external_specs``.
NATIVE_META: dict[str, dict[str, str]] = {
    "transolver": {"best_for": "smooth fields over large unstructured point sets; the default strong baseline",
                   "paper": "Wu et al. (2024) — Transolver, ICML 2024, arXiv:2402.02366"},
    "transolver_lite": {"best_for": "cheap ablation of the slice attention when a full run does not fit",
                        "paper": "Wu et al. (2024) — Transolver, ICML 2024, arXiv:2402.02366"},
    "transolver_large": {"best_for": "the width the vehicle-aerodynamics benchmark reports (needs a GPU)",
                         "paper": "Wu et al. (2024) — Transolver, ICML 2024, arXiv:2402.02366"},
    "pointnet": {"best_for": "point clouds where global context matters more than locality",
                 "paper": "Qi et al. (2017) — PointNet, CVPR 2017"},
    "pointnet_wide": {"best_for": "the wide point baseline; the stand-in for the PointNetLarge row",
                      "paper": "Qi et al. (2017) — PointNet, CVPR 2017"},
    "edgeconv": {"best_for": "fields with sharp local structure: a k-NN graph rebuilt every layer",
                 "paper": "Wang et al. (2019) — Dynamic Graph CNN, TOG 38(5)"},
    "part_pointnet": {"best_for": "datasets whose points carry semantic parts (a car body, a heat shield)",
                      "paper": "Qi et al. (2017) — PointNet, CVPR 2017"},
    "crash_solver": {"best_for": "structural / transient fields organised by parts with interfaces",
                     "paper": "the hierarchical design of the crash benchmark in this repository"},
}


def known_names(*, scale: str = "small") -> list[str]:
    """Every row this library can name on this machine, available or not (the caller reports the difference)."""
    return [row["name"] for row in catalog(scale=scale)]


def catalog(*, in_dim: int = 3, out_dim: int = 1, extra_dim: int = 0, transient: bool = False,
            scale: str = "small") -> list[dict[str, Any]]:
    """Every row with its source, family, what it is for, its paper, and whether it builds here.

    ``available`` is measured by building the model, not read from a list: an optional dependency that is missing
    shows up as ``available=False`` with the reason in ``reason``."""
    from .external import build_external_specs
    from .models import build_model_specs

    rows: list[dict[str, Any]] = []
    for spec, source in ([(s, "pinneapple") for s in build_model_specs(in_dim=in_dim, out_dim=out_dim,
                                                                      transient=transient, scale=scale,
                                                                      extra_dim=extra_dim)]
                         + [(s, "physicsnemo") for s in build_external_specs(in_dim=in_dim, out_dim=out_dim,
                                                                            extra_dim=extra_dim,
                                                                            transient=transient, scale=scale)]):
        name = str(spec["name"])
        meta = NATIVE_META.get(name, {})
        reason = ""
        try:
            spec["build"]()
        except Exception as exc:                                  # pragma: no cover - depends on the installation
            reason = f"{type(exc).__name__}: {exc}"
        rows.append({"name": name, "source": source, "family": spec.get("family", ""),
                     "best_for": meta.get("best_for", ""), "paper": spec.get("paper", meta.get("paper", "")),
                     "notes": spec.get("notes", ""), "uses_extra": bool(spec.get("uses_extra", False)),
                     "available": not reason, "reason": reason})
    return rows


def resolve(names: list[str] | tuple[str, ...] | None, *, in_dim: int = 3, out_dim: int = 1, extra_dim: int = 0,
            transient: bool = False, scale: str = "small") -> list[dict[str, Any]]:
    """The specs for the requested names (``None`` = every row), in the order the caller asked for.

    An unknown name raises with the list of the ones that exist — a typo must not silently train nothing."""
    if scale not in SCALES:
        raise ValueError(f"scale must be one of {list(SCALES)}")
    from .external import build_external_specs
    from .models import build_model_specs

    available = {s["name"]: dict(s, source=s.get("source", "pinneapple"),
                                 paper=s.get("paper") or NATIVE_META.get(s["name"], {}).get("paper", ""))
                 for s in build_model_specs(in_dim=in_dim, out_dim=out_dim, transient=transient,
                                            scale=scale, extra_dim=extra_dim)}
    available.update({s["name"]: dict(s, source=s.get("source", "physicsnemo"),
                                      paper=s.get("paper") or NATIVE_META.get(s["name"], {}).get("paper", ""))
                      for s in build_external_specs(in_dim=in_dim, out_dim=out_dim,
                                                    extra_dim=extra_dim, transient=transient, scale=scale)})
    if names is None:
        return list(available.values())
    chosen = list(names)
    if not chosen:
        raise ValueError("Choose at least one architecture (or None for every row)")
    unknown = [n for n in chosen if n not in available]
    if unknown:
        raise KeyError(f"Unknown architecture(s): {', '.join(map(str, unknown))}. "
                       f"Available: {', '.join(sorted(available))}")
    if len(set(chosen)) != len(chosen):
        raise ValueError("architecture names must be distinct")
    return [available[n] for n in chosen]
