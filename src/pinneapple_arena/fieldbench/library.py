"""The architecture library: every row a field experiment may put on the table, and where each one comes from.

Two sources, one table. The models this repository implements live in ``pinneapple_neural`` and are turned into rows
by :func:`models.build_model_specs`; the published architectures that already have a maintained implementation
elsewhere are bridged from **the reference operator framework** by :mod:`external`, not reimplemented. A row says which source it is, so a
leaderboard never has to be trusted about it:

* ``transolver`` — **pinneapple**: slice attention over the point set (our implementation).
* ``transolver_pm`` — **physicsnemo**: their Transolver, the same paper and their code.
* ``geotransolver`` — **physicsnemo**: their GeoTransolver, geometry-aware queries.
* ``transolver_lite`` — **pinneapple**: the small slice-attention variant kept for reproduction studies.
* ``transolver_large`` — **pinneapple**: the width the vehicle-aerodynamics benchmark reports (paper scale only).
* ``geo_transolver`` — **pinneapple**: the geometry-aware Transolver of #1501 (clean-room, ball-query slicing). The
  bare name ``geotransolver`` stays the reference operator framework row above, so a reader of a leaderboard can tell the two apart.
* ``pointnet``, ``pointnet_wide``, ``edgeconv`` — **pinneapple**: point baselines (Qi 2017, Wang 2019).
* ``part_pointnet`` — **pinneapple**: PointNet with a learned embedding per semantic part.
* ``crash_solver`` — **pinneapple**: per-part attention, part tokens, interface messages.
* ``ptv3``, ``ptv3_light`` — **pointcept**: based on the authors' Point Transformer V3 code and adapted to structural
  fields (:mod:`ptv3`; needs spconv and a CUDA GPU). The PTv3-inspired ``serialized_point_regressor`` is this
  repository's own, and runs on a CPU.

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

__all__ = ["catalog", "resolve", "known_names", "NATIVE_META", "POLICY_ROWS", "SCALES"]

SCALES = ("small", "paper")

#: Rows that exist in the project but cannot be put on this table, each with the reason. They are listed so that a
#: reader sees what is *not* being compared and why, instead of a table that quietly leaves it out.
#:
#: ``ab_upt`` is the Anchored-Branched Universal Physics Transformer (arXiv:2502.09692), which the industrial
#: benchmarks put near the top. PINNeAPPle has it through ``pinneapple_neural.architectures.neural_operators
#: .noether_bridge`` (``NoetherABUPT``), behind the research-only guard: the framework is under an external vendor
#: Non-Production Licence and the AB-UPT weights are CC BY-NC 4.0, so it is refused outright when
#: ``PINNEAPPLE_COMMERCIAL_MODE=1``. It is not a buildable row here for a second reason too — the bridge forwards
#: ``**kwargs`` to the upstream model, and this machine does not have ``emmiai-noether`` installed, so the call its
#: forward expects has not been read and will not be guessed.
POLICY_ROWS: tuple[dict[str, Any], ...] = (
    {"name": "ab_upt", "source": "noether", "family": "operator",
     "reason": "research-only: Noether is under the Emmi Non-Production Licence and the AB-UPT weights are CC BY-NC "
               "4.0; and emmiai-noether is not installed here, so the forward contract was not read",
     "best_for": "the strongest family on the industrial surface-pressure benchmarks, if the licence fits the study",
     "paper": "Anchored-Branched UPT, arXiv:2502.09692 — pinneapple_neural.architectures.neural_operators"
              ".noether_bridge.NoetherABUPT"},
)

#: What the library adds to a row it did not write: what the architecture is for, and the paper to read. The rows
#: themselves come from ``models.build_model_specs`` / ``external.build_external_specs``.
NATIVE_META: dict[str, dict[str, str]] = {
    "serialized_point_regressor": {"best_for": "static 3D nodal fields with local and coarse point context",
                                   "paper": "Independent PTv3-inspired; Wu et al., CVPR 2024, arXiv:2312.10035"},
    "ptv3": {"best_for": "large 3D clouds with multi-scale structure, static or transient; needs spconv and a CUDA GPU"},
    "ptv3_light": {"best_for": "whether the ptv3 row wins by its design or by its size: the same model at about the "
                               "parameters of transolver"},
    "transolver": {"best_for": "smooth fields over large unstructured point sets; the default strong baseline",
                   "paper": "Wu et al. (2024) — Transolver, ICML 2024, arXiv:2402.02366"},
    "transolver_lite": {"best_for": "cheap ablation of the slice attention when a full run does not fit",
                        "paper": "Wu et al. (2024) — Transolver, ICML 2024, arXiv:2402.02366"},
    "transolver_large": {"best_for": "the width the vehicle-aerodynamics benchmark reports (needs a GPU)",
                         "paper": "Wu et al. (2024) — Transolver, ICML 2024, arXiv:2402.02366"},
    "geo_transolver": {"best_for": "fields whose local geometry decides the answer — a corner, a contact patch, a "
                                   "shell step — where a global slice assignment has nothing local to lean on",
                       "paper": "Wu et al. (2024) — Transolver, ICML 2024, arXiv:2402.02366, with the "
                                "geometry-aware slicing of GeoTransolver (clean-room, this repository, #1501)"},
    "pointnet": {"best_for": "point clouds where global context matters more than locality",
                 "paper": "Qi et al. (2017) — PointNet, CVPR 2017"},
    "pointnet_wide": {"best_for": "the wide point baseline; the stand-in for the PointNetLarge row",
                      "paper": "Qi et al. (2017) — PointNet, CVPR 2017"},
    "edgeconv": {"best_for": "fields with sharp local structure: a k-NN graph rebuilt every layer",
                 "paper": "Wang et al. (2019) — Dynamic Graph CNN, TOG 38(5)"},
    "part_pointnet": {"best_for": "datasets whose points carry semantic parts (a car body, a heat shield)",
                      "paper": "Qi et al. (2017) — PointNet, CVPR 2017"},
    "geotokens": {"best_for": "raw geometries as point clouds, answerable at any resolution; the mesh-free row",
                  "paper": "this repository's implementation of the principles published for Luminary-SMART "
                           "(Hagnberger & Niepert, arXiv:2601.18707): a coarse scaffold of the cloud as the latent, "
                           "re-sampled every block, read by query-independent decoders"},
    "geotokens_tuned": {"best_for": "the geometry-token row at the configuration its own ablation selects: one "
                                    "block, plain positional bands — a third of the parameters of the documented row",
                        "paper": "as `geotokens`; the configuration is this study's ablation, not the paper's "
                                 "default (Hagnberger & Niepert, arXiv:2601.18707, measured here in #3491)"},
    "fno": {"best_for": "fields on a regular axis; here it runs on the cloud linearised by a Morton curve",
            "paper": "Li et al. (2021) — Fourier Neural Operator, ICLR 2021, arXiv:2010.08895"},
    "gno": {"best_for": "a global learned basis and an operator on its coefficients; cheap and smooth",
            "paper": "a Galerkin/POD projection operator (not the graph-kernel GNO of Li et al. 2020 — see the row's "
                     "note); the graph family on this table is edgeconv"},
    "deeponet": {"best_for": "a fixed-width input function and many query points; here the branch reads a descriptor",
                 "paper": "Lu et al. (2021) — DeepONet, Nature Machine Intelligence 3, arXiv:1910.03193"},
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
    from .ptv3 import build_ptv3_specs

    rows: list[dict[str, Any]] = []
    for spec, source in ([(s, "pinneapple") for s in build_model_specs(in_dim=in_dim, out_dim=out_dim,
                                                                      transient=transient, scale=scale,
                                                                      extra_dim=extra_dim)]
                         + [(s, "physicsnemo") for s in build_external_specs(in_dim=in_dim, out_dim=out_dim,
                                                                            extra_dim=extra_dim,
                                                                            transient=transient, scale=scale)]
                         + [(s, s["source"]) for s in build_ptv3_specs(in_dim=in_dim, out_dim=out_dim,
                                                                       extra_dim=extra_dim, transient=transient,
                                                                       scale=scale)]):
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
    for row in POLICY_ROWS:
        rows.append({**row, "notes": row["reason"], "uses_extra": False, "available": False})
    return rows


def resolve(names: list[str] | tuple[str, ...] | None, *, in_dim: int = 3, out_dim: int = 1, extra_dim: int = 0,
            transient: bool = False, scale: str = "small", n_frames: int = 8, n_parts: int = 8,
            model_options: dict | None = None) -> list[dict[str, Any]]:
    """The specs for the requested names (``None`` = every row), in the order the caller asked for.

    An unknown name raises with the list of the ones that exist — a typo must not silently train nothing.
    Nonempty model_options must target a selected native row supported by the requested configuration;
    empty settings are harmless for external or unused rows."""
    if scale not in SCALES:
        raise ValueError(f"scale must be one of {list(SCALES)}")
    from .external import build_external_specs
    from .models import build_model_specs
    from .ptv3 import build_ptv3_specs

    native = {s["name"]: dict(s, source=s.get("source", "pinneapple"),
                              paper=s.get("paper") or NATIVE_META.get(s["name"], {}).get("paper", ""))
              for s in build_model_specs(in_dim=in_dim, out_dim=out_dim, transient=transient,
                                         scale=scale, extra_dim=extra_dim, n_frames=n_frames, n_parts=n_parts,
                                         model_options=model_options)}
    available = dict(native)
    available.update({s["name"]: dict(s, source=s.get("source", "physicsnemo"),
                                      paper=s.get("paper") or NATIVE_META.get(s["name"], {}).get("paper", ""))
                      for s in build_external_specs(in_dim=in_dim, out_dim=out_dim,
                                                    extra_dim=extra_dim, transient=transient, scale=scale)})
    available.update({s["name"]: s for s in build_ptv3_specs(in_dim=in_dim, out_dim=out_dim, extra_dim=extra_dim,
                                                             transient=transient, scale=scale)})
    chosen = list(available) if names is None else list(names)
    if names is not None and not chosen:
        raise ValueError("Choose at least one architecture (or None for every row)")
    unknown = [n for n in chosen if n not in available]
    if unknown:
        blocked = {row["name"]: row["reason"] for row in POLICY_ROWS}
        explained = [f"{n} — {blocked[n]}" for n in unknown if n in blocked]
        rest = [str(n) for n in unknown if n not in blocked]
        message = ""
        if rest:
            message += f"Unknown architecture(s): {', '.join(rest)}. Available: {', '.join(sorted(available))}"
        if explained:
            message += ("\nNot on this table by policy:\n  " + "\n  ".join(explained))
        raise KeyError(message.strip())
    if len(set(chosen)) != len(chosen):
        raise ValueError("architecture names must be distinct")
    selected_native = {n for n in chosen if n in native and available[n] is native[n]}
    invalid = [name for name, options in (model_options or {}).items()
               if options and name not in selected_native]
    if invalid:
        raise ValueError("Nonempty model_options require a selected supported native row: "
                         + ", ".join(repr(name) for name in invalid))
    return [available[n] for n in chosen]
