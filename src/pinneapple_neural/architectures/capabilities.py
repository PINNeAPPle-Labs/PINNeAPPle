"""What each registered architecture can actually take, in one table.

The registry already records four things per model — ``family``, ``input_kind``, ``expects``,
``predicts`` — plus whether it can carry a physics loss. What it does not answer is the question a
user asks first: *can this model take my problem?* That question decomposes into two that the
``input_kind`` string encodes and this module makes explicit — which spatial dimensionality the model
represents, and what it expects the geometry to look like (a structured grid, a mesh graph, a point
cloud, nothing at all).

The mapping is a lookup and not an inference. Anything that cannot be read off the ``input_kind`` is
reported as ``"unknown"`` rather than guessed, and a test requires the unknown set to be empty — so a
new architecture with a new input kind fails there instead of silently disappearing from every
filtered search. That test is the ratchet: it is the only reason the table stays true.

    import pinneapple as pp

    caps = pp.models.capabilities()
    caps["fno"].dimensions      # '1d/2d/3d'
    caps["fno"].geometry        # 'structured_grid'

    pp.models.find(geometry="mesh_graph", physics_loss=True)   # names, or [] with a reason

A filter never widens a request. Asking for something no registered model supports returns an empty
list and :func:`explain` says why, because a search that quietly relaxes the constraint is how a user
ends up training a graph network on a 1-D grid.
"""
from __future__ import annotations

from dataclasses import dataclass

#: ``input_kind`` -> (dimensionality, geometry). Every kind the catalogue registers must appear here;
#: ``tests/test_model_capabilities.py`` fails on a kind that does not.
_INPUT_KINDS: dict[str, tuple[str, str]] = {
    # PINNs and operators that take coordinates directly: the dimension is the caller's choice
    "pointwise_coords": ("1d/2d/3d", "point_cloud"),
    "point_cloud": ("any", "point_cloud"),
    "point_cloud_3d": ("3d", "point_cloud"),
    "point_cloud_geometry": ("any", "point_cloud_with_geometry"),
    "point_operator": ("any", "point_cloud"),
    # structured grids, one entry per dimensionality the model was built for
    "grid": ("1d/2d/3d", "structured_grid"),
    "grid_1d": ("1d", "structured_grid"),
    "grid_2d": ("2d", "structured_grid"),
    "grid_3d": ("3d", "structured_grid"),
    "grid_2d_temporal": ("2d+t", "structured_grid"),
    # graphs: the mesh *is* the input
    "graph": ("any", "mesh_graph"),
    "graph_trajectory": ("any+t", "mesh_graph"),
    # branch/trunk operators take a function space, not a field on a domain
    "operator_branch_trunk": ("1d/2d/3d", "function_space"),
    # time series and state-space models: no geometry at all
    "sequence": ("0d+t", "none"),
    "dynamics": ("0d+t", "none"),
    # an autoencoder's dimension follows its encoder, which the registry does not record
    "autoencoder": ("varies", "structured_grid"),
}


@dataclass(frozen=True)
class Capability:
    """What one registered model accepts and produces."""

    name: str
    family: str
    input_kind: str
    dimensions: str
    geometry: str
    physics_loss: bool
    expects: tuple[str, ...]
    predicts: tuple[str, ...]
    description: str = ""

    @property
    def classified(self) -> bool:
        return "unknown" not in (self.dimensions, self.geometry)


def _dimension_matches(want: str, have: str) -> bool:
    """``want`` is one dimension; ``have`` is a model's declared set, possibly ``any``.

    ``"any"`` has to match everything, and a plain substring test does not: ``"1d" in "any"`` is False, so
    every model that declared ``any`` was silently excluded from every filtered search.
    """
    tokens = have.split("/")
    if any(token == "any" or token.startswith("any+") for token in tokens):
        return True
    return want in tokens


def _registry():
    from pinneapple_neural.architectures import ModelRegistry

    return ModelRegistry()


def capabilities() -> dict[str, Capability]:
    """Every registered architecture, with the two facts the registry does not spell out."""
    registry = _registry()
    table: dict[str, Capability] = {}
    for name in registry.list():
        spec = registry.spec(name)
        dimensions, geometry = _INPUT_KINDS.get(spec.input_kind, ("unknown", "unknown"))
        table[name] = Capability(
            name=name,
            family=spec.family,
            input_kind=spec.input_kind,
            dimensions=dimensions,
            geometry=geometry,
            physics_loss=bool(getattr(spec, "supports_physics_loss", False)),
            expects=tuple(getattr(spec, "expects", ()) or ()),
            predicts=tuple(getattr(spec, "predicts", ()) or ()),
            description=getattr(spec, "description", "") or "",
        )
    return table


def unclassified() -> list[str]:
    """The ``input_kind`` values this module does not know — empty is the only acceptable answer."""
    kinds = {c.input_kind for c in capabilities().values() if not c.classified}
    return sorted(kinds)


def find(
    *,
    dimensions: str | None = None,
    geometry: str | None = None,
    physics_loss: bool | None = None,
    family: str | None = None,
) -> list[str]:
    """Registered models that satisfy every given constraint, sorted. No constraint is ever relaxed."""
    matches = []
    for name, cap in capabilities().items():
        if dimensions is not None and not _dimension_matches(dimensions, cap.dimensions):
            continue
        if geometry is not None and cap.geometry != geometry:
            continue
        if physics_loss is not None and cap.physics_loss != physics_loss:
            continue
        if family is not None and cap.family != family:
            continue
        matches.append(name)
    return sorted(matches)


def explain(
    *,
    dimensions: str | None = None,
    geometry: str | None = None,
    physics_loss: bool | None = None,
    family: str | None = None,
) -> str:
    """The sentence a caller can act on: what matched, or which constraint removed everything."""
    requested = {
        k: v
        for k, v in (("dimensions", dimensions), ("geometry", geometry),
                     ("physics_loss", physics_loss), ("family", family))
        if v is not None
    }
    if not requested:
        return f"{len(capabilities())} architectures are registered; no constraint was given."
    matches = find(dimensions=dimensions, geometry=geometry, physics_loss=physics_loss, family=family)
    if matches:
        wanted = ", ".join(f"{k}={v!r}" for k, v in requested.items())
        return f"{len(matches)} architecture(s) satisfy {wanted}: {', '.join(matches)}."
    # name the constraint that emptied the set, by trying each one alone
    for key, value in requested.items():
        alone = find(**{key: value})
        if not alone:
            return (f"No registered architecture has {key}={value!r}; the request cannot be met by "
                    f"relaxing the other constraints.")
    return (f"Each constraint is satisfiable on its own but not together "
            f"({', '.join(f'{k}={v!r}' for k, v in requested.items())}).")


def table() -> list[dict[str, str]]:
    """The same information as rows, for a document, a report or a listing."""
    return [
        {
            "name": cap.name,
            "family": cap.family,
            "input_kind": cap.input_kind,
            "dimensions": cap.dimensions,
            "geometry": cap.geometry,
            "physics_loss": "yes" if cap.physics_loss else "no",
            "expects": ", ".join(cap.expects),
            "predicts": ", ".join(cap.predicts),
        }
        for cap in sorted(capabilities().values(), key=lambda c: (c.family, c.name))
    ]
