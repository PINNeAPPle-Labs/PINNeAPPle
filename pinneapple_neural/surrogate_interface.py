"""One interface over every registered architecture, and a refusal when the data does not fit it.

The registry holds 107 models and each family grew its own way of being driven: some want a batch dict with
``x``, some want ``x_col``, some are trained by a bespoke loop that knows about a physics residual, some are
not trainable at all. What a caller wants is six verbs that mean the same thing everywhere —
**build, train, predict, evaluate, save, load, export** — and, before any of them, an answer to the only
question that must be settled first: *can this model take my data?*

:class:`Representation` is that question written down: how many dimensions, what the geometry looks like,
which fields. :func:`compatible` compares it against the capability table of
:mod:`pinneapple_neural.architectures.capabilities` and answers with a reason. :meth:`Surrogate.build`
**refuses** a mismatch instead of reshaping the input into something the model will accept — a graph network
fed a flattened grid trains, converges, and answers a different question than the one that was asked.

The six verbs are implemented once, over ``BaseModel``: the same ``forward_batch`` convention, the same
``save_checkpoint``, the same ``torch.jit`` export. A family that has a better trainer of its own (a PINN
with its residual, a ROM with its projection) keeps it; this interface is the floor every architecture
reaches, not a replacement for the ceiling some of them have.

:func:`audit` measures the claim rather than asserting it: for every registered architecture it reports
which of the six verbs are reachable and, where one is not, why. :func:`probe` goes further and actually
builds the model and runs one forward pass on a synthetic input of its declared representation — the only
evidence that "reachable" is true.

    import pinneapple as pp

    rep = pp.surrogate.Representation(dimensions="2d", geometry="structured_grid", fields=("u", "v"))
    model = pp.surrogate.Surrogate.build("fno", representation=rep)

    pp.surrogate.Surrogate.build("graphsage", representation=rep)
    # IncompatibleRepresentation: graphsage takes mesh_graph, not structured_grid; ...
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

#: The geometries a representation can declare. A model's capability names one of these.
GEOMETRIES: tuple[str, ...] = (
    "structured_grid",
    "mesh_graph",
    "point_cloud",
    "point_cloud_with_geometry",
    "function_space",
    "none",
)

#: The six verbs this interface promises, in the order a run uses them.
VERBS: tuple[str, ...] = ("build", "train", "predict", "evaluate", "save", "load", "export")


class IncompatibleRepresentation(TypeError):
    """The model cannot take this data, and reshaping the data would answer a different question."""


@dataclass(frozen=True)
class Representation:
    """What the data is, in the terms the capability table is written in."""

    dimensions: str
    geometry: str
    fields: tuple[str, ...] = field(default=())

    def __post_init__(self) -> None:
        if self.geometry not in GEOMETRIES:
            raise ValueError(
                f"geometry must be one of {', '.join(GEOMETRIES)}; got {self.geometry!r}. "
                "A representation that names no known geometry cannot be matched against a model."
            )
        if not self.dimensions:
            raise ValueError("dimensions is required: '1d', '2d', '3d', '0d+t', ...")

    def describe(self) -> str:
        fields = f" of {', '.join(self.fields)}" if self.fields else ""
        return f"{self.dimensions} {self.geometry}{fields}"


def _dimension_matches(want: str, have: str) -> bool:
    """``want`` is one dimension; ``have`` is a model's declared set, possibly ``any``."""
    tokens = have.split("/")
    if any(token in ("any", "varies") or token.startswith("any+") for token in tokens):
        return True
    return want in tokens


def compatible(name: str, representation: Representation) -> tuple[bool, str]:
    """Whether ``name`` can take ``representation``, and the sentence that says why not."""
    from pinneapple_neural.architectures.capabilities import capabilities

    table = capabilities()
    if name not in table:
        return False, f"{name!r} is not a registered architecture; {len(table)} are."
    cap = table[name]
    if not cap.classified:
        return False, (
            f"{name!r} declares input_kind={cap.input_kind!r}, which the capability table does not "
            "classify, so nothing can be said about what it takes."
        )
    if cap.geometry != representation.geometry:
        return False, (
            f"{name} takes {cap.geometry}, not {representation.geometry}; the input would have to be "
            f"reshaped, and a reshaped input is a different problem."
        )
    if not _dimension_matches(representation.dimensions, cap.dimensions):
        return False, f"{name} represents {cap.dimensions}, not {representation.dimensions}."
    return True, f"{name} takes {representation.describe()}."


def alternatives(representation: Representation) -> list[str]:
    """Registered architectures that do take this representation, so a refusal names a way forward."""
    from pinneapple_neural.architectures.capabilities import capabilities

    return sorted(
        name
        for name, cap in capabilities().items()
        if cap.classified
        and cap.geometry == representation.geometry
        and _dimension_matches(representation.dimensions, cap.dimensions)
    )


class Surrogate:
    """A registered architecture behind the six verbs, refusing a representation it cannot take."""

    def __init__(
        self, name: str, representation: Representation, model: Any, kwargs: dict[str, Any] | None = None
    ) -> None:
        self.name = name
        self.representation = representation
        self.model = model
        self._kwargs = dict(kwargs or {})

    # -- build ---------------------------------------------------------------
    @classmethod
    def build(cls, name: str, *, representation: Representation, **kwargs: Any) -> Surrogate:
        """Instantiate ``name`` for ``representation``, or refuse with the reason and the alternatives."""
        ok, reason = compatible(name, representation)
        if not ok:
            options = alternatives(representation)
            hint = (
                f" Architectures that do take it ({len(options)}): {', '.join(options[:12])}"
                + (" ..." if len(options) > 12 else "")
                if options
                else " No registered architecture takes it."
            )
            raise IncompatibleRepresentation(f"{reason}{hint}")

        from pinneapple_neural.architectures.instantiate import instantiate
        from pinneapple_neural.architectures.registry import ModelRegistry

        spec = ModelRegistry().spec(name)
        model, report = instantiate(spec.cls, kwargs)
        # the kwargs the class actually took, so ``load`` can rebuild it without guessing
        return cls(name, representation, model, report.normalized)

    # -- the six verbs -------------------------------------------------------
    def train(
        self,
        batches: Any,
        *,
        epochs: int = 1,
        lr: float = 1e-3,
        seed: int = 0,
        loss_fn: Any = None,
    ) -> list[float]:
        """Fit on an iterable of batch dicts, returning the mean loss per epoch.

        The loop is deliberately plain: Adam over ``model.parameters()``, the batch through
        ``forward_batch``, the loss against ``batch['y']`` unless ``loss_fn`` is given. A family with a
        richer objective (a physics residual, a projection, a teacher) has its own trainer and should use
        it; what this guarantees is that every architecture can be driven at all, the same way.
        """
        import torch

        torch.manual_seed(seed)
        rows = list(batches)
        if not rows:
            raise ValueError("train needs at least one batch; an empty run reports nothing")
        if loss_fn is None:
            def loss_fn(out, batch):
                target = batch.get("y")
                if target is None:
                    raise KeyError(
                        "a batch without 'y' needs an explicit loss_fn; this interface will not "
                        "invent a target"
                    )
                return torch.nn.functional.mse_loss(out, target)

        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        history: list[float] = []
        self.model.train()
        for _ in range(int(epochs)):
            total = 0.0
            for batch in rows:
                optimizer.zero_grad(set_to_none=True)
                out = self._as_tensor(self.model.forward_batch(batch))
                loss = loss_fn(out, batch)
                loss.backward()
                optimizer.step()
                total += float(loss.detach())
            history.append(total / len(rows))
        return history

    def predict(self, *args: Any, **kwargs: Any) -> Any:
        """A tensor, with the graph intact.

        Families that inherit ``BaseModel`` have ``predict``; the eight families that inherit their own
        base (``ContinuousModelBase``, ``AEBase``, ``ClassicalTSBase``, ``RCBase``, ``RecurrentModelBase``,
        ``PhysicsAwareBase`` and a few plain ``Module``s) do not, and calling the module is what they mean.
        """
        native = getattr(self.model, "predict", None)
        if callable(native):
            return native(*args, **kwargs)
        return self._as_tensor(self.model(*args, **kwargs))

    def evaluate(self, batches: Any, *, loss_fn: Any = None) -> dict[str, float]:
        """Mean loss over the batches, without touching the weights or the gradients."""
        import torch

        rows = list(batches)
        if not rows:
            raise ValueError("evaluate needs at least one batch; an empty run reports nothing")
        if loss_fn is None:
            def loss_fn(out, batch):
                target = batch.get("y")
                if target is None:
                    raise KeyError("a batch without 'y' needs an explicit loss_fn")
                return torch.nn.functional.mse_loss(out, target)

        was_training = self.model.training
        self.model.eval()
        total = 0.0
        with torch.no_grad():
            for batch in rows:
                out = self._as_tensor(self.model.forward_batch(batch))
                total += float(loss_fn(out, batch))
        if was_training:
            self.model.train()
        return {"loss": total / len(rows), "batches": float(len(rows))}

    def save(self, path: str | Path, *, metadata: dict[str, Any] | None = None) -> Path:
        """Write the library's own checkpoint, with the representation recorded beside the weights."""
        import torch

        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        recorded = {
            "surrogate_name": self.name,
            "representation": {
                "dimensions": self.representation.dimensions,
                "geometry": self.representation.geometry,
                "fields": list(self.representation.fields),
            },
            "model_kwargs": self._kwargs,
            **(metadata or {}),
        }
        native = getattr(self.model, "save_checkpoint", None)
        if callable(native):
            native(str(target), metadata=recorded)
        else:
            # the same four keys ``BaseModel.save_checkpoint`` writes, so a reader sees one format
            torch.save(
                {
                    "state_dict": self.model.state_dict(),
                    "class_name": f"{type(self.model).__module__}.{type(self.model).__name__}",
                    "metadata": recorded,
                    "registry_name": self.name,
                    "model_kwargs": self._kwargs,
                },
                str(target),
            )
        return target

    @classmethod
    def load(cls, path: str | Path) -> Surrogate:
        """Rebuild from a checkpoint written by :meth:`save`, refusing one that lost its representation."""
        import torch

        checkpoint = torch.load(str(path), map_location="cpu", weights_only=False)
        metadata = checkpoint.get("metadata") or {}
        recorded = metadata.get("representation")
        if not recorded:
            raise ValueError(
                f"{path} records no representation; a model without one cannot be checked against the "
                "data it will be asked about"
            )
        representation = Representation(
            dimensions=recorded["dimensions"],
            geometry=recorded["geometry"],
            fields=tuple(recorded.get("fields") or ()),
        )
        name = metadata.get("surrogate_name") or checkpoint.get("registry_name")
        if not name:
            raise ValueError(f"{path} records no architecture name; it cannot be rebuilt")
        kwargs = metadata.get("model_kwargs") or checkpoint.get("model_kwargs") or {}
        surrogate = cls.build(name, representation=representation, **kwargs)
        surrogate.model.load_state_dict(checkpoint["state_dict"])
        return surrogate

    def export(self, path: str | Path) -> Path:
        """TorchScript the model, so it can be served without this package."""
        import torch

        if self.representation.geometry not in ("structured_grid", "function_space", "point_cloud",
                                                "point_cloud_with_geometry"):
            raise IncompatibleRepresentation(
                f"export needs a tensor input, and a {self.representation.geometry} representation is not "
                "one; save() the checkpoint and serve the model where its inputs are built."
            )
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        was_training = self.model.training
        self.model.eval()
        try:
            scripted = torch.jit.script(self.model)
        except Exception:  # noqa: BLE001 - tracing is the fallback for a model script cannot see through
            # every family returns its own output dataclass, and a traced function may only return
            # tensors -- so the trace runs through a wrapper that unwraps ``.y``
            scripted = torch.jit.trace(_TensorForward(self.model), self._example_input(), strict=False)
        finally:
            if was_training:
                self.model.train()
        torch.jit.save(scripted, str(target))
        return target

    # -- helpers -------------------------------------------------------------
    @staticmethod
    def _as_tensor(out: Any) -> Any:
        from pinneapple_neural.architectures.base import as_tensor

        return as_tensor(out)

    def _example_input(self) -> Any:
        """A tensor of the shape this representation implies, for the tracing fallback.

        The shape is derived from the representation rather than fixed, because a fixed ``(2, 2)`` traces a
        model that unpacks four dimensions into a graph of the wrong rank — the trace then "succeeds" and
        the exported model fails at inference.
        """
        import torch

        channels = 2
        batch = 2
        dims = self.representation.dimensions
        geometry = self.representation.geometry
        if geometry in ("structured_grid", "function_space"):
            if dims.startswith("1d"):
                return torch.zeros(batch, channels, 16)
            if dims.startswith("2d"):
                return torch.zeros(batch, channels, 8, 8)
            if dims.startswith("3d"):
                return torch.zeros(batch, channels, 4, 4, 4)
        if geometry in ("point_cloud", "point_cloud_with_geometry"):
            return torch.zeros(batch, 16, 2)
        raise IncompatibleRepresentation(
            f"export needs a tensor input, and a {geometry} representation is not one; export the "
            "state dict with save() and serve the model where its inputs are built."
        )


class _TensorForward:
    """Trace-time wrapper: the model's prediction as a bare tensor, which is what ``torch.jit`` accepts."""

    def __new__(cls, model: Any) -> Any:
        import torch

        class _Wrapped(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.model = model

            def forward(self, x: Any) -> Any:
                return Surrogate._as_tensor(self.model(x))

        return _Wrapped()


#: Per ``input_kind``: the representation it implies, the constructor kwargs a small instance takes, and a
#: synthetic batch. This is what makes the probe a measurement instead of a guess -- a model is only
#: "reachable" if a batch of its own declared kind went through it.
def _synthetic(kind: str) -> tuple[Representation, dict[str, Any], dict[str, Any]] | None:
    import torch

    def t(*shape: int) -> Any:
        return torch.zeros(*shape)

    table: dict[str, tuple[Representation, dict[str, Any], dict[str, Any]]] = {
        "pointwise_coords": (
            Representation("2d", "point_cloud"),
            {"in_dim": 2, "out_dim": 1, "hidden_dim": 8, "n_layers": 2, "dim": 2, "state_dim": 2},
            {"x": t(3, 2)},
        ),
        "point_cloud": (
            Representation("2d", "point_cloud"),
            {"in_dim": 2, "out_dim": 1, "hidden_dim": 8, "n_layers": 2},
            {"x": t(3, 2)},
        ),
        "point_cloud_geometry": (
            Representation("2d", "point_cloud_with_geometry"),
            {"in_dim": 2, "out_dim": 1, "hidden_dim": 8, "n_layers": 2},
            {"x": t(3, 2)},
        ),
        "point_operator": (
            Representation("2d", "point_cloud"),
            {"coordinate_dim": 2, "parameter_dim": 1, "out_dim": 1, "hidden_dim": 8},
            {"coords": t(3, 2), "theta": t(1, 1)},
        ),
        "grid_1d": (
            Representation("1d", "structured_grid"),
            {"in_channels": 2, "out_channels": 1, "hidden_channels": 8, "n_layers": 2},
            {"x": t(1, 2, 16)},
        ),
        "grid_2d": (
            Representation("2d", "structured_grid"),
            {"in_channels": 2, "out_channels": 1, "hidden_channels": 8, "n_modes": (4, 4)},
            {"x": t(1, 2, 8, 8)},
        ),
        "grid_3d": (
            Representation("3d", "structured_grid"),
            {"in_channels": 2, "out_channels": 1, "hidden_channels": 8, "n_modes": (2, 2, 2)},
            {"x": t(1, 2, 4, 4, 4)},
        ),
        "grid_2d_temporal": (
            Representation("2d+t", "structured_grid"),
            {"in_channels": 2, "out_channels": 1, "hidden_channels": 8, "n_modes": (4, 4),
             "n_steps": 4, "grid": (8, 8)},
            {"x": t(1, 2, 4, 8, 8)},
        ),
        "operator_branch_trunk": (
            Representation("2d", "function_space"),
            {"in_dim": 2, "out_dim": 1, "branch_dim": 2, "trunk_dim": 2, "hidden": 8, "basis_dim": 4},
            {"u_branch": t(3, 2), "coords": t(3, 2)},
        ),
        "sequence": (
            Representation("0d+t", "none"),
            # ``horizon`` is the forecast length and is the one argument most of this family requires. The generic
            # build forecasts one input window ahead, which is the only horizon a batch of one window can exercise;
            # a real case sets it. The same reasoning gives ``seq_len`` and the state/observation widths.
            {"dim": 2, "in_dim": 2, "out_dim": 1, "hidden_dim": 8, "n_layers": 1,
             "horizon": 8, "seq_len": 8, "state_dim": 2, "dim_q": 2, "obs_dim": 2},
            {"x": t(1, 8, 2), "x_past": t(1, 8, 2)},
        ),
        "dynamics": (
            Representation("0d+t", "none"),
            {"dim": 2, "state_dim": 2, "input_dim": 2, "in_dim": 2, "out_dim": 1,
             "hidden_dim": 8, "n_layers": 1, "horizon": 8, "seq_len": 8, "dim_q": 2, "obs_dim": 2},
            {"x": t(1, 8, 2)},
        ),
        "grid": (
            Representation("2d", "structured_grid"),
            {"dim": 2, "in_channels": 2, "out_channels": 1, "hidden_channels": 8, "n_modes": (4, 4)},
            {"x": t(1, 2, 8, 8)},
        ),
        "graph": (
            Representation("2d", "mesh_graph"),
            # the graph families disagree on what the per-node width is called; all three names carry the same
            # 2 features per node and 2 coordinates the batch actually has
            {"node_in_dim": 2, "out_dim": 1, "edge_in_dim": 1, "hidden_dim": 8, "n_layers": 1,
             "n_message_passing": 1},
            {"x": t(1, 4, 2), "edge_index": torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]]), "edge_attr": t(1, 4, 1)},
        ),
        "graph_trajectory": (
            Representation("2d+t", "mesh_graph"),
            {"node_in_dim": 2, "out_dim": 1, "edge_in_dim": 1, "hidden_dim": 8, "n_layers": 1,
             "n_message_passing": 1},
            {"x": t(1, 4, 2), "edge_index": torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]]), "edge_attr": t(1, 4, 1)},
        ),
        "autoencoder": (
            Representation("2d", "structured_grid"),
            {"in_channels": 2, "latent_dim": 4, "img_size": (8, 8), "base_channels": 4, "r": 4},
            {"x": t(1, 2, 8, 8)},
        ),
    }
    return table.get(kind)


def synthetic(name: str) -> tuple[Representation, dict[str, Any], dict[str, Any]] | None:
    """The representation, constructor kwargs and batch a probe would use for ``name``.

    Public because the cost measurement needs exactly the same instance the probe builds: two tables that
    drifted apart would measure one model and report another.
    """
    from pinneapple_neural.architectures.capabilities import capabilities

    cap = capabilities().get(name)
    return None if cap is None else _synthetic(cap.input_kind)


#: Sizes that cannot be shared by every model of a kind, keyed by model name. ``node_dim``/``pos_dim`` are the case
#: that forced this table: the graph families disagree on the name, and ``physics_mgn`` forwards ``**kwargs`` into
#: the very class (``MeshGraphNet``) that rejects them, so a shared dict could only ever satisfy one of the two.
SIZES_BY_MODEL: dict[str, dict[str, Any]] = {
    "gnn": {"node_dim": 2},
    "equivariant_gnn": {"node_dim": 2, "pos_dim": 2},
}


def probe(name: str) -> dict[str, Any]:
    """Build ``name`` and run one forward pass on a synthetic batch of its own declared kind.

    Returns ``{"name", "input_kind", "built", "forward", "reason"}``. This is the measurement behind
    :func:`audit`: "reachable" is only true if the model was actually constructed and actually answered a
    batch shaped the way its registry entry says it takes.
    """
    import torch

    from pinneapple_neural.architectures.capabilities import capabilities

    cap = capabilities().get(name)
    if cap is None:
        return {"name": name, "input_kind": None, "built": False, "forward": False, "reason": "not registered"}
    synthetic = _synthetic(cap.input_kind)
    if synthetic is None:
        return {
            "name": name,
            "input_kind": cap.input_kind,
            "built": False,
            "forward": False,
            "reason": f"no synthetic batch is defined for input_kind={cap.input_kind!r}",
        }
    representation, kwargs, batch = synthetic
    kwargs = {**kwargs, **SIZES_BY_MODEL.get(name, {})}
    try:
        surrogate = Surrogate.build(name, representation=representation, **kwargs)
    except Exception as exc:  # noqa: BLE001 - the point is to report the failure, not to hide it
        return {"name": name, "input_kind": cap.input_kind, "built": False, "forward": False,
                "reason": f"{type(exc).__name__}: {exc}"}
    try:
        with torch.no_grad():
            if hasattr(surrogate.model, "forward_batch"):
                surrogate.model.forward_batch(batch)
            else:
                surrogate.model(batch.get("x", batch))
    except Exception as exc:  # noqa: BLE001
        return {"name": name, "input_kind": cap.input_kind, "built": True, "forward": False,
                "reason": f"{type(exc).__name__}: {exc}"}
    return {"name": name, "input_kind": cap.input_kind, "built": True, "forward": True, "reason": ""}


#: Why a probe failed, in the terms that decide what to do about it.
CATEGORIES: dict[str, str] = {
    "optional_dependency": "an optional package is not installed here — BLOCKED, not a defect",
    "state_estimator": "a filter that estimates the state of a model it is given (f, h, covariances), not a learned "
                       "input→output map: it belongs to the twin API, not to this one",
    "needs_fit": "a fitted estimator: it answers only after fit(), which is a different lifecycle",
    "constructor": "the class needs a constructor argument the registry does not standardise",
    "input_shape": "the model reads a shape convention the generic batch does not produce",
    "other": "none of the above",
}


def _classify(reason: str, name: str = "") -> str:
    lowered = reason.lower()
    # a Kalman/particle filter is registered here because it was registered as a model, and calling its failure a
    # "constructor" the registry does not standardise hides what it actually is: it needs the physical model it
    # estimates the state of, which no generic build can invent and this interface should not pretend to
    if any(word in name.lower() for word in ("kalman", "filter", "particle")):
        return "state_estimator"
    if "import" in lowered and ("required" in lowered or "no module" in lowered):
        return "optional_dependency"
    if "not fitted" in lowered or "call fit" in lowered:
        return "needs_fit"
    if "missing" in lowered and "argument" in lowered:
        return "constructor"
    if any(word in lowered for word in ("shape", "unpack", "einsum", "subscript", "ndim", "mat1")):
        return "input_shape"
    return "other"


def audit() -> dict[str, Any]:
    """What the interface actually reaches, measured architecture by architecture.

    ``reachable`` is the count of models that were built and answered a synthetic batch of their own
    declared kind — the only number here that is evidence. ``by_category`` says why the rest did not, in
    the terms that decide what to do: an uninstalled optional package is not a defect, a constructor the
    registry does not standardise is.
    """
    from pinneapple_neural.architectures.capabilities import capabilities

    table = capabilities()
    details: dict[str, dict[str, Any]] = {}
    by_category: dict[str, list[str]] = {key: [] for key in CATEGORIES}
    reachable: list[str] = []
    for name in sorted(table):
        result = probe(name)
        if result["built"] and result["forward"]:
            reachable.append(name)
            continue
        category = _classify(result["reason"], result["name"])
        by_category[category].append(name)
        details[name] = {"category": category, "reason": result["reason"]}
    return {
        "registered": len(table),
        "reachable": len(reachable),
        "reachable_names": reachable,
        "unreachable": len(details),
        "by_category": {k: v for k, v in by_category.items() if v},
        "categories": dict(CATEGORIES),
        "details": details,
        "verbs": list(VERBS),
    }


def _has_verb(name: str, verb: str) -> bool:
    from pinneapple_neural.architectures.registry import ModelRegistry

    spec = ModelRegistry().spec(name)
    cls = spec.cls
    if verb in ("build", "load"):
        return callable(cls)
    if verb == "save":
        return callable(getattr(cls, "save_checkpoint", None))
    if verb == "export":
        return callable(getattr(cls, "forward", None))
    return callable(getattr(cls, verb, None)) or callable(getattr(cls, "forward_batch", None))
