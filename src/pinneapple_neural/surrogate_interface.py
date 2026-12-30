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

import contextlib
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from numbers import Real
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    import torch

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

#: How far a traced file may sit from the eager model on the same input, absolute, before the trace is called a
#: failure. The two run the same ops, so the distance is float noise; the tolerance is there to say that out loud
#: rather than to allow a different answer.
_TRACE_AGREEMENT = 1e-5


class IncompatibleRepresentation(TypeError):
    """The model cannot take this data, and reshaping the data would answer a different question."""


class NothingToTrain(TypeError):
    """The model has nothing a training step could move: no parameter and no ``fit``.

    A Kalman filter is the case this exists for — it filters the data it is given, and calling that training would be
    a word with no operation behind it.
    """


class TrainingCancelled(Exception):
    """Raise from either epoch callback to stop a fit before validation or selection."""


class EpochControlError(ValueError):
    """A requested fit or restored history cannot support epoch control."""


class EpochControl(Protocol):
    """Caller-owned state for one Adam fit. Both callbacks run synchronously.

    The controller owns checkpoint identity, storage and any scheduler or RNG state.
    Raise TrainingCancelled after saving the last complete epoch to interrupt the fit.
    """

    def restore(self, model: torch.nn.Module, optimizer: torch.optim.Adam) -> Sequence[float]:
        """Restore in place after seeding. Return one mean loss per completed epoch, or []."""
        ...

    def after_epoch(self, history: tuple[float, ...]) -> None:
        """Receive a snapshot of all completed epochs, including restored ones, before scoring."""
        ...


def _restored_history(losses: Sequence[float], epochs: int) -> list[float]:
    """Keep the caller's checkpoint separate from the history updated by the training loop."""
    if not isinstance(losses, Sequence) or isinstance(losses, (str, bytes)):
        raise EpochControlError("restore must return a sequence of epoch losses")
    if len(losses) > epochs:
        raise EpochControlError("checkpoint exceeds the epoch budget")
    if any(not isinstance(x, Real) or isinstance(x, bool) or not math.isfinite(x) for x in losses):
        raise EpochControlError("restore must return finite epoch losses")
    return list(losses)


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
        weight_decay: float = 0.0,
        budget_seconds: float | None = None,
        epoch_control: EpochControl | None = None,
    ) -> list[float]:
        """Fit on an iterable of batch dicts, returning the mean loss per epoch.

        The loop is deliberately plain: Adam over ``model.parameters()``, the batch through the model's own forward,
        the loss against ``batch['y']`` unless ``loss_fn`` is given. A family with a richer objective (a physics
        residual, a projection, a teacher) has its own trainer and should use it; what this guarantees is that every
        architecture can be driven at all, the same way.

        A model whose parameters are *solved* rather than descended — a projection (POD, DMD, SINDy), a random-feature
        learner (ELM, ESN), an ARIMA — is trained by calling its own ``fit``, and this returns an **empty** history,
        because reporting a number per epoch for a step that has no epochs would be inventing one. A model with
        neither a parameter nor a ``fit`` — a Kalman filter — is refused with that reason instead.

        With ``epoch_control``, ``epochs`` is the total target, including restored epochs.
        The loop calls ``restore`` once before the first step and ``after_epoch`` only for
        newly completed epochs, including the last. A fully restored history needs no steps.
        Non-finite newly computed losses are rejected without checkpointing the epoch.
        Only a fixed-length Adam fit supports this contract.
        """
        import time

        import torch

        if hasattr(self.model, "_pinneapple_standardize"):
            raise ValueError("Use pp.surrogate.fit on a FieldDataset to refit a field-trained surrogate")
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

        if epoch_control is not None:
            if budget_seconds is not None or type(epochs) is not int or epochs < 1:
                raise EpochControlError("epoch_control requires a fixed positive epoch budget")
            if not all(
                callable(getattr(epoch_control, name, None)) for name in ("restore", "after_epoch")
            ):
                raise EpochControlError("epoch_control requires restore and after_epoch callbacks")
            parameters = getattr(self.model, "parameters", None)
            if not callable(parameters) or not any(p.requires_grad and p.numel() for p in parameters()):
                raise EpochControlError(
                    f"epoch_control requires Adam, but {self.name} has no trainable parameters"
                )
        elif _fits_only(self.model):
            for batch in rows:
                _call(self.model, batch, "fit")
            return []
        try:
            optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        except ValueError as exc:
            if epoch_control is not None:
                raise EpochControlError(f"epoch_control could not construct Adam ({exc})") from exc
            return self._fit_instead(rows, "the model has no trainable parameters")
        history: list[float] = []
        self.model.train()
        if epoch_control is not None:
            history = _restored_history(epoch_control.restore(self.model, optimizer), epochs)
        started = time.perf_counter()
        for _ in range(len(history), int(epochs)):
            total = 0.0
            for batch in rows:
                optimizer.zero_grad(set_to_none=True)
                out = self._as_tensor(_call(self.model, batch))
                loss = loss_fn(out, batch)
                if epoch_control is not None:
                    if not getattr(loss, "requires_grad", False):
                        raise EpochControlError("epoch_control requires a differentiable Adam loss")
                    batch_loss = float(loss.detach())
                    if not math.isfinite(batch_loss):
                        raise EpochControlError("epoch_control requires finite Adam losses")
                elif not loss.requires_grad:
                    return self._fit_instead(rows, "the loss does not depend on a trainable parameter")
                loss.backward()
                if epoch_control is not None and not any(
                    p.grad is not None for p in self.model.parameters()
                ):
                    raise EpochControlError("epoch_control requires a loss connected to Adam parameters")
                optimizer.step()
                total += batch_loss if epoch_control is not None else float(loss.detach())
            mean_loss = total / len(rows)
            if epoch_control is not None and not math.isfinite(mean_loss):
                raise EpochControlError("epoch_control requires finite epoch losses")
            history.append(mean_loss)
            if epoch_control is not None:
                epoch_control.after_epoch(tuple(history))
            if budget_seconds is not None and time.perf_counter() - started >= budget_seconds:
                break
        return history

    def _fit_instead(self, rows: list[Any], why: str) -> list[float]:
        """Train a model whose parameters are *computed* rather than descended, by calling its own ``fit``.

        An ARIMA, an ELM, an ESN, a Koopman operator: the matrix that makes them work is solved from the data, so
        gradient descent has nothing to move. ``fit`` is the step that produces it, and the history is empty because
        there are no epochs to report — returning a number per epoch would be inventing a curve.
        """
        if not callable(getattr(self.model, "fit", None)):
            raise NothingToTrain(
                f"{self.name} cannot be trained: {why}, and it has no fit() either. A filter is not fitted and not "
                "descended; it filters the data it is given."
            )
        for batch in rows:
            _call(self.model, batch, "fit")
        return []

    def predict(self, *args: Any, **kwargs: Any) -> Any:
        """A tensor, with the graph intact.

        Called with one batch dict — the library's own convention — this takes the same path training takes, so a
        model whose forward names its arguments (``y0`` and ``t``, ``u`` and ``coords``) can be predicted from a batch
        instead of only from a positional call. Called with tensors, it uses the family's own ``predict`` when it has
        one: the eight families that inherit their own base (``ContinuousModelBase``, ``AEBase``, ``ClassicalTSBase``,
        ``RCBase``, ``RecurrentModelBase``, ``PhysicsAwareBase`` and a few plain ``Module``s) do not.
        """
        if hasattr(self.model, "_pinneapple_standardize"):
            if len(args) != 1 or not isinstance(args[0], dict) or kwargs:
                raise TypeError("FieldDataset-trained surrogates predict from a batch dict (x, extra, mask)")
            from pinneapple_arena.fieldbench.trainer import predict_field_batch

            return predict_field_batch(self.model, args[0])
        if len(args) == 1 and isinstance(args[0], dict) and not kwargs:
            return self._as_tensor(_call(self.model, args[0]))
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
        try:
            total = self._sum_loss(rows, loss_fn, grad=False)
        except RuntimeError as exc:
            # a model that differentiates its own forward (Hamiltonian, symplectic) needs the graph it switches off;
            # retried rather than made a rule, because switching it off is what keeps evaluation off the weights
            if "require grad" not in str(exc):
                raise
            total = self._sum_loss(rows, loss_fn, grad=True)
        if was_training:
            self.model.train()
        return {"loss": total / len(rows), "batches": float(len(rows))}

    def _sum_loss(self, rows: list[Any], loss_fn: Any, *, grad: bool) -> float:
        """The summed loss over ``rows``, with the graph either switched off or kept for the model's own derivative."""
        import torch

        total = 0.0
        context = torch.enable_grad() if grad else torch.no_grad()
        with context:
            for batch in rows:
                out = self.predict(_differentiable(batch) if grad else batch)
                total += float(loss_fn(out, batch))
        return total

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
            # a fitted estimator's flag is not a tensor: without it the loaded model holds the tensors and still
            # refuses to answer, which is a load that lies
            "fitted": bool(getattr(self.model, "_fitted", False)),
            **(metadata or {}),
        }
        if hasattr(self.model, "_pinneapple_standardize"):
            stats = self.model._pinneapple_standardize
            recorded["fieldbench_standardize"] = None if stats is None else {k: v.tolist() for k, v in stats.items()}
            recorded["fieldbench_contract"] = getattr(self, "field_metadata", {})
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
        state = checkpoint["state_dict"]
        try:
            surrogate.model.load_state_dict(state)
            from pinneapple_neural.architectures.base import recover_fitted_state

            recover_fitted_state(surrogate.model, [], metadata.get("fitted"))
        except RuntimeError:
            # a fitted estimator (POD, DMD, a SINDy library) does not hold its tensors at the size the file records:
            # it grows them when it is fitted, and a freshly built one is a placeholder. restore_state assigns them by
            # name, and anything it cannot place is an error here rather than a weight dropped in silence.
            from pinneapple_neural.architectures.base import restore_state

            unplaced = restore_state(surrogate.model, state, fitted=metadata.get("fitted"))
            restored = surrogate.model.state_dict()
            resized = sorted(key for key, value in state.items()
                             if key in restored and tuple(restored[key].shape) != tuple(value.shape))
            if unplaced or resized:
                raise ValueError(
                    f"{path} carries tensors this build of {name} cannot hold (unplaced: {unplaced[:5]}, "
                    f"wrong shape: {resized[:5]}); the checkpoint and the constructor kwargs disagree"
                ) from None
        if "fieldbench_standardize" in metadata:
            import numpy as np

            stats = metadata["fieldbench_standardize"]
            surrogate.model._pinneapple_standardize = (
                None if stats is None else {k: np.asarray(v, dtype=np.float32) for k, v in stats.items()}
            )
            surrogate.field_metadata = metadata.get("fieldbench_contract", {})
        return surrogate

    def export(self, path: str | Path) -> Path:
        """TorchScript the model, so it can be served without this package.

        Scripting is tried first and tracing second, and a trace is kept only once it has answered the model's own
        canonical input the way the model does (:meth:`_answers_canonical_input`): a file that is writable but answers
        a different function is worse than a refusal, because it fails at the far end where nobody is looking.
        """
        import torch

        if hasattr(self.model, "_pinneapple_standardize"):
            raise IncompatibleRepresentation("FieldDataset checkpoints include preprocessing; use save/load, not raw network export")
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
        failures: list[str] = []
        try:
            try:
                scripted = torch.jit.script(self.model)
            except Exception as exc:  # noqa: BLE001 - tracing is the fallback for a model script cannot see through
                failures.append(f"script: {type(exc).__name__}: {exc}")
                scripted = self._traced(failures)
        finally:
            if was_training:
                self.model.train()
        torch.jit.save(scripted, str(target))
        return target

    # -- helpers -------------------------------------------------------------
    def _traced(self, failures: list[str]) -> Any:
        """Trace the model, trying each input shape it might read, and collect why each attempt failed.

        Every family returns its own output dataclass and a traced function may only return tensors, so the trace runs
        through a wrapper that unwraps the prediction. The input is the part that varies: the representation says what
        shape *the data* is, the canonical batch says what shape *this architecture* reads, and a dual-input operator
        reads several tensors at once — three attempts, each one a shape the interface can defend.

        All three run inside :func:`_deterministic_tracing`, so the graph a model records does not depend on the grad
        mode ``torch.jit.trace`` happens to be called in, and each result is held to the model's own canonical input
        by :meth:`_answers_canonical_input`: a trace bakes the branch the model took for the example it was handed, so
        a file that cannot answer the shape the interface itself calls the model with is a file that answers a
        different function, and it is reported as that attempt failing rather than returned.
        """
        attempts: list[tuple[str, Any]] = [
            ("traced with the representation's input", lambda: self._traced_on(self._example_input())),
            ("traced with the canonical batch's tensor", lambda: self._traced_on(self._canonical_input())),
            ("traced with the whole canonical call", self._traced_call),
        ]
        with _deterministic_tracing():
            for label, attempt in attempts:
                try:
                    return attempt()
                except Exception as exc:  # noqa: BLE001 - all of them reported below
                    failures.append(f"{label}: {type(exc).__name__}: {exc}")
        raise RuntimeError("export failed — " + " | ".join(failures))

    def _traced_on(self, example: Any) -> Any:
        """Trace the model over one tensor, keeping the file only if it answers the model's canonical input."""
        import torch

        traced = torch.jit.trace(_TensorForward(self.model), example, strict=False)
        self._answers_canonical_input(traced)
        return traced

    def _traced_call(self) -> Any:
        """Trace the model over every tensor its ``forward`` names, which is what a dual-input operator needs."""
        import torch

        values, keywords = self._canonical_arguments()
        traced = torch.jit.trace(_TensorForward(self.model, keywords), tuple(values), strict=False)
        self._answers_canonical_input(traced, values, keywords)
        return traced

    def _answers_canonical_input(
        self, traced: Any, values: list[Any] | None = None, keywords: list[str] | None = None
    ) -> None:
        """Raise unless ``traced`` answers what the model answers on the model's own canonical batch.

        A trace records the branch the model took for the example in front of it: PINNsFormer takes ``(N, in_dim)``
        and ``(N, k, in_dim)`` and branches on the rank, so a file traced on the second shape answers nothing at the
        first, which is the shape this interface calls the model with. There is no way to see that from the trace's
        success, so the two answers are compared. When the model cannot answer its own canonical batch the comparison
        proves nothing and the attempt stands; when the file cannot, that is the defect being reported.

        The two calls are made from the same seed, and the caller's generator state is put back afterwards: a model
        that samples — a VAE draws its latent in ``forward`` — answers a different number on every call, and two
        different draws are not evidence of anything.
        """
        import torch

        if values is None:
            try:
                values = [self._canonical_input()]
            except IncompatibleRepresentation:
                return
        names = list(keywords or ())
        head = values[: len(values) - len(names)]
        keyword_arguments = dict(zip(names, values[len(head):], strict=True))
        generator = torch.random.get_rng_state()
        try:
            torch.manual_seed(0)
            try:
                with torch.enable_grad():
                    eager = self._as_tensor(self.model(*head, **keyword_arguments)).detach()
            except Exception:  # noqa: BLE001 - a model that cannot answer its own batch gives nothing to compare
                return
            torch.manual_seed(0)
            try:
                written = self._as_tensor(traced(*values)).detach()
            except Exception as exc:  # noqa: BLE001 - a file that refuses that batch is the thing being caught
                raise RuntimeError(
                    f"the traced file cannot answer the canonical input {tuple(values[0].shape)}: "
                    f"{type(exc).__name__}: {exc}") from None
        finally:
            torch.random.set_rng_state(generator)
        if tuple(written.shape) != tuple(eager.shape):
            raise RuntimeError(
                f"the traced file answers {tuple(written.shape)} where the model answers {tuple(eager.shape)}")
        if not torch.allclose(written, eager, atol=_TRACE_AGREEMENT, rtol=1e-4):
            raise RuntimeError(
                f"the traced file differs from the model by {float((written - eager).abs().max()):.2e} on the "
                "canonical input; a file that answers a different function is worse than no file")

    def _canonical_arguments(self) -> tuple[list[Any], list[str]]:
        """The canonical call's tensors, and which of ``forward``'s parameters they are keyword-only for."""
        import inspect

        import torch

        _, batch = canonical(self.name)
        values: list[Any] = []
        keywords: list[str] = []
        for name, parameter in inspect.signature(self.model.forward).parameters.items():
            if name == "self" or parameter.kind is inspect.Parameter.VAR_KEYWORD:
                continue
            if parameter.kind is inspect.Parameter.VAR_POSITIONAL:
                values.extend(batch.get("_inputs", []))
                continue
            if parameter.default is not inspect.Parameter.empty:
                continue                 # the same minimal call ``_call`` makes first, so the trace matches it
            value = _argument(name, batch)
            if not isinstance(value, torch.Tensor):
                raise IncompatibleRepresentation(
                    f"export needs a tensor input for every argument {self.name}.forward takes, and {name!r} "
                    "is not one; save() the checkpoint and serve the model where its inputs are built."
                )
            values.append(value)
            if parameter.kind is inspect.Parameter.KEYWORD_ONLY:
                keywords.append(name)
        return values, keywords

    @staticmethod
    def _as_tensor(out: Any) -> Any:
        from pinneapple_neural.architectures.base import as_tensor

        return as_tensor(out)

    def _canonical_input(self) -> Any:
        """The first tensor of this architecture's canonical batch, for the tracing fallback."""
        import inspect

        import torch

        _, batch = canonical(self.name)
        for name, parameter in inspect.signature(self.model.forward).parameters.items():
            if parameter.kind is not inspect.Parameter.POSITIONAL_OR_KEYWORD or name not in batch:
                continue
            value = batch[name]
            if isinstance(value, torch.Tensor):
                return value              # the shape the model's own forward names, not the first one in the dict
        for value in batch.values():
            if isinstance(value, torch.Tensor):
                return value
        raise IncompatibleRepresentation(
            f"export needs a tensor input, and the canonical batch of {self.name} carries none; export the state "
            "dict with save() and serve the model where its inputs are built."
        )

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


@contextlib.contextmanager
def _deterministic_tracing() -> Any:
    """Hold the runtime's kernel choices fixed while tracing, so the recorded graph is the model and not the mode.

    ``torch.jit.trace`` runs the model twice — once to record the graph, once to check that a second run records the
    same one — and the checking run happens under ``torch.no_grad()``. ``nn.MultiheadAttention`` picks its fused
    kernel with a check that is false whenever grad is enabled and one of its weights wants a gradient, so a model
    holding an attention block records the explicit softmax path the first time and the fused path the second, and
    the check fails on two graphs that really are different. Pinning the fused path off for the length of the trace
    makes both runs record the softmax attention the model computes when it is trained, which is also the path that
    supports the second derivatives a PDE residual needs. The previous setting is restored, so tracing here changes
    nothing outside this call.
    """
    import torch

    mha = getattr(torch.backends, "mha", None)
    read, write = getattr(mha, "get_fastpath_enabled", None), getattr(mha, "set_fastpath_enabled", None)
    if not callable(read) or not callable(write):     # older torch: nothing to pin, the trace is what it is
        yield
        return
    was_enabled = read()
    write(False)
    try:
        yield
    finally:
        write(was_enabled)


class _TensorForward:
    """Trace-time wrapper: the model's prediction as a bare tensor, which is what ``torch.jit`` accepts.

    ``keywords`` names the traced positional arguments that the model declares keyword-only — ``geo_transolver`` takes
    its coordinates that way — so one positionally-traced wrapper can drive both kinds of signature.
    """

    def __new__(cls, model: Any, keywords: list[str] | None = None) -> Any:
        import torch

        names = list(keywords or ())

        class _Wrapped(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.model = model

            def forward(self, *inputs: Any) -> Any:
                if names:
                    head = inputs[: len(inputs) - len(names)]
                    return Surrogate._as_tensor(self.model(*head, **dict(zip(names, inputs[len(head):], strict=True))))
                if len(inputs) == 1:
                    return Surrogate._as_tensor(self.model(inputs[0]))
                return Surrogate._as_tensor(self.model(*inputs))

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
        "point_cloud_3d": (
            Representation("3d", "point_cloud"),
            {"extra_dim": 0, "out_dim": 1, "width": 16, "heads": 4, "patch_size": 4, "depth": 1},
            {"x": torch.rand(1, 7, 3)},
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
#: Constructor sizes the registry does not standardise, per architecture. A generic build has to choose *some* width
#: for the models whose required argument is a dimension; these are those choices, written down so the probe builds the
#: same model twice.
SIZES_BY_MODEL: dict[str, dict[str, Any]] = {
    "gnn": {"node_dim": 2},
    "equivariant_gnn": {"node_dim": 2, "pos_dim": 2},
    "graph_neural_ode": {"node_dim": 2},
    "graphcast": {"node_in": 2},
    "spatiotemporal_gnn": {"node_in": 2},
    "hamiltonian_nn": {"dim_q": 2},
    "symplectic_ode_net": {"dim_q": 2},
    "symplectic_rnn": {"dim_q": 2},
    "rom_hybrid": {"field_dim": 8},
    "xpinn": {"n_subdomains": 2},
    "latent_pinn": {"input_dim": 2, "latent_dim": 2},
    "geo_transolver": {"in_dim": 3, "pos_dim": 3, "dim": 16},
    "geotokens": {"in_dim": 3, "dim": 8, "heads": 2, "n_params": 1},
    "afno": {"in_channels": 2, "out_channels": 1, "n_modes_h": 4, "n_modes_w": 4},
    "havok": {"delays": 4},
    "var": {"dim": 2},
    # the autoencoder family: one input vector of a stated width, which every one of them reads as ``(batch, width)``
    "dense_ae": {"input_dim": 16},
    "kae": {"input_dim": 16},
    "vae": {"input_dim": 16},
    "ae_rom_hybrid": {"input_dim": 16},
    "conservation_ae": {"input_dim": 16},
    "pi_koopman_ae": {"input_dim": 16},
    "fedformer": {"in_dim": 2, "out_dim": 1, "horizon": 4, "topk_freq": 5},
    "pinn_lstm": {"in_dim": 2, "out_dim": 1, "seq_len": 8},
    "transolver_lite": {"in_dim": 2, "out_dim": 1, "d_model": 16},
    "transolver_native": {"in_dim": 2, "out_dim": 1, "dim": 16},
    "deeponet": {"branch_dim": 2, "trunk_dim": 2, "out_dim": 1},
    "multiscale_deeponet": {"branch_dim": 2, "trunk_dim": 2, "out_dim": 1},
    "gno": {"in_dim": 2, "out_dim": 1},
    "chebyshev_branch_trunk": {"n_steps": 4, "grid": (8, 8), "parameter_dim": 2, "field_dim": 2},
    "hadamard_deeponet": {"in_channels": 2, "n_steps": 4, "grid": (8, 8)},
    "pino": {"in_dim": 2},
    # Canonical smoke probes exercise the real UNO operations without constructing
    # the production-width spectral weights (which exhaust small CI workers).
    "uno": {"width_grid": 8, "levels_grid": 2, "depth_grid": 1, "modes": (4, 4),
            "width_points": 8, "levels_points": 2, "depth_points": 1, "k_points": 4},
}

#: Generic constructor kwargs a model cannot take. ``mesh_dynamics_mgn`` forwards its own ``edge_dim`` into
#: ``MeshGraphNet`` as ``edge_in_dim``, so passing the generic one as well is a duplicate keyword, not a mismatch of
#: intent: the model already decided that dimension.
DROP_BY_MODEL: dict[str, tuple[str, ...]] = {
    "mesh_dynamics_mgn": ("edge_in_dim", "node_in_dim", "out_dim"),
}


def _small_mlp(vin: int, vout: int):
    """The backbone a generic build plugs in when a model is a wrapper around one.

    A wrapper's own arithmetic is what the interface is checking; the component is the user's to choose. This is the
    smallest module that has the right width and is differentiable, and :data:`PARTS_BY_MODEL` says which models get
    it.
    """
    import torch.nn as nn

    return nn.Sequential(nn.Linear(vin, 8), nn.Tanh(), nn.Linear(8, vout))


def _small_operator():
    """A ``NeuralOperatorBase`` for the wrappers that take one (``pino``)."""
    from pinneapple_neural.architectures.neural_operators.fno import FNO2d

    return FNO2d(in_channels=2, out_channels=1, width=8, modes1=4, modes2=4, layers=1)


#: Constructor arguments that are *components* rather than sizes. The generic build supplies a small one, because a
#: wrapper cannot be exercised at all without it and the wrapper's own arithmetic is what the interface reaches.
PARTS_BY_MODEL: dict[str, dict[str, Any]] = {
    "physics_aware_neural_network": {"backbone": lambda: _small_mlp(2, 1)},
    "structure_preserving_network": {"backbone": lambda: _small_mlp(2, 2),
                                     "projector": lambda: _identity_layer()},
    "pino": {"operator": _small_operator},
    # registered into the neural registry by ``pinneapple_systems.time_series``, and a forecaster is built around its
    # configuration rather than around sizes: the config is the argument its constructor names
    "ts_fno": {"cfg": lambda: _forecast_config()},
    # the filters are built *around* a model of the system they estimate the state of. There is no generic one to
    # invent, so the probe hands them the identity in two dimensions: the arithmetic of the filter is what is under
    # test, not the physics it is given.
    "kalman_filter": {"A": lambda: _eye(), "H": lambda: _eye(),
                      "Q": lambda: _eye(0.01), "R": lambda: _eye(0.01)},
    "extended_kalman_filter": {"f": lambda: (_identity_shift), "h": lambda: _identity,
                               "Q": lambda: _eye(0.01), "R": lambda: _eye(0.01),
                               "F_jac": lambda: (_identity_jacobian), "H_jac": lambda: _identity_jacobian},
    "unscented_kalman_filter": {"f": lambda: (_identity_shift), "h": lambda: _identity,
                                "Q": lambda: _eye(0.01), "R": lambda: _eye(0.01)},
    "ensemble_kalman_filter": {"f": lambda: (_identity_shift), "h": lambda: _identity,
                               "Q": lambda: _eye(0.01), "R": lambda: _eye(0.01)},
}


def _forecast_config():
    """The configuration the time-series forecaster takes, at the smallest size its model accepts."""
    from pinneapple_systems.time_series.models.fno_forecaster import FNOForecastConfig

    return FNOForecastConfig(input_len=8, horizon=4, n_features=2, n_targets=1, width=8, modes=4, layers=1)


def _identity_layer():
    """The smallest projector: a module, so a checkpoint of the wrapped model can be written."""
    import torch.nn as nn

    return nn.Identity()


def _differentiable(batch: dict[str, Any]) -> dict[str, Any]:
    """The batch with every floating-point tensor replaced by a copy that can be differentiated.

    A Hamiltonian or symplectic model takes the derivative of its own output with respect to its input, so it needs an
    input that carries a graph. The copy is what keeps that from reaching back into the caller's tensors.
    """
    import torch

    return {
        key: (value.detach().clone().requires_grad_(True)
              if isinstance(value, torch.Tensor) and value.is_floating_point() else value)
        for key, value in batch.items()
    }


def _eye(scale: float = 1.0):
    import torch

    return torch.eye(2) * scale


def _identity(x, u=None):
    return x


def _identity_shift(x, u=None):
    return x


def _identity_jacobian(x, u=None):
    return _eye()


def _batch_override(name: str):
    """The batch for a model whose registry kind is coarser than the tensor it actually reads.

    A reduced-order model registered under an autoencoder kind reads a trajectory matrix ``(T, D)``; a point operator
    reads coordinates and a parameter vector. The override is the exact batch, named by model, and it is what makes the
    probe's "it answered" a statement about the model rather than about a reshaped guess.
    """
    import torch

    def t(*shape, dtype=None):
        return torch.zeros(*shape, dtype=dtype)

    def graph(n: int = 4, node_dim: int = 2):
        return _graph(n, node_dim)

    table = {
        # fitted estimators: the trajectory they are fitted on, and the state they are asked to advance
        "dmd": lambda: {"x": t(16, 4), "X": t(16, 4)},
        "pod": lambda: {"x": t(16, 4), "X": t(16, 4)},
        "havok": lambda: {"x": t(16, 4), "X": t(16, 4)},
        "rom_hybrid": lambda: {"x": t(4, 8, 8), "X": t(4, 8, 8)},
        "operator_inference": lambda: {"x": t(16, 4), "a": t(4, 8, 4)},
        "sindy": lambda: {"x": t(16, 4), "a": t(4, 8, 4), "dt": 0.1},
        "var": lambda: {"x": t(2, 16, 2)},
        "koopman_rom": lambda: {"x": t(4, 8, 2), "X": t(4, 8, 2)},
        "neural_rom": lambda: {"x": t(4, 8, 2), "X": t(4, 8, 2)},
        # filters read a measurement sequence
        "kalman_filter": lambda: {"y": t(2, 8, 2)},
        "extended_kalman_filter": lambda: {"y": t(2, 8, 2)},
        "unscented_kalman_filter": lambda: {"y": t(2, 8, 2)},
        "ensemble_kalman_filter": lambda: {"y": t(2, 8, 2)},
        "hybrid_rbf": lambda: {"x": t(16, 2), "y": t(16, 1)},
        # autoencoders read one flattened sample
        "dense_ae": lambda: {"x": t(2, 16)},
        "kae": lambda: {"x": t(2, 16)},
        "vae": lambda: {"x": t(2, 16)},
        "conservation_ae": lambda: {"x": t(2, 16), "x_next": t(2, 16)},
        "pi_koopman_ae": lambda: {"x": t(2, 16), "x_next": t(2, 16), "dt": 0.1},
        "ae_rom_hybrid": lambda: {"x": t(2, 16), "x_next": t(2, 16), "dt": 0.1,
                                  "x_seq": t(2, 4, 16), "dt_seq": t(2, 4)},
        "deep_uq_rom": lambda: {"x": t(4, 8, 4), "a": t(4, 8, 4), "a_true": t(4, 8, 4)},
        "afno": lambda: {"x": t(1, 8, 8, 2)},
        "ts_fno": lambda: {"x": t(2, 8, 2), "x_past": t(2, 8, 2), "x_future": t(2, 4, 2), "y": t(2, 4, 1)},
        "fedformer": lambda: {"x": t(2, 8, 2), "x_past": t(2, 8, 2), "x_future": t(2, 4, 2),
                              "y_future": t(2, 4, 2)},
        "pinn_lstm": lambda: {"x": t(8, 1), "_inputs": [t(8, 1), t(8, 1)]},
        "transolver_lite": lambda: {"x": t(2, 16, 2)},
        "transolver_native": lambda: {"x": t(2, 16, 2)},
        # continuous-time models take an initial state and the time grid they are integrated over
        "neural_ode": lambda: {"x": t(2, 2), "y0": t(2, 2)},
        "neural_sde": lambda: {"x": t(2, 2), "y0": t(2, 2)},
        "symplectic_rnn": lambda: {"x": t(2, 4), "z0": t(2, 4)},
        "hamiltonian_nn": lambda: {"x": t(3, 4), "z": t(3, 4)},
        "symplectic_ode_net": lambda: {"x": t(3, 4), "z": t(3, 4)},
        # operators: a branch sample, a trunk coordinate set, and the parameters they are conditioned on
        "deeponet": lambda: {"x": t(3, 2), "u": t(3, 2), "coords": t(3, 2)},
        "multiscale_deeponet": lambda: {"x": t(3, 2), "u": t(3, 2), "coords": t(3, 2)},
        "gno": lambda: {"x": t(3, 2), "u": t(3, 2), "coords": t(3, 2), "w": t(3, 1)},
        "cpno": lambda: {"x": t(2, 3, 2), "coords": t(2, 3, 2), "theta": t(1, 1)},
        "chebyshev_branch_trunk": lambda: {"x": t(64, 2), "field_coords": t(64, 2), "theta": t(1, 2),
                                           "times": t(1, 4)},
        "hadamard_deeponet": lambda: {"x": t(1, 2, 8, 8), "branch_fields": t(1, 2, 8, 8), "times": t(1, 4)},
        "pino": lambda: {"x": t(1, 2, 8, 8), "_inputs": [t(1, 2, 8, 8)]},
        "xpinn": lambda: {"x": t(3, 2), "x_list": [t(3, 2), t(3, 2)]},
        # graphs: the batch object the message-passing models are written against
        "equivariant_gnn": lambda: {"x": t(4, 2), "g": graph()},
        "graph_neural_ode": lambda: {"x": t(4, 2), "g": graph()},
        "spatiotemporal_gnn": lambda: {"x": t(1, 4, 4, 2),
                                       "edge_index": torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]]),
                                       "edge_attr": t(4, 1)},
        "mesh_dynamics_mgn": lambda: {"x": t(1, 4, 2), "mesh": _mesh(), "trajectory": t(4, 4, 2),
                                      "mode": "step", "y": t(4, 2)},
        "physics_mgn": lambda: {"x": t(4, 2), "g": _graph(), "edge_index": torch.tensor([[0, 1, 2, 3],
                                                                                        [1, 2, 3, 0]])},
        "geo_transolver": lambda: {"x": t(1, 3, 3), "positions": t(1, 3, 3), "radius": 0.5,
                                   "mask": torch.ones(1, 3, dtype=torch.bool),
                                   "part_ids": t(1, 3, dtype=torch.long)},
        "geotokens": lambda: {"x": t(1, 3, 3), "coords": t(1, 3, 3), "geometry": t(1, 3, 3), "params": t(1, 1),
                              "mask": torch.ones(1, 3, dtype=torch.bool),
                              "query_mask": torch.ones(1, 3, dtype=torch.bool), "features": t(1, 3, 2),
                              "geometry_features": t(1, 3, 2)},
    }
    return table.get(name)


def _mesh(n: int = 4):
    """A mesh object for the transient mesh-dynamics model, which reads a mesh and a trajectory, not a node tensor."""
    import torch

    from pinneapple_neural.architectures.graphnn.mgn_dynamics import MeshGraph

    return MeshGraph.from_mesh(
        pos=torch.zeros(n, 2),
        cells=torch.tensor([[0, 1, 2], [1, 2, 3]]),
        node_type=torch.zeros(n),
    )


def _graph(n: int = 4, node_dim: int = 2):
    """A tiny batch object for the message-passing models, of the class they are written against."""
    import torch

    try:
        from pinneapple_neural.architectures.graphnn import GraphBatch

        return GraphBatch(x=torch.zeros(1, n, node_dim), edge_index=torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]]),
                          edge_attr=torch.zeros(1, 4, 1), pos=torch.zeros(1, n, 2))
    except Exception:  # noqa: BLE001 - the shape is what the probe needs, and a duck-typed one keeps it honest
        class _Graph:
            x = torch.zeros(1, n, node_dim)
            pos = torch.zeros(1, n, 2)
            edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]])
            edge_attr = torch.zeros(1, 4, 1)

        return _Graph()


#: Providers for the forward parameters a model asks for by name. ``None`` means "the batch has no value for this
#: name", and the probe then reports the parameter rather than inventing one.
def _argument(parameter: str, batch: dict[str, Any]):
    """The value for one named parameter, or ``None`` when this batch carries none.

    ``None`` is never passed: the caller reports the name instead, because a zero invented for a parameter the batch
    does not carry would make the probe green about a call the model never defined.
    """
    import torch

    if parameter in batch:
        return batch[parameter]
    if parameter in ("t", "times"):
        return torch.linspace(0.0, 1.0, 8)
    if parameter in ("x", "u", "a", "X", "z", "z0", "y0", "g", "inputs", "input", "coords", "x_past"):
        return batch.get("x")
    if parameter in ("y", "y_true", "target"):
        return batch.get("y")
    return None


def _call_by_signature(model, batch: dict[str, Any], method_name: str = "forward",
                       *, with_optionals: bool = False) -> Any:
    """Call ``forward`` with the parameters it names, in the order and the kind it declares.

    A third of the registry declares a forward whose parameters are named after what they are — ``y0`` and ``t`` for an
    ODE, ``u`` and ``coords`` for an operator — and calling those with one bare tensor is a call the model never
    defined. Parameters with a default are left alone, so the model keeps the default it chose.
    """
    import inspect

    method = getattr(model, method_name)
    args: list[Any] = []
    kwargs: dict[str, Any] = {}
    for name, parameter in inspect.signature(method).parameters.items():
        if name == "self" or parameter.kind is inspect.Parameter.VAR_KEYWORD:
            continue
        if parameter.kind is inspect.Parameter.VAR_POSITIONAL:
            # a forward written as ``*inputs`` says nothing about how many it needs; the batch says it instead, and a
            # batch without that list is reported rather than guessed at
            if "_inputs" not in batch:
                raise TypeError(f"{type(model).__name__}.{method_name} takes *{name}, and this batch carries no inputs")
            args.extend(batch["_inputs"])
            continue
        if parameter.default is not inspect.Parameter.empty and not (with_optionals and name in batch):
            continue                     # the model's own default, unless this attempt is told to use the batch's
        value = _argument(name, batch)
        if value is None:
            raise TypeError(f"{type(model).__name__}.{method_name} needs {name!r}, which this batch does not carry")
        if parameter.kind is inspect.Parameter.KEYWORD_ONLY:
            kwargs[name] = value
        else:
            args.append(value)
    return method(*args, **kwargs)


def _call(model, batch: dict[str, Any], method_name: str = "forward") -> Any:
    """Run one call — a forward pass, or the model's own ``fit`` — by whichever convention the model follows.

    Both paths are legitimate: ``forward_batch`` is the library's shared convention and the signature is the model's
    own. ``fit`` has only the signature path, because the convention does not cover fitting. Both failures are
    reported, signature first, so the reason reads as the call that was actually made.
    """
    candidates = [
        (f"{method_name} (its own defaults)", lambda: _call_by_signature(model, batch, method_name)),
        (f"{method_name} (the batch's optional arguments)",
         lambda: _call_by_signature(model, batch, method_name, with_optionals=True)),
    ]
    if method_name == "forward" and hasattr(model, "forward_batch"):
        candidates.insert(0, ("forward_batch", lambda: model.forward_batch(batch)))
    reasons: list[str] = []
    for label, attempt in candidates:
        try:
            return attempt()
        except Exception as exc:  # noqa: BLE001 - reported below, not swallowed
            reasons.append(f"{label}: {type(exc).__name__}: {exc}")
    raise RuntimeError("; ".join(reasons))


def _fits_only(model) -> bool:
    """Whether this model is fitted rather than descended: it has a ``fit`` and nothing an optimiser could move."""
    import torch

    if not callable(getattr(model, "fit", None)):
        return False
    if not isinstance(model, torch.nn.Module):
        return False
    return sum(parameter.numel() for parameter in model.parameters()) == 0


def _asks_to_be_fitted(reason: str) -> bool:
    """Whether the failure says the model has to be fitted first.

    Read from the message rather than assumed from the presence of ``fit``: a model that *can* be fitted and answers
    without it (an ESN, an RBF network) is reachable as it stands, and fitting it would be a step the probe invented.
    """
    lowered = reason.lower()
    return "fit" in lowered and ("not fitted" in lowered or "before fit" in lowered or "call fit" in lowered)


def canonical(name: str) -> tuple[Surrogate, dict[str, Any]]:
    """A small instance of ``name`` and a batch of its own declared kind, or the reason neither could be had.

    This is the one place that assembles a generic build: the kind's synthetic batch, the per-architecture sizes, the
    component it wraps and the kwargs it cannot take. Both the probe and the verbs audit start here, so a number one of
    them reports is a number about the same object.
    """
    from pinneapple_neural.architectures.capabilities import capabilities

    cap = capabilities().get(name)
    if cap is None:
        raise KeyError(f"{name!r} is not a registered architecture")
    synthetic = _synthetic(cap.input_kind)
    if synthetic is None:
        raise KeyError(f"no synthetic batch is defined for input_kind={cap.input_kind!r}")
    representation, kwargs, batch = synthetic
    override = _batch_override(name)
    if override is not None:
        batch = override()
    kwargs = {**kwargs, **SIZES_BY_MODEL.get(name, {})}
    kwargs.update({key: make() for key, make in PARTS_BY_MODEL.get(name, {}).items()})
    for key in DROP_BY_MODEL.get(name, ()):
        kwargs.pop(key, None)
    return Surrogate.build(name, representation=representation, **kwargs), batch


def probe(name: str) -> dict[str, Any]:
    """Build ``name`` and run one forward pass on a synthetic batch of its own declared kind.

    Returns ``{"name", "input_kind", "built", "forward", "reason"}``. This is the measurement behind
    :func:`audit`: "reachable" is only true if the model was actually constructed and actually answered a
    batch shaped the way its registry entry says it takes.
    """
    from pinneapple_neural.architectures.capabilities import capabilities

    cap = capabilities().get(name)
    if cap is None:
        return {"name": name, "input_kind": None, "built": False, "forward": False, "reason": "not registered"}
    kind = cap.input_kind
    try:
        surrogate, batch = canonical(name)
    except Exception as exc:  # noqa: BLE001 - the point is to report the failure, not to hide it
        return {"name": name, "input_kind": kind, "built": False, "forward": False,
                "reason": f"{type(exc).__name__}: {exc}"}
    try:
        # no ``no_grad``: a few models (Hamiltonian, symplectic) differentiate their own forward, and switching the
        # graph off would make them fail for a reason that has nothing to do with the model
        try:
            _call(surrogate.model, batch)
        except RuntimeError as first:
            if not _asks_to_be_fitted(str(first)):
                raise
            _call(surrogate.model, batch, "fit")     # a projection: fit() produces the operator forward reads
            _call(surrogate.model, batch)
    except Exception as exc:  # noqa: BLE001
        return {"name": name, "input_kind": kind, "built": True, "forward": False,
                "reason": f"{type(exc).__name__}: {exc}"}
    return {"name": name, "input_kind": kind, "built": True, "forward": True, "reason": ""}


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


def probe_verbs(name: str) -> dict[str, Any]:
    """Measure all six verbs on one architecture, one call each, and report the ones that failed with the reason.

    ``probe`` answers "can it be built and does it answer"; this answers the stronger question phase 12 is about —
    are the verbs themselves reachable. Every verb is *called*: ``train`` runs one epoch against a zero target (a
    smoke test of the gradient path, not a claim that the model learns), ``save`` writes the library's checkpoint,
    ``load`` rebuilds it from that file, ``export`` writes a TorchScript file and reads it back.

    A verb that fails is reported with its exception, and a verb the interface deliberately refuses — ``export`` of a
    representation that is not a tensor — is reported as ``refused`` with the contract that refuses it, which is a
    different answer from ``False``.
    """
    import tempfile

    import torch

    outcome: dict[str, Any] = {"name": name, "verbs": dict.fromkeys(VERBS, False), "reasons": {}}

    def attempt(verb: str, call: Any) -> bool:
        try:
            call()
        except (IncompatibleRepresentation, NothingToTrain) as refusal:
            outcome["verbs"][verb] = "refused"
            outcome["reasons"][verb] = str(refusal)
            return False
        except Exception as exc:  # noqa: BLE001 - reported, not swallowed
            outcome["reasons"][verb] = f"{type(exc).__name__}: {exc}"
            return False
        outcome["verbs"][verb] = True
        return True

    try:
        surrogate, batch = canonical(name)
    except Exception as exc:  # noqa: BLE001
        for verb in VERBS:
            outcome["reasons"][verb] = f"{type(exc).__name__}: {exc}"
        return outcome
    outcome["verbs"]["build"] = True

    prediction: list[Any] = []

    def predict() -> None:
        prediction.append(surrogate.predict(batch))

    if attempt("predict", predict) is False:
        # a projection answers only after fit(); the same retry the probe makes, for the same reason
        if _asks_to_be_fitted(outcome["reasons"].get("predict", "")) and callable(
            getattr(surrogate.model, "fit", None)
        ):
            attempt("predict", lambda: (_call(surrogate.model, batch, "fit"), prediction.append(
                surrogate.predict(batch))))
        outcome["verbs"]["predict"] = outcome["verbs"]["predict"] is True

    target = batch.get("y")
    if target is None and prediction and isinstance(prediction[0], torch.Tensor):
        target = torch.zeros_like(prediction[0])          # a zero target: the smoke test, said out loud
    supervised = dict(batch, y=target) if target is not None else None
    if supervised is not None:
        attempt("train", lambda: surrogate.train([supervised], epochs=1))
        attempt("evaluate", lambda: surrogate.evaluate([supervised]))
    else:
        outcome["reasons"]["train"] = "the canonical batch carries no target and the model predicted nothing"
        outcome["reasons"]["evaluate"] = outcome["reasons"]["train"]

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "surrogate.pt"
        if attempt("save", lambda: surrogate.save(path)):
            def reload_and_answer() -> None:
                restored = Surrogate.load(path)
                answer = restored.predict(batch)
                if prediction and isinstance(prediction[0], torch.Tensor) \
                        and tuple(answer.shape) != tuple(prediction[0].shape):
                    raise ValueError(
                        f"the loaded model answers {tuple(answer.shape)} where the saved one answered "
                        f"{tuple(prediction[0].shape)}"
                    )

            # load is only reached if the file produced a model that *answers*: a checkpoint that restores the
            # tensors but not the fitted state loads and then refuses to predict, which is not a round trip
            attempt("load", reload_and_answer)
        else:
            outcome["reasons"]["load"] = "nothing was saved to load"
        attempt("export", lambda: surrogate.export(Path(folder) / "surrogate.ptc"))

    outcome["all_six"] = all(outcome["verbs"][verb] is True for verb in VERBS)
    return outcome


def verbs_audit() -> dict[str, Any]:
    """Run :func:`probe_verbs` over every registered architecture and count what each verb reached.

    The number this returns is the one phase 12's criterion is about, so it is measured rather than derived from the
    audit: ``reached[verb]`` counts architectures where the verb was actually called and returned.
    """
    from pinneapple_neural.architectures.capabilities import capabilities

    table = capabilities()
    details = {name: probe_verbs(name) for name in sorted(table)}
    reached: dict[str, list[str]] = {verb: [] for verb in VERBS}
    refused: dict[str, list[str]] = {verb: [] for verb in VERBS}
    for name, result in details.items():
        for verb in VERBS:
            value = result["verbs"][verb]
            if value is True:
                reached[verb].append(name)
            elif value == "refused":
                refused[verb].append(name)
    return {
        "registered": len(table),
        "reached": {verb: len(names) for verb, names in reached.items()},
        "refused": {verb: names for verb, names in refused.items() if names},
        "all_six": [name for name, result in details.items() if result["all_six"]],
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
