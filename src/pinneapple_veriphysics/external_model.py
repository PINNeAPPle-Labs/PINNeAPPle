"""VeriPhysics on a model that came from somewhere else, with no dataset and no experiment record behind it.

Why this exists
---------------
``model_adapter`` already wraps a foreign model in front of the checks, but it asks the caller for **probes** -- an
array of representative inputs -- because it refuses to invent one. That is right for a campaign, where the data is
right there, and wrong for the case this module is for: someone arrives with a ``torch.nn.Module`` they trained
elsewhere, a sentence about what it reads and writes, and nothing else. No dataset, no manifest, no PINNeAPPle
wrapper. Asked for the probes, they have none to give, and the verification stops before it starts.

So the missing piece is a *declaration* of the schema, and a batch built from it:

=========================  ===================================================================================
``Field``                  one named quantity the model reads or writes: per-sample shape, unit, and -- for an
                           output -- the range the caller says is physical
``ModelSchema``            the inputs and the outputs, in order; ``.sample(n, seed=)`` builds a batch from it
``adapt``                  the model plus the schema, as the ``PhysicsModel`` the rest of the package consumes
``verify_external_model``  every check the model and its declared schema can decide, and a ``NOT RUN`` row with
                           its reason for every one they cannot
=========================  ===================================================================================

Two rules decide what is in the report
--------------------------------------
**A check this module cannot decide is ``NOT RUN``, never ``PASS``.** The rows that come back ``NOT RUN`` on a
well-behaved model are the honest half of the answer: no measurement was compared, so the model is not validated;
no residuum was supplied, so nothing is said about the equation; no state was declared, so memory is not followed.
Each one carries what would decide it.

**A check never blames the model for an input this module invented.** A probe synthesised in ``[-1, 1]`` can sit
outside the domain the model was trained on, and a model that raises there is a *probe* finding, not a model
finding -- so a model that cannot be called on a synthesised batch is refused (:class:`RefusedModel`, with the
sentence naming what is missing) instead of being failed. When the caller supplies ``batch=``, that batch is the
reference and a raise is the model's, recorded as ``FAIL``.

What is decidable from the model and its schema alone: the output conforms to the declared contract, it is finite,
it is deterministic under ``eval``, it is in the dtype and on the device the model declares, every declared input
moves the output (a dead input is a wiring bug), and -- only when the caller states the range or the equation -- the
output stays inside those bounds and satisfies that residuum. Nothing about the physics is invented here: the
residuum is a function the caller passes, and its tolerance is the caller's too.

The report is a :class:`~pinneapple_veriphysics.check_record.CheckReport` -- the same statuses
(``pass``/``fail``/``warning``/``not run``) and the same rows :func:`~pinneapple_veriphysics.model_adapter
.check_model` already produces, extended rather than paralleled. A stage verdict (``stages.py``) is a different
question and is not answered here: ``numerical_verification`` needs refinements and ``model_validation`` needs
measurements, and this module has neither.

    >>> import torch
    >>> from pinneapple_veriphysics.external_model import Field, ModelSchema, verify_external_model
    >>> module = torch.nn.Linear(2, 1)
    >>> schema = ModelSchema(inputs=(Field("u", unit="m/s"), Field("v", unit="m/s")),
    ...                      outputs=(Field("q", unit="m^2/s"),))
    >>> report = verify_external_model(module, schema)          # doctest: +SKIP
    >>> report.status, report.coverage                          # doctest: +SKIP
    ('pass', 0.6)
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from .check_record import CheckReport, CheckResult
from .findings import FAIL, NOT_RUN, PASS
from .model_adapter import DEFAULT_STEP, ModelContract, PhysicsModel, check_model

__all__ = ["Field", "ModelSchema", "RefusedModel", "adapt", "verify_external_model"]

#: The range a synthesised probe is drawn from when the caller declares none for an input.
DEFAULT_PROBE_RANGE = (-1.0, 1.0)


class RefusedModel(ValueError):
    """The model cannot be verified as declared -- and the sentence says which declaration is missing.

    Raised for the input side only: an object that cannot be called, a schema with nothing to send it, a batch
    whose width contradicts the schema, or a model that raises when it is *called* on a batch this module
    synthesised. An output that violates the declared contract is not a refusal -- the model was called and
    answered wrongly -- and a model that raises on a batch the caller supplied is a failure recorded by the check
    that called it, not a refusal.
    """


# ── the declaration ────────────────────────────────────────────────────────────────────────────────────────
def _size(f: Field) -> int:
    """Channels one field contributes: ``prod(shape)``, with ``()`` being the single scalar channel."""
    return int(np.prod(f.shape)) if f.shape else 1


@dataclass(frozen=True)
class Field:
    """One named quantity the model reads or writes.

    ``shape`` is the per-sample shape: ``()`` is one scalar channel, ``(3,)`` three channels, ``(3, 3)`` nine laid
    out row-major. It is what lets a batch be built and an output be checked against a contract; it is not a claim
    about the inside of the model. ``unit`` is optional and is exactly what the dimensional checks read -- an
    undeclared unit makes them ``NOT RUN``, never assumed. ``bounds`` on an output is the range the caller says is
    physical; the model cannot supply it, and this module never guesses one.
    """

    name: str
    shape: tuple[int, ...] = ()
    unit: str = ""
    bounds: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("a field needs a name: it is how the checks report it")
        shape = tuple(self.shape)
        if any(not isinstance(n, int) or n < 1 for n in shape):
            raise ValueError(f"{self.name}: shape must be a tuple of positive integers; got {self.shape}")
        object.__setattr__(self, "shape", shape)
        if self.bounds is not None:
            low, high = (float(v) for v in self.bounds)
            if not low < high:
                raise ValueError(f"{self.name}: bounds must be (low, high) with low < high; got {self.bounds}")
            object.__setattr__(self, "bounds", (low, high))

    @property
    def channels(self) -> tuple[str, ...]:
        """The names of the channels this field contributes, in the order they occupy in a flat batch."""
        n = _size(self)
        return (self.name,) if n == 1 else tuple(f"{self.name}[{i}]" for i in range(n))


@dataclass(frozen=True)
class ModelSchema:
    """What the model reads and what it writes -- all this module is told about it, and all it needs.

    ``inputs`` and ``outputs`` are named and ordered: the flat batch is their channels concatenated in this order,
    so the declaration is the contract. Nothing here says how many rows a run needs; :meth:`sample` draws that many
    from the declared ranges.
    """

    inputs: tuple[Field, ...]
    outputs: tuple[Field, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "inputs", tuple(self.inputs))
        object.__setattr__(self, "outputs", tuple(self.outputs))
        for kind, fields in (("input", self.inputs), ("output", self.outputs)):
            names = [f.name for f in fields]
            if len(set(names)) != len(names):
                raise ValueError(f"two {kind}s share a name: {sorted(names)} -- the checks report by name")

    @property
    def units(self) -> dict[str, str]:
        """The declared unit per channel, derived from the fields -- one door, so a unit cannot disagree with itself.

        Only channels that declare one appear here; the dimensional check reports ``NOT RUN`` for the rest, which is
        what an external model that says nothing about its units deserves.
        """
        return {c: f.unit for f in (*self.inputs, *self.outputs) for c in f.channels if f.unit}

    @property
    def n_inputs(self) -> int:
        return sum(_size(f) for f in self.inputs)

    @property
    def n_outputs(self) -> int:
        return sum(_size(f) for f in self.outputs)

    @property
    def input_names(self) -> tuple[str, ...]:
        return tuple(c for f in self.inputs for c in f.channels)

    @property
    def output_names(self) -> tuple[str, ...]:
        return tuple(c for f in self.outputs for c in f.channels)

    def sample(self, n: int = 8, *, seed: int = 0) -> np.ndarray:
        """A ``(n, n_inputs)`` batch drawn from the declared input ranges, or from ``[-1, 1]`` when none is given.

        Seeded, so the same schema and seed always give the same batch: a verification that cannot be reproduced
        is not one. A declared ``bounds`` on an input is a statement that the range is representative, and it is
        used; without it the probe is a spread with no claim behind it, which is why a failure on a synthesised
        probe is reported with that provenance in the notes rather than read as a property of the model.
        """
        if not self.inputs:
            raise RefusedModel("the schema declares no inputs: there is nothing to call the model with. Declare "
                               "at least one Field for what it reads")
        if int(n) < 1:
            raise ValueError(f"a batch needs at least one row; got n={n}")
        rng = np.random.default_rng(seed)
        columns = []
        for f in self.inputs:
            low, high = f.bounds if f.bounds is not None else DEFAULT_PROBE_RANGE
            columns.append(rng.uniform(low, high, size=(int(n), _size(f))))
        return np.concatenate(columns, axis=1)

    def split(self, flat: Any) -> dict[str, np.ndarray]:
        """Split a flat ``(n, n_channels)`` array into the named fields, each shaped ``(n, *field.shape)``."""
        array = np.asarray(flat, dtype=float)
        if array.ndim != 2 or array.shape[1] != self.n_inputs + self.n_outputs:
            raise ValueError(f"expected an array of {self.n_inputs + self.n_outputs} channel(s); got {array.shape}")
        out, at = {}, 0
        for f in (*self.inputs, *self.outputs):
            size = _size(f)
            out[f.name] = array[:, at:at + size].reshape(array.shape[0], *f.shape)
            at += size
        return out


# ── the adapter ────────────────────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class _Native:
    """What is known about the object behind the adapter -- read off the model, not asked of it."""

    kind: str                       # "torch" | "callable"
    dtype: str = ""
    device: str = ""
    was_training: bool = False
    raw: Callable[[np.ndarray], Any] | None = None


def _torch() -> Any:
    try:
        import torch
    except ImportError:                                          # pragma: no cover - depends on the environment
        return None
    return torch


def _last(out: Any) -> Any:
    """A module that returns ``(state, y)`` or a list of heads: the output is the last one (as ``from_torch``)."""
    while isinstance(out, (tuple, list)) and out:
        out = out[-1]
    return out


def _flat(out: Any, rows: int, channels: int) -> np.ndarray:
    """The model's own output as the ``(rows, channels)`` array the contract speaks, without reshaping a lie.

    A model that writes a matrix per sample -- ``(n, 3, 3)`` for a declared ``(3, 3)`` field -- is flattened, because
    the contract is flat. A model that writes the wrong number of channels is *not* reshaped into agreement: it is
    left as it is, and ``PhysicsModel.predict`` refuses it by name.
    """
    out = _last(out)
    if hasattr(out, "detach"):
        out = out.detach().cpu().numpy()
    array = np.asarray(out)
    if array.ndim >= 2 and array.shape[0] == rows and int(np.prod(array.shape[1:])) == channels:
        array = array.reshape(rows, -1)
    return np.asarray(array, dtype=float)


def _wrap(model: Any, schema: ModelSchema) -> tuple[PhysicsModel, _Native]:
    """The model behind a ``PhysicsModel``, plus what was learned about it while building that."""
    if not schema.outputs:
        raise RefusedModel("the schema declares no outputs: the output contract cannot be checked, and a report "
                           "with nothing to compare against would be a formality. Declare at least one Field for "
                           "what the model writes")
    if not schema.inputs:
        raise RefusedModel("the schema declares no inputs: there is nothing to call the model with. Declare at "
                           "least one Field for what it reads")
    torch = _torch()
    is_module = torch is not None and isinstance(model, torch.nn.Module)
    if not is_module and not callable(model):
        raise RefusedModel(f"{type(model).__name__} is not callable: VeriPhysics takes a torch.nn.Module or a "
                           "function (n, d) -> (n, m), which is what makes it a model")

    # a single field with a per-sample shape is sent in that shape; several fields are sent flat, in declared order
    row_shape = schema.inputs[0].shape if len(schema.inputs) == 1 else ()
    channels = schema.n_outputs

    if is_module:
        # the dtype and device come from the model's own state, and nothing is cast or moved because of them
        parameter = next(iter(model.parameters()), None)
        if parameter is None:
            parameter = next(iter(model.buffers()), None)
        dtype = parameter.dtype if parameter is not None else torch.get_default_dtype()
        device = parameter.device if parameter is not None else torch.device("cpu")
        was_training = bool(model.training)
        model.eval()                                             # determinism and dropout: the checks are of eval

        def _tensor(array: np.ndarray) -> Any:
            tensor = torch.as_tensor(np.asarray(array, dtype=np.float64), dtype=dtype, device=device)
            return tensor.reshape((array.shape[0], *row_shape)) if row_shape else tensor

        def predict(x: np.ndarray) -> np.ndarray:
            array = np.asarray(x, dtype=np.float64)
            with torch.no_grad():
                out = model(_tensor(array))
            return _flat(out, array.shape[0], channels)

        def raw(x: np.ndarray) -> Any:
            with torch.no_grad():
                return model(_tensor(np.asarray(x, dtype=np.float64)))

        native = _Native(kind="torch", dtype=str(dtype).replace("torch.", ""), device=str(device),
                         was_training=was_training, raw=raw)
        framework = "torch"
    else:
        def predict(x: np.ndarray) -> np.ndarray:
            array = np.asarray(x, dtype=np.float64)
            sent = array.reshape((array.shape[0], *row_shape)) if row_shape else array
            return _flat(model(sent), array.shape[0], channels)

        def raw(x: np.ndarray) -> Any:
            array = np.asarray(x, dtype=np.float64)
            return model(array.reshape((array.shape[0], *row_shape)) if row_shape else array)

        native = _Native(kind="callable", raw=raw)
        framework = "callable"

    contract = ModelContract(input_names=schema.input_names, output_names=schema.output_names,
                             units=dict(schema.units), framework=framework,
                             gradient_source="none",                   # this adapter exposes predictions only
                             source=type(model).__name__)
    return PhysicsModel(predict, contract=contract), native


def adapt(model: Any, schema: ModelSchema) -> PhysicsModel:
    """A foreign ``torch.nn.Module`` or callable as the ``PhysicsModel`` every other check in the package takes.

    The model is used as it is: its dtype and device are read off its parameters and nothing is cast or moved --
    a model trained in ``float32`` on another framework is not silently converted into a different one, and a
    module that only supports ``float32`` kernels does not fail because a verifier preferred ``float64``. The one
    change made is ``eval()``, because determinism and dropout are being measured and a module left in training
    mode answers a different question; the report says so when it was in training mode and was switched.

    The contract declares ``gradient_source="none"``: this adapter hands out predictions, so the gradient audit
    reports ``NOT RUN`` rather than borrowing a tangent it does not expose. A model whose framework can produce
    one gets it through :func:`~pinneapple_veriphysics.model_adapter.from_torch`, whose ``check_model`` then tests
    the claim.
    """
    return _wrap(model, schema)[0]


# ── the checks the model and its schema can decide ─────────────────────────────────────────────────────────
def _dtype_device(native: _Native, probes: np.ndarray) -> CheckResult:
    """Is the output in the dtype and on the device the model runs in? A mismatch is silent precision or a sync."""
    name = "output dtype and device"
    if native.raw is None:                                       # pragma: no cover - every path sets one
        return CheckResult(name, NOT_RUN, message="the adapter kept no handle to call the model through")
    try:
        out = _last(native.raw(probes))
    except Exception as exc:  # noqa: BLE001 - a model that raises here is reported, not crashed on
        return CheckResult(name, NOT_RUN, message=f"the model raised {type(exc).__name__} when called: {exc}")
    if native.kind == "torch":
        got_dtype = str(getattr(out, "dtype", "")).replace("torch.", "")
        got_device = str(getattr(out, "device", ""))
        wrong = [f"dtype {got_dtype or 'unknown'} for a {native.dtype} model" if got_dtype != native.dtype else "",
                 f"device {got_device or 'unknown'} for a model on {native.device}" if got_device != native.device
                 else ""]
        problems = [w for w in wrong if w]
        return CheckResult(name, FAIL if problems else PASS, value=float(len(problems)), threshold=0.0,
                           message="; ".join(problems) or f"{native.dtype} on {native.device} in, the same out")
    array = np.asarray(out)
    floating = np.issubdtype(array.dtype, np.floating)
    return CheckResult(name, PASS if floating else FAIL, value=0.0 if floating else 1.0, threshold=0.0,
                       message=f"numpy {array.dtype} out, which the difference quotients can read" if floating
                       else f"numpy {array.dtype} out: a non-floating output is a rounded model, and its "
                            "sensitivity and bounds are properties of the rounding")


def _sensitivity(adapted: PhysicsModel, probes: np.ndarray, *, dead_tolerance: float,
                 step: float) -> CheckResult:
    """Does every declared input move the output? A channel nothing depends on is a wiring bug, not a choice."""
    name = "sensitivity to every declared input"
    try:
        jacobian = adapted.numeric_jacobian(probes, step=step)    # (n, m, d), the existing engine
    except Exception as exc:  # noqa: BLE001 - a model that raises on a perturbed probe is the finding
        return CheckResult(name, FAIL, value=float("nan"), message=f"perturbing the probes made the model raise "
                                                                  f"{type(exc).__name__}: {exc}")
    if not np.all(np.isfinite(jacobian)):
        return CheckResult(name, NOT_RUN, message="the output is not finite where it was probed, so nothing can be "
                                                  "said about which inputs it responds to")
    strength = np.max(np.abs(jacobian), axis=(0, 1))              # per input channel
    largest = float(np.max(strength)) if strength.size else 0.0
    if largest <= 0.0:
        return CheckResult(name, FAIL, value=0.0, threshold=dead_tolerance,
                           message=f"no declared input moves the output at all ({', '.join(adapted.contract.input_names)}):"
                                   " every one of them is dead, which is a wiring bug rather than a model")
    relative = strength / largest
    dead = [n for n, r in zip(adapted.contract.input_names, relative, strict=True) if r <= dead_tolerance]
    return CheckResult(name, FAIL if dead else PASS, value=float(np.min(relative)), threshold=dead_tolerance,
                       message=(f"the output does not depend on {', '.join(dead)}: a dead input is a wiring bug"
                                if dead else
                                f"every declared input moves the output; the weakest by {float(np.min(relative)):.2e} "
                                "of the strongest"))


def _unusable(name: str, raised: str) -> CheckResult:
    return CheckResult(name, NOT_RUN, message="the model did not return a usable prediction, so this cannot be "
                                             f"read: {raised}")


def _bounds(schema: ModelSchema, prediction: np.ndarray | None, raised: str = "") -> list[CheckResult]:
    """Does the output stay inside the range the caller declared? A range nobody declared is ``NOT RUN``."""
    bounded = [f.name for f in schema.outputs if f.bounds is not None]
    if prediction is None:
        return [_unusable("bounds: " + ", ".join(bounded) if bounded else "bounds", raised)]
    results: list[CheckResult] = []
    at = 0
    for f in schema.outputs:
        size = _size(f)
        block = prediction[:, at:at + size]
        at += size
        if f.bounds is None:
            continue
        low, high = f.bounds
        if not np.all(np.isfinite(block)):
            results.append(CheckResult(f"bounds: {f.name}", NOT_RUN,
                                       message=f"{f.name} is not finite where it was probed, so its range cannot "
                                               "be read"))
            continue
        lowest, highest = float(np.min(block)), float(np.max(block))
        excursion = max(0.0, low - lowest, highest - high)
        inside = excursion <= 0.0
        unit = f" {f.unit}" if f.unit else ""
        results.append(CheckResult(
            f"bounds: {f.name}", PASS if inside else FAIL, value=excursion, threshold=0.0, unit=f.unit,
            message=(f"{f.name} stayed inside [{low:g}, {high:g}]{unit} (min {lowest:.6g}, max {highest:.6g})"
                     if inside else
                     f"{f.name} left [{low:g}, {high:g}]{unit} by {excursion:.6g}: min {lowest:.6g}, "
                     f"max {highest:.6g}")))
    if not results:
        results.append(CheckResult(
            "bounds", NOT_RUN,
            message="no output declares a range and the model cannot supply one: pass Field(..., bounds=(low, "
                    "high)) on the outputs whose physical range you know"))
    return results


def _residuum(schema: ModelSchema, probes: np.ndarray, prediction: np.ndarray | None, *,
              residuum: Callable[[dict[str, np.ndarray], dict[str, np.ndarray]], Any] | None,
              tolerance: float | None) -> CheckResult:
    """The caller's own equation, evaluated on the prediction -- never one this module puts there."""
    name = "physics residuum"
    if residuum is None:
        return CheckResult(name, NOT_RUN,
                           message="no residuum was supplied, and this module does not invent one: the equation a "
                                   "model should satisfy is the caller's to state, as a function of the declared "
                                   "inputs and outputs. Pass residuum=(inputs, outputs) -> residuals and its "
                                   "residuum_tolerance=")
    if tolerance is None:
        raise ValueError("a residuum needs the tolerance it is judged against -- residuum_tolerance= -- because "
                         "the tolerance belongs to the equation's own terms, not to the model and not to this "
                         "module")
    if prediction is None:
        return _unusable(name, "the residuum was not evaluated")
    joined = np.concatenate([probes, prediction], axis=1)
    fields = schema.split(joined)
    inputs = {f.name: fields[f.name] for f in schema.inputs}
    outputs = {f.name: fields[f.name] for f in schema.outputs}
    try:
        residual = np.asarray(residuum(inputs, outputs), dtype=float)
    except Exception as exc:  # noqa: BLE001 - the residuum is the caller's code, so a raise is not a model verdict
        return CheckResult(name, NOT_RUN,
                           message=f"the residuum raised {type(exc).__name__}: {exc} -- it is the caller's "
                                   "function, so this says nothing about the model")
    if residual.size == 0:
        return CheckResult(name, NOT_RUN, message="the residuum returned no values: there is nothing to compare")
    if not np.all(np.isfinite(residual)):
        return CheckResult(name, FAIL, value=float("nan"), threshold=float(tolerance),
                           message=f"{int(np.sum(~np.isfinite(residual)))} of {residual.size} residual value(s) are "
                                   "not finite")
    worst = float(np.max(np.abs(residual)))
    return CheckResult(name, PASS if worst <= float(tolerance) else FAIL, value=worst, threshold=float(tolerance),
                       message=f"the largest of {residual.size} residual value(s) on {probes.shape[0]} probe(s), "
                               "against the tolerance the caller declared")


# ── the entry point ───────────────────────────────────────────────────────────────────────────────────────
def verify_external_model(model: Any, schema: ModelSchema, *, batch: Any = None, seed: int = 0,
                          dead_tolerance: float = 1e-6,
                          residuum: Callable[[dict[str, np.ndarray], dict[str, np.ndarray]], Any] | None = None,
                          residuum_tolerance: float | None = None,
                          step: float = DEFAULT_STEP) -> CheckReport:
    """Every check this model and its declared schema can decide, and a ``NOT RUN`` row for every one they cannot.

    ``model`` is a ``torch.nn.Module`` or a callable ``(n, d) -> (n, m)``; ``schema`` says what it reads and writes.
    ``batch`` is the caller's own input array, ``(n, n_inputs)`` -- pass it whenever the domain matters, because a
    synthesised probe is drawn from ``[-1, 1]`` or from the declared input bounds and nothing more. ``residuum`` and
    ``residuum_tolerance`` are the caller's equation and its criterion; without them the physics row is ``NOT RUN``,
    which is what an external model that brought no equation deserves.

    The report is a :class:`~pinneapple_veriphysics.check_record.CheckReport`: ``status`` is ``fail`` when any check
    failed, ``pass`` when the checks that ran passed, and ``coverage`` counts how much of the model-side set this
    model could answer. ``NOT RUN`` lowers the coverage and never raises the status -- a check that did not run is
    missing evidence, and the row's message says what would produce it.

    Refused, not failed, when the model cannot be given a batch at all: see :class:`RefusedModel`.
    """
    if not isinstance(schema, ModelSchema):
        raise TypeError(f"schema must be a ModelSchema; got {type(schema).__name__}")
    if residuum is not None and residuum_tolerance is None:
        raise ValueError("a residuum needs the tolerance it is judged against -- residuum_tolerance= -- because "
                         "the tolerance belongs to the equation's own terms, not to the model")

    adapted, native = _wrap(model, schema)

    synthesised = batch is None
    if synthesised:
        probes = schema.sample(seed=seed)
    else:
        probes = np.asarray(batch, dtype=float)
        if probes.ndim != 2 or probes.shape[0] < 1:
            raise RefusedModel(f"batch must be a 2-D (n, {schema.n_inputs}) array with at least one row; got shape "
                               f"{probes.shape}")
        if probes.shape[1] != schema.n_inputs:
            raise RefusedModel(
                f"the batch has {probes.shape[1]} column(s) and the schema declares {schema.n_inputs} input(s) "
                f"({', '.join(schema.input_names)}): a batch and a schema that disagree leave the contract "
                "undefined, so one of them has to change")

    # The refusal is about the *input* side only, so the pre-flight call goes through the raw call and not through
    # PhysicsModel.predict: an output that violates the declared contract is the model's failure, not a missing
    # declaration, and it is recorded by the checks below rather than raised here.
    if synthesised:
        try:
            native.raw(probes)
        except Exception as exc:  # noqa: BLE001 - a synthesised probe the model cannot take is missing input
            raise RefusedModel(
                f"the model could not be called on the batch this module synthesised, shape {probes.shape} for "
                f"inputs ({', '.join(schema.input_names)}): {type(exc).__name__}: {exc}. The probe is ours and the "
                "model is not: declare the input shapes and ranges it accepts (Field(..., shape=..., bounds=...)), "
                "or pass batch= with inputs from the case you care about") from exc

    try:
        prediction = adapted.predict(probes)
    except Exception as exc:  # noqa: BLE001 - the checks below record the model's own failures
        prediction, raised = None, f"{type(exc).__name__}: {exc}"
    else:
        raised = ""

    results = list(check_model(adapted, probes, step=step).results)
    results.append(_dtype_device(native, probes))
    if prediction is None:
        for name in ("sensitivity to every declared input", "bounds"):
            results.append(_unusable(name, raised))
    else:
        results.append(_sensitivity(adapted, probes, dead_tolerance=dead_tolerance, step=step))
        results.extend(_bounds(schema, prediction))
    results.append(_residuum(schema, probes, prediction, residuum=residuum, tolerance=residuum_tolerance))

    notes = ["A NOT RUN row is missing evidence, not a pass: it lowers the coverage and stays NOT RUN until the "
             "artefact named in its message is supplied.",
             "Nothing here validates the model. No measurement was compared against it, so `stages.model_validation` "
             "remains unvalidated whatever this report says."]
    if synthesised:
        declared = [f.name for f in schema.inputs if f.bounds is not None]
        defaulted = [f.name for f in schema.inputs if f.bounds is None]
        parts = []
        if declared:
            parts.append("the declared range for " + ", ".join(declared))
        if defaulted:
            parts.append(f"[-1, 1] for {', '.join(defaulted)}, which declare no bounds")
        where = " and ".join(parts)
        notes.append(f"The probes were synthesised in {where} on {probes.shape[0]} row(s) (seed {seed}): a check "
                     "that failed on one of them may be the probe rather than the model. Pass batch= with inputs "
                     "from the case you care about.")
    else:
        notes.append(f"The probes are the caller's batch of {probes.shape[0]} row(s), so a raise on one of them "
                     "is the model's, and the checks that called it record it as a failure.")
    if native.was_training:
        notes.append("The module was in training mode and was switched to eval() for the checks, because "
                     "determinism and dropout are being measured; it was left in eval() afterwards.")

    return CheckReport.of("External model verification", results,
                          subject=f"{type(model).__name__} ({native.kind}"
                                  + (f", {native.dtype} on {native.device}" if native.dtype else "") + ")",
                          notes=tuple(notes))
