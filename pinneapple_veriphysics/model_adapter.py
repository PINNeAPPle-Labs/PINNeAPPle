"""Bring your own model: one adapter that any framework can fill, and the checks consume.

The point of the module is that a model does not have to be trained with PINNeAPPle to be verified with it. An
adapter answers a fixed set of questions, and each is answered **only if the model can honestly answer it**:

===================  ============================================================================
``predict``          ``(n, d) -> (n, m)`` float array. Every adapter provides it; it is the floor.
``jacobian``         ``(n, m, d)``: analytic when the framework has autograd, central differences when it does
                     not. The adapter says which one it is, and never passes one off as the other.
``step``             ``(state, x) -> (state, y)`` for a model with memory. Its absence is what makes a model
                     *stateless*, and the history checks report it as missing evidence rather than assuming it.
``units``            the declared unit of every input and output, needed by the dimensional checks.
===================  ============================================================================

What is declared is not what is proven: :class:`ModelContract` records what the adapter *claims* (framework,
gradient source, statefulness), and :func:`check_model` is the thing that tests the claims it can test. A black-box
model is a first-class citizen here -- it gets everything except the checks that need the inside.

The adapters are deliberately thin. :meth:`PhysicsModel.from_study_model` reuses
:class:`pinneapple_analysis.study_models.StudyModel` (zoo, ONNX and callable) instead of writing a second version of
it; the frameworks that StudyModel does not cover are the ones added here.
"""
from __future__ import annotations

import json
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .check_record import CheckReport, CheckResult
from .findings import FAIL, NOT_RUN, PASS, WARNING

__all__ = ["ModelContract", "PhysicsModel", "from_callable", "from_torch", "from_onnx", "from_remote",
           "from_stateful", "from_study_model", "check_model", "DEFAULT_STEP"]

#: Relative step of the central differences used when a model has no analytic derivative.
DEFAULT_STEP = 1e-6


def _as_2d(x: Any, *, what: str) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2:
        raise ValueError(f"{what} must be a 1-D or 2-D float array, got shape {arr.shape}")
    return arr


@dataclass(frozen=True)
class ModelContract:
    """What the adapter declares about the model. Provenance, not proof.

    ``gradient_source`` is ``"analytic"``, ``"finite differences"`` or ``"none"``; the last one means the model
    cannot be differentiated at all and the checks that need a tangent report ``not run``.
    """

    input_names: tuple[str, ...]
    output_names: tuple[str, ...]
    units: Mapping[str, str] = field(default_factory=dict)
    state_names: tuple[str, ...] = ()
    framework: str = "callable"
    gradient_source: str = "none"
    source: str = ""

    def __post_init__(self) -> None:
        if not self.input_names or not self.output_names:
            raise ValueError("input and output names are required: they are the schema the checks read")
        if self.gradient_source not in ("analytic", "finite differences", "none"):
            raise ValueError("gradient_source must be 'analytic', 'finite differences' or 'none'")
        unknown = set(self.units) - set(self.input_names) - set(self.output_names) - set(self.state_names)
        if unknown:
            raise ValueError(f"units declared for names that do not exist: {sorted(unknown)}")

    @property
    def stateful(self) -> bool:
        return bool(self.state_names)

    @property
    def white_box(self) -> bool:
        return self.gradient_source != "none"

    def missing_units(self) -> tuple[str, ...]:
        declared = set(self.units)
        return tuple(n for n in (*self.input_names, *self.output_names) if n not in declared)


class PhysicsModel:
    """A model the verification checks can call, whatever produced it.

    ``predict`` is mandatory and is normalised to ``(n, d) -> (n, m)``. ``jacobian`` and ``step`` are optional:
    when they are absent the model is black-box or stateless, and the checks that need them say so instead of
    degrading silently.
    """

    def __init__(self, predict: Callable[[np.ndarray], np.ndarray] | None, *, contract: ModelContract,
                 jacobian: Callable[[np.ndarray], np.ndarray] | None = None,
                 step: Callable[[Mapping[str, np.ndarray], np.ndarray],
                                tuple[Mapping[str, np.ndarray], np.ndarray]] | None = None,
                 initial_state: Mapping[str, np.ndarray] | None = None,
                 closes: Callable[[], None] | None = None):
        self._predict = predict
        self.contract = contract
        self._jacobian = jacobian
        self._step = step
        self._initial_state = None if initial_state is None else {k: np.asarray(v, dtype=float)
                                                                  for k, v in initial_state.items()}
        self._closes = closes

    @property
    def initial_state(self) -> dict[str, np.ndarray] | None:
        """A zero state the adapter is willing to be probed from, in the shapes the model expects, or ``None``.

        The shapes matter: a state variable that is a strain is a ``(3, 3)`` tensor, and no generic ``zeros(1)``
        stands in for it.
        """
        return None if self._initial_state is None else {k: v.copy() for k, v in self._initial_state.items()}

    @property
    def can_predict(self) -> bool:
        """False for a model that is only reachable through :meth:`step`, such as a stateful cell."""
        return self._predict is not None

    # ---- the floor ---------------------------------------------------------
    def predict(self, x: Any) -> np.ndarray:
        if self._predict is None:
            raise NotImplementedError("this adapter has no stateless predict(): the model is only reachable "
                                      "through step(state, x)")
        arr = _as_2d(x, what="x")
        out = np.asarray(self._predict(arr), dtype=float)
        if out.ndim == 1:
            out = out.reshape(-1, 1)
        if out.ndim != 2 or out.shape[0] != arr.shape[0]:
            raise ValueError(f"{self.contract.framework} model returned shape {out.shape} for {arr.shape[0]} "
                             "row(s); expected (n, m)")
        if out.shape[1] != len(self.contract.output_names):
            raise ValueError(f"returned {out.shape[1]} output(s) but the contract declares "
                             f"{len(self.contract.output_names)}: {self.contract.output_names}")
        return out

    # ---- derivatives -------------------------------------------------------
    def jacobian(self, x: Any, *, step: float = DEFAULT_STEP) -> np.ndarray:
        """``(n, m, d)``: the derivative of every output with respect to every input, per row.

        Analytic when the model provides it, central differences otherwise -- the source is what
        ``contract.gradient_source`` says, and a check that needs a true tangent should look at it first.
        """
        arr = _as_2d(x, what="x")
        if self._jacobian is not None:
            jac = np.asarray(self._jacobian(arr), dtype=float)
            if jac.shape != (arr.shape[0], len(self.contract.output_names), arr.shape[1]):
                raise ValueError(f"analytic jacobian has shape {jac.shape}; expected "
                                 f"{(arr.shape[0], len(self.contract.output_names), arr.shape[1])}")
            return jac
        return self.numeric_jacobian(arr, step=step)

    def numeric_jacobian(self, x: Any, *, step: float = DEFAULT_STEP) -> np.ndarray:
        """Central differences, whatever the contract says the model has. Used to audit an analytic derivative."""
        arr = _as_2d(x, what="x")
        cols = []
        for j in range(arr.shape[1]):
            h = step * (1.0 + np.abs(arr[:, j]))
            up, down = arr.copy(), arr.copy()
            up[:, j] += h
            down[:, j] -= h
            cols.append((self.predict(up) - self.predict(down)) / (2.0 * h)[:, None])
        return np.stack(cols, axis=2)

    # ---- memory ------------------------------------------------------------
    def step(self, state: Mapping[str, np.ndarray], x: Any) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """Advance a stateful model by one increment, returning the new state and the output.

        Raises when the model declares no state: a silent zero-order fallback would turn "this model has no memory"
        into "this model has no memory *that was used*", which are different claims.
        """
        if self._step is None:
            raise NotImplementedError(f"{self.contract.framework} model was adapted without a step function: it is "
                                      "stateless as far as these checks are concerned")
        new_state, out = self._step(state, _as_2d(x, what="x"))
        return dict(new_state), np.asarray(out, dtype=float)

    def close(self) -> None:
        if self._closes is not None:
            self._closes()

    def __repr__(self) -> str:
        return (f"PhysicsModel({self.contract.framework}, in={len(self.contract.input_names)}, "
                f"out={len(self.contract.output_names)}, gradients={self.contract.gradient_source}, "
                f"stateful={self.contract.stateful})")


# ---------------------------------------------------------------------------------------------- adapters
def from_callable(fn: Callable[[np.ndarray], np.ndarray], *, input_names: Sequence[str],
                  output_names: Sequence[str], units: Mapping[str, str] | None = None,
                  framework: str = "callable", source: str = "") -> PhysicsModel:
    """Any vectorised Python function: NumPy, a solver wrapper, a TensorFlow or JAX model cast to NumPy.

    Gradients come from central differences, never from the framework -- that is what makes this the black-box
    adapter. A framework with autograd gets an analytic derivative through its own adapter below.
    """
    contract = ModelContract(input_names=tuple(input_names), output_names=tuple(output_names),
                             units=dict(units or {}), framework=framework,
                             gradient_source="finite differences", source=source)
    return PhysicsModel(fn, contract=contract)


def from_torch(module: Any, *, input_names: Sequence[str], output_names: Sequence[str],
               units: Mapping[str, str] | None = None, device: str = "cpu",
               state_names: Sequence[str] = (), source: str = "") -> PhysicsModel:
    """A ``torch.nn.Module``: black-box ``predict`` plus the analytic Jacobian from autograd.

    ``state_names`` marks a module used as a stateful cell: it is then expected to be callable as
    ``module(state_tensor, x) -> (state_tensor, y)``, with the state a single flat tensor laid out in the order
    of ``state_names``. Anything else stays stateless.
    """
    import torch  # noqa: PLC0415 - optional dependency, imported where it is used

    # float64 throughout: a gradient audit at float32 precision measures float32, not the model
    module = module.to(device=device, dtype=torch.float64)
    module.eval()

    def predict(x: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            out = module(torch.as_tensor(np.asarray(x, dtype=float), dtype=torch.float64, device=device))
        if isinstance(out, tuple):
            out = out[-1]
        return out.detach().cpu().numpy()

    def jacobian(x: np.ndarray) -> np.ndarray:
        rows = []
        for row in np.asarray(x, dtype=float):
            t = torch.as_tensor(row, dtype=torch.float64, device=device).reshape(1, -1).requires_grad_(True)
            out = module(t)
            if isinstance(out, tuple):
                out = out[-1]
            out = out.reshape(1, -1)
            rows.append([torch.autograd.grad(out[0, k], t, retain_graph=True)[0]
                         .detach().cpu().numpy().reshape(-1) for k in range(out.shape[1])])
        return np.asarray(rows, dtype=float)

    step = None
    if state_names:
        def _step(state: Mapping[str, np.ndarray], x: np.ndarray):
            flat = np.concatenate([np.ravel(state[n]) for n in state_names])
            st = torch.as_tensor(flat, dtype=torch.float64, device=device).reshape(1, -1)
            with torch.no_grad():
                new_state, out = module(st, torch.as_tensor(x, dtype=torch.float64, device=device))
            pieces = np.ravel(new_state.detach().cpu().numpy())
            out_state, at = {}, 0
            for n in state_names:
                shape = np.shape(state[n])
                size = int(np.prod(shape))
                out_state[n] = pieces[at:at + size].reshape(shape)
                at += size
            return out_state, out.detach().cpu().numpy()
        step = _step

    contract = ModelContract(input_names=tuple(input_names), output_names=tuple(output_names),
                             units=dict(units or {}), state_names=tuple(state_names), framework="torch",
                             gradient_source="analytic", source=source)
    # A cell used as a stateful model is only reachable through step(); a stateless module through predict().
    return PhysicsModel(None if state_names else predict, contract=contract,
                        jacobian=None if state_names else jacobian, step=step)


class UnsafeArtifact(RuntimeError):
    """The artifact would have to be deserialised in a way that runs its author's code."""


SAFE_ARTIFACTS: tuple[str, ...] = (".onnx", ".pt", ".pth", ".ckpt")


def require_safe_artifact(path: str | Path, *, max_mb: float = 512.0) -> dict[str, Any]:
    """Open a model file without running anything it contains, and say what is inside.

    Two formats, two rules, and both are the safe one rather than the convenient one:

    ``.onnx`` is a protobuf. It is parsed and checked by ``onnx.checker`` **without** loading an inference
    session, so a graph whose structure is invalid is refused before anything executes it, and an operator set
    the checker does not know is reported by name.

    ``.pt``/``.pth``/``.ckpt`` are pickles. ``torch.load(..., weights_only=True)`` refuses a payload that is not
    plain tensors and primitives, which is exactly the payload that would run code on load; the refusal is
    surfaced as :class:`UnsafeArtifact` here rather than left as a warning that a caller can swallow.

    A suffix this module does not know is refused -- an unknown artifact is not a safe one.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(str(p))
    size_mb = p.stat().st_size / (1024 * 1024)
    if size_mb > max_mb:
        raise UnsafeArtifact(f"{p.name} is {size_mb:.0f} MB, over the {max_mb:g} MB this loader will open")
    suffix = p.suffix.lower()
    if suffix not in SAFE_ARTIFACTS:
        raise UnsafeArtifact(f"{p.suffix or 'no suffix'} is not a model format this loader opens "
                             f"({', '.join(SAFE_ARTIFACTS)}): an unknown artifact is not a safe one")
    if suffix == ".onnx":
        try:
            import onnx
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise ImportError("checking an ONNX artifact needs onnx: pip install onnx") from exc
        try:
            model = onnx.load(str(p), load_external_data=False)
            onnx.checker.check_model(model)
        except Exception as exc:  # noqa: BLE001 - an invalid graph is the finding
            raise UnsafeArtifact(f"onnx.checker refused {p.name}: {str(exc)[:200]}") from exc
        return {"format": "onnx", "size_mb": size_mb, "nodes": len(model.graph.node),
                "opset": [int(o.version) for o in model.opset_import],
                "inputs": [i.name for i in model.graph.input], "outputs": [o.name for o in model.graph.output]}
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("checking a torch checkpoint needs torch") from exc
    try:
        state = torch.load(str(p), map_location="cpu", weights_only=True)
    except Exception as exc:  # noqa: BLE001 - an unpickling refusal is the point of the call
        raise UnsafeArtifact(f"torch refused {p.name} as an unweighted pickle ({type(exc).__name__}); "
                             "this loader never falls back to weights_only=False") from exc
    tensors = state.get("state_dict", state) if isinstance(state, dict) else {}
    return {"format": "torch", "size_mb": size_mb, "tensors": len(tensors),
            "parameters": int(sum(v.numel() for v in tensors.values() if hasattr(v, "numel")))}


def from_onnx_file(path: str | Path, *, input_names: Sequence[str], output_names: Sequence[str],
                   units: Mapping[str, str] | None = None, source: str = "") -> PhysicsModel:
    """An ONNX file, checked before it is loaded: an invalid graph never reaches onnxruntime."""
    require_safe_artifact(path)
    return from_onnx(Path(path).read_bytes(), input_names=input_names, output_names=output_names,
                     units=units, source=source or str(path))


def from_sklearn(estimator: Any, *, input_names: Sequence[str], output_names: Sequence[str],
                 units: Mapping[str, str] | None = None, source: str = "") -> PhysicsModel:
    """A fitted scikit-learn estimator: ``predict`` is the call, the gradient is central differences.

    The estimator is not inspected for a ``jacobian`` it does not have; a linear model could supply one, but
    claiming an analytic derivative here would be a promise this adapter cannot keep for the next estimator.
    """
    if not hasattr(estimator, "predict"):
        raise TypeError(f"{type(estimator).__name__} has no predict(): it is not a fitted estimator")

    def predict(x: np.ndarray) -> np.ndarray:
        out = np.asarray(estimator.predict(np.asarray(x, dtype=float)), dtype=float)
        return out.reshape(len(x), -1)

    contract = ModelContract(input_names=tuple(input_names), output_names=tuple(output_names),
                             units=dict(units or {}), framework="sklearn",
                             gradient_source="finite differences", source=source)
    return PhysicsModel(predict, contract=contract)


def from_xgboost(model: Any, *, input_names: Sequence[str], output_names: Sequence[str],
                 units: Mapping[str, str] | None = None, source: str = "") -> PhysicsModel:
    """A trained XGBoost booster or sklearn-API wrapper. A tree ensemble is differentiable in no useful sense:
    the adapter says so instead of handing back a difference quotient labelled analytic."""
    if not hasattr(model, "predict"):
        raise TypeError(f"{type(model).__name__} has no predict(): it is not a trained booster")

    def predict(x: np.ndarray) -> np.ndarray:
        features = np.asarray(x, dtype=np.float32)
        # the sklearn-API wrapper takes an array; a raw Booster takes a DMatrix. Which one is being held is a
        # property of the object, so it is asked rather than guessed from the version of the library.
        if hasattr(model, "get_booster"):
            raw = model.predict(features)
        else:
            import xgboost as xgb

            from pinneapple_core.runtime_env import check_openmp

            check_openmp("xgboost prediction on this model")
            raw = model.predict(xgb.DMatrix(features))
        return np.asarray(raw, dtype=float).reshape(len(x), -1)

    contract = ModelContract(input_names=tuple(input_names), output_names=tuple(output_names),
                             units=dict(units or {}), framework="xgboost",
                             gradient_source="finite differences", source=source)
    return PhysicsModel(predict, contract=contract)


def from_keras(model: Any, *, input_names: Sequence[str], output_names: Sequence[str],
               units: Mapping[str, str] | None = None, source: str = "") -> PhysicsModel:
    """A TensorFlow/Keras model: ``predict`` batches, and the Jacobian comes from ``tf.GradientTape``.

    The graph is differentiable by construction, so the contract says ``analytic`` -- and the checks then test
    it against finite differences, which is how a claim of an analytic derivative earns the word.

    Keras runs in float32 by default, and a finite difference at 1e-6 is below what float32 resolves near a
    value of order one: probe with ``check_model(model, x, step=1e-3)`` and the difference quotient is
    meaningful again.
    """
    import tensorflow as tf

    def _call(x: np.ndarray):
        return model(tf.convert_to_tensor(np.asarray(x, dtype=np.float32)), training=False)

    def predict(x: np.ndarray) -> np.ndarray:
        out = _call(x)
        return np.asarray(out, dtype=float).reshape(len(x), -1)

    def jacobian(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        rows = []
        for point in x:
            with tf.GradientTape() as tape:
                t = tf.convert_to_tensor(point.reshape(1, -1), dtype=tf.float32)
                tape.watch(t)
                y = model(t, training=False)
            j = tape.jacobian(y, t)
            rows.append(np.asarray(j, dtype=float).reshape(np.asarray(y).size, -1))
        return np.stack(rows)

    contract = ModelContract(input_names=tuple(input_names), output_names=tuple(output_names),
                             units=dict(units or {}), framework="tensorflow",
                             gradient_source="analytic", source=source)
    return PhysicsModel(predict, contract=contract, jacobian=jacobian)


def from_jax(fn: Any, *, input_names: Sequence[str], output_names: Sequence[str],
             units: Mapping[str, str] | None = None, source: str = "") -> PhysicsModel:
    """One JAX point function, ``(d,) -> (m,)``: ``predict`` is ``vmap(fn)`` and the Jacobian is
    ``vmap(jacfwd(fn))``.

    The per-point signature is the contract because ``jacfwd`` of a batched function differentiates the batch as
    well, which is a different matrix and a silent one. ``jax.jit`` is applied to the prediction, not to the
    Jacobian, whose shape depends on the input.

    JAX is float32 unless ``jax_enable_x64`` is set, so the same caveat as the Keras adapter applies: probe
    with ``step=1e-3`` rather than the default 1e-6.
    """
    import jax
    import jax.numpy as jnp

    batched = jax.jit(jax.vmap(lambda point: fn(point)))

    def predict(x: np.ndarray) -> np.ndarray:
        out = batched(jnp.asarray(np.asarray(x, dtype=float)))
        return np.asarray(out, dtype=float).reshape(len(x), -1)

    def jacobian(x: np.ndarray) -> np.ndarray:
        points = jnp.asarray(np.asarray(x, dtype=float))
        return np.asarray(jax.vmap(jax.jacfwd(fn))(points), dtype=float)

    contract = ModelContract(input_names=tuple(input_names), output_names=tuple(output_names),
                             units=dict(units or {}), framework="jax", gradient_source="analytic", source=source)
    return PhysicsModel(predict, contract=contract, jacobian=jacobian)



FRAMEWORKS: tuple[str, ...] = ("callable", "torch", "sklearn", "xgboost", "tensorflow", "jax", "onnx", "remote")


def from_onnx(data: bytes, *, input_names: Sequence[str], output_names: Sequence[str],
              units: Mapping[str, str] | None = None, source: str = "") -> PhysicsModel:
    """An exported ONNX graph, run with ``onnxruntime`` and no Python code from the author executed.

    One ``(n, d)`` float input; the outputs of the graph are concatenated in graph order, which is why the caller
    has to declare their names in that same order.
    """
    try:
        import onnxruntime as ort  # noqa: PLC0415 - optional dependency
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("ONNX models need onnxruntime: pip install onnxruntime") from exc

    session = ort.InferenceSession(data, providers=["CPUExecutionProvider"])
    graph_input = session.get_inputs()[0].name

    def predict(x: np.ndarray) -> np.ndarray:
        outs = session.run(None, {graph_input: np.asarray(x, dtype=np.float32)})
        return np.concatenate([np.asarray(o, dtype=float).reshape(len(x), -1) for o in outs], axis=1)

    contract = ModelContract(input_names=tuple(input_names), output_names=tuple(output_names),
                             units=dict(units or {}), framework="onnx",
                             gradient_source="finite differences", source=source)
    return PhysicsModel(predict, contract=contract, closes=lambda: None)


def from_remote(url: str, *, input_names: Sequence[str], output_names: Sequence[str],
                units: Mapping[str, str] | None = None, headers: Mapping[str, str] | None = None,
                timeout: float = 30.0, source: str = "") -> PhysicsModel:
    """A model behind an HTTP endpoint: ``POST {"x": [[...]]}`` answered with ``{"y": [[...]]}`` (or a bare list).

    Everything is black box, including whether the service is the model the caller thinks it is -- which is why the
    contract records the URL as ``source`` and the report quotes it.
    """
    def predict(x: np.ndarray) -> np.ndarray:
        body = json.dumps({"x": np.asarray(x, dtype=float).tolist()}).encode()
        request = urllib.request.Request(url, data=body, method="POST",
                                         headers={"Content-Type": "application/json", **dict(headers or {})})
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - explicit http(s) URL
            payload = json.loads(response.read())
        values = payload["y"] if isinstance(payload, dict) else payload
        return np.asarray(values, dtype=float)

    contract = ModelContract(input_names=tuple(input_names), output_names=tuple(output_names),
                             units=dict(units or {}), framework="remote",
                             gradient_source="finite differences", source=source or url)
    return PhysicsModel(predict, contract=contract)


def from_stateful(step: Callable[[Mapping[str, np.ndarray], np.ndarray],
                                 tuple[Mapping[str, np.ndarray], np.ndarray]],
                  *, input_names: Sequence[str], output_names: Sequence[str], state_names: Sequence[str],
                  units: Mapping[str, str] | None = None, framework: str = "python",
                  source: str = "", initial_state: Mapping[str, np.ndarray] | None = None) -> PhysicsModel:
    """A model with memory, however it is implemented: ``(state, x) -> (state, y)`` over named arrays.

    The state is a mapping of arrays; the adapter copies it, so a model that mutates its input state in place
    cannot corrupt the trajectory the caller is recording.
    """
    if not state_names:
        raise ValueError("a stateful model needs at least one state variable; use from_callable otherwise")

    def _step(state: Mapping[str, np.ndarray], x: np.ndarray):
        new_state, out = step({k: np.asarray(v, dtype=float).copy() for k, v in state.items()}, x)
        missing = set(state_names) - set(new_state)
        if missing:
            raise ValueError(f"step() dropped state variables {sorted(missing)}")
        return {k: np.asarray(new_state[k], dtype=float) for k in state_names}, np.asarray(out, dtype=float)

    contract = ModelContract(input_names=tuple(input_names), output_names=tuple(output_names),
                             units=dict(units or {}), state_names=tuple(state_names), framework=framework,
                             gradient_source="finite differences", source=source)
    # A model with memory is followed through step(); inventing a zero state for a predict() call would answer a
    # different question from the one the caller asked.
    return PhysicsModel(None, contract=contract, step=_step, initial_state=initial_state)


def from_study_model(study_model: Any) -> PhysicsModel:
    """Reuse a :class:`pinneapple_analysis.study_models.StudyModel` (zoo, ONNX, callable) as an adapter.

    The zoo adapter keeps its torch module, so it keeps the analytic derivative it already exposes.
    """
    contract = ModelContract(input_names=tuple(study_model.input_names), output_names=tuple(study_model.output_names),
                             units=dict(getattr(study_model, "units", {}) or {}),
                             framework=getattr(study_model, "kind", "study model"),
                             gradient_source="analytic" if getattr(study_model, "torch_fn", None) else
                             "finite differences",
                             source=getattr(study_model, "name", ""))
    model = PhysicsModel(study_model.predict_fn, contract=contract)
    torch_fn = getattr(study_model, "torch_fn", None)
    if torch_fn is not None:
        model._jacobian = _torch_jacobian(torch_fn)  # noqa: SLF001 - the adapter is the one place that builds it
    return model


def _torch_jacobian(fn: Callable[..., Any]) -> Callable[[np.ndarray], np.ndarray]:
    import torch  # noqa: PLC0415 - optional dependency

    def jacobian(x: np.ndarray) -> np.ndarray:
        rows = []
        for row in np.asarray(x, dtype=float):
            t = torch.as_tensor(row, dtype=torch.float64).reshape(1, -1).requires_grad_(True)
            out = torch.as_tensor(fn(t)).reshape(1, -1)
            rows.append([torch.autograd.grad(out[0, k], t, retain_graph=True)[0]
                         .detach().cpu().numpy().reshape(-1) for k in range(out.shape[1])])
        return np.asarray(rows, dtype=float)

    return jacobian


# ---------------------------------------------------------------------------------------------- the check
def check_model(model: PhysicsModel, probes: Any, *, step: float = DEFAULT_STEP,
                gradient_tol: float = 1e-4, state: Mapping[str, np.ndarray] | None = None) -> CheckReport:
    """Test the claims of a :class:`ModelContract` that can be tested from the outside.

    The probes are inputs the caller chose -- the checks cannot invent a representative input, and a model is only
    checked where it was probed. Nothing here says the model is right: it says whether the adapter's promises hold
    on these inputs.
    """
    x = _as_2d(probes, what="probes")
    results: list[CheckResult] = []

    def record(name: str, fn: Callable[[], CheckResult]) -> None:
        try:
            results.append(fn())
        except Exception as exc:  # noqa: BLE001 - a model that raises is a finding, not a crash
            results.append(CheckResult(name, FAIL, value=float("nan"),
                                       message=f"the model raised {type(exc).__name__}: {exc}"))

    def _stateless_check(name: str, fn: Callable[[], CheckResult]) -> CheckResult:
        if not model.can_predict:
            return CheckResult(name, NOT_RUN,
                               message="the adapter exposes no stateless predict(); only step() can be probed")
        return fn()

    def _shape() -> CheckResult:
        out = model.predict(x)
        expected = (x.shape[0], len(model.contract.output_names))
        ok = out.shape == expected
        return CheckResult("output shape", PASS if ok else FAIL, value=float(np.prod(out.shape)),
                           threshold=float(np.prod(expected)),
                           message=f"predict{tuple(x.shape)} -> {tuple(out.shape)}, contract says {expected}")

    def _finite() -> CheckResult:
        out = model.predict(x)
        bad = int(np.sum(~np.isfinite(out)))
        return CheckResult("finite outputs", FAIL if bad else PASS, value=float(bad), threshold=0.0,
                           unit="non-finite values",
                           message="every output is finite" if not bad else f"{bad} output value(s) are not finite")

    def _deterministic() -> CheckResult:
        delta = float(np.max(np.abs(model.predict(x) - model.predict(x)))) if x.size else 0.0
        status = PASS if delta == 0.0 else WARNING
        return CheckResult("deterministic in evaluation mode", status, value=delta, threshold=0.0,
                           message="evaluated twice on the same probes" +
                                   ("" if delta == 0.0 else "; a comparison against a reference assumes this is 0"))

    def _units() -> CheckResult:
        missing = model.contract.missing_units()
        if missing:
            return CheckResult("units declared", NOT_RUN,
                               message=f"no unit declared for {', '.join(missing)}: the dimensional checks "
                                       "cannot run on this model")
        return CheckResult("units declared", PASS, value=float(len(model.contract.units)), threshold=None,
                           message="every input and output has a declared unit")

    def _gradient() -> CheckResult:
        if model.contract.gradient_source != "analytic":
            return CheckResult("analytic gradient against finite differences", NOT_RUN,
                               message=f"the model declares {model.contract.gradient_source!r}: there is no second "
                                       "derivative source to compare against")
        if not model.can_predict:
            return CheckResult("analytic gradient against finite differences", NOT_RUN,
                               message="stateful-only adapter: the tangent of step() is not exposed")
        analytic = model.jacobian(x, step=step)
        numeric = model.numeric_jacobian(x, step=step)
        scale = max(float(np.max(np.abs(analytic))), 1e-12)
        error = float(np.max(np.abs(analytic - numeric))) / scale
        return CheckResult("analytic gradient against finite differences", PASS if error <= gradient_tol else FAIL,
                           value=error, threshold=gradient_tol, message="relative to the largest Jacobian entry")

    def _stateful() -> CheckResult:
        if not model.contract.stateful:
            return CheckResult("stateful protocol", NOT_RUN,
                               message="the model declares no state: the history checks cannot follow it")
        start = state if state is not None else model.initial_state
        guessed = start is None
        if start is None:
            start = {n: np.zeros(1) for n in model.contract.state_names}
        try:
            new_state, out = model.step(start, x[:1])
        except Exception as exc:  # noqa: BLE001 - an unprobeable adapter is missing evidence, not a failure
            if guessed:
                return CheckResult("stateful protocol", NOT_RUN,
                                   message=f"the adapter declares no initial state and a guess of zeros failed "
                                           f"({type(exc).__name__}: {exc}); pass initial_state= to probe it")
            raise
        kept = set(new_state) == set(model.contract.state_names)
        return CheckResult("stateful protocol", PASS if kept else FAIL, value=float(len(new_state)),
                           threshold=float(len(model.contract.state_names)),
                           message=f"step returned state {sorted(new_state)} and output shape {tuple(np.shape(out))}")

    record("output shape", lambda: _stateless_check("output shape", _shape))
    record("finite outputs", lambda: _stateless_check("finite outputs", _finite))
    record("deterministic in evaluation mode", lambda: _stateless_check("deterministic in evaluation mode",
                                                                       _deterministic))
    record("units declared", _units)
    record("analytic gradient against finite differences", _gradient)
    record("stateful protocol", _stateful)

    return CheckReport.of("Model adapter contract",
                          results,
                          subject=f"{model.contract.framework} {model.contract.source}".strip(),
                          notes=("A model is checked where it was probed. Passing here is evidence that the "
                                 "adapter behaves on these inputs, not that the model is right.",))
