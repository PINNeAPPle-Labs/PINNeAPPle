"""Getting a problem into the inverse solver, and choosing the method with a reason instead of a guess.

:mod:`pinneapple_analysis.inverse_problems.studio` already has the front door — :class:`InverseProblem`,
:func:`solve_inverse`, :func:`compare_methods` and :func:`available_methods`. Two things it deliberately does
not do, and this module adds them rather than repeating it:

**It builds the problem from what a caller actually has.** ``InverseProblem.model`` must be a
:class:`~pinneapple_analysis.inverse_problems.forward.ForwardModel`, and what a user has is a solver result, a
trained surrogate, a PINN, an ONNX file, or a plain function written in a notebook. :func:`forward` adapts all
five, detecting the kind by capability — something with ``predict`` is a model, something with ``predict_fn`` is
a solver result, something callable is a function.

**It chooses the method and says why.** :func:`available_methods` answers *which methods apply*; that is a
capability question and the answer is usually "all of them". :func:`select` answers *which one to run*, and it
assesses identifiability **before** claiming a solution: a problem whose parameters the data cannot determine is
**refused**, because every estimator here will happily return a number for a parameter the data cannot see, and
that number gets quoted.

    >>> import numpy as np
    >>> from pinneapple_analysis.inverse_problems.selection import forward, select, solve_auto
    >>> from pinneapple_analysis.inverse_problems.studio import InverseProblem
    >>> from pinneapple_analysis.inverse_problems.forward import Observations, Parameter
    >>> model = forward(lambda theta, inputs: theta["k"] * inputs["x"], name="linear")
    >>> problem = InverseProblem(
    ...     model=model,
    ...     observations=Observations({"x": np.array([1.0, 2.0, 3.0])}, 0.01,
    ...                               observable=np.array(["y"] * 3), values=np.array([2.0, 4.0, 6.0])),
    ...     parameters=[Parameter("k", 1.0, 0.1, 10.0)],
    ... )
    >>> select(problem).method
    'least_squares'
    >>> solve_auto(problem)["theta"]["k"]                    # doctest: +SKIP
    2.0

The refusal is the reason this module exists. Everything else is plumbing over implementations that already
exist and are already tested.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

#: The forward models this module can build a problem from, and what each one is.
KINDS: dict[str, str] = {
    "forward_model": "an object that already implements ForwardModel",
    "function": "a plain callable (theta, inputs) -> values",
    "solution": "a solver result carrying predict_fn",
    "surrogate": "a trained model with .predict (a surrogate, a PINN, an ONNX graph)",
    "file": "a path to a saved model (torchscript .ptc, .onnx)",
}


class Unidentifiable(ValueError):
    """The data cannot determine the parameters, so no method will produce an answer that means anything."""

    def __init__(self, selection: Selection) -> None:
        self.selection = selection
        super().__init__(selection.reason)


# -- the adapters ------------------------------------------------------------
def forward(
    model: Any,
    *,
    name: str = "",
    kind: str | None = None,
    inputs: Sequence[str] = (),
    outputs: Sequence[str] = ("y",),
    cost: str = "cheap",
) -> Any:
    """A :class:`ForwardModel` from any of the five things a caller actually has.

    ``inputs`` and ``outputs`` can be left empty: :func:`build` fills them from the observations, which is where
    they are actually known.
    """
    from pinneapple_analysis.inverse_problems.forward import ForwardModel

    if isinstance(model, ForwardModel):
        return model

    detected = kind or _detect(model)
    if detected == "file":
        model = _load(Path(model))
        detected = "surrogate"
    if detected == "function":
        return _from_callable(model, name or getattr(model, "__name__", "function"), inputs, outputs, cost)
    if detected in ("solution", "surrogate"):
        return _from_predictor(model, name or type(model).__name__, inputs, outputs, cost)
    raise TypeError(
        f"cannot make a forward model from {type(model).__name__}; this module accepts {', '.join(KINDS)}"
    )


def _detect(model: Any) -> str:
    if isinstance(model, (str, Path)):
        return "file"
    if callable(getattr(model, "predict_fn", None)):
        return "solution"
    if callable(getattr(model, "predict", None)):
        return "surrogate"
    if callable(model):
        return "function"
    raise TypeError(
        f"{type(model).__name__} has no predict_fn, no predict and is not callable, so nothing can be run "
        "through it"
    )


def _load(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist")
    suffix = path.suffix.lower()
    if suffix in (".ptc", ".pt"):
        import torch

        return torch.jit.load(str(path))
    if suffix == ".onnx":
        import onnxruntime

        session = onnxruntime.InferenceSession(str(path))

        class _Onnx:
            def predict(self, x):
                name = session.get_inputs()[0].name
                return session.run(None, {name: np.asarray(x, dtype=np.float32)})[0]

        return _Onnx()
    raise ValueError(f"{suffix!r} is not a model format this module loads; it loads .ptc, .pt and .onnx")


def _from_callable(
    fn: Callable[..., Any], name: str, inputs: Sequence[str], outputs: Sequence[str], cost: str
) -> Any:
    """A plain function, wrapped so the estimators can call it the way they call every model."""
    from pinneapple_analysis.inverse_problems.forward import CallableModel

    def call(theta: Mapping[str, float], columns: Mapping[str, np.ndarray]) -> np.ndarray:
        try:
            return np.asarray(fn(theta, columns), dtype=np.float64).reshape(-1)
        except TypeError:
            # a function that takes the parameters alone is the other convention in the wild
            return np.asarray(fn(theta), dtype=np.float64).reshape(-1)

    return CallableModel(call, inputs=inputs, outputs=outputs, name=name, cost=cost)


def _from_predictor(
    obj: Any, name: str, inputs: Sequence[str], outputs: Sequence[str], cost: str
) -> Any:
    """A trained model: its ``predict`` is called with the inputs the observations carry."""
    from pinneapple_analysis.inverse_problems.forward import CallableModel

    def call(theta: Mapping[str, float], columns_by_name: Mapping[str, np.ndarray]) -> np.ndarray:
        columns = [np.asarray(columns_by_name[key], dtype=np.float64) for key in sorted(columns_by_name)]
        matrix = np.column_stack(columns) if columns else np.zeros((0, 0))
        for attempt in (
            lambda: obj.predict(matrix, **theta),
            lambda: obj.predict(matrix),
            lambda: obj.predict_fn(matrix, **theta),
        ):
            try:
                out = attempt()
            except TypeError:
                continue
            return np.asarray(out, dtype=np.float64).reshape(-1)
        raise TypeError(
            f"{type(obj).__name__}.predict could not be called with the observation inputs and the parameters; "
            "wrap it in a function and pass that instead"
        )

    return CallableModel(call, inputs=inputs, outputs=outputs, name=name, cost=cost)


def build(model: Any, observations: Any, parameters: Sequence[Any], **kwargs: Any) -> Any:
    """The problem, with the forward model's columns and observables taken from the observations."""
    from pinneapple_analysis.inverse_problems.studio import InverseProblem

    adapted = forward(model, **kwargs)
    if not getattr(adapted, "inputs", None):
        adapted.inputs = sorted(observations.inputs)
    if not getattr(adapted, "outputs", None) or tuple(adapted.outputs) == ("y",):
        observables = getattr(observations, "observable", None)
        if observables is not None and len(observables):
            adapted.outputs = list(dict.fromkeys(str(name) for name in observables))
    return InverseProblem(model=adapted, observations=observations, parameters=list(parameters))


# -- the five explicit inputs ------------------------------------------------
def check(problem: Any) -> list[str]:
    """Whether the problem states its five inputs — observations, unknowns, priors, bounds, uncertainty.

    Priors and bounds live on the parameters and the uncertainty on the observations, so what this adds is the
    pass that says when one of them is missing rather than defaulted: a fit without a measurement uncertainty has
    decided, silently, that every measurement is equally trustworthy.
    """
    problems: list[str] = []
    obs = problem.observations
    if not getattr(obs, "has_values", False):
        problems.append("the observations carry no measured values; an inverse problem without data has no answer")
    sigma = np.asarray(getattr(obs, "sigma", np.zeros(0)), dtype=np.float64)
    if sigma.size == 0:
        problems.append("the observations carry no measurement uncertainty (sigma)")
    elif not np.all(np.isfinite(sigma)) or np.any(sigma <= 0):
        problems.append(
            f"every measurement needs a positive, finite sigma; {int(np.count_nonzero(~np.isfinite(sigma) | (sigma <= 0)))} "
            "do not have one"
        )
    free = [p for p in problem.parameters if not p.fixed]
    if not free:
        problems.append("the problem has no free parameter, so there is nothing to estimate")
    for parameter in free:
        if not parameter.lower < parameter.upper:
            problems.append(
                f"parameter {parameter.name!r} has an empty range [{parameter.lower}, {parameter.upper}]"
            )
    # More unknowns than measurements is *not* a problem here: it is a problem that needs a prior, and
    # ``select`` sends it to the Bayesian method. What makes a problem unsolvable is a rank deficiency the data
    # cannot break, and that is ``analyze_identifiability``'s answer, not a count.
    return problems


# -- the selection -----------------------------------------------------------
@dataclass(frozen=True)
class Selection:
    """The method chosen, why, and — when the problem cannot be solved — the reason it is refused."""

    method: str
    rationale: str
    refused: bool = False
    reason: str = ""
    identifiability: Any = None

    def describe(self) -> str:
        if self.refused:
            return f"refused: {self.reason}"
        return f"{self.method}: {self.rationale}"


def select(problem: Any, *, allow_regularised: bool = False, **options: Any) -> Selection:
    """Choose a method for ``problem``, refusing one whose parameters the data cannot determine.

    The order is deliberate: identifiability first, because a method that converges beautifully on an
    unidentifiable problem produces a number nobody should quote. Then the cost of the forward model and the
    shape of the problem, which decide between the estimators.

    ``allow_regularised`` decides what happens when there are more unknowns than measurements. By default that
    is refused, because the answer would be decided by the prior rather than by the data and a caller who did
    not ask for that should not get it. With it set, the Bayesian method runs and the rationale says so.
    """
    from pinneapple_analysis.inverse_problems.identifiability import analyze_identifiability

    problems = check(problem)
    if problems:
        return Selection("", "", refused=True, reason="; ".join(problems))

    n_obs = int(np.count_nonzero(np.isfinite(np.asarray(problem.observations.values, dtype=np.float64))))
    n_par = len([p for p in problem.parameters if not p.fixed])
    if n_par > n_obs:
        if not allow_regularised:
            return Selection(
                "", "", refused=True,
                reason=(
                    f"{n_par} unknowns against {n_obs} measurements: the data cannot determine them, so any "
                    "answer would be the prior's rather than the measurement's. Fix a parameter, add "
                    "measurements, or pass allow_regularised=True to run the Bayesian method and say so."
                ),
            )
        return Selection(
            "bayesian",
            f"{n_par} unknowns against {n_obs} measurements with allow_regularised=True: the prior decides the "
            "part the data cannot, and the interval reflects that",
        )

    report = analyze_identifiability(
        problem.model,
        problem.observations,
        list(problem.parameters),
        profile=False,
        posterior=False,
        fit_first=False,
        **{k: v for k, v in options.items() if k in ("rank_tol", "practical_threshold")},
    )
    unidentifiable = [p["name"] for p in report.parameters if p["status"] != "identifiable"]
    if unidentifiable:
        return Selection(
            "", "", refused=True,
            reason=(
                f"{', '.join(unidentifiable)} cannot be determined from these measurements "
                f"(rank {report.rank} of {report.n_parameters}); no method will produce a value that means "
                f"anything. {report.summary}"
            ),
            identifiability=report,
        )

    cost = getattr(problem.model, "cost", "cheap")
    has_adjoint = callable(getattr(problem.model, "adjoint_gradient", None))
    has_autodiff = callable(getattr(problem.model, "predict_torch", None))
    has_sensitivities = callable(getattr(problem.model, "sensitivities", None))

    if has_adjoint and n_par > 8:
        return Selection(
            "adjoint",
            f"{n_par} unknowns with an adjoint solver: one adjoint solve gives the whole gradient, where a "
            "finite-difference Jacobian would cost one solve per parameter",
            identifiability=report,
        )
    if cost == "expensive" and not (has_sensitivities or has_autodiff):
        return Selection(
            "least_squares",
            f"the forward model is expensive ({cost}) and exposes no derivatives: least squares is the method "
            "that needs the fewest evaluations to reach an answer",
            identifiability=report,
        )
    return Selection(
        "least_squares",
        f"{n_par} unknown(s) against {n_obs} measurement(s) on a {cost} model: least squares uses the structure "
        "the problem has"
        + (
            " and the model's own derivatives"
            if (has_sensitivities or has_autodiff)
            else ", with a finite-difference Jacobian"
        ),
        identifiability=report,
    )


def solve_auto(problem: Any, *, allow_regularised: bool = False, **options: Any) -> Any:
    """Select the method and run it, raising :class:`Unidentifiable` when the data cannot determine the answer."""
    from pinneapple_analysis.inverse_problems.studio import solve_inverse

    selection = select(problem, allow_regularised=allow_regularised)
    if selection.refused:
        raise Unidentifiable(selection)
    return solve_inverse(problem, selection.method, identifiability=selection.identifiability, **options)
