"""Every uncertainty method this library has, what it measures, and whether it is reachable here.

The package holds a dozen estimators and they are not interchangeable. Some measure **aleatoric** uncertainty —
the spread of the data itself, which more data does not remove. Some measure **epistemic** uncertainty — what
the model does not know, which more data does remove. Some measure the **total** of a propagated quantity,
which is neither. A number with no label is a number a reader will interpret as whichever of the three they
were expecting, and the three mean different things about whether collecting more data would help.

So this module is two things:

:class:`Method`
    one entry per method, naming the implementation, what it needs, and which of the three it measures.
    :func:`inventory` resolves every entry and reports whether it is reachable in this installation — measured
    with ``importlib``, not declared.
:class:`Estimate`
    a number that carries its label. :func:`combine` refuses to add an aleatoric and an epistemic estimate
    unless the caller states that they are independent, because that is the assumption the quadrature sum
    makes and it is the assumption nobody writes down.

    >>> from pinneapple_analysis.uncertainty.inventory import inventory, by_kind
    >>> sorted(by_kind("epistemic"))
    ['ensemble', 'gp', 'mc_dropout']
    >>> inventory()["conformal"]["available"]
    True

What the labels mean here, precisely:

``aleatoric``
    a property of the data-generating process: a variance head, a quantile head, the residual spread a
    conformal interval covers. More data does not shrink it.
``epistemic``
    a property of the fitted model: the spread across an ensemble, across dropout samples, or the posterior
    variance of a GP. More data shrinks it.
``total``
    a propagated quantity: the spread of an output given input tolerances, or the sum of the two above. It is
    labelled ``total`` rather than guessed into one of the others.
"""
from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any

#: The three labels, and the only three an estimate can carry.
KINDS: tuple[str, ...] = ("aleatoric", "epistemic", "total")

#: What each label means, in the sentence a report should print beside the number.
MEANING: dict[str, str] = {
    "aleatoric": "the spread of the data itself; more data does not remove it",
    "epistemic": "what the model does not know; more data does shrink it",
    "total": "a propagated quantity, or the two combined under a stated assumption",
}


@dataclass(frozen=True)
class Method:
    """One uncertainty method: where it lives, what it needs, and what it measures."""

    name: str
    kind: str
    module: str
    attribute: str
    needs: tuple[str, ...] = ()
    note: str = ""

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {', '.join(KINDS)}; got {self.kind!r}")

    def resolve(self) -> Any:
        """The implementation itself, imported on demand."""
        return getattr(importlib.import_module(self.module), self.attribute)

    def available(self) -> tuple[bool, str]:
        """Whether the implementation can be imported here, and the reason when it cannot."""
        try:
            self.resolve()
        except Exception as exc:  # noqa: BLE001 - the reason is the answer, not a crash
            return False, f"{type(exc).__name__}: {exc}"
        return True, ""

    def describe(self) -> str:
        needs = f" (needs {', '.join(self.needs)})" if self.needs else ""
        return f"{self.name}: {self.kind} — {self.module}.{self.attribute}{needs}"


#: Every method the package offers, by the name a caller would ask for. Adding a method here is how it becomes
#: discoverable; ``tests/test_uncertainty_inventory.py`` requires every entry to resolve.
#:
#: Named ``INVENTORY`` and not ``METHODS`` because ``uncertainty.heads`` already exports a ``METHODS`` — the
#: seven *heads* the framework drives, which is a subset of this and a different question.
INVENTORY: dict[str, Method] = {
    # -- aleatoric: a property of the data ------------------------------------
    "aleatoric_head": Method(
        "aleatoric_head", "aleatoric", "pinneapple_analysis.uncertainty.aleatoric", "AleatoricHead",
        ("a trained model with a variance output",),
        "a network head that predicts mean and log-variance",
    ),
    "quantile": Method(
        "quantile", "aleatoric", "pinneapple_analysis.uncertainty.quantile", "QuantileHead",
        ("a trained model", "the quantile levels"),
        "pinball loss at several levels; makes no Gaussian assumption",
    ),
    "conformal": Method(
        "conformal", "aleatoric", "pinneapple_analysis.uncertainty.conformal", "ConformalPredictor",
        ("a calibration set held out from fitting",),
        "distribution-free finite-sample interval; the guarantee is marginal and only when n supports it",
    ),
    # -- epistemic: a property of the model -----------------------------------
    "ensemble": Method(
        "ensemble", "epistemic", "pinneapple_analysis.uncertainty.ensemble", "EnsembleUQ",
        ("several trained members",),
    ),
    "mc_dropout": Method(
        "mc_dropout", "epistemic", "pinneapple_analysis.uncertainty.mc_dropout", "MCDropout",
        ("a model with dropout layers", "n_samples"),
    ),
    "gp": Method(
        "gp", "epistemic", "pinneapple_analysis.bayesopt", "GaussianProcess",
        ("training inputs and targets",),
        "the posterior variance is epistemic by construction",
    ),
    # -- total: a propagated quantity -----------------------------------------
    "monte_carlo": Method(
        "monte_carlo", "total", "pinneapple_analysis.uncertainty.tolerance", "propagate",
        ("a forward model", "a nominal value and a tolerance per input"),
    ),
    "latin_hypercube": Method(
        "latin_hypercube", "total", "pinneapple_analysis.uncertainty.tolerance", "propagate_space",
        ("a forward model", "an input space"),
        "the same estimator as Monte Carlo with a lower variance of the mean; call it with method='lhs'",
    ),
    "sobol": Method(
        "sobol", "total", "pinneapple_analysis.uncertainty.tolerance", "propagate_space",
        ("a forward model", "an input space"),
        "scrambled quasi-Monte Carlo; call it with method='sobol'",
    ),
    "pce": Method(
        "pce", "total", "pinneapple_analysis.uncertainty.pce", "polynomial_chaos",
        ("a forward model", "an input space", "a polynomial degree"),
        "the coefficients give the variance analytically once the basis is fitted",
    ),
    "bootstrap": Method(
        "bootstrap", "total", "pinneapple_analysis.uncertainty.resampling", "block_bootstrap",
        ("a sample", "a statistic"),
        "block resampling, for a series whose observations are not independent",
    ),
    "group_bootstrap": Method(
        "group_bootstrap", "total", "pinneapple_analysis.uncertainty.resampling", "group_bootstrap",
        ("a sample", "a group label per observation"),
        "resamples whole groups, so a cluster cannot be split across resamples",
    ),
    "jackknife": Method(
        "jackknife", "total", "pinneapple_analysis.uncertainty.resampling", "jackknife",
        ("a sample", "a statistic"),
    ),
    "decomposition": Method(
        "decomposition", "total", "pinneapple_analysis.uncertainty.decomposition", "decompose_uncertainty",
        ("a model with dropout", "an input batch"),
        "splits the predictive variance into its aleatoric and epistemic parts",
    ),
    "gum_budget": Method(
        "gum_budget", "total", "pinneapple_analysis.uncertainty.gum", "budget",
        ("a list of contributions with their standard uncertainties",),
        "the GUM combined standard uncertainty and its expanded interval",
    ),
}


def inventory() -> dict[str, dict[str, Any]]:
    """Every method, with its label, its implementation and whether it is reachable here."""
    found: dict[str, dict[str, Any]] = {}
    for name, method in INVENTORY.items():
        available, reason = method.available()
        found[name] = {
            "kind": method.kind,
            "meaning": MEANING[method.kind],
            "implementation": f"{method.module}.{method.attribute}",
            "needs": list(method.needs),
            "available": available,
            "reason": reason,
            "note": method.note,
        }
    return found


def available() -> list[str]:
    return sorted(name for name, info in inventory().items() if info["available"])


def unavailable() -> list[str]:
    return sorted(name for name, info in inventory().items() if not info["available"])


def by_kind(kind: str) -> list[str]:
    """The methods that measure one of the three, refusing a label that is not one of them."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {', '.join(KINDS)}; got {kind!r}")
    return sorted(name for name, method in INVENTORY.items() if method.kind == kind)


def resolve(name: str) -> Any:
    """The implementation behind a method name."""
    if name not in INVENTORY:
        raise KeyError(f"unknown method {name!r}; the inventory has {', '.join(sorted(INVENTORY))}")
    return INVENTORY[name].resolve()


# -- the labelled number -----------------------------------------------------
@dataclass(frozen=True)
class Estimate:
    """A number that carries what kind of uncertainty it is."""

    value: float
    std: float
    kind: str
    method: str = ""
    unit: str = ""

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(
                f"kind must be one of {', '.join(KINDS)}; got {self.kind!r}. An unlabelled uncertainty is "
                "read as whichever of the three the reader expected."
            )
        if self.std < 0:
            raise ValueError(f"a standard uncertainty cannot be negative; got {self.std}")

    def label(self) -> str:
        """The sentence to print beside the number."""
        unit = f" {self.unit}" if self.unit else ""
        return f"{self.value}{unit} ± {self.std}{unit} ({self.kind}: {MEANING[self.kind]})"

    def as_dict(self) -> dict[str, Any]:
        return {"value": self.value, "std": self.std, "kind": self.kind, "method": self.method,
                "unit": self.unit, "meaning": MEANING[self.kind]}


def combine(*estimates: Estimate, assume_independent: bool = False) -> Estimate:
    """Add standard uncertainties in quadrature, and refuse to do it silently across kinds.

    The quadrature sum is only right when the sources are independent, and it is only *meaningful* when the
    kinds are the same: adding an aleatoric and an epistemic estimate produces a number that is neither, and
    the caller has to say that is what they want.
    """
    if not estimates:
        raise ValueError("combine needs at least one estimate")
    kinds = {estimate.kind for estimate in estimates}
    if len(kinds) > 1 and not assume_independent:
        raise ValueError(
            f"combining {', '.join(sorted(kinds))} estimates in quadrature assumes they are independent and "
            "produces a total; pass assume_independent=True to state that, or report them apart"
        )
    total = sum(estimate.std ** 2 for estimate in estimates) ** 0.5
    kind = "total" if len(kinds) > 1 else next(iter(kinds))
    return Estimate(
        value=estimates[0].value,
        std=total,
        kind=kind,
        method="+".join(sorted({e.method or e.kind for e in estimates})),
        unit=estimates[0].unit,
    )
