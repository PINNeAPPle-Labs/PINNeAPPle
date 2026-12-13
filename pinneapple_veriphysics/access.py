"""What a verification can actually reach on a model it did not train.

The adapter already answers the hard question honestly: a model that only predicts gets ``NOT RUN``
for the checks that need gradients, units or state, with the reason in the message, rather than a
silent downgrade. What it did not offer was the answer *before* running anything — "given this
model, which checks can be attempted at all, and what do I have to accept as absent?" — which is the
question asked when choosing what to hand to VeriPhysics in the first place.

This module derives that from the model itself, and it derives it and does not guess:

- **predictions** are the one thing every model has, because it is what makes it a model;
- **gradients** are either analytical (the adapter was given a ``jacobian``), finite-difference
  (possible from predictions alone), or absent when the input is not differentiable;
- **state** exists only for a stateful protocol;
- **units**, **architecture**, **training data** and **governing equations** are not reachable
  through this adapter at all. They are listed as absent rather than as "unknown", because a check
  that needs them is ``NOT RUN`` — and the difference between "we could not" and "we did not ask"
  matters when the answer is about credibility.

    from pinneapple_veriphysics.access import describe, enabled

    print(describe(model))
    enabled(model)["analytic_gradient"]      # False, with the reason

Nothing here runs the model except where the descriptor needs one probe to see whether an analytic
Jacobian exists; that is one call on one point, and the adapter records the reason when it fails.
"""
from __future__ import annotations

from dataclasses import dataclass, field

#: Which access a check needs, keyed by the check's own name in the adapter's report. The values are
#: the attribute of :class:`ModelAccess` the check depends on; a check whose requirement is absent is
#: NOT RUN, never PASS.
_CHECK_NEEDS: dict[str, str] = {
    "output shape": "predictions",
    "finite outputs": "predictions",
    "deterministic in evaluation mode": "predictions",
    "analytic gradient against finite differences": "analytic_gradients",
    "units declared": "units",
    "stateful protocol": "state",
}


@dataclass(frozen=True)
class ModelAccess:
    """What can be reached on one model. Absent is stated, never left ambiguous."""

    subject: str
    framework: str = "unknown"
    predictions: bool = True
    analytic_gradients: bool = False
    finite_difference_gradients: bool = True
    state: bool = False
    units: bool = False
    architecture: bool = False
    training_data: bool = False
    governing_equations: bool = False
    reasons: dict[str, str] = field(default_factory=dict)

    def has(self, what: str) -> bool:
        return bool(getattr(self, what, False))

    def reason(self, what: str) -> str:
        return self.reasons.get(what, "")


def access(model) -> ModelAccess:
    """Read what one ``PhysicsModel`` exposes. No inference beyond the attributes it declares."""
    contract = getattr(model, "contract", None)
    framework = getattr(contract, "framework", "unknown") if contract is not None else "unknown"
    units = bool(getattr(contract, "units", None)) if contract is not None else False
    state_names = tuple(getattr(contract, "state_names", ()) or ()) if contract is not None else ()
    gradient_source = getattr(contract, "gradient_source", "") if contract is not None else ""

    # The adapter keeps these private on purpose; the descriptor is the read-only door onto them.
    has_jacobian = getattr(model, "_jacobian", None) is not None
    has_step = getattr(model, "_step", None) is not None

    reasons = {
        "predictions": "every model has this: it is what makes it a model",
        "analytic_gradients": (
            "the adapter was given a jacobian" if has_jacobian
            else f"the model declares {gradient_source or 'no gradient source'}: only finite "
                 f"differences of the predictions are available"
        ),
        "finite_difference_gradients": "always available from predictions, at the accuracy of the step",
        "state": ("the adapter was given a step function" if has_step
                  else "the model declares no state: the history checks cannot follow it"),
        "units": ("the contract declares units" if units
                  else "no unit is declared: the dimensional checks cannot run on this model"),
        "architecture": "not reachable through the adapter: it holds a callable, not a graph",
        "training_data": "not reachable through the adapter: it is not asked for one",
        "governing_equations": "not reachable through the adapter: the equations come from the problem, "
                               "not from the model",
    }

    return ModelAccess(
        subject=getattr(model, "subject", type(model).__name__),
        framework=framework,
        predictions=True,
        analytic_gradients=has_jacobian,
        finite_difference_gradients=True,
        state=has_step or bool(state_names),
        units=units,
        reasons=reasons,
    )


def enabled(model) -> dict[str, bool]:
    """Per check the adapter knows, whether this model can attempt it at all."""
    reaches = access(model)
    return {check: reaches.has(need) for check, need in _CHECK_NEEDS.items()}


def describe(model) -> str:
    """One sentence a reviewer can paste: what is reachable, what is not, and why."""
    reaches = access(model)
    missing = [name for name in ("analytic_gradients", "state", "units") if not reaches.has(name)]
    present = [name for name in ("analytic_gradients", "state", "units") if reaches.has(name)]
    parts = [f"{reaches.subject} ({reaches.framework}) exposes predictions"]
    if present:
        parts.append("and " + ", ".join(present))
    sentence = " ".join(parts) + "."
    if missing:
        sentence += " Absent, so the checks that need them are NOT RUN: " + "; ".join(
            f"{name} -- {reaches.reason(name)}" for name in missing) + "."
    return sentence
