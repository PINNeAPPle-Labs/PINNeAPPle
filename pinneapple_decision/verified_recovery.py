"""Bounded recovery with independent verification and isolated candidate states."""
from copy import deepcopy
from dataclasses import dataclass
from time import monotonic


@dataclass(frozen=True)
class Diagnostic:
    code: str
    detail: str
    approved: bool = False

@dataclass
class RecoveryResult:
    state: object
    approved: bool
    history: list
    reason: str

def recover(initial, propose, verify, fingerprint, *, fallback=None, attempts=5, seconds=60):
    """Callbacks must be side-effect-free; time budget is cooperative."""
    if attempts<1 or seconds<=0:
        raise ValueError("positive budgets required")
    checkpoint = deepcopy(initial)
    history, seen = [], set()
    start = monotonic()
    feedback = None
    for i in range(attempts):
        if monotonic()-start>=seconds:
            break
        try:
            action = fallback if fallback is not None and i==attempts-1 else propose
            candidate = action(deepcopy(checkpoint), feedback)
            key = fingerprint(candidate)
            if key in seen:
                feedback = Diagnostic("cycle", "Repeated candidate")
            else:
                seen.add(key)
                feedback = verify(deepcopy(candidate))
                if not isinstance(feedback, Diagnostic):
                    raise TypeError("Verifier must return Diagnostic")
                if feedback.approved and monotonic()-start<seconds:
                    history.append(feedback)
                    return RecoveryResult(candidate, True, history, "verified")
        except Exception as exc:
            feedback = Diagnostic("execution_error", type(exc).__name__)
        history.append(feedback)
    return RecoveryResult(checkpoint, False, history, "review_required")
