"""Bounded repair proposals with independent geometry verification."""
from pinneapple_decision.verified_recovery import Diagnostic, recover


def repair_variant(initial, propose, validate, fingerprint, *, attempts=3, fallback=None):
    def verify(candidate):
        errors=tuple(validate(candidate))
        return Diagnostic("geometry_validation","; ".join(errors),not errors)
    return recover(initial,propose,verify,fingerprint,attempts=attempts,fallback=fallback)
