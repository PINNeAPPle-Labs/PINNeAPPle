"""Evidence for individual equation checks, not physical validation."""
from .dimensional_checks import check_dimensions
from .equation_tools import compile_residual


def verify_equation(entity, ledger=None):
    from pinneapple_veriphysics.ledger import EvidenceLedger
    if ledger is None:
        ledger = EvidenceLedger()
    for name, check in (("syntax", compile_residual), ("dimensions", check_dimensions)):
        with ledger.run(entity.id + ":" + name, inputs_sha256=entity.fingerprint(),
                        tool="pinneapple_physics.foundation_verification") as rec:
            try:
                result = check(entity)
                rec.outputs = {"check": name, "dimensions": list(result) if name == "dimensions" else None}
                rec.passed = True
            except (ValueError, TypeError, KeyError, SyntaxError) as exc:
                rec.outputs = {"error": str(exc)}
                rec.passed = False
    return ledger
