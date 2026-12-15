"""Physics contracts: what a model promises, in a file, and the verdict against the promises.

A verification report says what was checked. A contract says what had to be checked, and what happens when it was
not. Without it, "the checks passed" and "the checks that mattered passed" read the same, and a report with three
rows looks complete next to one with twenty.

The file is declarative and small (see ``docs/strategy/history_aware_verification.md`` §3.10)::

    model:
      name: neural_elastoplastic_model
      type: history_dependent
      physics: solid_mechanics
    assumptions:
      small_strain: true
      isothermal: true
    required_checks:
      - thermodynamic_dissipation
      - yield_surface_consistency
      - kuhn_tucker
    acceptance:
      negative_dissipation_allowed: false
      out_of_domain_policy: reject
    missing_evidence_policy: inconclusive

Two rules, both taken from the rest of the package:

* **a required check that did not run is missing evidence**, never a pass. What that does to the verdict is the
  contract's own decision (``missing_evidence_policy``), not a default hidden in the code;
* **an unknown check name is refused when the file is loaded**, because a contract that requires a check nobody
  implements is a contract that passes silently.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .check_record import CheckReport
from .findings import FAIL, NOT_RUN, PASS, WARNING

__all__ = ["PhysicsContract", "ContractVerdict", "CHECK_ALIASES", "KNOWN_CHECKS", "load_contract"]

#: Contract check name -> the report entry that answers it. A prefix match (``"monotone "``) covers the family of
#: monotonicity checks whose name carries the variable.
CHECK_ALIASES: dict[str, tuple[str, ...]] = {
    "thermodynamic_dissipation": ("Clausius-Duhem (dissipation >= 0)",),
    "second_law": ("second law (entropy production >= 0)",),
    "first_law": ("first law (energy balance)",),
    "stress_from_free_energy": ("stress equals the free-energy derivative",),
    "monotone_internal_variable": ("monotone ",),
    "algorithmic_tangent": ("analytic gradient against finite differences", "analytic tangent"),
    "yield_surface_consistency": ("Yield surface consistency",),
    "flow_rule_normality": ("Flow rule normality",),
    "kuhn_tucker": ("Kuhn-Tucker complementarity",),
    "stateful_protocol": ("stateful protocol",),
    "finite_outputs": ("finite outputs",),
    "units_declared": ("units declared",),
    # A steady flow field, checked where it is used: the conservation and momentum operators of ``pinneapple_check``,
    # the field gates of ``surrogate_gates`` and the domain of ``validated_domain`` report under these names.
    "mass_conservation": ("conservation/mass_balance",),
    "continuity": ("conservation/continuity",),
    "momentum_balance": ("physics/momentum_balance",),
    "pressure_bounds": ("physics/pressure_bounds",),
    "wall_condition": ("physics/wall_velocity",),
    "field_scalar_consistency": ("consistency/field_against_scalars",),
    "reference_field": ("validation/reference_field",),
    "reference_drag": ("validation/reference_drag",),
    "validated_domain": ("applicability/validated_domain",),
    # produced outside a CheckReport, by the history domain and the metamorphic module
    "trajectory_ood": (),
    "material_objectivity": (),
}

KNOWN_CHECKS = frozenset(CHECK_ALIASES)

_MISSING_POLICIES = ("inconclusive", "reject", "accept")
_OUT_OF_DOMAIN = ("reject", "conditional", "ignore")


@dataclass(frozen=True)
class PhysicsContract:
    """What the model promises, and what a verdict may do with each answer."""

    name: str
    model_type: str
    physics: str
    required_checks: tuple[str, ...] = ()
    assumptions: Mapping[str, Any] = field(default_factory=dict)
    acceptance: Mapping[str, Any] = field(default_factory=dict)
    missing_evidence_policy: str = "inconclusive"
    version: str = "1"
    source: str = ""

    def __post_init__(self) -> None:
        if not self.name or not self.model_type or not self.physics:
            raise ValueError("a contract needs model.name, model.type and model.physics")
        unknown = [c for c in self.required_checks if c not in KNOWN_CHECKS]
        if unknown:
            raise ValueError(f"unknown check(s) {sorted(unknown)}; known: {sorted(KNOWN_CHECKS)}")
        if len(set(self.required_checks)) != len(self.required_checks):
            raise ValueError("required_checks has duplicates")
        if self.missing_evidence_policy not in _MISSING_POLICIES:
            raise ValueError(f"missing_evidence_policy must be one of {_MISSING_POLICIES}")
        policy = self.acceptance.get("out_of_domain_policy", "conditional")
        if policy not in _OUT_OF_DOMAIN:
            raise ValueError(f"out_of_domain_policy must be one of {_OUT_OF_DOMAIN}")

    # ---- the file ----------------------------------------------------------
    @classmethod
    def from_mapping(cls, data: Mapping[str, Any], *, source: str = "") -> PhysicsContract:
        model = data.get("model") or {}
        if not isinstance(model, Mapping):
            raise ValueError("model: must be a mapping")
        checks = data.get("required_checks") or ()
        if isinstance(checks, str):
            raise ValueError("required_checks must be a list, not a string")
        return cls(name=str(model.get("name", "")), model_type=str(model.get("type", "")),
                   physics=str(model.get("physics", "")), required_checks=tuple(str(c) for c in checks),
                   assumptions=dict(data.get("assumptions") or {}),
                   acceptance=dict(data.get("acceptance") or {}),
                   missing_evidence_policy=str(data.get("missing_evidence_policy", "inconclusive")),
                   version=str(data.get("version", "1")), source=source)

    @classmethod
    def from_file(cls, path: str | Path) -> PhysicsContract:
        """JSON, or YAML when the file says ``.yaml``/``.yml`` (PyYAML is a core dependency)."""
        p = Path(path)
        text = p.read_text(encoding="utf-8")
        if p.suffix.lower() in (".yaml", ".yml"):
            import yaml  # noqa: PLC0415 - imported where a YAML file is actually read

            data = yaml.safe_load(text)
        elif p.suffix.lower() == ".json":
            import json  # noqa: PLC0415

            data = json.loads(text)
        else:
            raise ValueError(f"{p.name}: expected .yaml, .yml or .json")
        if not isinstance(data, Mapping):
            raise ValueError(f"{p.name}: the top level must be a mapping")
        return cls.from_mapping(data, source=str(p))

    def to_dict(self) -> dict[str, Any]:
        return {"version": self.version,
                "model": {"name": self.name, "type": self.model_type, "physics": self.physics},
                "assumptions": dict(self.assumptions), "required_checks": list(self.required_checks),
                "acceptance": dict(self.acceptance), "missing_evidence_policy": self.missing_evidence_policy}

    # ---- the verdict -------------------------------------------------------
    def evaluate(self, *reports: CheckReport, domain_verdict: Mapping[str, Any] | None = None,
                 errors: Mapping[str, float] | None = None) -> ContractVerdict:
        """Judge every required check against the reports, in the order the contract wrote them.

        ``domain_verdict`` is the ``assess`` result of a history or parametric domain, used by the checks that no
        ``CheckReport`` carries (``trajectory_ood``) and by ``out_of_domain_policy``.
        """
        by_name: dict[str, Any] = {}
        for report in reports:
            for result in report.results:
                by_name.setdefault(result.name, result)

        outcomes: list[tuple[str, str, str]] = []          # (check, status, what the report said)
        for check in self.required_checks:
            result = self._lookup(check, by_name, domain_verdict)
            if result is None:
                outcomes.append((check, NOT_RUN, "no report carries this check"))
            else:
                status, detail = result
                outcomes.append((check, status, detail))

        failures = [c for c, status, _ in outcomes if status == FAIL]
        missing = [c for c, status, _ in outcomes if status == NOT_RUN]
        warnings = [c for c, status, _ in outcomes if status == WARNING]

        if failures:
            status, reason = "rejected", f"required check(s) failed: {', '.join(failures)}"
        elif missing and self.missing_evidence_policy == "reject":
            status, reason = "rejected", f"missing evidence for: {', '.join(missing)}"
        elif missing and self.missing_evidence_policy == "inconclusive":
            status, reason = "inconclusive", f"missing evidence for: {', '.join(missing)}"
        elif warnings:
            status, reason = "conditional", f"check(s) raised a warning: {', '.join(warnings)}"
        else:
            status, reason = "accepted", "every required check produced a verdict and none failed"

        out_of_domain = None
        if domain_verdict is not None and domain_verdict.get("status") != "EMPIRICALLY_SUPPORTED":
            out_of_domain = domain_verdict
            policy = self.acceptance.get("out_of_domain_policy", "conditional")
            if policy == "reject":
                status, reason = "rejected", f"outside the validated domain ({domain_verdict.get('reason')})"
            elif policy == "conditional" and status == "accepted":
                status, reason = "conditional", f"outside the validated domain ({domain_verdict.get('reason')})"

        acceptance_failures = self._acceptance_failures(errors or {})
        if acceptance_failures:
            status = "rejected"
            reason = "; ".join(acceptance_failures)

        return ContractVerdict(contract=self, status=status, reason=reason, outcomes=tuple(outcomes),
                               missing=tuple(missing), out_of_domain=out_of_domain)

    def _lookup(self, check: str, by_name: Mapping[str, Any],
                domain_verdict: Mapping[str, Any] | None) -> tuple[str, str] | None:
        for alias in CHECK_ALIASES.get(check, ()):
            if alias in by_name:
                result = by_name[alias]
                return result.status, result.message or result.name
            prefix = [r for name, r in by_name.items() if name.startswith(alias)]
            if prefix:
                worst = min(prefix, key=lambda r: {"fail": 0, "warning": 1, "not run": 2, "pass": 3}[r.status])
                return worst.status, worst.message or worst.name
        if check == "trajectory_ood" and domain_verdict is not None:
            supported = domain_verdict.get("status") == "EMPIRICALLY_SUPPORTED"
            detail = f"history domain: {domain_verdict.get('reason')}"
            return (PASS if supported else FAIL), detail
        return None

    def _acceptance_failures(self, errors: Mapping[str, float]) -> list[str]:
        problems = []
        if "relative_stress_error_max" in self.acceptance and "relative_stress_error" in errors:
            limit = float(self.acceptance["relative_stress_error_max"])
            measured = float(errors["relative_stress_error"])
            if measured > limit:
                problems.append(f"relative stress error {measured:.3g} above the accepted {limit:.3g}")
        if self.acceptance.get("negative_dissipation_allowed") is False:
            states = float(errors.get("negative_dissipation_states", 0.0))
            if states > 0:
                problems.append(f"{int(states)} state(s) dissipate negative energy, which the contract forbids")
        return problems


@dataclass(frozen=True)
class ContractVerdict:
    """The contract's decision, with the sentence that says why and the per-check record behind it."""

    contract: PhysicsContract
    status: str                      # accepted | conditional | inconclusive | rejected
    reason: str
    outcomes: tuple[tuple[str, str, str], ...] = ()
    missing: tuple[str, ...] = ()
    out_of_domain: Mapping[str, Any] | None = None

    def render(self) -> str:
        contract = self.contract
        lines = [f"Contract {contract.name} ({contract.model_type}, {contract.physics}): "
                 f"{self.status.upper()}", f"  reason: {self.reason}"]
        for check, status, detail in self.outcomes:
            lines.append(f"  [{status.upper()}] {check}: {detail}")
        if contract.assumptions:
            assumed = ", ".join(f"{k}={v}" for k, v in contract.assumptions.items())
            lines.append(f"  assumptions the checks rely on: {assumed}")
        if self.out_of_domain is not None:
            lines.append(f"  domain: {self.out_of_domain.get('status')} ({self.out_of_domain.get('reason')})")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {"contract": self.contract.to_dict(), "status": self.status, "reason": self.reason,
                "outcomes": [{"check": c, "status": s, "detail": d} for c, s, d in self.outcomes],
                "missing": list(self.missing),
                "out_of_domain": dict(self.out_of_domain) if self.out_of_domain else None}


def load_contract(path: str | Path) -> PhysicsContract:
    """Read a contract from a YAML or JSON file. An unknown check name raises here, not at evaluation time."""
    return PhysicsContract.from_file(path)
