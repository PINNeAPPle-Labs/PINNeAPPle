""""The parecer of a hull-resistance result: what was verified, what was validated, against what, inside which scope,
and what is missing before anyone signs it.

The problem this exists for: a campaign can be precise and still be untrusted. "Resistance within 1.5 %" is a claim
whose meaning depends on the mesh, the turbulence model, the run length, the water the model was towed in and the
region of the design space it covers. Without that recorded next to the number, a reviewer has nothing to check and a
customer has no reason to believe it -- which is exactly the complaint that started this. So every campaign run and
every surrogate built from one leaves with a :class:`~pinneapple_veriphysics.validation_case.ValidationCase`:

* **checks** -- the ones that ran, with their value and threshold, and the ones that could not be asked as *not run*
  (never as a pass): mesh quality, y+ inside the wall-function range, the resistance settled over the last third of
  the run, grid convergence when two meshes exist, the profile's own required checks, the surrogate's held-out error
  and the coverage of its conformal interval;
* **references** -- comparisons with evidence independent of the prediction: the ITTC-57 friction line for the
  friction part, a finer mesh for the numerical part, and the CFD dataset itself for a surrogate. A reference is only
  recorded with its measured error in percent and the tolerance it is judged against;
* **the decision** -- ``validated`` needs the requirements *and* an authorised expert approval inside a documented
  scope. This module does not approve anything: it assembles the evidence, states the status the evidence supports,
  and names what is missing. The signature is the engineer's, and the document says so.

    from pinneapple_autolab.domains.ship_verdict import parecer_of_run, parecer_of_surrogate

    p = parecer_of_run(params, meta, out_html="runs/wigley/veriphysics.html")
    print(p["status"], p["reason"])
    print(p["dossier"])                      # the HTML an engineer files, or a customer's quality process accepts

What it is not: a certification, and not a second implementation of the checks. The numbers come from the run's own
metadata (``qa_checks``) and from the study's benchmark; this module only decides what they mean together.
"""
from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from typing import Any

from pinneapple_veriphysics.usecase import ValidationProfile
from pinneapple_veriphysics.validation_case import (
    ApplicabilityFacts,
    CheckVerdict,
    ModelVersion,
    ProblemRef,
    ReferenceComparison,
    RunProvenance,
    UncertaintyEvidence,
    ValidationCase,
)

from . import ship as S

__all__ = ["profile", "problem_of", "model_of_run", "checks_of_run", "references_of_run", "case_of_run",
           "parecer_of_run", "checks_of_surrogate", "references_of_surrogate", "case_of_surrogate",
           "parecer_of_surrogate", "DEFAULT_USE"]

DEFAULT_USE = ("screen hull resistance and the pressure field of a design candidate before the expensive CFD, "
               "for early design exploration")
TOLERANCE_PCT = 3.0          # the error the declared use accepts on Ct against a finer mesh
ITTC57_TOLERANCE_PCT = 10.0  # ... and on Cf against the ITTC-57 line: a wall-function RANS at this mesh answers the
#                              friction to a few percent, so a 3 % band around a flat-plate correlation would reject a
#                              run for being what it is; the band is stated here rather than widened after a failure
YPLUS_RANGE = (30.0, 300.0)
SETTLED_MAX = 0.05           # relative spread of Rt over the last third of the run


def profile(target_error_pct: float = TOLERANCE_PCT, consequence: str = "medium",
            requested_use: str = DEFAULT_USE, objective: str = "exploratory") -> ValidationProfile:
    """The declared use, as the case needs it: what the number is for, how wrong it may be, and what evidence the
    answer requires (a benchmark or a numerical reference, not "none")."""
    return ValidationProfile(
        name="hull resistance screening",
        objective=objective,
        primary_metric="Ct (total resistance coefficient)",
        target_error_pct=float(target_error_pct),
        reference_evidence=("benchmark", "numerical reference"),
        critical_quantities=("Ct", "Cf"),
        critical_regions=(),
        required_checks=("mesh_quality", "yplus", "resistance_settled"),
        consequence=consequence,
        decision=requested_use,
        notes="Captive hull, no sinkage or trim, no propeller, displacement forms with LCB amidships.")


def problem_of(params: Mapping[str, float]) -> ProblemRef:
    """The physical problem a run answers, described well enough to rebuild it from the document."""
    hull, speed = S.design(params)
    return ProblemRef(
        description=(f"Resistance and free-surface flow of a {hull.L:g} m model hull at {speed:.3f} m/s "
                     f"(Fr {hull.froude(speed):.3f}, Re {hull.reynolds(speed):.3g})"),
        pde="incompressible Navier-Stokes + volume-of-fluid transport, RANS k-omega SST",
        geometry=(f"separable hull form L/B {params['L_B']:g}, B/T {params['B_T']:g}, Cb {params['cb']:g}, "
                  f"B {hull.B:.4g} m, T {hull.T:.4g} m"),
        parameters=tuple((k, float(v)) for k, v in (("L_B", params["L_B"]), ("B_T", params["B_T"]),
                                                    ("cb", params["cb"]), ("Fr", params["Fr"]),
                                                    ("speed_m_s", speed))),
        conditions=tuple(f"{k}: {v}" for k, v in S.CONDITIONS.items()))


def model_of_run(meta: Mapping[str, Any]) -> ModelVersion:
    """The solver as the model: its name, the mesh family it ran on, and a digest of the case it was given."""
    cfg = {"mesh": meta.get("mesh"), "end_time": meta.get("end_time"), "speed": meta.get("speed"),
           "conditions": S.CONDITIONS, "froude": meta.get("Froude"), "reynolds": meta.get("Re")}
    return ModelVersion(name="OpenFOAM interFoam + VOF free surface (hull resistance)", version="v2606",
                        configuration=tuple(sorted(json.loads(json.dumps(cfg, default=str)).items())))


def checks_of_run(meta: Mapping[str, Any]) -> list[CheckVerdict]:
    """The checks the run's own metadata supports. A check the run cannot answer is recorded as *not run*."""
    out: list[CheckVerdict] = []
    cm = meta.get("checkmesh") or {}
    out.append(CheckVerdict("mesh_quality", "verification", cm.get("ok"), None, None,
                            f"checkMesh on {meta.get('cells')} cells: {'OK' if cm.get('ok') else 'flagged'}",
                            critical=True, evidence=str(meta.get("case", ""))))
    yp = (meta.get("yplus") or {}).get("mean")
    ok_y = None if yp is None else bool(YPLUS_RANGE[0] <= yp <= YPLUS_RANGE[1])
    out.append(CheckVerdict("yplus", "verification", ok_y, yp, YPLUS_RANGE[1],
                            f"mean y+ on the hull; wall functions need {YPLUS_RANGE[0]:g}-{YPLUS_RANGE[1]:g}",
                            critical=True))
    st = meta.get("Rt_settled")
    ok_s = None if st is None else bool(st <= SETTLED_MAX)
    out.append(CheckVerdict("resistance_settled", "verification", ok_s, st, SETTLED_MAX,
                            "relative spread of Rt over the last third of the run", critical=True))
    hist = meta.get("history") or []
    out.append(CheckVerdict("run_length", "verification", bool(hist) and float(hist[-1]["t"]) * float(
        meta.get("speed") or 1.0) >= 1.5 * S.MODEL_LENGTH, float(hist[-1]["t"]) if hist else None, None,
        "physical time solved, in hull lengths of travel", critical=False))
    gci = meta.get("gci")
    out.append(CheckVerdict("grid_convergence", "verification", None if not gci else bool(gci.get("ok")),
                            None if not gci else gci.get("gci_pct"),
                            None if not gci else gci.get("limit_pct"),
                            ("two meshes were not run for this case, so the discretisation error is unquantified"
                             if not gci else "GCI of the campaign mesh against the finer one"), critical=True))
    return out


def references_of_run(meta: Mapping[str, Any], finer: Mapping[str, Any] | None = None,
                      tolerance_pct: float = TOLERANCE_PCT,
                      ittc57_tolerance_pct: float = ITTC57_TOLERANCE_PCT) -> list[ReferenceComparison]:
    """The independent comparisons the run supports.

    The ITTC-57 line is a published correlation, independent of this solver: it judges the *friction* part. A finer
    mesh judges the total. Nothing here invents a towing-tank value for a hull this form: there is no measured
    resistance for the parametric family, and saying so is part of the parecer."""
    out: list[ReferenceComparison] = []
    cf, cf_ref = meta.get("Cf"), meta.get("Cf_ittc57")
    if cf and cf_ref:
        out.append(ReferenceComparison(
            "ittc57", "benchmark", "Cf (skin-friction coefficient)",
            value_pct=float(abs(cf - cf_ref) / cf_ref * 100.0), tolerance_pct=ittc57_tolerance_pct, independent=True,
            description=f"measured Cf {cf:.5f} against the ITTC-57 line {cf_ref:.5f} at the same Reynolds number",
            source="ITTC 1957 recommended procedure 7.5-02-03-01.4, Cf = 0.075/(log10(Re)-2)^2",
            covers=("Cf",)))
    if finer and finer.get("Ct") and meta.get("Ct"):
        out.append(ReferenceComparison(
            "finer_mesh", "numerical reference", "Ct (total resistance coefficient)",
            value_pct=float(abs(meta["Ct"] - finer["Ct"]) / abs(finer["Ct"]) * 100.0), tolerance_pct=tolerance_pct,
            independent=False,
            description=(f"Ct {meta['Ct']:.5f} on mesh {meta.get('mesh')} against {finer['Ct']:.5f} on "
                         f"{finer.get('mesh')}: a numerical reference, not an independent one"),
            source="the same solver on a finer mesh of the same case", covers=("Ct",)))
    return out


def case_of_run(params: Mapping[str, float], meta: Mapping[str, Any], *, finer: Mapping[str, Any] | None = None,
                actor: str = "campaign", target_error_pct: float = TOLERANCE_PCT) -> ValidationCase:
    """The case of one run: its model, its problem, its checks and its references, with the limits of the setup."""
    prof = profile(target_error_pct=target_error_pct)
    case = ValidationCase.open(profile=prof, model=model_of_run(meta), problem=problem_of(params),
                               requested_use=prof.decision, actor=actor,
                               title=f"Hull resistance, Fr {params['Fr']:g}, Cb {params['cb']:g}")
    case = case.with_checks(checks_of_run(meta), actor=actor)
    for ref in references_of_run(meta, finer, target_error_pct, ITTC57_TOLERANCE_PCT):
        case = case.with_reference(ref, actor=actor)
    case = case.with_provenance(provenance_of_run(meta), actor=actor)
    case = case.with_uncertainty(uncertainty_of_run(meta), actor=actor)
    case = case.with_applicability(applicability_of_run(params), actor=actor)
    case = case.with_limitations((
        "captive hull: no sinkage, no trim, no running attitude",
        "no propeller, no appendages, no roughness",
        "RANS with wall functions on a campaign mesh: the boundary layer is modelled, not resolved",
        "displacement forms with LCB amidships only, no bulb, no transom, no flare",
        "no towing-tank measurement exists for this parametric family; the only independent reference is the "
        "ITTC-57 friction line",
        "the bow, the waterline and the stern are covered by the field error of a surrogate, not by a local "
        "reference: no regional measurement is compared here",
    ), actor=actor)
    return case


def provenance_of_run(meta: Mapping[str, Any]) -> RunProvenance:
    """What reproducing the numbers needs: the solver and its version, the machine, the case digest, the tolerances
    and the compute. ``problems()`` on the result lists anything this run could not record."""
    import platform

    from pinneapple_simulation.naval import ship_resistance as SR
    return RunProvenance(
        tool="OpenFOAM interFoam (VOF free surface) + pinneapple_simulation.naval.ship_resistance",
        tool_version="v2606",
        python=platform.python_version(), platform=platform.platform(),
        code_sha256=digest({"case": meta.get("mesh"), "module": "ship_resistance",
                            "src_sha": digest(open(SR.__file__, "rb").read().decode("utf-8", "replace"))}),
        data_sha256=digest({"hull": meta.get("hull"), "speed": meta.get("speed"),
                            "end_time": meta.get("end_time")}),
        seeds=(0,),                                     # deterministic: no stochastic step in the solve
        tolerances=(("yplus_min", YPLUS_RANGE[0]), ("yplus_max", YPLUS_RANGE[1]),
                    ("settled_max", SETTLED_MAX), ("ct_tolerance_pct", TOLERANCE_PCT),
                    ("ittc57_tolerance_pct", ITTC57_TOLERANCE_PCT)),
        compute=(("mesh", str(meta.get("mesh"))), ("cells", str(meta.get("cells"))),
                 ("procs", str(meta.get("procs"))), ("seconds", f"{float(meta.get('seconds') or 0.0):.0f}")))


def uncertainty_of_run(meta: Mapping[str, Any]) -> UncertaintyEvidence:
    """The two uncertainty numbers a single run has: the spread of Rt over the settled part of the run (an
    uncalibrated disagreement bar -- the run is stable, which is not the same as correct) and, when two meshes were
    run, the grid-convergence index of the campaign mesh."""
    spread = meta.get("Rt_settled")
    gci = meta.get("gci")
    if gci and gci.get("gci_pct") is not None:
        return UncertaintyEvidence(
            method=f"Roache grid convergence index on {meta.get('mesh')} against {gci.get('finer', 'a finer mesh')}",
            calibrated=False, spread_pct=float(gci["gci_pct"]),
            limitation=("a GCI from two meshes is an estimate with the observed order assumed; it bounds the "
                        "discretisation of the integral, not the modelling error of RANS with wall functions"),
            evidence=str(gci))
    return UncertaintyEvidence(
        method="spread of Rt over the last third of the run (run-to-run stability, uncalibrated)",
        calibrated=False, spread_pct=None if spread is None else float(spread) * 100.0,
        limitation=("stability is not accuracy: this bar says the run stopped moving, and says nothing about the "
                    "discretisation or the turbulence model, which no single mesh can measure"),
        evidence=f"Rt_settled = {spread}")


def applicability_of_run(params: Mapping[str, float]) -> ApplicabilityFacts:
    """The region of the design space this campaign verified: the study's own variable ranges, and where this point
    sits relative to them."""
    ranges = tuple((v.name, float(v.lower), float(v.upper)) for v in S.VARIABLES)
    outside = tuple(v.name for v in S.VARIABLES
                    if not (v.lower - 1e-9 <= float(params[v.name]) <= v.upper + 1e-9))
    return ApplicabilityFacts(
        checked=True, requested_condition=", ".join(f"{k} = {float(v):g}" for k, v in params.items()),
        outside_variables=outside, verified_ranges=ranges,
        notes=("the ranges are the design space the campaign declares; a point inside them is an interpolation of "
               "the family, and nothing here says the family covers a real hull outside it",))


def parecer_of_run(params: Mapping[str, float], meta: Mapping[str, Any], *, finer: Mapping[str, Any] | None = None,
                   out_html: str | None = None, actor: str = "campaign",
                   target_error_pct: float = TOLERANCE_PCT) -> dict[str, Any]:
    """The status the evidence supports, why, and the dossier on disk. ``parecer["status"]`` is one of
    ``validated`` / ``review required`` / ``unvalidated`` / ``failed`` -- and no approval is written by this code."""
    case = case_of_run(params, meta, finer=finer, actor=actor, target_error_pct=target_error_pct)
    a = case.assess()
    out = {"status": a.status, "reason": a.reason, "failures": [f.title for f in a.failures],
           "warnings": [f.title for f in a.warnings], "not_run": [f.title for f in a.not_run],
           "checks": [c.to_dict() for c in case.checks], "references": [r.to_dict() for r in case.references],
           "case_id": case.case_id, "render": a.render(), "dossier": ""}
    if out_html:
        from pinneapple_veriphysics.dossier import ValidationDossier
        os.makedirs(os.path.dirname(os.path.abspath(out_html)) or ".", exist_ok=True)
        ValidationDossier.from_case(case).write(out_html)
        out["dossier"] = out_html
    return out


# ---------------------------------------------------------------------- the surrogate
def checks_of_surrogate(fields_error: float | None, scalar_error_pct: float | None, coverage: float | None,
                        in_domain: bool | None, field: str = "cp", target: str = "Ct",
                        coverage_target: float = 0.9) -> list[CheckVerdict]:
    """The checks a learned surrogate has to pass, with the numbers the benchmark measured: its held-out error on the
    scalar, its relative L2 on the field, the coverage of its conformal interval and whether the query was inside the
    region the data covers."""
    return [
        CheckVerdict(f"surrogate_{target}_accuracy", "validation",
                     None if scalar_error_pct is None else bool(scalar_error_pct <= TOLERANCE_PCT),
                     scalar_error_pct, TOLERANCE_PCT,
                     f"held-out relative error of {target} against the CFD", critical=True),
        CheckVerdict(f"surrogate_{field}_error", "validation", None if fields_error is None else bool(fields_error <= 0.1),
                     fields_error, 0.1, f"held-out relative L2 of the {field} field", critical=True),
        CheckVerdict("surrogate_coverage", "uncertainty",
                     None if coverage is None else bool(coverage >= coverage_target - 0.05), coverage, coverage_target,
                     "coverage of the conformal 90 % interval on held-out cases", critical=False),
        CheckVerdict("surrogate_in_domain", "applicability", in_domain,
                     None if in_domain is None else float(in_domain), None,
                     "the queried design inside the convex hull of the data the surrogate was trained on",
                     critical=True),
    ]


def references_of_surrogate(scalar_error_pct: float, target: str = "Ct",
                            tolerance_pct: float = TOLERANCE_PCT) -> list[ReferenceComparison]:
    """The CFD dataset as the surrogate's reference. It is a numerical reference and it is not independent: the
    surrogate was trained on the same solver, so this comparison says how well it learned the solver, not whether the
    solver is right -- the run's own case answers that."""
    return [ReferenceComparison(
        "cfd_dataset", "numerical reference", f"{target} against the held-out CFD cases",
        value_pct=float(scalar_error_pct), tolerance_pct=tolerance_pct, independent=False,
        description=f"held-out relative error of the surrogate on {target}",
        source="the campaign's own CFD runs (interFoam, this repository)", covers=(target,))]


def case_of_surrogate(*, scalar_error_pct: float, fields_error: float | None, coverage: float | None,
                      in_domain: bool | None, family: str, n_train: int, points: int, field: str = "cp",
                      target: str = "Ct", actor: str = "campaign",
                      target_error_pct: float = TOLERANCE_PCT) -> ValidationCase:
    """The case of a surrogate: what it was trained on, how it scored on cases it never saw, and where it stops."""
    prof = profile(target_error_pct=target_error_pct, consequence="medium")
    model = ModelVersion(name=f"{family} surrogate for {target} and {field}", version=f"{n_train} cases",
                         configuration=(("family", family), ("n_train", n_train), ("points", points), ("field", field),
                                        ("target", target)))
    problem = ProblemRef(description=f"hull resistance and {field} on the {points} template points of the family",
                        pde="learned map from design (L/B, B/T, Cb, Fr) to resistance and hull fields",
                        geometry="the parametric hull family of this repository",
                        conditions=tuple(f"{k}: {v}" for k, v in S.CONDITIONS.items()))
    case = ValidationCase.open(profile=prof, model=model, problem=problem, requested_use=prof.decision, actor=actor,
                               title=f"{family} surrogate, {target} and {field}")
    case = case.with_checks(checks_of_surrogate(fields_error, scalar_error_pct, coverage, in_domain, field, target),
                            actor=actor)
    for r in references_of_surrogate(scalar_error_pct, target, target_error_pct):
        case = case.with_reference(r, actor=actor)
    case = case.with_limitations((
        f"trained on {n_train} CFD cases of one parametric family: it reproduces that solver, it does not replace it",
        "it inherits every limit of the CFD it learned from (captive hull, no propeller, RANS wall functions)",
        "outside the sampled ranges the applicability check fails: the prediction there is an extrapolation",
    ), actor=actor)
    return case


def parecer_of_surrogate(*, scalar_error_pct: float, fields_error: float | None, coverage: float | None,
                         in_domain: bool | None, family: str, n_train: int, points: int,
                         out_html: str | None = None, field: str = "cp", target: str = "Ct",
                         actor: str = "campaign", target_error_pct: float = TOLERANCE_PCT) -> dict[str, Any]:
    """As :func:`parecer_of_run`, for a learned surrogate."""
    case = case_of_surrogate(scalar_error_pct=scalar_error_pct, fields_error=fields_error, coverage=coverage,
                             in_domain=in_domain, family=family, n_train=n_train, points=points, field=field,
                             target=target, actor=actor, target_error_pct=target_error_pct)
    a = case.assess()
    out = {"status": a.status, "reason": a.reason, "failures": [f.title for f in a.failures],
           "warnings": [f.title for f in a.warnings], "not_run": [f.title for f in a.not_run],
           "checks": [c.to_dict() for c in case.checks], "references": [r.to_dict() for r in case.references],
           "case_id": case.case_id, "render": a.render(), "dossier": ""}
    if out_html:
        from pinneapple_veriphysics.dossier import ValidationDossier
        os.makedirs(os.path.dirname(os.path.abspath(out_html)) or ".", exist_ok=True)
        ValidationDossier.from_case(case).write(out_html)
        out["dossier"] = out_html
    return out


def digest(obj: Any) -> str:
    """A short digest of anything JSON-able: what a report cites next to a number."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


def summarize_table(pareceres: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The campaign's parecer as one row per case: what the batch can and cannot claim."""
    n = len(pareceres)
    counts: dict[str, int] = {}
    for p in pareceres:
        counts[str(p.get("status"))] = counts.get(str(p.get("status")), 0) + 1
    return {"n": n, "by_status": counts,
            "failed_checks": sorted({c["check_id"] for p in pareceres for c in p.get("checks", [])
                                     if c.get("passed") is False}),
            "not_run": sorted({c["check_id"] for p in pareceres for c in p.get("checks", [])
                               if c.get("passed") is None})}
