"""The three decisions, the domain they rest on, and the fault campaign that measures how well the checks discriminate.

The states follow the taxonomy the package already implements
(:mod:`pinneapple_veriphysics.contracts`): ``accepted`` / ``conditional`` / ``inconclusive`` / ``rejected``, rendered
here as APPROVED / APPROVED WITH CONDITIONS / UNVERIFIED / REJECTED. Nothing in this module decides a state by itself:
it runs the checks of :mod:`vp_trust.checks`, hands them to a contract declared as a file, and reports what the
contract said.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import numpy as np

from pinneapple_veriphysics.check_record import CheckReport
from pinneapple_veriphysics.contracts import PhysicsContract
from pinneapple_veriphysics.validated_domain import DomainPolicy, GeometryEvidence, ValidatedDomain

from . import config, models, volume
from .checks import FieldCase, battery, reference_checks, state_of

__all__ = ["CONTRACT", "leave_one_out", "build_domain", "domain_rule", "assess", "decide", "perturb",
           "fault_campaign", "three_scenarios"]

#: The physics contract of a steady incompressible field, as a file would carry it. A check that did not run is
#: missing evidence and makes the verdict inconclusive -- never a pass, and never a rejection either.
CONTRACT = PhysicsContract(
    name="ahmed_body_steady_incompressible_field",
    model_type="field_surrogate",
    physics="incompressible-flow",
    # ``wall_condition`` is deliberately not required: the sampling lattice resolves no boundary layer, so the check
    # cannot run on a prediction. It is imposed by the solver and verified there (``pinneapple_check`` PC203 on the
    # case and the y+ record of the run), which is where a wall condition can actually be measured.
    required_checks=("mass_conservation", "continuity", "momentum_balance", "pressure_bounds",
                     "field_scalar_consistency", "reference_field", "reference_drag", "validated_domain"),
    assumptions={"incompressible": True, "steady": True, "isothermal": True, "rho_kg_m3": 1.225,
                 "pressure": "kinematic (m2/s2)"},
    acceptance={"out_of_domain_policy": "conditional"},
    missing_evidence_policy="inconclusive",
    version="1",
)


# ── the validated domain ───────────────────────────────────────────────────────────────────────────────────
def leave_one_out(ds, family: str = "pod_gp", k: int = 6, seed: int | None = None) -> dict[str, dict[str, Any]]:
    """Every design predicted by a model that did not see it, with the error of that prediction.

    This is the evidence the validated domain is built from: an error measured on a design the model was not trained
    on. ``k``-fold rather than leave-one-out so that each fit still has a training set of the size the deployed model
    has; the fold assignment is seeded and recorded.
    """
    seed = config.load()["seeds"]["models"] if seed is None else seed
    rng = np.random.default_rng(seed)
    ids = list(ds.ids)
    order = rng.permutation(len(ids))
    folds = [list(np.array(ids)[order[i::k]]) for i in range(k)]
    out: dict[str, dict[str, Any]] = {}
    lat = volume.lattice()
    for f, held in enumerate(folds):
        train = [i for i in ids if i not in held]
        pipe = models.fit(ds, train, name=f"fold{f}", family=family)
        for rid in held:
            i = ds.ids.index(rid)
            p = {k: float(ds.X[i, j]) for j, k in enumerate(models.INPUTS)}
            mask = (np.asarray(ds.fields["inside"][i], bool) if "inside" in ds.fields
                    else np.zeros(len(lat.points), bool))
            pred = pipe.query(p, rid=rid, inside=mask)
            ref = FieldCase(id=rid, params=p, U=np.asarray(ds.fields["U"][i], float).reshape(-1, 3),
                            p=np.asarray(ds.fields["p"][i], float), inside=mask,
                            cp=np.asarray(ds.fields["cp"][i], float), cd=float(ds.Y[i, 0]), cl=float(ds.Y[i, 1]),
                            cd_pressure=float(ds.Y[i, 2]), source="reference")
            checks = battery(pred, ref)
            by = {c.name: c for c in checks}
            u = np.array([[(p[k] - ds.bounds[k][0]) / (ds.bounds[k][1] - ds.bounds[k][0]) for k in models.INPUTS]])
            out[rid] = {"cd_error": float(abs(pred.cd - ref.cd) / abs(ref.cd)),
                        "mass": float(by["conservation/mass_balance"].value),
                        "continuity": float(by["conservation/continuity"].value),
                        "momentum": float(by["physics/momentum_balance"].value),
                        "field": float(by["validation/reference_field"].value),
                        "cd_std": float(pipe.scalars["CD"].predict(u)[1][0]),
                        "params": p}
    return out


def domain_rule(ds, loo: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """The coverage radius, from the plan's own spacing -- a property of the design of experiments, not of a verdict.

    One design spacing: the median nearest-neighbour distance of the measured plan in the unit design cube. A query is
    supported only where at least two independent measurements lie within that distance and bracket it.

    The first version of this rule used two spacings, and it is kept in the record because of what it showed: in a
    three-dimensional box, twice the median spacing reaches most of the cube, so every query inherited the failure of
    the worst design anywhere near it and 15 of the 20 measured designs failed their own coverage test. Two spacings
    is not a local statement at this dimension and density; one spacing is. Nothing about the *tolerances* changed
    with this correction, and no model verdict depends on it -- the physics and reference checks decide A and B
    identically under either radius. Only whether a prediction can be called *supported* rests on it.
    """
    X = ds.unit_x()
    # the ruler is the *planned* design of experiments -- the maximin points fixed before the campaign ran -- not every
    # design that happens to be measured. Measuring more designs then densifies the evidence without moving the scale
    # the evidence is judged on, which is the property a threshold needs if it is going to mean anything later.
    purpose = getattr(ds, "purpose", None) or []
    planned = [i for i, p in enumerate(purpose) if p == "doe"] or list(range(len(X)))
    Xp = X[planned]
    dp = np.linalg.norm(Xp[:, None, :] - Xp[None, :, :], axis=-1)
    np.fill_diagonal(dp, np.inf)
    spacing = float(np.median(dp.min(1)))
    # the support condition counts *every* measured design, not only the planned ones: what a query needs is measured
    # company inside the radius, and extra measurements are exactly what reinforcement provides
    d = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=-1)
    np.fill_diagonal(d, np.inf)
    counts = (d <= spacing).sum(1)
    counts_2x = (d <= 2.0 * spacing).sum(1)
    return {"rule": "one design spacing: the median nearest-neighbour distance of the measured plan in the unit cube",
            "median_nn": spacing, "radius": spacing, "radius_two_spacings": 2.0 * spacing,
            "designs_with_two_neighbours": int((counts >= 2).sum()),
            "designs_with_two_neighbours_at_two_spacings": int((counts_2x >= 2).sum()),
            "designs": int(len(counts)), "n_evidence": len(loo)}


def build_domain(ds, loo: dict[str, dict[str, Any]], rule: dict[str, Any],
                 model_id: str = "ahmed-body-steady-rans-v1") -> ValidatedDomain:
    """The validated domain, from the held-out errors of every design the campaign measured."""
    # the *effective* thresholds of ``results/tolerances.json``: the declared ones raised to twice the level the
    # reference field itself leaves, which is the level a prediction is actually judged against
    from .checks import tolerances as effective_tolerances

    tol = effective_tolerances()
    tol_cd, tol_field = float(tol["reference_agreement_cd"]), float(tol["reference_agreement_field"])
    physics_tols = (float(tol["mass_conservation"]), float(tol["continuity_residual"]),
                    float(tol["momentum_residual"]), tol_field)
    # the calibrated uncertainty: the cross-conformal 90 % half width of the held-out CD residuals
    resid = np.array([abs(v["cd_error"]) for v in loo.values()])
    uncertainty_tol = float(np.quantile(resid, 0.9)) * 1.5 if len(resid) else 0.0
    bounds = {k: tuple(config.load()["design_space"][k]) for k in models.INPUTS}
    evidence = []
    for rid, v in loo.items():
        p = v["params"]
        evidence.append(GeometryEvidence(
            point=tuple(float(p[k]) for k in models.INPUTS), model_id=model_id, reference_id=rid,
            independent=True, reference_error=float(v["cd_error"]),
            physics_errors=(v["mass"], v["continuity"], v["momentum"], v["field"]),
            uncertainty=float(abs(v["cd_error"]))))
    training = [tuple(float(ds.X[i, j]) for j in range(len(models.INPUTS))) for i in range(len(ds.ids))]
    policy = DomainPolicy(reference_tol=max(tol_cd, tol_field), physics_tols=physics_tols,
                          uncertainty_tol=uncertainty_tol, radius=float(rule["radius"]), min_neighbors=2)
    return ValidatedDomain(bounds=bounds, model_id=model_id, policy=policy, training=training, evidence=evidence)


def assess(domain: ValidatedDomain, params: dict[str, float]) -> dict[str, Any]:
    """The domain's verdict on a query, with the distance to the nearest measured design in the unit cube."""
    out = dict(domain.assess({k: float(params[k]) for k in models.INPUTS}))
    space = config.load()["design_space"]

    def unit(values: Sequence[float]) -> np.ndarray:
        return np.array([(float(values[i]) - space[k][0]) / (space[k][1] - space[k][0])
                         for i, k in enumerate(models.INPUTS)])

    q = unit([params[k] for k in models.INPUTS])
    pts = np.array([unit(e.point) for e in domain.evidence]) if domain.evidence else np.zeros((0, 3))
    out["distance"] = float(np.min(np.linalg.norm(pts - q, axis=1))) if len(pts) else float("inf")
    return out


# ── one decision ───────────────────────────────────────────────────────────────────────────────────────────
def decide(pred: FieldCase, ref: FieldCase | None, domain: ValidatedDomain, ref_meta: dict[str, Any] | None = None,
           *, label: str = "") -> dict[str, Any]:
    """Run the battery, apply the contract, and return the decision with everything behind it."""
    dom = assess(domain, pred.params)
    checks = battery(pred, ref, domain=dom)
    report = CheckReport.of(f"VeriPhysics on {pred.id}", checks, subject=label or pred.id)
    whatever = CONTRACT.evaluate(report, domain_verdict=dom)
    state, why = state_of(report, whatever.status)
    out = {"model": pred.id, "label": label, "params": pred.params, "state": state, "contract": whatever.status,
           "reason": whatever.reason, "why": why, "domain": dom, "report": report.to_dict(),
           "contract_record": whatever.to_dict(), "reference_id": ref.id if ref is not None else None,
           "scalars": {"CD": pred.cd, "CL": pred.cl, "CD_pressure": pred.cd_pressure},
           "reference_scalars": ({"CD": ref.cd, "CL": ref.cl, "CD_pressure": ref.cd_pressure}
                                 if ref is not None else None)}
    if ref_meta is not None:
        out["reference_report"] = reference_checks(ref_meta).to_dict()
    return out


# ── fault injection ───────────────────────────────────────────────────────────────────────────────────────
def perturb(field: FieldCase, kind: str, intensity: float, *, other: FieldCase | None = None,
            rng: np.random.Generator | None = None) -> FieldCase:
    """A controlled perturbation of a good prediction -- always labelled as one, never presented as a model failure.

    ``kind`` is one of ``speed_scale`` (multiply the velocity), ``pressure_offset`` (a constant pressure bias),
    ``wake_fill`` (blend the wake towards the freestream, erasing the separation), ``noise`` (white noise at
    ``intensity`` times the local speed), ``blur`` (smooth the field, losing the small structures) or ``swap`` (the
    field of another design on this design's geometry).
    """
    lat = volume.lattice()
    U, p = np.array(field.U, float), np.array(field.p, float)
    uref = max(float(field.params.get("speed", 1.0)), 1e-9)
    if kind == "speed_scale":
        # a field of the same flow at a different freestream: velocity scales with U, pressure with U^2, so Cp and the
        # shape of everything stay identical and only the magnitude moves. The force coefficients move with q = U^2/2,
        # which is what makes this perturbation the honest test of "is the reference the thing that catches it".
        U = U * (1.0 + intensity)
        p = p * (1.0 + intensity) ** 2
        field = replace(field, cd=field.cd * (1.0 + intensity) ** 2 if field.cd is not None else None,
                        cl=field.cl * (1.0 + intensity) ** 2 if field.cl is not None else None,
                        cd_pressure=(field.cd_pressure * (1.0 + intensity) ** 2
                                     if field.cd_pressure is not None else None))
    elif kind == "pressure_offset":
        # a constant pressure bias: invisible to the momentum equation (it differentiates the field) and invisible to
        # a pressure datum, but not to Cp, which is why the skin field is shifted with the volume it is derived from
        p = p + intensity * uref ** 2
        field = replace(field, cp=field.cp + 2.0 * intensity if field.cp is not None else None)
    elif kind == "wake_fill":
        x = lat.points[:, 0]
        w = np.clip((x - 1.05) / 0.6, 0.0, 1.0)[:, None] * intensity
        U = U + w * (np.array([uref, 0.0, 0.0]) - U)
    elif kind == "noise":
        rng = rng or np.random.default_rng(0)
        U = U + intensity * uref * rng.standard_normal(U.shape)
    elif kind == "blur":
        g = U.reshape(lat.shape + (3,))
        for _ in range(max(1, int(round(intensity * 6)))):
            g = 0.5 * g + 0.125 * (np.roll(g, 1, 0) + np.roll(g, -1, 0) + np.roll(g, 1, 2) + np.roll(g, -1, 2))
        U = g.reshape(-1, 3)
    elif kind == "swap":
        if other is None:
            raise ValueError("swap needs the other design's field")
        U, p = np.array(other.U, float), np.array(other.p, float)
    else:
        raise ValueError(f"unknown perturbation {kind!r}")
    return replace(field, id=f"{field.id}+{kind}({intensity:g})", U=U, p=p, source="perturbed",
                   note=f"controlled perturbation {kind} at intensity {intensity:g}; not a model failure")


def fault_campaign(field: FieldCase, ref: FieldCase, *, kinds: tuple[str, ...] = ("speed_scale", "pressure_offset",
                                                                                 "wake_fill", "noise", "blur"),
                   intensities: tuple[float, ...] = (0.01, 0.02, 0.05, 0.1, 0.2), other: FieldCase | None = None,
                   seed: int | None = None) -> dict[str, Any]:
    """Detection rate of each check family against each perturbation and intensity, plus the clean controls.

    A detection is a *fail* in at least one physics or conservation check; the table also says which one, because a
    check that only fires together with the reference comparison is not independent evidence of the physics.
    """
    seed = config.load()["seeds"]["faults"] if seed is None else seed
    rng = np.random.default_rng(seed)
    rows = []
    clean = battery(field, ref)
    rows.append({"kind": "clean", "intensity": 0.0, "detected": any(c.status == "fail" for c in clean),
                 "fired": [c.name for c in clean if c.status == "fail"], "values":
                     {c.name: c.value for c in clean}})
    physics = ("conservation/mass_balance", "conservation/continuity", "physics/momentum_balance",
               "physics/pressure_bounds", "physics/wall_velocity", "consistency/field_against_scalars")
    for kind in kinds:
        for a in intensities:
            pert = perturb(field, kind, a, other=other, rng=rng)
            checks = battery(pert, ref)
            fired = [c.name for c in checks if c.status == "fail"]
            rows.append({"kind": kind, "intensity": a, "detected": bool(fired), "fired": fired,
                         "physics_fired": [f for f in fired if f in physics],
                         "values": {c.name: c.value for c in checks}})
    kinds_all = sorted({r["kind"] for r in rows if r["kind"] != "clean"})
    summary = {}
    for k in kinds_all:
        sub = [r for r in rows if r["kind"] == k]
        summary[k] = {"detection_rate": float(np.mean([r["detected"] for r in sub])),
                      "physics_detection_rate": float(np.mean([bool(r["physics_fired"]) for r in sub])),
                      "first_detected_at": next((r["intensity"] for r in sub if r["detected"]), None),
                      "fires": sorted({f for r in sub for f in r["fired"]})}
    return {"clean": rows[0], "rows": rows, "summary": summary,
            "clean_acceptance": not rows[0]["detected"], "n": len(rows) - 1}


def three_scenarios(ds, pipes: dict[str, models.Pipeline], refs: dict[str, FieldCase], domain: ValidatedDomain,
                    plan: dict[str, Any]) -> dict[str, Any]:
    """The three answers: supported, violated, and one the evidence does not cover."""
    def ref_case(rid: str) -> FieldCase:
        return refs[rid]

    out: dict[str, Any] = {}
    for key, spec in plan.items():
        params = {k: float(v) for k, v in spec["params"].items()}
        pipe = pipes[spec["model"]]
        pred = pipe.query(params, rid=spec.get("id", key))
        ref = ref_case(spec["reference"]) if spec.get("reference") else None
        label = spec.get("label", key)
        out[key] = decide(pred, ref, domain, spec.get("meta"), label=label)
        out[key]["scenario"] = key
    return out
