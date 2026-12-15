"""Local trusted-callable orchestration; no dynamic imports from user input."""
from dataclasses import asdict
from time import perf_counter

from pinneapple_analysis.verification.architecture_recommendation import recommend_architecture
from pinneapple_veriphysics.policy import GradePolicy, decide


def closed_loop(*, baseline_input, reference_solver, reference_checks, study,
                n_evaluations, assumptions, architecture_options=None, required_checks,
                surrogate_factory=None):
    if not assumptions or not required_checks or n_evaluations<1:
        raise ValueError("assumptions, required checks and positive study budget required")
    required=tuple(sorted(set(required_checks)))
    policy=GradePolicy(required=required,critical=required,min_coverage=1.,min_score=1.)
    report={"assumptions":list(assumptions),"stages":{},"decision":"REVIEW"}
    def grade(value):
        checks=reference_checks(value)
        rows=[{"code":k,"status":checks.get(k,"inconclusive")} for k in required]
        if any(c["status"] not in ("pass","fail","inconclusive") for c in rows):
            raise ValueError("invalid check status")
        decision,reasons=decide(rows,policy)
        return {"decision":decision,"reasons":reasons,"checks":rows}
    try:
        start=perf_counter()
        baseline=reference_solver(baseline_input)
        seconds=perf_counter()-start
    except (ImportError,FileNotFoundError) as exc:
        report["stages"]["baseline"]={"status":"not_run","reason":str(exc)}
        return report
    if baseline is None or isinstance(baseline,dict) and baseline.get("status") in ("not_run","failed"):
        report["stages"]["baseline"]={"status":"not_run"}
        return report
    report["stages"]["baseline"]={"seconds":seconds,**grade(baseline)}
    if report["stages"]["baseline"]["decision"]!="APPROVED":
        report["decision"]=report["stages"]["baseline"]["decision"]
        return report
    recommendation=recommend_architecture(**{**(architecture_options or {}),
        "solve_seconds":seconds,"n_evaluations":n_evaluations})
    report["recommendation"]=asdict(recommendation)
    evaluator=reference_solver
    if recommendation.recommended and recommendation.recommended[0]!="none" and surrogate_factory:
        evaluator=surrogate_factory(recommendation)
    report["study_evaluator"]="reference" if evaluator is reference_solver else "surrogate"
    candidate=study(evaluator)
    report["candidate"]=candidate
    try:
        verified=reference_solver(candidate)
    except (ImportError,FileNotFoundError) as exc:
        report["stages"]["reverification"]={"status":"not_run","reason":str(exc)}
        return report
    if verified is None or isinstance(verified,dict) and verified.get("status") in ("not_run","failed"):
        report["stages"]["reverification"]={"status":"not_run"}
        return report
    report["stages"]["reverification"]=grade(verified)
    report["decision"]=report["stages"]["reverification"]["decision"]
    return report
