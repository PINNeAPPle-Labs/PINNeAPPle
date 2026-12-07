from pinneapple_core.workflows.industrial import closed_loop

def test_closed_loop():
    calls=[]
    def solver(x):
        calls.append(x)
        return x
    report=closed_loop(baseline_input=1,reference_solver=solver,
        reference_checks=lambda x:{"physical":"pass" if x==1 else "fail"},
        study=lambda evaluate:2,n_evaluations=1,assumptions=["test"],
        required_checks=["physical"])
    assert calls==[1,2]
    assert report["decision"]=="REJECT"

def test_missing_solver():
    report=closed_loop(baseline_input=1,reference_solver=lambda x:None,
        reference_checks=lambda x:{},study=lambda e:1,n_evaluations=1,
        assumptions=["test"],required_checks=["physical"])
    assert report["decision"]=="REVIEW"
    assert report["stages"]["baseline"]["status"]=="not_run"
