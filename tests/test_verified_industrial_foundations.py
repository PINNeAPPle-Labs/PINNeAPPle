import numpy as np
import pytest

from pinneapple_analysis.verification.applicability import CalibratedDistance
from pinneapple_analysis.verification.ood_monitor import FeatureMonitor, select_candidates
from pinneapple_decision.verified_recovery import Diagnostic, recover
from pinneapple_design.geometry.brep.parameter_candidates import discover_candidates
from pinneapple_design.geometry.brep.semantic_mapping import Face, map_faces, transfer_tags


def test_ood_missing_and_far():
    detector=CalibratedDistance()
    assert detector.assess([0]).status=="unknown"
    rng=np.random.default_rng(42)
    detector.fit(rng.normal(size=(100,2)),rng.normal(size=(100,2)))
    assert detector.assess([100,100]).status=="outside"
    assert FeatureMonitor({"geometry":detector}).assess({})[0]=="unknown"
    assert list(select_candidates([1,3,2],2))==[1,2]

def test_recovery_fallback():
    result=recover({"x":0},lambda s,f:{"x":1},lambda s:Diagnostic("check","",s["x"]==2),lambda s:s["x"],fallback=lambda s,f:{"x":2},attempts=3)
    assert result.approved and result.state=={"x":2}
    assert result.history[1].code=="cycle"

def test_recovery_rejects():
    initial={"x":0}
    def propose(s,f):
        s["x"]=1
        return s
    result=recover(initial,propose,lambda s:Diagnostic("failed",""),lambda s:s["x"],attempts=2)
    assert not result.approved and result.state==initial=={"x":0}

def test_mapping_and_ambiguity():
    a=Face("a","plane",(0,0,0),1)
    b=Face("b","plane",(0,0,0),1)
    c=Face("c","plane",(0,0,0),1)
    mapping,rejected=map_faces([a],[b],tolerance=.1)
    assert transfer_tags({"a":"wall"},mapping)=={"b":"wall"}
    mapping,rejected=map_faces([a],[b,c],tolerance=.1)
    assert rejected["a"]=="ambiguous"
    with pytest.raises(ValueError):
        transfer_tags({"a":"wall"},mapping)

def test_parameter_candidates():
    p=discover_candidates([{"id":"f1","kind":"cylinder","radius":2}])
    assert p[0].value==2 and p[0].name=="f1:radius"


def test_step_descriptor_bridge():
    from pinneapple_design.geometry.brep.industrial_import import body_descriptors
    from pinneapple_design.geometry.brep.step import CadBody, CadFace
    body=CadBody("part","mock",1,1,((0,0,0),(1,1,1)),[CadFace(0,"cylinder",1,{"radius_m":.02})],1,1,True,True)
    assert discover_candidates(body_descriptors([body]))[0].value==.02
    body.valid=False
    with pytest.raises(ValueError):
        body_descriptors([body])

def test_adaptive_qualification():
    from pinneapple_analysis.verification.adaptive_qualification import refine
    result=refine(0,[],[1,2,3],lambda m,x:x,lambda x:x,sum,lambda m:m>=3,rounds=2,batch=1)
    assert result.approved and result.model==3 and result.acquired==1
    rejected=refine(0,[],[1],lambda m,x:x,lambda x:x,sum,lambda m:False)
    assert not rejected.approved and rejected.model is None

def test_ranking_metrics():
    from pinneapple_analysis.verification.ood_metrics import ranking_metrics
    assert ranking_metrics([0,0,1,1],[0,1,2,3])=={"auroc":1.0,"average_precision":1.0,"fpr95":0.0}
    assert ranking_metrics([0,1],[1,1])["auroc"]==.5


def test_constrained_variant():
    from pinneapple_design.geometry.brep.constrained_parameters import Bound, generate_variant
    bounds=[Bound("radius",1,4),Bound("wall",1,4)]
    constraints=[("clearance",lambda p:p["radius"]<p["wall"])]
    assert generate_variant({"radius":3,"wall":2},bounds,constraints,dict,lambda x:True)[0] is None
    assert generate_variant({"radius":1,"wall":2},bounds,constraints,dict,lambda x:True)[0]=={"radius":1,"wall":2}

def test_setup_transfer():
    from pinneapple_design.geometry.brep.setup_transfer import transfer_setup
    assert transfer_setup({"boundary_conditions":{"a":"wall"}},{"a":"b"})=={"boundary_conditions":{"b":"wall"}}
    with pytest.raises(ValueError):
        transfer_setup({"contacts":{"a":"contact"}},{})
    with pytest.raises(ValueError):
        transfer_setup({},{"a":"b","c":"b"})

def test_field_guard():
    from pinneapple_analysis.verification.field_applicability import (
        inference_guard,
        local_field_evidence,
        topology_evidence,
    )
    assert topology_evidence("a","b").status=="outside"
    assert inference_guard([topology_evidence(None,"a")],lambda:pytest.fail("must not predict"))["prediction"] is None
    assert inference_guard([topology_evidence("a","a")],lambda:42)["prediction"]==42
    assert local_field_evidence(CalibratedDistance(),[[1],[2]])[0].status=="unknown"


def test_study_surrogate():
    from pinneapple_design.geometry.brep.industrial_study import StudyCase
    from pinneapple_design.geometry.brep.study_surrogate import train_study
    cases=[StudyCase({"x":1},"approved","",2),StudyCase({"x":2},"rejected","",99)]
    result=train_study(cases,lambda p,r:r,sum,lambda m:m==2,minimum_cases=1)
    assert result.approved and result.model==2
    assert not train_study(cases,lambda p,r:r,sum,lambda m:True).approved

def test_recovery_journal(tmp_path):
    from pinneapple_decision.recovery_journal import append_event, checkpoint, restore
    path=tmp_path/"checkpoint.json"
    checkpoint(path,{"step":1})
    assert restore(path)=={"step":1}
    log=tmp_path/"events.jsonl"
    append_event(log,{"status":"rejected"})
    assert "rejected" in log.read_text()

def test_equivalence():
    from pinneapple_design.geometry.brep.equivalence import compare_invariants
    assert compare_invariants({"area":1},{"area":1.01},{"area":.02})[0]
    assert not compare_invariants({"area":1},{},{"area":.02})[0]

def test_feature_hypotheses():
    from pinneapple_design.geometry.brep.feature_hypotheses import recognize
    h=recognize([{"id":"a","kind":"cylinder"}])[0]
    assert "hole" in h.candidates and not h.confirmed

def test_residual_drift():
    from pinneapple_analysis.verification.residual_drift import residual_drift
    assert residual_drift(np.zeros(30),np.zeros(30),np.ones(30),np.zeros(30),permutations=99).status=="outside"


def test_cylinder_confirmation():
    from pinneapple_design.geometry.brep.feature_confirmation import classify_cylinder
    assert classify_cylinder("cylinder",-10,.1)=="concave_cylindrical_wall"
    assert classify_cylinder("cylinder",10,.1)=="convex_cylindrical_wall"
    assert classify_cylinder("cylinder",0,.1)=="unknown"

def test_plate_recipe_validation():
    from pinneapple_design.geometry.brep.parametric_recipe import PlateRecipe
    PlateRecipe(1,1,.1,((0,0,.1),)).validate()
    with pytest.raises(ValueError):
        PlateRecipe(1,1,.1,((0,0,.2),(.1,0,.2))).validate()

def test_linear_pattern():
    from pinneapple_design.geometry.brep.pattern_recognition import linear_pattern
    assert linear_pattern([[0,0,0],[1,0,0],[2,0,0]])["pitch"]==1
    assert linear_pattern([[0,0,0],[1,0,0],[3,0,0]]) is None


def test_industrial_recipes():
    from pinneapple_design.geometry.brep.industrial_recipes import HeatSinkRecipe, TubeRecipe
    TubeRecipe(1,.1,.08).validate()
    HeatSinkRecipe(.2,.1,.005,.03,.002,10).validate()
    with pytest.raises(ValueError):
        TubeRecipe(1,.1,.2).validate()
    with pytest.raises(ValueError):
        HeatSinkRecipe(.2,.1,.005,.03,.02,10).validate()

def test_circular_pattern():
    from pinneapple_design.geometry.brep.circular_pattern import circular_pattern
    points=[[1,0,0],[0,1,0],[-1,0,0],[0,-1,0]]
    assert circular_pattern(points)["radius"]==pytest.approx(1)
    assert circular_pattern([[0,0,0],[1,0,0],[2,0,0]]) is None
