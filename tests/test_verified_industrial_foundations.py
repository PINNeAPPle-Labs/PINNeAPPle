import numpy as np
import pytest
from pinneapple_analysis.verification.applicability import CalibratedDistance, aggregate
from pinneapple_analysis.verification.ood_monitor import FeatureMonitor, select_candidates
from pinneapple_decision.verified_recovery import recover, Diagnostic
from pinneapple_design.geometry.brep.semantic_mapping import Face, map_faces, transfer_tags
from pinneapple_design.geometry.brep.parameter_candidates import discover_candidates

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
    from pinneapple_design.geometry.brep.step import CadBody, CadFace
    from pinneapple_design.geometry.brep.industrial_import import body_descriptors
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
    from pinneapple_analysis.verification.field_applicability import topology_evidence, inference_guard, local_field_evidence
    assert topology_evidence("a","b").status=="outside"
    assert inference_guard([topology_evidence(None,"a")],lambda:pytest.fail("must not predict"))["prediction"] is None
    assert inference_guard([topology_evidence("a","a")],lambda:42)["prediction"]==42
    assert local_field_evidence(CalibratedDistance(),[[1],[2]])[0].status=="unknown"
