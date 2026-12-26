"""Regression checks for leakage, native dataset integrity and fail-closed routes.

Tiny torch operator in orchestration tests is explicitly a test double for optional
PhysicsNeMo; native CCX/Gmsh tests are separately opt-in and never fake solver output.
"""
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from pinneapple_analysis.cost.equal_budget import ComputeBudget
from pinneapple_simulation.pipelines.usd_structural_surrogate import NOMINAL, DesignSpace
from pinneapple_simulation.pipelines.usd_structural_surrogate import campaign as cm
from pinneapple_simulation.pipelines.usd_structural_surrogate import surrogate as sm
from pinneapple_simulation.pipelines.usd_structural_surrogate.checks import compare, linearity
from pinneapple_simulation.pipelines.usd_structural_surrogate.evidence import (
    data_digest,
    geometry_groups,
    locked_indices,
    make_split,
    validated_arrays,
)
from pinneapple_simulation.pipelines.usd_structural_surrogate.grid import GridSpec


def synthetic():
    space=DesignSpace()
    grid=GridSpec([-.15,-.15,0],[.3,.3,.52],[4,4,4])
    rows=space.sample(8,seed=18)
    design=np.asarray([[row[k] for k in space.bounds] for row in rows])
    occ=np.zeros((8,*grid.n),bool)
    for i in range(8):
        occ[i,1,1,1]=True
        occ[i].flat[32+i]=True
    u=np.ones((*occ.shape,3))*1e-5*np.arange(1,9)[:,None,None,None,None]
    vm=np.ones_like(occ,dtype=float)*1e4*np.arange(1,9)[:,None,None,None]
    return space,grid,dict(design=design,occupancy=occ,u=u,vm=vm)


class Tiny(torch.nn.Module):
    def __init__(self,n,seed=0,**kw):
        super().__init__()
        torch.manual_seed(seed)
        self.layer=torch.nn.Conv3d(2,4,1)
        self.register_buffer("out_scale",torch.ones(4))
        self.config={"n":list(n),"latent_channels":1,"num_fno_layers":1,
                     "num_fno_modes":1,"padding":0,"seed":seed}

    def forward(self,x):
        return self.layer(x)


def test_identical_design_and_voxel_collision_grouped_transitively():
    space,grid,s=synthetic()
    s["design"][1]=s["design"][0]    # exact design despite different voxelization
    s["occupancy"][2]=s["occupancy"][1]  # different design indistinguishable to FNO
    d,o,*_=validated_arrays(s,grid,space)
    groups=geometry_groups(d,o)
    assert groups[0]==groups[1]==groups[2]
    art,groups=make_split(s,d,o)
    assert not art.group_overlap(groups)
    assert all(len(rows) for rows in art.indices.values())


def test_locked_labels_do_not_fit_scaler_or_change_weights(monkeypatch):
    monkeypatch.setattr(sm,"GeometryFNO",Tiny)
    space,grid,s=synthetic()
    d,o,*_=validated_arrays(s,grid,space)
    split,_=make_split(s,d,o)
    with pytest.raises(ValueError,match="strict training"):
        sm.train(s,grid,space,budget=ComputeBudget(steps=1),threads=1,require_projection_evidence=True)
    a=sm.train(s,grid,space,budget=ComputeBudget(steps=2),threads=1,seed=17)
    tampered={k:v.copy() for k,v in s.items()}
    tampered["u"][split.indices["test"]]*=1e8
    tampered["vm"][split.indices["test"]]*=1e8
    b=sm.train(tampered,grid,space,budget=ComputeBudget(steps=2),threads=1,seed=17)
    np.testing.assert_array_equal(a.out_scale,b.out_scale)
    for av,bv in zip(a.net.state_dict().values(),b.net.state_dict().values(),strict=True):
        torch.testing.assert_close(av,bv,rtol=0,atol=0)
    assert a.provenance["locked_split"]["indices"]==b.provenance["locked_split"]["indices"]
    assert data_digest(s)!=data_digest(tampered)
    with pytest.raises(ValueError,match="digest"):
        locked_indices(a,tampered)
    with pytest.raises(ValueError,match="digest"):
        sm.train(tampered,grid,space,budget=ComputeBudget(steps=1),threads=1,init=a)


def test_locked_only_verification_and_missing_physics_fail(monkeypatch):
    monkeypatch.setattr(sm,"GeometryFNO",Tiny)
    space,grid,s=synthetic()
    a=sm.train(s,grid,space,budget=ComputeBudget(steps=1),threads=1)
    split=locked_indices(a,s)
    with pytest.raises(ValueError,match="locked test"):
        compare(a,s,index=split["train"])
    report=compare(a,s)
    assert report["status"]=="REJECT"
    assert any("clamped_displacement_fraction" in r for r in report["failed"])
    assert report["rows"][0]["per_field"]["vm"]["train_mean_baseline_rmse"]>=0
    assert a.metrics["verification_status"]=="NOT_EVALUATED"


def test_incomplete_design_and_deck_refusal(monkeypatch,tmp_path):
    from pinneapple_simulation.external_solvers.calculix.virtual_ccx import OutOfEnvelope
    from pinneapple_simulation.pipelines.usd_structural_surrogate.dashboard import Predictor
    space,grid,s=synthetic()
    assert not space.contains({})
    assert not space.contains({**NOMINAL,"h":np.nan})
    assert not space.contains({**NOMINAL,"extra":1})
    sur=sm.Surrogate(Tiny(grid.n),grid,space,np.ones(4))
    with pytest.raises(OutOfEnvelope,match="physics contract"):
        sm.SurrogatePredictor(sur)(object(),np.zeros((1,3)))
    with pytest.raises(ValueError,match="in-place refinement"):
        Predictor(sur).refine(NOMINAL,str(tmp_path))
    with pytest.raises(ValueError,match="reference load"):
        Predictor(sur).payload(NOMINAL,load_n=200.)


def test_manifest_resume_rejects_changed_input_and_sample(monkeypatch,tmp_path):
    space,grid,s=synthetic()
    def fake_worker(job):
        # Cache contract test only: dummy artifacts, never native result claims.
        out=Path(job["out"])
        path=out/"samples"/f"sample_{job['tag']}.npz"
        np.savez(path,design=np.asarray([job["design"][k] for k in job["names"]],np.float32),
                 names=np.array(job["names"]),occupancy=s["occupancy"][0],u=s["u"][0],vm=s["vm"][0])
        artifacts={}
        for name in ("part.geo","part.inp","job.inp","job.frd","job.log"):
            file=out/job["tag"]/name
            file.parent.mkdir(exist_ok=True)
            file.write_text("mock provenance")
            artifacts[name]={"path":str(file.relative_to(out)),"sha256":cm._sha(file)}
        return dict(tag=job["tag"],ok=True,design=job["design"],path=str(path.relative_to(out)),
                    sha256=cm._sha(path),native_evidence={"native_artifacts":artifacts})
    monkeypatch.setattr(cm,"_worker",fake_worker)
    m=cm.build_campaign(space,3,tmp_path,parallel=1,grid=grid)
    assert m["n_ok"]==3
    m2=cm.build_campaign(space,3,tmp_path,parallel=1,grid=grid)
    assert m2["samples"]==m["samples"]
    np.savez(tmp_path/"samples"/"sample_stale.npz",foo=1)
    assert len(cm.load_samples(tmp_path)["design"])==3
    with pytest.raises(ValueError,match="contract changed"):
        cm.build_campaign(space,3,tmp_path,parallel=1,grid=grid,element_size=.03)
    with pytest.raises(ValueError,match="contract changed"):
        cm.build_campaign(DesignSpace(reference_load=1200.),3,tmp_path,parallel=1,grid=grid)
    with pytest.raises(ValueError,match="projection tolerances"):
        cm.load_samples(tmp_path,require_projection_limits=True)
    assert cm.dataset_card(tmp_path)["status"]=="REVIEW_REQUIRED"
    (tmp_path/m["samples"][0]["path"]).write_bytes(b"corruption")
    with pytest.raises(ValueError,match="changed"):
        cm.load_samples(tmp_path)


@pytest.mark.skipif(os.getenv("PINNEAPPLE_TEST_NATIVE_STRUCT")!="1",reason="explicit actual CCX/Gmsh test")
def test_actual_native_custom_load_campaign_and_linearity(tmp_path):
    from pinneapple_simulation.pipelines.usd_structural_surrogate.design import run_design
    space=DesignSpace(plate_diameter=.28,reference_load=600.)
    result=run_design(NOMINAL,str(tmp_path/"run"),plate_diameter=.28,load_n=600.,element_size=.04,threads=1)
    assert result["load"]["total_n"]==600.
    assert result["info"]["plate_diameter_m"]==.28
    assert result["info"]["force_balance_relative"]<1e-3
    assert result["info"]["moment_balance_relative"]<5e-3
    assert result["info"]["clamped_displacement_fraction"]<1e-6
    for key in ("job.inp","job.frd","job.log"):
        item=result["info"]["native_artifacts"][key]
        assert cm._sha(Path(item["path"]))==item["sha256"]
    # Exactly different loads, not a repeated unit-load solve; preserve stringent decision.
    measured=linearity(space,NOMINAL,str(tmp_path/"linearity"),loads=(600.,1200.),element_size=.04,threads=1)
    assert measured["loads_n"]==[600.,1200.]
    assert measured["displacement_scaling_error"]<1e-4
    assert measured["von_mises_scaling_error"]<1e-4


@pytest.mark.skipif(os.getenv("PINNEAPPLE_TEST_NATIVE_STRUCT")!="1",reason="explicit actual CCX/Gmsh test")
def test_native_projection_gate_rejects_and_keeps_raw_evidence(tmp_path):
    space = DesignSpace(plate_diameter=.28,reference_load=600.)
    g = cm.default_grid(space)
    g = GridSpec(g.origin,g.size,(24,24,g.n[2]))
    result = cm.build_campaign(space,1,tmp_path,parallel=1,threads=1,grid=g,
                               element_size=.04,designs=[NOMINAL],
                               projection_limits={"relative_l2_vm":1e-8})
    assert result["n_ok"]==0 and result["n_failed"]==1
    row=result["samples"][0]
    assert row["projection_evidence"]["qualification"]=="REJECT"
    assert "grid projection tolerance exceeded" in row["error"]
    assert row["native_evidence"]["solver_version"]=="2.20" or row["native_evidence"]["solver_version"]
    assert row["native_evidence"]["force_balance_relative"]<1e-3
    assert (tmp_path/row["native_evidence"]["native_artifacts"]["job.frd"]["path"]).is_file()
    assert cm.dataset_card(tmp_path)["status"]=="REJECT"
    with pytest.raises(ValueError,match="no verified successful samples"):
        cm.load_samples(tmp_path)
