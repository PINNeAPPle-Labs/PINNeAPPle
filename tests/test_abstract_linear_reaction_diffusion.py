from dataclasses import replace
import numpy as np
import pytest
from examples.industrial_lpm.abstract_linear_reaction_diffusion import simulate_native,audit_native,native_check,run_convergence
from pinneapple_simulation.numerical_solvers.abstract_linear_reaction_diffusion import DecayConfig,solve,audit,exact


def test_controls_and_legacy():
    c=DecayConfig(decay=0)
    d=audit(c,solve(c));native_check(d)
    assert d["sink_integral"]==0 and d["outflow_integral"]>0
    z=replace(c,amplitude=0)
    assert np.all(solve(z)["scalar_history"]==0)
    native_check(audit(z,solve(z)))
    from pinneapple_physics.pde_environment.presets.industry import reaction_diffusion_2d_exact
    lc=DecayConfig(D=.01,decay=.5,amplitude=1.,harmonic=0)
    r=solve(lc)
    X=np.column_stack((r["x"].ravel(),r["y"].ravel(),np.ones(r["x"].size)))
    ref=reaction_diffusion_2d_exact(X,D=.01,lam=.5).reshape(r["x"].shape)
    assert np.max(abs(exact(lc,[1])[0]-ref))<1e-12


def test_convergence(tmp_path):
    d=run_convergence(tmp_path/"study")
    assert d["resolutions"]["grid_8"]["native_screen"]=="REJECT"
    assert d["resolutions"]["grid_64"]["native_screen"]=="PASS"
    assert d["space_order"][-1]>1.9
    assert d["time_order"][-1]>1.9


def test_tamper(tmp_path):
    c=DecayConfig()
    _,_,q,y=simulate_native({}, {},tmp_path/"case",config=c)
    f=tmp_path/"case"/"native_fields.npz"
    audit_native(f,{}, {},q,y,config=c)
    with np.load(f) as a:d={k:a[k] for k in a.files}
    d["scalar_history"][4,4,4]+=.05
    np.savez_compressed(f,**d)
    with pytest.raises(ValueError):audit_native(f,{}, {},q,y,config=c)


def test_invalid():
    with pytest.raises(ValueError):DecayConfig(D=-1)
    with pytest.raises(ValueError):DecayConfig(nx=128,ny=128,steps=4)
