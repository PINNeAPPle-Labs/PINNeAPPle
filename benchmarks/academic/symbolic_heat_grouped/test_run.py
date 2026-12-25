import numpy as np
import torch

from run import GROUPS,Surrogate,exact,native,residual,study,symbolic
from pinneapple_physics.symbolic_pde.text import compile_expr, derivative_keys


def test_original_symbolic_equation_and_manufactured_terms():
    s=symbolic()
    assert not s.issues()
    assert set(derivative_keys(s.pdes[0].residual))=={"u__t","u__xx","u__yy"}
    x,y,t=np.array([.2,.6]),np.array([.3,.7]),np.array([.01,.02])
    alpha=.1;a=.15
    first=exact(x,y,t,alpha,0.)
    second=exact(x,y,t,alpha,a)-first
    env={"u__t":-alpha*np.pi**2*(2*first+5*second),
         "u__xx":-np.pi**2*(first+4*second),"u__yy":-np.pi**2*(first+second),"alpha":alpha}
    np.testing.assert_allclose(compile_expr(s.pdes[0].residual)(env),0.,atol=1e-12)


def test_independent_mesh_time_and_energy():
    r=study()
    for key in ("space","time"):
        err=[v["relative_l2"] for v in r[key]]
        assert all(a>b for a,b in zip(err[:-1],err[1:]))
        assert all(v["energy_relative"]<1e-10 and v["cn_residual_relative"]<1e-9 for v in r[key])
    _,_,u,_=native(.1,.15)
    assert np.max(np.abs(u[:,0,:]))==0.
    assert np.max(np.abs(u[:,-1,:]))==0.


def test_hard_conditions_and_gradients():
    net=Surrogate()
    q=torch.tensor([[0.,.3,.01,.1,.15],[.3,.4,0.,.1,.15],[.4,.5,.02,.15,-.1]],dtype=torch.float32)
    assert abs(float(net(q)[0].detach()))<1e-6
    assert abs(float(net(q)[1].detach())-exact(.3,.4,0.,.1,.15))<1e-6
    r,_,_=residual(net,q,compile_expr(symbolic().pdes[0].residual,"torch"))
    assert torch.isfinite(r).all()
    r.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    assert len(set().union(*map(set,GROUPS.values())))==sum(map(len,GROUPS.values()))==20
