from pinneapple_physics.composable import library,compile_model

def test_uniform_flow():
    r=library(catalog=False)
    model=r.load("model.ns2d","1")
    values=dict(u=2,v=0,rho=1000,mu=.001,zero=0)
    values.update({k:0 for k in ("ux","uy","vx","vy","ut","vt","px","py","uxx","uyy","vxx","vyy","fx","fy")})
    fn=compile_model(r,model)
    assert all(v==0 for v in fn(**values).values())
    values["px"]=10
    assert fn(**values)["ns2d.momentum_x"]==10

def test_dimensions():
    r=library(catalog=False)
    for group in ("ns2d.","elasticity_plane_strain.","maxwell_tmz."):
        for e in r.search(group,kind="equation"):
            assert len(r.execute(e.ref(),"dimensions"))==6
