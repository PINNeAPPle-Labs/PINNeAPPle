import pytest
from pinneapple_physics.foundation_library import build_library
from pinneapple_physics.differential_equations import compile_differential

def test_library():
    r = build_library(catalog=False)
    e = r.load("mechanics.mass_spring_damper", "1")
    assert r.execute(e.ref(), "residual", m=2,a=1,c=1,v=2,k=3,x=1,F=7) == 0
    assert r.load("model.oscillator","1").dependencies

def test_heat_manufactured():
    torch = pytest.importorskip("torch")
    pytest.importorskip("sympy")
    e = build_library(catalog=False).load("thermal.heat_1d","1")
    pde = compile_differential(e, coordinates=["x","t"], fields=["T"],
                               derivatives={"dT_dt":("T",["t"]), "d2T_dx2":("T",["x","x"])})
    class Solution(torch.nn.Module):
        def forward(self, z):
            return z[:,0:1]**2 + 2*z[:,1:2]
    residual = pde.to_residual_fn(Solution(), params={"alpha":torch.tensor(1.)})
    assert torch.allclose(residual(torch.rand(10,2)), torch.zeros(10,1))

def test_catalog_discovery():
    r = build_library()
    assert r.load("catalog:E4","catalog-v1").kind == "catalog_equation"
    assert not r.capabilities(r.load("catalog:E4","catalog-v1").ref())
