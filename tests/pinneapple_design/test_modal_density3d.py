import numpy as np
import pytest
from pinneapple_design.topology.modal3d import Hex8Grid,hex8_matrices,ModalDensity3D

def case():
    g=Hex8Grid((4,2,2),(.02,.02,.02));solid=g.centroids[:,0]<.02;void=np.zeros(g.n_el,bool);void[9]=True
    fixed=(np.flatnonzero(g.nodes[:,0]==0)[:,None]*3+np.arange(3)).ravel();m=np.zeros(g.n_nodes);m[-1]=.008
    return ModalDensity3D(g,70e9,.32,2700.,fixed,fixed_solid=solid,fixed_void=void,n_modes=3,nodal_masses=m)

def test_hex8_rigid_translation_and_consistent_mass():
    K,M=hex8_matrices((.05,.04,.03),70e9,.32,2700.)
    assert np.allclose(K,K.T) and np.allclose(M,M.T)
    for a in range(3):
        v=np.zeros(24);v[a::3]=1
        assert abs(v@M@v-2700*.05*.04*.03)<1e-12
        assert np.linalg.norm(K@v)/np.linalg.norm(K)<1e-14
    assert np.linalg.eigvalsh(M).min()>0

def test_masks_modal_residuals_and_gradient():
    p=case();x=np.linspace(.48,.82,p.n);f,grad=p.evaluate(x)
    assert np.isfinite(f) and np.isfinite(grad).all();last=p.last
    assert last['mass_orthogonality_error']<1e-8 and max(last['relative_residuals'])<1e-7
    assert np.all(last['full_density'][p.solid]==1) and np.all(last['full_density'][p.void]==0)
    for i in (0,3,p.n-1):
        a=x.copy();b=x.copy();a[i]+=1e-5;b[i]-=1e-5
        fd=(p.evaluate(a)[0]-p.evaluate(b)[0])/2e-5
        assert abs(grad[i]-fd)/max(abs(fd),1e-8)<2e-4
    q=p.design_volfrac(.55);assert abs(p.full_density(np.full(p.n,q)).mean()-.55)<1e-12

def test_invalid_masks_and_impossible_volume():
    p=case()
    with pytest.raises(ValueError):p.design_volfrac(.1)
    with pytest.raises(ValueError):p.evaluate(np.full(p.n,-.1))
    g=p.grid
    with pytest.raises(ValueError):ModalDensity3D(g,1e9,.3,1000.,[0],fixed_solid=np.ones(g.n_el,bool),fixed_void=np.ones(g.n_el,bool))

def test_sparse_dense_agreement():
    p=case();x=np.linspace(.5,.75,p.n);a,ga=p.evaluate(x);f=p.last['frequencies_hz'].copy();p.dense_limit=1;b,gb=p.evaluate(x)
    np.testing.assert_allclose(p.last['frequencies_hz'],f,rtol=1e-7);np.testing.assert_allclose(a,b,rtol=1e-7);np.testing.assert_allclose(ga,gb,rtol=1e-6,atol=1e-10)

def test_existing_mma_driver_with_active_filter_and_locked_masks():
    from pinneapple_design.topology.driver import optimize
    from pinneapple_design.topology.filters import DensityFilter
    p=case();vol=p.design_volfrac(.55);filt=DensityFilter(p.centroids,.025,p.volumes)
    x=np.full(p.n,vol);initial=p.evaluate(x)[0];f0=float(p.last['frequencies_hz'][0]);r=optimize(p,vol,optimizer='mma',filt=filt,max_iter=12,tol=.001,move=.1,x0=x)
    assert np.isfinite(r.objective) and r.objective<initial
    assert p.full_density(r.x_phys).mean()<=.551
    assert np.all(p.full_density(r.x_phys)[p.solid]==1) and np.all(p.full_density(r.x_phys)[p.void]==0)
    assert p.last['frequencies_hz'][0]>f0

def test_cutoff_cluster_fails_closed_and_rigid_modes_rejected():
    g=Hex8Grid((3,2,2),(.02,.02,.02));fixed=(np.flatnonzero(g.nodes[:,0]==0)[:,None]*3+np.arange(3)).ravel()
    p=ModalDensity3D(g,70e9,.32,2700.,fixed,n_modes=1)
    with pytest.raises(ValueError,match='cluster'):p.evaluate(np.full(p.n,.65))
    p=ModalDensity3D(g,70e9,.32,2700.,[0],n_modes=2)
    with pytest.raises(ValueError,match='rigid'):p.evaluate(np.full(p.n,.65))
