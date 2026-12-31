import numpy as np,torch
from preprocess import contain_grid
from pinneapple_neural.architectures.neural_operators.deeponet import DeepONet
from pinneapple_neural.architectures.neural_operators.fno import FNO3d

def test_mask_contains_actual_tetra_and_not_convex_hull_gap():
 a=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]],float);b=a+np.array([3.,0,0]);nodes=np.vstack([a,b]);e=np.array([[0,1,2,3],[4,5,6,7]])
 pts,_,chosen,lam=contain_grid(nodes,e,16);inside=chosen>=0;assert inside.any();assert not np.any(inside&((pts[:,0]>1.05)&(pts[:,0]<2.95)));assert np.isclose(lam[inside].sum(1),1.).all();assert np.all(lam[inside]>=-1e-8)

def test_native_deeponet_forward_and_gradient():
 m=DeepONet(12,5,1,hidden=16,modes=8,depth=2);z=m(torch.rand(2,12),torch.rand(2,7,5)).y;assert z.shape==(2,7,1);z.square().mean().backward();assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())

def test_native_fno_masked_gradient_finite_and_void_not_interpreted():
 m=FNO3d(4,1,width=4,modes1=2,modes2=2,modes3=2,layers=2,use_grid=False,padding=1);x=torch.rand(1,4,8,8,8);y=m(x).y;assert y.shape==(1,1,8,8,8);mask=x[:,0:1]>.5;loss=y[mask].square().mean();loss.backward();assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters());reported=np.where(mask.numpy(),y.detach().numpy(),np.nan);assert np.isnan(reported[~mask.numpy()]).all() and np.isfinite(reported[mask.numpy()]).all()
