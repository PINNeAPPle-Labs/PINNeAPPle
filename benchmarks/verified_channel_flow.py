"""Plane Poiseuille flow: finite difference reference against analytical solution."""
import numpy as np


def run(n=65):
    if n<3:
        raise ValueError("at least three nodes")
    h,mu,g=1.,.01,1.
    y=np.linspace(0,h,n)
    dy=y[1]-y[0]
    a=(np.diag(np.full(n-2,2.))+np.diag(np.full(n-3,-1.),1)+np.diag(np.full(n-3,-1.),-1))/dy**2
    u=np.r_[0,np.linalg.solve(a,np.full(n-2,g/mu)),0]
    exact=g*y*(h-y)/(2*mu)
    return {"relative_l2":float(np.linalg.norm(u-exact)/np.linalg.norm(exact)),
            "max_residual":float(np.max(np.abs(mu*np.diff(u,n=2)/dy**2+g)))}
if __name__=="__main__":
    print(run())
