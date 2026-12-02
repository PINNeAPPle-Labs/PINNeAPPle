"""Linear radial axisymmetric FEM, prescribed axial strain (plane strain by default).
Temperature is piecewise constant per radial element. No axial gradients or end effects.
"""
import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve


def solve_radial_thermoelastic(edges, temperature, young, poisson, alpha, reference,
                              inner_pressure=0., outer_pressure=0., axial_strain=0.):
    r=np.asarray(edges,dtype=float)
    t=np.asarray(temperature,dtype=float)
    if r.ndim!=1 or not 2<=len(r)<=10001 or t.shape!=(len(r)-1,) or not np.all(np.isfinite(r)) or not np.all(np.isfinite(t)) or r[0]<=0 or np.any(np.diff(r)<=0):
        raise ValueError("Invalid radial mesh or temperature")
    if not all(np.isfinite(v) for v in (young,poisson,alpha,reference,inner_pressure,outer_pressure,axial_strain)) or young<=0 or not -1<poisson<.499 or alpha<0 or min(inner_pressure,outer_pressure)<0:
        raise ValueError("Invalid material or loading")
    lam=young*poisson/((1+poisson)*(1-2*poisson))
    mu=young/(2*(1+poisson))
    D=2*mu*np.eye(3)+lam*np.ones((3,3))
    K=lil_matrix((len(r),len(r)))
    f=np.zeros(len(r))
    def B_at(a,b,xi):
        N=np.array([(1-xi)/2,(1+xi)/2])
        radius=N@np.array([a,b])
        return np.vstack((np.array([-1.,1.])/(b-a),N/radius,np.zeros(2))),radius
    for i,(a,b) in enumerate(zip(r[:-1],r[1:],strict=True)):
        imposed=np.array([0.,0.,axial_strain])-alpha*(t[i]-reference)
        for xi in (-1/np.sqrt(3),1/np.sqrt(3)):
            B,rad=B_at(a,b,xi)
            w=2*np.pi*rad*(b-a)/2
            K[i:i+2,i:i+2]+=B.T@D@B*w
            f[i:i+2]-=B.T@D@imposed*w
    f[0]+=2*np.pi*r[0]*inner_pressure
    f[-1]-=2*np.pi*r[-1]*outer_pressure
    K=K.tocsr()
    u=spsolve(K,f)
    stress=[]
    for i,(a,b) in enumerate(zip(r[:-1],r[1:],strict=True)):
        B,_=B_at(a,b,0.)
        stress.append(D@(B@u[i:i+2]+np.array([0.,0.,axial_strain])-alpha*(t[i]-reference)))
    s=np.asarray(stress)
    vm=np.sqrt(((s[:,0]-s[:,1])**2+(s[:,1]-s[:,2])**2+(s[:,2]-s[:,0])**2)/2)
    return {"r_nodes_m":r.tolist(),"r_elements_m":((r[:-1]+r[1:])/2).tolist(),
            "radial_displacement_m":u.tolist(),"radial_stress_pa":s[:,0].tolist(),
            "hoop_stress_pa":s[:,1].tolist(),"axial_stress_pa":s[:,2].tolist(),
            "von_mises_pa":vm.tolist(),"peak_von_mises_pa":float(vm.max()),
            "residual_relative":float(np.linalg.norm(K@u-f)/max(np.linalg.norm(f),1.)),
            "qualification":"not_qualified","limitations":["Linear elasticity","Prescribed uniform axial strain","Radial model per unit length; no end effects or axial gradients"]}
