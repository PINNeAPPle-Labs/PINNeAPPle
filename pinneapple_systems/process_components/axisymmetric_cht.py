"""Steady axisymmetric CHT, prescribed plug velocities, SI units.
Radial diffusion and axial diffusion/advection; insulated external wall and
zero diffusive flux at axial ends. Inlets impose advective enthalpy.
"""
import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve


def solve_cht(radii, length, conductivity, capacity_rates, inlet_temperatures,
              radial_cells=(8,4,8), axial_cells=80, velocity_profile='plug'):
    radii=np.asarray(radii,float)
    k=np.asarray(conductivity,float)
    caps=np.asarray(capacity_rates,float)
    tin=np.asarray(inlet_temperatures,float)
    if radii.shape!=(3,) or k.shape!=(3,) or caps.shape!=(2,) or tin.shape!=(2,):
        raise ValueError("Invalid input shapes")
    if not np.all(np.isfinite(np.r_[radii,k,caps,tin,length])) or min(*radii,*k,*caps,length)<=0 or not np.all(np.diff(radii)>0):
        raise ValueError("Invalid physical parameters")
    if len(radial_cells)!=3 or any(not isinstance(n,int) or not 2<=n<=40 for n in radial_cells) or not isinstance(axial_cells,int) or not 2<=axial_cells<=200:
        raise ValueError("Invalid mesh")
    edges=np.concatenate([np.linspace(a,b,n+1)[:-1] for a,b,n in zip([0,*radii[:-1]],radii,radial_cells,strict=True)]+[radii[-1:]])
    rc=(edges[:-1]+edges[1:])/2
    area=np.pi*np.diff(edges**2)
    region=np.repeat(np.arange(3),radial_cells)
    kr=k[region]
    nr,nz=len(rc),axial_cells
    dz=length/nz
    adv=np.zeros(nr)
    for j,cap in ((0,caps[0]),(2,-caps[1])):
        mask=region==j
        adv[mask]=cap*area[mask]/area[mask].sum()
    if velocity_profile not in ("plug","poiseuille"):
        raise ValueError("Unknown velocity profile")
    if velocity_profile == "poiseuille":
        for j,cap in ((0,caps[0]),(2,-caps[1])):
            mask=region==j
            lo,hi=edges[:-1][mask],edges[1:][mask]
            ro=radii[0] if j==0 else radii[2]
            # Integrate velocity shape against r dr over each annular cell.
            def primitive(r,ro=ro,j=j):
                base=ro**2*r**2/2-r**4/4
                if j==2:
                    ri=radii[1]
                    base-=(ro**2-ri**2)/np.log(ro/ri)*(r**2/2*np.log(ro/r)+r**2/4)
                return base
            weights=primitive(hi)-primitive(lo)
            if np.any(weights<=0) or not np.all(np.isfinite(weights)):
                raise ValueError("Unresolved velocity profile")
            adv[mask]=cap*weights/weights.sum()
    a=lil_matrix((nr*nz,nr*nz))
    rhs=np.zeros(nr*nz)
    def link(p,q,g):
        a[p,p]+=g
        a[p,q]-=g
        a[q,q]+=g
        a[q,p]-=g
    for i in range(nr):
        for z in range(nz):
            p=i*nz+z
            if i+1<nr:
                face=edges[i+1]
                g=2*np.pi*face*dz/((face-rc[i])/kr[i]+(rc[i+1]-face)/kr[i+1])
                link(p,p+nz,g)
            if z+1<nz:
                link(p,p+1,kr[i]*area[i]/dz)
            if adv[i]:
                flow=abs(adv[i])
                a[p,p]+=flow
                upstream=z-1 if adv[i]>0 else z+1
                if 0<=upstream<nz:
                    a[p,i*nz+upstream]-=flow
                else:
                    rhs[p]=flow*tin[0 if adv[i]>0 else 1]
    mat=a.tocsr()
    flat=spsolve(mat,rhs)
    if not np.all(np.isfinite(flat)):
        raise ArithmeticError("Nonfinite CHT solution")
    t=flat.reshape(nr,nz)
    h=region==0
    c=region==2
    th=float(np.average(t[h,-1],weights=abs(adv[h])))
    tc=float(np.average(t[c,0],weights=abs(adv[c])))
    qh=caps[0]*(tin[0]-th)
    qc=caps[1]*(tc-tin[1])
    return dict(velocity_profile=velocity_profile, radial_edges_m=edges.tolist(),
                signed_capacity_rate_w_k=adv.tolist(), r_m=rc.tolist(),z_m=((np.arange(nz)+.5)*dz).tolist(),
                region=region.tolist(),temperature=t.tolist(),hot_out=th,cold_out=tc,
                heat_duty_w=float(qh),energy_relative_error=float(abs(qh-qc)/max(abs(qh),1)),
                residual_relative=float(np.max(np.abs(mat@flat-rhs))/max(np.max(np.abs(rhs)),1)),
                wall_min=float(t[region==1].min()),wall_max=float(t[region==1].max()))
