"""Fixed civilian S809 wind-energy laboratory specimen, bounded low-Re native flow reference."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

LIMITATIONS=("Fixed stationary NREL S809 wind-energy specimen in a finite circular numerical laboratory "
             "domain, prescribed uniform outer velocity and no-slip specimen, steady low-Re incompressible "
             "Navier-Stokes Taylor-Hood P2/P1, piecewise-linear published contour. This is a viscous-liquid "
             "numerical laboratory benchmark, NOT high-Re wind-tunnel air, RANS, turbulent separation, "
             "flight/propulsion, rotor performance, optimization, or experimental qualification.")
SOURCE="D. M. Somers, NREL/SR-440-6918 (1997), Table 2, https://digital.library.unt.edu/ark:/67531/metadc681921/m1/20/"
# Numeric coordinate facts, transcribed from Table 2. Leading-edge origin added; shared trailing edge.
UPPER=np.array([[0,0],[.00037,.00275],[.00575,.01166],[.01626,.02133],[.03158,.03136],[.05147,.04143],
 [.07568,.05132],[.10390,.06082],[.13580,.06972],[.17103,.07786],[.20920,.08505],[.24987,.09113],
 [.29259,.09594],[.33689,.09933],[.38223,.10109],[.42809,.10101],[.47384,.09843],[.52005,.09237],
 [.56801,.08356],[.61747,.07379],[.66718,.06403],[.71606,.05462],[.76314,.04578],[.80756,.03761],
 [.84854,.03017],[.88537,.02335],[.91763,.01694],[.94523,.01101],[.96799,.00600],[.98528,.00245],
 [.99623,.00054],[1,0]])
LOWER=np.array([[0,0],[.00140,-.00498],[.00933,-.01272],[.02321,-.02162],[.04223,-.03144],[.06579,-.04199],
 [.09325,-.05301],[.12397,-.06408],[.15752,-.07467],[.19362,-.08447],[.23175,-.09326],[.27129,-.10060],
 [.31188,-.10589],[.35328,-.10866],[.39541,-.10842],[.43832,-.10484],[.48234,-.09756],[.52837,-.08697],
 [.57663,-.07442],[.62649,-.06112],[.67710,-.04792],[.72752,-.03558],[.77668,-.02466],[.82348,-.01559],
 [.86677,-.00859],[.90545,-.00370],[.93852,-.00075],[.96509,.00054],[.98446,.00065],[.99612,.00024],[1,0]])
CENTER=np.array([.45,0.])


@dataclass(frozen=True)
class StationarySectionConfig:
    chord_m: float=.06
    chamber_radius_chords: float=5.
    reynolds: float=2.
    kinematic_viscosity_m2_s: float=.0015
    density_kg_m3: float=1000.
    angular_refinement: int=1
    radial_cells: int=12
    radial_grading: float=2.5

    def validate(self):
        vals=[self.chord_m,self.chamber_radius_chords,self.reynolds,self.kinematic_viscosity_m2_s,
              self.density_kg_m3,self.radial_grading]
        if not np.isfinite(vals).all() or not (
            min(vals)>0 and .02<=self.chord_m<=.12 and 3<=self.chamber_radius_chords<=8
            and .2<=self.reynolds<=5 and .0005<=self.kinematic_viscosity_m2_s<=.004
            and self.angular_refinement>=1 and self.radial_cells>=4 and .5<=self.radial_grading<=4):
            raise ValueError("outside stationary low-Re civilian laboratory scope")


def contour():
    return np.concatenate((UPPER,LOWER[-2:0:-1]))


def _cross(a,b):
    return a[...,0]*b[...,1]-a[...,1]*b[...,0]


def profile_rays(ref):
    poly=contour()-CENTER
    angles=np.mod(np.arctan2(poly[:,1],poly[:,0]),2*np.pi)
    angles=np.sort(angles)
    ends=np.r_[angles[1:],angles[0]+2*np.pi]
    theta=np.concatenate([np.linspace(a,b,ref+1)[:-1] for a,b in zip(angles,ends,strict=True)])
    directions=np.column_stack((np.cos(theta),np.sin(theta)))
    edges=np.roll(poly,-1,axis=0)-poly
    radius=[]
    for d in directions:
        den=_cross(d,edges)
        good=np.abs(den)>1e-13
        t=np.divide(_cross(poly,edges),den,out=np.full(len(poly),np.inf),where=good)
        s=np.divide(_cross(poly,d),den,out=np.full(len(poly),np.inf),where=good)
        hits=t[(t>0)&(s>=-1e-10)&(s<=1+1e-10)]
        if not len(hits):
            raise ValueError("fixed public contour ray did not intersect")
        radius.append(hits.min())
    return directions,np.asarray(radius)


def ring_mesh(directions,rad,outer,nr,grading):
    """Body-fitted annular mesh preserving exact piecewise-linear contour; no generic geometry optimization."""
    s=np.expm1(grading*np.linspace(0,1,nr+1))/np.expm1(grading)
    r=rad[None,:]+s[:,None]*(outer-rad[None,:])
    pts=(r[:,:,None]*directions[None,:,:]).reshape(-1,2)
    na=len(rad)
    tri=[]
    for j in range(nr):
        for i in range(na):
            a=j*na+i
            b=j*na+(i+1)%na
            c=a+na
            d=b+na
            tri.extend(((a,c,d),(a,d,b)))
    tri=np.asarray(tri,int)
    pa,pb,pc=pts[tri].transpose(1,0,2)
    sign=_cross(pb-pa,pc-pa)
    if np.any(sign<=0):
        raise ValueError("invalid body-fitted annular mesh")
    return pts,tri


def mesh_for(c):
    c.validate()
    dirs,r=profile_rays(c.angular_refinement)
    return ring_mesh(dirs,r,c.chamber_radius_chords,c.radial_cells,c.radial_grading)


def _native(c):
    from skfem import MeshTri
    from pinneapple_simulation.numerical_solvers.taylor_hood import TaylorHood
    pts,tri=mesh_for(c)
    mesh=MeshTri(pts.T.copy(),tri.T.copy())
    th=TaylorHood(mesh,nu=1/c.reynolds)
    body=lambda x: np.linalg.norm(x,axis=0)<1.
    outer=lambda x: np.linalg.norm(x,axis=0)>2.
    bc=[(body,(0.,0.)),(outer,(1.,0.))]
    return pts,tri,th,bc


def fields(th,pts,tri,u,p):
    from pinneapple_simulation.numerical_solvers.taylor_hood import TaylorHoodSolution
    sol=TaylorHoodSolution(th,u,p)
    q=pts[tri].mean(axis=1)
    uv=sol.velocity(q)
    pp=sol.pressure(q)
    area=np.abs(_cross(pts[tri[:,1]]-pts[tri[:,0]],pts[tri[:,2]]-pts[tri[:,0]]))/2
    # Pressure mean gauge, exact for linear pressure on each triangle.
    pressure=pp-np.average(pp,weights=area)
    return uv,pressure


def solve(c=StationarySectionConfig()):
    pts,tri,th,bc=_native(c)
    sol=th.solve(bc,navier_stokes=True,tol=1e-9,max_iter=30,pressure_fixed=True)
    uv,p=fields(th,pts,tri,sol.u,sol.p)
    out=dict(points_chord=pts,triangles=tri,velocity_dofs=sol.u,pressure_dofs=sol.p,
             velocity_centres_dimensionless=uv,pressure_centres_dimensionless=p)
    audit(c,out)
    return out


def audit(c,r):
    from skfem import Functional
    from skfem.helpers import div,dot,grad,mul
    pts,tri,th,bc=_native(c)
    if not np.array_equal(pts,r["points_chord"]) or not np.array_equal(tri,r["triangles"]):
        raise ValueError("native stationary section geometry mismatch")
    u=np.asarray(r["velocity_dofs"])
    p=np.asarray(r["pressure_dofs"])
    if u.shape!=(th.ub.N,) or p.shape!=(th.pb.N,) or not np.isfinite(u).all() or not np.isfinite(p).all() or abs(p[0])>1e-10:
        raise ValueError("native velocity/pressure gauge mismatch")
    fixed,values=th._dirichlet(bc)
    bc_error=np.max(np.abs(u[fixed]-values[fixed]))
    uv,pressure=fields(th,pts,tri,u,p)
    if not np.allclose(uv,r["velocity_centres_dimensionless"],rtol=1e-9,atol=1e-9) or not np.allclose(
            pressure,r["pressure_centres_dimensionless"],rtol=1e-9,atol=1e-9):
        raise ValueError("native sample field mismatch")
    _,conv=th._convection(u,jacobian=False)
    visc=th.K@u
    pres=th.B.T@p
    res=visc+conv+pres
    free=np.setdiff1d(np.arange(len(u)),fixed)
    scale=max(np.linalg.norm(visc[free])+np.linalg.norm(conv[free])+np.linalg.norm(pres[free]),1e-12)
    momentum=np.linalg.norm(res[free])/scale
    weak_div=np.linalg.norm(th.B@u)
    U=th.ub.interpolate(u)
    @Functional
    def strong_div(w):
        return div(w["v"])**2
    @Functional
    def convwork(w):
        return dot(mul(grad(w["v"]),w["v"]),w["v"])
    strong=float(np.sqrt(strong_div.assemble(th.ub,v=U)))
    conv_energy=float(convwork.assemble(th.ub,v=U))
    boundary_work=float(u[fixed]@res[fixed])
    diss=float(u@visc)
    energy=abs(boundary_work-diss-conv_energy)/max(abs(boundary_work),diss,1e-12)
    # Prescribed constant outer velocity and stationary inner wall: exact net geometric boundary flux.
    na=len(profile_rays(c.angular_refinement)[1])
    outer=pts[-na:]
    edges=np.roll(outer,-1,axis=0)-outer
    net_flux=float(np.sum(edges[:,1]))
    if max(momentum,weak_div,bc_error,energy,abs(net_flux))>1e-7:
        raise ValueError("native stationary low-Re momentum/continuity/energy/boundary screen failed")
    return {"momentum_relative":float(momentum),"weak_divergence":float(weak_div),
            "strong_divergence_l2":strong,"boundary_velocity_error":float(bc_error),
            "energy_relative":float(energy),"net_boundary_flux_dimensionless":net_flux,
            "viscous_dissipation_dimensionless":diss,"max_speed_ratio":float(np.linalg.norm(uv,axis=1).max()),
            "pressure_span_dimensionless":float(np.ptp(pressure)),"elements":len(tri),
            "velocity_dofs":len(u),"pressure_dofs":len(p),"reynolds":c.reynolds}


def couette_limit(n_theta,nr):
    """Independent bounded circular annular creeping Couette analytical velocity benchmark."""
    from skfem import MeshTri
    from pinneapple_simulation.numerical_solvers.taylor_hood import TaylorHood
    theta=2*np.pi*np.arange(n_theta)/n_theta
    dirs=np.column_stack((np.cos(theta),np.sin(theta)))
    pts,tri=ring_mesh(dirs,np.ones(n_theta),3.,nr,1.)
    th=TaylorHood(MeshTri(pts.T.copy(),tri.T.copy()),nu=1.)
    def exact(x):
        rad=np.hypot(*x)
        # inner stationary r=1, outer angular speed 1/3, u_theta(3)=1.
        mag=3/8*(rad-1/rad)
        return np.vstack((-mag*x[1]/rad,mag*x[0]/rad))
    sol=th.solve([(lambda x: np.linalg.norm(x,axis=0)<1.5,(0.,0.)),
                  (lambda x: np.linalg.norm(x,axis=0)>2.,exact)],
                 navier_stokes=False,pressure_fixed=True)
    q=pts[tri].mean(axis=1)
    v=sol.velocity(q)
    ref=exact(q.T).T
    area=np.abs(_cross(pts[tri[:,1]]-pts[tri[:,0]],pts[tri[:,2]]-pts[tri[:,0]]))/2
    return float(np.sqrt(np.sum(area[:,None]*(v-ref)**2)/np.sum(area[:,None]*ref**2)))


def prepare_stationary_rans(folder):
    """Prepare, do not run, one fixed public civilian S809 laboratory comparison at Re=1e6.
    Existing OpenFOAM/gmsh adapter required; fully turbulent wall treatment differs from free transition.
    Not a validation result or substitute for low-Re native evidence.
    """
    from pinneapple_simulation.numerical_solvers import airfoil2d
    if not airfoil2d.foam_available():
        raise RuntimeError("OpenFOAM unavailable; no RANS case or result claimed")
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=False)
    loop=contour()
    airfoil2d.write_case_2d(str(folder),speed=15.,alpha_deg=0.,nu=1.5e-5,rho=1.225,iterations=1200)
    return airfoil2d.write_mesh(str(folder),loop)
