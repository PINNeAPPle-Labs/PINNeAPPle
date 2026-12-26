import importlib, importlib.util, json, math, os, pathlib, sys, time, types
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parent
# Exactly the repository's NumPy-only granular package, without importing unrelated optional Torch/CAD backends.
p=types.ModuleType("pinneapple_simulation"); p.__path__=[str(ROOT/"core/src/pinneapple_simulation")]
sys.modules[p.__name__]=p
from pinneapple_simulation.granular import World, Material, RotatingDrum, Sphere, ForceModel
N=500; R=.042; L=.020; r=.0025; density=7850.; rpm=40.; E=2.5e7
particle=Material(E=E,nu=.3,density=density,restitution=.8,mu=.35,mu_roll=.02,mu_twist=0.0)
wall=Material(E=E,nu=.3,density=density,restitution=.8,mu=.35,mu_roll=.02,mu_twist=0.0)
drum=RotatingDrum(radius=R,length=L,rpm=rpm,lifters=0,facets=48,wall_material=wall)
w=World(model=ForceModel(mode="hertz"),walls=[drum.wall()])
# Exact non-overlapping lattice placement with native wall geometry, fixed seed not target fitted.
xy=np.arange(-7,8)*.00515; z=np.array([-1,0,1])*.00515
g=np.stack(np.meshgrid(xy,xy,z,indexing="ij"),-1).reshape(-1,3)
g=g[np.hypot(g[:,0],g[:,1]) + r < R*math.cos(math.pi/48)]
rng=np.random.default_rng(20261226);g=g[rng.permutation(len(g))][:N]
assert len(g)==N, len(g)
for q in g: w.add(Sphere(r,density=density),position=q,material=particle)
w.finalize()
dt=float(os.environ.get("DEM_DT","4e-5"));print("N",w.n,"stable",w.recommended_timestep(),"dt",dt,flush=True)
assert dt <= w.recommended_timestep()
# raster silhouette exactly 404x404, projection along horizontal drum axis to the side-view plane.
size=404; x=np.linspace(-R,R,size); y=np.linspace(R,-R,size); px=(2*R)/(size-1)
def metrics(pos):
    image=np.zeros((size,size),dtype=bool)
    for X,Y,Z in pos:
        cx=int(np.round((X+R)/px));cy=int(np.round((R-Y)/px));rp=int(np.ceil(r/px))+1
        i0=max(0,cy-rp);i1=min(size,cy+rp+1);j0=max(0,cx-rp);j1=min(size,cx+rp+1)
        image[i0:i1,j0:j1] |= ((x[j0:j1][None,:]-X)**2+(y[i0:i1,None]-Y)**2 <= r*r)
    roi=image[size//4:3*size//4,size//4:3*size//4]
    col=np.flatnonzero(roi.any(0))
    if len(col)<int(.8*roi.shape[1]):return float("nan"),float("nan"),float(len(col)/roi.shape[1]),image
    top=roi[:,col].argmax(0)
    angle=float(abs(np.degrees(np.arctan(np.polyfit(col,top,1)[0]))))
    # paper §2.1.2: fill underneath uppermost silhouette in each column; count black boundary with white neighbour.
    filled=np.zeros_like(image)
    for k in np.flatnonzero(image.any(0)): filled[image[:,k].argmax():,k]=True
    # Clip to the actual circular drum silhouette; no imaginary grains outside physical drum.
    filled &= (x[None,:]**2+y[:,None]**2 <= R**2)
    pad=np.pad(filled,1,constant_values=False)
    interface=filled & (~pad[:-2,1:-1]|~pad[2:,1:-1]|~pad[1:-1,:-2]|~pad[1:-1,2:])
    ri=float(interface.sum()/size)
    return angle,ri,float(len(col)/roi.shape[1]),image
if "--speed" in sys.argv:
    w.walls[0].omega=drum.omega
    before=time.monotonic()
    for _ in range(200): d=w.step(dt)
    print("200 steps seconds",time.monotonic()-before,"max penetration",d.max_penetration_ratio,flush=True)
    raise SystemExit
# settle/rotate, retain actual full snapshot time history and no fabricated data.
w.walls[0].omega=0.
phase=[(.15,0.),(1.5,drum.omega),(1.5,drum.omega)]
frames=[];vels=[];times=[];angles=[];rough=[];cover=[];diag_history=[];max_pen=0.;escaped=0
start=time.monotonic()
for phase_i,(duration,omega) in enumerate(phase):
    w.walls[0].omega=omega
    steps=round(duration/dt)
    sample_at=set(np.linspace(0,steps-1,20,dtype=int)) if phase_i==2 else set()
    for k in range(steps):
        d=w.step(dt);max_pen=max(max_pen,float(d.max_penetration_ratio))
        if not np.isfinite(w.position).all() or not np.isfinite(w.velocity).all():raise RuntimeError("nonfinite native state")
        escape=np.any(np.hypot(w.position[:,0],w.position[:,1])>R+r) or np.any(np.abs(w.position[:,2])>L/2+r)
        if escape:escaped+=1
        if k%max(1,round(.25/dt))==0 or k==steps-1:
            diag_history.append([float(w.time),float(d.kinetic_energy),float(d.gravity_energy),float(d.max_penetration_ratio),int(d.contacts)])
            print("phase",phase_i,"t",round(w.time,4),"walltime",round(time.monotonic()-start,1),"max_pen",max_pen,flush=True)
        if k in sample_at:
            a,b,c,im=metrics(w.position)
            frames.append(w.position.copy());vels.append(w.velocity.copy());times.append(float(w.time));angles.append(a);rough.append(b);cover.append(c)
    if phase_i==0:
        settled=w.position.copy()
tag=f"dt{dt:.0e}".replace("-","m")
np.savez_compressed(ROOT/f"actual_frames_{tag}.npz",positions=np.asarray(frames),velocities=np.asarray(vels),times=np.asarray(times),radius=r,initial=g,settled=settled)
def clean(x):return None if not np.isfinite(x) else float(x)
# Roughness definition may include wall contacts depending segmentation; provide actual measured values and limits.
a=np.asarray(angles); ri=np.asarray(rough)
report={"solver":"pinneapple_simulation.granular.World exact main source","n":N,"dt":dt,"duration_s":float(w.time),"wall_elapsed_s":time.monotonic()-start,
"max_penetration_ratio":max_pen,"escape_steps":escaped,"angles_deg":[clean(x) for x in a],"roughness":[clean(x) for x in ri],"ROI_coverage":cover,
"angle_mean_deg":clean(np.nanmean(a)),"roughness_mean":clean(np.nanmean(ri)),
"split_mean_angle_difference_deg":clean(abs(np.nanmean(a[:10])-np.nanmean(a[10:]))),
"diagnostics":diag_history,"actual_measurement_frames":len(frames)}
(ROOT/f"raw_report_{tag}.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
print(json.dumps({k:v for k,v in report.items() if k not in ("diagnostics","angles_deg","roughness","ROI_coverage")}),flush=True)
