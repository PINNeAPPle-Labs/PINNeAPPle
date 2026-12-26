"""Generate a reproducible collisionless cluster benchmark and render input."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.stats import kstest

from pinneapple_physics.astro import plummer_cluster as p


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    x, v = p.sample_equilibrium(12000, seed=20261226)
    result = p.evolve(x, v, 8.0, 800, snapshots=4)
    r = np.linalg.norm(result.position, axis=2)
    rp = np.linalg.norm(result.position[:, :, :2], axis=2)
    diag = {
        "scope": "static collisionless Plummer equilibrium; synthetic tracers, no observational data",
        "n": len(x), "seed": 20261226, "duration": 8.0, "steps": 800,
        "units": "G=M=a=1",
        "time": result.time.tolist(),
        "ks_3d": [float(kstest(rr,p.enclosed_mass).statistic) for rr in r],
        "ks_projected": [float(kstest(rr,p.projected_mass).statistic) for rr in rp],
        "half_mass_radius": np.median(r, axis=1).tolist(),
        "virial_ratio": [p.virial_ratio(xx,vv) for xx,vv in zip(result.position,result.velocity)],
        "max_relative_energy_error": result.max_relative_energy_error,
        "max_absolute_angular_momentum_error": result.max_absolute_angular_momentum_error,
        "reference_half_mass_radius": (2**(2/3)-1)**(-0.5),
    }
    # Independent adaptive high-order integration on a locked subset.
    a, b = x[:32], v[:32]
    def rhs(t,s):
        a,b = s.reshape(2,-1,3)
        return np.r_[b.ravel(), p.acceleration(a).ravel()]
    ref = solve_ivp(rhs, (0,4),np.r_[a.ravel(),b.ravel()],method="DOP853",rtol=1e-12,atol=1e-13)
    assert ref.success
    refinement=[]
    for steps in (80,160,320,640):
        k=p.evolve(a,b,4,steps)
        q=np.r_[k.position[-1].ravel(),k.velocity[-1].ravel()]
        refinement.append({"dt":4/steps,"absolute_state_l2":float(np.linalg.norm(q-ref.y[:,-1])),
                           "max_relative_energy_error":k.max_relative_energy_error})
    diag["refinement"]=refinement
    diag["observed_order"]=[float(np.log2(refinement[i]["absolute_state_l2"]/refinement[i+1]["absolute_state_l2"])) for i in range(3)]
    # A separate sampling-size study measures Monte Carlo, not timestep convergence.
    diag["monte_carlo"]=[]
    for n in (1000,4000,16000):
        ks=[]
        for seed in range(8):
            q,_=p.sample_equilibrium(n,seed)
            ks.append(float(kstest(np.linalg.norm(q,axis=1),p.enclosed_mass).statistic))
        diag["monte_carlo"].append({"n":n,"mean_ks":float(np.mean(ks)),"std_ks":float(np.std(ks))})
    np.savez_compressed(out/"cluster.npz",time=result.time,position=result.position,velocity=result.velocity)
    np.savetxt(out/"blender_particles.csv",np.column_stack((result.position[-1],np.linalg.norm(result.velocity[-1],axis=1))),
               delimiter=",",header="x,y,z,speed",comments="")
    (out/"metrics.json").write_text(json.dumps(diag,indent=2))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax=plt.subplots(1,3,figsize=(13,4),layout="constrained")
    radii=np.linspace(0,7,300)
    ax[0].plot(radii,p.enclosed_mass(radii),color="black",label="analytic")
    for i,rr in enumerate(r):
        ax[0].plot(np.sort(rr),np.arange(1,len(rr)+1)/len(rr),alpha=.7,label=f"t={result.time[i]:.0f}")
    ax[0].set(xlabel="r/a",ylabel="M(<r)/M",xlim=(0,7),title="3D enclosed mass")
    ax[0].legend(fontsize=8)
    edges=np.arange(0,5.1,.5)
    for rr,vv,t in zip(rp,result.velocity,result.time):
        middle=(edges[:-1]+edges[1:])/2
        sigma=[np.std(vv[(rr>=lo)&(rr<hi),2]) for lo,hi in zip(edges[:-1],edges[1:])]
        ax[1].plot(middle,sigma,marker=".",alpha=.6,label=f"t={t:.0f}")
    ax[1].plot(radii,p.projected_dispersion(radii),color="black",label="analytic")
    ax[1].set(xlabel="R/a",ylabel="sigma los / sqrt(GM/a)",xlim=(0,5),title="Projected dispersion")
    ax[1].legend(fontsize=8)
    dt=np.array([f["dt"] for f in refinement])
    e=np.array([f["absolute_state_l2"] for f in refinement])
    ax[2].loglog(dt,e,"o-",label="vs DOP853")
    ax[2].loglog(dt,e[0]*(dt/dt[0])**2,"--",label="second order")
    ax[2].set(xlabel="dt",ylabel="absolute state L2",title="Time-step convergence")
    ax[2].legend()
    fig.suptitle("PINNeAPPle • collisionless Plummer cluster • numerical reference")
    fig.savefig(out/"validation.png",dpi=180)
    print(json.dumps(diag,indent=2))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,default=Path("cluster_out"))
    main(ap.parse_args().out)
