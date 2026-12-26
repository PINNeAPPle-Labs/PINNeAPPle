"""Experimental check: uniform flat civil laboratory flume, sediment-free wet-bed tests.
Invoke the unmodified native solver; no fitted experimental parameters."""
import argparse
import json
import time

import numpy as np
from pathlib import Path
from pinneapple_simulation.numerical_solvers.shallow_water_fv import ShallowWater2D
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('flume_output'))
    args = parser.parse_args()
    OUT = args.out
    OUT.mkdir(parents=True, exist_ok=True)
    # Primary source: Vosoughi et al., Data in Brief (2021), Tables 3-5, sediment=0 m rows.
    # https://www.sciencedirect.com/science/article/pii/S2352340921003668
    downstream=[.02,.04,.05]
    measured=np.array([[2.04,2.15,1.84,1.80],[1.92,2.02,1.74,1.67],[1.86,1.95,1.69,1.62]])
    gates=np.array([2.52,3.52,4.52,5.52])
    dxs=[.04,.02,.01]
    records=[]
    fig, ax=plt.subplots(1,2,figsize=(12,5),layout="constrained")
    for case, h1 in enumerate(downstream):
        for dx in dxs:
            t0=time.monotonic()
            nx=round(6/dx); ny=round(.30/dx)
            # Uniform x/y mesh, exactly fit width; straight smooth lab flume.
            m=ShallowWater2D(nx,ny,6/nx,.30/ny,cfl=.3,second_order=True)
            X,Y=m.centers(); m.h[:]=np.where(X<1.52,.30,h1)
            for k,x in enumerate(gates):
                m.add_depth_gauge(f"g{k}",float(x),.15)
            # 1.52m aligned exactly with all three x meshes. Measure arrivals before outlet reflection.
            m.run(2.85)
            t=np.r_[0,m.times]
            h=np.array([np.r_[h1,s.values] for s in m.sensors])
            # Extract wavefront at strongest positive slope (first arrival; upstream reflection may only arrive later).
            # Determine the first crossing of 0.005m above initial level, then restrict slope search to next 0.20s.
            # The 5mm independent threshold is only a numerical search trigger, NOT tuned to observations.
            fronts=[]; sens=[]
            for k, y in enumerate(h):
                dy=np.gradient(y,t)
                ix=np.flatnonzero(y>=h1+.005)
                if len(ix)==0: raise RuntimeError("Front did not reach gauge")
                first=ix[0]
                idx=np.flatnonzero((t>=t[max(0,first-2)])&(t<=t[first]+.20))
                peak=idx[np.argmax(dy[idx])]
                fronts.append(float(t[peak]))
                # front-detection sensitivity using small fixed depth perturbations, not an empirical uncertainty.
                ss=[]
                for eps in [.003,.010]:
                    j=np.flatnonzero(y>=h1+eps)
                    if len(j)==0: raise RuntimeError("No threshold crossing")
                    i=j[0]
                    ss.append(float(t[i-1]+(t[i]-t[i-1])*(h1+eps-y[i-1])/(y[i]-y[i-1])))
                sens.append(ss)
            speeds=1/np.diff([0]+fronts)
            # Main comparison: two interior intervals (no release-time or downstream-end ambiguity)
            model=speeds[1:3]; obs=measured[case,1:3]
            rec=dict(h1=h1,dx=dx,nx=nx,ny=ny,steps=len(m.times),arrival_s=fronts,
                     sensitivity_crossings_s=sens,model_celerity_m_s=speeds.tolist(),
                     measured_celerity_m_s=measured[case].tolist(),
                     interior_mae_m_s=float(np.mean(abs(model-obs))),interior_relative_l2=float(np.linalg.norm(model-obs)/np.linalg.norm(obs)),
                     health=m.health_report(),elapsed_s=time.monotonic()-t0)
            records.append(rec)
            fname=f"case_h{int(100*h1):02d}_dx{int(dx*1000):02d}.npz"
            np.savez_compressed(OUT/fname,time_s=t,depth_m=h,gauge_x_m=gates,final_h_m=m.h,final_hu_m2_s=m.hu,
                                final_hv_m2_s=m.hv,coordinate_x_m=X,coordinate_y_m=Y)
            print(json.dumps(rec),flush=True)
            if dx==dxs[-1]:
                color=f"C{case}"
                ax[0].plot([1,2],measured[case,1:3],marker="o",color=color,label=f"measured h₁={h1*100:.0f} cm")
                ax[0].plot([1,2],speeds[1:3],marker="s",ls="--",color=color,label=f"native h₁={h1*100:.0f} cm")
                ax[1].plot(t,h[1],color=color,label=f"h₁={h1*100:.0f} cm")
    ax[0].set(xticks=[1,2],xticklabels=["2.52–3.52 m","3.52–4.52 m"],ylabel="Front celerity (m/s)",title="Published lab video vs native shallow-water FV")
    ax[1].set(xlabel="Time (s)",ylabel="Depth (m)",title="Computed depth traces only, x=3.52m")
    for a in ax: a.legend(fontsize=8); a.grid(alpha=.25)
    fig.suptitle("PINNeAPPle | sediment-free laboratory flume | depth-averaged research")
    fig.savefig(OUT/"flume_comparison.png",dpi=180)
    (OUT/"metrics.json").write_text(json.dumps(records,indent=2))


if __name__ == '__main__':
    main()
