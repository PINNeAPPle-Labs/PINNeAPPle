"""Compare held-out measured markers to native simulation; no fitting."""
import csv
import hashlib
import io
import json
from pathlib import Path
import numpy as np
from scipy.interpolate import RegularGridInterpolator
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).parent
LOCK="8767ce2981fd9c32995ac32889ad168b01b7cdac9a60a3e67b3a77af3ba74925"
CHECKOUT_LOCK="0ff9ee448bf39b959bae2b982bb4e08863030d25d6973f3f348b7244b9920326"


def read_locked_csv(raw):
    """Accept only exact original bytes or the identical LF-normalized checkout."""
    digest=hashlib.sha256(raw).hexdigest()
    if digest!=LOCK:
        if digest!=CHECKOUT_LOCK or hashlib.sha256(raw.replace(b"\n",b"\r\n")).hexdigest()!=LOCK:
            raise ValueError("Measured profile CSV failed its original or checkout SHA-256 lock")
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8"), newline="")))


p=ROOT/'measured_profiles.csv'
rows=read_locked_csv(p.read_bytes())
meas=np.array([float(r["velocity_over_lid_speed"]) for r in rows])
out=ROOT/'outputs'


def read(key):
    with np.load(out/f'{key}.npz') as data:
        return {k:data[k] for k in ('coordinates','velocity','time')}


def profile(data,t,z,comp):
    xyz=data["coordinates"]
    axes=(xyz[:,0,0,0],xyz[0,:,0,1],xyz[0,0,:,2])
    idx=np.flatnonzero(np.isclose(data["time"],t))
    if len(idx)!=1: raise ValueError("Missing observation time")
    compid=0 if comp=='ux' else 1
    interp=RegularGridInterpolator(axes,data['velocity'][idx[0],...,compid],bounds_error=True)
    s=axes[1] if comp=='ux' else axes[0]
    center=np.full_like(s,.5);span=np.full_like(s,z)
    pts=np.c_[center,s,span] if comp=='ux' else np.c_[s,center,span]
    a=interp(pts)
    return np.r_[0,s,1],np.r_[-1 if comp=="ux" else 0,a,0]


def metric(pred,truth):
    e=pred-truth
    return {"n":len(truth),"relative_l2":float(np.linalg.norm(e)/np.linalg.norm(truth)),
            "rmse_over_lid":float(np.sqrt(np.mean(e*e))),"bias_over_lid":float(e.mean()),
            "mae_over_lid":float(np.mean(abs(e))),"max_abs_over_lid":float(np.max(abs(e)))}


def main():
    datasets={}
    predictions={}
    report={}
    zlist=[0,.5,.75];times=[4,8,12]
    fig,axs=plt.subplots(3,3,figsize=(13,11),layout='constrained',sharex=True,sharey=True)
    for f in sorted(out.glob('n*_dt*.npz')):
        key=f.stem
        d=read(key); datasets[key]=d
        pred=[]
        for r in rows:
            t=float(r['time']);z=float(r['z_solver']);co=r['component']
            s,u=profile(d,t,z,co)
            pos=float(r['y'] if co=='ux' else r['x'])
            pred.append(np.interp(pos,s,u))
        pred=np.asarray(pred); predictions[key]=pred
        report[key]=metric(pred,meas)
        report[key]['max_abs_spanwise_velocity_over_lid']=float(np.max(abs(d['velocity'][...,2])))
        report[key]['per_plane']={str(z):metric(pred[np.array([float(r['z_paper'])==z for r in rows])],
                                               meas[np.array([float(r['z_paper'])==z for r in rows])]) for z in zlist}
        report[key]['per_time']={str(t):metric(pred[np.array([float(r['time'])==t for r in rows])],
                                              meas[np.array([float(r['time'])==t for r in rows])]) for t in times}
    fine=max((k for k in datasets if 'dt1' in k), key=lambda k:int(k.split('_')[0][1:]))
    for i,z in enumerate(zlist):
        for j,t in enumerate(times):
            ax=axs[i,j]
            for comp,color in [('ux','#1670b8'),('uy','#df722b')]:
                m=np.array([float(r['z_paper'])==z and float(r['time'])==t and r['component']==comp for r in rows])
                coords=np.array([float(r['y'] if comp=='ux' else r['x']) for r in rows])[m]
                ax.errorbar(coords,meas[m],yerr=.022+abs(meas[m])*.03,xerr=.011,fmt='o',
                         ms=4,alpha=.85,color=color,label=f'{comp} measured')
                s,u=profile(datasets[fine],t,z+1,comp)
                ax.plot(s,u,'-',color=color,label=f'{comp} native')
            ax.set_title(f'z/B={z:g}; tU/B={t}')
            ax.grid(alpha=.2)
            if i==2: ax.set_xlabel('Profile coordinate / B')
            if j==0: ax.set_ylabel('Velocity / lid speed')
            if i==0 and j==0: ax.legend(fontsize=7)
    fig.suptitle('PINNeAPPle native 3D closed cavity | Re=1000 | 72 measured profile points\n'
                 'Experimental markers digitized from Guermond et al. (2002), Figs. 11–13',
                 fontsize=14,weight='bold')
    fig.savefig(out/'profile_comparison.png',dpi=175)
    # Independent spatial and time sensitivity of prediction vectors and common coarse cell centers.
    comparisons={}
    for a,b in [('n16_dt1','n24_dt1'),('n24_dt1','n32_dt1'),('n32_dt1','n40_dt1'),('n40_dt1','n48_dt1'),('n32_dt1','n32_dt2')]:
        if a not in datasets or b not in datasets: continue
        da,db=datasets[a],datasets[b]
        q=da['coordinates']; qb=db['coordinates']
        axes=(qb[:,0,0,0],qb[0,:,0,1],qb[0,0,:,2])
        vs=[]; ref=[]
        for t in times:
            ai=np.flatnonzero(np.isclose(da['time'],t))[0]
            bi=np.flatnonzero(np.isclose(db['time'],t))[0]
            inter=RegularGridInterpolator(axes, db['velocity'][bi],bounds_error=False)
            val=inter(q)
            # Do not extrapolate physical wall/off-grid cells.
            valid=np.isfinite(val).all(axis=-1)
            vs.append(da['velocity'][ai][valid].ravel());ref.append(val[valid].ravel())
        comparisons[f'{a}_to_{b}']={'profile_relative_l2':float(np.linalg.norm(predictions[a]-predictions[b])/np.linalg.norm(predictions[b])),
                                   'common_volume_relative_l2':float(np.linalg.norm(np.concatenate(vs)-np.concatenate(ref))/np.linalg.norm(np.concatenate(ref)))}
    result={"experimental_csv_sha256":LOCK,"metrics":report,"comparisons":comparisons}
    (out/'comparison_metrics.json').write_text(json.dumps(result,indent=2))
    with (out/'measured_predicted.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])+list(predictions))
        w.writeheader()
        for i,r in enumerate(rows):w.writerow({**r,**{k:float(v[i]) for k,v in predictions.items()}})
    print(json.dumps(result,indent=2))
    # Visualize true 3D flow component slices, not a synthetic CAD render.
    d=datasets[fine];q=d['coordinates']; v=d['velocity'][-1]; n=v.shape[2]//2
    fig2,ax2=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    for ax,k in zip(ax2,[n,n+n//2,n+3*n//4]):
        m=ax.pcolormesh(q[:,:,k,0],q[:,:,k,1],v[:,:,k,2],shading='auto',cmap='RdBu_r',
                        vmin=-max(abs(v[...,2]).max(),1e-4),vmax=max(abs(v[...,2]).max(),1e-4))
        ax.quiver(q[::2,::2,k,0],q[::2,::2,k,1],v[::2,::2,k,0],v[::2,::2,k,1],
                  color='k',alpha=.7,scale=4)
        ax.set_aspect('equal');ax.set_title(f'z/B={q[0,0,k,2]-1:.3f}')
    fig2.colorbar(m,ax=ax2,label='Spanwise velocity w/U')
    fig2.suptitle('Computed 3D flow at tU/B=12 | contours: spanwise velocity; arrows: u,v')
    fig2.savefig(out/'native_3d_slices.png',dpi=175)


if __name__=='__main__':
    main()
