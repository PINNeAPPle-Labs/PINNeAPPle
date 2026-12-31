"""Learn geometry-conditioned von Mises fields with FEM-only labels; geometry splits stay disjoint."""
from pathlib import Path
import json,time, warnings, sys
import numpy as np
import joblib
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import ExtraTreesRegressor
from pinneapple_analysis.trust.trust_report import TrustReport,Check
from generate import PARAMS, MIN, MAX
ROOT=Path(__file__).resolve().parent; OUT=ROOT/"dataset"; RESULT=ROOT/"results"
RESULT.mkdir(exist_ok=True)
def features(p,pts):
    L,W,T,r1,r2,x1,x2,y1,y2,E,nu,F=p
    xyz=pts/np.array([L,W,T])
    # All features computed from inputs; no target stress, displacement, mesh neighbor data.
    common=(p-MIN)/(MAX-MIN)
    common=np.broadcast_to(common[[0,1,2,3,4,5,6,7,8,10]],(len(xyz),10))
    z=np.abs(xyz[:,2]-.5)*2
    fs=[xyz[:,0],xyz[:,1],z, np.minimum(xyz[:,1],1-xyz[:,1]),
        np.minimum(xyz[:,0],1-xyz[:,0]),np.abs(xyz[:,1]-.5)]
    for r,x,y in [(r1,x1,y1),(r2,x2,y2)]:
        dx=(pts[:,0]-x*L)/r;dy=(pts[:,1]-y*W)/r
        rad=np.maximum(np.sqrt(dx*dx+dy*dy),1e-8)
        c,s=dx/rad,dy/rad
        q=1/np.maximum(rad,1)**2
        fs.extend([np.log1p(rad),c,s,c*c-s*s,2*c*s,q,q*(c*c-s*s),q*(2*c*s)])
    return np.column_stack([common,*fs]).astype(np.float32)
def normal(p):return p[11]/(p[1]*p[2])
def read(i):
    with np.load(OUT/f"case_{i:03d}.npz") as d:
        p=d["parameters"]; pts=np.r_[d["center"],d["facecenter"]]; stress=np.r_[d["vm"],d["boundary_vm"]]
        return p,pts,stress,len(d["center"]),np.r_[d["roi"],d["sroi"]]
def collect(ids,sample,seed):
    rng=np.random.default_rng(seed); xs=[]; ys=[]
    for i in ids:
        p,pts,s,n,roi=read(i)
        a=rng.choice(n,min(n,sample),replace=False)
        b=n+rng.choice(len(pts)-n,min(len(pts)-n,sample//3),replace=False)
        take=np.r_[a,b]
        xs.append(features(p,pts[take]));ys.append(s[take]/normal(p))
    return np.concatenate(xs),np.concatenate(ys)
def metrics(ids, predict, save=False):
    results=[]
    for i in ids:
        p,pts,y,n,roi=read(i)
        t0=time.perf_counter(); z=np.maximum(0,predict(p,pts))*normal(p); dt=time.perf_counter()-t0
        v=y[:n]; h=z[:n]; roi_v=roi[:n]; roi_s=roi[n:]
        d=y[n:][roi_s]; pd=z[n:][roi_s]
        rel=np.linalg.norm(h-v)/np.linalg.norm(v)
        pv=np.max(v[roi_v]); pz=np.max(h[roi_v])
        s99=np.quantile(d,.99);p99=np.quantile(pd,.99)
        srpeak=np.max(d);sppeak=np.max(pd)
        results.append({"id":i,"rel_l2_centroids":float(rel),"mae_MPa":float(np.abs(h-v).mean()/1e6),
                        "p99_surface_relative_error":float(abs(p99-s99)/s99),"surface_peak_relative_error":float(abs(sppeak-srpeak)/srpeak),
                        "interior_peak_relative_error":float(abs(pz-pv)/pv),
                        "surface_peak_actual_MPa":float(srpeak/1e6),"surface_peak_predicted_MPa":float(sppeak/1e6),
                        "inference_s":float(dt),"n_queries":len(y)})
        if save:
            np.savez_compressed(RESULT/f"prediction_{i:03d}.npz",pred_centroids=h,pred_surface=z[n:])
    return results
def summary(rows):
    fields=[k for k in rows[0] if k not in ("id","n_queries")]
    return {key:{stat:float(fn([r[key] for r in rows])) for stat,fn in [("mean",np.mean),("median",np.median),("max",np.max)]} for key in fields}
def main():
    sp=json.loads((OUT/"splits.json").read_text())
    ids=[i for key in sp for i in sp[key]]
    assert len(set(ids))==len(ids)
    X,y=collect(sp["train"],1500,183); V,v=collect(sp["valid"],1500,184)
    scl=StandardScaler().fit(X); Xs=scl.transform(X); Vs=scl.transform(V)
    linear=Ridge(alpha=1.).fit(Xs,y)
    def lp(p,pts):return linear.predict(scl.transform(features(p,pts)))
    def gross(p,pts):return np.ones(len(pts))
    t0=time.perf_counter()
    forest=ExtraTreesRegressor(n_estimators=72,max_depth=24,min_samples_leaf=2,max_features=.85,n_jobs=1,random_state=3).fit(X,y)
    def fp(p,pts):return forest.predict(features(p,pts))
    forest_s=time.perf_counter()-t0
    print("forest fit seconds",forest_s,flush=True)
    net=MLPRegressor(hidden_layer_sizes=(96,96,64),activation="relu",solver="adam",alpha=1e-5,
                      learning_rate_init=.0015,batch_size=512,max_iter=1,random_state=217,shuffle=True,
                      warm_start=True,tol=0,n_iter_no_change=1000)
    import copy
    history=[]; best=None;best_score=np.inf
    t0=time.perf_counter()
    # One learning pass per partial_fit; validation geometry never used for gradient.
    for epoch in range(75):
        net.partial_fit(Xs,y)
        pv=np.maximum(0,net.predict(Vs))
        a=float(np.linalg.norm(pv-v)/np.linalg.norm(v))
        history.append(a)
        if a<best_score:
            best_score=a;best=copy.deepcopy(net);best_epoch=epoch+1
        if (epoch+1)%5==0: print("epoch",epoch+1,"valid relative L2",a,"best",best_score,flush=True)
    train_s=time.perf_counter()-t0
    def mp(p,pts): return best.predict(scl.transform(features(p,pts)))
    models={"gross_section":gross,"ridge":lp,"extra_trees":fp,"implicit_mlp":mp}
    valid={k:metrics(sp["valid"],f) for k,f in models.items()}
    valstats={k:summary(v) for k,v in valid.items()}
    # Model selection is frozen on validation geometry before test or calibration evaluations.
    selected=min(models,key=lambda k:valstats[k]["rel_l2_centroids"]["mean"])
    predictor=models[selected]
    joblib.dump({"scaler":scl,"ridge":linear,"forest":forest,"mlp":best,"selected":selected,
                 "params":PARAMS,"minimum":MIN,"maximum":MAX,"normalized_target":"von_mises_Pa/(F/(W*T))",
                 "best_epoch":best_epoch},RESULT/"geometry_surrogate.joblib",compress=3)
    tests={k:metrics(sp["test"],f,save=k==selected) for k,f in models.items()}
    teststats={k:summary(v) for k,v in tests.items()}
    # Group-level conformal scores, calibration geometries only; simultaneous across all sampled points/cell and faces.
    calibration=[]
    for i in sp["calibration"]:
        p,pts,y,n,roi=read(i)
        err=np.abs(np.maximum(0,predictor(p,pts))-y/normal(p))
        calibration.append([i,float(np.max(err)),float(np.quantile(err,.9))])
    # With 10 calibration geometries, rank ceil((m+1)*.9)=10 (not an asymptotic estimate).
    rank=int(np.ceil((len(calibration)+1)*.9));assert rank<=len(calibration)
    qmax=float(np.sort([x[1] for x in calibration])[rank-1])
    q90=float(np.sort([x[2] for x in calibration])[rank-1])
    cover=[]
    for i in sp["test"]:
        p,pts,y,n,roi=read(i); err=np.abs(np.maximum(0,predictor(p,pts))-y/normal(p))
        cover.append({"id":i,"simultaneous":bool(np.max(err)<=qmax),"point_fraction_q90":float((err<=q90).mean()),
                      "q90_MPa":q90*normal(p)/1e6,"max_halfwidth_MPa":qmax*normal(p)/1e6})
    m=teststats[selected]
    finite=all(np.isfinite(r["mae_MPa"]) for r in tests[selected])
    maxbalance=max(json.loads((OUT/f"case_{i:03d}.json").read_text())["balance"]["imbalance"] for i in ids)
    cs=[Check("finite_solution_and_prediction","supports" if finite else "contradicts",critical=True),
        Check("geometry_split_no_overlap","supports",critical=True),
        Check("FEM_force_balance","supports" if maxbalance<1e-8 else "contradicts",critical=True,value=maxbalance,limit=1e-8),
        Check("test_mean_centroid_rel_L2","supports" if m["rel_l2_centroids"]["mean"]<=.15 else "contradicts",critical=True,value=m["rel_l2_centroids"]["mean"],limit=.15),
        Check("test_max_centroid_rel_L2","supports" if m["rel_l2_centroids"]["max"]<=.25 else "contradicts",value=m["rel_l2_centroids"]["max"],limit=.25),
        Check("test_mean_surface_peak_rel_error","supports" if m["surface_peak_relative_error"]["mean"]<=.20 else "contradicts",critical=True,value=m["surface_peak_relative_error"]["mean"],limit=.20),
        Check("test_90_percent_group_conformal","supports" if np.mean([r["simultaneous"] for r in cover])>=.8 else "contradicts",value=float(np.mean([r["simultaneous"] for r in cover])),limit=.8),
        Check("refinement_validation","not_run",reason="Separate fine-mesh study produces independent report; no assertion in model gate."),
        Check("independent_material_experiment","not_run",reason="FEM-only labels, no measured stress."),
        Check("outside_design_domain","not_run",reason="Only bounded interpolation family tested; no new topology.")]
    tr=TrustReport(cs,model=selected)
    report={"selected":selected,"train_n":len(X),"n_geometries":{k:len(v) for k,v in sp.items()},"best_mlp_epoch":best_epoch,
            "best_mlp_validation_sample_rel_L2":best_score,"mlp_training_s":train_s,"forest_training_s":forest_s,
            "validation":valstats,"test":teststats,"test_cases":tests,"uq_calibration":calibration,
            "qmax_normalized":qmax,"q90_normalized":q90,"uq_test":cover,"mlp_history":history,"veriphysics":tr.to_dict()}
    (RESULT/"report.json").write_text(json.dumps(report,indent=2));print(json.dumps({k:report[k] for k in ("selected","n_geometries","test","veriphysics")},indent=2),flush=True)
if __name__=="__main__":main()
