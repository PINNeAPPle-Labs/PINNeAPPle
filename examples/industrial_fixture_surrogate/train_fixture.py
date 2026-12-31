"""Train/test a geometry-conditioned nodal stress surrogate on actual independently
meshed civil bracket cases, with fixed geometry-level holdout and physical force scaling.
"""
import json,time,copy
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
import joblib
from fixture import NAMES,BOUNDS

def design_vector(r):return np.array([r['params'][k] for k in NAMES],float)
def features(nodes,r):
    p=design_vector(r);L,W,tb,tw,H,bw,OD,F,lr=p
    q=nodes/np.array([L,W,H+OD/2]);m=r['geometry_meta'];bearing=np.hypot(nodes[:,0]-m['lug_x'],nodes[:,2]-m['lug_z']);mount=np.min(np.stack([np.hypot(nodes[:,0]-x,nodes[:,1]-y) for x,y in m['mount_xy']],axis=1),axis=1)
    desc=(p-BOUNDS[:,0])/(BOUNDS[:,1]-BOUNDS[:,0]);desc=np.delete(desc,7) # force magnitude is handled analytically below
    # Canonical coordinates plus precisely defined distances to load/support geometry.
    geo=np.column_stack([q,(bearing-m['lug_r'])/H,(mount-m['mount_r'])/W,nodes[:,2]/tb,nodes[:,1]/bw,(nodes[:,0]-m['lug_x'])/L,(nodes[:,2]-m['lug_z'])/H])
    return np.column_stack([geo,np.broadcast_to(desc,(len(nodes),len(desc)))])
def physical_scale(r):return r['params']['force_N']/3000.
def read(row):
    root=Path(row['path']);r=json.loads((root/'report.json').read_text());d=np.load(root/'fields.npz');return root,r,{k:d[k] for k in d.files}
def actual_xy(row):
    _,r,d=read(row);return features(d['nodes'],r),d['von_mises'],r

def metrics(t,p):
    e=p-t;return {'mae_mpa':float(np.abs(e).mean()),'rmse_mpa':float(np.sqrt(np.mean(e**2))),'relative_l2':float(np.linalg.norm(e)/max(np.linalg.norm(t),1e-12)),'r2':float(1-np.sum(e**2)/max(np.sum((t-t.mean())**2),1e-12)),'peak_true_mpa':float(t.max()),'peak_pred_mpa':float(p.max()),'peak_relative_error':float(abs(p.max()-t.max())/max(t.max(),1e-12)),'max_abs_error_mpa':float(np.abs(e).max()),'hotspot_top5pct_mae_mpa':float(np.mean(np.abs(e)[t>=np.quantile(t,.95)]))}

def main():
    t0=time.monotonic();manifest=json.load(open('manifest.json'))['entries'];data=[r for r in manifest if r['status']=='SUCCESS'];train=[r for r in data if r['split']=='train'];val=[r for r in data if r['split']=='validation'];test=[r for r in data if r['split']=='test'];assert len(train)>=18 and len(val)>=3 and len(test)>=3
    # Exact actual mesh nodes only, sample stratified by stress peak; no test nodes used for fitting.
    xs=[];ys=[];rng=np.random.default_rng(607);cache={}
    for row in train:
        X,y,r=actual_xy(row);idx=np.unique(np.r_[rng.choice(len(y),min(2200,len(y)),replace=False),np.argsort(y)[-200:]])
        xs.append(X[idx]);ys.append(np.log1p(y[idx]/physical_scale(r)));cache[row['id']]=(X,y,r)
    X=np.concatenate(xs);Y=np.concatenate(ys);sx=StandardScaler().fit(X);sy=StandardScaler().fit(Y[:,None]);XX=sx.transform(X);YY=sy.transform(Y[:,None]).ravel()
    # Whole-geometry validation only, no random node split; retain best actual validation MAE checkpoint.
    model=MLPRegressor(hidden_layer_sizes=(96,96,64),activation='relu',solver='adam',batch_size=256,learning_rate_init=.001,alpha=1e-4,max_iter=1,random_state=42,warm_start=True)
    validation=[(row,*actual_xy(row)) for row in val];best=None;bestloss=np.inf;history=[];stale=0
    def predict(m,X,r):return np.maximum(0,np.expm1(sy.inverse_transform(m.predict(sx.transform(X))[:,None]).ravel()))*physical_scale(r)
    for epoch in range(1,61):
        model.partial_fit(XX,YY)
        if epoch%5==0 or epoch==1:
            losses=[np.mean(abs(predict(model,x,r)-y)) for _,x,y,r in validation];loss=float(np.mean(losses));history.append({'epoch':epoch,'whole_geometry_val_mae_mpa':loss});print('epoch',epoch,'valMAE',loss,flush=True)
            if loss<bestloss-1e-5:bestloss=loss;best=copy.deepcopy(model);stale=0
            else:stale+=1
            if stale>=5:break
    model=best;joblib.dump({'model':model,'x_scaler':sx,'y_scaler':sy,'bounds':BOUNDS,'names':NAMES,'feature_version':'fixture_v1','train_ids':[r['id'] for r in train],'train_designs':np.array([design_vector(r) for _,_,r in cache.values()])},'surrogate.joblib')
    # Independent nearest-geometry + nearest canonical coordinate interpolation baseline.
    def baseline(row,X,r):
        p=design_vector(r);dist=[]
        for i,(a,y,rr) in cache.items():
            diff=(design_vector(rr)-p)/(BOUNDS[:,1]-BOUNDS[:,0]);diff[7]=0;dist.append((float(np.linalg.norm(diff)),i))
        _,i=min(dist);tx,ty,tr=cache[i];tree=cKDTree(tx[:,:3]);ds,ix=tree.query(X[:,:3],k=4);weights=1/np.maximum(ds,1e-6);return (ty[ix]*weights).sum(1)/weights.sum(1)*physical_scale(r)/physical_scale(tr)
    val_scores=[];validation_metrics=[]
    for row,x,y,r in validation:
        pred=predict(model,x,r);err=np.abs(y-pred);val_scores.append(float(err.max()));validation_metrics.append({'id':row['id'],'model':metrics(y,pred),'baseline':metrics(y,baseline(row,x,r))})
    # Geometry-level split conformal max score. With four calibration geometries, 80% is
    # the highest finite order-statistic confidence; not an industrial or pointwise 90% claim.
    nominal=min(.8,len(val_scores)/(len(val_scores)+1));alpha=1-nominal;k=int(np.ceil((len(val_scores)+1)*nominal-1e-10));q=float(np.sort(val_scores)[k-1]) if k<=len(val_scores) else None
    out=[]
    for row in test:
        root,r,d=read(row);x=features(d['nodes'],r);y=d['von_mises'];pred=predict(model,x,r);base=baseline(row,x,r);a=metrics(y,pred);b=metrics(y,base);a['uncertainty_max_error_band_mpa']=q;a['empirical_node_coverage']=float(np.mean(np.abs(y-pred)<=q)) if q is not None else None;a['all_nodes_covered']=bool(np.max(np.abs(y-pred))<=q) if q is not None else None
        np.savez_compressed(root/'fields.npz',**d,predicted=pred,baseline=base);out.append({'id':row['id'],'path':str(root),'model':a,'baseline':b})
    report={'scope':'geometry-disjoint held-out nodal-averaged von Mises for same civil bracket family. Numerical FEA reference only; not external physical validation.','train_count':len(train),'validation_count':len(val),'test_count':len(test),'training_nodes':len(Y),'feature_count':XX.shape[1],'history':history,'best_validation_mae_mpa':bestloss,'validation_metrics':validation_metrics,'test':out,'mean_test_geometry_mae_mpa':float(np.mean([a['model']['mae_mpa'] for a in out])),'mean_baseline_geometry_mae_mpa':float(np.mean([a['baseline']['mae_mpa'] for a in out])),'mean_test_relative_l2':float(np.mean([a['model']['relative_l2'] for a in out])),'mean_baseline_relative_l2':float(np.mean([a['baseline']['relative_l2'] for a in out])),'mean_test_peak_relative_error':float(np.mean([a['model']['peak_relative_error'] for a in out])),'geometry_conformal_nominal_coverage':nominal,'calibration_geometry_count':len(val_scores),'calibration_max_scores_mpa':val_scores,'geometry_level_interval_halfwidth_mpa':q,'test_all_node_coverage_fraction':float(np.mean([a['model']['all_nodes_covered'] for a in out])) if q is not None else None,'ood_policy':'reject parameters outside training DOE design bounds; require CAD/FEA for novel topology or outside range; query geometry known by matching CAD hash; no extrapolation.','seconds':time.monotonic()-t0}
    bundle=joblib.load('surrogate.joblib');bundle['geometry_conformal_halfwidth_mpa']=q;dv=[]
    for _,_,_,rr in validation:
        d=(bundle['train_designs']-design_vector(rr))/(BOUNDS[:,1]-BOUNDS[:,0]);d[:,7]=0;dv.append(float(np.min(np.linalg.norm(d,axis=1))))
    bundle['validated_nearest_design_distance_limit']=max(dv);report['validated_nearest_design_distance_limit']=max(dv);joblib.dump(bundle,'surrogate.joblib');Path('surrogate_report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
