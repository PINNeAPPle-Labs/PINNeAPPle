"""Cycle 2: same-family reference field + actual native residual DeepONet/FNO3d.
New test geometries are locked; opened first-cycle test fields are excluded.
Select reference interpolation and correction blend on validation geometries only.
FNO maps only the residual back to mesh, preserving point-template detail.
"""
import argparse,copy,json,time
from pathlib import Path
import numpy as np,torch
from scipy.spatial import cKDTree
from torch import nn
from pinneapple_neural.architectures.neural_operators.deeponet import DeepONet
from pinneapple_neural.architectures.neural_operators.fno import FNO3d
from families import FAMILY_BOUNDS,FAMILY_NAMES
from train_operators import metric,tensor,fit_stats,standard,grid_input
# train_operators initializes one thread.

def read(row):
 with np.load(row['prepared']) as f:d={k:f[k] for k in f.files}
 report=json.load(open(Path(row['path'])/'report.json'));d['params']=np.array([report['params'][n] for n in FAMILY_NAMES[row['family']]],float);return row,d

def coord(d,mode,grid=False):
 if grid:
  g=d['grid_inputs'];q=g[2:5].reshape(3,-1).T
  if mode=='canonical':return q
  # same features/units as point query: nearest actual boundary, clamp/load distance, load lever arm
  extra=g[[1,5,6,7]].reshape(4,-1).T;return np.c_[q,.65*extra]
 x=d['point_features'];return x[:,:3] if mode=='canonical' else np.c_[x[:,:3],.65*x[:,[9,10,11,12]]]

def references(train,query,k):
 row,d=query;family=row['family'];B=FAMILY_BOUNDS[family];dist=[]
 for r,a in train:
  if r['family']!=family or r['id']==row['id']:continue
  v=(a['params']-d['params'])/(B[:,1]-B[:,0]);v[7]=0;dist.append((float(np.linalg.norm(v)),r,a))
 if not dist:raise ValueError('unknown family; refuse template extrapolation')
 return sorted(dist,key=lambda x:x[0])[:k]

def template(train,query,k,mode,grid=False):
 row,d=query;ref=references(train,query,k);q=coord(d,mode,grid);sel=np.flatnonzero(d['grid_mask'].ravel()>0) if grid else np.arange(len(q));v=np.zeros(len(sel),float);geomw=np.array([1/(dist+.12)**2 for dist,_,_ in ref]);geomw/=geomw.sum()
 for w,(_,rr,a) in zip(geomw,ref):
  tree=cKDTree(coord(a,mode));dist,ix=tree.query(q[sel],k=4);ww=1/np.maximum(dist,1e-6);ww/=ww.sum(1,keepdims=True);v+=w*np.sum((a['stress_mpa'][ix]/a['scale_mpa'])*ww,axis=1)
 out=np.zeros(len(q));out[sel]=v;return out*d['scale_mpa']

def select_template(train,val):
 trials=[]
 for mode in ('canonical','bc_aware'):
  for k in (1,3):
   scores=[]
   for entry in val:
    d=entry[1];p=template(train,entry,k,mode);scores.append(metric(d['stress_mpa'],p)['relative_l2'])
   trials.append({'k':k,'mode':mode,'validation_relative_l2':float(np.mean(scores))});print('template',trials[-1],flush=True)
 return min(trials,key=lambda x:x['validation_relative_l2']),trials

def cache_template(train,entries,choice):
 for row,d in entries:
  p=template(train,(row,d),choice['k'],choice['mode']);g=template(train,(row,d),choice['k'],choice['mode'],grid=True).reshape(d['grid_target'].shape);d['base_mpa']=p.astype(np.float32);d['base_log']=np.log1p(p/d['scale_mpa']).astype(np.float32);d['base_grid_log']=np.log1p(g/d['scale_mpa']).astype(np.float32)

def model_for(name,d):
 if name=='deeponet':return DeepONet(len(d['branch']),d['point_features'].shape[1]+1,1,hidden=64,modes=32,depth=2)
 return FNO3d(d['grid_inputs'].shape[0]+1,1,width=10,modes1=5,modes2=5,modes3=5,layers=3,use_grid=False,padding=2,projection_hidden=16)

def point_input(d,s):return tensor(np.c_[standard(d['point_features'],s['point']),d['base_log']/5.])
def fno_input(d,s):return torch.cat([grid_input(d,s),tensor(d['base_grid_log']/5.)],0)

def correction(model,name,d,s):
 if name=='deeponet':return model(tensor(standard(d['branch'],s['branch']))[None],point_input(d,s)[None]).y[0,:,0].detach().numpy(),None
 g=model(fno_input(d,s)[None]).y[0,0].detach().numpy();g=np.where(d['grid_mask'][0]>0,g,np.nan);delta=(g.ravel()[d['grid_to_mesh_idx']]*d['grid_to_mesh_w']).sum(1);assert np.isfinite(delta).all();return delta,g

def predict(d,delta,alpha,s):return np.maximum(0,np.expm1(np.clip(d['base_log']+alpha*delta,0,s['max_log'])))*d['scale_mpa']

def val_scores(model,name,val,s):
 model.eval();deltas=[]
 with torch.no_grad():
  for row,d in val:deltas.append(correction(model,name,d,s)[0])
 return {alpha:float(np.mean([metric(d['stress_mpa'],predict(d,z,alpha,s))['relative_l2'] for (r,d),z in zip(val,deltas)])) for alpha in (0.,.25,.5,.75,1.)}

def loss(delta,base,y,maxlog,mask=None):
 if mask is not None:delta=delta[mask];base=base[mask];y=y[mask]
 log=nn.functional.smooth_l1_loss(base+delta,y,beta=.25);a=torch.expm1(torch.clamp(base+delta,0,maxlog));b=torch.expm1(torch.clamp(y,0,maxlog));rel=((a-b)**2).mean()/(b.square().mean()+1e-6);return log+.5*rel+.005*delta.square().mean()

def fit(name,train,val,epochs):
 rng=np.random.default_rng(821);torch.manual_seed(198);s=fit_stats(train);model=model_for(name,train[0][1]);opt=torch.optim.AdamW(model.parameters(),lr=.0008 if name=='deeponet' else .0012,weight_decay=1e-5);best=np.inf;best_alpha=0.;best_state=None;best_raw=np.inf;best_raw_state=None;history=[];t=time.monotonic()
 # Small initial output, starting near template; still trains all layers.
 if name=='deeponet':
  with torch.no_grad():model.branch[-1].weight.mul_(.1);model.branch[-1].bias.zero_()
 else:
  with torch.no_grad():model.out_proj[-1].weight.mul_(.1);model.out_proj[-1].bias.zero_()
 for epoch in range(1,epochs+1):
  model.train();order=rng.permutation(len(train));losses=[];bs=3 if name=='deeponet' else 2
  for i in range(0,len(order),bs):
   batch=[train[k][1] for k in order[i:i+bs]];opt.zero_grad()
   if name=='fno':
    x=torch.stack([fno_input(d,s) for d in batch]);b=torch.stack([tensor(d['base_grid_log']) for d in batch]);y=torch.stack([tensor(d['grid_target']) for d in batch]);mask=torch.stack([tensor(d['grid_mask'])>0 for d in batch]);z=model(x).y;ls=loss(z,b,y,s['max_log'],mask)
   else:
    X=[];B=[];Y=[];Br=[]
    for d in batch:
     n=len(d['stress_mpa']);idx=np.r_[rng.choice(n,min(896,n),replace=False),np.argsort(d['stress_mpa'])[-128:]];X.append(np.c_[standard(d['point_features'][idx],s['point']),d['base_log'][idx]/5.]);B.append(d['base_log'][idx]);Y.append(d['normalized_target'][idx]);Br.append(standard(d['branch'],s['branch']))
    z=model(tensor(np.stack(Br)),tensor(np.stack(X))).y[:,:,0];ls=loss(z,tensor(np.stack(B)),tensor(np.stack(Y)),s['max_log'])
   ls.backward();nn.utils.clip_grad_norm_(model.parameters(),3.);opt.step();losses.append(float(ls.detach()))
  if epoch==1 or epoch%5==0 or epoch==epochs:
   scores=val_scores(model,name,val,s);alpha=min(scores,key=scores.get);history.append({'epoch':epoch,'train_loss':float(np.mean(losses)),'validation_by_blend':scores});print('residual',name,epoch,scores,flush=True)
   if scores[1.]<best_raw:best_raw=scores[1.];best_raw_state=copy.deepcopy(model.state_dict())
   if scores[alpha]<best-1e-9:best=scores[alpha];best_alpha=alpha;best_state=copy.deepcopy(model.state_dict())
 if best_alpha==0.:best_state=best_raw_state # selected baseline; report separately trained raw correction.
 model.load_state_dict(best_state);rec={'best_validation_relative_l2':best,'selected_blend_alpha':best_alpha,'best_raw_validation_relative_l2':best_raw,'history':history,'seconds':time.monotonic()-t,'parameter_count':sum(x.numel() for x in model.parameters())};
 weights=Path('models')/('cycle2_residual_'+name+'.pt');torch.save({'state_dict':best_state,'raw_best_state_dict':best_raw_state,'stats':s,'alpha':best_alpha,'train_ids':[r['id'] for r,_ in train],'validation_ids':[r['id'] for r,_ in val],'architecture':name},weights);rec['weights']=str(weights);return model,s,rec,best_raw_state

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--deep-epochs',type=int,default=30);ap.add_argument('--fno-epochs',type=int,default=22);a=ap.parse_args();rows=json.load(open('cycle2_prepared_manifest.json'))['entries'];train=[read(r) for r in rows if r['status']=='SUCCESS' and r['split']=='train'];val=[read(r) for r in rows if r['status']=='SUCCESS' and r['split']=='validation'];test_rows=[r for r in rows if r['status']=='SUCCESS' and r['split']=='test'];assert len(test_rows)>=4 and len(val)>=6
 choice,trial=select_template(train,val);print('SELECTED TEMPLATE',choice,flush=True);cache_template(train,train+val,choice);r={'scope':'six new locked test geometries; all opened cycle1 tests entirely excluded from training and validation; residual correctors trained actual native operators','counts':{'train':len(train),'validation':len(val),'test':len(test_rows)},'template_selection':trial,'selected_template':choice,'models':{}}
 # Fit model selections before even loading fresh test reference values.
 fitted={}
 for name,epochs in [('deeponet',a.deep_epochs),('fno',a.fno_epochs)]:
  model,s,rec,raw=fit(name,train,val,epochs);fitted[name]=(model,s,rec,raw);r['models'][name]=rec;Path('cycle2_training_checkpoint.json').write_text(json.dumps(r,indent=2))
 # Evaluate final selections once, on locked fresh test; no tuning after these results.
 test=[read(x) for x in test_rows];cache_template(train,test,choice);r['test_baseline']=[{'id':row['id'],'family':row['family'],**metric(d['stress_mpa'],d['base_mpa'])} for row,d in test];Path('cycle2_predictions').mkdir(exist_ok=True)
 for name,(model,s,rec,raw) in fitted.items():
  model.eval();alpha=rec['selected_blend_alpha'];scores=[]
  with torch.no_grad():
   for row,d in val:
    z,_=correction(model,name,d,s);scores.append(metric(d['stress_mpa'],predict(d,z,alpha,s))['max_abs_error_mpa'])
  k=int(np.ceil((len(scores)+1)*.8-1e-10));q=float(np.sort(scores)[k-1]) if k<=len(scores) else None;rec['geometry_conformal_80_halfwidth_mpa']=q;rec['test']=[]
  with torch.no_grad():
   for row,d in test:
    z,g=correction(model,name,d,s);pred=predict(d,z,alpha,s);m=metric(d['stress_mpa'],pred);rec['test'].append({'id':row['id'],'family':row['family'],**m,'all_nodes_covered':bool(m['max_abs_error_mpa']<=q) if q is not None else None,'raw_alpha1':metric(d['stress_mpa'],predict(d,z,1.,s))});np.savez_compressed(Path('cycle2_predictions')/(name+'_'+row['id']+'.npz'),predicted_mpa=pred,template_mpa=d['base_mpa'],raw_corrected_mpa=predict(d,z,1.,s),grid_residual=g if g is not None else np.array([]))
  rec['mean_relative_l2']=float(np.mean([x['relative_l2'] for x in rec['test']]));rec['mean_mae_mpa']=float(np.mean([x['mae_mpa'] for x in rec['test']]));rec['mean_peak_relative_error']=float(np.mean([x['peak_relative_error'] for x in rec['test']]));rec['mean_p99_relative_error']=float(np.mean([x['p99_relative_error'] for x in rec['test']]));rec['raw_alpha1_mean_relative_l2']=float(np.mean([x['raw_alpha1']['relative_l2'] for x in rec['test']]));print('CYCLE2 FINISHED',name,alpha,rec['mean_relative_l2'],rec['raw_alpha1_mean_relative_l2'],flush=True)
 r['baseline_mean_relative_l2']=float(np.mean([x['relative_l2'] for x in r['test_baseline']]));r['baseline_mean_mae_mpa']=float(np.mean([x['mae_mpa'] for x in r['test_baseline']]));Path('cycle2_report.json').write_text(json.dumps(r,indent=2))
if __name__=='__main__':main()
