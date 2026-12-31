"""Real native PINNeAPPle DeepONet and FNO3d training, geometry-disjoint splits.
The point baseline is a fresh universal geometry/BC-conditioned MLP (the previous
single-family checkpoint cannot represent unseen topology). All targets are actual
nodal-averaged P2 FEM stress; FNO solid-mask loss only, grid->mesh interpolation.
Full and leave-flange-family-out models are independently fit. No old opened test.
"""
import argparse,time,json,copy
from pathlib import Path
import numpy as np, torch
from torch import nn
from pinneapple_neural.architectures.neural_operators.deeponet import DeepONet
from pinneapple_neural.architectures.neural_operators.fno import FNO3d
from scipy.spatial import cKDTree

torch.set_num_threads(1);torch.set_num_interop_threads(1)
class PointMLP(nn.Module):
 def __init__(self,d):
  super().__init__();self.net=nn.Sequential(nn.Linear(d,96),nn.GELU(),nn.Linear(96,96),nn.GELU(),nn.Linear(96,64),nn.GELU(),nn.Linear(64,1))
 def forward(self,x):return self.net(x)
def metric(y,p):
 e=p-y;q=np.quantile(y,.99);v=np.quantile(p,.99);return {'mae_mpa':float(np.abs(e).mean()),'rmse_mpa':float(np.sqrt(np.mean(e**2))),'relative_l2':float(np.linalg.norm(e)/max(np.linalg.norm(y),1e-10)),'p99_true_mpa':float(q),'p99_pred_mpa':float(v),'p99_relative_error':float(abs(q-v)/max(q,1e-10)),'peak_true_mpa':float(y.max()),'peak_pred_mpa':float(p.max()),'peak_relative_error':float(abs(y.max()-p.max())/max(y.max(),1e-10)),'max_abs_error_mpa':float(np.max(np.abs(e))),'hotspot_top5pct_mae_mpa':float(np.abs(e)[y>=np.quantile(y,.95)].mean())}

def read(row):
 with np.load(row['prepared']) as d:return {k:d[k] for k in d.files}

def fit_stats(train):
 # Every preprocessing statistic fitted only on the current training geometries (including OOD split).
 point=np.concatenate([d['point_features'][::7] for _,d in train]);g=np.stack([d['global_features'] for _,d in train]);br=np.stack([d['branch'] for _,d in train]);grid=np.concatenate([d['grid_inputs'].reshape(d['grid_inputs'].shape[0],-1)[:,::23].T for _,d in train]);y=np.concatenate([d['normalized_target'][::7] for _,d in train]);
 def stat(x):return (x.mean(0),np.maximum(x.std(0),.025))
 return {'point':stat(point),'global':stat(g),'branch':stat(br),'grid':stat(grid),'target_mean':float(y.mean()),'target_std':max(float(y.std()),.1),'max_log':float(np.max(y)+.6)}

def tensor(x):return torch.as_tensor(x,dtype=torch.float32)
def standard(x,stat):return (x-stat[0])/stat[1]
def norm_y(d,s):return (d['normalized_target']-s['target_mean'])/s['target_std']
def decode(t,s,scale):return np.maximum(0,np.expm1(np.clip(t*s['target_std']+s['target_mean'],0,s['max_log'])))*scale

def build_model(name,d):
 if name=='mlp':return PointMLP(d['point_features'].shape[1]+len(d['global_features']))
 if name=='deeponet':return DeepONet(len(d['branch']),d['point_features'].shape[1],1,hidden=64,modes=32,depth=3)
 if name=='fno':return FNO3d(d['grid_inputs'].shape[0],1,width=10,modes1=5,modes2=5,modes3=5,layers=3,use_grid=False,padding=2,projection_hidden=20)
 raise ValueError(name)

def point_predict(model,name,d,s):
 x=tensor(standard(d['point_features'],s['point']))
 if name=='mlp':g=tensor(standard(d['global_features'],s['global']));p=model(torch.cat([x,g.expand(len(x),-1)],1)).squeeze(-1)
 else:p=model(tensor(standard(d['branch'],s['branch']))[None],x[None]).y[0,:,0]
 return decode(p.detach().numpy(),s,d['scale_mpa'])

def grid_input(d,s):
 x=d['grid_inputs'].copy();x=(x-s['grid'][0][:,None,None,None])/s['grid'][1][:,None,None,None];x[0]=d['grid_mask'][0];return tensor(x)

def fno_predict(model,d,s):
 p=model(grid_input(d,s)[None]).y[0,0].detach().numpy();raw=decode(p,s,d['scale_mpa']);mask=d['grid_mask'][0]>0
 # Mask void; NaNs explicitly disallow interpretation outside solid.
 raw=np.where(mask,raw,np.nan);native=(raw.ravel()[d['grid_to_mesh_idx']]*d['grid_to_mesh_w']).sum(1);assert np.isfinite(native).all()
 return native,raw

def score(model,name,entries,s):
 model.eval();result=[]
 with torch.no_grad():
  for row,d in entries:
   if name=='fno':p,g=fno_predict(model,d,s);m=metric(d['stress_mpa'],p);mask=d['grid_mask'][0]>0;m['masked_grid_relative_l2']=float(np.linalg.norm(g[mask]-d['grid_truth_mpa'][mask])/max(np.linalg.norm(d['grid_truth_mpa'][mask]),1e-10));m['oracle_grid_mapping_relative_l2']=float(d['oracle_mapping_l2']);m['voxel_volume_relative_error']=float(d['voxel_volume_relative_error'])
   else:p=point_predict(model,name,d,s);m=metric(d['stress_mpa'],p)
   result.append((row,m,p,g if name=='fno' else None))
 return result

def hybrid(pred,y,s,mask=None):
 # Log-space stabilizer plus scale-free linear stress loss; a validation-selected checkpoint.
 if mask is not None:pred=pred[mask];y=y[mask]
 logloss=nn.functional.smooth_l1_loss(pred,y,beta=.45)
 a=torch.expm1(torch.clamp(pred*s['target_std']+s['target_mean'],0,s['max_log']));b=torch.expm1(torch.clamp(y*s['target_std']+s['target_mean'],0,s['max_log']));rel=((a-b)**2).mean()/(b.square().mean()+1e-6)
 return logloss+.30*rel

def train_one(name,train,val,tag,epochs):
 torch.manual_seed(712);rng=np.random.default_rng(195);s=fit_stats(train);model=build_model(name,train[0][1]);opt=torch.optim.AdamW(model.parameters(),lr=1e-3 if name!='fno' else 1.6e-3,weight_decay=1e-5);history=[];best=None;best_val=np.inf;t=time.monotonic()
 for epoch in range(1,epochs+1):
  model.train();order=rng.permutation(len(train));losses=[]
  for i in range(0,len(order),3 if name!='fno' else 2):
   ids=order[i:i+(3 if name!='fno' else 2)];batch=[train[j][1] for j in ids];opt.zero_grad()
   if name=='fno':
    x=torch.stack([grid_input(d,s) for d in batch]);y=torch.stack([tensor((d['grid_target']-s['target_mean'])/s['target_std']) for d in batch]);mask=torch.stack([tensor(d['grid_mask'])>0 for d in batch]);pred=model(x).y;loss=hybrid(pred,y,s,mask)
   else:
    # Uniform nodes + a fixed 12.5% high-stress sample per geometry (training only).
    X=[];Y=[];B=[];G=[]
    for d in batch:
     n=len(d['stress_mpa']);idx=np.r_[rng.choice(n,min(896,n),replace=False),np.argsort(d['stress_mpa'])[-128:]];X.append(standard(d['point_features'][idx],s['point']));Y.append(norm_y(d,s)[idx]);B.append(standard(d['branch'],s['branch']));G.append(standard(d['global_features'],s['global']))
    x=tensor(np.stack(X));y=tensor(np.stack(Y));
    if name=='deeponet':pred=model(tensor(np.stack(B)),x).y.squeeze(-1)
    else:g=tensor(np.stack(G))[:,None,:].expand(-1,x.shape[1],-1);pred=model(torch.cat([x,g],-1)).squeeze(-1)
    loss=hybrid(pred,y,s)
   loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step();losses.append(float(loss.detach()))
  if epoch==1 or epoch%5==0 or epoch==epochs:
   rr=score(model,name,val,s);vl=float(np.mean([m['relative_l2'] for _,m,_,_ in rr]));history.append({'epoch':epoch,'train_loss':float(np.mean(losses)),'validation_geometry_relative_l2':vl});print(tag,name,epoch,history[-1],flush=True)
   if vl<best_val:best_val=vl;best=copy.deepcopy(model.state_dict())
 model.load_state_dict(best);out=Path('models')/(tag+'_'+name+'.pt');out.parent.mkdir(exist_ok=True);torch.save({'state_dict':model.state_dict(),'architecture':name,'stats':s,'tag':tag,'branch_dim':len(train[0][1]['branch']),'point_dim':train[0][1]['point_features'].shape[1],'grid_channels':train[0][1]['grid_inputs'].shape[0],'history':history,'train_ids':[r['id'] for r,_ in train],'validation_ids':[r['id'] for r,_ in val]},out);return model,s,{'history':history,'best_validation_relative_l2':best_val,'seconds':time.monotonic()-t,'parameter_count':sum(x.numel() for x in model.parameters()),'weights':str(out)}

def nearest(train,entry):
 row,d=entry;z=d['global_features'];# No topology family one-hot; nearest geometry descriptor from train only.
 dist,rr,src=min(((float(np.linalg.norm(a['global_features']-z)),r,a) for r,a in train),key=lambda x:x[0]);tree=cKDTree(src['point_features'][:,:3]);ds,ix=tree.query(d['point_features'][:,:3],k=4);w=1/np.maximum(ds,1e-6);w/=w.sum(1,keepdims=True);return (src['stress_mpa'][ix]*w).sum(1)*d['scale_mpa']/src['scale_mpa']

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--epochs',type=int,default=35);ap.add_argument('--fno-epochs',type=int,default=25);ap.add_argument('--ood-epochs',type=int,default=18);args=ap.parse_args();rows=json.load(open('prepared_manifest.json'))['entries'];all=[(r,read(r)) for r in rows if r['status']=='SUCCESS'];train=[a for a in all if a[0]['split']=='train'];val=[a for a in all if a[0]['split']=='validation'];test=[a for a in all if a[0]['split']=='test'];assert len(train)>=25 and len(val)>=5 and len(test)>=6
 result={'scope':'new geometry-heldout actual FEM stress field; previously opened mount holdouts excluded; independent leave-flange-family-out model','full':{},'ood_family_flange':{},'counts':{'train':len(train),'validation':len(val),'test':len(test)},'test_ids':[r['id'] for r,_ in test]};Path('predictions').mkdir(exist_ok=True)
 for tag,tr,va,te,names in [('full',train,val,test,['mlp','deeponet','fno']),('ood_family_flange',[a for a in train if a[0]['family']!='flange'],[a for a in val if a[0]['family']!='flange'],[a for a in test if a[0]['family']=='flange'],['deeponet','fno'])]:
  group=result[tag];group['train_ids']=[r['id'] for r,_ in tr];group['validation_ids']=[r['id'] for r,_ in va];group['test_ids']=[r['id'] for r,_ in te]
  group['nearest_baseline']=[{'id':r['id'],'family':r['family'],**metric(d['stress_mpa'],nearest(tr,(r,d)))} for r,d in te]
  # Train all models and select checkpoints solely on validation. Test metrics are accumulated after training each fixed configuration, never used for tuning.
  for name in names:
   epochs=args.ood_epochs if tag!='full' else args.fno_epochs if name=='fno' else args.epochs;model,s,rec=train_one(name,tr,va,tag,epochs);
   validation=score(model,name,va,s);testrec=score(model,name,te,s);vs=[m['max_abs_error_mpa'] for _,m,_,_ in validation];k=int(np.ceil((len(vs)+1)*.8-1e-10));half=float(np.sort(vs)[k-1]) if k<=len(vs) else None
   rec['validation_max_error_scores_mpa']=vs;rec['nominal_geometry_conformal_80_halfwidth_mpa']=half if tag=='full' else None;rec['test']=[]
   for row,m,p,g in testrec:
    y=next(d['stress_mpa'] for rr,d in te if rr['id']==row['id']);m['all_nodes_covered_by_nominal_band']=bool(np.max(np.abs(y-p))<=half) if half is not None and tag=='full' else None;entry={'id':row['id'],'family':row['family'],**m};rec['test'].append(entry);np.savez_compressed(Path('predictions')/(tag+'_'+name+'_'+row['id']+'.npz'),predicted_mpa=p,grid_prediction_mpa=g if g is not None else np.array([]))
   rec['mean_test_relative_l2']=float(np.mean([m['relative_l2'] for m in rec['test']]));rec['mean_test_mae_mpa']=float(np.mean([m['mae_mpa'] for m in rec['test']]));rec['mean_test_p99_relative_error']=float(np.mean([m['p99_relative_error'] for m in rec['test']]));rec['mean_test_peak_relative_error']=float(np.mean([m['peak_relative_error'] for m in rec['test']]));group[name]=rec;Path('operators_report.json').write_text(json.dumps(result,indent=2));print('FINISHED',tag,name,rec['mean_test_relative_l2'],rec['mean_test_mae_mpa'],flush=True)
 Path('operators_report.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
