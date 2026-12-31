"""Exact frozen civil fixture feature and operator inference kernels; no CAD/FEM execution or training."""
import numpy as np
from scipy.spatial import cKDTree
import torch
from torch import nn
from pinneapple_neural.architectures.neural_operators.deeponet import DeepONet
from pinneapple_neural.architectures.neural_operators.fno import FNO3d
BOUNDS=np.array([[120,150],[90,115],[8,12],[10,16],[52,72],[22,34],[40,49],[1800,4500],[0.,.22]],float)

NAMES=['length_mm','width_mm','base_t_mm','web_t_mm','height_mm','boss_width_mm','boss_od_mm','force_N','lateral_ratio']

FAMILY_BOUNDS={
 'mount':BOUNDS,
 'angle':np.array([[105,145],[90,115],[95,135],[8,13],[8,13],[5,9],[.55,.70],[1500,4200],[.02,.20]]),
 'flange':np.array([[115,150],[9,14],[45,75],[52,70],[22,30],[5,9],[8,12],[1800,4500],[.05,.25]])}

FAMILY_NAMES={
 'mount':NAMES,
 'angle':['length_mm','width_mm','height_mm','wall_t_mm','shelf_t_mm','rib_t_mm','shelf_height_ratio','force_N','lateral_ratio'],
 'flange':['base_od_mm','base_t_mm','neck_h_mm','neck_od_mm','bore_mm','rib_t_mm','top_t_mm','force_N','lateral_ratio']}

def geometry_features(points,nodes,triangles,fixed,loaded,r):
 lo=nodes.min(0);hi=nodes.max(0);dims=hi-lo;L=max(dims);q=(points-lo)/dims;center=(lo+hi)/2
 surface=np.unique(triangles);st=cKDTree(nodes[surface]);ft=cKDTree(nodes[fixed]);lt=cKDTree(nodes[loaded]);dS=st.query(points)[0]/L;df=ft.query(points)[0]/L;dl=lt.query(points)[0]/L
 fcent=nodes[fixed].mean(0);lcent=nodes[loaded].mean(0);F=np.array(r['force_N'],float);norm=np.linalg.norm(F);direction=F/norm;scale=norm/L**2
 # Relative coordinates to actual BC locations and cross-product load lever arm.
 relf=(points-fcent)/L;rell=(points-lcent)/L;lever=np.linalg.norm(np.cross(rell,direction),axis=1)
 # Geometry descriptor from measured bounding box and actual volume, NOT stress output.
 global_features=np.r_[dims/L,L/150.,r['cad_volume_mm3']/L**3,(lcent-fcent)/L,direction,1.0,0.33]
 flags=np.column_stack([dS<1e-7,df<1e-7,dl<1e-7]).astype(float)
 local=np.column_stack([q,relf,rell,dS,df,dl,lever,flags]);return local.astype(np.float32),global_features.astype(np.float32),float(scale)

def contain_grid(nodes,elements,N):
 lo=nodes.min(0);hi=nodes.max(0);dims=hi-lo;L=max(dims)
 # sample cell centers of the actual normalized bounding box, with no fictitious exterior stress.
 axis=(np.arange(N)+.5)/N;u=np.stack(np.meshgrid(axis,axis,axis,indexing='ij'),axis=-1).reshape(-1,3);points=lo+u*dims
 T=nodes[elements[:,:4]];A=T[:,0];J=(T[:,1:]-A[:,None]).transpose(0,2,1);inv=np.linalg.inv(J);tree=cKDTree(T.mean(1));chosen=np.full(len(points),-1,int);lam=np.zeros((len(points),4))
 for k in (24,96):
  ids=np.flatnonzero(chosen<0)
  for i in range(0,len(ids),256):
   m=ids[i:i+256];_,cand=tree.query(points[m],k=min(k,len(T)));d=points[m,None,:]-A[cand];z=np.einsum('mkij,mkj->mki',inv[cand],d);b=np.concatenate([1-z.sum(2,keepdims=True),z],axis=2);valid=np.all(b>=-1e-8,axis=2)&np.all(b<=1+1e-8,axis=2);found=valid.any(1);j=valid.argmax(1);chosen[m[found]]=cand[np.arange(len(m)),j][found];lam[m[found]]=b[np.arange(len(m)),j][found]
 return points,u,chosen,lam

def prepare_inference(mesh,report,N=32):
 nodes=mesh['nodes'];elements=mesh['elements'];tri=mesh['triangles'];fixed=mesh['fixed'];loaded=mesh['loaded'];point,glob,scale=geometry_features(nodes,nodes,tri,fixed,loaded,report)
 gp,gu,chosen,lam=contain_grid(nodes,elements,N);valid=chosen>=0;mask=valid.reshape(N,N,N);assert valid.sum()>64
 gfeat,_,_=geometry_features(gp,nodes,tri,fixed,loaded,report);sdf=np.where(valid,gfeat[:,9],-gfeat[:,9]);gf=np.column_stack([valid.astype(float),sdf,gfeat[:,0:3],gfeat[:,10:12],gfeat[:,12],np.broadcast_to(glob,(len(gp),len(glob)))]).astype(np.float32)
 tree=cKDTree(gp[valid]);dist,nix=tree.query(nodes,k=4);w=1/np.maximum(dist,1e-8);w/=w.sum(1,keepdims=True);grid_index=np.flatnonzero(valid)[nix]
 ratio=N//8;coarse=gf.reshape(8,ratio,8,ratio,8,ratio,-1).mean((1,3,5));branch=np.r_[coarse[:,:,:,[0,1,5,6]].ravel(),glob].astype(np.float32)
 return {'point_features':point,'branch':branch,'global_features':glob,'grid_inputs':gf.reshape(N,N,N,-1).transpose(3,0,1,2),'grid_mask':mask[None].astype(np.float32),'grid_to_mesh_idx':grid_index.astype(np.int32),'grid_to_mesh_w':w.astype(np.float32),'scale_mpa':np.float32(scale),'grid_target':np.zeros((1,N,N,N),np.float32)}

def guard(family,params,train,limits):
 if family not in FAMILY_BOUNDS:raise ValueError('unknown topology; require new CAD/FEM data')
 B=FAMILY_BOUNDS[family];p=np.array(params)
 if not np.isfinite(p).all() or np.any(p<B[:,0]) or np.any(p>B[:,1]):raise ValueError('outside family parameter envelope')
 dist=references(train,({'family':family,'id':'new'},{'params':p}),1)[0][0]
 if dist>limits[family]:raise ValueError('outside observed validation reference distance; run FEM')
 return dist

class PointMLP(nn.Module):
 def __init__(self,d):
  super().__init__();self.net=nn.Sequential(nn.Linear(d,96),nn.GELU(),nn.Linear(96,96),nn.GELU(),nn.Linear(96,64),nn.GELU(),nn.Linear(64,1))
 def forward(self,x):return self.net(x)

def metric(y,p):
 e=p-y;q=np.quantile(y,.99);v=np.quantile(p,.99);return {'mae_mpa':float(np.abs(e).mean()),'rmse_mpa':float(np.sqrt(np.mean(e**2))),'relative_l2':float(np.linalg.norm(e)/max(np.linalg.norm(y),1e-10)),'p99_true_mpa':float(q),'p99_pred_mpa':float(v),'p99_relative_error':float(abs(q-v)/max(q,1e-10)),'peak_true_mpa':float(y.max()),'peak_pred_mpa':float(p.max()),'peak_relative_error':float(abs(y.max()-p.max())/max(y.max(),1e-10)),'max_abs_error_mpa':float(np.max(np.abs(e))),'hotspot_top5pct_mae_mpa':float(np.abs(e)[y>=np.quantile(y,.95)].mean())}

def tensor(x):return torch.as_tensor(x,dtype=torch.float32)

def standard(x,stat):return (x-stat[0])/stat[1]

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

def design_vector(r):return np.array([r['params'][k] for k in NAMES],float)

def features(nodes,r):
    p=design_vector(r);L,W,tb,tw,H,bw,OD,F,lr=p
    q=nodes/np.array([L,W,H+OD/2]);m=r['geometry_meta'];bearing=np.hypot(nodes[:,0]-m['lug_x'],nodes[:,2]-m['lug_z']);mount=np.min(np.stack([np.hypot(nodes[:,0]-x,nodes[:,1]-y) for x,y in m['mount_xy']],axis=1),axis=1)
    desc=(p-BOUNDS[:,0])/(BOUNDS[:,1]-BOUNDS[:,0]);desc=np.delete(desc,7) # force magnitude is handled analytically below
    # Canonical coordinates plus precisely defined distances to load/support geometry.
    geo=np.column_stack([q,(bearing-m['lug_r'])/H,(mount-m['mount_r'])/W,nodes[:,2]/tb,nodes[:,1]/bw,(nodes[:,0]-m['lug_x'])/L,(nodes[:,2]-m['lug_z'])/H])
    return np.column_stack([geo,np.broadcast_to(desc,(len(nodes),len(desc)))])

def physical_scale(r):return r['params']['force_N']/3000.

def raw_fno_predict(model,d,s):
    g=model(grid_input(d,s)[None]).y[0,0].detach().numpy()
    raw=decode(g,s,d['scale_mpa']);mask=d['grid_mask'][0]>0
    raw=np.where(mask,raw,np.nan);native=(raw.ravel()[d['grid_to_mesh_idx']]*d['grid_to_mesh_w']).sum(1)
    if not np.isfinite(native).all():raise ValueError('nonfinite solid field')
    return native,raw
