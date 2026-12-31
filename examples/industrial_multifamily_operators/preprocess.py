"""Topology-independent real tetra field preprocessing for point and masked-grid operators.
No stress targets used in input features. Grid mask is containment in linearized
corner tetrahedra (not a bounding box or convex hull); only masked cells used.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import distance_transform_edt
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
GRID=32;BRANCH_GRID=8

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

def prepare(row,N=GRID):
 root=Path(row['path']);r=json.loads((root/'report.json').read_text());d=np.load(root/'fields.npz');nodes=d['nodes'];elements=d['elements'];tri=d['triangles'];fixed=d['fixed'];loaded=d['loaded'];stress=d['von_mises'];assert np.isfinite(stress).all() and fixed.any() and loaded.any()
 point,glob,scale=geometry_features(nodes,nodes,tri,fixed,loaded,r)
 gp,gu,chosen,lam=contain_grid(nodes,elements,N);valid=chosen>=0;mask=valid.reshape(N,N,N);assert valid.sum()>64
 gfeat,_,_=geometry_features(gp,nodes,tri,fixed,loaded,r);# signed distance approximation via surface-node nearest distance
 sdf=np.where(valid,gfeat[:,9],-gfeat[:,9]);# local channels coordinates/BC distances & mask; global geometry broadcast
 # Distance channels are valid in both void and solid; stress target exists only in solid.
 gf=np.column_stack([valid.astype(float),sdf,gfeat[:,0:3],gfeat[:,10:12],gfeat[:,12],np.broadcast_to(glob,(len(gp),len(glob)))]).astype(np.float32)
 true=np.full(len(gp),np.nan,np.float32);ix=np.flatnonzero(valid);true[ix]=np.einsum('ij,ij->i',stress[elements[chosen[ix],:4]],lam[ix])
 # Map from valid grid only, weighted nearest neighbors, preserving no prediction in void.
 qn=(nodes-nodes.min(0))/(nodes.max(0)-nodes.min(0));# actual physical coordinates for nearest mapping
 tree=cKDTree(gp[valid]);dist,nix=tree.query(nodes,k=4);w=1/np.maximum(dist,1e-8);w/=w.sum(1,keepdims=True);grid_index=ix[nix];oracle=np.sum(true[grid_index]*w,axis=1)
 # Low-resolution geometry occupancy and boundary-distance encodings are actual sensor values.
 arr=gf.reshape(N,N,N,-1);ratio=N//BRANCH_GRID;coarse=arr.reshape(BRANCH_GRID,ratio,BRANCH_GRID,ratio,BRANCH_GRID,ratio,-1).mean((1,3,5));branch=np.r_[coarse[:,:,:,[0,1,5,6]].ravel(),glob].astype(np.float32)
 # FNO target as normalized log stress; missing outside-solid never enters loss or metrics.
 y=np.zeros(len(gp),np.float32);y[valid]=np.log1p(true[valid]/scale)
 voxel_volume=float(mask.sum()*np.prod((nodes.max(0)-nodes.min(0))/N));err=np.linalg.norm(oracle-stress)/max(np.linalg.norm(stress),1e-12)
 data={'point_features':point,'branch':branch,'global_features':glob,'normalized_target':np.log1p(stress/scale).astype(np.float32),'stress_mpa':stress.astype(np.float32),'grid_inputs':gf.reshape(N,N,N,-1).transpose(3,0,1,2),'grid_target':y.reshape(1,N,N,N),'grid_mask':mask[None].astype(np.float32),'grid_truth_mpa':true.reshape(N,N,N),'grid_to_mesh_idx':grid_index.astype(np.int32),'grid_to_mesh_w':w.astype(np.float32),'scale_mpa':np.float32(scale),'oracle_mapping_l2':np.float32(err),'voxel_volume_relative_error':np.float32(abs(voxel_volume-r['cad_volume_mm3'])/r['cad_volume_mm3'])}
 return data

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--grid',type=int,default=GRID);args=ap.parse_args();assert args.grid%BRANCH_GRID==0;manifest=json.load(open('manifest.json'))['entries'];Path('prepared').mkdir(exist_ok=True);rows=[]
 for row in manifest:
  if row['status']!='SUCCESS':continue
  t=time.monotonic();name=row['id'];out=Path('prepared')/(name+'.npz');
  try:
   d=prepare(row,args.grid);np.savez_compressed(out,**d);r={'id':name,'family':row['family'],'split':row['split'],'path':row['path'],'prepared':str(out),'status':'SUCCESS','nodes':len(d['stress_mpa']),'solid_grid_cells':int(d['grid_mask'].sum()),'oracle_mapping_l2':float(d['oracle_mapping_l2']),'voxel_volume_relative_error':float(d['voxel_volume_relative_error']),'seconds':time.monotonic()-t}
  except Exception as e:r={'id':name,'family':row['family'],'split':row['split'],'status':'FAILED_PREPROCESS','error':repr(e)}
  rows.append(r);Path('prepared_manifest.json').write_text(json.dumps({'grid':args.grid,'branch_grid':BRANCH_GRID,'mask_method':'actual linearized corner tetra containment; no void targets; inverse distance valid grid to native mesh','entries':rows},indent=2));print(name,r['status'],r.get('solid_grid_cells'),r.get('oracle_mapping_l2'),r.get('seconds'),flush=True)
if __name__=='__main__':main()
