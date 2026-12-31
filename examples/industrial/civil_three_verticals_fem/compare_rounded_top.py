import json
import numpy as np
from refine_local_fixture import *
from pinneapple_simulation.numerical_solvers import tet_fem as fem
base=dest.parent/'rounded_top_variant';paths=[base/'level_0',base/'level_1']
meta=[json.loads((f/'report.json').read_text()) for f in paths]
aa,bb=[np.load(f/'fields.npz') for f in paths]
rng=np.random.default_rng(714);ids=np.flatnonzero(aa['roi']);ii=rng.choice(ids,1500,replace=False,p=aa['volume'][ids]/aa['volume'][ids].sum());q=aa['centers'][ii]
m=fem.TetMesh(bb['nodes'],bb['tets'],2);t,l=fem._bary(m,q);good=(l.min(1)>=-2e-6)&(l.max(1)<=1+2e-6)
s=fem.TetElasticSolution(m,bb['displacement'],E,nu).von_mises(q[good],tet=t[good]);a=aa['vm'][ii][good]
def weighted_quantile(v,w):
 i=np.argsort(v);return v[i][np.searchsorted(np.cumsum(w[i]),.99*w.sum())]/1e6
def get_row(d,f):
    mesh=fem.TetMesh(d['nodes'],d['tets'],2);sol=fem.TetElasticSolution(mesh,d['displacement'],E,nu)
    lam,_=fem._rule(3,3);ma=0.;nodemax=0.
    for b in range(0,len(mesh.tets),500):
      ix=np.arange(b,min(b+500,len(mesh.tets)));qs=np.einsum('qb,mbi->mqi',fem.shape(2,lam),mesh.nodes[mesh.tets[ix]]).reshape(-1,3)
      r=g.roi_selector(sector,p,qs);vv=sol.von_mises(qs,tet=np.repeat(ix,len(lam)));ma=max(ma,vv[r].max(initial=0))
      qs=mesh.nodes[mesh.tets[ix]].reshape(-1,3);r=g.roi_selector(sector,p,qs);vv=sol.von_mises(qs,tet=np.repeat(ix,10));nodemax=max(nodemax,vv[r].max(initial=0))
    mask=d['surface_roi'];ix=np.flatnonzero(mask)[d['face_vm'][mask].argmax()]
    return {'surface_peak_MPa':float(d['face_vm'][ix]/1e6),'surface_peak_xyz_m':d['face_centers'][ix].tolist(),'gauss_peak_MPa':float(ma/1e6),'element_node_peak_MPa':float(nodemax/1e6),'weighted_p99_MPa':float(weighted_quantile(d['vm'][d['roi']],d['volume'][d['roi']])),'displacement_mm':f['max_displacement_mm'],'tetrahedra':f['tetrahedra'],'force_balance':f['balance']['imbalance'],'min_p2_J':f['min_sampled_p2_jacobian'],'local_h_mm':f['target_local_h_m']*1000}
rows=[get_row(aa,meta[0]),get_row(bb,meta[1])]
change={k:abs(rows[1][k]-rows[0][k])/abs(rows[1][k]) for k in ['surface_peak_MPa','gauss_peak_MPa','element_node_peak_MPa','weighted_p99_MPa','displacement_mm']}
e={'status':'REVIEW','scope':'Separate 1.5 mm top fillet geometry; vertical seams remain sharp; same nominal loading/material; not original case or design qualification. The full multi-seam fillet attempt failed volume meshing at both levels.','levels':rows,'relative_change':change,'common_physical_points':int(good.sum()),'common_rel_L2':float(np.linalg.norm(a-s)/np.linalg.norm(s)), 'original_locked_case_preserved':True}
(dest.parent/'rounded_top_comparison.json').write_text(json.dumps(e,indent=2));print(json.dumps(e,indent=2))
