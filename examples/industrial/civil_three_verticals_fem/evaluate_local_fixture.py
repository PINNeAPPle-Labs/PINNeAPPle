"""Compare locked physical queries, density-independent weighted quantile and local peaks."""
import json
from pathlib import Path
import numpy as np
from refine_local_fixture import ROOT,sector,dest,p,L,W,B,R,r,H,S,rb,E,nu,Fz,Fx,cx,cy,z,corners
from pinneapple_simulation.numerical_solvers import tet_fem as fem
source=ROOT/'cases'/sector/'case_04'; coarse=ROOT/'refinement'/sector
folders=[source,coarse]+sorted(x for x in dest.glob('level_*') if (x/'report.json').exists())
def q99(v,w):
    idx=np.argsort(v); return float(v[idx][np.searchsorted(np.cumsum(w[idx]),.99*w.sum())])
def roi(q):return (q[:,2]>.003)&(q[:,2]<B+H-.003)
# Independent sample set established from original locked mesh; use common physical locations at all levels.
rng=np.random.default_rng(613)
with np.load(source/'fields.npz') as x:
    ids=np.flatnonzero(x['roi']);s=rng.choice(ids,min(1500,len(ids)),replace=False,p=x['volume'][ids]/x['volume'][ids].sum());pts=x['centers'][s]
# Physical offset probes on cylindrical material 0.6mm inward, vertically above web tip.
# At exact corner the linear elasticity continuum can be singular; these probes are NOT replacements for peak.
off=np.array([.0005,.001,.002,.004,.008])
rr=R-.0006
probes=np.array([[cx+dx,cy+dy,z+d] for dx,dy in [(np.sqrt(rr*rr-(S/2)**2),S/2),(np.sqrt(rr*rr-(S/2)**2),-S/2)] for d in off])
def at(sol,points):
    t,lam=fem._bary(sol.mesh,points)
    good=(lam.min(1)>=-2e-6)&(lam.max(1)<=1+2e-6)
    vals=np.full(len(points),np.nan)
    vals[good]=sol.von_mises(points[good],tet=t[good])/1e6
    return vals,good
def serial(v):return [float(x) if np.isfinite(x) else None for x in v]
rows=[]; vv=[]
for fold in folders:
    a=np.load(fold/'fields.npz');meta=json.loads((fold/'report.json').read_text())
    mesh=fem.TetMesh(a['nodes'],a['tets'],2);sol=fem.TetElasticSolution(mesh,a['displacement'],E,nu)
    s,good=at(sol,pts);v,prgood=at(sol,probes);vv.append(s)
    lam,w=fem._rule(3,3)
    gauss_max=0.;na=a['tets'];nodes=a['nodes'];sum_node=np.zeros((len(nodes),3,3));ww=np.zeros(len(nodes))
    elem_node_peak=0.
    lnode=np.vstack([np.eye(4),[[0.5 if j in (i,k) else 0. for j in range(4)] for i,k in [(0,1),(1,2),(0,2),(0,3),(1,3),(2,3)]]])
    # Native tet mesh node order already Gmsh; evaluate at physical nodes with known containing element.
    for st in range(0,len(na),500):
        ix=np.arange(st,min(st+500,len(na)));t=na[ix];xq=np.einsum('qb,mbi->mqi',fem.shape(2,lam),nodes[t]).reshape(-1,3)
        sg=sol.von_mises(xq,tet=np.repeat(ix,len(lam)));rrg=roi(xq)
        if rrg.any():gauss_max=max(gauss_max,sg[rrg].max())
        qp=nodes[t].reshape(-1,3);stn=sol.stress(qp,tet=np.repeat(ix,10))
        dev=stn-np.trace(stn,axis1=1,axis2=2)[:,None,None]/3*np.eye(3); vm=np.sqrt(1.5*np.einsum('nij,nij->n',dev,dev));rg=roi(qp)
        if rg.any():elem_node_peak=max(elem_node_peak,vm[rg].max())
        weights=np.repeat(a['volume'][ix],10);np.add.at(sum_node,t.ravel(),stn*weights[:,None,None]);np.add.at(ww,t.ravel(),weights)
    sn=sum_node/ww[:,None,None];dev=sn-np.trace(sn,axis1=1,axis2=2)[:,None,None]/3*np.eye(3)
    vmn=np.sqrt(1.5*np.einsum('nij,nij->n',dev,dev))
    fs=a['surface_roi'];j=np.flatnonzero(fs)[np.argmax(a['face_vm'][fs])]
    row={'level':str(fold.relative_to(ROOT)),'h_global_m':meta['target_h_m'],'h_local_m':meta.get('target_local_h_m'),'tets':meta['tetrahedra'],'nodes':meta['nodes'],'p2_min_J':meta['min_sampled_p2_jacobian'],'CAD_volume_error':meta['CAD_volume_relative_error'],'force_balance_relative':meta['balance']['imbalance'],'relative_expected_load_error':meta['expected_net_load_relative_error'],'roi_surface_peak_MPa':meta['roi_peak_surface_MPa'],'roi_surface_peak_xyz_m':a['face_centers'][j].tolist(),'roi_centroid_peak_MPa':meta['roi_peak_cell_MPa'],'roi_gauss_peak_MPa':float(gauss_max/1e6),'roi_element_node_peak_MPa':float(elem_node_peak/1e6),'roi_volume_weight_averaged_nodal_peak_MPa':float(vmn[roi(nodes)].max()/1e6),'roi_volume_weighted_centroid_p99_MPa':q99(a['vm'][a['roi']],a['volume'][a['roi']])/1e6,'displacement_mm':meta['max_displacement_mm'],'probe_MPa':serial(v),'located_probes':int(prgood.sum())}
    rows.append(row);print(json.dumps(row),flush=True)
good=np.logical_and.reduce([np.isfinite(x) for x in vv])
for i in range(1,len(rows)):
    rows[i]['common_physical_points']=int(good.sum())
    rows[i]['common_rel_L2_vs_previous']=float(np.linalg.norm(vv[i][good]-vv[i-1][good])/np.linalg.norm(vv[i][good]))
    for key in ['roi_surface_peak_MPa','roi_gauss_peak_MPa','roi_element_node_peak_MPa','roi_volume_weight_averaged_nodal_peak_MPa','roi_volume_weighted_centroid_p99_MPa','displacement_mm']:
        rows[i][key+'_relative_change']=abs(rows[i][key]-rows[i-1][key])/abs(rows[i][key])
report={'scope':'Unchanged CAD, BC, native TET10 small strain linear elasticity; mesh-sensitive peaks not masked','thresholds':{'common_rel_L2':.05,'peak_relative_change':.1},'probe_offsets_above_web_m':off.tolist(),'probes_xyz_m':probes.tolist(),'sample_count':len(pts),'levels':rows,'status':'REVIEW' if rows[-1].get('roi_surface_peak_MPa_relative_change',1)>.1 or rows[-1].get('roi_gauss_peak_MPa_relative_change',1)>.1 or rows[-1].get('roi_element_node_peak_MPa_relative_change',1)>.1 or rows[-1].get('common_rel_L2_vs_previous',1)>.05 else 'REVIEW: possible sharp corner singularity remains; independent evidence lacking'}
(dest/'local_peak_audit.json').write_text(json.dumps(report,indent=2))
