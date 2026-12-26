"""Native P2 tetra static bending, independent measured dynamic E input; Loh et al. 2022."""
import itertools, json, time, os, sys
from pathlib import Path
import numpy as np
from pinneapple_simulation.immersed.bcs import Displacement
from pinneapple_simulation.numerical_solvers.tet_fem import TetMesh, _EDGES
from pinneapple_simulation.numerical_solvers.tet_elasticity import ElasticMaterial, solve_elasticity_regions

L,w,h=0.6,0.019,0.0033
force=1.962
# Numerical values from Loh et al., Electronics 11(18), 2826, Table 4, CC BY 4.0.
# dynamic E inferred from *free vibration* data, never static E fitted to comparison target.
cases={"steel": (186.5e9,14.162,7.0), "aluminum": (63.8e9,37.214,7.2), "brass": (86.3e9,30.251,4.8)}
levels=[(24,2,2),(48,4,2),(96,4,2),(144,4,2),(144,6,4)]

def make_mesh(nx,ny,nz):
    nodes=np.stack(np.meshgrid(np.linspace(0,L,nx+1),np.linspace(-w/2,w/2,ny+1),np.linspace(-h/2,h/2,nz+1),indexing='ij'),axis=-1).reshape(-1,3)
    ids=np.arange(len(nodes)).reshape(nx+1,ny+1,nz+1)
    cells=[]
    for i,j,k in itertools.product(range(nx),range(ny),range(nz)):
        for perm in itertools.permutations(range(3)):
            q=np.array([i,j,k]); corners=[ids[tuple(q)]]
            for ax in perm:
                q=q.copy(); q[ax]+=1; corners.append(ids[tuple(q)])
            cells.append(corners)
    cells=np.asarray(cells)
    det=np.linalg.det((nodes[cells[:,1:]]-nodes[cells[:,:1]]).transpose(0,2,1))
    neg=det<0; cells[neg]=cells[neg][:,[0,2,1,3]]
    edges=np.sort(cells[:,np.array(_EDGES)],axis=-1)
    unique,inverse=np.unique(edges.reshape(-1,2),axis=0,return_inverse=True)
    cells=np.column_stack([cells,inverse.reshape(-1,6)+len(nodes)])
    nodes=np.vstack([nodes,nodes[unique].mean(axis=1)])
    return TetMesh(nodes,cells,2)

def run(out):
    out.mkdir(exist_ok=True,parents=True); summary=[]
    for level in levels:
        mesh=make_mesh(*level)
        tip=np.flatnonzero(np.all(np.isclose(mesh.nodes,[L,0,0],atol=1e-12),axis=1)); assert len(tip)==1
        loads=np.zeros((mesh.n_nodes,3)); loads[tip[0],2]=-force
        for material,(E,measurement,freq) in cases.items():
            t=time.perf_counter(); res=solve_elasticity_regions(mesh,np.zeros(len(mesh.tets),dtype=int),{0:ElasticMaterial(E,0.3)},bcs=[Displacement(0.0,where=lambda X: np.isclose(X[:,0],0))],nodal_loads=loads)
            pred=-res.displacement[tip[0],2]*1000
            row=dict(material=material,mesh=level,dynamic_E_Pa=E,dynamic_freq_Hz=freq,DIC_static_mm=measurement,FE_static_mm=float(pred),relative_error_pct=float(100*(pred-measurement)/measurement),elapsed_s=time.perf_counter()-t,**res.diagnostics)
            summary.append(row); (out/'results.json').write_text(json.dumps(summary,indent=2)); print(material,level,len(mesh.tets),pred,row['relative_error_pct'],row['free_residual_relative'],flush=True)
            if level==levels[-1]:
                np.savez_compressed(out/f'{material}_finest.npz',nodes=mesh.nodes,tets=mesh.tets,displacement=res.displacement,reactions=res.reactions,applied_loads=res.applied_loads,quadrature_coordinates=res.quadrature_coordinates,quadrature_weights=res.quadrature_weights,stress=res.stress,strain=res.strain)
if __name__=='__main__': run(Path(sys.argv[1] if len(sys.argv)>1 else 'results'))
