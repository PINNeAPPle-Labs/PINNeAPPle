"""Evaluate P2 stress at the SAME interior points by isoparametric inversion, not nearest nodes."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from pinneapple_simulation.numerical_solvers.tet_fem import shape,dshape,_Bmat

def evaluate(nodes,elements,U,points,E,nu):
    T=nodes[elements];centers=T[:,:4].mean(1);tree=cKDTree(centers);D=np.zeros((6,6));l=E*nu/((1+nu)*(1-2*nu));mu=E/(2*(1+nu));D[:3,:3]=l;D[np.arange(3),np.arange(3)]+=2*mu;D[3:,3:]=np.eye(3)*mu;results=[]
    for p in points:
        _,inds=tree.query(p,k=min(128,len(T)));value=None
        for i in np.atleast_1d(inds):
            X=T[i];q=np.linalg.solve((X[1:4]-X[0]).T,p-X[0]);
            if np.min(np.r_[1-q.sum(),q])<-.25:continue
            for _ in range(12):
                b=np.r_[1-q.sum(),q][None];N=shape(2,b)[0];der=dshape(2,b)[0];J=X.T@der;dx=N@X-p
                if np.linalg.norm(dx)<1e-8:break
                q-=np.linalg.solve(J,dx)
            if np.linalg.norm(dx)>1e-6 or np.min(b)<1e-6:continue
            G=der@np.linalg.inv(J);B=_Bmat(G[None,None])[0,0];s=D@B@U[elements[i]].ravel();value=float(np.sqrt(.5*((s[0]-s[1])**2+(s[1]-s[2])**2+(s[2]-s[0])**2)+3*np.sum(s[3:]**2)));break
        results.append(value)
    return results

def run(folder):
    j=json.load(open(folder/'report.json'));center=np.array(j['center_mm']);levels=[r for r in j['rows'] if r.get('nodes')];first=np.load(folder/f"fields_{levels[0]['local_size_mm']:g}.npz");P=first['gauss_xyz'] if 'gauss_xyz' in first else first['nodes'][first['elements'][:,:4]].mean(1);d=np.linalg.norm(P-center,axis=1);can=P[(d>=2)&(d<=6)];rng=np.random.default_rng(123);points=can[rng.choice(len(can),min(50,len(can)),replace=False)];out=[]
    for r in levels:
        a=np.load(folder/f"fields_{r['local_size_mm']:g}.npz");v=evaluate(a['nodes'],a['elements'],a['displacement'],points,70000.,.33);out.append({'local_size_mm':r['local_size_mm'],'stress_mpa':v})
    valid=np.all(np.array([[x is not None for x in r['stress_mpa']] for r in out]),axis=0);result={'common_points_mm':points.tolist(),'levels':out,'common_interior_count':int(valid.sum()),'relative_l2_change':[]}
    for a,b in zip(out,out[1:]):
        x=np.array(a['stress_mpa'],float)[valid];y=np.array(b['stress_mpa'],float)[valid];result['relative_l2_change'].append(float(np.linalg.norm(y-x)/np.linalg.norm(y)))
    (folder/'common_probes.json').write_text(json.dumps(result,indent=2));print(folder.name,result['common_interior_count'],result['relative_l2_change'])
if __name__=='__main__':
 for name in ('mount','angle','flange'):
    if Path(name,'report.json').exists():run(Path(name))
