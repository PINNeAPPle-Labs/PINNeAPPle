"""Linear tetrahedral FEM for steady conduction with manufactured reference.
All mesh coordinates are mm; assembly uses SI. Not a general CFD solver.
"""
def conduction_gate(mesh_path, *, conductivity, gradient_k_m=(1.,0.,0.), offset_k=300., tolerance_k=1e-6):
    import meshio
    import numpy as np
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve

    from pinneapple_veriphysics.check_record import CheckReport, CheckResult
    if not np.isfinite(conductivity) or conductivity<=0:
        raise ValueError("positive conductivity required")
    mesh=meshio.read(mesh_path)
    x=np.asarray(mesh.points[:,:3],float)*1e-3
    t=mesh.get_cells_type("tetra")
    if not len(t):
        raise ValueError("linear tetrahedra required")
    used=np.unique(t)
    remap=np.full(len(x),-1,dtype=int)
    remap[used]=np.arange(len(used))
    x=x[used]
    t=remap[t]
    rows=[]
    cols=[]
    values=[]
    faces={}
    for ids in t:
        a=np.column_stack((np.ones(4),x[ids]))
        vol=abs(np.linalg.det(a))/6
        if not np.isfinite(vol) or vol<=0:
            raise ValueError("degenerate tetrahedron")
        grad=np.linalg.inv(a)[1:,:]
        k=conductivity*vol*(grad.T@grad)
        rows.extend(np.repeat(ids,4))
        cols.extend(np.tile(ids,4))
        values.extend(k.ravel())
        for j in range(4):
            face=tuple(sorted(np.delete(ids,j)))
            faces[face]=faces.get(face,0)+1
    if any(v>2 for v in faces.values()):
        raise ValueError("nonmanifold mesh")
    boundary=np.unique([i for f,n in faces.items() if n==1 for i in f])
    interior=np.setdiff1d(np.arange(len(x)),boundary)
    g=np.asarray(gradient_k_m,float)
    if g.shape!=(3,) or not np.isfinite(g).all() or not np.isfinite(offset_k):
        raise ValueError("invalid reference")
    exact=offset_k+x@g
    K=coo_matrix((values,(rows,cols)),shape=(len(x),len(x))).tocsr()
    u=exact.copy()
    checks=[]
    if len(interior):
        u[interior]=spsolve(K[interior][:,interior],-K[interior][:,boundary]@u[boundary])
        error=float(np.max(np.abs(u-exact)))
        ok=np.isfinite(error) and error<=tolerance_k
        checks.append(CheckResult("manufactured_conduction_error","pass" if ok else "fail",error if np.isfinite(error) else 1e300,tolerance_k,"K"))
    else:
        checks.append(CheckResult("manufactured_conduction_error","not run",message="mesh has no interior degrees of freedom"))
    checks.append(CheckResult("operating_physics","not run",message="requires equipment-specific loads, BCs and independent acceptance criteria"))
    report=CheckReport.of("Steady conduction PDE evidence",checks,subject=str(mesh_path)).to_dict()
    report["decision"]="REJECT" if any(c.status=="fail" for c in checks) else "INCOMPLETE"
    return report
