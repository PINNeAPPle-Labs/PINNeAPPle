"""3D geometric and mass-property evidence, not a substitute for PDE validation."""
import math
import threading

_LOCK=threading.Lock()

def evaluate_step(path, *, constraints=None, density_kg_m3=None, mesh_size_mm=5,
                  mesh_path=None, min_quality=0.1, volume_rtol=0.02):
    import cadquery as cq

    from pinneapple_veriphysics.check_record import CheckReport, CheckResult
    def c(name,v,t,ok,unit=""):
        return CheckResult(name,"pass" if ok else "fail",float(v),float(t),unit)
    def missing(name,msg):
        return CheckResult(name,"not run",message=msg)
    solids=cq.importers.importStep(str(path)).solids().vals()
    valid=bool(solids) and all(s.isValid() and math.isfinite(s.Volume()) and s.Volume()>0 for s in solids)
    checks=[c("solid_validity",valid,1,valid)]
    if valid:
        volume=sum(s.Volume() for s in solids)
        overlap=sum(a.intersect(b).Volume() for i,a in enumerate(solids) for b in solids[i+1:])
        checks.append(c("solid_overlap",overlap,1e-6,overlap<=1e-6,"mm3"))
        metrics={"volume_mm3":volume,"surface_mm2":sum(s.Area() for s in solids),"solid_count":len(solids)}
        if density_kg_m3 is not None:
            if not math.isfinite(density_kg_m3) or density_kg_m3<=0:
                raise ValueError("invalid density")
            metrics["mass_kg"]=volume*1e-9*density_kg_m3
        if constraints:
            for name,(lo,hi) in constraints.items():
                if name not in metrics:
                    checks.append(missing(name,"unsupported or missing input"))
                    continue
                v=metrics[name]
                checks.append(c("constraint_"+name,max(lo-v,v-hi,0),0,lo<=v<=hi))
        else:
            checks.append(missing("engineering_constraints","no independent limits"))
        try:
            import gmsh
        except (ImportError,OSError):
            checks.append(missing("mesh3d","Gmsh unavailable"))
        else:
            with _LOCK:
                if gmsh.isInitialized():
                    raise RuntimeError("Gmsh already initialized")
                gmsh.initialize()
                try:
                    gmsh.option.setNumber("General.Terminal",0)
                    gmsh.model.add("cad")
                    gmsh.model.occ.importShapes(str(path))
                    gmsh.model.occ.synchronize()
                    gmsh.option.setNumber("Mesh.MeshSizeMax",mesh_size_mm)
                    gmsh.option.setNumber("Mesh.ElementOrder",1)
                    gmsh.model.mesh.generate(3)
                    types,tags,_=gmsh.model.mesh.getElements(3)
                    import numpy as np
                    ids=np.concatenate(tags) if len(tags) else np.array([],dtype=int)
                    if not len(ids) or any(t!=4 for t in types):
                        raise ValueError("expected linear tetrahedra")
                    q=gmsh.model.mesh.getElementQualities(ids,"minSICN")
                    volumes=gmsh.model.mesh.getElementQualities(ids,"volume")
                    qmin=float(min(q))
                    err=abs(float(sum(volumes))-volume)/volume
                    checks.extend([c("mesh3d_quality",qmin,min_quality,qmin>=min_quality),
                                   c("mesh3d_volume_error",err,volume_rtol,err<=volume_rtol)])
                    if mesh_path:
                        gmsh.write(str(mesh_path))
                except Exception:
                    checks.append(c("mesh3d",0,1,False))
                finally:
                    gmsh.finalize()
    else:
        checks.append(missing("mesh3d","invalid solid"))
    checks.append(missing("physics_pde","requires independently specified PDE, loads, BCs and reference"))
    report=CheckReport.of("3D CAD evidence",checks,subject=str(path)).to_dict()
    report["decision"]="REJECT" if any(x.status=="fail" for x in checks) else "INCOMPLETE"
    return report
