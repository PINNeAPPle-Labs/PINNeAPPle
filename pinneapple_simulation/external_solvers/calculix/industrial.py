"""Industrial structural workflow using existing CalculiX study primitives."""
from pathlib import Path
import math
import shutil
import numpy as np
from .study import FEModel, Material, Static, Frequency, Buckle, Heat, solve


def mesh_step(path, *, size, length_scale, workdir):
    path=Path(path).resolve(strict=True)
    if path.suffix.lower() not in (".step",".stp"):
        raise ValueError("STEP geometry required")
    if not math.isfinite(size) or size<=0 or not math.isfinite(length_scale) or length_scale<=0:
        raise ValueError("positive mesh size and explicit length scale required")
    def build():
        import gmsh
        volumes=gmsh.model.occ.importShapes(str(path))
        if not any(d==3 for d,t in volumes):
            raise ValueError("STEP contains no solid")
        gmsh.model.occ.dilate(volumes,0,0,0,length_scale,length_scale,length_scale)
    model=FEModel.from_gmsh_model(build,size=size,order=2,workdir=str(workdir))
    if not len(model.elements) or model.element!="C3D10":
        raise ValueError("second-order tetrahedral mesh required")
    return model


class StructuralStudy:
    def __init__(self, model, material: Material, *, material_source):
        if not material_source.strip():
            raise ValueError("material source required")
        if not math.isfinite(material.E) or material.E<=0 or not -1<material.nu<.5:
            raise ValueError("invalid elastic material")
        self.model=model
        self.model.material=material
        self.material_source=material_source
        self.nodes={}
        self.faces={}

    def select(self,name,predicate,*,faces=False):
        selection=self.model.faces_where(predicate) if faces else self.model.nodes_where(predicate)
        if not len(selection[0] if faces else selection):
            raise ValueError("empty selection: "+name)
        (self.faces if faces else self.nodes)[name]=selection
        return selection

    def run(self,step,workdir):
        if not isinstance(step,(Static,Frequency,Buckle,Heat)):
            raise ValueError("unsupported analysis")
        workdir=Path(workdir)
        workdir.mkdir(parents=True,exist_ok=True)
        (workdir/"prepared.inp").write_text(self.model.deck(step))
        if not shutil.which("ccx"):
            return {"status":"not_run","validation":"UNCHECKED","deck":str(workdir/"prepared.inp")}
        return {"status":"completed","validation":"UNCHECKED","result":solve(self.model,step,str(workdir))}


def equilibrium(reactions,applied):
    applied=np.asarray(applied,float)
    scale=np.linalg.norm(applied)
    if scale<=0:
        raise ValueError("nonzero reference load required")
    return float(np.linalg.norm(np.asarray(reactions,float).sum(axis=0)+applied)/scale)


def cantilever_tip(force,length,E,I):
    if min(length,E,I)<=0:
        raise ValueError("positive beam properties required")
    return force*length**3/(3*E*I)


def euler_buckling(length,E,I,K=2.):
    if min(length,E,I,K)<=0:
        raise ValueError("positive column properties required")
    return math.pi**2*E*I/(K*length)**2


def goodman_utilization(amplitude,mean,endurance,ultimate):
    if min(endurance,ultimate)<=0 or amplitude<0:
        raise ValueError("invalid fatigue properties")
    return amplitude/endurance+max(mean,0)/ultimate


def sn_life(amplitude,curve):
    """Log-log interpolation only within supplied material S-N data."""
    points=sorted(curve)
    if len(points)<2 or any(min(s,n)<=0 for s,n in points):
        raise ValueError("positive S-N points required")
    if any(b[0]<=a[0] or b[1]>=a[1] for a,b in zip(points,points[1:])):
        raise ValueError("stress must increase as life decreases")
    if not points[0][0]<=amplitude<=points[-1][0]:
        raise ValueError("outside measured S-N range")
    return float(np.exp(np.interp(np.log(amplitude),np.log([s for s,n in points]),np.log([n for s,n in points]))))


def run_fenics(problem_spec, **kwargs):
    from pinneapple_simulation.numerical_solvers.fenics_bridge import FEnicsBridge
    import importlib.util
    if not any(importlib.util.find_spec(m) for m in ("dolfinx","dolfin")):
        return {"status":"not_run","validation":"UNCHECKED"}
    return {"status":"returned","validation":"UNCHECKED",
            "result":FEnicsBridge().forward(problem_spec,**kwargs)}


def convergence_study(mesh_sizes, build_and_measure, *, tolerance=.02):
    """Run the same physical problem on successively finer meshes."""
    sizes=list(mesh_sizes)
    if len(sizes)<3 or any(not math.isfinite(h) or h<=0 for h in sizes) or any(a<=b for a,b in zip(sizes,sizes[1:])):
        raise ValueError("three or more decreasing positive mesh sizes required")
    values=[float(build_and_measure(h)) for h in sizes]
    if not all(math.isfinite(v) for v in values) or values[-1]==0:
        return {"status":"INCONCLUSIVE","values":values}
    change=abs(values[-1]-values[-2])/abs(values[-1])
    return {"status":"PASS" if change<=tolerance else "FAIL",
            "values":values,"relative_change":change,"mesh_sizes":sizes}


def structural_evidence(*, equilibrium_error=None, measured=None, reference=None,
                        equilibrium_limit=1e-4, reference_rtol=.05):
    def check(v,limit):
        return "NOT_RUN" if v is None else ("PASS" if math.isfinite(v) and 0<=v<=limit else "FAIL")
    relative=None if measured is None or reference is None or reference==0 else abs(measured-reference)/abs(reference)
    return {"equilibrium":check(equilibrium_error,equilibrium_limit),
            "reference":check(relative,reference_rtol)}


def run_linear_fem(model, step):
    """Explicit alternative; never silently substitute tetrahedra or nonlinear physics."""
    from pinneapple_simulation.numerical_solvers.solid_fem import HexMesh, SolidFEM
    if not isinstance(step,Static) or model.element not in ("C3D8","C3D8I"):
        raise ValueError("fallback supports linear static eight-node hexahedra only")
    if step.nlgeom or step.increments or model.material.plastic or step.pressure or step.gravity or step.prescribed:
        raise ValueError("unsupported fallback loads or material")
    fem=SolidFEM(HexMesh(model.nodes,model.elements),E=model.material.E,
                 nu=model.material.nu,incompatible=model.element=="C3D8I")
    for nodes,dofs in (step.fix or []):
        dofs=(dofs,) if isinstance(dofs,int) else tuple(dofs)
        if not len(nodes) or any(d not in (1,2,3) for d in dofs):
            raise ValueError("invalid support")
        fem.fix(nodes,tuple(d-1 for d in dofs))
    for nodes,force in (step.loads or []):
        if not len(nodes):
            raise ValueError("empty load selection")
        fem.load_nodes(nodes,force)
    return {"status":"completed","solver":"SolidFEM","validation":"UNCHECKED","result":fem.solve()}


def check_records(checks, *, evidence_path):
    from pinneapple_data.contracts.models import CheckRecord
    if not Path(evidence_path).is_file():
        raise ValueError("evidence file required")
    return [CheckRecord(name=name,status=status,evidence=str(evidence_path))
            for name,status in checks.items()]


def grade_evidence(checks, *, policy=None):
    from pinneapple_veriphysics.policy import load_policy, decide
    from dataclasses import replace
    required=["equilibrium","reference","convergence"]
    policy=load_policy(policy)
    policy=replace(policy,required=tuple(sorted(set(policy.required)|set(required))),
                   critical=tuple(sorted(set(policy.critical)|set(required))))
    statuses={"PASS":"pass","FAIL":"fail","NOT_RUN":"inconclusive","INCONCLUSIVE":"inconclusive"}
    records=[{"code":name,"status":statuses[checks.get(name,"NOT_RUN")]}
             for name in sorted(set(policy.required)|set(checks))]
    decision,reasons=decide(records,policy)
    return {"decision":decision,"reasons":reasons,"checks":records,"policy":policy.to_dict()}
