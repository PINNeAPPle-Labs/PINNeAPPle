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
