"""Run prepared OpenFOAM cases without substituting geometry or solver results."""
from pathlib import Path
import math
import shutil
import subprocess
import zipfile
from dataclasses import dataclass

SOLVERS = {
    ("incompressible", "steady"): "simpleFoam",
    ("incompressible", "transient"): "pimpleFoam",
    ("compressible", "steady"): "rhoSimpleFoam",
    ("compressible", "transient"): "rhoPimpleFoam",
}

@dataclass(frozen=True)
class CFDConfig:
    fluid: str = "incompressible"
    time: str = "steady"
    turbulence: str = "laminar"
    snappy: bool = False
    timeout: int = 3600

    def solver(self):
        if self.turbulence not in ("laminar","SST","DES","DDES","LES"):
            raise ValueError("unsupported turbulence regime")
        if self.time == "steady" and self.turbulence in ("DES","DDES","LES"):
            raise ValueError("scale resolving models require transient execution")
        return SOLVERS[(self.fluid,self.time)]


def run_case(case, config=CFDConfig()):
    case = Path(case).resolve()
    solver = config.solver()
    required = ["system/controlDict","system/fvSchemes","system/fvSolution","system/blockMeshDict"]
    if config.snappy:
        required.append("system/snappyHexMeshDict")
    for name in required:
        if not (case/name).is_file():
            raise ValueError("missing case file: "+name)
    commands = [["blockMesh"]]
    if config.snappy:
        commands.append(["snappyHexMesh","-overwrite"])
    commands += [["checkMesh"],[solver]]
    missing = [c[0] for c in commands if not shutil.which(c[0])]
    if missing:
        return {"status":"not_run","missing":missing,"validation":"UNCHECKED"}
    for cmd in commands:
        with (case/("log."+cmd[0])).open("w") as log:
            try:
                result = subprocess.run(cmd,cwd=case,stdout=log,stderr=subprocess.STDOUT,timeout=config.timeout)
            except subprocess.TimeoutExpired:
                return {"status":"failed","stage":cmd[0],"reason":"timeout","validation":"UNCHECKED"}
        if result.returncode:
            return {"status":"failed","stage":cmd[0],"validation":"UNCHECKED"}
    return {"status":"completed","validation":"UNCHECKED"}


def evidence(*, residual=None, mass_imbalance=None, cd=None, cd_reference=None,
             residual_limit=1e-5, mass_limit=1e-3, cd_rtol=.05):
    def check(value,limit):
        return "NOT_RUN" if value is None else ("PASS" if math.isfinite(value) and 0<=value<=limit else "FAIL")
    return {"residual":check(residual,residual_limit),
            "mass":check(mass_imbalance,mass_limit),
            "drag":check(None if cd is None or cd_reference is None else abs(cd-cd_reference)/abs(cd_reference),cd_rtol)}


def gci_three(values, sizes):
    """Fine-to-coarse, constant refinement ratio, monotone convergence only."""
    f1,f2,f3=values
    h1,h2,h3=sizes
    if not 0<h1<h2<h3 or not math.isclose(h2/h1,h3/h2,rel_tol=.01):
        raise ValueError("three uniformly refined meshes required")
    if (f3-f2)*(f2-f1)<=0 or f1==0:
        raise ValueError("nonmonotone or degenerate convergence")
    r=h2/h1
    p=math.log(abs((f3-f2)/(f2-f1)))/math.log(r)
    if p<=0:
        raise ValueError("nonconvergent sequence")
    return {"order":p,"gci":1.25*abs((f2-f1)/f1)/(r**p-1)}


def export_case(case, target):
    case,target=Path(case).resolve(),Path(target).resolve()
    if case in target.parents:
        raise ValueError("archive must be outside case")
    with zipfile.ZipFile(target,"w",zipfile.ZIP_DEFLATED) as z:
        for p in sorted(case.rglob("*")):
            if p.is_symlink():
                raise ValueError("symlinks not supported")
            if p.is_file():
                z.write(p,p.relative_to(case))
    return target
