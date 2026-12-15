"""Conservative parser for ASCII OpenFOAM boundary dictionaries."""
import re
from pathlib import Path

from .cht_execution import verify_region_logs

PAIRS=(("hot","wall"),("cold","wall"))

def read_boundary(path):
    raw=Path(path).read_text(encoding="ascii")
    raw=re.sub(r"/\*.*?\*/|//[^\n]*","",raw,flags=re.S)
    if re.search(r"\bformat\s+binary\s*;",raw) or "#" in raw:
        raise ValueError("Unsupported boundary format")
    patches={}
    for name,body in re.findall(r"([A-Za-z][A-Za-z0-9_]*)\s*\{([^{}]*)\}",raw):
        if name=="FoamFile":
            continue
        values=dict(re.findall(r"\b(type|sampleRegion|samplePatch|nFaces)\s+([^;]+);",body))
        if name in patches or "nFaces" not in values:
            raise ValueError("Invalid patch entry")
        values["nFaces"]=int(values["nFaces"])
        patches[name]=values
    if not patches:
        raise ValueError("No patches parsed")
    return patches

def verify_interfaces(case, names):
    root=Path(case)
    patches={r:read_boundary(root/"constant"/r/"polyMesh"/"boundary") for r in ("hot","wall","cold")}
    checks={}
    for a,b in PAIRS:
        ab=names[a+"_to_"+b]
        ba=names[b+"_to_"+a]
        x=patches[a].get(ab,{})
        y=patches[b].get(ba,{})
        checks[a+"_"+b]=(
            x.get("type")=="mappedWall" and y.get("type")=="mappedWall"
            and x.get("sampleRegion")==b and y.get("sampleRegion")==a
            and x.get("samplePatch")==ba and y.get("samplePatch")==ab
            and x.get("nFaces",0)>0 and x.get("nFaces")==y.get("nFaces"))
    return {"checks":checks,"interfaces_verified":all(checks.values()),"qualification":"not_qualified"}

def solver_adapter_params(case, names):
    """Only prepare a solver-only adapter step from a preflighted case.
    Caller must keep the case immutable between verification and adapter copy.
    """
    if not verify_region_logs(case)["mesh_verified"]:
        raise ValueError("Mesh evidence missing or failed")
    if not verify_interfaces(case,names)["interfaces_verified"]:
        raise ValueError("Interface evidence failed")
    return {"case":str(Path(case).resolve()),"solver":"chtMultiRegionFoam",
            "commands":["chtMultiRegionFoam"]}
