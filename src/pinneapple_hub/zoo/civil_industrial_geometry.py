"""Access experimental civil industrial CAD and native FEM examples, without running a solver."""
from pathlib import Path
import hashlib,json
import numpy as np
ROOT=Path(__file__).resolve().parent/"assets"/"datasets"/"civil_industrial_three_verticals_native_fem"
SECTORS=("petroleum_elbow","manufacturing_fixture","mining_conveyor_channel")
def info():
    return json.loads((ROOT/"evidence.json").read_text(encoding="utf-8"))
def _asset(relative):
    rec=next((m for m in info()["members"] if m["path"]==relative),None)
    if rec is None:raise ValueError("Asset not found in catalog.")
    p=ROOT/relative
    if p.stat().st_size!=rec["size"] or hashlib.sha256(p.read_bytes()).hexdigest()!=rec["sha256"]:
        raise ValueError("Dataset asset failed integrity check.")
    return p
def _case(sector,case_id):
    if sector not in SECTORS:raise ValueError("Unknown civil industry family.")
    if isinstance(case_id,bool) or not isinstance(case_id,int) or not 0<=case_id<6:raise ValueError("case_id must be an integer from 0 to 5.")
    return f"cases/{sector}/case_{case_id:02d}"
def load_case(sector,case_id):
    """Complete FE arrays with metre-based coordinates, Pa stress and N loading."""
    with np.load(_asset(_case(sector,case_id)+"/fields.npz"),allow_pickle=False) as z:
        return {k:z[k] for k in z.files}
def case_report(sector,case_id):
    """Load numerical experimental evidence (not deployment approval)."""
    return json.loads(_asset(_case(sector,case_id)+"/report.json").read_text(encoding="utf-8"))
def step_path(sector,case_id):
    """Return SHA-verified physical millimetre STEP file, not a raw solver-unit diagnostic."""
    return _asset(_case(sector,case_id)+"/part.step")
