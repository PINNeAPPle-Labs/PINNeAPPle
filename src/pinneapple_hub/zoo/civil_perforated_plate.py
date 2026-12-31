"""NumPy-only portable inference for the fitted civil perforated-plate MLP."""
import numpy as np
from pathlib import Path
import json, hashlib
ROOT=Path(__file__).resolve().parent
MODEL=ROOT/"assets"/"models"/"civil_perforated_plate_vonmises_mlp"
DATASET=ROOT/"assets"/"datasets"/"civil_perforated_plate_vonmises_fem_data"
PARAMS=["L_m","W_m","T_m","r1_m","r2_m","x1_L","x2_L","y1_W","y2_W","E_Pa","nu","F_N"]
MIN=np.array([.12,.065,.007,.006,.006,.30,.65,.37,.37,65e9,.27,1400.])
MAX=np.array([.18,.095,.012,.012,.012,.38,.73,.63,.63,210e9,.34,6500.])
def features(p,pts):
    L,W,T,r1,r2,x1,x2,y1,y2,E,nu,F=p
    xyz=pts/np.array([L,W,T])
    # All features computed from inputs; no target stress, displacement, mesh neighbor data.
    common=(p-MIN)/(MAX-MIN)
    common=np.broadcast_to(common[[0,1,2,3,4,5,6,7,8,10]],(len(xyz),10))
    z=np.abs(xyz[:,2]-.5)*2
    fs=[xyz[:,0],xyz[:,1],z, np.minimum(xyz[:,1],1-xyz[:,1]),
        np.minimum(xyz[:,0],1-xyz[:,0]),np.abs(xyz[:,1]-.5)]
    for r,x,y in [(r1,x1,y1),(r2,x2,y2)]:
        dx=(pts[:,0]-x*L)/r;dy=(pts[:,1]-y*W)/r
        rad=np.maximum(np.sqrt(dx*dx+dy*dy),1e-8)
        c,s=dx/rad,dy/rad
        q=1/np.maximum(rad,1)**2
        fs.extend([np.log1p(rad),c,s,c*c-s*s,2*c*s,q,q*(c*c-s*s),q*(2*c*s)])
    return np.column_stack([common,*fs]).astype(np.float32)
def normal(p):return p[11]/(p[1]*p[2])

def predict_stress(p,pts,checkpoint=None):
    p=np.asarray(p,float);pts=np.asarray(pts,float)
    if p.shape!=(12,) or pts.ndim!=2 or pts.shape[1]!=3 or not(np.isfinite(p).all() and np.isfinite(pts).all()):
        raise ValueError("Require 12 finite design parameters and N-by-3 finite points in SI.")
    if np.any(p<MIN) or np.any(p>MAX):raise ValueError("Outside trained box; new FEM required.")
    L,W,T,r1,r2,x1,x2,y1,y2=p[:9]
    if np.any(pts<-1e-8) or np.any(pts>np.array([L,W,T])+1e-8):raise ValueError("Query outside plate bounds.")
    for x,y,r in [(x1,y1,r1),(x2,y2,r2)]:
        # Tiny geometric tolerance allows exact analytic boundary points; true hole void rejected.
        if np.any(np.hypot(pts[:,0]-x*L,pts[:,1]-y*W)<r-1e-8):raise ValueError("Query inside hole void.")
    with np.load(checkpoint or MODEL/"implicit_mlp_weights.npz",allow_pickle=False) as d:
        x=((features(p,pts)-d["mean"])/d["scale"]).astype(np.float32)
        for i in range(4):
            x=x@d[f"W{i}"]+d[f"b{i}"]
            if i<3:x=np.maximum(0,x)
    return np.maximum(0,x.ravel())*normal(p)

def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

def info() -> dict:
    """Return the experimental model card, not industrial approval."""
    return json.loads((MODEL/"model_card.json").read_text(encoding="utf-8"))

class CivilPerforatedPlateMLP:
    """Bounded coordinate field model with explicit geometry and SI units."""
    def __init__(self) -> None:
        self.card = info()
        self.checkpoint = MODEL/"implicit_mlp_weights.npz"
        expected=self.card["data_lineage"]["checkpoint_sha256"]
        if _sha256(self.checkpoint)!=expected:
            raise ValueError("Model checkpoint hash mismatch.")
    def predict(self, parameters, query_xyz):
        """Predict sampled von Mises stress (Pa); refuses points outside material."""
        if isinstance(parameters, dict):
            parameters=[parameters[k] for k in PARAMS]
        return predict_stress(parameters, query_xyz, checkpoint=self.checkpoint)
    __call__=predict

def load() -> CivilPerforatedPlateMLP:
    return CivilPerforatedPlateMLP()

def dataset_info() -> dict:
    path=DATASET/"evidence.json"
    if _sha256(path)!=info()["data_lineage"]["dataset_manifest_sha256"]:
        raise ValueError("Dataset manifest hash mismatch.")
    return json.loads(path.read_text(encoding="utf-8"))

def load_case(case_id: int) -> dict:
    """Load one complete computed FEM case after verifying exact bytes against the catalog."""
    if isinstance(case_id, bool) or not isinstance(case_id, int) or not 0<=case_id<80:
        raise ValueError("case_id must be an integer from 0 to 79.")
    card=dataset_info()
    name=f"case_{case_id:03d}.npz"; path=DATASET/name
    record=next((m for m in card["members"] if m["name"]=="dataset/"+name),None)
    if record is None or path.stat().st_size!=record["size"] or _sha256(path)!=record["sha256"]:
        raise ValueError("FEM case artifact hash or size mismatch.")
    with np.load(path,allow_pickle=False) as f:
        return {k:f[k] for k in f.files}
