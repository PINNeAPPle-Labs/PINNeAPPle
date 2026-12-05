"""Fail-closed experiment runner for externally prepared solver cases.
Each case manifest must specify command, directory, reference provenance and
exported NPZ. Solver decks and native-result conversion must be supplied.
"""
import argparse,json,subprocess,pathlib,hashlib
import numpy as np

FIELDS=("displacement","stress","plastic_strain","absorbed_energy","force")
def load_case(path):
    with np.load(path,allow_pickle=False) as f:
        data={k:f[k] for k in ("time","coordinates",*FIELDS)}
    t=data["time"]
    c=data["coordinates"]
    if c.ndim!=2 or c.shape[1]!=3 or len(c)==0: raise ValueError("invalid coordinates")
    if data["displacement"].shape!=(len(t),len(c),3): raise ValueError("invalid displacement shape")
    if t.ndim!=1 or len(t)<2 or not np.all(np.diff(t)>0): raise ValueError("invalid time")
    if any(not np.isfinite(a).all() for a in data.values()): raise ValueError("nonfinite data")
    if any(data[k].shape[0]!=len(t) for k in FIELDS): raise ValueError("time dimension mismatch")
    return data

def run(manifest):
    m=json.loads(pathlib.Path(manifest).read_text())
    if not m.get("reference") or not m.get("command"): raise ValueError("missing provenance or solver command")
    root=pathlib.Path(m["directory"]).resolve()
    output=(root/m["output"]).resolve()
    if not output.is_relative_to(root): raise ValueError("output outside case directory")
    timeout=m.get("timeout_s",3600)
    if isinstance(timeout,bool) or not isinstance(timeout,(int,float)) or not np.isfinite(timeout) or timeout<=0: raise ValueError("invalid timeout")
    if not isinstance(m["command"],list) or not all(isinstance(a,str) and a for a in m["command"]): raise ValueError("command must be argv")
    if output.exists(): raise FileExistsError("refusing stale output")
    subprocess.run(m["command"],cwd=root,check=True,timeout=timeout)
    load_case(output)
    return {"status":"experimental","sha256":hashlib.sha256(output.read_bytes()).hexdigest(),"reference":m["reference"]}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("manifest");a=p.parse_args()
    print(json.dumps(run(a.manifest),indent=2))
