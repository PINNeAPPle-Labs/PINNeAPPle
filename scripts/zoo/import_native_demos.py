"""Register actual non-trained numerical demos and original archived research geometries."""
from __future__ import annotations

import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ZOO = ROOT / "src/pinneapple_hub/zoo"
REPO = "https://github.com/PINNeAPPle-Labs/PINNeAPPle"
BAD = (b"/workspace/", b"/home/agent/", b"/opt/codex", b"libfile_", b"HF_TOKEN", b"Authorization:", b"ghp_")


def sha(b):
    return hashlib.sha256(b).hexdigest()


def write(p, value):
    p.write_text(json.dumps(value, indent=1, ensure_ascii=False) + "\n")


def read_npz(z, member):
    with np.load(io.BytesIO(z.read(member)), allow_pickle=False) as a:
        return {k: a[k] for k in a.files}


def add_dataset(source, name, pr, commit, title, desc, splits, *, stage=None, expected_source=None):
    raw = source.read_bytes()
    if expected_source and sha(raw) != expected_source:
        raise ValueError("public source archive hash mismatch")
    root = stage / "assets" if stage else ZOO / "assets"
    manifest = stage / "manifest.fragment.json" if stage else ZOO / "manifest.json"
    target = root / "datasets" / name
    target.mkdir(parents=True, exist_ok=True)
    m = json.loads(manifest.read_text()) if manifest.exists() else {"models": {}, "datasets": {}}
    if name in m["datasets"]:
        raise ValueError("refusing to overwrite entry")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        members = []
        for i in z.infolist():
            if i.is_dir():
                continue
            n = i.filename
            if Path(n).is_absolute() or ".." in Path(n).parts:
                raise ValueError("unsafe archive member")
            b = z.read(i)
            if any(marker in b for marker in BAD):
                raise ValueError("private artifact text; review before public export")
            members.append({"name":n,"sha256":sha(b),"size":len(b)})
    # The original numerical archive stays byte-identical (the re-packed data.npz has separate SHA).
    (target/"evidence.zip").write_bytes(raw)
    write(target/"evidence.json",{"schema":"pinneapple.native_demo_evidence/1","members":members,
                                  "source_archive_sha256":sha(raw),"source_pr":f"{REPO}/pull/{pr}",
                                  "source_commit":commit,"model_generated":False})
    np.savez_compressed(target/"data.npz",**{f"{s}__{k}":v for s,d in splits.items() for k,v in d.items()})
    columns = {}
    split_meta = {}
    for s,d in splits.items():
        split_meta[s] = {"n":len(next(iter(d.values()))),"description":"original numerical array(s); not a training split"}
        for k,v in d.items():
            if not np.isfinite(v).all():
                raise ValueError("nonfinite original numeric array")
            columns[k] = {"unit": "m" if k.endswith("_m") else "m/s" if k.endswith("_m_s") else "s" if k.endswith("_s")
                          else "eV" if k.endswith("_eV") else "m^3" if k.endswith("_m3") else "original simulation units / indices",
                          "dtype":str(v.dtype),"description":"exact original array; non-tabular axis layout"}
    files={}
    for p in sorted(target.iterdir()):
        if p.stat().st_size>=2_000_000 and not stage:
            raise ValueError("use staged artifact storage for large files")
        spec={"sha256":sha(p.read_bytes()),"size":p.stat().st_size}
        if not stage:
            spec["bundled"]=p.relative_to(root).as_posix()
        files[p.name]=spec
    m["datasets"][name]={"version":"0.1.0","revision":"v0.1.0","published":False,"research_only":True,
        "title":title,"description":desc,"source":f"{REPO}/pull/{pr}","source_pr":f"{REPO}/pull/{pr}","source_commit":commit,
        "license":"apache-2.0","citation":f"{REPO}/pull/{pr}","verification":"Original numerical demonstration or generated input; not independent experimental qualification.",
        "experimental":True,"model_generated":False,"tabular":False,"tags":["experimental","native data","no trained model"],
        "hf_repo":"PINNeAPPle-Labs/"+name.replace("_","-"),"repo_type":"dataset",
        "source_archive_sha256":sha(raw),"splits":split_meta,"columns":columns,"files":files}
    write(manifest,m)
    print(name,len(members),"original members",sum(v["size"] for v in files.values()),"bytes")


def main(inputs: Path, stage: Path):
    p=inputs/"PINNeAPPle_Particle_Methods_Examples.zip"
    with zipfile.ZipFile(p) as z:
        tr=read_npz(z,"examples/particle_methods/results/trajectories.npz")
        proc=read_npz(z,"examples/particle_methods/results/process_snapshots.npz")
    add_dataset(p,"campaign_native_particle_methods_data",3847,"509aab3e464814e12b2dd4e41be6fe2fcebab13f",
                "Native particle-method research demos","11 original numerical checks and two interacting process demos; no trained model.",
                {**{k:{"trajectory_or_history":v} for k,v in tr.items()},**{k:{"positions_m":v} for k,v in proc.items()}})
    p=inputs/"PINNeAPPle_PIC_FLIP_tank.zip"
    with zipfile.ZipFile(p) as z:
        d=read_npz(z,"results/snapshots.npz")
    add_dataset(p,"campaign_native_pic_flip_tank_data",3846,"ea7850fadee288562b91ab5a5f6948ae0bcae478",
                "Native 2D PIC/FLIP stationary tank","Original 468 particles, three snapshots, published numerical screens only; not a trained model or experimental sloshing validation.",
                {"tank":d})
    p=inputs/"PINNeAPPle_Advanced_Geometry_Inputs.zip"
    name="campaign_native_geometry_variants_data"
    archive={}
    splits={}
    with zipfile.ZipFile(p) as z:
        prefix="geometry-verified-inputs/"
        verified=json.loads(z.read(prefix+"verification.json"))
        for n,h in verified["sha256"].items():
            if sha(z.read(prefix+n))!=h:
                raise ValueError("geometry member source hash mismatch")
        cats={"reservoir_corner_point":"energy","furnace_lining":"thermal","drill_tool_joint":"energy",
              "civil_stiffened_hull_panel":"marine","automotive_crash_box":"ground_vehicle",
              "elastoplastic_profiled_coupon":"civil","exchanger_double_pipe_refined":"thermal"}
        for case,meta in verified["cases"].items():
            base=prefix+case+"/"
            files={}
            if base+"geometry.npz" in z.namelist():
                arrays=read_npz(z,base+"geometry.npz")
                if len(arrays["vertices_m"])!=meta["nodes"] or len(arrays["hex_cells"])!=meta["cells"]:
                    raise ValueError("archived source geometry count mismatch")
                splits[case]=arrays
                files={"obj":base+"surface.obj","npz":base+"geometry.npz"}
                dims=dict(zip(("x","y","z"),np.ptp(arrays["vertices_m"],axis=0).tolist(),strict=True))
            else:
                files={"blockmesh":base+"system/blockMeshDict"}
                dims={"planned_dimensions":meta["dimensions"]}
            archive["archived_"+case]={"title":case.replace("_"," ").title()+" (archived original)",
                "category":cats[case],"description":meta["status"],"dimensions_m":dims,
                "geometry_status":meta["status"],"source":f"{REPO}/pull/3793","dataset":name,
                "files":files,"native_counts":meta,"license":"apache-2.0","procedural_build":False}
    add_dataset(p,name,3793,"6891dda5d997ced591b84ed68ea35df1d41b4469",
                "Original industrial generated geometry/input variants",
                verified["scope"]+" Six numerical meshes and one generated blockMesh input; no new field labels.",
                splits,expected_source="dd7d7f67a321757532af6541def8682f764f657facc591b0771e0902ca91a9f4")
    write(ROOT/"src/pinneapple_design/geometry_library/research_archive.json",archive)
    p=inputs/"PINNeAPPle_Educational_Beam.zip"
    with zipfile.ZipFile(p) as z:
        d=read_npz(z,"results/trajectories.npz")
    add_dataset(p,"campaign_native_educational_boris_data",3849,"b050891ec70c49416240df139c6d717b6f1052f5",
                "Educational low-energy test-electron numerical trajectories","Nine independent low-energy numerical test particles, analytic comparison only; decorative Blender scene, no device or accelerator design, no trained model.",
                {"trajectories":d},stage=stage)


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
