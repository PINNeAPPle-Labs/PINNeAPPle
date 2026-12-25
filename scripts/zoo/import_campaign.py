"""Import authorized native research artifacts, retaining exact bytes, hashes, splits and rejected verdicts."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
ZOO = ROOT / "src/pinneapple_hub/zoo"
ASSETS = ZOO / "assets"
MANIFEST = ZOO / "manifest.json"
REPO = "https://github.com/PINNeAPPle-Labs/PINNeAPPle"


def sha(b):
    return hashlib.sha256(b).hexdigest()


def dump(p, data):
    p.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def spec(p):
    b = p.read_bytes()
    if len(b) >= 2_000_000:
        raise ValueError("file exceeds bundle limit; stage for approved official Hub upload")
    return {"sha256": sha(b), "size": len(b), "bundled": p.relative_to(ASSETS).as_posix()}


def read_archives(*paths):
    out = {}
    for path in paths:
        with zipfile.ZipFile(path) as z:
            for i in z.infolist():
                if i.is_dir():
                    continue
                p = Path(i.filename)
                if p.is_absolute() or ".." in p.parts:
                    raise ValueError("unsafe archive path")
                n = p.as_posix().removeprefix("campaign/")
                if n in out and out[n] != z.read(i):
                    raise ValueError(f"conflicting artifact: {n}")
                out[n] = z.read(i)
    return out


def register(archives, pr, source, expected, library_version):
    a = read_archives(*archives)
    card = json.loads(a["model/card.json"])
    summary = json.loads(a["industrial_summary.json"])
    report = json.loads(a["locked_veriphysics.json"])
    dm = json.loads(a["dataset/manifest.json"])
    checkpoint = a["model/model.pt"]
    assert sha(checkpoint) == expected
    assert sha(a["dataset/manifest.json"]) == summary["dataset"]["dataset_manifest_sha256"]
    assert card["family"]["name"] == summary["case"]
    verdict = report["verdict"]
    assert verdict == summary["locked_veriphysics"]["verdict"] and verdict in {"REJECT", "REVIEW"}
    assert not summary["production_approved"]
    payload = torch.load(io.BytesIO(checkpoint), map_location="cpu", weights_only=True)
    assert payload["config"] == card["model"]["config"]
    name = "campaign_" + summary["case"]
    ds = name + "_data"
    model_dir = ASSETS / "models" / name
    data_dir = ASSETS / "datasets" / ds
    model_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    model = json.loads(MANIFEST.read_text())
    assert name not in model["models"] and ds not in model["datasets"]
    rows = {r["label"]: r for r in dm["designs"]}
    labels = summary["split"]["labels"]
    assert set(labels) == {"train", "validation", "locked"}
    assert set().union(*map(set, labels.values())) == set(rows)
    assert sum(map(len, labels.values())) == len(rows)
    groups = [{rows[label]["geometry_id"] for label in v} for v in labels.values()]
    assert not any(g & h for i, g in enumerate(groups) for h in groups[i+1:])
    data_files = {}
    cols = {}
    for split, ls in labels.items():
        arrays = []
        for label in ls:
            r = rows[label]
            raw = a["dataset/" + r["file"]]
            assert sha(raw) == r["sha256"]
            with np.load(io.BytesIO(raw), allow_pickle=False) as z:
                arrays.append({k: z[k] for k in z.files})
        out = {"label": np.asarray(ls), "geometry_id": np.asarray([rows[label]["geometry_id"] for label in ls]),
               "conditioning": np.stack([v["params"] for v in arrays]),
               "point_offsets": np.r_[0, np.cumsum([len(v["points"]) for v in arrays])],
               "query_offsets": np.r_[0, np.cumsum([len(v["query"]) for v in arrays])]}
        for k in ("points", "normals", "query", "target", "local"):
            if all(k in v for v in arrays):
                out[k] = np.concatenate([v[k] for v in arrays])
        assert all(np.isfinite(v).all() for k, v in out.items() if k != "label")
        desc = {"label": "original design label", "geometry_id": "original geometry group",
                "conditioning": "original normalized vector", "point_offsets": "offsets in geometry/normal arrays",
                "query_offsets": "offsets in query/target/local arrays", "points": "normalized geometry coordinates",
                "normals": "original normals", "query": "normalized query coordinates",
                "target": "original native normalized target", "local": "cached neighborhood features"}
        cols.update({k: {"unit": "-", "dtype": str(v.dtype), "description": desc[k]} for k, v in out.items()})
        p = data_dir / f"{split}.npz"
        np.savez_compressed(p, **{f"{split}__{k}": v for k, v in out.items()})
        data_files[p.name] = spec(p)
    # Evidence retains byte-exact files, separate from the re-packed API splits.
    evidence = []
    archive = data_dir / "evidence.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for n, raw in sorted(a.items()):
            if n.endswith((".npz", ".json", ".csv", ".txt", ".log", ".msh", ".vtu", ".vtk", ".stp", ".step")) and (
                n.startswith(("native/", "dataset/", "model/", "locked_predictions/", "study/")) or
                ("/" not in n and n.endswith(".json"))
            ):
                zi = zipfile.ZipInfo(n, date_time=(2026, 1, 1, 0, 0, 0))
                zi.compress_type = zipfile.ZIP_DEFLATED
                z.writestr(zi, raw)
                evidence.append({"name": n, "sha256": sha(raw), "size": len(raw)})
    data_files[archive.name] = spec(archive)
    p = data_dir / "evidence.json"
    dump(p, {"schema": "pinneapple.campaign_evidence/1", "members": evidence,
             "checkpoint_sha256": expected, "source_commit": source, "source_pr": f"{REPO}/pull/{pr}",
             "verdict": verdict})
    data_files[p.name] = spec(p)
    source_pr = f"{REPO}/pull/{pr}"
    meta = {"version": "0.1.0", "revision": "v0.1.0", "published": False, "research_only": True,
            "source_commit": source, "source_pr": source_pr}
    (model_dir/"weights.pt").write_bytes(checkpoint)
    config = {"adapter": "lpm_campaign", "model": payload["config"],
              "field_scales": card["family"]["field_scale"], "campaign_verdict": verdict}
    dump(model_dir/"config.json",config)
    from pinneapple_analysis.trust.trust_report import TrustReport, checagem_booleana
    tr = TrustReport([checagem_booleana(f"original campaign verdict {verdict}",
                                       False if verdict=="REJECT" else None, critica=verdict=="REJECT"),
                      checagem_booleana("independent experimental qualification",None)], model=name)
    assert tr.decisao == verdict
    metrics = {"validation/relative_l2": card["held_out"]["relative_l2"],
               "locked/relative_l2": card["locked_test"]["relative_l2"]}
    dump(model_dir/"model_card.json", {"name": name, "version":"0.1.0", "task": card["family"]["title"],
         "description": "Actual original native research checkpoint, unqualified for deployment.",
         "inputs":[{"name":k,"unit":"-","description":"normalized original design array"}
                   for k in ("points","normals","query","params")],
         "outputs":[{"name":n,"unit":u} for n,u in zip(summary["field_names"],summary["field_units"],strict=True)],
         "validity_range":{"scope":"not independently qualified","geometry":card["family"]["geometry_params"],
                           "operating":card["family"]["operating_params"]},
         "architecture":card["model"]["class"],"architecture_config":payload["config"],
         "training_config":card["training"],"cost":{"trainable_parameters":summary["model_parameters"],
                                                  "wall_time_s":card["training"]["seconds"]},
         "data_lineage":{"dataset":ds,"source_commit":source,"source_pr":source_pr,"runtime_commit":card["commit"],
                         "checkpoint_sha256":expected,"dataset_manifest_sha256":summary["dataset"]["dataset_manifest_sha256"],
                         "environment":card["environment"],"split":summary["split"]},
         "reference_source":"Original held-out numerical labels, not independent experimental measurements",
         "validation_metrics":metrics,"known_limitations":[summary["limits"],summary["uq_note"],
                         "Original VeriPhysics "+verdict+"; no production approval"],
         "license":"apache-2.0","tags":["LPM","native campaign","experimental","research-only"],"citation":source_pr,
         "trust_report":tr.to_dict(),
         "pinneapple_version":library_version,
         "provenance":{"solver":"LargePhysicsModel","library_version":library_version,
                       "seed":card["training"]["seed"],"data_hash":"sha256:"+summary["dataset"]["dataset_manifest_sha256"],
                       "commit":source,"runtime_commit":card["commit"]},
         "trust_override":{"reason":"Experimental research artifact only; original verdict preserved, no deployment approval.",
                           "by":"scripts/zoo/import_campaign.py","decision":verdict,"at":card["created_at"]}})
    model["models"][name] = {**meta,"adapter":"lpm_campaign","tier":"experimental",
        "group":"native research campaigns","dataset":ds,"task":card["family"]["title"],
        "tags":["native campaign","experimental","LPM"],"guard_metrics":["locked/relative_l2"],
        "card_tolerance":.001,"trust_decision":verdict,"production_approved":False,
        "hf_repo":"PINNeAPPle-Labs/"+name.replace("_","-"),"repo_type":"model",
        "files":{p.name:spec(p) for p in model_dir.iterdir()}}
    model["datasets"][ds] = {**meta,"title":card["family"]["title"]+" original native data",
        "description":"Exact original normalized arrays, native evidence and grouped splits; research only.",
        "license":"apache-2.0","source":source_pr,"citation":source_pr,"verification":"Native numerical evidence, not independently qualified",
        "experimental":True,"tabular":False,"campaign_layout":True,"tags":["native campaign","experimental","geometry"],
        "hf_repo":"PINNeAPPle-Labs/"+ds.replace("_","-"),"repo_type":"dataset",
        "splits":{s:{"n":len(v),"description":"original grouped "+s+" designs"} for s,v in labels.items()},
        "split_rule":"Original geometry-group split: no shared groups between train, validation, locked.",
        "columns":cols,"files":data_files}
    dump(MANIFEST,model)
    print(name, len(rows), verdict, len(evidence), "original evidence members")


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("archives",nargs="+",type=Path)
    p.add_argument("--pr",required=True,type=int)
    p.add_argument("--source",required=True)
    p.add_argument("--checkpoint-sha256",required=True)
    p.add_argument("--library-version",required=True,help="verify from exact source commit pyproject.toml")
    a=p.parse_args()
    register(a.archives,a.pr,a.source,a.checkpoint_sha256,a.library_version)
