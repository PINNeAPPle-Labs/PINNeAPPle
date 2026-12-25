"""Import authorized native research artifacts, retaining exact bytes, hashes, splits and rejected verdicts."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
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


def spec(p, assets=ASSETS, *, staged=False):
    size = p.stat().st_size
    if size >= 2_000_000 and not staged:
        raise ValueError("file exceeds bundle limit; stage for approved official Hub upload")
    info = {"sha256": sha_file(p), "size": size}
    if not staged:
        info["bundled"] = p.relative_to(assets).as_posix()
    return info


def sha_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


class ArchiveMembers:
    """Lazy member access avoids loading multi-hundred-MB raw solver archives simultaneously."""

    def __init__(self):
        self.members = {}
        self.handles = []
        self.overlay_selections = []

    def __contains__(self, key):
        return key in self.members

    def __iter__(self):
        return iter(self.members)

    def __getitem__(self, key):
        z, info = self.members[key]
        return z.read(info)

    def close(self):
        for z in self.handles:
            z.close()
        self.handles.clear()

    def __del__(self):
        self.close()


def read_archives(*paths, archive_prefix=None, verified_native_overlay=False, allow_snapshot_status_conflicts=False):
    out = ArchiveMembers()
    expected_native = {}
    for archive_no, path in enumerate(paths):
        z = zipfile.ZipFile(path)
        out.handles.append(z)
        roots = [n.removesuffix("industrial_summary.json") for n in z.namelist()
                 if n.endswith("industrial_summary.json")]
        if archive_prefix and roots:
            if archive_prefix not in roots:
                raise ValueError("selected campaign root not present in source archive")
            prefix = archive_prefix
        elif archive_prefix and not roots and any(
                n.startswith(archive_prefix) for n in z.namelist()):
            # Supplemental native-only split archive may retain the explicitly
            # selected campaign root but lack its own industrial_summary.
            prefix = archive_prefix
        elif len(roots) > 1:
            raise ValueError("multiple campaign roots; select an explicit archive prefix")
        else:
            prefix = roots[0] if roots else ""
        for i in z.infolist():
            if archive_prefix and roots and not i.filename.startswith(prefix):
                continue
            if i.is_dir():
                continue
            p = Path(i.filename)
            if p.is_absolute() or ".." in p.parts:
                raise ValueError("unsafe archive path")
            n = p.as_posix().removeprefix(prefix) if prefix else p.as_posix()
            if verified_native_overlay and archive_no > 0 and not n.startswith("native/"):
                continue
            if n in out and out[n] != z.read(i):
                if allow_snapshot_status_conflicts and n in {"pipeline_status.json", "configuration.json"}:
                    # Only run status and training-epoch configuration snapshots are
                    # eligible. Geometry/problem or other pipeline changes fail closed.
                    if n == "configuration.json":
                        before, incoming = json.loads(out[n]), json.loads(z.read(i))
                        for cfg in (before, incoming):
                            cfg.pop("recovery_note", None)
                            cfg.get("pipeline", {}).pop("epochs", None)
                        if before != incoming:
                            raise ValueError("configuration differs beyond recorded recovery note and training epochs")
                    snapshot = f"source_snapshots/archive_{archive_no:03d}/{n}"
                    out.members[snapshot] = (z, i)
                    out.overlay_selections.append({"name": n, "kept_source_sha256": sha(out[n]),
                                                  "supplemental_snapshot_sha256": sha(z.read(i)),
                                                  "supplemental_snapshot_name": snapshot,
                                                  "reason": "distinct run/training configuration snapshot; scientific fields untouched"})
                    continue
                if not verified_native_overlay or n not in expected_native:
                    raise ValueError(f"conflicting artifact: {n}")
                original_sha, incoming_sha = sha(out[n]), sha(z.read(i))
                want = expected_native[n]
                if original_sha == want:
                    out.overlay_selections.append({"name": n, "kept_manifest_sha256": want,
                                                   "superseded_source_sha256": incoming_sha})
                    continue
                if incoming_sha != want:
                    raise ValueError("neither conflicting byte sequence matches the final native manifest")
                out.overlay_selections.append({"name": n, "kept_manifest_sha256": want,
                                               "superseded_source_sha256": original_sha})
            out.members[n] = (z, i)
        if verified_native_overlay and archive_no == 0:
            if "native_manifest.json" not in out:
                raise ValueError("verified overlay requires final manifest in the first source archive")
            native = json.loads(out["native_manifest.json"])
            expected_native = {row["native_dir"]+"/"+fn:spec["sha256"]
                               for row in native["cases"].values() for fn,spec in row["files"].items()}
    return out


def register(archives, pr, source, expected, library_version, expected_archive=None, stage_dir=None,
             archive_prefix=None, name_suffix=None, verified_native_overlay=False, recovery_summary=None, allow_snapshot_status_conflicts=False, direct_compact_budget=None):
    if not re.fullmatch(r"[0-9a-f]{40}", source) or not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise ValueError("exact source commit and checkpoint SHA-256 required")
    staged = stage_dir is not None
    assets = stage_dir / "assets" if staged else ASSETS
    manifest_path = stage_dir / "manifest.fragment.json" if staged else MANIFEST

    def file_spec(path):
        return spec(path, assets, staged=staged)
    expected_archives = ([expected_archive] if isinstance(expected_archive, str) else expected_archive) or []
    if expected_archives and (len(archives) != len(expected_archives) or
                              any(sha_file(p) != h for p, h in zip(archives, expected_archives, strict=True))):
        raise ValueError("public source-archive SHA-256 mismatch")
    a = read_archives(*archives, archive_prefix=archive_prefix, verified_native_overlay=verified_native_overlay,
                      allow_snapshot_status_conflicts=allow_snapshot_status_conflicts)
    card = json.loads(a["model/card.json"])
    if recovery_summary:
        if Path(recovery_summary).name != recovery_summary:
            raise ValueError("recovery summary must be an explicit archive-root filename")
        recovery = json.loads(a[recovery_summary])
        if recovery["checkpoint_sha256"] != expected or recovery["production_approved"]:
            raise ValueError("recovery summary checkpoint or research status disagrees")
        # Normalize only descriptive metadata from exact archived recovery summary and model
        # card; do not fabricate simulation bytes, labels, an independent report or an
        # industrial_summary.json. The original recovery summary remains source evidence.
        summary = {**recovery, "field_names": card["family"]["field_names"],
                   "field_units": card["family"]["field_units"], "model_parameters": card["model"]["parameters"],
                   "limits": recovery["limitations"], "uq_note": card["ensemble_spread"]["note"],
                   "locked_veriphysics": recovery["veriphysics"]}
    else:
        summary = json.loads(a["industrial_summary.json"])
    report = json.loads(a["locked_veriphysics.json"])
    linked_report = json.loads(a["model/industrial_veriphysics.json"])
    if linked_report["sha256"] != sha(a["locked_veriphysics.json"]) or linked_report["verdict"] != report["verdict"]:
        raise ValueError("locked report pointer/hash/verdict mismatch")
    nm = json.loads(a["native_manifest.json"])
    required_native = set()
    verified_native = {}
    for row in nm["cases"].values():
        for filename, expected_file in row["files"].items():
            key = row["native_dir"] + "/" + filename
            raw = a[key]
            if sha(raw) != expected_file["sha256"] or len(raw) != expected_file["bytes"]:
                raise ValueError("campaign consistency or original hash validation failed")
            del raw
            required_native.add(key)
            verified_native[key] = {"name":key,"sha256":expected_file["sha256"],"size":expected_file["bytes"]}
    dm = json.loads(a["dataset/manifest.json"])
    checkpoint = a["model/model.pt"]
    if not (sha(checkpoint) == expected):
        raise ValueError("campaign consistency or original hash validation failed")
    if not (sha(a["dataset/manifest.json"]) == summary["dataset"]["dataset_manifest_sha256"]):
        raise ValueError("campaign consistency or original hash validation failed")
    if not (card["family"]["name"] == summary["case"]):
        raise ValueError("campaign consistency or original hash validation failed")
    verdict = report["verdict"]
    original_summary_verdict = summary.get("locked_veriphysics", {}).get("verdict")
    if verdict not in {"REJECT", "REVIEW"}:
        raise ValueError("only unqualified original locked reports may be registered here")
    if not (not summary["production_approved"]):
        raise ValueError("campaign consistency or original hash validation failed")
    payload = torch.load(io.BytesIO(checkpoint), map_location="cpu", weights_only=True)
    if not (payload["config"] == card["model"]["config"]):
        raise ValueError("campaign consistency or original hash validation failed")
    name = "campaign_" + summary["case"]
    if name_suffix:
        if not re.fullmatch(r"[a-z0-9_]+", name_suffix):
            raise ValueError("invalid campaign variant suffix")
        name += "_" + name_suffix
    ds = name + "_data"
    model_dir = assets / "models" / name
    data_dir = assets / "datasets" / ds
    model_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    model = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"models": {}, "datasets": {}}
    if not (name not in model["models"] and ds not in model["datasets"]):
        raise ValueError("campaign consistency or original hash validation failed")
    rows = {r["label"]: r for r in dm["designs"]}
    labels = summary["split"]["labels"]
    if not (set(labels) == {"train", "validation", "locked"}):
        raise ValueError("campaign consistency or original hash validation failed")
    if not (set().union(*map(set, labels.values())) == set(rows)):
        raise ValueError("campaign consistency or original hash validation failed")
    if not (sum(map(len, labels.values())) == len(rows)):
        raise ValueError("campaign consistency or original hash validation failed")
    if not (set(nm["cases"]) == set(rows)):
        raise ValueError("campaign consistency or original hash validation failed")
    groups = [{rows[label]["geometry_id"] for label in v} for v in labels.values()]
    if not (not any(g & h for i, g in enumerate(groups) for h in groups[i+1:])):
        raise ValueError("campaign consistency or original hash validation failed")
    data_files = {}
    cols = {}
    for split, ls in labels.items():
        arrays = []
        for label in ls:
            r = rows[label]
            raw = a["dataset/" + r["file"]]
            if not (sha(raw) == r["sha256"]):
                raise ValueError("campaign consistency or original hash validation failed")
            with np.load(io.BytesIO(raw), allow_pickle=False) as z:
                arrays.append({k: z[k] for k in z.files})
        out = {"label": np.asarray(ls), "geometry_id": np.asarray([rows[label]["geometry_id"] for label in ls]),
               "conditioning": np.stack([v["params"] for v in arrays]),
               "point_offsets": np.r_[0, np.cumsum([len(v["points"]) for v in arrays])],
               "query_offsets": np.r_[0, np.cumsum([len(v["query"]) for v in arrays])]}
        for k in ("points", "normals", "query", "target", "local"):
            if all(k in v for v in arrays):
                out[k] = np.concatenate([v[k] for v in arrays])
        if not (all(np.isfinite(v).all() for k, v in out.items() if k != "label")):
            raise ValueError("campaign consistency or original hash validation failed")
        desc = {"label": "original design label", "geometry_id": "original geometry group",
                "conditioning": "original normalized vector", "point_offsets": "offsets in geometry/normal arrays",
                "query_offsets": "offsets in query/target/local arrays", "points": "normalized geometry coordinates",
                "normals": "original normals", "query": "normalized query coordinates",
                "target": "original native normalized target", "local": "cached neighborhood features"}
        cols.update({k: {"unit": "-", "dtype": str(v.dtype), "description": desc[k]} for k, v in out.items()})
        p = data_dir / f"{split}.npz"
        np.savez_compressed(p, **{f"{split}__{k}": v for k, v in out.items()})
        data_files[p.name] = file_spec(p)
    # Keep exact bytes; bounded archives avoid large individual repository blobs.
    evidence, pending, omitted, blockers = [], [], [], []
    def flush():
        if not pending:
            return
        archive = data_dir / f"evidence-{len(data_files)-3:02d}.zip"
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
            for n, raw in pending:
                zi = zipfile.ZipInfo(n, date_time=(2026, 1, 1, 0, 0, 0))
                zi.compress_type = zipfile.ZIP_DEFLATED
                z.writestr(zi, raw)
                evidence.append({"name": n, "archive": archive.name, "sha256": sha(raw), "size": len(raw)})
        data_files[archive.name] = file_spec(archive)
        pending.clear()
    compact_omitted = []
    compact_scope = None
    direct_specs = {}
    selected_names = None
    if direct_compact_budget is not None:
        if not staged or direct_compact_budget < 1:
            raise ValueError("positive direct compact budget and private source stage required")
        from compact_campaign_stage import priority, priority_key
        for n in sorted(a):
            allowed = (n in required_native or (n.endswith((".npz", ".json", ".csv", ".txt", ".log", ".msh", ".vtu",
                       ".vtk", ".stp", ".step", ".obj", ".stl", ".ply")) and
                       (n.startswith(("native/", "dataset/", "model/", "locked_predictions/", "study/", "convergence/", "convergence_scaled/", "inverse/", "inverse_final/", "source_snapshots/"))
                        or "/" not in n)))
            if allowed:
                if n in verified_native:
                    direct_specs[n]=verified_native[n]
                else:
                    raw=a[n]
                    direct_specs[n]={"name":n,"sha256":sha(raw),"size":len(raw)}
        selected_names=set()
        total=0
        for n in sorted(direct_specs,key=lambda x:priority_key(x,True)):
            fs=direct_specs[n]
            if priority(n)==6 or total+fs["size"]>direct_compact_budget:
                if priority(n)==0:
                    raise ValueError("mandatory original metadata exceeds budget")
                compact_omitted.append({**fs,"reason":"full original source archived privately; direct compact omitted"})
            else:
                selected_names.add(n)
                total+=fs["size"]
    for n in sorted(a):
        allowed = (n in required_native or (n.endswith((".npz", ".json", ".csv", ".txt", ".log", ".msh", ".vtu",
                   ".vtk", ".stp", ".step", ".obj", ".stl", ".ply")) and
                   (n.startswith(("native/", "dataset/", "model/", "locked_predictions/", "study/", "convergence/", "convergence_scaled/", "inverse/", "inverse_final/", "source_snapshots/"))
                    or "/" not in n)))
        if allowed and (selected_names is None or n in selected_names):
            raw = a[n]
            if n in direct_specs and (sha(raw)!=direct_specs[n]["sha256"] or len(raw)!=direct_specs[n]["size"]):
                raise ValueError("selected original source member digest mismatch")
            if any(
                marker in raw for marker in (b"/workspace/", b"/home/agent/", b"/opt/codex", b"libfile_", b"HF_TOKEN",
                                              b"Authorization:", b"ghp_")):
                if n in required_native:
                    if not staged:
                        raise ValueError("required raw native file contains a non-public runtime locator; stage privately")
                    blockers.append({"name": n, "reason": "original solver log contains a runtime-local locator; review/redact before public upload"})
                else:
                    omitted.append({"name": n, "sha256": sha(raw), "reason": "runtime-local locator, not distributed"})
                    if selected_names is not None:
                        compact_omitted.append({**direct_specs[n],"reason":"private original runtime locator"})
                    continue
            if sum(len(b) for _, b in pending) + len(raw) > 650_000:
                flush()
            pending.append((n, raw))
    if direct_compact_budget is not None:
        compact_scope={"kind":"compact_original_evidence_direct","original_member_count":len(direct_specs),"distributed_member_count":len(direct_specs)-len(compact_omitted),"private_staged_member_count":len(compact_omitted),"private_staged_member_bytes":sum(x["size"] for x in compact_omitted),"original_byte_budget":direct_compact_budget,"full_original_evidence_available":False,"raw_originals_retained_privately":True}
    flush()
    p = data_dir / "evidence.json"
    dump(p, {"schema": "pinneapple.campaign_evidence/1", "members": evidence,
             "checkpoint_sha256": expected, "source_commit": source, "source_pr": f"{REPO}/pull/{pr}",
             "source_archives": [{"sha256": sha_file(p), "size": p.stat().st_size} for p in archives],
             "source_archive_verified_public_sha256": expected_archives[0] if len(expected_archives) == 1 else None,
             "source_archives_verified_public_sha256": expected_archives, "archive_prefix": archive_prefix,
             "original_summary_verdict": original_summary_verdict, "original_recovery_summary": recovery_summary,
             "omitted": omitted,
             **({"compact_distribution":compact_scope,"compact_omitted_members":compact_omitted} if compact_scope else {}),
             "verified_native_overlay_selections": a.overlay_selections,
             "publication_blockers": blockers,
             "verdict": verdict})
    data_files[p.name] = file_spec(p)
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
    if not (tr.decisao == verdict):
        raise ValueError("campaign consistency or original hash validation failed")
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
                                                  **({"wall_time_s":card["training"]["seconds"]} if "seconds" in card["training"] else {})},
         "data_lineage":{"dataset":ds,"source_commit":source,"source_pr":source_pr,"runtime_commit":card["commit"],
                         "checkpoint_sha256":expected,"dataset_manifest_sha256":summary["dataset"]["dataset_manifest_sha256"],
                         **({"environment":card["environment"]} if "environment" in card else
                            {"environment_note":"Training runtime environment was not recorded in recovered source card"}),
                         "split":summary["split"],
                         "archive_prefix":archive_prefix,"original_summary_verdict":original_summary_verdict},
         "reference_source":"Original held-out numerical labels, not independent experimental measurements",
         "validation_metrics":metrics,"known_limitations":[summary.get("limits", card["family"]["reference"].get("provenance", "See original archived case metadata")),
                         summary.get("uq_note", (card.get("ensemble_spread") or {}).get("note", "Uncertainty qualification not recorded in recovered source metadata")),
                         *([summary["recovery"]] if isinstance(summary.get("recovery"), str) else []),
                         "Original VeriPhysics "+verdict+"; no production approval"],
         "license":"apache-2.0","tags":["LPM","native campaign","experimental","research-only"],"citation":source_pr,
         "trust_report":tr.to_dict(),
         "pinneapple_version":library_version,
         "provenance":{"solver":"LargePhysicsModel","library_version":library_version,
                       "seed":card["training"]["seed"],"data_hash":"sha256:"+summary["dataset"]["dataset_manifest_sha256"],
                       "commit":source,"runtime_commit":card["commit"]},
         "trust_override":{"reason":"Experimental research artifact only; original verdict preserved, no deployment approval.",
                           "by":"scripts/zoo/import_campaign.py","decision":verdict,"at":card.get("created_at", "")}})
    model["models"][name] = {**meta,"adapter":"lpm_campaign","tier":"experimental",
        "group":"native research campaigns","dataset":ds,"task":card["family"]["title"],
        "tags":["native campaign","experimental","LPM"],"guard_metrics":["locked/relative_l2"],
        "card_tolerance":.001,"trust_decision":verdict,"production_approved":False,
        "hf_repo":"PINNeAPPle-Labs/"+name.replace("_","-"),"repo_type":"model",
        "files":{p.name:file_spec(p) for p in model_dir.iterdir()}}
    model["datasets"][ds] = {**meta,"title":card["family"]["title"]+" original native data",
        "description":"Exact original normalized arrays, native evidence and grouped splits; research only.",
        "license":"apache-2.0","source":source_pr,"citation":source_pr,"verification":"Native numerical evidence, not independently qualified",
        "experimental":True,"tabular":False,"campaign_layout":True,"publication_blockers":blockers,"tags":["native campaign","experimental","geometry"],
        "hf_repo":"PINNeAPPle-Labs/"+ds.replace("_","-"),"repo_type":"dataset",
        "splits":{s:{"n":len(v),"description":"original grouped "+s+" designs"} for s,v in labels.items()},
        "split_rule":"Original geometry-group split: no shared groups between train, validation, locked.",
        "columns":cols,"files":data_files, **({"native_evidence_scope":compact_scope} if compact_scope else {})}
    dump(manifest_path,model)
    a.close()
    print(name, len(rows), verdict, len(evidence), "original evidence members")


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("archives",nargs="+",type=Path)
    p.add_argument("--pr",required=True,type=int)
    p.add_argument("--source",required=True)
    p.add_argument("--checkpoint-sha256",required=True)
    p.add_argument("--library-version",required=True,help="verify from exact source commit pyproject.toml")
    p.add_argument("--source-archive-sha256", action="append", help="public source archive SHA; repeat in source archive order")
    p.add_argument("--stage-only-dir", type=Path, help="write verified files and unpublished manifest fragment outside the package")
    p.add_argument("--archive-prefix", help="select exactly one run root from a multi-campaign archive (with trailing /)")
    p.add_argument("--name-suffix", help="distinguish an independent smoke/expanded/seed checkpoint")
    p.add_argument("--verified-native-overlay",action="store_true",
                   help="choose conflicting native byte sequence only when exact final native-manifest digest matches")
    p.add_argument("--recovery-summary",help="explicit original archive-root recovery summary for legacy recovered campaign")
    p.add_argument("--allow-snapshot-status-conflicts",action="store_true",
                   help="explicitly record a conflicting pipeline status snapshot rather than override scientific data")
    a=p.parse_args()
    register(a.archives,a.pr,a.source,a.checkpoint_sha256,a.library_version,a.source_archive_sha256,a.stage_only_dir,
             a.archive_prefix,a.name_suffix,a.verified_native_overlay,a.recovery_summary,a.allow_snapshot_status_conflicts)
