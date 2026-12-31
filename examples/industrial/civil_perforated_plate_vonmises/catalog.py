"""Create hash-bound study catalog candidate with numerical-only and industrial-scope TrustReports."""
import json,hashlib,platform,sys,os
from pathlib import Path
import numpy as np,scipy,sklearn,gmsh
from pinneapple_analysis.trust.trust_report import TrustReport, Check
from generate import ROOT,OUT,PARAMS,MIN,MAX
r=ROOT/"results"; c=ROOT/"catalog";c.mkdir(exist_ok=True)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
sp=json.loads((OUT/"splits.json").read_text())
ids=[i for v in sp.values() for i in v]
assert len(ids)==len(set(ids))==80 and sorted(ids)==list(range(80))
design=np.load(OUT/"design.npy");assert len(np.unique(design[:,:9],axis=0))==80
metas=[json.loads((OUT/f"case_{i:03d}.json").read_text()) for i in range(80)]
cells=sum(x["n_tets"] for x in metas);nodes=sum(x["n_nodes"] for x in metas)
worst_balance=max(x["balance"]["imbalance"] for x in metas)
worst_res=max(x["info"]["solve_residual"] for x in metas)
vol_error=max(abs(x["volume_m3"]-x["analytic_volume_m3"])/x["analytic_volume_m3"] for x in metas)
rr=json.loads((r/"report.json").read_text()); check=json.loads((ROOT/"refinement"/"independent_checks.json").read_text())
checks=[Check(**x) for x in rr["veriphysics"]["checagens"] if x["name"]!="refinement_validation"]
p=check["analytic_patch"]["relative_L2"]; l2=max(x["medium_fine_rel_L2"] for x in check["common_point_refinement"])
checks.extend([Check("analytic_affine_patch","supports" if p<1e-8 else "contradicts",critical=True,value=p,limit=1e-8),
               Check("three_mesh_levels_common_point_rel_L2","supports" if l2<.05 else "contradicts",value=l2,limit=.05),
               Check("CAD_volume_relative_error","supports" if vol_error<.002 else "contradicts",value=vol_error,limit=.002)])
num=TrustReport(checks,model="civil_perforated_plate_vonmises_mlp").to_dict()
# Industrial scope intentionally kept separate; threshold 60% coverage remains unchanged.
industrial=TrustReport([Check("numerical_research_gate","supports" if num["decisao"]=="APPROVED" else "contradicts"),
    Check("independent_real_strain_or_stress_data","not_run",critical=True,reason="No independent experiments"),
    Check("joint_contact_or_plastic_behavior","not_run",reason="Linear homogeneous small-strain model only"),
    Check("customer_geometry_and_mesh_qualification","not_run",reason="Only two-hole coupons studied")],
    model="civil_perforated_plate_vonmises_mlp_industrial_scope").to_dict()
(r/"trust_report_numerical.json").write_text(json.dumps(num,indent=2))
(r/"trust_report_industrial.json").write_text(json.dumps(industrial,indent=2))
audit={"geometries":len(ids),"node_count_total":nodes,"tet_count_total":cells,"force_balance_max":worst_balance,
       "linear_residual_max":worst_res,"analytic_volume_max_relative_error":vol_error,"group_counts":{k:len(v) for k,v in sp.items()},
       "geometry_param_rows_unique":True,"no_group_overlap":True,"native_files":json.loads((ROOT/"native_manifest.json").read_text()),
       "runtime":{"python":platform.python_version(),"numpy":np.__version__,"scipy":scipy.__version__,"sklearn":sklearn.__version__,"gmsh":gmsh.__version__,"machine":platform.machine(),"threads":1}}
(r/"data_audit.json").write_text(json.dumps(audit,indent=2))
members=[]
for path in sorted(OUT.iterdir()):
    if path.is_file() and path.suffix in {".npz",".json",".npy"}:
        members.append({"name":str(path.relative_to(ROOT)),"sha256":sha(path),"size":path.stat().st_size})
dataset={"schema":"pinneapple.campaign_evidence/1","name":"civil_perforated_plate_vonmises_fem_data","version":"0.1.0",
         "tier":"experimental","license":"apache-2.0","members":members,"count":80,"source_commit":audit["native_files"]["commit"],
         "evidence":"Computed finite-element labels using native TET10; no physical experiments.",
         "units":{"nodes":"m","center":"m","u":"m","vm":"Pa","boundary_vm":"Pa","stress_tensor":"Pa","volume":"m^3"},
         "splits":sp,"scope":"Two through holes only, tensile loading and fixed opposite face, isotropic small strain linear elastic"}
(c/"dataset_evidence.json").write_text(json.dumps(dataset,indent=2));data_hash=sha(c/"dataset_evidence.json")
metrics=rr["test"][rr["selected"]]
model={"name":"civil_perforated_plate_vonmises_mlp","version":"0.1.0","tier":"experimental",
       "task":"Civil manufacturing perforated support plate 3-D von Mises field","description":"Actual geometry-conditioned coordinate MLP; not a DeepONet, GNN, nor certified model.",
       "inputs":[{"name":n,"unit":"Pa" if n=="E_Pa" else "N" if n=="F_N" else "m" if n.endswith("_m") else "-"} for n in PARAMS]+[{"name":"query_xyz","unit":"m"}],
       "outputs":[{"name":"von_mises","unit":"Pa"}],"validity_range":{"geometry_and_operating":{k:[float(a),float(b)] for k,a,b in zip(PARAMS,MIN,MAX)},"topology":"two through-holes, L-W-T rectangular plate"},
       "architecture":"GeometryConditionedCoordinateMLP","architecture_config":{"hidden_layers":[96,96,64],"activation":"relu","input_scaling":"training-only StandardScaler","output_scaling":"F/(W*T)"},
       "training_config":{"epochs":75,"selected_epoch":rr["best_mlp_epoch"],"seed":217,"n_training_rows":rr["train_n"],"device":"CPU","seconds":rr["mlp_training_s"]},
       "data_lineage":{"dataset":dataset["name"],"source_commit":audit["native_files"]["commit"],"dataset_manifest_sha256":data_hash,
                       "checkpoint_sha256":sha(r/"implicit_mlp_weights.npz"),"environment":audit["runtime"],"split":{"geometry_ids":sp,"locked_used_for_selection":False}},
       "reference_source":"Native FEM numerical comparison; analytic patch and three mesh ladders, no experimental measurements.",
       "validation_metrics":{"validation/relative_l2":rr["validation"][rr["selected"]]["rel_l2_centroids"]["mean"],
                             "locked/relative_l2":metrics["rel_l2_centroids"]["mean"],"locked/mae_MPa":metrics["mae_MPa"]["mean"],
                             "locked/mean_peak_error":metrics["surface_peak_relative_error"]["mean"]},
       "known_limitations":["Not qualified for design safety, arbitrary geometry, contact, nonlinear deformation, material failure or extrapolation.",
                             "P2 stress queried at tetrahedron and face centers; reported peaks sampled away from end constraints, not certified maximum stress.",
                             "Numerical gate only; industrial TrustReport REVIEW. 10 test geometries; UQ coverage is limited empirical evidence."],
       "license":"apache-2.0","tags":["manufacturing","FEM","geometry-conditioned MLP","experimental","research-only"],
       "trust_report":industrial,"numerical_trust_report":num,
       "provenance":{"solver":"pinneapple_simulation.numerical_solvers.tet_fem","commit":audit["native_files"]["commit"],"seed":14523,"data_hash":"sha256:"+data_hash},
       "trust_override":{"reason":"FEM-only research model, independent industrial qualification not evaluated.","decision":industrial["decisao"]},
       "portable_checkpoint":"implicit_mlp_weights.npz","inference_entry_point":"predict.py"}
(c/"model_card.json").write_text(json.dumps(model,indent=2))
print(json.dumps(audit,indent=2));print("numerical",num["decisao"],"industrial",industrial["decisao"])
