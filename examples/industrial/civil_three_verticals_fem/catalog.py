import json,hashlib,platform
from pathlib import Path
import numpy as np
from pinneapple_analysis.trust.trust_report import TrustReport,Check
from generate import ROOT,OUT,SECTORS
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
records={};members=[]
for sector in SECTORS:
    rows=[json.loads(x.read_text()) for x in sorted((OUT/sector).glob("case_*/report.json"))]
    ids=[r["case_id"] for r in rows];assert ids==list(range(6))
    split=json.loads((OUT/sector/"splits.json").read_text());assert sorted(i for v in split.values() for i in v)==ids
    data=np.load(OUT/sector/"design.npy");assert len(np.unique(data,axis=0))==6
    ref=ROOT/"refinement"/sector/"comparison.json"
    comp=json.loads(ref.read_text()) if ref.exists() else None
    maxbalance=max(r["balance"]["imbalance"] for r in rows);maxload=max(r["expected_net_load_relative_error"] for r in rows)
    maxvol=max(r["CAD_volume_relative_error"] for r in rows)
    checks=[Check("all_accept_valid_jacobians","supports" if all(r["min_sampled_p2_jacobian"]>0 for r in rows) else "contradicts",critical=True),
            Check("force_balance","supports" if maxbalance<1e-8 else "contradicts",critical=True,value=maxbalance,limit=1e-8),
            Check("independent_load_resultant","supports" if maxload<.01 else "contradicts",critical=True,value=maxload,limit=.01),
            Check("CAD_volume_match","supports" if maxvol<.001 else "contradicts",critical=True,value=maxvol,limit=.001),
            Check("common_point_refinement","not_run",reason="Pending") if comp is None else
            Check("common_point_refinement","supports" if comp["common_rel_L2"]<.05 else "contradicts",value=comp["common_rel_L2"],limit=.05),
            Check("experimental_measurement","not_run",critical=True,reason="Native numerical examples; no experimental material stress"),
            Check("contact_fatigue_plasticity","not_run",reason="Small strain linear elasticity only")]
    tr=TrustReport(checks,model=sector).to_dict()
    # Separate industrial gate preserves absence of field experiments.
    ind=TrustReport([Check("numerical_geometry_checks","supports"),Check("experimental_field_validation","not_run",critical=True),
                     Check("design_qualification","not_run",critical=True),Check("nonlinear_and_contact","not_run")],model=sector+"_industrial").to_dict()
    records[sector]={"cases":6,"geometry_split":split,"tet_count":sum(r["tetrahedra"] for r in rows),
                     "node_count":sum(r["nodes"] for r in rows),"peak_roi_MPa":[min(r["roi_peak_surface_MPa"] for r in rows),max(r["roi_peak_surface_MPa"] for r in rows)],
                     "displacement_mm":[min(r["max_displacement_mm"] for r in rows),max(r["max_displacement_mm"] for r in rows)],
                     "max_balance":maxbalance,"max_load_error":maxload,"max_CAD_volume_error":maxvol,
                     "failed_mesh_attempts":len(list((OUT/sector).glob("case_*/failed_*.json"))),
                     "refinement":comp,"numerical_veriphysics":tr,"industrial_veriphysics":ind}
for p in sorted(OUT.rglob("*")):
    if p.is_file() and p.suffix in {".npz",".npy",".json",".step"}:members.append({"path":str(p.relative_to(ROOT)),"size":p.stat().st_size,"sha256":sha(p)})
for p in sorted((ROOT/"refinement").rglob("*")):
    if p.is_file() and p.suffix in {".npz",".json",".step"}:members.append({"path":str(p.relative_to(ROOT)),"size":p.stat().st_size,"sha256":sha(p)})
report={"source_commit":"87eb6da50e2636f6d14485bc57d19c6045f6b37a","solver":"pinneapple_simulation.numerical_solvers.tet_fem.solve_elasticity",
        "dataset_name":"civil_industrial_three_verticals_native_fem","version":"0.1.0","tier":"experimental",
        "license":"Apache-2.0","training":"no new neural model trained; frozen geometry IDs for future model work only (4/1/1 per family is a pilot, more data needed)",
        "scope":"Civil oil piping, machine fixture, conveyor crossmember; numerical linear elastic material, nominal loading, no experimental structural qualification",
        "units":{"coordinates":"m","displacement":"m","stress_tensor":"Pa","vm":"Pa","volume":"m^3","step":"part.step = physical millimetres verified by roundtrip; raw_unscaled_diagnostic.step = invalid raw export retained only for diagnostics"},
        "sectors":records,"members":members}
(ROOT/"catalog.json").write_text(json.dumps(report,indent=2));print(json.dumps(records,indent=2))
