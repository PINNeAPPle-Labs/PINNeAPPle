"""Verify frozen manufacturing-pilot gates on new native outputs, not certification."""
from pathlib import Path
import hashlib,json,math,os
root=Path("results");protocol=json.loads(Path("pilot_protocol.json").read_text());rows=json.loads((root/"results.json").read_text())
limits=protocol["gates"];materials=protocol["observations_mm"]
assert len(rows)==9
gates=[]
for material,observed in materials.items():
    values=[x for x in rows if x["material"]==material]
    assert [x["mesh"] for x in values]==protocol["mesh_levels"]
    assert all(x["DIC_static_mm"]==observed for x in values)
    final=values[-1];first=values[-2]
    comparisons={"maximum_absolute_relative_experimental_error":abs(final["FE_static_mm"]/observed-1),
                 "finest_pair_max_relative_tip_displacement_change":abs(final["FE_static_mm"]-first["FE_static_mm"])/abs(final["FE_static_mm"])}
    for name in ("free_residual_relative","force_balance_relative","moment_balance_relative","work_balance_relative","quadrature_energy_relative"):
        comparisons[name]=max(abs(x[name]) for x in values)
    gates.append({"material":material,"measured_static_mm":observed,"fresh_native_mm":final["FE_static_mm"],
      "signed_error_pct":final["relative_error_pct"],"checks":[{"gate":k,"value":v,"limit":limits[k],"pass":math.isfinite(v) and v<=limits[k]} for k,v in comparisons.items()]})
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
core_source=Path(os.environ.get("PINNEAPPLE_CORE_SRC","src"))
solver_paths=["pinneapple_simulation/numerical_solvers/tet_fem.py","pinneapple_simulation/numerical_solvers/tet_elasticity.py","pinneapple_simulation/immersed/bcs.py","pinneapple_simulation/immersed/elasticity.py","pinneapple_simulation/immersed/assembly.py","pinneapple_simulation/immersed/heat.py","pinneapple_simulation/immersed/basis.py","pinneapple_simulation/immersed/geometry.py","pinneapple_simulation/immersed/grid.py","pinneapple_simulation/immersed/quadrature.py"]
sha={"src/"+relative:digest(core_source/relative) for relative in solver_paths}
assets={str(p):{"sha256":digest(p),"bytes":p.stat().st_size} for p in sorted(root.glob("*")) if p.is_file() and p.name not in {"pilot_evidence.json","blender_render.log","steel_native_raw.png"}}
report={"schema":"pinneapple.manufacturing-limited-pilot-evidence/1","protocol_commit":"4f9913b1368757ea8a6c50163842823686a7c2d6",
  "protocol_sha256":digest(Path("pilot_protocol.json")),"solver_source_sha256":sha,"artifacts":assets,
  "runtime":{"scope":"exact Core module source reconstructed dependency-light namespace; no full public package import or Studio worker replay",
             "numpy":__import__("numpy").__version__,"scipy":__import__("scipy").__version__},
  "runs":len(rows),"checks":gates,"passed_limited_screen":all(k["pass"] for m in gates for k in m["checks"]),
  "industrial_qualification":False,"experimental_uncertainty_available":False,"calibrated_uq":False,
  "mean_absolute_relative_error":sum(m["checks"][0]["value"] for m in gates)/3,
  "mean_absolute_error_mm":sum(abs(m["fresh_native_mm"]-m["measured_static_mm"]) for m in gates)/3}
(root/"pilot_evidence.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
print(json.dumps({k:v for k,v in report.items() if k not in ("artifacts","solver_source_sha256")},indent=2))

