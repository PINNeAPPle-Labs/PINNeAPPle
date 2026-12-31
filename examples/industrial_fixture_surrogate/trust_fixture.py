"""Actual VeriPhysics TrustReport; declared research thresholds frozen before fitting."""
import json
from pathlib import Path
from pinneapple_analysis.trust.trust_report import Check,TrustReport
s=json.load(open('surrogate_report.json'));v=json.load(open('verification_report.json'));t=json.load(open('research_gates.json'));checks=[]
def gate(name,value,limit,critical=True,reason=''):
 checks.append(Check(name,'supports' if value<=limit else 'contradicts',critical=critical,value=value,limit=limit,source='measured numerical research study',reason=reason))
gate('Native FEM free-DOF equilibrium',v['max_relative_free_residual'],t['max_free_residual']);gate('Native load/reaction force balance',v['max_force_balance_relative'],t['max_force_balance_relative']);gate('CAD versus mesh volume agreement',v['max_relative_volume_error'],t['max_cad_mesh_volume_relative']);gate('Held-out geometry mean stress relative L2',s['mean_test_relative_l2'],t['mean_test_relative_l2']);gate('Held-out worst shape stress relative L2',max(x['model']['relative_l2'] for x in s['test']),t['max_individual_test_relative_l2']);gate('Held-out mean peak stress relative error',s['mean_test_peak_relative_error'],t['mean_test_peak_relative_error']);gate('Held-out worst peak stress relative error',max(x['model']['peak_relative_error'] for x in s['test']),t['max_individual_test_peak_relative_error']);gate('Relative L2 versus nearest geometry interpolation',s['mean_test_relative_l2'],s['mean_baseline_relative_l2'],False)
checks.append(Check('Guarded inference replay / OOD and CAD hash rejection','supports' if all(v['checks'].values()) else 'contradicts',critical=True,source='actual automated replay'))
for root in [Path('preview'),*[Path(x['path']) for x in s['test']]]:
 p=root/'refinement.json'
 if p.exists():
  r=json.loads(p.read_text())['rows'][-1];gate('Mesh refinement displacement '+root.name,r['relative_previous_mesh_load_displacement_change'],t['mesh_displacement_relative_change_limit'],False);gate('Mesh refinement peak nodal stress '+root.name,r['relative_previous_mesh_peak_nodal_change'],t['mesh_peak_relative_change_limit'],False,'Sharp rib roots and clamp idealizations may have singular response; no contact/preload.')
checks.extend([Check('Independent physical experiment','not_run',critical=True,reason='No measured fixture stress/displacement supplied'),Check('Manufacturing, fatigue, bolt contact and preload','not_run',reason='Nominal clamped washer / bore traction only')]);r=TrustReport(checks,min_coverage=1.,min_score=.8,model='Industrial equipment fixture geometry-conditioned stress surrogate');Path('veriphysics.json').write_text(json.dumps(r.to_dict(),indent=2));Path('veriphysics.md').write_text(r.to_markdown());print(r.decisao,r.score,r.cobertura)
