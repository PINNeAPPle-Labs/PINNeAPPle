"""Augment original pilot metadata without replacing or relaxing any original gate."""
import json,hashlib
from pathlib import Path
root=Path(__file__).resolve().parent
p=root/'evidence_public.json';e=json.loads(p.read_text());e['version']='0.1.1'
base=root/'refinement/manufacturing_fixture'
local=json.loads((base/'local/local_peak_audit.json').read_text())
e['sectors']['manufacturing_fixture']['local_peak_refinement']=local
e['sectors']['manufacturing_fixture']['peak_resolution_status']='REVIEW: sharp junction surface, integration-point and element-side nodal maxima still increase; fixed-location field substantially more stable.'
paths=[q for q in (base/'local').rglob('*') if q.is_file() and q.suffix in {'.json','.npz'}]
for sub in ('rounded_variant','rounded_top_variant'):
 for q in (base/sub).rglob('*'):
  if q.is_file() and q.suffix in {'.json','.npz','.step'} and 'raw_unscaled' not in q.name:
   if q.suffix=='.step' and not (q.parent/'step_audit.json').exists():continue
   paths.append(q)
paths+=list(base.glob('rounded_top_comparison.json'))
members={m['path']:m for m in e['members']}
for q in paths:
 key=str(q.relative_to(root));members[key]={'path':key,'size':q.stat().st_size,'sha256':hashlib.sha256(q.read_bytes()).hexdigest()}
e['members']=sorted(members.values(),key=lambda i:i['path'])
if (base/'rounded_top_comparison.json').exists():e['sectors']['manufacturing_fixture']['rounded_variant_comparison']=json.loads((base/'rounded_top_comparison.json').read_text())
p.write_text(json.dumps(e,indent=2))
