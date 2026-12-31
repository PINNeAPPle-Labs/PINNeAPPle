"""Post hoc descriptive audit of already-opened prior holdouts. Not used for the new fit/selection."""
from pathlib import Path
import json,numpy as np
from scipy.spatial import cKDTree
base=Path('/tmp/industrial_fixture');r=json.load(open(base/'surrogate_report.json'));out=[]
for item in r['test']:
 p=base/item['path'];d=np.load(p/'fields.npz');x=d['nodes'];y=d['von_mises'];pr=d['predicted'];err=abs(y-pr);bc=np.logical_or(d['fixed'],d['loaded']);dist=cKDTree(x[bc]).query(x)[0];near=dist<7.;high=y>=np.quantile(y,.95)
 out.append({'id':item['id'],'near_bc_mae_mpa':float(err[near].mean()),'bulk_mae_mpa':float(err[~near].mean()),'hotspot_mae_mpa':float(err[high].mean()),'remaining_mae_mpa':float(err[~high].mean()),'global_mae_mpa':float(err.mean()),'near_bc_node_fraction':float(near.mean()),'hotspot_error_share_squared':float(np.sum(err[high]**2)/np.sum(err**2))})
report={'scope':'descriptive post-hoc prior test audit only; no use for new training, validation selection or thresholds','definition':'near_bc = within one prior nominal mesh cell (7mm) of fixed/load node; hotspot = upper 5% reference von Mises','rows':out,'mean_near_bc_mae':float(np.mean([x['near_bc_mae_mpa'] for x in out])),'mean_bulk_mae':float(np.mean([x['bulk_mae_mpa'] for x in out])),'mean_hotspot_mae':float(np.mean([x['hotspot_mae_mpa'] for x in out])),'mean_remaining_mae':float(np.mean([x['remaining_mae_mpa'] for x in out])),'mean_hotspot_squared_error_share':float(np.mean([x['hotspot_error_share_squared'] for x in out]))};Path('prior_error_diagnosis.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
