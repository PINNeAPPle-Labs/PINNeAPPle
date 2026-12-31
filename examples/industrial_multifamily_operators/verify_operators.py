"""Guarded replay and actual masks; inherited exploratory thresholds not certification."""
import json,hashlib,numpy as np,torch
from pathlib import Path
from train_residual import read,cache_template,model_for,correction,predict,references
from families import FAMILY_BOUNDS
from pinneapple_analysis.trust.trust_report import Check,TrustReport
first=json.load(open('operators_report.json'));second=json.load(open('cycle2_report.json'));rows=json.load(open('cycle2_prepared_manifest.json'))['entries'];train=[read(r) for r in rows if r['status']=='SUCCESS' and r['split']=='train'];val=[read(r) for r in rows if r['status']=='SUCCESS' and r['split']=='validation'];test=[read(r) for r in rows if r['status']=='SUCCESS' and r['split']=='test'];choice=second['selected_template'];limits={}
for family in FAMILY_BOUNDS:
 d=[references(train,q,1)[0][0] for q in val if q[0]['family']==family];limits[family]=max(d) if d else None

def guard(query,train,limits):
 row,d=query;family=row['family'];
 if family not in FAMILY_BOUNDS or family not in {r['family'] for r,_ in train}:raise ValueError('unknown or excluded topology; require new CAD/FEM data')
 b=FAMILY_BOUNDS[family];p=d['params']
 if not np.isfinite(p).all() or np.any(p<b[:,0]) or np.any(p>b[:,1]):raise ValueError('outside validated family parameter envelope')
 dist=references(train,query,1)[0][0]
 if limits.get(family) is None or dist>limits[family]:raise ValueError('outside observed validation reference distance; run FEM')
 return dist
checks={};ood=[]
for entry in test:
 try:dist=guard(entry,train,limits);ood.append({'id':entry[0]['id'],'disposition':'research_screen','nearest_distance':dist})
 except ValueError as e:ood.append({'id':entry[0]['id'],'disposition':'REFUSE','reason':str(e)})
flange=next(t for t in test if t[0]['family']=='flange')
try:guard(flange,[x for x in train if x[0]['family']!='flange'],limits);checks['family_excluded_rejected']=False
except ValueError:checks['family_excluded_rejected']=True
r,d=test[0];bad={**d,'params':d['params'].copy()};bad['params'][0]=FAMILY_BOUNDS[r['family']][0,1]+1
try:guard((r,bad),train,limits);checks['outside_bounds_rejected']=False
except ValueError:checks['outside_bounds_rejected']=True
# Verify no predicted grid field exists in void; raw and residual FNO.
for tag,report,prepared in [('cycle1',first,json.load(open('prepared_manifest.json'))['entries']),('cycle2',second,rows)]:
 paths={x['id']:x['prepared'] for x in prepared if x['status']=='SUCCESS'};valid=True
 if tag=='cycle1':
  groups=[('full',first['full']['fno']['test']),('ood_family_flange',first['ood_family_flange']['fno']['test'])]
  for prefix,rr in groups:
   for a in rr:
    g=np.load(Path('predictions')/(prefix+'_fno_'+a['id']+'.npz'))['grid_prediction_mpa'];mask=np.load(paths[a['id']])['grid_mask'][0]>0;valid&=np.isnan(g[~mask]).all() and np.isfinite(g[mask]).all()
 else:
  for a in second['models']['fno']['test']:
   g=np.load(Path('cycle2_predictions')/('fno_'+a['id']+'.npz'))['grid_residual'];mask=np.load(paths[a['id']])['grid_mask'][0]>0;valid&=np.isnan(g[~mask]).all() and np.isfinite(g[mask]).all()
 checks[tag+'_void_mask_enforced']=bool(valid)
# exact checkpoint replay on one held-out geometry, same train reference database
q=test[0];cache_template(train,[q],choice);r,d=q
for name in ('deeponet','fno'):
 b=torch.load(Path('models')/('cycle2_residual_'+name+'.pt'),map_location='cpu',weights_only=False);m=model_for(name,d);m.load_state_dict(b['state_dict']);m.eval()
 with torch.no_grad():z,g=correction(m,name,d,b['stats']);p=predict(d,z,b['alpha'],b['stats'])
 true=np.load(Path('cycle2_predictions')/(name+'_'+r['id']+'.npz'))['predicted_mpa'];np.testing.assert_allclose(p,true,rtol=2e-6,atol=1e-5);checks[name+'_checkpoint_replay']=True
assert all(checks.values());report={'checks':checks,'known_family_validation_distance_limits':limits,'fresh_test_query_guard':ood,'explicit_ood_diagnostic_not_deployable':{'deeponet_l2':first['ood_family_flange']['deeponet']['mean_test_relative_l2'],'fno_l2':first['ood_family_flange']['fno']['mean_test_relative_l2']},'scope':'research numerical only; no certified critical use'};Path('operator_verification.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
# Inherited prior project research screen, no thresholds adjusted after new tests.
for name,rec in second['models'].items():
 ch=[]
 def gate(n,v,l,critical=True):ch.append(Check(n,'supports' if v<=l else 'contradicts',critical=critical,value=v,limit=l,source='actual fresh geometry test; inherited prior research threshold'))
 gate('Mean relative field L2',rec['mean_relative_l2'],.25);gate('Mean peak error',rec['mean_peak_relative_error'],.2);gate('Worst shape relative L2',max(x['relative_l2'] for x in rec['test']),.4);gate('Worst peak error',max(x['peak_relative_error'] for x in rec['test']),.35);gate('Improvement vs same-family template',rec['mean_relative_l2'],second['baseline_mean_relative_l2'],False);ch.append(Check('Masked void and checkpoint replay / OOD guard','supports',critical=True));ch.append(Check('Independent physical measurement','not_run',critical=True));ch.append(Check('Manufacturing/contact/fatigue validation','not_run',reason='nominal traction and supports only'));tr=TrustReport(ch,min_coverage=1.,min_score=.8,model='Civil multi-family residual '+name);Path('veriphysics_'+name+'.json').write_text(json.dumps(tr.to_dict(),indent=2));print(name,tr.decisao,tr.score,tr.cobertura)
