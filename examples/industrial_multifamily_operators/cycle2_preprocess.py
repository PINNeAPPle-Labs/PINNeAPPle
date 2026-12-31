import json,time
from pathlib import Path
import numpy as np
from preprocess import prepare
old={r['id']:r for r in json.load(open('prepared_manifest.json'))['entries']};rows=[];manifest=json.load(open('cycle2_manifest.json'))['entries']
for row in manifest:
 if row['status']!='SUCCESS':continue
 if row['id'] in old:
  assert row['split']!='test';rows.append(old[row['id']]);continue
 try:
  d=prepare(row,32);out=Path('prepared')/(row['id']+'.npz');np.savez_compressed(out,**d);r={'id':row['id'],'family':row['family'],'split':row['split'],'path':row['path'],'prepared':str(out),'status':'SUCCESS','nodes':len(d['stress_mpa']),'solid_grid_cells':int(d['grid_mask'].sum()),'oracle_mapping_l2':float(d['oracle_mapping_l2']),'voxel_volume_relative_error':float(d['voxel_volume_relative_error'])};rows.append(r);print(row['id'],r['status'],r['oracle_mapping_l2'],flush=True)
 except Exception as e:rows.append({'id':row['id'],'family':row['family'],'split':row['split'],'status':'FAILED_PREPROCESS','error':repr(e)})
Path('cycle2_prepared_manifest.json').write_text(json.dumps({'grid':32,'first_cycle_test_excluded':True,'entries':rows},indent=2))
