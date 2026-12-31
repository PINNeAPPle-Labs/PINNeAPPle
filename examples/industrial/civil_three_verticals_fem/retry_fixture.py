import json,numpy as np
from generate import solve,ROOT,OUT
name='manufacturing_fixture';p=np.load(OUT/name/'design.npy')[0];folder=OUT/name/'case_00';h=.01066
try:
 m=solve(name,p,h,folder,high_order_optimize=True);m.update(case_id=0,attempt=3)
 (folder/'report.json').write_text(json.dumps(m,indent=2));print('PASS',name,0,m['tetrahedra'],m['roi_peak_surface_MPa'],flush=True)
except Exception as e:
 (folder/'failed_3.json').write_text(json.dumps({'h':h,'high_order_optimize':True,'error':repr(e)},indent=2));raise
