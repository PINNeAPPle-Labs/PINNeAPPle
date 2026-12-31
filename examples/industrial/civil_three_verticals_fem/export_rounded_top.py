"""Roundtrip physical-mm CAD for both top-only fillet meshes; select by geometric criteria."""
import json
import numpy as np
import gmsh
from refine_local_fixture import *
folds=sorted((dest.parent/'rounded_top_variant').glob('level_*'))
for f in folds:
 if not (f/'report.json').exists():continue
 meta=json.loads((f/'report.json').read_text())
 gmsh.initialize();gmsh.option.setNumber('General.Terminal',0);gmsh.model.add('physical_mm')
 try:
  v=original_geometry(sector,p,unit_scale=1000)(gmsh);o=gmsh.model.occ;edges=[]
  for d,t in gmsh.model.getEntities(1):
   bb=np.array(o.getBoundingBox(d,t))/1000
   if gmsh.model.getType(d,t)=='Circle' and abs(bb[2]-z)<1e-6 and abs(bb[5]-z)<1e-6 and abs(.5*(bb[0]+bb[3])-cx)<R+.002 and abs(.5*(bb[1]+bb[4])-cy)<R+.002:
    edges.append(t)
  assert len(edges)==5
  out=o.fillet([v],edges,[1.5]);o.synchronize();assert len(out)==1
  gmsh.write(str(f/'part.step'))
 finally:gmsh.finalize()
 gmsh.initialize();gmsh.option.setNumber('General.Terminal',0);gmsh.model.add('audit')
 try:
  o=gmsh.model.occ;o.importShapes(str(f/'part.step'));o.synchronize();ss=gmsh.model.getEntities(3);vol=sum(o.getMass(*d) for d in ss)*1e-9
 finally:gmsh.finalize()
 err=abs(vol-meta['CAD_volume_m3'])/meta['CAD_volume_m3'];assert len(ss)==1 and err<1e-5
 (f/'step_audit.json').write_text(json.dumps({'volume_m3':vol,'relative_volume_vs_native_FEM_CAD':err,'physical_units':'mm','recovered_export':'Selected geometrically equivalent top seam curves; CAD tags differ under scale'},indent=2));print('PASS',f,err)
