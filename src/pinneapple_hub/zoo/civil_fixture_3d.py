"""Direct, opt-in research catalog for generated civil industrial fixture FEM/surrogates.

Not part of the verified/approved zoo. All models retain REVIEW/REJECT status.
No downloaded Python, pickle, joblib or untrusted archive extraction is performed.
"""
from __future__ import annotations
from pathlib import Path
import hashlib,io,json,zipfile
import numpy as np
ROOT=Path(__file__).resolve().parent
DATASET=ROOT/'assets/datasets/civil_fixture_3d_fem_data'
MODELS=ROOT/'assets/models/civil_fixture_3d_surrogates'
SCOPE='Research-only numerical FEM approximations; no independent physical qualification or critical design use.'

def _sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def _checked(root,name,expected):
    p=(root/name).resolve()
    if not p.is_relative_to(root.resolve()) or not p.is_file():raise ValueError('catalog artifact unavailable')
    if _sha(p)!=expected:raise ValueError('catalog artifact checksum mismatch')
    return p

def _json(p):return json.loads(Path(p).read_text())
def _manifest():return _json(_checked(DATASET,'manifest.json','cd4dbd7bd3abac63b40899caf0de2977cf1efc191c4a791778df558e5560bcbc'))
def _contract():return _json(_checked(MODELS,'contract.json','c107b6388321aaf5eeb2f305f069c7f7e63b3ce99f10d3d04b89fd0acb85bcef'))
def list_cases(family=None):
    return [c['id'] for c in _manifest()['cases'] if family is None or c['family']==family]
def list_models():
    return ['mount_mlp',*_contract()['models'].keys()]
def info():
    m=_manifest();c=_contract();return {'dataset':{'id':m['id'],'count':m['count'],'ood':m['ood'],'cases':m['cases']},'models':{'mount_mlp':{'status':'REVIEW','family':'mount'},**{k:{'status':'REJECT','diagnostic_only':v.get('diagnostic_only',False),'sha256':v['portable_weights_sha256'],'train_ids':v['train_ids'],'validation_ids':v['validation_ids']} for k,v in c['models'].items()}},'scope':SCOPE,'production_qualified':False}
def _case_info(case_id):
    try:return next(c for c in _manifest()['cases'] if c['id']==case_id)
    except StopIteration:raise ValueError('unknown registered FEM case') from None

def _npz_bytes(data):
    with np.load(io.BytesIO(data),allow_pickle=False) as z:return {k:z[k] for k in z.files}
def _read_case(case_id,include_cad=False):
    c=_case_info(case_id);p=_checked(DATASET,c['file'],c['sha256'])
    with zipfile.ZipFile(p) as z:
        # Fixed allowlist and numeric-only reads; no extraction or executable contents.
        raw=z.read('fields.npz');step=z.read('design.step')
        if hashlib.sha256(raw).hexdigest()!=c['fields_sha256'] or hashlib.sha256(step).hexdigest()!=c['step_sha256']:raise ValueError('case member checksum mismatch')
        r=json.loads(z.read('report.json'));a=_npz_bytes(raw)
        mesh=_npz_bytes(z.read('geometry_query.npz')) if 'geometry_query.npz' in z.namelist() else {k:a[k] for k in ('nodes','elements','triangles','fixed','loaded')}
        output={'id':case_id,'family':c['family'],'metadata':r,'fields':a,'geometry_query':mesh,'provenance':c}
        if include_cad:output.update(step=step,stl=z.read('design.stl'),spec=json.loads(z.read('spec.json')))
        if 'frozen_predictions.npz' in z.namelist():output['frozen_predictions']=_npz_bytes(z.read('frozen_predictions.npz'))
        return output

def load_case(case_id,*,include_cad=False):
    """Return actual generated FEM arrays (mm, N, MPa), metadata and optional CAD bytes."""
    return _read_case(case_id,include_cad)

def load_ood_geometry():
    e=_manifest()['ood'];p=_checked(DATASET,e['file'],e['sha256'])
    with zipfile.ZipFile(p) as z:return {'step':z.read('design.step'),'stl':z.read('design.stl'),'metadata':json.loads(z.read('report.json')),'status':'REFUSE'}

def _guard(name,family,params):
    c=_contract();g=c['geometry_contract'];bounds=g['family_bounds']
    if family not in bounds:raise ValueError('unknown topology; independent FEM required')
    b=np.asarray(bounds[family]);p=np.asarray(params,dtype=float)
    if p.shape!=(9,) or not np.isfinite(p).all() or np.any(p<b[:,0]) or np.any(p>b[:,1]):raise ValueError('outside fixed geometry/force envelope')
    if name=='mount_mlp':
        if family!='mount':raise ValueError('specialist model supports mount topology only')
        cc=_json(_checked(MODELS,'mount_contract.json','503a4666ddfc9be85eb5254f7e4297581f31079a3311b084dd493d273ea5439a'));q=_checked(MODELS,'mount_weights.npz',cc['weights_sha256'])
        with np.load(q,allow_pickle=False) as a:designs=a['train_designs']
        limit=cc['distance_limit']
    else:
        if name not in c['models']:raise ValueError('unknown model')
        q=_json(_checked(MODELS,'geometry_guard.json','2d2644af77e302c5fa9715c62057cd86c177ac9794aa645e609a56624afaced8'));limit=q['model_distance_limits'][name].get(family)
        if limit is None:raise ValueError('excluded topology; independent FEM required')
        designs=np.asarray([q['case_parameters'][i]['params'] for i in c['models'][name]['train_ids'] if q['case_parameters'][i]['family']==family])
    delta=(designs-p)/(b[:,1]-b[:,0]);delta[:,7]=0;dist=float(np.linalg.norm(delta,axis=1).min())
    if dist>limit:raise ValueError('outside observed reference-distance envelope; independent FEM required')
    return {'distance':dist,'limit':limit}

def _reference_case(entry,k):
    """Reproduce exactly the frozen reference features from hashed actual case fields."""
    a=_read_case(entry['id']);f=a['fields'];r=a['metadata'];names=_contract()['geometry_contract']['parameter_order'][entry['family']]
    if a['provenance']['sha256']!=entry['case_sha256']:raise ValueError('reference case hash mismatch')
    point,_,scale=k.geometry_features(f['nodes'],f['nodes'],f['triangles'],f['fixed'],f['loaded'],r)
    return {'id':entry['id'],'family':entry['family']},{'point_features':point,'stress_mpa':f['von_mises'].astype(np.float32),'scale_mpa':np.float32(scale),'params':np.asarray([r['params'][n] for n in names],float)}

def predict_case(case_id,model='deeponet',*,diagnostic=False):
    """Frozen model inference on registered geometry-only mesh + BC, separate from FEM truth.

    Use ``load_case`` for the actual reference. Training geometry is refused for residual
    models: its own reference field is not eligible to predict itself. Explicit diagnostic
    opt-in is required for family-excluded experimental models.
    """
    from . import _civil_fixture_3d_kernels as k
    import torch
    a=_read_case(case_id);r=a['metadata'];mesh=a['geometry_query'];family=a['family'];c=_contract();params=np.asarray([r['params'][n] for n in c['geometry_contract']['parameter_order'][family]],float)
    guard=_guard(model,family,params)
    if model=='mount_mlp':
        card=_json(_checked(MODELS,'mount_contract.json','503a4666ddfc9be85eb5254f7e4297581f31079a3311b084dd493d273ea5439a'))
        with np.load(_checked(MODELS,'mount_weights.npz',card['weights_sha256']),allow_pickle=False) as z:
            x=(k.features(mesh['nodes'],r)-z['x_mean'])/z['x_scale']
            for i in range(card['layers']):
                x=x@z[f'W{i}']+z[f'b{i}']
                if i<card['layers']-1:x=np.maximum(0,x)
            pred=np.maximum(0,np.expm1(x.ravel()*z['y_scale'][0]+z['y_mean'][0]))*k.physical_scale(r)
        half=card['nominal_geometry_conformal_80_halfwidth_mpa'];status='REVIEW';weights_sha=card['weights_sha256'];grid=None
    else:
        b=c['models'][model]
        if b.get('diagnostic_only') and not diagnostic:raise ValueError('diagnostic-only model requires explicit opt-in')
        if b['blend_alpha'] is not None and case_id in b['train_ids']:raise ValueError('residual training-case replay would not be a held-out prediction')
        d=k.prepare_inference(mesh,r);d['params']=params;arch=b.get('architecture',model);residual=b['blend_alpha'] is not None
        if residual:
            refs=[_reference_case(e,k) for e in c['reference_db'] if e['family']==family]
            k.cache_template(refs,[({'id':case_id,'family':family},d)],c['geometry_contract']['reference_template'])
        m=k.model_for(arch,d) if residual else k.build_model(arch,d)
        with np.load(_checked(MODELS,b['weights'],b['portable_weights_sha256']),allow_pickle=False) as z:m.load_state_dict({n:torch.from_numpy(z[n].copy()) for n in z.files})
        s={key:tuple(np.asarray(x,dtype=np.float32) for x in v) if key in ('point','global','branch','grid') else v for key,v in b['stats'].items()};m.eval();grid=None
        with torch.inference_mode():
            if residual:
                delta,grid=k.correction(m,arch,d,s);pred=k.predict(d,delta,b['blend_alpha'],s)
            elif arch=='fno':pred,grid=k.raw_fno_predict(m,d,s)
            else:pred=k.point_predict(m,arch,d,s)
        half=b['geometry_conformal_80_halfwidth_mpa'];status='REJECT';weights_sha=b['portable_weights_sha256']
    if not np.isfinite(pred).all() or len(pred)!=len(mesh['nodes']):raise ValueError('invalid prediction field')
    return {'case_id':case_id,'model':model,'nodes_mm':mesh['nodes'],'predicted_von_mises_mpa':pred,'grid_prediction_or_residual':grid,'geometry_guard':guard,'nominal_geometry_conformal_80_halfwidth_mpa':half,'weights_sha256':weights_sha,'status':status,'production_qualified':False,'scope':SCOPE}


def load_historical_predictions(cycle: str, member: str | None = None):
    """List or read previously frozen model prediction fields, not recomputed or approved."""
    files={
        "cycle1": ("cycle1_historical_predictions.zip", "1cffa6cd68ef937ecce2a48810ea4616565cd5cf769a450f1af676ea5a2823d9"),
        "cycle2": ("cycle2_historical_predictions.zip", "d6296a9482c90f56e19dafdf1dd878836ccd1256068e8ac6d0c0f8d64f50f3a8"),
    }
    if cycle not in files:raise ValueError("unknown cycle")
    with zipfile.ZipFile(_checked(MODELS,*files[cycle])) as z:
        names=[n for n in z.namelist() if n.endswith(".npz") and "/" not in n]
        if member is None:return names
        if member not in names:raise ValueError("unknown historical prediction")
        return _npz_bytes(z.read(member))
