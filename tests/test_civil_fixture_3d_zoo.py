import json
from pathlib import Path
import numpy as np
import pytest
from pinneapple_hub.zoo import civil_fixture_3d as c

def test_catalog_unique_and_safe():
    i=c.info();assert i['dataset']['count']==76;assert len(c.list_cases())==76;assert len(set(c.list_cases()))==76;assert len(c.list_models())==8;assert not i['production_qualified'];assert all(v['status']!='APPROVED' for v in i['models'].values())
    for id in c.list_cases():
        a=c.load_case(id);f=a['fields'];assert len(f['nodes'])==len(f['von_mises']);assert np.isfinite(f['von_mises']).all();assert len(f['elements'])==a['provenance']['tet10_count']
    o=c.load_ood_geometry();assert o['status']=='REFUSE' and not o['metadata']['stress_prediction_generated']
    with pytest.raises(ValueError):c.load_case('../unknown')

def test_exact_new_geometry_predictions():
    pytest.importorskip('torch');pytest.importorskip('scipy')
    import torch;torch.set_num_threads(1)
    for f in ('mount','angle','flange'):
        id=f+'_new_external_20270101';a=c.load_case(id)
        for m in ('mlp','deeponet','fno'):
            p=c.predict_case(id,m);np.testing.assert_allclose(p['predicted_von_mises_mpa'],a['frozen_predictions'][m],rtol=2e-6,atol=1e-5);assert p['status']=='REJECT' and not p['production_qualified']
            if m=='fno':assert np.isnan(p['grid_prediction_or_residual']).any()

def test_guards_refuse_unknown_or_training():
    c._guard('deeponet','mount',[135,100,10,12,60,28,44,3000,.10])
    with pytest.raises(ValueError):c._guard('deeponet','clevis',[])
    with pytest.raises(ValueError):c._guard('ood_family_flange_fno','flange',[135,10,60,60,26,7,10,3000,.12])
    with pytest.raises(ValueError):c._guard('mount_mlp','flange',[135,10,60,60,26,7,10,3000,.12])
    with pytest.raises(ValueError):c.predict_case('mount_prior_00','deeponet')

def test_model_weights_are_numeric_only():
    for m in c._contract()['models'].values():
        with np.load(c._checked(c.MODELS,m['weights'],m['portable_weights_sha256']),allow_pickle=False) as z:
            assert all(z[n].dtype.kind in 'fciub' for n in z.files)
    q=c._json(c.MODELS/'mount_contract.json')
    with np.load(c._checked(c.MODELS,'mount_weights.npz',q['weights_sha256']),allow_pickle=False) as z:assert all(z[n].dtype.kind in 'fciub' for n in z.files)


def test_historical_prediction_archive():
    for cycle in ('cycle1','cycle2'):
        names=c.load_historical_predictions(cycle);assert names
        arr=c.load_historical_predictions(cycle,names[0]);assert np.isfinite(arr['predicted_mpa']).all()
        with pytest.raises(ValueError):c.load_historical_predictions(cycle,'../unknown.npz')
