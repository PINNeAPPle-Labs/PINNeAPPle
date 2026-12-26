import json
import numpy as np
import pinneapple as pp

def test_experimental_delft_original_replay():
    n="campaign_experimental_delft_laminar_pipe_data"
    d=pp.datasets.load(n,"reference",offline=True)
    assert d.n_rows==40 and len(np.unique(d["source_file"]))==2
    k=d["cells"]==64
    assert int(k.sum())==10
    y=d["measured_f"][k];p=d["native_f"][k]
    np.testing.assert_allclose(np.linalg.norm(p-y)/np.linalg.norm(y),0.019698620099197223,rtol=1e-12)
    np.testing.assert_allclose(np.mean(abs((p-y)/y)),0.014265417292465821,rtol=1e-12)
    r=json.loads(pp.datasets.evidence_member(n,"campaign/report.json",offline=True))
    assert r["status"]=="NOT_RUN"
    assert len(pp.datasets.evidence_member(n,"data/tcurve_single-phase_01.txt",offline=True))>0
