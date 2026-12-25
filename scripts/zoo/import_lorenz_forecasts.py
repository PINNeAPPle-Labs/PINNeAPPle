"""Stage exact archived mathematical Lorenz trajectory forecasts (no refitting)."""
from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
from import_double_well_forecast import BAD, arrays, dump, sha

from pinneapple_analysis.trust.trust_report import TrustReport, checagem_booleana

CASES = {
    109: ("campaign_lorenz63_forecast", "external_lorenz63_forecast",
          "41e30664927202372d81e0f7442bb4e5f9844af9", "2339f94c754783bcf10308ecfa574a17589b0c3b", 3948,
          "3c909d85073d8b0a03e67c8455c0ba5667d8a90930c5b6c40362beb9dd85927d",
          "f8d109896f3eb21762b66c96bd1501714810d47d7ad1b97bd1bde890d6ee16c1"),
    110: ("campaign_lorenz96_forecast", "external_lorenz96_forecast",
          "ed5f2e3d5970ab3ffd0b4924488c62ecfd81ba15", "ed5f2e3d5970ab3ffd0b4924488c62ecfd81ba15", 3949,
          "501dab6b3e6099b4033276966f9feb60f349b519a75f2a19d56be72b72b818ad",
          "3776483fd1f26311ec784d4a1a8dfaefbb5aeb010062068d49a991e59729e3e6"),
}


def read_zip(path):
    with zipfile.ZipFile(path) as z:
        return {Path(name).name: z.read(name) for name in z.namelist() if not name.endswith("/")}


def exact_metrics_63(report):
    metrics = {}
    for noise, hs in report["metrics"].items():
        for h, v in hs.items():
            tag = f"locked/noise{noise}_h{h}"
            metrics[tag + "_relative_l2"] = v["relative_l2"]
            metrics[tag + "_coverage"] = v["marginal_coverage"]
            for c, val in zip(("x","y","z"), v["rmse_by_state"], strict=True):
                metrics[tag + "_rmse_" + c] = val
    return metrics


def build_case(number, compact, native, output):
    import io

    import torch

    name, adapter, source, final, pr_num, cp_sha, raw_sha = CASES[number]
    ds = name + "_data"
    pr = f"https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/{pr_num}"
    original = read_zip(compact)
    native_original = read_zip(native)
    raw_name = "trajectories.npz" if number == 109 else "data.npz"
    cp, raw = original["model.pt"], native_original[raw_name]
    assert sha(cp) == cp_sha and sha(raw) == raw_sha
    d = arrays(raw)
    report = json.loads(original["report.json" if number == 109 else "model_card.json"])
    cpstate = torch.load(io.BytesIO(cp), weights_only=True, map_location="cpu")
    if number == 109:
        digests = json.loads(original["sha256.json"])
        for key, digest in digests.items():
            assert sha(original[key] if key in original else native_original[key]) == digest
        assert report["status"] == "REJECT"
        assert d["clean"].shape == (20, 601, 3) and d["observed"].shape == (3, 20, 601, 3)
        assert np.array_equal(d["clean_train_scale"], d["clean"][:12].reshape(-1,3).std(0))
        horizons = (1,4,10,20,40)
        levels = (0.01,0.1,0.3)
        inputs = [f"obs_{i:02d}" for i in range(24)] + ["noise_level"]
        outputs = [f"future_h{h}_{c}" for h in horizons for c in ("x","y","z")]
        norm = arrays(original["normalizers.npz"])
        config = {"adapter": adapter, "normalizers": {k: v.tolist() for k,v in norm.items()},
                  "original_verification": {"research_verdict": "REJECT"}}
        metrics = exact_metrics_63(report)
        params = 6799
        seed = 9231
        notes = ["Original REJECT: ten local accuracy gates fail and strict native equilibrium drift fails.",
                 "Three observation-noise variants share original trajectory groups; not independent datasets.",
                 "Noise-specific dev-only empirical intervals, not independent conformal guarantees."]
        title = "Dimensionless mathematical Lorenz-63 forecast (archived research)"
        architecture = "25→64→64→15 GELU MLP with original training-only input and output normalizers"
        guard = ["locked/noise0.3_h40_relative_l2"]
    else:
        assert report["decision"] == "REJECT" and d["state"].shape == d["obs"].shape == (20,512,40)
        assert np.array_equal(d["noise_scale"], 0.1*d["state"][:12].reshape(-1,40).std(0))
        horizons = (1,2,4,8,16,32,64)
        inputs = [f"obs_{i:03d}" for i in range(320)]
        outputs = [f"future_h{h}" for h in horizons]
        config = {"adapter": adapter,"validation_radius": report["validation_radius"],
                  "original_verification": {"research_verdict":"REJECT"}}
        metrics = {}
        for role, v in report["metrics"].items():
            metrics.update({f"{role}/rmse_h{h}":v["rmse"]["model"][i] for i,h in enumerate(horizons)})
            metrics.update({f"{role}/coverage_h{h}":v["coverage"][i] for i,h in enumerate(horizons)})
        params = 25159
        seed = 11017
        notes = ["Original REJECT: ridge beats all seven held-out horizons.",
                 "Four dev-only calibration trajectories, overlapping causal windows, no formal guarantee.",
                 "Original callable checks 6 PASS/4 NOT RUN do not establish physical validation."]
        title = "Dimensionless mathematical Lorenz-96 forecast (archived research)"
        architecture = "320→64→64→7 tanh MLP with original training-only input normalizers"
        guard = ["locked/rmse_h64","locked/coverage_h64"]
    normal, splits = {}, {}
    for role, groups in (("train", list(range(12))), ("dev", list(range(12,16))), ("locked", list(range(16,20)))):
        if number == 109:
            assert report["groups"][role] == groups
            origins = np.array([(j,g,t) for j in range(3) for g in groups for t in range(7,601-max(horizons),2)])
            x = np.array([np.r_[d["observed"][j,g,t-7:t+1].ravel(),levels[j]] for j,g,t in origins])
            y = np.array([d["clean"][g,t+np.array(horizons)].ravel() for j,g,t in origins])
            group, time = origins[:,1],origins[:,2]
            if role == "train":
                for key,v in (("xm",x.mean(0)),("xs",x.std(0)),("ym",y.mean(0)),("ys",y.std(0))):
                    np.testing.assert_array_equal(norm[key],v)
            if role == "dev":
                with torch.no_grad():
                    from torch import nn
                    net=nn.Sequential(nn.Linear(25,64),nn.GELU(),nn.Linear(64,64),nn.GELU(),nn.Linear(64,15))
                    net.load_state_dict(cpstate["state_dict"],strict=True)
                    pred=net(torch.as_tensor((x-norm["xm"])/norm["xs"],dtype=torch.float32)).numpy()*norm["ys"]+norm["ym"]
                radius=np.stack([np.quantile(np.abs(pred[origins[:,0]==j]-y[origins[:,0]==j]),.9,axis=0,method="higher") for j in range(3)])
                np.testing.assert_allclose(norm["interval_halfwidth"],radius,rtol=2e-6,atol=2e-6)
            if role == "locked":
                a=arrays(original["locked_predictions.npz"])
                for key,value in (("target",y),("group",group),("noise_id",origins[:,0]),("origin",time)):
                    np.testing.assert_array_equal(a[key],value)
            assert len(x)==report["window_counts"][role]
        else:
            assert d[role].tolist()==groups
            origins=np.array([(g,t) for g in groups for t in range(7,512-max(horizons),2)])
            x=np.array([d["obs"][g,t-7:t+1].ravel() for g,t in origins])
            y=np.array([d["obs"][g,t+np.asarray(horizons),0] for g,t in origins])
            group,time=origins[:,0],origins[:,1]
            a=arrays(original[f"{role}_predictions.npz"])
            np.testing.assert_array_equal(a["origins"],origins)
            np.testing.assert_array_equal(a["truth"],y)
            if role=="train":
                np.testing.assert_array_equal(cpstate["mean"].numpy(),x.mean(0).astype(np.float32))
                np.testing.assert_array_equal(cpstate["std"].numpy(),x.std(0).astype(np.float32))
            if role=="dev":
                scores=np.sort(np.abs(a["predicted"]-y),axis=0)
                k=min(len(scores)-1,int(np.ceil((len(scores)+1)*.9))-1)
                np.testing.assert_array_equal(scores[k],a["radius"])
            assert len(x)==report["metrics"][role]["windows"]
        rows = {**{key:x[:,i] for i,key in enumerate(inputs)},**{key:y[:,i] for i,key in enumerate(outputs)},
                "trajectory_id":group,"origin_index":time}
        normal.update({f"{role}__{k}":v for k,v in rows.items()})
        splits[role]={"n":len(x),"description":"Exact causal windows from original disjoint trajectory groups"}
    assert all(not any(t in b for t in BAD) for b in [*original.values(),raw])
    mdir=output/"assets/models"/name
    ddir=output/"assets/datasets"/ds
    mdir.mkdir(parents=True,exist_ok=False)
    ddir.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(ddir/"data.npz",**normal)
    (mdir/"weights.pt").write_bytes(cp)
    dump(mdir/"config.json",config)
    with zipfile.ZipFile(ddir/"evidence.zip","w",zipfile.ZIP_DEFLATED) as z:
        members=[]
        for key,b in {**original,raw_name:raw}.items():
            if key=="model.pt":
                continue
            z.writestr(key,b)
            members.append({"name":key,"sha256":sha(b),"size":len(b)})
    dump(ddir/"evidence.json",{"schema":"pinneapple.forecast_research/1","members":members,
                              "source_archives_sha256":[sha(compact.read_bytes()),sha(native.read_bytes())],
                              "source_pr":pr,"source_commit":source,"final_evidence_commit":final,
                              "original_data_sha256":raw_sha,"original_checkpoint_sha256":cp_sha,
                              "publication_blockers":[],"geometry":None,
                              "geometry_reason":"dimensionless mathematical trajectories, no CAD/mesh"})
    tr=TrustReport([checagem_booleana("original forecast qualification gate",False,critica=True),
                    checagem_booleana("independent physical qualification",None)],model=name)
    assert tr.decisao=="REJECT"
    model_card={"name":name,"version":"0.1.0","task":title,"description":"Exact original numerical checkpoint, no refitting.",
                "inputs":[{"name":k,"unit":"1"} for k in inputs],"outputs":[{"name":k,"unit":"1"} for k in outputs],
                "validity_range":{k:[float(normal["train__"+k].min()),float(normal["train__"+k].max())] for k in inputs},
                "known_limitations":[*notes,"No physical or production qualification, no CAD/mesh."],"architecture":architecture,
                "architecture_config":{"layers":[len(inputs),64,64,len(outputs)]},
                "training_config":{"epochs":80,"seed":seed,"groups":[12,4,4],"train_only_scaling":True},
                "cost":{"trainable_parameters":params},"validation_metrics":metrics,
                "reference_source":"Exact source-native mathematical trajectories, causal group holdout",
                "data_lineage":{"dataset":ds,"original_checkpoint_sha256":cp_sha,"original_data_sha256":raw_sha,
                                "original_report":report,"original_reference_source":source,"final_evidence_commit":final},
                "provenance":{"solver":"original DOP853 mathematical study","seed":seed,"library_version":"1.2.0",
                              "commit":source,"data_hash":"sha256:"+raw_sha},
                "license":"apache-2.0","citation":pr,"tags":["experimental","mathematical","forecast"],"trust_report":tr.to_dict()}
    dump(mdir/"model_card.json",model_card)
    def specs(p):
        return {f.name:{"sha256":sha(f.read_bytes()),"size":f.stat().st_size} for f in p.iterdir()}
    common={"version":"0.1.0","revision":"v0.1.0","published":False,"research_only":True,"source_pr":pr,"source_commit":source}
    m={**common,"adapter":adapter,"dataset":ds,"task":title,"tier":"experimental","group":"native research campaigns",
       "tags":["experimental","forecast"],"guard_metrics":guard,"card_tolerance":1e-5,"trust_decision":"REJECT",
       "production_approved":False,"hf_repo":"PINNeAPPle-Labs/"+name.replace("_","-"),"repo_type":"model","files":specs(mdir)}
    data={**common,"title":title+" reference observations","description":"Exact original causal windows, native trajectories and original evidence.",
          "license":"apache-2.0","source":pr,"citation":pr,"verification":"Original numerical metrics; no physical qualification",
          "experimental":True,"tabular":True,"tags":["experimental","forecast"],"hf_repo":"PINNeAPPle-Labs/"+ds.replace("_","-"),
          "repo_type":"dataset","splits":splits,"split_rule":"Exact original disjoint trajectory groups 12/4/4; no shared groups across splits.",
          "columns":{k:{"unit":"1","dtype":"int64" if k in ("trajectory_id","origin_index") else "float64",
                        "description":"Original causal observation/target or source index"}
                     for k in (*inputs,*outputs,"trajectory_id","origin_index")},
          "publication_blockers":[],"files":specs(ddir)}
    print(name,cp_sha,raw_sha,splits,flush=True)
    return name,m,ds,data


def main():
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    p.add_argument("source109",type=Path)
    p.add_argument("native109",type=Path)
    p.add_argument("source110",type=Path)
    p.add_argument("native110",type=Path)
    a=p.parse_args()
    fragment={"models":{},"datasets":{}}
    for number,compact,native in ((109,a.source109,a.native109),(110,a.source110,a.native110)):
        name,m,ds,d=build_case(number,compact,native,a.output)
        fragment["models"][name]=m
        fragment["datasets"][ds]=d
    dump(a.output/"manifest.fragment.json",fragment)


if __name__=="__main__":
    main()
