"""Stage exact additional dimensionless forecast archives, without refitting."""
from __future__ import annotations

import argparse
import io
import json
import zipfile
from pathlib import Path

import numpy as np
from import_double_well_forecast import BAD, arrays, dump, sha
from import_lorenz_forecasts import read_zip

from pinneapple_analysis.trust.trust_report import TrustReport, checagem_booleana

CASES = {
    111: ("campaign_mackey_glass_forecast", "external_mackey_glass_forecast", 3950,
          "5e9f450ab6b53f5a27d3c21a088c68c65efdecd0","1d2dca46ccaee12659f99f1a9102d29c7c46d9e0",
          "0b5e717ee18324b7e6381c22ada7629eb0194c91f85e4187b5fffddc68eb7e87",
          "6188d9c5fffb6f2fc4d5d4cf390eb45a87532573037e8a1e6a6cb7a6402b0bde",
          "REVIEW",5381,9231,(1,2,4,8,16),"Mackey-Glass"),
    112: ("campaign_ou_forecast","external_ou_forecast",3951,
          "01072710fdb8c328dd10eaa745cb8f38ec352a95","238c7667ec5d3b8887b1e1f403d2a599bfd8f3bf",
          "281b34191d3f9f02d95dc6437b1189530c089b279dd409173e503d3e6753fc61",
          "de566c5c05bd53f54d9a27ba8e9576830c9e2145ca123907aa6803f043add44e",
          "REJECT",6662,11217,(1,2,4,8,16,32),"Ornstein-Uhlenbeck"),
    113: ("campaign_random_walk_forecast","external_random_walk_forecast",3952,
          "2adec1968af13a9c03b32232cf45d950ef8f6be6","33fe325de6819246437a9c916dae8ebcd85cc454",
          "41cca87f299e6eaea53510224f9d2a06b82acc5a281c96a07fd52991270a12e5",
          "0ee2a3c0adc2488f783f92a71bcb5de95c7e5a20f793f4636f6d0695d3f26544",
          "REJECT",5061,9231,(1,4,10,20,40),"Gaussian random-walk null"),
}


def build(number, compact, native, stage):
    import torch
    from torch import nn

    name, adapter, prnum, source, final, cp_sha, raw_sha, verdict, params, seed, horizons, case = CASES[number]
    ds=name+"_data"
    pr=f"https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/{prnum}"
    original=read_zip(compact)
    native_original=read_zip(native)
    raw_name="data.npz" if number==112 else "trajectories.npz"
    raw=native_original[raw_name]
    cp=original["model.pt"]
    assert sha(cp)==cp_sha and sha(raw)==raw_sha
    d=arrays(raw)
    report=json.loads(original["model_card.json" if number==112 else "report.json"])
    assert report.get("status",report.get("decision"))==verdict
    cpstate=torch.load(io.BytesIO(cp),weights_only=True,map_location="cpu")
    config={"adapter":adapter,"original_verification":{"research_verdict":verdict}}
    metrics={}
    levels=(.01,.1,.3)
    if number!=112:
        digests=json.loads(original["sha256.json"])
        for key,digest in digests.items():
            assert sha(original[key] if key in original else native_original[key])==digest
        norm=arrays(original["normalizers.npz"])
        keys=("xm","xs","ym","ys")
        config["normalizers"]={k:norm[k].tolist() for k in keys}
        if number==111:
            assert d["clean"].shape==(20,601,1) and d["observed"].shape==(3,20,601,1)
            np.testing.assert_array_equal(d["clean_train_scale"],d["clean"][:12].reshape(-1,1).std(0))
            inputs=[f"obs_{i:02d}" for i in range(12)]+["noise_level"]
            outputs=[f"future_h{h}" for h in horizons]
            config["normalizers"]["interval_halfwidth"]=norm["interval_halfwidth"].tolist()
            for noise, hs in report["metrics"].items():
                for h,v in hs.items():
                    tag=f"locked/noise{noise}_h{h}"
                    metrics[tag+"_relative_l2"]=v["relative_l2"]
                    metrics[tag+"_coverage"]=v["marginal_coverage"]
                    metrics[tag+"_rmse_x"]=v["rmse_by_state"][0]
            notes=["Original REVIEW, 47 numerical/local checks pass, 2 NOT RUN; no continuous trajectory residual or physical validation.",
                   "Three noise variants share the same paths; dev-only empirical intervals not formal conformal guarantees."]
        else:
            assert d["state"].shape==d["increments"].shape==(20,1201)
            np.testing.assert_array_equal(np.cumsum(d["increments"],axis=1),d["state"])
            inputs=[f"increment_{i:02d}" for i in range(8)]
            outputs=[f"increment_h{h}" for h in horizons]
            config["normalizers"]["interval_halfwidth"]=[norm["dev_width"].tolist()]
            config["exact_width"]=norm["exact_width"].tolist()
            for h,v in report["metrics"].items():
                for key,source_key in (("rmse","rmse"),("conditional_mean_rmse","optimal_conditional_mean_rmse"),
                                       ("coverage","empirical_dev_interval_coverage"),("known_law_coverage","exact_gaussian_interval_coverage")):
                    metrics[f"locked/{key}_h{h}"]=v[source_key]
            notes=["Original REJECT: all five horizons lose to the exact conditional mean of zero innovation.",
                   "Original empirical and exact-known Gaussian intervals reported separately; no observational guarantee."]
        net=nn.Sequential(nn.Linear(len(inputs),64),nn.GELU(),nn.Linear(64,64),nn.GELU(),nn.Linear(64,len(outputs)))
        net.load_state_dict(cpstate["state_dict"],strict=True)
        assert sum(t.numel() for t in net.parameters())==params
        net.eval()
        activation="GELU"
    else:
        assert d["state"].shape==d["obs"].shape==(20,512)
        assert float(d["noise_scale"])==float(.1*d["state"][:12].std())
        assert report["sha256"]=={"dataset":raw_sha,"checkpoint":cp_sha}
        inputs=[f"obs_{i:02d}" for i in range(32)]
        outputs=[f"future_h{h}" for h in horizons]
        config.update(validation_radius=report["validation_radius"],observation_scale=report["observation_scale"])
        for role,v in report["metrics"].items():
            for i,h in enumerate(horizons):
                metrics[f"{role}/rmse_h{h}"]=v["rmse"]["model"][i]
                metrics[f"{role}/coverage_h{h}"]=v["coverage"][i]
                metrics[f"{role}/known_law_rmse_h{h}"]=v["rmse"]["known_law"][i]
        notes=["Original REJECT: known-law and ridge comparators beat learned forecasts.",
               "Original callable checks 6 PASS/4 NOT RUN, not physical verification.",
               "Development-only empirical intervals, overlapping windows; theoretical known-law baseline separate."]
        activation="Tanh"

    normal,splits={},{}
    for role,groups in (("train",list(range(12))),("dev",list(range(12,16))),("locked",list(range(16,20)))):
        if number==111:
            assert report["groups"][role]==groups
            origins=np.array([(j,g,t) for j in range(3) for g in groups for t in range(11,601-max(horizons),2)])
            group,time=origins[:,1],origins[:,2]
            x=np.array([np.r_[d["observed"][j,g,t-11:t+1].ravel(),levels[j]] for j,g,t in origins])
            y=np.array([d["clean"][g,t+np.array(horizons)].ravel() for j,g,t in origins])
        elif number==113:
            assert report["groups"][role]==groups
            origins=np.array([(g,t) for g in groups for t in range(8,1201-max(horizons),2)])
            group,time=origins[:,0],origins[:,1]
            x=np.array([np.diff(d["state"][g,t-8:t+1]) for g,t in origins])
            y=np.array([d["state"][g,t+np.array(horizons)]-d["state"][g,t] for g,t in origins])
        else:
            assert d[role].tolist()==groups
            origins=np.array([(g,t) for g in groups for t in range(31,512-max(horizons),2)])
            group,time=origins[:,0],origins[:,1]
            x=np.array([d["obs"][g,t-31:t+1] for g,t in origins])
            y=np.array([d["obs"][g,t+np.asarray(horizons)] for g,t in origins])
        if number!=112:
            assert len(x)==report["window_counts"][role]
            if role=="train":
                for key,v in (("xm",x.mean(0)),("xs",x.std(0)),("ym",y.mean(0)),("ys",y.std(0))):
                    np.testing.assert_array_equal(norm[key],v)
            if role=="dev":
                with torch.no_grad():
                    pred=net(torch.as_tensor((x-norm["xm"])/norm["xs"],dtype=torch.float32)).numpy()*norm["ys"]+norm["ym"]
                if number==111:
                    width=np.stack([np.quantile(np.abs(pred[origins[:,0]==j]-y[origins[:,0]==j]),.9,axis=0,method="higher") for j in range(3)])
                    np.testing.assert_allclose(width,norm["interval_halfwidth"],rtol=2e-6,atol=2e-6)
                else:
                    width=np.quantile(np.abs(pred-y),.9,axis=0,method="higher")
                    np.testing.assert_allclose(width,norm["dev_width"],rtol=2e-6,atol=2e-6)
            if role=="locked":
                a=arrays(original["locked_predictions.npz"])
                target="target" if number==111 else "target_increment"
                for k,v in ((target,y),("group",group),("origin",time)):
                    np.testing.assert_array_equal(a[k],v)
                if number==111:
                    np.testing.assert_array_equal(a["noise_id"],origins[:,0])
                else:
                    np.testing.assert_array_equal(a["current_level"],d["state"][group,time])
        else:
            a=arrays(original[f"{role}_predictions.npz"])
            assert len(x)==report["metrics"][role]["windows"]
            np.testing.assert_array_equal(a["origins"],origins)
            np.testing.assert_array_equal(a["truth"],y)
            if role=="train":
                np.testing.assert_array_equal(cpstate["mean"].numpy(),x.mean(0).astype(np.float32))
                np.testing.assert_array_equal(cpstate["std"].numpy(),x.std(0).astype(np.float32))
            if role=="dev":
                scores=np.sort(abs(a["predicted"]-y),axis=0)
                k=min(len(scores)-1,int(np.ceil((len(scores)+1)*.9))-1)
                np.testing.assert_array_equal(scores[k],a["radius"])
        rows={**{k:x[:,i] for i,k in enumerate(inputs)},**{k:y[:,i] for i,k in enumerate(outputs)},
              "trajectory_id":group,"origin_index":time}
        if number==113:
            rows["current_level"]=d["state"][group,time]
        normal.update({f"{role}__{k}":v for k,v in rows.items()})
        splits[role]={"n":len(x),"description":"Original causal windows, disjoint independent trajectory groups"}

    assert all(not any(t in b for t in BAD) for b in [*original.values(),raw])
    mdir=stage/"assets/models"/name
    ddir=stage/"assets/datasets"/ds
    mdir.mkdir(parents=True,exist_ok=False)
    ddir.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(ddir/"data.npz",**normal)
    (mdir/"weights.pt").write_bytes(cp)
    dump(mdir/"config.json",config)
    with zipfile.ZipFile(ddir/"evidence.zip","w",zipfile.ZIP_DEFLATED) as z:
        members=[]
        for k,b in {**original,raw_name:raw}.items():
            if k=="model.pt":
                continue
            z.writestr(k,b)
            members.append({"name":k,"sha256":sha(b),"size":len(b)})
    dump(ddir/"evidence.json",{"schema":"pinneapple.forecast_research/1","members":members,
                              "source_archives_sha256":[sha(compact.read_bytes()),sha(native.read_bytes())],
                              "source_pr":pr,"source_commit":source,"final_evidence_commit":final,
                              "original_data_sha256":raw_sha,"original_checkpoint_sha256":cp_sha,
                              "publication_blockers":[],"geometry":None,"geometry_reason":"mathematical trajectories, no CAD/mesh"})
    tr=TrustReport([checagem_booleana("original numerical forecast qualification",verdict=="REVIEW",critica=verdict=="REJECT"),
                    checagem_booleana("independent physical qualification",None)],model=name)
    assert tr.decisao==verdict
    title=f"Dimensionless mathematical {case} forecast (archived research)"
    card={"name":name,"version":"0.1.0","task":title,"description":"Exact original numerical checkpoint without refitting.",
          "inputs":[{"name":k,"unit":"1"} for k in inputs],"outputs":[{"name":k,"unit":"1"} for k in outputs],
          "validity_range":{k:[float(normal["train__"+k].min()),float(normal["train__"+k].max())] for k in inputs},
          "known_limitations":[*notes,"No industrial or deployment qualification; no CAD/mesh."],
          "architecture":f"{len(inputs)}→64→64→{len(outputs)} {activation} MLP, training-only scaler",
          "architecture_config":{"layers":[len(inputs),64,64,len(outputs)],"activation":activation},
          "training_config":{"epochs":80,"seed":seed,"groups":[12,4,4],"train_only_scaling":True},
          "cost":{"trainable_parameters":params},"validation_metrics":metrics,
          "reference_source":"Original native mathematical trajectories, exact causal group holdout",
          "data_lineage":{"dataset":ds,"original_checkpoint_sha256":cp_sha,"original_data_sha256":raw_sha,
                          "original_report":report,"source_commit":source,"final_evidence_commit":final},
          "provenance":{"solver":"original dimensionless mathematical numerical study","seed":seed,"library_version":"1.2.0",
                        "commit":source,"data_hash":"sha256:"+raw_sha},
          "license":"apache-2.0","citation":pr,"tags":["experimental","forecast","mathematical"],"trust_report":tr.to_dict()}
    dump(mdir/"model_card.json",card)
    def specs(p):
        return {f.name:{"sha256":sha(f.read_bytes()),"size":f.stat().st_size} for f in p.iterdir()}
    common={"version":"0.1.0","revision":"v0.1.0","published":False,"research_only":True,"source_pr":pr,"source_commit":source}
    m={**common,"adapter":adapter,"dataset":ds,"task":title,"tier":"experimental","group":"native research campaigns",
       "tags":["experimental","forecast"],"guard_metrics":[x for x in metrics if x.startswith("locked/")][:2],
       "card_tolerance":1e-5,"trust_decision":verdict,"production_approved":False,
       "hf_repo":"PINNeAPPle-Labs/"+name.replace("_","-"),"repo_type":"model","files":specs(mdir)}
    data={**common,"title":title+" reference data","description":"Exact original causal windows, native trajectories and original evidence.",
          "license":"apache-2.0","source":pr,"citation":pr,"verification":f"Original numerical metrics and {verdict}; no physical qualification",
          "experimental":True,"tabular":True,"tags":["experimental","forecast"],"hf_repo":"PINNeAPPle-Labs/"+ds.replace("_","-"),
          "repo_type":"dataset","splits":splits,"split_rule":"Original disjoint trajectory groups 12/4/4; no shared groups between splits.",
          "columns":{k:{"unit":"1","dtype":"int64" if k in ("trajectory_id","origin_index") else "float64",
                        "description":"Original causal input/target or source index"}
                     for k in (*inputs,*outputs,"trajectory_id","origin_index",*(["current_level"] if number==113 else []))},
          "publication_blockers":[],"files":specs(ddir)}
    print(name,cp_sha,raw_sha,splits,flush=True)
    return name,m,ds,data


def main():
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    p.add_argument("archives",nargs=6,type=Path)
    a=p.parse_args()
    fragment={"models":{},"datasets":{}}
    for n in range(3):
        name,m,ds,d=build(111+n,a.archives[2*n],a.archives[2*n+1],a.output)
        fragment["models"][name]=m
        fragment["datasets"][ds]=d
    dump(a.output/"manifest.fragment.json",fragment)


if __name__=="__main__":
    main()
