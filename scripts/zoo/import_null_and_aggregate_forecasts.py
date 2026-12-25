"""Stage actual white-noise null and aggregate-only historical count archives."""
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

CASES={
117:("campaign_white_noise_forecast","external_white_noise_forecast",3956,
     "eac5c1eceb24841907c17206c9a081a18b6d42e3","4d7ff4e2be179968cd72e926fd1b262a475be31a",
     "e90cf981e5653e51b8572675ed705037405eec8737b12701fe8382db824f2cd8","ef92422944354c2f9473bfb072da1dc3fbb05e64f07a5088bbdd3a7dc62a3a83",
     5061,1179231,(1,4,10,20,40),"Dimensionless mathematical white-noise null"),
118:("campaign_aggregate_count_historical_forecast","external_historical_aggregate_count_forecast",3957,
     "481bd913ee045d2bebbd10d2f2e05b8c6bf293ed","0714701704e0c8aad767f726d2fc651a836a323e",
     "7d71a92f5aabd4494d593bcd7aeddc20d72461941aa9f50ee1640d67a2de2f5d","1fae214e03b9e981d58dfe37e844e51e2950f3624aeaad4109b2df8190d007d5",
     5573,11817,(1,2,3,5,7),"Historical nonidentifying daily aggregate count audit")
}


def build(pos,compact,native,stage):
    import torch
    from torch import nn

    name,adapter,prnum,source,final,cp_sha,raw_sha,params,seed,horizons,title=CASES[pos]
    ds=name+"_data"
    pr=f"https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/{prnum}"
    original=read_zip(compact)
    raw_name="trajectories.npz" if pos==117 else "data.npz"
    raw=read_zip(native)[raw_name]
    cp=original["model.pt"]
    assert sha(cp)==cp_sha and sha(raw)==raw_sha
    d=arrays(raw)
    report=json.loads(original["report.json" if pos==117 else "model_card.json"])
    assert report.get("status",report.get("decision"))=="REJECT"
    cpstate=torch.load(io.BytesIO(cp),weights_only=True,map_location="cpu")
    config={"adapter":adapter,"original_verification":{"research_verdict":"REJECT"}}
    lineage={"original_checkpoint_sha256":cp_sha,"original_data_sha256":raw_sha}
    metrics={}
    if pos==117:
        for k,digest in json.loads(original["sha256.json"]).items():
            assert sha(raw if k==raw_name else original[k])==digest
        assert d["state"].shape==(20,1201) and np.array_equal(d["state"],np.random.default_rng(seed).standard_normal((20,1201)))
        inputs=[f"obs_{i:02d}" for i in range(8)]
        outputs=[f"future_h{h}" for h in horizons]
        norm=arrays(original["normalizers.npz"])
        config["normalizers"]={k:norm[k].tolist() for k in ("xm","xs","ym","ys")}
        config["normalizers"]["interval_halfwidth"]=[norm["dev_width"].tolist()]
        config["exact_width"]=norm["exact_width"].tolist()
        config["ridge"]=norm["ridge"].tolist()
        net=nn.Sequential(nn.Linear(8,64),nn.GELU(),nn.Linear(64,64),nn.GELU(),nn.Linear(64,5))
        net.load_state_dict(cpstate["state_dict"],strict=True)
        net.eval()
        for h,v in report["metrics"].items():
            for k,source_key in (("rmse","rmse"),("conditional_mean_rmse","optimal_conditional_mean_rmse"),("coverage","empirical_dev_interval_coverage"),
                                 ("known_law_coverage","exact_gaussian_interval_coverage"),("ridge_rmse","ridge_rmse"),("train_mean_rmse","train_mean_rmse"),("persistence_rmse","persistence_rmse")):
                metrics[f"locked/{k}_h{h}"]=v[source_key]
        notes=["Original REJECT: learned model fails exact zero conditional mean all five horizons.",
               "Original empirical development interval and exact Gaussian reference separate; no physical qualification."]
        license="apache-2.0"
    else:
        assert set(d)=={"dates","values","totals"}
        assert len(d["dates"])==205 and d["dates"][0]=="2017-11-14" and d["dates"][-1]=="2018-06-14"
        assert np.all(d["values"]>=0) and np.all(d["values"]<=d["totals"]) and np.all(d["totals"]<=200)
        assert int((np.datetime64(d["dates"][-1])-np.datetime64(d["dates"][0])).astype(int))+1-len(d["dates"])==8
        assert original["data.npz"]==raw
        inputs=[f"obs_{i:02d}" for i in range(16)]
        outputs=[f"historical_count_h{h}" for h in horizons]
        config["validation_radius"]=report["validation_radius"]
        blocks={"train":("2017-11-14","2018-02-14"),"dev":("2018-02-15","2018-04-07"),"locked":("2018-04-08","2018-06-14")}
        for role,v in report["metrics"].items():
            for i,h in enumerate(horizons):
                metrics[f"{role}/rmse_h{h}"]=v["rmse"]["model"][i]
                metrics[f"{role}/coverage_h{h}"]=v["coverage"][i]
        lineage.update(source_url="https://www.kaggle.com/datasets/datasnaek/youtube-new",source_license="CC0-1.0",
                       source_snapshot_commit="5dc260b68ed054ba460b53817faa0158e9367c5f",
                       source_snapshot_sha256="09b4eb71295752705e472ebefeac9d2afab4177b7a818af795dea62744a48eb2",
                       source_attribution="Original datasnaek dataset, CC0; only historical aggregate date/category count/total retained",
                       full_source_retrieved_for_catalogue=False,prior_source_exposure=True)
        notes=["Original REJECT: mean, persistence and ridge win all five historical horizons, wide empirical intervals.",
               "Historical aggregate-only audit; no current/prospective claim, no content or individual records are included.",
               "Eight missing calendar days preserved; no interpolation; all histories and targets contiguous inside original blocks.",
               "Source raw rows previously discarded after stream digest; catalogue verifies only archived aggregate bytes, not individual source rows."]
        license="CC0-1.0"
    normal,splits={},{}
    for role,groups in (("train",list(range(12))),("dev",list(range(12,16))),("locked",list(range(16,20)))):
        if pos==117:
            assert report["groups"][role]==groups
            origins=np.array([(g,t) for g in groups for t in range(7,1201-max(horizons),2)])
            g,t=origins[:,0],origins[:,1]
            x=np.array([d["state"][a,b-7:b+1] for a,b in origins])
            y=d["state"][g[:,None],t[:,None]+np.asarray(horizons)]
            extra={"trajectory_id":g,"origin_index":t,"current_level":d["state"][g,t]}
            assert len(x)==report["window_counts"][role]
            if role=="train":
                for k,v in (("xm",x.mean(0)),("xs",x.std(0)),("ym",y.mean(0)),("ys",y.std(0))):
                    np.testing.assert_array_equal(norm[k],v)
            if role=="dev":
                with torch.no_grad():
                    pred=net(torch.as_tensor((x-norm["xm"])/norm["xs"],dtype=torch.float32)).numpy()*norm["ys"]+norm["ym"]
                np.testing.assert_allclose(np.quantile(abs(pred-y),.9,axis=0,method="higher"),norm["dev_width"],rtol=2e-6,atol=2e-6)
            if role=="locked":
                a=arrays(original["locked_predictions.npz"])
                for k,v in (("target",y),("group",g),("origin",t),("current_level",extra["current_level"])):
                    np.testing.assert_array_equal(a[k],v)
        else:
            lo,hi=blocks[role]
            selected=(d["dates"]>=lo)&(d["dates"]<=hi)
            days=d["dates"][selected]
            v=d["values"][selected]
            cal=days.astype("datetime64[D]").astype(int)
            idx=[t for t in range(15,len(v)-max(horizons)) if np.all(np.diff(cal[t-15:t+max(horizons)+1])==1)]
            x=np.array([v[t-15:t+1] for t in idx])
            y=np.array([v[t+np.asarray(horizons)] for t in idx])
            origins=days[idx]
            extra={"origin_date":origins}
            a=arrays(original[f"{role}_predictions.npz"])
            np.testing.assert_array_equal(a["origins"],origins)
            np.testing.assert_array_equal(a["truth"],y)
            assert len(x)==report["metrics"][role]["windows"]
            if role=="train":
                np.testing.assert_array_equal(cpstate["mean"].numpy(),x.mean(0).astype(np.float32))
                np.testing.assert_array_equal(cpstate["std"].numpy(),x.std(0).astype(np.float32))
            if role=="dev":
                scores=np.sort(abs(a["predicted"]-y),axis=0)
                k=min(len(scores)-1,int(np.ceil((len(scores)+1)*.9))-1)
                np.testing.assert_array_equal(scores[k],a["radius"])
        rows={**{k:x[:,i] for i,k in enumerate(inputs)},**{k:y[:,i] for i,k in enumerate(outputs)},**extra}
        normal.update({f"{role}__{k}":v for k,v in rows.items()})
        splits[role]={"n":len(x),"description":"Exact causal original windows, separate groups or chronological contiguous blocks"}
    assert all(not any(t in b for t in BAD) for b in [*original.values(),raw])
    if pos==118:
        # Only aggregate dataset, numeric forecast evidence, report and plot; not raw source rows.
        allowed={"model.pt","model_card.json","data.npz","reference.json","data.sha256","campaign.png",
                 "train_predictions.npz","dev_predictions.npz","locked_predictions.npz","tests.log","generate.log","fit.log"}
        assert set(original)<=allowed
        for k in ("train_predictions.npz","dev_predictions.npz","locked_predictions.npz"):
            assert set(arrays(original[k]))=={"origins","truth","predicted","radius","mean","persistence","ridge"}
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
                              "source_pr":pr,"source_commit":source,"final_evidence_commit":final,**lineage,
                              "publication_blockers":[],"geometry":None,"geometry_reason":"scalar time series"})
    tr=TrustReport([checagem_booleana("original forecast qualification",False,critica=True),
                    checagem_booleana("independent physical qualification",None)],model=name)
    card={"name":name,"version":"0.1.0","task":title,"description":"Exact original archived checkpoint, no refitting.",
          "inputs":[{"name":k,"unit":"1"} for k in inputs],"outputs":[{"name":k,"unit":"1"} for k in outputs],
          "validity_range":{k:[float(normal["train__"+k].min()),float(normal["train__"+k].max())] for k in inputs},
          "known_limitations":[*notes,"No engineering/production qualification or CAD/mesh."],
          "architecture":f"{len(inputs)}→64→64→5 "+("GELU" if pos==117 else "Tanh")+" MLP, original train-only normalization",
          "architecture_config":{"layers":[len(inputs),64,64,5]},"training_config":{"epochs":80,"seed":seed,"train_only_scaling":True},
          "cost":{"trainable_parameters":params},"validation_metrics":metrics,"reference_source":"Exact original numerical or historical aggregate observations",
          "data_lineage":{"dataset":ds,**lineage,"original_report":report,"source_commit":source,"final_evidence_commit":final},
          "provenance":{"solver":"original mathematical or historical retrospective study","seed":seed,"library_version":"1.2.0",
                        "commit":source,"data_hash":"sha256:"+raw_sha},"license":"apache-2.0","citation":pr,
          "tags":["experimental","research","forecast"],"trust_report":tr.to_dict()}
    dump(mdir/"model_card.json",card)
    def specs(p):
        return {f.name:{"sha256":sha(f.read_bytes()),"size":f.stat().st_size} for f in p.iterdir()}
    common={"version":"0.1.0","revision":"v0.1.0","published":False,"research_only":True,"source_pr":pr,"source_commit":source}
    m={**common,"adapter":adapter,"dataset":ds,"task":title,"tier":"experimental","group":"native research campaigns",
       "tags":["experimental","forecast"],"guard_metrics":[k for k in metrics if k.startswith("locked/")][:2],
       "card_tolerance":1e-5,"trust_decision":"REJECT","production_approved":False,
       "hf_repo":"PINNeAPPle-Labs/"+name.replace("_","-"),"repo_type":"model","files":specs(mdir)}
    data={**common,"title":title+" reference data","description":"Original native or nonidentifying historical aggregate observations and exact causal windows.",
          "license":license,"source":lineage.get("source_url",pr),"citation":lineage.get("source_attribution",pr),
          "verification":"Original archived metrics reproduced; REJECT, no physical or prospective qualification",
          "experimental":True,"tabular":True,"tags":["experimental","forecast"],"hf_repo":"PINNeAPPle-Labs/"+ds.replace("_","-"),
          "repo_type":"dataset","splits":splits,"split_rule":"Original disjoint trajectory groups or strictly disjoint chronological contiguous blocks.",
          "columns":{k:{"unit":"1","dtype":str(normal["train__"+k].dtype),"description":"Original source observation/target or causal origin"} for k in rows},
          "publication_blockers":[],"files":specs(ddir)}
    print(name,cp_sha,raw_sha,splits,flush=True)
    return name,m,ds,data


def main():
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    p.add_argument("archives",nargs=4,type=Path)
    a=p.parse_args()
    fragment={"models":{},"datasets":{}}
    for n in range(2):
        name,m,ds,d=build(117+n,a.archives[2*n],a.archives[2*n+1],a.output)
        fragment["models"][name]=m
        fragment["datasets"][ds]=d
    dump(a.output/"manifest.fragment.json",fragment)


if __name__=="__main__":
    main()
