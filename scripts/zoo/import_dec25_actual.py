"""Register original civil numerical and measured research results, preserving rejected gates."""
from __future__ import annotations
import argparse
import csv
import io
import json
import zipfile
from pathlib import Path
import numpy as np
from import_supplementary_contracts import arrays, dump, metadata, sha

ROOT = Path(__file__).resolve().parents[2]
BAD = (b"/workspace/", b"/home/agent/", b"/tmp/", b"libfile_", b"HF_TOKEN",
       b"Authorization:", b"ghp_", b"@gmail.com")

def archive(directory, file):
    p = directory / file
    with zipfile.ZipFile(p) as z:
        d = {n: z.read(n) for n in z.namelist() if not n.endswith("/")}
    assert all(".." not in Path(k).parts and not k.startswith("/") for k in d)
    return d, sha(p.read_bytes())

def select(data, predicate):
    return {k:v for k,v in data.items() if predicate(k) and not any(x in v for x in BAD)}

def stage(out, name, pr, commit, bundles, selected, normal, splits, title, desc, verdict, license="Apache-2.0", verification=None, units=None, extras=None, geometry=None):
    original = {f"{i}/{k}": v for i,(d,_) in enumerate(bundles) for k,v in d.items()}
    source_manifest = {f"{i}/{k}": sha(v) for i,(d,_) in enumerate(bundles) for k,v in d.items()}
    extra = {"tags":["experimental","actual-research"],"split_rule":"Original independent case groups; no artificial samples"}
    card = {"source_commit":commit,"files":[{"name":k,"sha256":sha(v),"bytes":len(v)} for k,v in original.items()]}
    e = dict(selected)
    report={"status":verdict,"scope":desc,"original_archive_digests":[s for _,s in bundles],"no_production_approval":True}
    e["campaign/report.json"]=json.dumps(report,indent=2).encode()
    e["original_archive_manifest.json"]=json.dumps({"source_archives":[s for _,s in bundles],"original_member_hashes":source_manifest,"distributed":{k:sha(v) for k,v in selected.items()},"omissions":"Only rights-cleared selected original research bytes; source code remains pinned; full package retained privately. No runtime-private paths or third-party executables."},indent=2).encode()
    assert not any(x in v for v in e.values() for x in BAD)
    if extras: extra.update(extras)
    ent=metadata(out,name,pr,card,e,bundles[0][1],normal,splits,title,desc,verification or f"Original status {verdict}; research only, no production or experimental qualification inferred.",license=license,extra=extra)
    for k,unit in (units or {}).items():
        ent["columns"][k]["unit"]=unit
    return ent

def main(inp,out):
    result={"models":{},"datasets":{}}
    ds=result["datasets"]
    def a(file): return archive(inp,file)
    def cols(rows, fields, split="reference"):
        return {split+"__"+k:np.asarray([r[k] for r in rows]) for k in fields}

    c=a("cfd_safe_catalog_package.zip")
    assert c[1]=="be8f703a3d50820002aa645d54e55587d6d04f518e3003015f62bace3e7727fb"
    d=c[0]; arr=arrays(d["verified_campaign/dataset.npz"])
    assert arr["X"].shape==(12,5) and arr["Y"].shape==(12,2)
    names=list(arr["input_names"])+list(arr["output_names"]); data={}
    groups=np.concatenate([arr[s] for s in ("train","val","test","shift")])
    assert len(set(groups))==12
    for s in ("train","val","test","shift"):
        for i,k in enumerate(names):
            data[s+"__"+k]=np.hstack([arr["X"],arr["Y"]])[arr[s],i]
        data[s+"__group"]=arr["groups"][arr[s]]
    raw=a("verified_cfd_campaign_raw.zip")
    # Actual original CAD STL only; full mesh fields retained separately, no vendor/runtime code.
    geom=select(raw[0],lambda k:k.endswith("/cad/geometry.stl"))
    assert len(geom)==12
    ref=a("verified_native_heated_pipe_3levels.zip")
    selected=select(d,lambda k:k.endswith((".npz",".json",".csv")))
    selected.update(geom)
    selected.update(select(raw[0],lambda k:k.endswith(("/post/measured.json","/post/fields.png","/post/mesh.png"))))
    selected.update(select(ref[0],lambda k:k.endswith("civil_cfd_refinement.json")))
    name="campaign_civil_heated_pipe_corrected_cfd_data"
    ds[name]=stage(out,name,4014,"e82654d3a1f1ea728b3d939b83b026836943e350",[c,raw,ref],selected,data,{s:{"n":len(arr[s]),"description":"Original geometry-disjoint partition"} for s in ("train","val","test","shift")},"Corrected native OpenFOAM heated water pipe QoI","12 actual corrected CIVIL steady laminar water-pipe simulations, scalar pressure drop and Nu native labels, original group split and CAD surfaces; compact evidence, complete field directories privately retained.","REJECT",units=dict(zip(names,["mm","mm","mm","1","1","Pa","1"])),geometry=geom)
    idx=out/"assets/datasets"/name/"evidence.json"
    record=json.loads(idx.read_text()); record["trained_neural_model"]=True
    record["trained_model_scope"]="Original actual scalar QoI MLP, REJECT; included numeric weights, no field model."
    dump(idx,record)
    ds[name]["files"]["evidence.json"]={"sha256":sha(idx.read_bytes()),"size":idx.stat().st_size}
    # Separate numerical refinement is part of the same evidence, not counted as a second geometry campaign.
    s=a("Structural-Campaign-Data.zip"); p=a("Structural-POD-Ridge-Research-Smoke.zip")
    met=json.loads(p[0]["metrics.json"]); inds=met["split"]["indices"]; assert met["qualification"]=="REJECT"
    sm=json.loads(s[0]["struct-campaign-native/manifest.json"]); samples=sorted((x for x in s[0] if x.endswith(".npz")))
    assert len(samples)==6 and sm["n_ok"]==6
    sa=[arrays(s[0][x]) for x in samples]
    data={}
    for split,ix in inds.items():
        for j,k in enumerate(sa[0]["names"]):
            data[split+"__"+str(k)]=np.asarray([sa[i]["design"][j] for i in ix])
        data[split+"__tag"]=np.asarray([Path(samples[i]).stem for i in ix])
        data[split+"__group"]=np.asarray(met["split"]["group_ids"])[ix]
    sub=select(s[0],lambda k:k.endswith((".npz",".json"))); sub.update(select(p[0],lambda k:k.endswith((".npz",".json")) and k!="pod_ridge_model.npz"))
    refine=[a(x) for x in ("Structural-Campaign-Native-Evidence.zip","Structural-Native-Mesh-Refinement.zip","Structural-Actual-Load-Linearity.zip","Structural-Projection-Refinement.zip")]
    for q,(e,_) in enumerate(refine): sub.update({f"refinement_{q}/{k}":v for k,v in select(e,lambda k:k.endswith((".json",".npz",".geo")) and not k.endswith("part.inp")).items()})
    # Geometry pack independent of POD; native mesh nodes/connectivity exact sample arrays.
    geom={k:s[0][k] for k in samples}
    name2="campaign_civil_structural_six_native_cases_data"
    ds[name2]=stage(out,name2,4018,"7d7c1b5fbf2645b797b440610e311ebf831ddf86",[s,p,*refine],sub,data,{k:{"n":len(v),"description":"Original independent geometry groups"} for k,v in inds.items()},"CalculiX six civil structural research cases","Actual C3D4 native field and geometry arrays, occupancy, displacements, stresses; stress surrogate not trained; native refinement and projection evidence retained.","REJECT",units={str(k):"m" for k in sa[0]["names"]},geometry=geom)

    w=a("PINNeAPPle-native-wall-channel-FV.zip"); r=json.loads(w[0]["metrics.json"]); rows=[{"case":k,"grid_n":v["config"]["shape"][0],"steps":v["config"]["steps"]} for k,v in r.items() if "config" in v]
    name="campaign_native_civil_wall_channel_fv_data"
    ev=select(w[0],lambda k:not k.startswith("source/") and k.endswith((".json",".npz",".png",".txt")))
    ds[name]=stage(out,name,4020,"03d92ed4916f355da8545d47e37f0ae3a42a114d",[w],ev,cols(rows,("case","grid_n","steps")),{"reference":{"n":len(rows),"description":"Original numerical refinement configurations"}},"Native low-speed rectangular wall channel finite-volume reference","Ten actual numerical tests, six archived native velocity/pressure/mesh arrays; no neural or experimental claim.","NOT_RUN")

    f=a("native_tet_raw.zip"); r=json.loads(f[0]["final/report.json"]); rows=r["rows"]
    name="campaign_native_regional_tet_elasticity_data"
    ev=select(f[0],lambda k:k.startswith("final/") and k.endswith((".json",".npz",".png")))
    ds[name]=stage(out,name,4044,"c382220a087c75d129806b0f028e91842b9e9b6b",[f],ev,cols(rows,("n","order","nodes","elements","L2_rel","stress_L2_rel")),{"reference":{"n":len(rows),"description":"Original regional tetrahedral static numerical verification"}},"Native regional P1/P2 tetrahedral FEM","Actual regional elasticity displacement, stress, quadrature, reactions and connectivity; no physical specimen validation.","REVIEW")

    cl=a("PINNeAPPle_Plummer_Cluster_Evidence.zip"); r=json.loads(cl[0]["outputs/metrics.json"])
    name="campaign_astro_plummer_equilibrium_data"
    ev=select(cl[0],lambda k:k.startswith("outputs/") or k=="SHA256SUMS.txt")
    normal={"reference__"+k:np.asarray(r[k]) for k in ("time","ks_3d","ks_projected","half_mass_radius","virial_ratio")}
    ds[name]=stage(out,name,4041,"58b3ec9e2bfde5679f38edd141dc4b069789c744",[cl],ev,normal,{"reference":{"n":5,"description":"Five actual archived dimensionless tracer snapshots"}},"Collisionless Plummer cluster numerical equilibrium","12,000 synthetic tracers in static dimensionless Plummer potential; actual positions/velocities and Blender CSV; no observation, no NN.","NOT_RUN")

    fl=a("PINNeAPPle_experimental_flume.zip"); rows=list(csv.DictReader(io.StringIO(fl[0]["measured_and_predicted.csv"].decode())))
    normal={"reference__"+k:np.asarray([float(r[k]) if k!="headline_interior" else r[k]=="True" for r in rows]) for k in rows[0]}
    name="campaign_experimental_lab_flume_celerity_data"
    ev=select(fl[0],lambda k:k.endswith((".json",".npz",".png",".csv",".md",".txt")) and not k.endswith("SHA256SUMS.txt"))
    ds[name]=stage(out,name,4042,"b544b83e7d9592623c415995fdb69113000da875",[fl],ev,normal,{"reference":{"n":12,"description":"12 CC BY 4.0 actual measured front celerities; 6 headline interiors"}},"Laboratory water flume measured and native shallow-water comparison","Vosoughi et al. (2021), Data in Brief 36, 107082, Tables 3–5, DOI 10.1016/j.dib.2021.107082, CC BY 4.0. Depth arrays are numerical predictions, not measurements. Experimental front comparison not validated: interior relative L2 13.29%.","NOT_RUN",license="CC-BY-4.0",verification="Numerical research comparison against published measured celerity; discrepancy remains; no VeriPhysics PASS or industrial qualification.",units={k:("m/s" if k.endswith("_m_s") else "m" if k.endswith("_m") else "1") for k in rows[0]})
    fe=a("PINNeAPPle_Experimental_FEM_DIC.zip"); r=json.loads(fe[0]["results.json"])
    name="campaign_experimental_cantilever_dic_data"
    ev=select(fe[0],lambda k:k.endswith((".json",".npz",".png",".md",".txt")))
    assert len(r)==15
    normal=cols(r,("material","mesh","dynamic_E_Pa","dynamic_freq_Hz","DIC_static_mm","FE_static_mm","relative_error_pct","elements","nodes"))
    ds[name]=stage(out,name,4043,"98beaa60c631b617a46a6862b0c46ec9262ba414",[fe],ev,normal,{"reference":{"n":15,"description":"15 native solves, three repeated measured material observations across five meshes"}},"Native FEM vs measured DIC cantilever deflection","Loh et al. Electronics 2022, 11(18) 2826, Table 4 DOI 10.3390/electronics11182826 (CC BY 4.0): measured deflection vs native FEM; finest MAPE 5.25036%; no certified validation.","NOT_RUN",license="CC-BY-4.0",units={"dynamic_E_Pa":"Pa","dynamic_freq_Hz":"Hz","DIC_static_mm":"mm","FE_static_mm":"mm","relative_error_pct":"%"})
    hs=a("PINNeAPPle_HST_observational_astronomy.zip"); aobs=arrays(hs[0]["observation_measurements.npz"]); hc=json.loads(hs[0]["catalog.json"])
    for k,v in hc["artifact_files_sha256"].items(): assert sha(hs[0][k])==v
    normal={"reference__"+k:aobs[k] for k in ("wavelength","flux","sigma","dq","reference_flux","reference_comparison_mask","holdout_mask")}
    name3="hst_wfc3_stis_real_observations"
    ev=select(hs[0],lambda k:k.endswith((".json",".npz",".png",".md")) and k!="continuum_model.npz")
    ds[name3]=stage(out,name3,4045,"56e684b1329f135e21955f1aa27271995536209b",[hs],ev,normal,{"reference":{"n":1024,"description":"1024 measured STIS spectral pixels; original quality/masks retained"}},"Real HST WFC3 image and STIS spectrum","Derived calibrated MAST NASA/ESA Hubble public observations (CC0); WFC3 detector image arrays and STIS spectral errors/masks, CALSPEC reference shares calibration, not independent telescope verification.","NOT_RUN",license="CC0-1.0",units={"wavelength":"angstrom","flux":"erg / (s cm2 angstrom)","sigma":"erg / (s cm2 angstrom)","reference_flux":"erg / (s cm2 angstrom)"})
    # Original checkpoints remain numeric NPZ and retain true model-specific verdict.
    def model(name,dataset,pr,commit,weights,adapter,task,inputs,outputs,limits,metrics,verdict,arch,train):
        dest=out/"assets/models"/name;dest.mkdir(parents=True)
        with np.load(io.BytesIO(weights),allow_pickle=False) as f:
            assert all(np.all(np.isfinite(f[k])) for k in f.files if f[k].dtype.kind in "fiu")
        (dest/"weights.npz").write_bytes(weights)
        inputs=[{"name":n,"unit":u} for n,u in inputs];outputs=[{"name":n,"unit":u} for n,u in outputs]
        card={"name":name,"version":"0.1.0","task":task,"description":task,"inputs":inputs,"outputs":outputs,"validity_range":limits,"architecture":arch,"architecture_config":{"adapter":adapter},"training_config":train,"validation_metrics":metrics,"reference_source":f"Original source PR #{pr}, locked numerical/observed reference", "data_lineage":{"dataset":dataset,"original_checkpoint_sha256":sha(weights),"source_commit":commit,"original_decision":verdict},"known_limitations":["Research archive only: not production approved; no extra certification inferred.","Inference only; extrapolation refused unless explicitly requested for research diagnosis."],"citation":f"https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/{pr}","license":"apache-2.0","tags":["experimental"],"trust_report":{"decisao":verdict}}
        config={"adapter":adapter}
        dump(dest/"config.json",config);dump(dest/"model_card.json",card)
        result["models"][name]={"version":"0.1.0","revision":"v0.1.0","published":False,"research_only":True,"source_pr":card["citation"],"source_commit":commit,"adapter":adapter,"weights_format":"npz","dataset":dataset,"task":task,"tier":"experimental","group":"native research campaigns","tags":["experimental"],"guard_metrics":list(metrics),"card_tolerance":1e-5,"trust_decision":verdict,"production_approved":False,"hf_repo":"PINNeAPPle-Labs/"+name.replace("_","-"),"repo_type":"model","files":{f.name:{"sha256":sha(f.read_bytes()),"size":f.stat().st_size} for f in dest.iterdir()}}
    ccard=json.loads((inp/"cfd_native_catalog.json").read_text()); schema=json.loads((inp/"mlp_safe_schema.json").read_text())
    cmetrics={"test/"+k+"_rmse":v["rmse"] for k,v in ccard["metrics"]["test"]["per_output"].items()}
    model("campaign_civil_heated_pipe_scalar_mlp","campaign_civil_heated_pipe_corrected_cfd_data",4014,"e82654d3a1f1ea728b3d939b83b026836943e350",d["verified_campaign/mlp_safe_weights.npz"],"civil_heated_pipe_npz","Corrected native civil heated pipe Nu and pressure-drop MLP",list(zip(schema["input_names"],schema["input_units"])),list(zip(schema["output_names"],schema["output_units"])),schema["ood"]["bounds"],cmetrics,"REJECT","5-64-64-64-2 SiLU MLP",{"optimizer_steps":80,"seed":1729,"best_validation_step":48})
    train=inds["train"]; limits={str(k):[float(min(sa[i]["design"][j] for i in train)),float(max(sa[i]["design"][j] for i in train))] for j,k in enumerate(sa[0]["names"])}
    locked=met["locked"][0]
    model("campaign_civil_structural_pod_ridge_smoke",name2,4018,"7d7c1b5fbf2645b797b440610e311ebf831ddf86",p[0]["pod_ridge_model.npz"],"civil_structural_pod_ridge_npz","Civil structural displacement-only POD/ridge research smoke",[(str(k),"m") for k in sa[0]["names"]],[("displacement","m")],limits,{"test/grid_relative_l2":locked["grid_relative_l2"],"test/native_relative_l2":locked["native_relative_l2"]},"REJECT","Rank-3 POD plus ridge, 24×24×169×3 field",{"train_geometries":4,"validation_geometries":1,"test_geometries":1,"alpha":met["alpha"],"reference_load_n":600})
    h=arrays(hs[0]["continuum_model.npz"]); hr=json.loads(hs[0]["results.json"])["spectrum"]["continuum"]
    model("hst_stis_grw70_empirical_continuum_v1",name3,4045,"56e684b1329f135e21955f1aa27271995536209b",hs[0]["continuum_model.npz"],"hst_empirical_continuum_npz","Weighted empirical astronomical continuum, not a neural model",[("wavelength","angstrom")],[("flux","erg / (s cm2 angstrom)")],{"wavelength":h["training_bounds"].tolist()},{"heldout/relative_l2":hr["holdout_relative_l2"],"train/reduced_chi_squared":hr["reduced_chi_squared"]},"REVIEW","Weighted polynomial degree 2",{"train_pixels":476,"heldout_pixels":117,"no_veriphysics_report":True})
    hst_card=out/"assets/models/hst_stis_grw70_empirical_continuum_v1/model_card.json"
    c=json.loads(hst_card.read_text()); c["data_lineage"]["original_decision"]="NOT_RUN"; c["data_lineage"]["catalogue_research_decision"]="REVIEW"
    c["known_limitations"].append("REVIEW is catalogue research admission, not a VeriPhysics report; original VeriPhysics NOT_RUN.")
    dump(hst_card,c)
    result["models"]["hst_stis_grw70_empirical_continuum_v1"]["files"]["model_card.json"]={"sha256":sha(hst_card.read_bytes()),"size":hst_card.stat().st_size}
    dump(out/"manifest.fragment.json",result)
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("inputs",type=Path);p.add_argument("out",type=Path);a=p.parse_args();main(a.inputs,a.out)
