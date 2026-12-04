"""Independent, single-condition rotor-strip power proxy; no AEP claim."""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from model_artifact import load_weights, predict_physical
from run_fno import block_average
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.stats import kendalltau, spearmanr

from pinneapple_veriphysics.ledger import EvidenceLedger, sha256_json

# Measured in native pixels; these are sampling conventions, not rotor specifications.
SCHEMES=((16,8),(8,8),(24,8),(16,4),(16,12))


def sample(u,pixels,step,upstream,half_width):
    """Crosswind line mean evaluated strictly upwind of each rotor center."""
    if u.shape!=(400//step,400//step):
        raise ValueError("field grid does not cover this domain")
    center=(step-1)/2
    xx=np.repeat(pixels[:,0,None]-upstream, nine := 9, axis=1)
    yy=pixels[:,1,None]+np.linspace(-half_width,half_width,nine)[None,:]
    coords=np.stack(((yy-center)/step,(xx-center)/step))
    if (coords<0).any() or (coords>u.shape[0]-1).any():
        raise ValueError("rotor-strip probe outside modeled domain")
    out=map_coordinates(u,coords,order=1,mode="nearest").mean(1)
    if not np.isfinite(out).all():
        raise ValueError("nonfinite rotor-strip velocity")
    return out


def proxy(u,pixels,step,upstream,half_width,inflow):
    speed=sample(u,pixels,step,upstream,half_width)
    cube=np.maximum(speed,0)**3
    return float(cube.mean()/inflow**3),float(cube.sum()),float(speed.min())


def stats(ref,val):
    ref,val=map(lambda q:np.array(q,dtype=float),(ref,val))
    abs_pp=100*np.abs(ref-val)
    dr=[]
    dv=[]
    for i,j in itertools.combinations(range(len(ref)),2):
        dr.append(np.sign(ref[i]-ref[j]))
        dv.append(np.sign(val[i]-val[j]))
    a,b=np.array(dr),np.array(dv)
    mask=(a!=0)
    return {"spearman":float(spearmanr(ref,val).statistic),"kendall_tau":float(kendalltau(ref,val).statistic),
            "median_absolute_error_percentage_points":float(np.median(abs_pp)),
            "pair_agreement":float(np.mean(a[mask]==b[mask])),
            "top_3_overlap":int(len(set(np.argsort(ref)[-3:])&set(np.argsort(val)[-3:]))),
            "pairs_reference_nontied":int(mask.sum())}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    root=Path(__file__).parent
    m=json.loads((root/"model_manifest.json").read_text())
    weights=root/"models"/m["file"]
    assert hashlib.sha256(weights.read_bytes()).hexdigest()==m["sha256"]
    r=json.loads((root/"wind_fno_results.json").read_text())
    cases=r["case_ids"]["test"]
    if set(cases)&set(r["case_ids"]["train"]+r["case_ids"]["validation"]):
        raise ValueError("test ID leakage")
    torch.set_num_threads(2)
    model=load_weights(weights)
    rows={str(s):[] for s in SCHEMES}
    digests={}
    for i in cases:
        pref=a.dataset/f"{i:03d}"
        paths=[pref.with_name(pref.name+f"_{s}.npy") for s in ("u","pixels")]
        u,x=(np.load(p0,allow_pickle=False) for p0 in paths)
        digests[i]=[hashlib.sha256(p0.read_bytes()).hexdigest() for p0 in paths]
        inflow=float(u[:,0].mean())
        if inflow<=0 or np.ptp(u[:,0])>1e-6:
            raise ValueError("expected known uniform inlet")
        mask=np.zeros((50,50),dtype=np.float32)
        np.add.at(mask,(x[:,1]//8,x[:,0]//8),1.)
        inp=np.stack((gaussian_filter(mask,.7)*4,np.full_like(mask,inflow/15)))
        yh=predict_physical(model,torch.from_numpy(inp[None]),[inflow])[0,0].numpy()
        cfd50=block_average(u)
        for s in SCHEMES:
            native,raw,low=proxy(u,x,1,*s,inflow)
            coarse,_,_=proxy(cfd50,x,8,*s,inflow)
            pred,raw_hat,min_u=proxy(yh,x,8,*s,inflow)
            rows[str(s)].append({"id":i,"inlet_m_s":inflow,"turbines":len(x),"native_cfd":native,
                                 "coarse_cfd":coarse,"fno":pred,"raw_cubic_cfd":raw,"raw_cubic_fno":raw_hat,
                                 "min_native_sample_m_s":low,"min_fno_sample_m_s":min_u})
    assessments={}
    for s,r0 in rows.items():
        def cols(name,r0=r0):
            return [r[name] for r in r0]
        assessments[s]={"FNO_vs_coarse_CFD":stats(cols("coarse_cfd"),cols("fno")),
                        "FNO_vs_native_CFD":stats(cols("native_cfd"),cols("fno")),
                        "coarsening_effect":stats(cols("native_cfd"),cols("coarse_cfd")),
                        "raw_cubic_power_proxy_rank":{k:v for k,v in stats(cols("raw_cubic_cfd"),cols("raw_cubic_fno")).items() if k!="median_absolute_error_percentage_points"}}
    sel=str(SCHEMES[0])
    prim=assessments[sel]["FNO_vs_native_CFD"]
    fine=rows[sel]
    ledger=EvidenceLedger()
    provenance=sha256_json({"archived_model":m["sha256"],"input_files":digests,"runner":Path(__file__).read_text()})
    for label,ok,res in [
        ("frozen_model_and_16_heldout_cases",len(cases)==16,{"cases":len(cases),"model_sha256":m["sha256"]}),
        ("positive_primary_rotor_strip_samples",all(x["min_fno_sample_m_s"]>0 for x in fine),{"min_m_s":min(x["min_fno_sample_m_s"] for x in fine)}),
        ("screening_rank_spearman_at_least_0_8",prim["spearman"]>=.8,{"rho":prim["spearman"],"cutoff":.8}),
    ]:
        with ledger.run(label,inputs_sha256=provenance,tool="check_power_proxy.py") as e:
            e.outputs=res
            e.passed=ok
    report={"scope":"single operating condition per layout; cubed normalized axial velocity sampled on a horizontal strip; NOT AEP",
            "archive":r["archive"],"model_sha256":m["sha256"],"primary_scheme_native_pixels":list(SCHEMES[0]),
            "aggregate":assessments,"test_results_primary":fine,
            "not_evaluated":["official turbine power curve","rotor disk averaging","warm/cold starts","annual wind rose","AEP reproduction"],
            "evidence":[e.to_dict() for e in ledger.entries]}
    (a.out/"power_proxy_results.json").write_text(json.dumps(report,indent=2)+"\n")
    with (a.out/"power_proxy_heldout.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(fine[0]))
        w.writeheader()
        w.writerows(fine)
    render(a.out,fine,assessments,sel)
    print(json.dumps(assessments,indent=2))


def render(out,rs,summary,sel):
    fig,ax=plt.subplots(1,2,figsize=(11.3,4.7),layout="constrained")
    c=np.array([r["native_cfd"] for r in rs])
    f=np.array([r["fno"] for r in rs])
    co=np.array([r["coarse_cfd"] for r in rs])
    lim=(min(c.min(),f.min(),co.min())-.02,max(c.max(),f.max(),co.max())+.02)
    ax[0].plot(lim,lim,"--",color="0.55",label="Equal proxy")
    ax[0].scatter(c,co,marker="x",color="#ca6c32",label="Same CFD, 50×50")
    ax[0].scatter(c,f,color="#157aae",label="PINNeAPPle FNO")
    for row,x,y in zip(rs,c,f,strict=True):
        ax[0].annotate(str(row["id"]),(x,y),xytext=(3,3),textcoords="offset points",fontsize=7)
    ax[0].set(xlim=lim,ylim=lim,xlabel="Native CFD normalized cubic proxy",ylabel="Proxy from coarse CFD / FNO",
              title="16 held-out layouts · primary strip")
    ax[0].legend(fontsize=8)
    x=np.arange(len(summary))
    ax[1].bar(x-.19,[r["FNO_vs_native_CFD"]["spearman"] for r in summary.values()],.38,label="FNO vs native CFD")
    ax[1].bar(x+.19,[r["coarsening_effect"]["spearman"] for r in summary.values()],.38,label="Coarse vs native CFD")
    ax[1].set(ylim=(-1,1),xticks=x,xticklabels=list(summary),ylabel="Spearman rank correlation",
              xlabel="(Upstream offset, strip half-width), native pixels",title="Sensitivity to rotor sampling")
    ax[1].axhline(.8,color="#ae574a",linestyle=":",label="Screening cutoff 0.8")
    ax[1].legend(fontsize=8)
    for panel in ax:
        panel.grid(alpha=.18)
    fig.suptitle("PI-DeepWFLO · normalized power proxy, not annual production",weight="bold")
    fig.savefig(out/"pi-deepwflo-power-ranking.png",dpi=155)
    plt.close(fig)


if __name__=="__main__":
    main()
