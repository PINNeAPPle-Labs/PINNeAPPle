"""Run the preregistered Berea 3A-2 reduced oil/water displacement qualification audit."""
from pathlib import Path
import hashlib, inspect, json, time
import numpy as np
from pinneapple_simulation.oilfield.reservoir import ReservoirConfig, simulate_reservoir
from matplotlib.figure import Figure

ROOT=Path(__file__).resolve().parent
LOCKS={"protocol.json":"08962651f19f8b5fc9b8d1d199cece44ea9ddecae217aa920a65bc1f8946e95a",
 "pressure_observations.csv":"84d353bfd5a92b6726742893ebf9545417325149d893ab275662df8a39f1d98d",
 "recovery_observations.csv":"37f09dbed8cd00e654ae6b40cb1adf4d2d708b26a8ed3464da8f6420d8235e43"}
def load_locked():
    for name,expected in LOCKS.items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=expected:raise ValueError("input changed: "+name)
    protocol=json.loads((ROOT/"protocol.json").read_text())
    source=Path(inspect.getsourcefile(simulate_reservoir)).read_bytes()
    blob=hashlib.sha1(f"blob {len(source)}\0".encode()+source).hexdigest()
    if blob!=protocol["core_file_blob"]:raise ValueError(f"Core solver differs from reviewed blob {blob}")
    return protocol
def metric(pred,obs):
    err=pred-obs
    return {"MAE":float(np.mean(abs(err))),"RMSE":float(np.sqrt(np.mean(err**2))),
            "max_absolute_error":float(np.max(abs(err)))}
def run():
    p=load_locked();phys=p["physical_inputs"];g=p["gates"];num=p["numerics"]
    po=np.loadtxt(ROOT/"pressure_observations.csv",delimiter=",",skiprows=1)
    ro=np.loadtxt(ROOT/"recovery_observations.csv",delimiter=",",skiprows=1)
    L=phys["length_mm"]*1e-3;A=np.pi*(phys["diameter_mm"]*1e-3)**2/4
    K=phys["gas_perm_mD"]*9.869233e-16
    sw0=phys["initial_water"];sor=phys["residual_oil"];span=1-sw0-sor
    pv=phys["confined_pore_volume_ml"]*1e-6;mobile=pv*span
    muw=phys["water_viscosity_cP_at20C"]*1e-3
    muo=phys["oil_viscosity_cP_at20C"]*1e-3
    # Absorb measured phase endpoint factors exactly into effective viscosities.
    mw=muw*phys["gas_perm_mD"]/phys["effective_water_perm_mD"]
    mo=muo*phys["gas_perm_mD"]/phys["effective_oil_perm_mD"]
    q=phys["rate_ml_per_hr"]*1e-6/3600;out=phys["outlet_pressure_pa"]
    dp_ref=q*L*mw/(A*K)
    def one(n,mo_eff=mo):
        cfg=ReservoirConfig(cells=n,length_m=L,area_m2=A,porosity=mobile/(A*L),
            permeability_m2=K,water_viscosity_pa_s=mw,oil_viscosity_pa_s=mo_eff,
            rate_m3_s=q,outlet_pressure_pa=out,initial_water=0.)
        start=time.monotonic()
        r=simulate_reservoir(cfg,days=num["tm_max"]*mobile/q/86400,frames=num["frames"])
        wall=time.monotonic()-start
        tm=q*r.time_s/mobile;rec=r.oil_out_m3/mobile
        S=r.saturation;mob=S[:,0]**2/mw+(1-S[:,0])**2/mo_eff
        # The returned pressure at first cell center is reconstructed to the inlet face
        # using the same cell's physical Darcy pressure gradient; no new calibration.
        drop=r.pressure_pa[:,0]-out+q*L/(2*n*A*K*mob)
        normalized=drop/dp_ref
        inventory_water=mobile*S.mean(axis=1)
        errors=[np.max(abs(inventory_water-inventory_water[0]-q*r.time_s+r.water_out_m3)),
         np.max(abs(-inventory_water+inventory_water[0]+r.oil_out_m3)),
         np.max(abs(r.water_out_m3+r.oil_out_m3-q*r.time_s)),
         np.max(abs(r.water_in_m3-q*r.time_s))]
        conserv=float(max(errors)/mobile)
        sat=float(max(0,-np.min(S),np.max(S)-1))
        pp=np.interp(po[:,0],tm,normalized);rp=np.interp(ro[:,0],tm,rec)
        meta={"cells":n,"wall_s":wall,"conservation_scaled_mobile_PV":conserv,"saturation_bound_violation":sat,
              "pressure":metric(pp,po[:,1]),"recovery":metric(rp,ro[:,1])}
        return meta,tm,normalized,rec,pp,rp,r
    runs=[one(n) for n in num["cells"]]
    fine=runs[-1];prev=runs[-2]
    press_mesh=float(np.mean(abs(fine[4]-prev[4])));rec_mesh=float(np.mean(abs(fine[5]-prev[5])))
    # Independently predeclared temperature-related endpoint-ratio sensitivity, no gate replacement.
    secondary=one(num["cells"][-1],mw*phys["reported_endpoint_mobility_ratio"])
    meta=fine[0];tests={
        "min_pressure_points":(len(po),g["min_pressure_points"],">="),
        "min_recovery_points":(len(ro),g["min_recovery_points"],">="),
        "normalized_pressure_MAE":(meta["pressure"]["MAE"],g["normalized_pressure_MAE_max"],"<="),
        "normalized_pressure_max_abs_error":(meta["pressure"]["max_absolute_error"],g["normalized_pressure_max_abs_error"],"<="),
        "normalized_recovery_RMSE":(meta["recovery"]["RMSE"],g["normalized_recovery_RMSE_max"],"<="),
        "normalized_recovery_max_abs_error":(meta["recovery"]["max_absolute_error"],g["normalized_recovery_max_abs_error"],"<="),
        "finest_two_pressure_MAE_difference":(press_mesh,g["finest_two_pressure_MAE_difference_max"],"<="),
        "finest_two_recovery_MAE_difference":(rec_mesh,g["finest_two_recovery_MAE_difference_max"],"<="),
        "conservation_scaled_mobile_PV":(max(r[0]["conservation_scaled_mobile_PV"] for r in runs),g["conservation_scaled_mobile_PV_max"],"<="),
        "saturation_bound_violation":(max(r[0]["saturation_bound_violation"] for r in runs),g["saturation_bound_violation_max"],"<=")}
    checks={k:{"value":float(v),"limit":lim,"criterion":op,
        "pass":bool(np.isfinite(v) and (v<=lim if op=="<=" else v>=lim))} for k,(v,lim,op) in tests.items()}
    status="PASS_LIMITED" if all(x["pass"] for x in checks.values()) else "REJECT_LIMITED"
    report={"status":status,"source_commit":p["source_commit"],"core_file_blob":p["core_file_blob"],
        "scope":p["mapping"],"inputs_sha256":LOCKS,"derived":{"area_m2":A,"mobile_pore_volume_ml":mobile*1e6,
        "confined_porosity":pv/(A*L),"effective_porosity":mobile/(A*L),"nominal_mobility_ratio":mo/mw,
        "pressure_reference_pa":dp_ref,"final_time_h":num["tm_max"]*mobile/q/3600},
        "runs":[x[0] for x in runs],"secondary_reported_mobility_ratio":secondary[0],
        "checks":checks,"qualification":"Endpoint-conditioned research trajectory only; not absolute recovery, real field, OPM Flow or commercial qualification."}
    (ROOT/"results.json").write_text(json.dumps(report,indent=2)+"\n")
    np.savetxt(ROOT/"pressure_comparison.csv",np.column_stack([po[:,0],po[:,1],fine[4],prev[4],secondary[4]]),
        delimiter=",",header="tm,observed_norm_pressure,prediction_480,prediction_240,secondary_M042",comments="")
    np.savetxt(ROOT/"recovery_comparison.csv",np.column_stack([ro[:,0],ro[:,1],fine[5],prev[5],secondary[5]]),
        delimiter=",",header="tm,observed_mobile_recovery,prediction_480,prediction_240,secondary_M042",comments="")
    R=fine[-1]
    np.savez_compressed(ROOT/"native_fields.npz",time_s=R.time_s,x_m=(np.arange(R.config.cells)+.5)*L/R.config.cells,
        water_saturation_physical=sw0+span*R.saturation,pressure_pa=R.pressure_pa,
        water_out_m3=R.water_out_m3,oil_out_m3=R.oil_out_m3,water_in_m3=R.water_in_m3)
    fig=Figure(figsize=(11,8),layout="constrained")
    ax=fig.subplots(2,2)
    for r in runs:
        ax[0,0].plot(r[1],r[2],label=f"{r[0]['cells']} cells",alpha=.75)
        ax[0,1].plot(r[1],r[3],label=f"{r[0]['cells']} cells",alpha=.75)
    ax[0,0].scatter(po[:,0],po[:,1],marker="o",facecolors="none",edgecolors="black",label="Digitized experiment",zorder=4)
    ax[0,1].scatter(ro[:,0],ro[:,1],marker="o",facecolors="none",edgecolors="black",label="Digitized experiment",zorder=4)
    ax[0,0].set(ylabel="Pressure drop / endpoint water pressure drop",xlabel="Injected mobile pore volumes",title="Pressure trajectory")
    ax[0,1].set(ylabel="Fraction of mobile oil produced",xlabel="Injected mobile pore volumes",title="Recovery trajectory")
    ax[0,0].legend(fontsize=8);ax[0,1].legend(fontsize=8)
    im=ax[1,0].pcolormesh(np.linspace(0,L,R.config.cells)*1e3,R.time_s/3600,sw0+span*R.saturation,
        shading="nearest",vmin=sw0,vmax=1-sor)
    fig.colorbar(im,ax=ax[1,0],label="Physical water saturation")
    ax[1,0].set(title="Computed water displacement (480 cells)",xlabel="Core distance [mm]",ylabel="Time [h]")
    ax[1,1].plot([r[0]["cells"] for r in runs],[r[0]["pressure"]["MAE"] for r in runs],"o-",label="Pressure MAE")
    ax[1,1].plot([r[0]["cells"] for r in runs],[r[0]["recovery"]["RMSE"] for r in runs],"s-",label="Recovery RMSE")
    ax[1,1].axhline(.05,linestyle="--",color="black",label="Primary acceptance limit")
    ax[1,1].set(title="Grid refinement vs experimental trajectory",xlabel="Grid cells",ylabel="Normalized error");ax[1,1].legend(fontsize=8)
    fig.suptitle("PINNeAPPle | Berea 3A-2 experimental audit — "+status+"\nAndersen et al. (2022), DOI:10.3390/en15103531; endpoint-conditioned, no capillarity")
    fig.savefig(ROOT/"comparison.png",dpi=160)
    print(json.dumps({"status":status,"checks":checks,"runs":[x[0] for x in runs]},indent=2))
if __name__=="__main__":run()
