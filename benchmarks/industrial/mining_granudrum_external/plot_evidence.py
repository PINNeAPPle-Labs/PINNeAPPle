import json, pathlib, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
D=pathlib.Path(__file__).parent
fig,axes=plt.subplots(1,2,figsize=(10.8,4.3),layout="constrained")
colors=["#1b7987","#c77f25"];labels=[]
for i,tag in enumerate(("dt4em05","dt2em05")):
 p=D/f"raw_report_{tag}.json"
 if not p.is_file():continue
 a=json.loads(p.read_text());f=np.load(D/f"actual_frames_{tag}.npz");t=f["times"]-f["times"][0]
 label=f"PINNeAPPle dt={a['dt']:.0e} s"
 for ax,vals in zip(axes,(a["angles_deg"],a["roughness"])):
  ax.plot(t,[np.nan if x is None else x for x in vals],"o-",ms=3,color=colors[i],label=label)
for ax,target,ylabel in zip(axes,(39.47,1.77),("Dynamic repose angle [deg]","Roughness index [1]")):
 ax.axhline(target,color="#333333",linestyle="--",label="Published physical mean")
 ax.set_xlabel("Time within measurement revolution [s]");ax.set_ylabel(ylabel);ax.grid(alpha=.25);ax.legend(fontsize=8)
fig.suptitle("Native DEM external-reference screening (not validation)")
fig.text(.5,.003,"Hoffmann et al. 2026 DOI 10.1002/cite.70104; nominal instrument fill and contact properties, no raw experimental frames.",ha="center",fontsize=8)
fig.savefig(D/"comparison_actual.png",dpi=150)
