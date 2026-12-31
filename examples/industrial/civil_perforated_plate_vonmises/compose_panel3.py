from pathlib import Path
import json,numpy as np
import matplotlib;matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.colors import Normalize
root=Path(__file__).resolve().parent;out=root/"panel3";report=json.loads((root/"results"/"report.json").read_text());s=json.loads((out/"scales.json").read_text())
fig=plt.figure(figsize=(15,13),facecolor="#0b1522")
fig.subplots_adjust(left=.045,right=.965,top=.83,bottom=.25,hspace=.39,wspace=.065)
fig.text(.045,.96,"PINNeAPPle | VON MISES EM 3D",fontsize=36,fontweight="bold",color="#f1f6fb",va="top")
fig.text(.045,.915,"Surrogate condicionado à geometria • três peças civis inéditas",fontsize=20,color="#5bcbe4",va="top")
m=report["test"]["implicit_mlp"];ft=report["test"]["extra_trees"]
fig.text(.045,.875,"80 geometrias FEM P2  |  52 treino / 8 validação / 10 calibração / 10 teste  |  erro L2 médio 3,34%",fontsize=14,color="#bdcddc",va="top")
for j,name in enumerate(["GEOMETRIA CAD","FEM NATIVO","SURROGATE MLP","ERRO ABSOLUTO"]):
    fig.text(.045+(.92/4)*(j+.5),.837,name,fontsize=14,fontweight="bold",color="#e8f0f6",ha="center")
gs=fig.add_gridspec(3,4)
for row,case in enumerate(s["cases"]):
    d=json.loads((out/f"mesh_{case:03d}.json").read_text());p=d["params"]; rec=next(x for x in report["test_cases"]["implicit_mlp"] if x["id"]==case)
    for j in range(4):
        ax=fig.add_subplot(gs[row,j]);ax.imshow(mpimg.imread(out/f"case_{case:03d}_{j}.png"));ax.axis("off")
        if j==0:
            ax.text(.01,-.08,f"CASO {case:03d}  •  {p[0]*1e3:.0f} × {p[1]*1e3:.0f} × {p[2]*1e3:.1f} mm\nFuros Ø{2*p[3]*1e3:.1f} / Ø{2*p[4]*1e3:.1f} mm · {p[11]/1e3:.2f} kN",color="#b9cbda",fontsize=11,transform=ax.transAxes,va="top")
        if j==1:ax.text(.01,-.08,f"Pico ROI: {rec['surface_peak_actual_MPa']:.2f} MPa",color="#b9cbda",fontsize=11,transform=ax.transAxes,va="top")
        if j==2:ax.text(.01,-.08,f"Pico ROI: {rec['surface_peak_predicted_MPa']:.2f} MPa",color="#b9cbda",fontsize=11,transform=ax.transAxes,va="top")
        if j==3:ax.text(.01,-.08,f"L2: {rec['rel_l2_centroids']*100:.2f}%  |  MAE: {rec['mae_MPa']:.3f} MPa",color="#5bcbe4",fontsize=11,transform=ax.transAxes,va="top")
a=fig.add_axes([.05,.142,.59,.018]);c=fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0,s["stress_max_MPa"]),cmap="turbo"),cax=a,orientation="horizontal");c.ax.tick_params(colors="#d2dce7",labelsize=11);c.outline.set_edgecolor("#506176");a.set_title("Tensão de von Mises (MPa), escala comum para FEM e MLP",color="#c5d8e5",fontsize=12,pad=7)
a=fig.add_axes([.71,.142,.24,.018]);c=fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0,s["error_max_MPa"]),cmap="magma"),cax=a,orientation="horizontal");c.ax.tick_params(colors="#d2dce7",labelsize=11);c.outline.set_edgecolor("#506176");a.set_title("Erro absoluto (MPa)",color="#c5d8e5",fontsize=12,pad=7)
fig.text(.045,.088,"MLP: 3,69 ms por campo   |   ExtraTrees: 79,39 ms (L2 3,28%)   |   pico superficial MLP: erro médio 2,25%",fontsize=14,color="#e8f0f6")
fig.text(.045,.051,"VeriPhysics numérico: APPROVED · Qualificação industrial: REVIEW (sem ensaio experimental independente).",fontsize=12,color="#83a4ba")
fig.text(.045,.029,"Campos nas faces provenientes de FEM/MLP; escala comum, sem suavização fictícia. Geometrias escolhidas antes dos testes.",fontsize=11,color="#83a4ba")
fig.savefig(out/"PINNeAPPle_VonMises_3Geometrias.png",dpi=155,facecolor=fig.get_facecolor());plt.close(fig)
