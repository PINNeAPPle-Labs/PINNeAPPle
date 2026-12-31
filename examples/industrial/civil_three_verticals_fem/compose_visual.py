from pathlib import Path
import json,numpy as np
import matplotlib;matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.colors import Normalize
root=Path(__file__).resolve().parent;out=root/"visual";sel=json.loads((out/"selection.json").read_text())
names=["PETRÓLEO & GÁS  |  cotovelo pressurizado","MANUFATURA  |  suporte integrado de máquina","MINERAÇÃO  |  travessa de transportador"]
desc=["Tubo 90° · pressão interna + empuxo na extremidade","Base perfurada · boss de carga · reforços integrados","Canal U perfurado · carga de correia distribuída"]
fig=plt.figure(figsize=(15,15.1),facecolor="#0b1522")
fig.text(.045,.963,"PINNeAPPle  |  ENGENHARIA 3D",color="#f1f6fb",fontsize=36,fontweight="bold",va="top")
fig.text(.045,.924,"Três verticais industriais • CAD + tensão von Mises FEM",color="#5bcbe4",fontsize=20,va="top")
fig.text(.045,.894,"Exemplos parametrizados com geometria STEP real, solver nativo TET10 e cargas físicas explicitadas",color="#c6d3e0",fontsize=14)
rowtops=[.85,.595,.34]
for row,(name,s) in enumerate(sel.items()):
 top=rowtops[row]
 fig.text(.045,top,names[row],fontsize=19,fontweight="bold",color="#edf3f9")
 fig.text(.045,top-.024,desc[row],fontsize=12,color="#8ebace")
 for k,case in enumerate(s["cases"]):
    m=json.loads((out/f"{name}_{case}.json").read_text())["meta"];p=m["parameters"]
    for j in (0,1):
      col=2*k+j;x=.042+.232*col
      ax=fig.add_axes([x,top-.174,.225,.136]);ax.imshow(mpimg.imread(out/f"{name}_{case}_{j}.png"));ax.axis("off")
      label=("CAD" if j==0 else "FEM • von Mises")
      ax.text(.5,1.015,f"VAR. {case:02d} · {label}",transform=ax.transAxes,color="#dbe9f3",fontsize=12,ha="center",fontweight="bold")
      if j==0:
        if row==0:info=f"R {p['bend_radius_m']*1e3:.0f} mm · Ø int. {2*p['inner_radius_m']*1e3:.0f} mm\nParede {p['wall_m']*1e3:.1f} mm · p {p['pressure_Pa']/1e6:.2f} MPa"
        elif row==1:info=f"Base {p['length_m']*1e3:.0f} × {p['width_m']*1e3:.0f} mm\nCarga {p['Fz_N']/1e3:.2f} kN + {p['Fx_N']/1e3:.2f} kN"
        else: info=f"L {p['length_m']*1e3:.0f} mm · h {p['height_m']*1e3:.0f} mm\nParede {p['wall_m']*1e3:.1f} mm · carga {p['Fz_N']/1e3:.2f} kN"
      else:info=f"Pico ROI: {m['roi_peak_surface_MPa']:.2f} MPa\nDesloc. máx: {m['max_displacement_mm']:.3f} mm"
      ax.text(.03,-.06,info,color="#bfd0df" if j==0 else "#5bcbe4",fontsize=11,transform=ax.transAxes,va="top")
 # clear common scale per family
 ax=fig.add_axes([.18,top-.216,.64,.012]);c=fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0,s["stress_scale_max_MPa"]),cmap="turbo"),cax=ax,orientation="horizontal")
 c.ax.tick_params(colors="#cfdeeb",labelsize=10,pad=1);c.outline.set_edgecolor("#476078")
 fig.text(.84,top-.207,"MPa",fontsize=11,color="#cfdeeb",va="center")
fig.text(.045,.058,"Resultados numéricos de elasticidade linear (sem ensaios independentes, contato ou plasticidade).",fontsize=13,color="#9ab4c7")
fig.text(.045,.034,"Pico ROI amostrado nas faces, regiões de fixação excluídas conforme o caso; não é tensão máxima certificada.",fontsize=11,color="#9ab4c7")
fig.savefig(out/"PINNeAPPle_3Verticais_FEM.png",dpi=155,facecolor=fig.get_facecolor());plt.close(fig)
