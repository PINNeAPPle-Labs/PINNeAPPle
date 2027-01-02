"""Combine the Blender render and actual numerical comparison plots."""
from pathlib import Path
import argparse
import json
import matplotlib.pyplot as plt
import numpy as np

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out",type=Path,required=True)
out=parser.parse_args().out
data=np.load(out/"trajectories.npz")
m=json.loads((out/"metrics.json").read_text())
plt.rcParams.update({"text.color":"#edf5ff","axes.labelcolor":"#b8cce2","xtick.color":"#b8cce2",
                     "ytick.color":"#b8cce2","axes.edgecolor":"#41536a","font.size":11})
fig=plt.figure(figsize=(15,8.7),facecolor="#101a29",dpi=125)
fig.text(.045,.93,"PINNeAPPle   |   ELECTRON TEST-PARTICLE LAB",fontsize=11,color="#45d9c8",weight="bold")
fig.text(.045,.875,"Aceleração de partículas de baixa energia",fontsize=25,weight="bold")
fig.text(.045,.842,"Integração Boris • campo prescrito • visualização 3D das trajetórias numéricas em câmara ilustrativa",fontsize=12,color="#b8cce2")
ax=fig.add_axes([.035,.20,.64,.60])
ax.imshow(plt.imread(out/"scene_render.png"))
ax.set_axis_off()
a=fig.add_axes([.73,.56,.23,.23],facecolor="#18283c")
t=data["t_s"]*1e6
for k in (0,4,8):
    a.plot(t,data["kinetic_energy_eV"][:,k],label=f"Partícula {k+1}",lw=1.6)
a.plot(t,data["exact_energy_eV"][:,4],"--",color="#ffffff",lw=1,label="Analítica (5)")
a.set(xlabel="Tempo (µs)",ylabel="Energia (eV)")
a.set_title("Energia cinética",loc="left",fontsize=12,weight="bold")
a.grid(alpha=.15)
a.legend(fontsize=7,facecolor="#18283c",edgecolor="#435c78",labelcolor="white")
a=fig.add_axes([.73,.24,.23,.22],facecolor="#18283c")
n=[x["steps"] for x in m["convergence"]]
err=[x["max_position_error_m"]*1e3 for x in m["convergence"]]
a.loglog(n,err,"o-",color="#45d9c8",label="Posição")
a.loglog(n,err[0]*n[0]/np.asarray(n),"--",color="#c9d5e3",lw=1,label="Ordem 1")
a.set(xlabel="Passos de tempo",ylabel="Erro máx. (mm)")
a.set_title("Convergência temporal",loc="left",fontsize=12,weight="bold")
a.grid(alpha=.2)
a.legend(fontsize=8,facecolor="#18283c",edgecolor="#435c78",labelcolor="white")
fig.text(.05,.11,"9",fontsize=27,weight="bold",color="#45d9c8")
fig.text(.13,.115,"partículas-teste",fontsize=12)
fig.text(.30,.11,"4,59–4,74 eV",fontsize=23,weight="bold",color="#45d9c8")
fig.text(.30,.077,"energia final",fontsize=10,color="#b8cce2")
fig.text(.57,.11,"0,44 mm",fontsize=23,weight="bold",color="#45d9c8")
fig.text(.57,.077,"erro máximo de posição",fontsize=10,color="#b8cce2")
fig.text(.80,.11,"1,2 µs",fontsize=20,weight="bold",color="#45d9c8")
fig.text(.80,.077,"janela numérica",fontsize=10,color="#b8cce2")
fig.text(.05,.025,"Demonstração educacional clássica, sem autointeração das partículas ou projeto de equipamento.",fontsize=9,color="#b8cce2")
fig.savefig(out/"PINNeAPPle_Beam_Visualization.png",dpi=125,facecolor=fig.get_facecolor())
