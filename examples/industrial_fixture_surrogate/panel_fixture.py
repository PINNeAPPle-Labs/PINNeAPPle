"""Verified panel using actual CAD/FEM/surrogate/error renders for preselected held-out geometries."""
from pathlib import Path
import json,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt,matplotlib.image as mpimg
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap,Normalize
r=json.load(open('surrogate_report.json'));cases=sorted(r['test'],key=lambda x:x['id'])[:3];fig=plt.figure(figsize=(15,12.3),facecolor='#0b1522');gs=fig.add_gridspec(3,4,top=.80,bottom=.11,left=.065,right=.96,wspace=.045,hspace=.36);pal=[(.035,.015,.20),(.09,.17,.72),(.02,.65,.72),(.27,.77,.38),(.98,.82,.08),(.97,.12,.04)];epal=[(.02,.025,.09),(.25,.10,.42),(.80,.18,.28),(1,.68,.12),(1,.98,.72)];cm=LinearSegmentedColormap.from_list('stress',pal);em=LinearSegmentedColormap.from_list('err',epal)
for i,case in enumerate(cases):
 p=Path(case['path']);d=np.load(p/'fields.npz');rep=json.load(open(p/'report.json'));m=case['model'];limit=float(max(d['von_mises'].max(),d['predicted'].max()));emax=float(np.abs(d['von_mises']-d['predicted']).max());axs=[]
 for j,name in enumerate(['cad','fem','pred','error']):
  ax=fig.add_subplot(gs[i,j]);axs.append(ax);ax.imshow(mpimg.imread(p/f'{name}.png'));ax.set_axis_off()

  if j==0:ax.text(0.01,1.015,f'Peça {case["id"]:02d} | {rep["params"]["force_N"]/1000:.2f} kN',transform=ax.transAxes,color='#47daca',fontsize=10,weight='bold')
  if j==2:ax.text(0.01,1.015,f'MAE {m["mae_mpa"]:.2f} MPa | L2 {m["relative_l2"]*100:.1f}%',transform=ax.transAxes,color='#a4e5d8',fontsize=10)
 # independent error scale; FEM plus prediction use identical scale
 for ax,cmap,mx in [(axs[1],cm,limit),(axs[2],cm,limit),(axs[3],em,emax)]:
  cb=fig.colorbar(ScalarMappable(norm=Normalize(0,mx),cmap=cmap),ax=ax,orientation='horizontal',fraction=.037,pad=.015,ticks=[0,mx]);cb.ax.tick_params(colors='#c0d2df',labelsize=8);cb.ax.set_xticklabels(['0',f'{mx:.1f} MPa'])
for x,title in zip([.167,.391,.615,.84],['CAD real','FEM P2','Surrogate','Erro absoluto']):fig.text(x,.838,title,ha='center',color='white',fontsize=13,weight='bold')
fig.text(.05,.957,'PINNeAPPle | Surrogate de tensões em peças industriais 3D',color='white',fontsize=24,weight='bold')
fig.text(.05,.913,f'{r["train_count"]} geometrias treino · {r["validation_count"]} validação · {r["test_count"]} teste inéditas  |  {r["training_nodes"]:,} pontos reais de FEM para treino'.replace(',','.'),color='#47daca',fontsize=13)
fig.text(.05,.875,f'MAE médio por peça: {r["mean_test_geometry_mae_mpa"]:.2f} MPa  |  L2 relativo médio: {r["mean_test_relative_l2"]*100:.1f}%  |  baseline L2: {r["mean_baseline_relative_l2"]*100:.1f}%',color='#e1e8f1',fontsize=12)
fig.text(.07,.05,'Três primeiras geometrias do conjunto de teste fixado antes do treinamento. FEM numérico, não ensaio físico. Escalas em MPa.',color='#9eb2c6',fontsize=10)
fig.savefig('/workspace/scratch/d4818952d7c4/PINNeAPPle_surrogate_pecas_industriais.png',dpi=160,facecolor=fig.get_facecolor())
