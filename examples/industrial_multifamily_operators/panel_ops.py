import argparse,json
from pathlib import Path
import numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt,matplotlib.image as mi
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize,LinearSegmentedColormap
ap=argparse.ArgumentParser();ap.add_argument('cycle',choices=['cycle1','cycle2']);args=ap.parse_args();c=args.cycle
if c=='cycle1':
 r=json.load(open('operators_report.json'))['full'];models=r;rows=json.load(open('prepared_manifest.json'))['entries'];prefix=Path('predictions');title='PINNeAPPle | DeepONet e FNO 3D em três topologias';summary=f"Erros L2 novos testes: DeepONet {r['deeponet']['mean_test_relative_l2']*100:.1f}% · FNO {r['fno']['mean_test_relative_l2']*100:.1f}% · MLP comum {r['mlp']['mean_test_relative_l2']*100:.1f}%";error_label='fno_error';headers=['CAD real','FEM P2','DeepONet','FNO 3D','Erro FNO']
else:
 r=json.load(open('cycle2_report.json'));models=r['models'];rows=json.load(open('cycle2_prepared_manifest.json'))['entries'];prefix=Path('cycle2_predictions');title='PINNeAPPle | Operadores residuais em três topologias';summary=f"Seis testes novos | template {r['baseline_mean_relative_l2']*100:.1f}% L2 · DeepONet {models['deeponet']['mean_relative_l2']*100:.1f}% · FNO {models['fno']['mean_relative_l2']*100:.1f}%";error_label='selected_error';headers=['CAD real','FEM P2',f"DeepONet α={models['deeponet']['selected_blend_alpha']:.2f}",f"FNO α={models['fno']['selected_blend_alpha']:.2f}",'Erro FNO residual']
cm=LinearSegmentedColormap.from_list('vm',[(.035,.015,.20),(.09,.17,.72),(.02,.65,.72),(.27,.77,.38),(.98,.82,.08),(.97,.12,.04)]);em=LinearSegmentedColormap.from_list('error',[(.02,.025,.09),(.25,.10,.42),(.80,.18,.28),(1,.68,.12),(1,.98,.72)]);fig=plt.figure(figsize=(18,12.4),facecolor='#0b1522');gs=fig.add_gridspec(3,5,left=.045,right=.975,top=.80,bottom=.11,hspace=.35,wspace=.04)
for i,(fam,label) in enumerate([('mount','Suporte com olhal'),('angle','Cantoneira de parede'),('flange','Flange reforçado')]):
 row=next(x for x in sorted(rows,key=lambda a:a['id']) if x['status']=='SUCCESS' and x['split']=='test' and x['family']==fam);p=Path(row['path']);d=np.load(p/'fields.npz');y=d['von_mises'];id=row['id'];p1=np.load(prefix/(('full_' if c=='cycle1' else '')+'deeponet_'+id+'.npz'))['predicted_mpa'];p2=np.load(prefix/(('full_' if c=='cycle1' else '')+'fno_'+id+'.npz'))['predicted_mpa'];limit=max(y.max(),p1.max(),p2.max());best=p2 if c=='cycle1' else p1 if models['deeponet']['best_validation_relative_l2']<=models['fno']['best_validation_relative_l2'] else p2;emax=np.abs(y-best).max();s1=np.linalg.norm(p1-y)/np.linalg.norm(y);s2=np.linalg.norm(p2-y)/np.linalg.norm(y)
 for j,n in enumerate(['cad','fem','deeponet','fno',error_label]):
  ax=fig.add_subplot(gs[i,j]);ax.imshow(mi.imread(p/(c+'_'+n+'.png')));ax.axis('off')
  if j==0:ax.text(.0,1.025,label,transform=ax.transAxes,color='#47daca',fontsize=11,weight='bold')
  if j in (2,3):ax.text(.01,1.025,f'L2 {(s1 if j==2 else s2)*100:.1f}%',transform=ax.transAxes,color='#dce5e9',fontsize=10)
  if j>0:
   mx=emax if j==4 else limit;cb=fig.colorbar(ScalarMappable(norm=Normalize(0,mx),cmap=em if j==4 else cm),ax=ax,orientation='horizontal',fraction=.035,pad=.02,ticks=[0,mx]);cb.ax.set_xticklabels(['0',f'{mx:.1f} MPa']);cb.ax.tick_params(colors='#bdcbd8',labelsize=8)
for x,t in zip([.138,.325,.512,.698,.885],headers):fig.text(x,.835,t,ha='center',fontsize=12,color='white',weight='bold')
fig.text(.05,.952,title,fontsize=23,color='white',weight='bold');fig.text(.05,.907,summary,fontsize=13,color='#47daca');fig.text(.05,.867,'Teste em geometrias que ficaram fora do treinamento e da validação. Cada campo usa a mesma escala FEM / operador.',fontsize=11,color='#c0d1df');fig.text(.05,.048,('Residual = template + α × correção no log de tensão. FNO avaliado na malha sólida. VeriPhysics REJECT; sem ensaio físico.' if c=='cycle2' else 'Aproximação numérica de tensão nodal FEM; sem ensaio físico. O FNO é avaliado no mesh após mapeamento sólido. Não certificar a peça.'),fontsize=10,color='#a5b4c4')
fig.savefig('/workspace/scratch/d4818952d7c4/PINNeAPPle_'+c+'_operadores.png',dpi=145,facecolor=fig.get_facecolor())
