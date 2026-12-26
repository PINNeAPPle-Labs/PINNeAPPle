"""Reproduce comparison figure from native JSON output, not from a rendering."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
p=argparse.ArgumentParser(); p.add_argument('results',type=Path); p.add_argument('output',type=Path); args=p.parse_args()
rows=json.loads(args.results.read_text()); materials=['steel','aluminum','brass']; colors=['#166c9b','#ed8b2d','#238e80']; last=[next(r for r in reversed(rows) if r['material']==m) for m in materials]; v=np.array([r['FE_static_mm'] for r in last]); m=np.array([r['DIC_static_mm'] for r in last]); errors=(v-m)/m*100
fig,axs=plt.subplots(1,2,figsize=(10.8,5.2),layout='constrained'); x=np.arange(3); wid=.36
axs[0].bar(x-wid/2,m,wid,label='Published DIC',color='#8a9aa1'); axs[0].bar(x+wid/2,v,wid,label='PINNeAPPle P2 FEM',color='#0c6087'); axs[0].set_xticks(x,materials); axs[0].set_ylabel('Static tip deflection (mm)'); axs[0].legend(loc='upper left'); axs[0].set_title('Measured versus simulated'); axs[0].grid(axis='y',alpha=.25)
for i,(a,b) in enumerate(zip(v,errors)): axs[0].text(i+wid/2,a+.8,f'{b:+.2f}%',ha='center',fontsize=9)
for name,color in zip(materials,colors):
 rr=[r for r in rows if r['material']==name]; n=[r['elements'] for r in rr]; q=[r['FE_static_mm']/rr[-1]['FE_static_mm']*100 for r in rr]; axs[1].plot(n,q,'o-',label=name,color=color)
axs[1].axhline(100,ls='--',color='gray',lw=1); axs[1].set_xscale('log'); axs[1].set_xlabel('Quadratic tetrahedra'); axs[1].set_ylabel('Prediction / finest prediction (%)'); axs[1].grid(alpha=.25); axs[1].set_title('Mesh refinement'); axs[1].legend(); fig.suptitle('Civilian static cantilever bending: independent dynamic modulus input',fontsize=13); fig.savefig(args.output,dpi=200)
