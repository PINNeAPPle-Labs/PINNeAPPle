import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent
p=root/'refinement/manufacturing_fixture/local/local_peak_audit.json'
r=json.loads(p.read_text());rows=r['levels']
x=np.arange(len(rows)); labels=['10.66\nglobal','8.10\nglobal','3.0\nlocal','2.0\nlocal','1.3\nlocal'];bg='#0b1522';fg='#edf4f8';cyan='#59deeb';orange='#ffb46d'
plt.rcParams.update({'font.size':12,'axes.facecolor':bg,'figure.facecolor':bg,'text.color':fg,'axes.labelcolor':fg,'xtick.color':fg,'ytick.color':fg,'axes.edgecolor':'#45627a','legend.facecolor':bg,'legend.labelcolor':fg})
fig,ax=plt.subplots(1,2,figsize=(13,6.4))
fig.suptitle('PINNeAPPle | machine fixture — local peak audit',fontweight='bold',fontsize=22,y=.97)
fig.text(.5,.91,'Same CAD, material and loads · native TET10 · no experimental stress validation',ha='center',color=cyan,fontsize=13)
for key,label,color in [('roi_surface_peak_MPa','Surface centroid',cyan),('roi_gauss_peak_MPa','Volume Gauss',orange),('roi_element_node_peak_MPa','Element-side node','#e07e9b'),('roi_volume_weighted_centroid_p99_MPa','Volume-weighted p99','#c6e0ff')]:
 ax[0].plot(x,[v[key] for v in rows],'-o',label=label,color=color,lw=2)
ax[0].set_ylabel('Von Mises stress (MPa)');ax[0].set_title('Sharp-corner maximum rises with resolution',fontweight='bold')
ax[0].legend(fontsize=10);ax[0].grid(alpha=.14)
for i,d in enumerate(r['probe_offsets_above_web_m']):
 vals=[.5*(v['probe_MPa'][i]+v['probe_MPa'][i+5]) for v in rows];ax[1].plot(x,vals,'-o',label=f'{d*1e3:g} mm above web tip')
ax[1].set_ylabel('Mean of two fixed physical probes (MPa)');ax[1].set_title('Finite-distance probes away from exact corner',fontweight='bold')
ax[1].legend(fontsize=10);ax[1].grid(alpha=.14)
for a in ax:a.set_xticks(x,labels);a.set_xlabel('Target mesh size (mm)')
fig.text(.5,.045,'REVIEW  |  final common-location L2 change 4.12% · volume-weighted p99 change 0.32% · Gauss peak change 17.75%',color=orange,ha='center',fontsize=12,fontweight='bold')
fig.subplots_adjust(top=.84,bottom=.18,wspace=.29,left=.09,right=.97)
fig.savefig(root/'visual'/'fixture_local_peak_audit.png',dpi=160)
