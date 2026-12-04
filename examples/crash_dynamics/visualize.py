"""Export animated 3D nodal displacement to standalone Plotly HTML."""
import argparse
import numpy as np
import plotly.graph_objects as go
from pipeline import load_case

def render(source,output):
    d=load_case(source); c=d["coordinates"]; u=d["displacement"]
    if u.shape!=(len(d["time"]),len(c),3): raise ValueError("invalid mesh")
    magnitude=np.linalg.norm(u,axis=-1); vmax=max(float(magnitude.max()),1e-15)
    def trace(i):
        x=c+u[i]
        return go.Scatter3d(x=x[:,0],y=x[:,1],z=x[:,2],mode="markers",marker=dict(size=3,color=magnitude[i],cmin=0,cmax=vmax,colorscale="Viridis",colorbar=dict(title="Displacement (m)")))
    frames=[go.Frame(data=[trace(i)],name=str(i)) for i in range(len(u))]
    fig=go.Figure(data=[trace(0)],frames=frames)
    bounds=(c[None,:,:]+u)
    fig.update_layout(scene=dict(aspectmode="data",**{k+"axis":dict(range=[float(bounds[:,:,j].min()),float(bounds[:,:,j].max())]) for j,k in enumerate("xyz")}),updatemenus=[dict(type="buttons",buttons=[dict(label="Play",method="animate",args=[None])])])
    fig.write_html(output,include_plotlyjs=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("source");p.add_argument("output");a=p.parse_args();render(a.source,a.output)
