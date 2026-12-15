"""Interactive standalone HTML visualization using Plotly (optional dependency)."""
import numpy as np


def write_viewer(result, path):
    import plotly.graph_objects as go
    c=result.config
    x=(np.arange(c.cells)+.5)*c.length_m/c.cells
    # Extruded 1-D saturation for display, not a 3-D numerical solution.
    def surface(i):
        return go.Surface(x=x,y=[0,10],z=np.full((2,c.cells),-20.),
            surfacecolor=np.tile(result.saturation[i],(2,1)),cmin=0,cmax=1,
            colorscale="Blues",colorbar=dict(title="Water saturation"))
    wells=go.Scatter3d(x=[0,0,None,c.length_m,c.length_m],y=[5,5,None,5,5],
        z=[0,-20,None,0,-20],mode="lines+markers",name="Injector / producer")
    fig=go.Figure(data=[surface(0),wells],frames=[
        go.Frame(data=[surface(i)],traces=[0],name=str(i)) for i in range(len(result.time_s))])
    fig.update_layout(title="Oil-water displacement — 1-D physics, schematic 3-D view",
        scene=dict(xaxis_title="Distance (m)",yaxis_title="Display width (m)",zaxis_title="Display depth (m)"),
        sliders=[dict(steps=[dict(method="animate",args=[[str(i)],{"mode":"immediate","frame":{"duration":0,"redraw":True}}],
            label=f"{t/86400:.1f} d") for i,t in enumerate(result.time_s)])],
        updatemenus=[dict(type="buttons",buttons=[dict(label="Play",method="animate",
            args=[None,{"frame":{"duration":150,"redraw":True},"fromcurrent":True}])])])
    fig.write_html(str(path),include_plotlyjs=True)
