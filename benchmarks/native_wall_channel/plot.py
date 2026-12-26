"""Visualize only archived native results and independent analytic fields."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    root=args.out
    with np.load(root/"mms_32.npz") as data:
        q=data["coordinates_m"]
        actual=data["velocity_m_s"][-1]
        exact=data["independent_exact_velocity_m_s"]
        pr=data["pressure_pa"][-1]
        pref=data["independent_exact_pressure_pa"]
    records=json.loads((root/"metrics.json").read_text())
    fig,axs=plt.subplots(2,3,figsize=(13,8),layout="constrained")
    fig.suptitle("PINNeAPPle native CFD | 3D low-speed laboratory channel",fontsize=17,weight="bold")
    z=8
    x,y=q[:,:,z,0],q[:,:,z,1]
    speed=np.linalg.norm(actual,axis=-1)
    sref=np.linalg.norm(exact,axis=-1)
    vmax=max(speed.max(),sref.max())*1000
    for ax,s,title in zip(axs[0,:2],(speed,sref),("Native speed","Exact speed"),strict=True):
        im=ax.pcolormesh(x,y,1000*s[:,:,z],cmap="viridis",vmin=0,vmax=vmax,shading="auto")
        fig.colorbar(im,ax=ax,label="mm/s")
        ax.set_title(title+" • z slice")
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_aspect("equal")
    ax=axs[0,2]
    im=ax.pcolormesh(x,y,1000*np.linalg.norm(actual-exact,axis=-1)[:,:,z],cmap="magma",shading="auto")
    fig.colorbar(im,ax=ax,label="mm/s")
    ax.set_title("Absolute vector error")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_aspect("equal")
    ax=axs[1,0]
    n=np.array([8,16,32])
    for key,label in (("velocity_cell_relative_l2","Cell velocity"),("velocity_face_relative_l2","Face velocity"),("pressure_relative_l2","Pressure")):
        ax.loglog(n,[records[f"mms_{i}"]["metrics"][key]*100 for i in n],"o-",label=label)
    ax.loglog(n,6.06695*(8/n)**2,"--",color="gray",label="Slope −2")
    ax.set(xlabel="Grid cells along each axis",ylabel="Relative L2 error [%]",title="Manufactured-solution grid refinement")
    ax.set_xticks(n,n)
    ax.minorticks_off()
    ax.grid(alpha=.3)
    ax.legend(fontsize=8)
    ax=axs[1,1]
    with np.load(root/"poiseuille_32.npz") as data:
        yy=data["coordinates_m"][0,:,0,1]
        native=data["velocity_m_s"][-1,0,:,0,0]
        ref=data["independent_exact_velocity_m_s"][0,:,0]
    ax.plot(native*1000,yy,"o",label="Native")
    ax.plot(ref*1000,yy,"-",label="Fourier reference")
    ax.set(xlabel="Axial velocity [mm/s]",ylabel="y [m]",title="Pressure-driven startup at 0.4 s")
    ax.grid(alpha=.3)
    ax.legend(fontsize=8)
    ax=axs[1,2]
    j=8
    ax.plot(q[:,j,z,0],pr[:,j,z],label="Native")
    ax.plot(q[:,j,z,0],pref[:,j,z],"--",label="Exact")
    ax.set(xlabel="x [m]",ylabel="Gauge pressure [Pa]",title="Pressure at fixed y,z")
    ax.legend(fontsize=8)
    ax.grid(alpha=.3)
    fig.savefig(root/"native_wall_channel.png",dpi=150)


if __name__=="__main__":
    main()
