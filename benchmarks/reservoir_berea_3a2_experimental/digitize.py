"""Digitize only red experimental markers, not model lines, from publisher PNGs.

Andersen et al. 2022, doi:10.3390/en15103531, CC BY 4.0.
The original images are not redistributed; source links and exact checksums in protocol.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
from PIL import Image
from scipy.ndimage import label, find_objects, binary_dilation

ROOT=Path(__file__).resolve().parent
FIGS={"fig7.png":"5bad87114255b0055680323f5eb04f5097eeafe6802cbc40821c3fb5cc67dfdf",
      "fig9.png":"32e637b5019e773bc3d9ea2f17e8d9e06485142a3178c556f8e86a9bcb7e9773"}

def red_mask(name):
    p=ROOT/name
    if hashlib.sha256(p.read_bytes()).hexdigest()!=FIGS[name]:
        raise ValueError("publisher figure checksum mismatch")
    a=np.asarray(Image.open(p).convert("RGB")).astype(int)
    R,G,B=np.moveaxis(a,-1,0)
    return (R>1.2*G)&(R>1.18*B)&(R-G>24)&(R-B>24)

def fit_axis(pixels,values):
    return np.polyfit(pixels,values,1)

def digitize():
    # Axes calibrated against repeated visible major gridlines (not curve).
    p_x=[281,729,1173,1618];p_t=[0,.5,1,1.5]
    p_y=[1475,1210,942,676,410,144];p_v=[0,.2,.4,.6,.8,1.]
    rx=[442,782,1125,1464,1804,2144,2484,2827,3168];rt=np.arange(9)*.25
    ry=[1686,1380,1077,773,472,168];rv=np.arange(6)*.2
    ax=fit_axis(p_x,p_t); ay=fit_axis(p_y,p_v)
    bx=fit_axis(rx,rt); by=fit_axis(ry,rv)
    # Largest red connected trace of Fig 9 left; excludes separate legend symbol.
    m=red_mask("fig9.png");m[:120,:]=False;m[1477:,:]=False;m[:,:275]=False;m[:,1625:]=False
    z,n=label(binary_dilation(m,iterations=2));counts=np.bincount(z[m],minlength=n+1);counts[0]=0
    trace=m&(z==counts.argmax())
    pressure=[]
    for tm in np.arange(1,13)*.1:
        x=int(round((tm-ax[1])/ax[0]))
        ys,xs=np.where(trace[:,x-2:x+3])
        if not len(ys): raise ValueError(f"no red pressure trace near {tm}")
        y=float(np.median(ys))
        pressure.append([tm,np.polyval(ay,y),x,y,len(ys)])
    # Figure 7: geometrically complete / near-complete isolated red open circles.
    # Dilation joins partially occluded red arcs; fixed bounds accept round marks
    # with approximately full diameter and enough red pixels, never a model criterion.
    m=red_mask("fig7.png");m[:150,:]=False;m[1695:,:]=False;m[:,:575]=False;m[:,2075:]=False
    z,n=label(binary_dilation(m,iterations=3));rec=[]
    for i,sl in enumerate(find_objects(z)):
        y,x=sl;w=x.stop-x.start;h=y.stop-y.start
        count=int((m[sl]&(z[sl]==i+1)).sum())
        if not (40<=w<=46 and 40<=h<=46 and .85<=w/h<=1.15 and count>=250):continue
        cx=(x.start+x.stop-1)/2;cy=(y.start+y.stop-1)/2
        tm=np.polyval(bx,cx);v=np.polyval(by,cy)
        if .1<=tm<=1.2:rec.append([tm,v,cx,cy,count])
    rec.sort()
    if len(rec)<8:raise ValueError("insufficient distinct red recovery markers")
    np.savetxt(ROOT/"pressure_observations.csv",pressure,delimiter=",",header="tm,pressure_normalized,pixel_x,pixel_y,red_pixels",comments="",fmt="%.9g")
    np.savetxt(ROOT/"recovery_observations.csv",rec,delimiter=",",header="tm,recovery_mobile_fraction,pixel_x,pixel_y,red_pixels",comments="",fmt="%.9g")
    calibration={"source_figure_sha256":FIGS,
      "pressure":{"x_grid_px":p_x,"x_values":p_t,"y_grid_px":p_y,"y_values":p_v,
      "x_coeff":ax.tolist(),"y_coeff":ay.tolist(),"three_pixel_y_precision":float(3*abs(ay[0]))},
      "recovery":{"x_grid_px":rx,"x_values":rt.tolist(),"y_grid_px":ry,"y_values":rv.tolist(),
      "x_coeff":bx.tolist(),"y_coeff":by.tolist(),"three_pixel_y_precision":float(3*abs(by[0]))},
      "note":"Pixel-scale estimate only; not instrument uncertainty. No use of model trace or fit. Several overlapped red symbols intentionally excluded by the declared circle geometry. Selected points are one correlated trajectory."}
    (ROOT/"digitization.json").write_text(json.dumps(calibration,indent=2)+"\n")
    print("pressure",len(pressure),"recovery",len(rec))
if __name__=="__main__":digitize()

