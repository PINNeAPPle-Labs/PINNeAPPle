"""Independent steady finite-volume reference with upwind advection."""
from math import isfinite, log, pi

import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve


def counterflow_fv(hot_in, cold_in, ch, cc, ua, length, cells=100):
    if not all(map(isfinite,(hot_in,cold_in,ch,cc,ua,length))) or min(ch,cc,ua,length)<=0 or hot_in<cold_in:
        raise ValueError("Invalid inputs")
    if not isinstance(cells,int) or not 2<=cells<=2000:
        raise ValueError("Invalid cell count")
    n=cells
    g=ua/n
    a=lil_matrix((2*n,2*n))
    b=np.zeros(2*n)
    for i in range(n):
        a[i,i]=ch+g
        a[i,n+i]=-g
        a[n+i,n+i]=cc+g
        a[n+i,i]=-g
        if i:
            a[i,i-1]=-ch
        else:
            b[i]=ch*hot_in
        if i<n-1:
            a[n+i,n+i+1]=-cc
        else:
            b[n+i]=cc*cold_in
    mat=a.tocsr()
    t=spsolve(mat,b)
    h,c=t[:n],t[n:]
    qh=ch*(hot_in-h[-1])
    qc=cc*(c[0]-cold_in)
    return dict(x_m=((np.arange(n)+.5)*length/n).tolist(),
                hot_temperature=h.tolist(),cold_temperature=c.tolist(),
                hot_out=float(h[-1]),cold_out=float(c[0]),heat_duty_w=float(qh),
                energy_relative_error=float(abs(qh-qc)/max(abs(qh),1)),
                residual_inf=float(np.max(np.abs(mat@t-b))))


def annular_laminar_pressure_drop(mass_flow,density,viscosity,ri,ro,length):
    """Exact fully developed concentric annular Poiseuille flow; SI."""
    vals=(mass_flow,density,viscosity,ri,ro,length)
    if not all(map(isfinite,vals)) or min(vals)<=0 or ri>=ro:
        raise ValueError("Invalid annulus")
    area=pi*(ro**2-ri**2)
    re=mass_flow/area*2*(ro-ri)/viscosity
    if re>=2300:
        raise ValueError("Outside laminar screening range")
    if (ro-ri)/ro<1e-3:
        raise ValueError("Narrow gap outside numerical applicability")
    shape=ro**4-ri**4-(ro**2-ri**2)**2/log(ro/ri)
    return 8*viscosity*length*mass_flow/(density*pi*shape)
