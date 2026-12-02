"""Lamé thick-cylinder pressure-only solution; tensile stress positive."""
import numpy as np


def pressure_stress(ri,ro,pi,po,closed_ends=True,nodes=101):
    if not np.all(np.isfinite([ri,ro,pi,po])) or not 0<ri<ro or min(pi,po)<0:
        raise ValueError("Invalid cylinder or pressures")
    if not isinstance(nodes,int) or not 2<=nodes<=2001:
        raise ValueError("Invalid resolution")
    r=np.linspace(ri,ro,nodes)
    a=(pi*ri**2-po*ro**2)/(ro**2-ri**2)
    b=(pi-po)*ri**2*ro**2/(ro**2-ri**2)
    sr=a-b/r**2
    st=a+b/r**2
    sz=np.full_like(r,a if closed_ends else 0.)
    vm=np.sqrt(((sr-st)**2+(st-sz)**2+(sz-sr)**2)/2)
    return dict(r_m=r.tolist(),radial_pa=sr.tolist(),hoop_pa=st.tolist(),
                axial_pa=sz.tolist(),von_mises_pa=vm.tolist(),peak_von_mises_pa=float(vm.max()),
                limitations=["Linear elastic pressure-only cylinder; uniform pressure",
                             "No thermal gradients, local discontinuities, buckling or code compliance"])
