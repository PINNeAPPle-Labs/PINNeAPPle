"""Analytical cantilever benchmark: Euler-Bernoulli small-deflection theory."""
import numpy as np


def run():
    x=np.linspace(0,1,101)
    E,inertia,L,F=210e9,1e-8,1.,100.
    reference=F*x*x*(3*L-x)/(6*E*inertia)
    # Independent numerical integration of curvature from bending moment.
    dx=x[1]-x[0]
    curvature=F*(L-x)/(E*inertia)
    slope=np.r_[0,np.cumsum((curvature[:-1]+curvature[1:])*dx/2)]
    displacement=np.r_[0,np.cumsum((slope[:-1]+slope[1:])*dx/2)]
    return {"tip_reference_m":float(reference[-1]),"tip_numerical_m":float(displacement[-1]),"relative_l2":float(np.linalg.norm(displacement-reference)/np.linalg.norm(reference))}

if __name__=="__main__":
    print(run())
