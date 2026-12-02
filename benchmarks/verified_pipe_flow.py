"""Analytic laminar pipe flow and independent radial quadrature."""
import numpy as np


def run(n=257):
    if n<3:
        raise ValueError("at least three nodes")
    radius,mu,gradient=.05,.001,10.
    r=np.linspace(0,radius,n)
    u=gradient*(radius**2-r**2)/(4*mu)
    f=2*np.pi*r*u
    numerical=float(np.sum((f[1:]+f[:-1])*np.diff(r)/2))
    exact=np.pi*gradient*radius**4/(8*mu)
    return {"flow_reference":exact,"flow_numerical":numerical,"relative_error":abs(numerical-exact)/exact}
if __name__=="__main__":
    print(run())
