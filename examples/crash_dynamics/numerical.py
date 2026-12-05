"""Independent staggered-grid linear elastic bar solver (SI)."""
import numpy as np

def solve(n=400, fraction=.75, L=.016, E=210e9, rho=7850., speed=1.):
    if n<10 or not 0<fraction<1: raise ValueError("invalid grid or time")
    if not np.isfinite([L,E,rho,speed]).all() or min(L,E,rho,speed)<=0: raise ValueError("invalid physical parameters")
    c=np.sqrt(E/rho); dx=L/n; T=fraction*L/c
    steps=int(np.ceil(T*c/(.5*dx))); dt=T/steps
    v=np.full(n+1,-speed); v[0]=0.; s=np.zeros(n); u=np.zeros(n+1)
    for _ in range(steps):
        s+=E*dt*np.diff(v)/dx
        v[1:-1]+=dt*np.diff(s)/(rho*dx)
        v[-1]-=2*dt*s[-1]/(rho*dx)
        u+=dt*v
    x=(np.arange(n)+.5)*dx
    return x,T,(u[:-1]+u[1:])/2,(v[:-1]+v[1:])/2,s

def convergence():
    from elastic_impact import reference
    rows=[]
    for n in (100,200,400,800):
        x,t,u,v,s=solve(n)
        truth=reference(x,t)
        errors=[float(np.linalg.norm(a-b)/np.linalg.norm(b)) for a,b in zip((u,v,s),truth)]
        rows.append(dict(cells=n, displacement_l2=errors[0],velocity_l2=errors[1],stress_l2=errors[2]))
    return rows
if __name__=="__main__":
    import json
    print(json.dumps(convergence(),indent=2))
