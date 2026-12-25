"""Abstract dimensionless two-state Gaussian oscillator reference."""
from __future__ import annotations

import numpy as np
from scipy.integrate import quad_vec

DT = 0.25
OMEGA = 1.0
ZETA = 0.05
SIGMA = 0.3
HORIZONS = (1, 2, 4, 8, 16, 32, 64)
SEED = 11417


def phi(t):
    """Closed-form exponential of the fixed underdamped mathematical system."""
    d = ZETA * OMEGA
    w = OMEGA * np.sqrt(1-ZETA**2)
    return np.exp(-d*t) * np.array([
        [np.cos(w*t)+d/w*np.sin(w*t), np.sin(w*t)/w],
        [-OMEGA**2*np.sin(w*t)/w, np.cos(w*t)-d/w*np.sin(w*t)],
    ])


def transition(dt):
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("positive finite interval required")
    p = phi(dt)
    stationary_cov = np.diag([SIGMA**2/(4*ZETA*OMEGA**3), SIGMA**2/(4*ZETA*OMEGA)])
    q = stationary_cov-p @ stationary_cov @ p.T
    return p, (q+q.T)*0.5


def exact_path(n, rng):
    p,q = transition(DT)
    chol = np.linalg.cholesky(q)
    x = np.zeros((n,2))
    x[0] = [1,0]
    for i in range(1,n):
        x[i] = p @ x[i-1] + chol @ rng.normal(size=2)
    return x


def study():
    """Independent covariance quadrature, semigroup and exact-draw moments."""
    errs, semigroup = {}, {}
    p,q = transition(DT)
    for sub in (1,2,4,8,16):
        h = DT/sub
        p1,q1 = transition(h)
        independent, _ = quad_vec(lambda t: SIGMA**2*np.outer(phi(t)[:,1],phi(t)[:,1]),0,h,
                                  epsabs=1e-13, epsrel=1e-13)
        errs[str(sub)] = float(np.linalg.norm(q1-independent))
        accum = np.zeros((2,2))
        evolve = np.eye(2)
        for _ in range(sub):
            accum = p1 @ accum @ p1.T + q1
            evolve = p1 @ evolve
        semigroup[str(sub)] = float(max(np.linalg.norm(accum-q),np.linalg.norm(evolve-p)))
    rng = np.random.default_rng(11400)
    mean = p @ [1.0,0.0]
    samples = mean+rng.normal(size=(100000,2)) @ np.linalg.cholesky(q).T
    return {"quadrature_abs_error":errs,"semigroup_abs_error":semigroup,
            "analytic_mean":mean.tolist(),"sample_mean":samples.mean(0).tolist(),
            "analytic_cov":q.tolist(),"sample_cov":np.cov(samples,rowvar=False,bias=True).tolist(),
            "moment_samples":len(samples)}


def generate(n=512):
    if n<=96:
        raise ValueError("insufficient samples")
    roots = np.random.SeedSequence(SEED).spawn(20)
    states,noise=[],[]
    for root in roots:
        process,obs_seed=root.spawn(2)
        states.append(exact_path(n,np.random.default_rng(process)))
        noise.append(np.random.default_rng(obs_seed).normal(size=n))
    state=np.asarray(states)
    scale=float(0.1*state[:12,:,0].std())
    return dict(state=state,obs=state[:,:,0]+scale*np.asarray(noise),time=np.arange(n)*DT,
                noise_scale=scale,train=np.arange(12),dev=np.arange(12,16),locked=np.arange(16,20),seed=SEED)


def windows(observations,ids):
    rows,targets,origins=[],[],[]
    for group in ids:
        y=observations[group]
        for t in range(31,len(y)-max(HORIZONS),2):
            rows.append(y[t-31:t+1])
            targets.append(y[t+np.asarray(HORIZONS)])
            origins.append((group,t))
    return np.asarray(rows),np.asarray(targets),np.asarray(origins)


def conditional_mean(history,observation_std,origins):
    """Known-law finite-history conditioning on noisy first component only."""
    history=np.asarray(history,dtype=float)
    origins=np.asarray(origins)
    if history.ndim!=2 or history.shape[1]!=32 or origins.shape!=(len(history),2) or observation_std<=0:
        raise ValueError("invalid mathematical history")
    p,q=transition(DT)
    result=np.empty((len(history),len(HORIZONS)))
    for i,(row,origin) in enumerate(zip(history,origins,strict=True)):
        t0=int(origin[1])-31
        if t0<0:
            raise ValueError("history starts before initial condition")
        if t0:
            p0,cov=transition(t0*DT)
            mu=p0 @ [1.0,0.0]
        else:
            mu=np.array([1.,0.])
            cov=np.zeros((2,2))
        for j,value in enumerate(row):
            gain=cov[:,0]/(cov[0,0]+observation_std**2)
            mu=mu+gain*(value-mu[0])
            cov=cov-np.outer(gain,cov[0,:])
            if j<31:
                mu=p @ mu
                cov=p @ cov @ p.T+q
        result[i]=[(phi(h*DT) @ mu)[0] for h in HORIZONS]
    return result
