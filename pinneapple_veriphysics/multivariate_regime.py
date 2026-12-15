"""Multivariate BOCPD with normal-inverse-Wishart conjugacy."""
import math

import numpy as np

from .regime_monitor import RegimeEvidence


class MultivariateRegimeMonitor:
    def __init__(self, dimension, hazard=.02, threshold=.5, max_run=512):
        if not isinstance(dimension, int) or dimension < 1 or not 0 < hazard < 1 or not 0 < threshold < 1 or max_run < 2:
            raise ValueError("Invalid configuration")
        self.d, self.hazard, self.threshold, self.max_run = dimension, hazard, threshold, int(max_run)
        self.reset()

    def reset(self):
        self.prior = (np.zeros(self.d), 1., self.d+3., np.eye(self.d))
        self.states = []
        self.log_weights = np.empty(0)

    def _predict(self, x, state):
        m, k, nu, psi = state
        df = nu-self.d+1
        scale = psi*(k+1)/(k*df)
        chol = np.linalg.cholesky(scale)
        z = np.linalg.solve(chol, x-m)
        return (math.lgamma((df+self.d)/2)-math.lgamma(df/2)
                -.5*self.d*math.log(df*math.pi)-np.log(np.diag(chol)).sum()
                -(df+self.d)/2*np.log1p(z@z/df))

    @staticmethod
    def _advance(x, state):
        m,k,nu,psi = state
        delta = x-m
        return m+delta/(k+1), k+1, nu+1, psi+k/(k+1)*np.outer(delta,delta)

    def forecast(self):
        states = [self.prior]+self.states
        w = np.r_[self.hazard, (1-self.hazard)*np.exp(self.log_weights)] if self.states else np.ones(1)
        mean = sum(p*s[0] for p,s in zip(w,states, strict=False))
        cov = sum(p*(s[3]*(s[1]+1)/(s[1]*(s[2]-self.d-1))+np.outer(s[0]-mean,s[0]-mean)) for p,s in zip(w,states, strict=False))
        return mean,cov

    def update(self, observation):
        x = np.asarray(observation,dtype=float)
        if x.shape != (self.d,) or not np.isfinite(x).all():
            raise ValueError("Expected finite vector of configured dimension")
        if not self.states:
            logs = np.zeros(1)
            probability = 0.
        else:
            logs = np.r_[math.log(self.hazard)+self._predict(x,self.prior),
                         self.log_weights+math.log1p(-self.hazard)+[self._predict(x,s) for s in self.states]][:self.max_run]
            logs -= np.logaddexp.reduce(logs)
            probability = float(np.exp(logs[0]))
        self.states = [self._advance(x,s) for s in ([self.prior]+self.states)[:self.max_run]]
        self.log_weights = logs
        mean,cov = self.forecast()
        return RegimeEvidence(probability,int(np.argmax(logs))+1,mean,np.sqrt(np.diag(cov)),probability>=self.threshold)

    def update_residual(self, observed, predicted, scale=1.):
        scale = np.asarray(scale,dtype=float)
        if not np.isfinite(scale).all() or np.any(scale<=0):
            raise ValueError("Invalid scale")
        return self.update((np.asarray(observed)-np.asarray(predicted))/scale)
