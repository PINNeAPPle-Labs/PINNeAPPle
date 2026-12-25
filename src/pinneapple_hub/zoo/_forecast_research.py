"""Exact archived scalar mathematical double-well forecasting checkpoint.

The predicted observations and empirical intervals are dimensionless. Four
independent development paths calibrated the intervals; overlapping windows
do not establish a formal conformal guarantee.
"""
from __future__ import annotations

import numpy as np

from ._external_research import ExternalResearch

HORIZONS = (1, 2, 4, 8, 16, 32, 64, 128)
INPUTS = tuple(f"obs_{i:02d}" for i in range(32))
OUTPUTS = tuple(f"future_h{h}" for h in HORIZONS)


class DoubleWellForecast(ExternalResearch):
    adapter = "external_double_well_forecast"
    reference_outputs = list(OUTPUTS)
    horizons = HORIZONS
    n_inputs = 32
    eval_splits = ("locked",)

    def _build(self, config):
        import torch
        from torch import nn

        n_inputs, n_outputs = self.n_inputs, len(self.horizons)

        class Forecast(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("mean", torch.zeros(n_inputs, dtype=torch.float32))
                self.register_buffer("std", torch.ones(n_inputs, dtype=torch.float32))
                self.net = nn.Sequential(
                    nn.Linear(n_inputs, 64), nn.Tanh(), nn.Linear(64, 64),
                    nn.Tanh(), nn.Linear(64, n_outputs),
                )

            def forward(self, x):
                return self.net((x - self.mean) / self.std)

        radius = np.asarray(config["validation_radius"], dtype=float)
        if radius.shape != (n_outputs,) or not np.isfinite(radius).all() or np.any(radius < 0):
            raise ValueError("invalid archived interval calibration")
        return Forecast()

    def _load_state(self, state):
        import torch

        expected = self.module.state_dict()
        if set(state) != set(expected):
            raise ValueError("unexpected original forecast checkpoint keys")
        for key, tensor in state.items():
            if (tensor.shape != expected[key].shape
                    or tensor.dtype != expected[key].dtype
                    or not torch.isfinite(tensor).all()):
                raise ValueError("unexpected original forecast checkpoint layout")
        if not torch.all(state["std"] > 0):
            raise ValueError("invalid training-only scale")
        self.module.load_state_dict(state, strict=True)

    def _forward(self, X):
        import torch

        if not np.isfinite(X).all():
            raise ValueError("finite causal history required")
        with torch.no_grad():
            pred = self.module(torch.as_tensor(X, dtype=torch.float32)).cpu().numpy()
        return {key: pred[:, j] for j, key in enumerate(self.reference_outputs)}

    def interval(self, inputs):
        """Archived development-calibrated empirical intervals, not guarantees."""
        p = self.predict(inputs)
        return {key: np.column_stack((p[key] - radius, p[key] + radius))
                for key, radius in zip(self.reference_outputs, self.config["validation_radius"], strict=True)}

    def metrics(self, pred, target):
        err = np.column_stack([pred[key] for key in self.reference_outputs]) - np.asarray(target, dtype=float)
        rmse = np.sqrt(np.mean(err**2, axis=0))
        coverage = np.mean(np.abs(err) <= self.config["validation_radius"], axis=0)
        return {**{f"rmse_h{h}": float(v) for h, v in zip(self.horizons, rmse, strict=True)},
                **{f"coverage_h{h}": float(v) for h, v in zip(self.horizons, coverage, strict=True)}}

    def save(self, directory):
        raise NotImplementedError("exact original checkpoint is available as a checksummed artifact")


class Lorenz96Forecast(DoubleWellForecast):
    adapter = "external_lorenz96_forecast"
    horizons = (1, 2, 4, 8, 16, 32, 64)
    n_inputs = 320
    reference_outputs = [f"future_h{h}" for h in horizons]


class Lorenz63Forecast(ExternalResearch):
    """Exact original normalized GELU MLP with noise-specific empirical intervals."""

    adapter = "external_lorenz63_forecast"
    horizons = (1, 4, 10, 20, 40)
    noise_levels = (0.01, 0.1, 0.3)
    checkpoint_seed = 9231
    n_inputs = 25
    state_names = ("x", "y", "z")
    reference_outputs = [f"future_h{h}_{c}" for h in horizons for c in ("x", "y", "z")]

    def _build(self, config):
        from torch import nn

        self.norm = {k: np.asarray(config["normalizers"][k], dtype=float)
                     for k in ("xm", "xs", "ym", "ys", "interval_halfwidth")}
        n_out = len(self.reference_outputs)
        for key, shape in (("xm", (self.n_inputs,)), ("xs", (self.n_inputs,)), ("ym", (n_out,)),
                           ("ys", (n_out,)), ("interval_halfwidth", (len(self.noise_levels), n_out))):
            if self.norm[key].shape != shape or not np.isfinite(self.norm[key]).all():
                raise ValueError("invalid original normalizer")
        if np.any(self.norm["xs"] <= 0) or np.any(self.norm["ys"] <= 0) or np.any(self.norm["interval_halfwidth"] < 0):
            raise ValueError("invalid original normalizer scale")
        return nn.Sequential(nn.Linear(self.n_inputs, 64), nn.GELU(), nn.Linear(64, 64),
                             nn.GELU(), nn.Linear(64, n_out))

    def _load_state(self, state):
        import torch

        if set(state) != {"state_dict", "epochs", "seed"} or state["epochs"] != 80 or state["seed"] != self.checkpoint_seed:
            raise ValueError("unexpected original training checkpoint")
        tensors = state["state_dict"]
        expected = self.module.state_dict()
        if set(tensors) != set(expected):
            raise ValueError("unexpected original forecast checkpoint keys")
        for key, tensor in tensors.items():
            if tensor.shape != expected[key].shape or tensor.dtype != expected[key].dtype or not torch.isfinite(tensor).all():
                raise ValueError("unexpected original forecast checkpoint layout")
        self.module.load_state_dict(tensors, strict=True)

    def extra_range_mask(self, X):
        return np.isin(X[:, -1], self.noise_levels)

    def _forward(self, X):
        import torch

        if not np.isfinite(X).all():
            raise ValueError("finite causal history required")
        with torch.no_grad():
            pred = self.module(torch.as_tensor((X - self.norm["xm"]) / self.norm["xs"], dtype=torch.float32)).numpy()
        pred = pred * self.norm["ys"] + self.norm["ym"]
        return {k: pred[:, i] for i, k in enumerate(self.reference_outputs)}

    def interval(self, inputs):
        X = self.as_array(inputs)
        if not self.extra_range_mask(X).all():
            raise ValueError("no original interval calibration for requested noise level")
        idx = np.searchsorted(self.noise_levels, X[:, -1])
        p = self.predict(X)
        width = self.norm["interval_halfwidth"][idx]
        return {k: np.column_stack((p[k] - width[:, i], p[k] + width[:, i]))
                for i, k in enumerate(self.reference_outputs)}

    def evaluate_xy(self, X, Y):
        X = self.as_array(X)
        Y = np.asarray(Y, dtype=float)
        pred = self._forward(X)
        p = np.column_stack([pred[k] for k in self.reference_outputs])
        metrics = {}
        for j, noise in enumerate(self.noise_levels):
            use = X[:, -1] == noise
            if not np.any(use):
                continue
            for i, h in enumerate(self.horizons):
                width = len(self.state_names)
                sl = slice(width*i, width*(i+1))
                truth = Y[use, sl]
                err = p[use, sl] - truth
                tag = f"noise{noise}_h{h}"
                metrics[f"{tag}_relative_l2"] = float(np.linalg.norm(err)/np.linalg.norm(truth))
                metrics[f"{tag}_coverage"] = float(np.mean(np.abs(err) <= self.norm["interval_halfwidth"][j, sl]))
                for c, val in zip(self.state_names, np.sqrt(np.mean(err**2, axis=0)), strict=True):
                    metrics[f"{tag}_rmse_{c}"] = float(val)
        return metrics

    def save(self, directory):
        raise NotImplementedError("exact original checkpoint is available as a checksummed artifact")

class MackeyGlassForecast(Lorenz63Forecast):
    adapter = "external_mackey_glass_forecast"
    horizons = (1, 2, 4, 8, 16)
    n_inputs = 13
    state_names = ("x",)
    reference_outputs = [f"future_h{h}" for h in horizons]


class OUForecast(DoubleWellForecast):
    adapter = "external_ou_forecast"
    horizons = (1, 2, 4, 8, 16, 32)
    reference_outputs = [f"future_h{h}" for h in horizons]

    def known_law(self, inputs):
        """Original dimensionless finite-history conditional expectation."""
        X = self.as_array(inputs)
        phi = np.exp(-0.1)
        q = -np.expm1(-0.2) / 2
        noise = self.config["observation_scale"]
        mu = np.zeros(len(X))
        var = 0.5
        for value in X.T:
            gain = var / (var + noise**2)
            mu += gain * (value - mu)
            var = (1 - gain) * var
            mu = phi * mu
            var = phi**2 * var + q
        return mu[:, None] * phi**(np.asarray(self.horizons)-1)

    def evaluate_xy(self, X, Y):
        X = self.as_array(X)
        result = super().evaluate_xy(X, Y)
        rmse = np.sqrt(np.mean((self.known_law(X) - Y)**2, axis=0))
        result.update({f"known_law_rmse_h{h}": float(v) for h,v in zip(self.horizons,rmse,strict=True)})
        return result


class RandomWalkForecast(Lorenz63Forecast):
    adapter = "external_random_walk_forecast"
    horizons = (1,4,10,20,40)
    n_inputs = 8
    noise_levels = (0.0,)
    reference_outputs = [f"increment_h{h}" for h in horizons]

    def extra_range_mask(self, X):
        return np.isfinite(X).all(axis=1)

    def interval(self, inputs):
        p = self.predict(inputs)
        width = self.norm["interval_halfwidth"][0]
        return {k:np.column_stack((p[k] - width[i],p[k] + width[i]))
                for i,k in enumerate(self.reference_outputs)}

    def known_law_interval(self, inputs):
        X = self.as_array(inputs)
        width = np.asarray(self.config["exact_width"], dtype=float)
        return {k:np.tile([-width[i],width[i]],(len(X),1))
                for i,k in enumerate(self.reference_outputs)}

    def evaluate_xy(self, X, Y):
        X = self.as_array(X)
        Y = np.asarray(Y,dtype=float)
        pred = self._forward(X)
        p = np.column_stack([pred[k] for k in self.reference_outputs])
        err = p-Y
        width = self.norm["interval_halfwidth"][0]
        exact = self.config["exact_width"]
        result = {}
        for i,h in enumerate(self.horizons):
            result[f"rmse_h{h}"] = float(np.sqrt(np.mean(err[:,i]**2)))
            result[f"conditional_mean_rmse_h{h}"] = float(np.sqrt(np.mean(Y[:,i]**2)))
            result[f"coverage_h{h}"] = float(np.mean(np.abs(err[:,i])<=width[i]))
            result[f"known_law_coverage_h{h}"] = float(np.mean(np.abs(Y[:,i])<=exact[i]))
        return result


class StochasticOscillatorForecast(DoubleWellForecast):
    adapter = "external_stochastic_oscillator_forecast"
    horizons = (1,2,4,8,16,32,64)
    reference_outputs = [f"future_h{h}" for h in horizons]

    @staticmethod
    def _phi(t):
        """Original fixed dimensionless two-component mathematical transition."""
        d, w = 0.05, np.sqrt(1-0.05**2)
        return np.exp(-d*t)*np.array([[np.cos(w*t)+d/w*np.sin(w*t),np.sin(w*t)/w],
                                      [-np.sin(w*t)/w,np.cos(w*t)-d/w*np.sin(w*t)]])

    @classmethod
    def _transition(cls, t):
        p = cls._phi(t)
        stationary = np.diag([.3**2/(4*.05),.3**2/(4*.05)])
        q = stationary - p @ stationary @ p.T
        return p, (q+q.T)*.5

    def known_law(self, inputs, origin_index):
        """Original conditional mean needs the archived history's origin."""
        X = self.as_array(inputs)
        origin = np.asarray(origin_index)
        if origin.shape != (len(X),) or not np.isfinite(origin).all() or np.any(origin < 31) or np.any(origin != origin.astype(int)):
            raise ValueError("one valid original origin index per causal history required")
        obs_std = self.config["observation_scale"]
        p,q = self._transition(.25)
        result = np.empty((len(X),len(self.horizons)))
        for i,(row,t) in enumerate(zip(X,origin,strict=True)):
            t0 = int(t)-31
            if t0:
                p0,cov = self._transition(t0*.25)
                mu = p0 @ [1.,0.]
            else:
                mu = np.array([1.,0.])
                cov = np.zeros((2,2))
            for j,value in enumerate(row):
                gain = cov[:,0]/(cov[0,0]+obs_std**2)
                mu += gain*(value-mu[0])
                cov -= np.outer(gain,cov[0,:])
                if j<31:
                    mu = p @ mu
                    cov = p @ cov @ p.T + q
            result[i] = [(self._phi(h*.25) @ mu)[0] for h in self.horizons]
        return result

    def evaluate_splits(self, splits=("locked",), *, offline=None):
        from . import datasets

        result = super().evaluate_splits(splits, offline=offline)
        for role in splits:
            d = datasets.load(self.card.data_lineage["dataset"], role, offline=offline)
            x,y = d.xy(self.input_names,self.output_names)
            rmse = np.sqrt(np.mean((self.known_law(x,d["origin_index"])-y)**2,axis=0))
            result.update({f"{role}/known_law_rmse_h{h}":float(v) for h,v in zip(self.horizons,rmse,strict=True)})
        return result


class HistoricalSunspotsForecast(ExternalResearch):
    adapter = "external_historical_sunspots_forecast"
    horizons = (1,2,4,5)
    n_inputs = 12
    seasonal_period = 11
    checkpoint_seed = 9231
    reference_outputs = [f"future_h{h}" for h in horizons]

    def _build(self, config):
        from torch import nn

        self.norm = {k:np.asarray(config["normalizers"][k],dtype=float)
                     for k in ("center","scale","xm","ym","ridge","dev_halfwidth")}
        n_out=len(self.horizons)
        for key,shape in (("center",()),("scale",()),("xm",(self.n_inputs,)),("ym",(n_out,)),("ridge",(self.n_inputs,n_out)),("dev_halfwidth",(n_out,))):
            if self.norm[key].shape != shape or not np.isfinite(self.norm[key]).all():
                raise ValueError("invalid archived historical normalizer")
        if self.norm["scale"] <= 0 or np.any(self.norm["dev_halfwidth"] < 0):
            raise ValueError("invalid archived historical scale")
        return nn.Sequential(nn.Linear(self.n_inputs,16),nn.GELU(),nn.Linear(16,n_out))

    def _load_state(self, state):
        import torch

        if set(state)!={"state_dict","seed","epochs"} or state["seed"]!=self.checkpoint_seed or state["epochs"]!=80:
            raise ValueError("unexpected historical checkpoint")
        expected=self.module.state_dict()
        if set(expected)!=set(state["state_dict"]):
            raise ValueError("unexpected historical checkpoint layout")
        for key,v in state["state_dict"].items():
            if v.shape!=expected[key].shape or v.dtype!=expected[key].dtype or not torch.isfinite(v).all():
                raise ValueError("unexpected historical tensor layout")
        self.module.load_state_dict(state["state_dict"],strict=True)

    def _forward(self,X):
        import torch

        if not np.isfinite(X).all():
            raise ValueError("finite historical inputs required")
        z=(X-float(self.norm["center"]))/float(self.norm["scale"])
        with torch.no_grad():
            pred=self.module(torch.as_tensor(z,dtype=torch.float32)).numpy()*float(self.norm["scale"])+float(self.norm["center"])
        return {k:pred[:,i] for i,k in enumerate(self.reference_outputs)}

    def interval(self,inputs):
        p=self.predict(inputs)
        return {k:np.column_stack((p[k]-w,p[k]+w)) for k,w in zip(self.reference_outputs,self.norm["dev_halfwidth"],strict=True)}

    def evaluate_xy(self,X,Y):
        X=self.as_array(X)
        center,scale=float(self.norm["center"]),float(self.norm["scale"])
        z=(X-center)/scale
        prediction=self._forward(X)
        p=np.column_stack([prediction[k] for k in self.reference_outputs])
        ridge=((z-self.norm["xm"])@self.norm["ridge"]+self.norm["ym"])*scale+center
        persistence=np.repeat(X[:,-1:],len(self.horizons),axis=1)
        seasonal=X[:,np.asarray(self.horizons)-self.seasonal_period+self.n_inputs-1]
        mean=np.full_like(p,center)
        result={}
        err=p-Y
        for i,h in enumerate(self.horizons):
            for key,v in (("model",p),("ridge",ridge),("persistence",persistence),(f"seasonal{self.seasonal_period}",seasonal),("train_mean",mean)):
                result[f"h{h}_rmse_{key}"]=float(np.sqrt(np.mean((v[:,i]-Y[:,i])**2)))
            result[f"h{h}_coverage"]=float(np.mean(abs(err[:,i])<=self.norm["dev_halfwidth"][i]))
            result[f"h{h}_bias"]=float(np.mean(err[:,i]))
        return result

    def save(self,directory):
        raise NotImplementedError("exact original historical checkpoint is available as a checksummed artifact")


class HistoricalFXForecast(DoubleWellForecast):
    """Archived retrospective historical software audit, not a live forecast service."""

    adapter = "external_historical_fx_forecast"
    horizons = (1,2,5,10,20)
    reference_outputs = [f"historical_logdiff_h{h}" for h in horizons]

class WhiteNoiseForecast(RandomWalkForecast):
    adapter = "external_white_noise_forecast"
    checkpoint_seed = 1179231
    reference_outputs = [f"future_h{h}" for h in RandomWalkForecast.horizons]

    def evaluate_xy(self, X, Y):
        X = self.as_array(X)
        Y = np.asarray(Y, dtype=float)
        result = super().evaluate_xy(X, Y)
        mean = self.norm["ym"]
        ridge = (X-self.norm["xm"])/self.norm["xs"] @ np.asarray(self.config["ridge"],dtype=float)*self.norm["ys"]+mean
        for i,h in enumerate(self.horizons):
            for key,err in (("ridge_rmse",ridge[:,i]-Y[:,i]),("train_mean_rmse",mean[i]-Y[:,i]),
                            ("persistence_rmse",X[:,-1]-Y[:,i])):
                result[f"{key}_h{h}"] = float(np.sqrt(np.mean(err**2)))
        return result


class HistoricalAggregateCountForecast(DoubleWellForecast):
    adapter = "external_historical_aggregate_count_forecast"
    horizons = (1,2,3,5,7)
    n_inputs = 16
    reference_outputs = [f"historical_count_h{h}" for h in horizons]

class HistoricalLogViewsForecast(HistoricalSunspotsForecast):
    adapter = "external_historical_log_views_forecast"
    horizons = (1,2,3,5,7)
    n_inputs = 16
    seasonal_period = 7
    checkpoint_seed = 11917
    reference_outputs = [f"historical_logview_h{h}" for h in horizons]
