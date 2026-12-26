"""Inference-only numeric checkpoints from original civil research and HST fits.

No pickle, no training or certification here. Explicit diagnostic opt-in is
required to query outside the archived training range.
"""
from __future__ import annotations

import numpy as np

from ._models import ZooModel


class _NumericModule:
    def eval(self):
        return self


class NumericalArchive(ZooModel):
    def _build(self, config):
        return _NumericModule()

    def _load_state(self, state):
        if any(a.dtype.kind not in "biufU" or (a.dtype.kind in "biuf" and not np.all(np.isfinite(a))) for a in state.values()):
            raise ValueError("Invalid numeric archive")
        self.state = {k: v.copy() for k, v in state.items()}

    def predict(self, inputs=None, *, warn=True, allow_extrapolation=False, **named):
        x = self.as_array(named if inputs is None else inputs)
        if not np.all(np.isfinite(x)):
            raise ValueError("Finite inputs required")
        if not allow_extrapolation and not np.all(self.in_range(x)):
            raise ValueError("Outside archived training domain; no deployment approval")
        return self._forward(x)

    __call__ = predict

    def physics_checks(self):
        from pinneapple_analysis.trust.trust_report import checagem_booleana
        return [
            checagem_booleana("Original archived research decision", False if self.card.trust_decision == "REJECT" else None,
                              fonte="original research evidence", critica=self.card.trust_decision == "REJECT"),
            checagem_booleana("Independent production qualification", None, fonte="not performed"),
        ]

    def finetune_cases(self, *a, **kw):
        raise NotImplementedError("Archived model is inference-only")

    def train_inputs(self, x):
        raise NotImplementedError("Archived model is inference-only")

    train_targets = train_inputs
    train_outputs = train_inputs

    def save(self, directory):
        raise NotImplementedError("Original numeric checkpoint is already checksummed")


class HeatedPipeMLP(NumericalArchive):
    adapter = "civil_heated_pipe_npz"
    reference_outputs = ["dp_total_pa", "Nu_m"]
    eval_splits = ("test", "shift")

    def _load_state(self, state):
        super()._load_state(state)
        dims = (5, 64, 64, 64, 2)
        for i, (a, b) in enumerate(zip(dims[:-1], dims[1:], strict=True)):
            for key, shape in ((f"layer_{i}_weight", (b, a)), (f"layer_{i}_bias", (b,))):
                if self.state[key].shape != shape or self.state[key].dtype != np.float32:
                    raise ValueError("Unexpected original MLP weight layout")
        for k, n in (("input_mean", 5), ("input_scale", 5), ("output_mean", 2), ("output_scale", 2),
                     ("ood_lo", 5), ("ood_hi", 5), ("ood_log", 5), ("ood_mean", 5), ("ood_scale", 5)):
            if self.state[k].shape != (n,):
                raise ValueError("Unexpected original MLP normalization layout")
        if any(np.any(self.state[k] <= 0) for k in ("input_scale", "output_scale", "ood_scale")):
            raise ValueError("Invalid normalization scales")
        if self.state["ood_train_Z"].shape != (5,5) or self.state["ood_spacing"] <= 0 or self.state["ood_knn_limit"] <= 0:
            raise ValueError("Invalid archived training group OOD state")

    def extra_range_mask(self, X):
        s=self.state
        positive=np.all(X[:, s["ood_log"]] > 0, axis=1)
        Z=X.copy()
        Z[:, s["ood_log"]]=np.log10(np.maximum(Z[:, s["ood_log"]],np.finfo(float).tiny))
        Z=(Z-s["ood_mean"])/s["ood_scale"]
        nearest=np.min(np.linalg.norm(Z[:,None,:]-s["ood_train_Z"][None,:,:],axis=2),axis=1)
        return positive & (nearest <= float(s["ood_spacing"]*s["ood_knn_limit"])) & np.all((X>=s["ood_lo"]) & (X<=s["ood_hi"]),axis=1)

    def _forward(self, X):
        s=self.state
        x=((X-s["input_mean"])/s["input_scale"]).astype(np.float32)
        for i in range(4):
            x=x@s[f"layer_{i}_weight"].T+s[f"layer_{i}_bias"]
            if i<3:
                x=x/(1+np.exp(-np.clip(x,-80,80)))
        p=x.astype(np.float64)*s["output_scale"]+s["output_mean"]
        return {k:p[:,i] for i,k in enumerate(self.output_names)} | {"ood":~self.in_range(X)}

    def metrics(self,pred,target):
        return {k+"_rmse":float(np.sqrt(np.mean((pred[k]-target[:,i])**2))) for i,k in enumerate(self.output_names)}


class StructuralPOD(NumericalArchive):
    adapter = "civil_structural_pod_ridge_npz"
    eval_splits = ("test",)
    field_model=True

    def _load_state(self,state):
        super()._load_state(state)
        s=self.state
        if tuple(s["grid_n"])!=(24,24,169) or s["mean"].shape!=(292032,) or s["modes"].shape!=(292032,3) or s["ridge_weights"].shape!=(4,3):
            raise ValueError("Unexpected structural checkpoint shape")
        if s["input_mean"].shape!=(4,) or s["input_scale"].shape!=(4,) or np.any(s["input_scale"]<=0):
            raise ValueError("Unexpected structural standardization")
        if list(s["design_names"]) != self.input_names or float(s["reference_load_n"]) != 600:
            raise ValueError("Unexpected design names/load")

    def _forward(self,X):
        s=self.state
        a=(X-s["input_mean"])/s["input_scale"]
        shape=tuple(s["grid_n"])
        field=np.stack([(s["mean"]+s["modes"]@(x@s["ridge_weights"])).reshape(*shape,3) for x in a])
        return {"displacement":field,"ood":~self.in_range(X)}

    def evaluate_splits(self,splits=eval_splits,*,offline=None):
        from . import datasets
        import io
        with np.load(io.BytesIO(datasets.evidence_member(self.card.data_lineage["dataset"],"locked_2.npz",offline=offline)),allow_pickle=False) as a:
            p=self.predict(a["design"],allow_extrapolation=True)["displacement"][0]
            occ=a["occupancy"]; y=a["grid_reference"]
            rel=float(np.linalg.norm((p-y)[occ])/np.linalg.norm(y[occ]))
        # Only grid error is replayed here; native-node interpolation remains documented in original evidence.
        return {"test/grid_relative_l2":rel}


class HSTContinuum(NumericalArchive):
    adapter="hst_empirical_continuum_npz"
    eval_splits=("heldout",)

    def _load_state(self,state):
        super()._load_state(state)
        s=self.state
        if s["coefficients"].shape!=(3,) or s["covariance"].shape!=(3,3) or s["wavelength_scale"]<=0:
            raise ValueError("Unexpected original continuum checkpoint")
        if not np.allclose(s["covariance"],s["covariance"].T,rtol=1e-12,atol=0) or min(np.linalg.eigvalsh(s["covariance"])) < -1e-40:
            raise ValueError("Invalid coefficient covariance")

    def _forward(self,X):
        s=self.state
        a=np.polynomial.polynomial.polyvander((X[:,0]-s["wavelength_center"])/s["wavelength_scale"],2)
        return {"flux":a@s["coefficients"],"flux_uncertainty":np.sqrt(np.maximum(0,np.einsum("...i,ij,...j->...",a,s["covariance"],a))),"ood":~self.in_range(X)}

    def evaluate_splits(self,splits=eval_splits,*,offline=None):
        from . import datasets
        d=datasets.load(self.card.data_lineage["dataset"],"reference",offline=offline)
        use=d["holdout_mask"]
        y=d["flux"][use]
        p=self.predict(wavelength=d["wavelength"][use])["flux"]
        return {"heldout/relative_l2":float(np.linalg.norm(p-y)/np.linalg.norm(y))}
