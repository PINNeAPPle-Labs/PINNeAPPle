"""Load original native-campaign LPM checkpoint weights on explicit design arrays."""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from . import datasets
from ._models import ZooModel


class CampaignModel(ZooModel):
    adapter = "lpm_campaign"
    field_model = True
    eval_splits = ("validation", "locked")

    def _build(self, config):
        from pinneapple_neural.lpm import LargePhysicsModel
        args = dict(config["model"])
        args["radii"] = tuple(args["radii"])
        return LargePhysicsModel(**args)

    def _load_state(self, state):
        import torch
        state = state.get("state_dict", state)
        for k, v in state.items():
            buffer = self.module._buffers.get(k)
            if buffer is not None and buffer.shape != v.shape:
                self.module._buffers[k] = torch.empty_like(v)
        self.module.load_state_dict(state, strict=True)

    def predict(self, inputs=None, *, warn=True, **named):
        """Predict physical-unit fields from normalized geometry, conditioning and query arrays.

        Stored design labels are accepted too. This is an experimental model, not a certified physical solver.
        """
        import torch

        from pinneapple_neural.lpm import Design
        arrays = named if inputs is None else inputs
        if isinstance(arrays, Mapping) and set(arrays) == {"label"}:
            arrays = str(arrays["label"])
        if isinstance(arrays, str):
            arrays = datasets.design(self.card.data_lineage["dataset"], arrays)
        if not isinstance(arrays, Mapping):
            raise TypeError("campaign prediction expects a normalized design mapping or label")
        kw = {k: torch.as_tensor(arrays[k], dtype=torch.float32)
              for k in ("points", "normals", "query", "params")}
        if "local" in arrays:
            kw["local"] = torch.as_tensor(arrays["local"], dtype=torch.float32)
        with torch.no_grad():
            p = self.module.predict(Design(**kw))
        scales = np.asarray(self.config["field_scales"], dtype=np.float32)
        fields = p["mean"].detach().cpu().numpy() * scales
        return {**{n: fields[:, j] for j, n in enumerate(self.output_names)},
                "std": p["std"].detach().cpu().numpy() * scales, "ood": bool(p["ood"]),
                "ood_score": float(p["ood_score"]), "reasons": list(p.get("reasons") or [])}

    __call__ = predict

    def predict_case(self, label, *, split=None, offline=None):
        return self.predict(datasets.design(self.card.data_lineage["dataset"], label, split=split, offline=offline))

    def evaluate_splits(self, splits=eval_splits, *, offline=None):
        import torch
        out = {}
        name = self.card.data_lineage["dataset"]
        scales = torch.tensor(self.config["field_scales"], dtype=torch.float32)
        for split in splits:
            d = datasets.load(name, split=split, offline=offline)
            err = norm = 0.
            for label in d["label"]:
                a = datasets.design_from_split(d, str(label))
                p = self.predict(a)
                pred = torch.tensor(np.stack([p[k] for k in self.output_names], -1))
                ref = torch.tensor(a["target"], dtype=torch.float32) * scales
                err += float(torch.linalg.vector_norm(pred - ref)) ** 2
                norm += float(torch.linalg.vector_norm(ref)) ** 2
            if norm <= 0:
                raise ValueError("zero reference norm")
            out[f"{split}/relative_l2"] = float(np.sqrt(err/norm))
            out[f"{split}/n_designs"] = float(len(d["label"]))
        return out

    def physics_checks(self):
        from pinneapple_analysis.trust.trust_report import checagem_booleana
        verdict = self.config["campaign_verdict"]
        return [checagem_booleana(f"original locked campaign verdict: {verdict}",
                                  False if verdict == "REJECT" else None,
                                  fonte="original checksummed VeriPhysics report", critica=verdict == "REJECT"),
                checagem_booleana("independent experimental qualification", None, fonte="research only")]

    def example(self):
        ds = datasets.load(self.card.data_lineage["dataset"], split="locked")
        label = str(ds["label"][0])
        p = self.predict_case(label, split="locked")
        return {"model": self.name, "version": self.card.version, "inputs": {"label": label},
                "outputs": {k: float(p[k].mean()) for k in self.output_names},
                "reference": {}, "trust_decision": self.config["campaign_verdict"],
                "note": "actual held-out native design; not production approved"}

    def finetune_cases(self, *args, **kwargs):
        raise NotImplementedError("use the campaign pipeline with new geometry-grouped locked split")
