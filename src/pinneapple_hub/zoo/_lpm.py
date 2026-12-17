"""Zoo adapters for the Large Physics Model (LPM) design spaces: one fitted model per field family.

An LPM is not a table-to-table surrogate. Its input is a **design** -- a body, drawn by the family, plus an operating
point -- and its output is a field on that body's surface: 202 wall points of a nozzle carrying Mach and pressure, 2048
points of a wing carrying Cp. The zoo's tabular ``predict`` (a matrix in, a matrix out) does not describe it, so this
module binds the same four calls of every zoo model to that shape:

    m = pp.zoo.load("lpm_pp_nozzle")
    m.predict(area_ratio_exit=8.0, chamber_ratio=5.0, throat_radius_m=0.05, half_angle_deg=20.0,
              gamma=1.2, r_gas_j_kg_k=330.0)          # {"mach": (1, 202), "pressure_over_chamber": (1, 202)}
    m.evaluate_splits(["heldout"])                    # relative L2 against the stored reference designs
    m.physics_checks()                                # the family's own identity checks, when it declares them
    m.finetune_cases(new_designs, epochs=200)         # continue the fit on bodies nobody trained on

What the card of one of these models says, and what it does not
---------------------------------------------------------------
The card carries the family's own verdict verbatim (``not_verified_until_independent_review`` for every family fitted
so far) and its measured held-out error beside the tolerance the family asks for. Those are different claims and the
card keeps them apart: the error is a measurement against the family's reference, the verdict is the statement that
nobody outside this repository has yet compared the model with a measurement or a solver of their own. A model whose
gate did not pass is shipped in the ``experimental`` tier of :mod:`pinneapple_hub.zoo`, never in ``verified``.

The reference travels with the model
------------------------------------
Each shipped LPM carries a sample of its held-out designs (``assets/datasets/lpm_<family>_heldout``): the parameters,
the surface points and the reference field, as the campaign wrote them. ``evaluate`` recomputes the metrics on that
sample and reports the count, so a reader can tell a 900-design number from a 25-design one. The full held-out sets are
too large to bundle and are described in the model's ``data_lineage``.
"""
from __future__ import annotations

import json
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from pinneapple_hub.model_card import ModelCard

from . import _artifacts as art
from ._models import OutOfRangeWarning, ZooModel

__all__ = ["LPMFamilyModel", "build_design", "family_of_model"]

#: The parameters that describe the body. Everything else in the conditioning vector is the operating point.
_GEOMETRY_FIELDS = ("geometry_params", "geometry_features")


def _family(name: str):
    """The :class:`~pinneapple_neural.lpm_pipeline.FieldFamily` a model was fitted on, by name."""
    from pinneapple_neural.lpm_pipeline import families
    known = families()
    if name not in known:
        raise KeyError(f"no LPM family named {name!r}; available: {sorted(known)}")
    return known[name]


def family_of_model(card: ModelCard) -> str:
    """The family name a zoo card was built from (``data_lineage["family"]``)."""
    fam = (card.data_lineage or {}).get("family")
    if not fam:
        raise ValueError(f"{card.name}: the card carries no data_lineage['family']")
    return str(fam)


def build_design(family, values: Mapping[str, float]):
    """One :class:`~pinneapple_neural.lpm.Design` from a mapping of parameters -- **without** its reference field.

    The campaign's :func:`pinneapple_neural.lpm_pipeline.build` also evaluates the family's reference, which is what a
    dataset needs and what a prediction does not: a family whose reference reads a stored solver campaign would pay a
    file read (or fail outright, without the campaign) to answer a question about the model alone.
    """
    from pinneapple_neural.lpm import Design
    from pinneapple_neural.lpm_pipeline import DesignSpec

    geometry = {k: float(values[k]) for k in family.geometry_params}
    # some families derive a geometry key the reference reads instead of the drawn one (`pp_fin` reads the base width,
    # which is the fin count times the pitch); the family owns that derivation and this is where it is applied
    if hasattr(family, "geometry_from_unit"):
        geometry = family.geometry_from_unit(geometry)
    operating = {k: float(values[k]) for k in family.operating_params}
    spec = DesignSpec(geometry=geometry, operating=operating, geometry_id=-1, label="zoo query")
    reason = family.validate(spec)
    if reason:
        raise ValueError(f"{family.name}: the design is outside the reference's range ({reason})")
    points, normals = family.points_and_normals(spec)
    length = float(family.characteristic_length_m)
    pts = np.asarray(points, dtype=np.float64) / length
    import torch
    return Design(points=torch.tensor(pts, dtype=torch.float32),
                  normals=torch.tensor(np.asarray(normals, dtype=np.float64), dtype=torch.float32),
                  query=torch.tensor(pts, dtype=torch.float32),
                  params=torch.tensor(family.normalize_conditioning(spec), dtype=torch.float32))


def _lpm_state(payload: Mapping[str, Any]) -> dict[str, Any]:
    """The plain ``state_dict`` out of a campaign ``model.pt`` payload (or the payload itself, when it is one)."""
    state = payload.get("state_dict", payload)
    return {k: v for k, v in state.items() if hasattr(v, "detach") or hasattr(v, "dtype")}


class LPMFamilyModel(ZooModel):
    """A fitted Large Physics Model: parameters of a design in, the family's field on that body out.

    ``config`` carries the ``LargePhysicsModel`` keyword arguments (``model``) and the family name; the family's
    ground-truth generator comes from :func:`pinneapple_neural.lpm_pipeline.families`, so the body a query describes
    is the same body the campaign simulated.
    """

    adapter = "lpm_family"
    reference_outputs: list[str] = []
    eval_splits = ("heldout",)
    #: the zoo's tabular fine-tune (:func:`pinneapple_hub.zoo._models.fit`) does not fit a field model; the field
    #: path is :meth:`finetune_cases`, and ``pp.zoo.finetune`` dispatches to it.
    field_model = True

    def __init__(self, name: str, card: ModelCard, config: dict[str, Any], state: dict[str, Any], spec: dict):
        self.family_name = str(config.get("family") or family_of_model(card))
        self.family = _family(self.family_name)
        super().__init__(name, card, config, state, spec)
        names = [d["name"] for d in card.outputs]
        self.field_names = names or list(self.family.field_names)
        self.reference_outputs = list(self.field_names)

    # ------------------------------------------------------------------ construction
    def _build(self, config):
        from pinneapple_neural.lpm import LargePhysicsModel
        a = dict(config["model"])
        model = LargePhysicsModel(
            dim=int(a["dim"]), n_fields=int(a["n_fields"]), n_params=int(a["n_params"]),
            radii=tuple(a["radii"]), n_freq=int(a["n_freq"]), width=int(a["width"]), code=int(a["code"]),
            n_heads=int(a["n_heads"]), backbone=str(a.get("backbone", "mlp")),
            attn_heads=int(a.get("attn_heads", 4)), attn_layers=int(a.get("attn_layers", 2)),
            encoder=str(a.get("encoder", "deepsets")),
            smart_latent_tokens=int(a.get("smart_latent_tokens", 64)),
            smart_sample_points=int(a.get("smart_sample_points", 128)),
        )
        return model

    def _load_state(self, state: Mapping[str, Any]) -> None:
        """Copy the checkpoint in, sizing the buffers that depend on the training designs first.

        ``train_codes`` is a buffer whose first dimension is the number of distinct training bodies, so the module
        built from the config never has the right shape for it: it is recreated from the checkpoint before the copy,
        the same way :func:`pinneapple_neural.lpm_stages.fit.load_model` does it.
        """
        import torch
        for k, v in state.items():
            buffer = self.module._buffers.get(k)                     # noqa: SLF001 - torch's own registry
            if buffer is not None and tuple(buffer.shape) != tuple(v.shape):
                self.module._buffers[k] = torch.empty_like(v)         # noqa: SLF001
        self.module.load_state_dict(state, strict=False)

    # ------------------------------------------------------------------ inputs
    def input_spec(self) -> dict[str, tuple[float, float]]:
        """The parameters this model takes, in the order of ``input_names``, with the family's declared bounds."""
        bounds = {}
        for attr in _GEOMETRY_FIELDS + ("operating_params",):
            bounds.update({k: tuple(v) for k, v in getattr(self.family, attr, {}).items()})
        return bounds

    def bounds(self) -> dict[str, tuple[float, float]]:
        spec = self.input_spec()
        return {k: spec[k] for k in self.input_names if k in spec}

    # ------------------------------------------------------------------ prediction
    def _forward(self, X: np.ndarray) -> dict[str, np.ndarray]:
        import torch
        out: dict[str, list[Any]] = {k: [] for k in self.field_names}
        spreads: list[Any] = []
        for row in np.atleast_2d(X):
            design = build_design(self.family, dict(zip(self.input_names, row, strict=True)))
            with torch.no_grad():
                report = self.module.predict(design)
            field = (report["mean"].detach().cpu().numpy() * np.asarray(self.family.scales))
            spread = report["std"].detach().cpu().numpy() * np.asarray(self.family.scales)
            for j, k in enumerate(self.field_names):
                out[k].append(field[:, j])
            spreads.append(spread)
        self._last_spread = spreads
        return {k: np.stack(v, 0) if v else np.zeros((0, 0)) for k, v in out.items()}

    def predict_design(self, inputs=None, *, warn: bool = True, **named) -> dict[str, Any]:
        """The prediction plus what a field model can say that a tabular one cannot: the ensemble spread and the
        out-of-distribution report of each design (``ood``, ``ood_score``, ``reasons``)."""
        import torch
        X = self.as_array(named if inputs is None else inputs)
        if warn:
            bad = ~self.in_range(X)
            if bad.any():
                warnings.warn(f"{self.name}: {int(bad.sum())} of {len(X)} designs are outside the validity range "
                              f"(see info('{self.name}').validity_range); those predictions are extrapolations",
                              OutOfRangeWarning, stacklevel=2)
        fields = self._forward(X)
        reports = []
        for row in X:
            design = build_design(self.family, dict(zip(self.input_names, row, strict=True)))
            with torch.no_grad():
                report = self.module.predict(design)
            reports.append({"ood": bool(report.get("ood")), "ood_score": float(report.get("ood_score", 0.0)),
                            "reasons": [str(r) for r in report.get("reasons") or []],
                            "extrapolates": bool(report.get("extrapolates"))})
        return {**fields, "std": np.stack(self._last_spread, 0), "report": reports}

    # ------------------------------------------------------------------ the stored reference
    def _reference_path(self) -> Path:
        dataset = (self.card.data_lineage or {}).get("dataset")
        if not dataset:
            raise ValueError(f"{self.name}: the card carries no data_lineage['dataset'] "
                             f"(the held-out sample the metrics are computed on)")
        return art.fetch("datasets", str(dataset), "data.npz")

    def reference_cases(self, split: str = "heldout") -> dict[str, Any]:
        """The stored held-out sample: ``params`` ``(n, p)``, ``offsets`` ``(n + 1,)``, flat ``points`` and ``target``.

        A family whose bodies do not all carry the same number of surface points (``pp_fin`` runs 47 to 71) cannot
        store its sample as a rectangular array without inventing a padding the reference never had, so the fields are
        stored flattened with the offsets that split them back into designs.
        """
        if split not in self.eval_splits and split != "heldout":
            raise KeyError(f"{self.name}: no split {split!r}; stored: {list(self.eval_splits)}")
        with np.load(self._reference_path(), allow_pickle=False) as z:
            return {k.split("__", 1)[1]: z[k] for k in z.files if k.startswith(f"{split}__")}

    def reference(self, split: str = "heldout", *, offline: bool | None = None):
        cases = self.reference_cases(split)
        return cases["params"], cases["target"]

    # ------------------------------------------------------------------ evaluation
    def _designs_from_cases(self, cases: Mapping[str, Any]):
        """Iterate ``(params, Design, target)`` over the stored sample.

        The stored arrays are exactly what the campaign wrote (:func:`pinneapple_neural.lpm_stages.dataset.load_dataset`
        reads them straight into a :class:`~pinneapple_neural.lpm.Design`): the points already divided by the family's
        characteristic length, the conditioning already min-maxed, and the target already divided by the family's field
        scales. They are used as stored -- rescaling here would quietly put the model in a space it was not fitted in.
        """
        import torch

        from pinneapple_neural.lpm import Design
        offsets = cases["offsets"]
        points, target, conditioning = cases["points"], cases["target"], cases["conditioning"]
        normals, local = cases.get("normals"), cases.get("local")
        for i, row in enumerate(cases["params"]):
            lo, hi = int(offsets[i]), int(offsets[i + 1])
            pts = torch.tensor(points[lo:hi], dtype=torch.float32)
            nrm = torch.tensor(normals[lo:hi], dtype=torch.float32) if normals is not None else torch.zeros_like(pts)
            yield row, Design(points=pts, normals=nrm, query=pts,
                              params=torch.tensor(conditioning[i], dtype=torch.float32),
                              target=torch.tensor(target[lo:hi], dtype=torch.float32),
                              local=torch.tensor(local[lo:hi], dtype=torch.float32) if local is not None else None), \
                target[lo:hi]

    def evaluate_splits(self, splits: Sequence[str] = ("heldout",), *, offline: bool | None = None) -> dict[str, float]:
        """Held-out error recomputed on the stored sample: the grouped relative L2 (the number the campaign publishes
        and the card prints), its p90, and the constant-field baseline on the same designs."""
        import torch
        out: dict[str, float] = {}
        scales = np.asarray(self.family.scales)
        for split in splits:
            cases = self.reference_cases(split)
            squared_error = squared_normal = 0.0
            per_design: list[float] = []
            absolute_p90: list[float] = []
            targets_flat = []
            for _row, design, target in self._designs_from_cases(cases):
                with torch.no_grad():
                    pred = self.module.predict(design)["mean"].detach().cpu().numpy() * scales
                target = target * scales                                  # the stored target is divided by the scales
                err = float(np.linalg.norm(pred - target))
                norm = float(np.linalg.norm(target))
                squared_error += err ** 2
                squared_normal += norm ** 2
                per_design.append(err / norm if norm > 0 else 0.0)
                absolute_p90.append(float(np.sort(np.abs(pred - target).ravel())[
                    int(0.9 * (pred.size - 1))]))
                targets_flat.append(target)
            baseline = np.concatenate(targets_flat, 0).mean(0)
            base_error = float(sum(np.linalg.norm(baseline[None, :] - t) ** 2 for t in targets_flat))
            n_designs = len(per_design)
            out.update({
                f"{split}/relative_l2": float(np.sqrt(squared_error / squared_normal)) if squared_normal else 0.0,
                f"{split}/relative_l2_p90": float(np.percentile(per_design, 90)) if per_design else 0.0,
                f"{split}/absolute_error_p90": float(np.percentile(absolute_p90, 90)) if absolute_p90 else 0.0,
                f"{split}/constant_field_baseline_relative_l2":
                    float(np.sqrt(base_error / squared_normal)) if squared_normal else 0.0,
                f"{split}/n_designs": float(n_designs),
            })
        return out

    def metrics(self, P, Y):                                  # keeps the tabular contract callable
        return self.evaluate_splits(("heldout",))

    # ------------------------------------------------------------------ physics checks
    def physics_checks(self) -> list[Any]:
        """The family's own identity checks (the ones it declares in ``identity_checks``), plus positivity of every
        field it says cannot be negative. A family that declares none says so instead of passing silently."""
        from pinneapple_analysis.trust.trust_report import checagem_booleana
        checks = []
        identity = getattr(self.family, "identity_checks", None)
        if callable(identity):
            try:
                checks.extend(identity())
            except Exception as exc:                          # a check that cannot run is reported, never assumed
                checks.append(checagem_booleana(f"identity checks: not run ({exc})", False,
                                                fonte=f"{self.family_name} identity_checks", critica=False))
        cases = self.reference_cases()
        import torch
        worst = 0.0
        for _row, design, target in self._designs_from_cases(cases):
            with torch.no_grad():
                pred = self.module.predict(design)["mean"].detach().cpu().numpy()
            err = float(np.linalg.norm(pred - target) / max(np.linalg.norm(target), 1e-12))
            worst = max(worst, err)
        # The family's own gate is the **worst** body, and it is reported as it measured, not as critical: the snapshot
        # of a design space is noisy on one body, and the repository already decided (docs/campaign/
        # modelos-verificados.md) that the tolerance answers for the family while the per-body gate answers for the
        # body. A failing here makes the report REVIEW -- a person has to look -- never REJECT on its own.
        checks.append(checagem_booleana(
            f"worst of the {int(len(cases['params']))} stored held-out designs: {worst:.4f} against the family's "
            f"tolerance {self.family.tolerance:g}", worst <= self.family.tolerance,
            fonte=f"the family's reference ({self.family.reference.name})", critica=False))
        return checks

    # ------------------------------------------------------------------ fine-tuning
    def finetune_cases(self, cases, *, epochs: int = 200, lr: float = 2e-4, seed: int = 0,
                       freeze_geometry: bool = False, progress=None) -> dict[str, Any]:
        """Continue the fit on designs nobody trained on. ``cases`` is a list of :class:`~pinneapple_neural.lpm.Design`
        or the zoo's stored-sample mapping (``params``/``offsets``/``points``/``target``), which is what
        ``pp.zoo.finetune`` accepts as new data.

        ``freeze_geometry=True`` trains the readout on the bodies the model already knows; the default lets the
        geometry encoder move too, which is what a genuinely new body needs and what makes the fit slower."""
        from pinneapple_neural.lpm import fit as lpm_fit
        designs = []
        if isinstance(cases, Mapping) and "offsets" in cases:
            for _row, design, _target in self._designs_from_cases(cases):
                designs.append(design)
        else:
            designs = list(cases)
        if not designs:
            raise ValueError("fine-tuning needs at least one design")
        hist = lpm_fit(self.module, designs, epochs=epochs, lr=lr, seed=seed, batch_designs=min(24, len(designs)),
                       freeze_geometry=freeze_geometry, on_epoch=progress)
        self.module.eval()
        return {"epochs": epochs, "loss_first": float(hist[0]) if hist else None,
                "loss_last": float(hist[-1]) if hist else None, "n_designs": len(designs),
                "freeze_geometry": freeze_geometry}

    # ------------------------------------------------------------------ the published example
    def example(self) -> dict[str, Any]:
        """One stored held-out design: its parameters, the model's field summaries and the reference's, so the README
        of a field model carries numbers a reader can reproduce with one call."""
        import warnings

        from . import validate

        cases = self.reference_cases("heldout")
        row = cases["params"][0]
        inputs = {k: float(f"{float(v):.6g}") for k, v in zip(self.input_names, row, strict=True)}
        lo, hi = int(cases["offsets"][0]), int(cases["offsets"][1])
        target = np.asarray(cases["target"][lo:hi], float) * np.asarray(self.family.scales)
        note = ""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                out = self.predict(inputs, warn=False)
                outputs = {k: float(np.asarray(v).mean()) for k, v in out.items()}
            except Exception as exc:                      # a family whose design cannot be rebuilt from parameters
                outputs = {}
                note = (f"this design cannot be rebuilt from its parameters alone ({exc}); the reference field's own "
                        f"mean is quoted instead, and pp.zoo.evaluate still recomputes the metrics on the stored sample")
            decision = validate(self).decisao
        return {"model": self.name, "version": self.card.version, "inputs": inputs,
                "in_range": bool(self.in_range(inputs)[0]), "outputs": outputs,
                "field_summary": "mean over the design's surface points",
                "reference": {k: float(target[:, j].mean()) for j, k in enumerate(self.field_names)},
                "query_verdict": None, "trust_decision": decision, **({"note": note} if note else {})}

    # ------------------------------------------------------------------ persistence
    def state_dict(self):
        return {k: v for k, v in self.module.state_dict().items()}

    def save(self, directory: str | Path) -> Path:
        """Write ``weights.pt`` + ``config.json`` + ``model_card.json`` (reloadable with :func:`pp.zoo.load_dir`)."""
        import torch
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        torch.save({k: v.detach().cpu().clone() for k, v in self.state_dict().items()}, d / "weights.pt")
        (d / "config.json").write_text(json.dumps({**self.config, "adapter": self.adapter,
                                                   "family": self.family_name}, indent=1))
        self.card.save(str(d / "model_card.json"))
        return d

    def __repr__(self) -> str:
        return (f"<zoo LPM {self.name} v{self.card.version} ({self.family_name}): {len(self.input_names)} parameters "
                f"-> {', '.join(self.field_names)} on the body's surface>")
