"""The surrogate factory: one object from a folder of simulations to a trained, verified model.

The pieces were already here — the dataset contract, the architecture table, the budgeted experiment, the gates — and
using them meant knowing the order and the arguments. This is the order and the arguments:

    import pinneapple as pp

    study = (pp.surrogates.SurrogateFactory("pump")
             .data("simulations/")                        # a folder with a dataset.json (or a .npz/.csv/.vtk corpus)
             .architectures("transolver", "geotransolver")  # one or several, compared under one budget
             .training(epochs=60, seeds=(0, 1), budget_seconds=120)
             .verification(tolerance=0.05, gates=("accuracy",)))
    result = study.run(out_dir="runs/pump")

    result.verdict            # APPROVED / FAILED / NOT ASSESSED
    result.report()           # the markdown report
    result.model("transolver").predict_case("case_07")

What it will not do is invent a stage it cannot run. ``.simulate(...)`` exists and records what it would need — a
geometry, a mesh, a solver, the parameters to vary — and asks ``plan()``; a run that reaches it without a working
solver raises with the blockers named, instead of training on an empty dataset. The data path is the one that runs
today, and it is the one most studies need: the simulations already exist.

Nothing here reimplements the pipeline: the reading is :mod:`.fieldbench.dataset`, the table is
:mod:`.fieldbench.library`, the run is :mod:`.fieldbench.experiment`, the gates are
:mod:`.fieldbench.verify`, and the prediction after the run is
:func:`.fieldbench.trainer.predict_field_model`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["FactoryError", "SurrogateFactory", "StudyResult", "FieldPredictor"]

#: the words a caller may use for a gate (the Portuguese ones are what the engine's own reports used first)
GATE_ALIASES = {"acuracia": "accuracy", "contorno": "boundary", "residuo": "residual", "conservacao": "conservation"}

#: every knob of :class:`ExperimentSettings`, with what it is for — an unknown keyword is an error, not a silent no-op
TRAINING_KNOBS = {
    "epochs": "epoch cap per model",
    "batch_size": "cases per gradient step",
    "lr": "learning rate",
    "patience": "epochs without improvement before the best weights are restored",
    "seeds": "the initialisations the row is repeated with",
    "budget_seconds": "wall-clock cap per model and seed",
    "scale": "'small' or 'paper' (the published width of each row)",
    "device": "'cpu', 'cuda', or None for whatever torch reports",
    "n_boot": "bootstrap resamples behind the interval",
    "standardize": "standardise the targets (and the design channels) from the training split",
    "max_nodes": "keep at most this many points per case",
}


class FactoryError(Exception):
    """A study that cannot be run as described, with the reason and — where there is one — the way out."""


@dataclass
class FieldPredictor:
    """A trained model you can call: an array of points in, the field in physical units out."""

    model: Any
    template: Any                       #: a FieldDataset, for the extra channels and the shapes it was trained on
    names: tuple[str, ...]              #: the output fields, in the model's channel order
    units: dict[str, str] = field(default_factory=dict)
    design: tuple[str, ...] = ()        #: the declared design parameters, in channel order
    shape_channel_names: tuple[str, ...] = ()   #: the DXF shape channels that follow them
    uses_parts: bool = True
    uses_extra: bool = True
    device: str = "cpu"

    # -- what a caller usually wants --------------------------------------------------------------------------
    def predict_case(self, case_id: str) -> np.ndarray:
        """The field of one case of the corpus the model was trained on, in physical units."""
        from .fieldbench.trainer import predict_field_model

        # `in dataset` would fall back to iteration over samples, not over ids, so the ids are asked for by name
        known = {s.id for s in getattr(self.template, "samples", [])}
        if str(case_id) not in known:
            raise FactoryError(f"unknown case {case_id!r}; the corpus has {len(known)} cases "
                               f"(e.g. {sorted(known)[:3]})")
        out = predict_field_model(self.model, self.template, [str(case_id)], device=self.device,
                                  uses_parts=self.uses_parts, uses_extra=self.uses_extra)
        return np.asarray(out[0])

    def predict_points(self, points: Any, *, extra: Any | None = None,
                       case: str | None = None) -> np.ndarray:
        """The field on the points you bring.

        ``extra`` is the per-point design (and shape) channels, ``(n_points, n_channels)`` or one row to broadcast; the
        channel order is ``design + shape_channel_names``. When it is omitted the channels of ``case`` (a case of the
        corpus, whose design vector applies to any point set) are used."""
        from .fieldbench.protocol import FieldDataset, FieldSample
        from .fieldbench.trainer import predict_field_model

        pts = np.asarray(points, dtype=np.float32)
        if pts.ndim != 2 or pts.shape[1] not in (2, 3):
            raise FactoryError(f"points must be (n, 2) or (n, 3), got {pts.shape}")
        if pts.shape[1] == 2:
            pts = np.concatenate([pts, np.zeros((len(pts), 1), np.float32)], axis=1)
        n_channels = len(self.design) + len(self.shape_channel_names)
        channels = None if extra is None else np.asarray(extra, dtype=np.float32)
        if channels is not None:
            if channels.ndim == 1:
                channels = channels[None, :]
            if channels.shape[1] != n_channels:
                raise FactoryError(f"extra has {channels.shape[1]} channel(s), the model reads {n_channels} "
                                   f"({', '.join(self.design + self.shape_channel_names)})")
            if channels.shape[0] == 1:
                channels = np.repeat(channels, len(pts), axis=0)
        elif case is not None:
            source = np.asarray(self.template[str(case)].extra, dtype=np.float32)
            channels = np.repeat(np.asarray(source, dtype=np.float32).reshape(-1, n_channels)[:1], len(pts), axis=0)
        elif n_channels:
            raise FactoryError("this model reads design channels: pass extra=..., or case=... to reuse a case's")
        sample = FieldSample(id="query", points=pts, values=np.zeros((len(pts), len(self.names)), np.float32),
                             extra=channels)
        dataset = FieldDataset(name="query", samples=[sample],
                               splits={"train": ["query"], "val": ["query"], "test": ["query"]})
        out = predict_field_model(self.model, dataset, ["query"], device=self.device,
                                  uses_parts=self.uses_parts, uses_extra=self.uses_extra)
        return np.asarray(out[0])

    def predict_geometry(self, dxf: Any, design: dict[str, Any], points: Any) -> np.ndarray:
        """The field on ``points`` for a geometry the model never saw, described by its DXF outline.

        The shape channels are read from the outline exactly as they were for the training corpus, so a new drawing is
        a new row of channels and not a new file format. ``design`` holds the declared parameters by name."""
        from .fieldbench.geometry import DESCRIPTOR_NAMES, read_outline, shape_descriptor

        if not self.shape_channel_names:
            raise FactoryError("this corpus carried no DXF outlines, so there is nothing to read from one")
        missing = [p for p in self.design if p not in design]
        if missing:
            raise FactoryError(f"design is missing {missing}; this model reads {list(self.design)}")
        descriptor = shape_descriptor(read_outline(dxf))
        channels = [float(design[name]) for name in self.design]
        channels += [float(descriptor[name]) for name in DESCRIPTOR_NAMES]
        return self.predict_points(points, extra=np.asarray(channels, dtype=np.float32)[None, :])


@dataclass
class StudyResult:
    """The outcome of :meth:`SurrogateFactory.run`: the table, the gates and the model."""

    name: str
    manifest: dict[str, Any]
    settings: dict[str, Any]
    rows: list[dict[str, Any]]
    trials: list[dict[str, Any]]
    table: str
    paths: dict[str, str]
    seconds: float
    verification: dict[str, Any]
    physics: dict[str, Any]
    architectures: list[str]
    dataset: Any = None                       #: the FieldDataset the run used (not serialised)
    models: dict[str, Any] = field(default_factory=dict)
    spec: Any = None                          #: the OpenDatasetSpec, for the prediction afterwards

    # -- the short answers ------------------------------------------------------------------------------------
    @property
    def verdict(self) -> str:
        """``APPROVED`` / ``FAILED`` / ``NOT ASSESSED`` — the gates' verdict, never a boolean of the score."""
        return str(self.verification.get("verdict", "NOT ASSESSED"))

    @property
    def best(self) -> dict[str, Any] | None:
        return next((row for row in self.rows if row.get("rel_l2_mean") is not None), None)

    def summary(self) -> list[dict[str, Any]]:
        """One row per architecture, in the leaderboard's order, with the numbers a table would show."""
        return [{key: row.get(key) for key in ("architecture", "source", "family", "rel_l2_mean", "rel_l2_std",
                                               "r2_mean", "pred_spread", "stalled", "params_m", "train_seconds",
                                               "seeds_completed", "seeds_attempted", "failed")}
                for row in self.rows]

    def dataframe(self) -> Any:
        """``summary()`` as a pandas frame — imported here so the rest of the library does not depend on pandas."""
        import pandas as pd

        return pd.DataFrame(self.summary())

    # -- the model --------------------------------------------------------------------------------------------
    def model(self, name: str | None = None) -> FieldPredictor:
        """The trained model of ``name`` (default: the row that came first), ready to predict."""
        wanted = str(name) if name else (self.best or {}).get("architecture")
        if not wanted:
            raise FactoryError("this run kept no model: no architecture finished training")
        keys = [k for k in self.models if k.split("__")[0] == wanted]
        if not keys:
            raise FactoryError(f"no model kept for {wanted!r}; the run has {sorted(k.split('__')[0] for k in self.models)}"
                               " — run again with keep_models=True")
        spec = self.spec
        trial = next((t for t in self.trials if t["architecture"] == wanted and t.get("status") == "ok"), {})
        return FieldPredictor(
            model=self.models[keys[0]], template=self.dataset, names=tuple(self.manifest.get("fields") or ()),
            units=dict(self.manifest.get("units") or {}), design=tuple(spec.design if spec else ()),
            shape_channel_names=tuple(f"dxf_{n}" for n in self._descriptor_names()) if spec and spec.geometry else (),
            uses_parts=bool(trial.get("uses_parts", True)), uses_extra=bool(trial.get("uses_extra", True)))

    @staticmethod
    def _descriptor_names() -> list[str]:
        from .fieldbench.geometry import DESCRIPTOR_NAMES

        return list(DESCRIPTOR_NAMES)

    # -- the report -------------------------------------------------------------------------------------------
    def report(self) -> str:
        """The markdown report: what was asked, the table, the geometry the model never saw, the gates, the verdict."""
        split = self.manifest.get("splits") or {}
        lines = [f"# Surrogate study — {self.name}", ""]
        if self.manifest.get("description"):
            lines += [str(self.manifest["description"]), ""]
        lines += [
            "## What was asked", "",
            f"- **data**: `{self.manifest.get('name', '?')}` — {self.manifest.get('n_cases', '?')} cases "
            f"({self.manifest.get('n_scored_cases', '?')} in train/val/test), "
            f"{len(self.manifest.get('geometry_ids') or [])} geometries, split {split}",
            f"- **outputs**: {', '.join(self.manifest.get('fields') or {})} "
            f"({', '.join(f'{k}={v}' for k, v in (self.manifest.get('units') or {}).items())})",
            f"- **design channels**: {', '.join(self.manifest.get('design_channels') or []) or 'none'}",
            f"- **architectures**: {', '.join(self.architectures)}",
            f"- **budget**: {self.settings.get('epochs')} epochs at most, batch {self.settings.get('batch_size')}, "
            f"lr {self.settings.get('lr')}, "
            + (f"{self.settings.get('budget_seconds')} s of wall clock per model and seed"
               if self.settings.get("budget_seconds") else "no wall-clock cap")
            + f", seeds {self.settings.get('seeds')}",
            f"- **verification**: gates {', '.join(self.verification.get('gates_requested') or ['accuracy'])} at "
            f"{100 * float(self.verification.get('tolerance', 0.0)):.1f} % tolerance",
            f"- **data fingerprint**: `{self.manifest.get('fingerprint')}`",
        ]
        if self.physics:
            lines.append(f"- **physics declared**: {self.physics.get('summary', '')}")
        lines += ["", "## The leaderboard", "", self.table, ""]

        best = self.best
        if best:
            lines += ["## The geometries the model never saw", "",
                      f"`{best['architecture']}`, error per test case (relative L2):", ""]
            per_case = self._per_case(best)
            for case_id, error in per_case:
                lines.append(f"- `{case_id}`: {100 * error:.1f} %")
            lines.append("")

        lines += ["## The gates", "", f"**Verdict: {self.verdict}**", ""]
        if self.verification.get("reason"):
            lines.append(f"_Not assessed_: {self.verification['reason']}")
            lines.append("")
        else:
            lines += ["| field | gate | result | value | tolerance | what it measures |", "|---|---|---|---|---|---|"]
            for gate in self.verification.get("gates") or []:
                state = "passed" if gate["passed"] else ("FAILED" if gate["passed"] is False else "not run")
                value = "—" if gate.get("value") is None else f"{gate['value']:.4g}"
                tolerance = "—" if gate.get("tolerance") is None else f"{gate['tolerance']:.4g}"
                lines.append(f"| {gate['field']} | {gate['gate']} | **{state}** | {value} | {tolerance} | "
                             f"{gate.get('detail', '')} |")
            lines.append("")

        stalled = [row for row in self.rows if row.get("stalled")]
        if stalled:
            lines += ["## Warnings", "",
                      "A prediction that barely moves is a constant: the model learned the mean of the training data, "
                      "and its relative L2 is a statement about the data, not a capability.", ""]
            for row in stalled:
                lines.append(f"- **{row['architecture']}**: spread {row.get('pred_spread', float('nan')):.3g}, "
                             f"Rel L2 {row.get('rel_l2_mean')}")
            lines.append("")
        if len(self.settings.get("seeds") or []) < 2:
            lines += ["One seed only: that is a number, not a ranking. Repeat with more seeds before choosing an "
                      "architecture on it.", ""]
        artifacts = ", ".join(f"`{Path(p).name}`" for p in sorted(self.paths.values())) or "none"
        lines += ["## What stays on disk", "", f"{artifacts} — written next to the run, in "
                  f"`{Path(next(iter(self.paths.values()))).parent if self.paths else '?'}`.", "",
                  "The gates were asked on the prediction this run saved, one field at a time. A gate that cannot be "
                  "asked is reported as *not run*; the verdict is approved only when every requested gate passed.", ""]
        return "\n".join(lines)

    def _per_case(self, best: dict[str, Any]) -> list[tuple[str, float]]:
        trials = [t for t in self.trials if t["architecture"] == best["architecture"] and t.get("status") == "ok"]
        cases = list(getattr(self.dataset, "splits", {}).get("test", []))
        out = []
        for i, case_id in enumerate(cases):
            errors = [t["per_geometry"][i] for t in trials if t.get("per_geometry")]
            if errors:
                out.append((str(case_id), float(np.mean(errors))))
        return out

    def write(self, folder: str | Path) -> dict[str, str]:
        """Write ``report.md`` and ``study.json`` (settings, manifest, gates — everything but the model)."""
        import json

        target = Path(folder)
        target.mkdir(parents=True, exist_ok=True)
        report = target / "report.md"
        report.write_text(self.report(), encoding="utf-8")
        payload = {"name": self.name, "manifest": self.manifest, "settings": self.settings,
                   "architectures": self.architectures, "rows": self.summary(), "verification": self.verification,
                   "physics": self.physics, "paths": self.paths, "seconds": self.seconds}
        study = target / "study.json"
        study.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        return {"report": str(report), "study": str(study)}


class SurrogateFactory:
    """A study described stage by stage, then run once. See the module docstring for the shape of it."""

    def __init__(self, name: str = "surrogate") -> None:
        self.name = str(name or "surrogate")
        self._data: Path | None = None
        self._spec: Any = None
        self._simulation: dict[str, Any] | None = None
        self._architectures: list[str] = []
        self._training: dict[str, Any] = {}
        self._verification: dict[str, Any] = {"tolerance": 0.05, "gates": ("accuracy",)}
        self._physics: dict[str, Any] = {}

    # -- description ------------------------------------------------------------------------------------------
    def data(self, path: str | Path) -> SurrogateFactory:
        """The dataset: a folder (or a ``dataset.json``) already on this machine. Read and checked here, so a broken
        description fails before anything trains."""
        from .fieldbench import OpenDatasetError, OpenDatasetSpec

        if self._simulation is not None:
            raise FactoryError("this study already asks for a simulation; give the data or the simulation, not both")
        candidate = Path(path).expanduser()
        try:
            spec = OpenDatasetSpec.load(candidate)
        except OpenDatasetError as exc:
            raise FactoryError(f"{candidate}: {exc}") from None
        self._spec, self._data = spec, candidate
        return self

    def simulate(self, *, geometry: str | Path | None = None, mesh: str | Path | None = None,
                 solver: str = "openfoam", parameters: dict[str, Any] | None = None,
                 cases: int | None = None) -> SurrogateFactory:
        """Ask for the simulations to be run first: a geometry, a mesh (generated when absent), a solver, the
        parameters to vary. Recorded as a stage — :meth:`plan` says what it would do and what is missing, and a run
        that reaches a stage this build cannot execute raises with the blockers named."""
        if self._data is not None:
            raise FactoryError("this study already has data; a simulation stage would be a second source")
        if geometry is None:
            raise FactoryError("a simulation needs a geometry: give the CAD or the drawing to start from")
        self._simulation = {"geometry": str(geometry), "mesh": None if mesh is None else str(mesh),
                            "solver": str(solver), "parameters": dict(parameters or {}), "cases": cases}
        return self

    def architectures(self, *names: str) -> SurrogateFactory:
        """One or more rows of the architecture table, trained under the same budget and compared.

        Accepts ``("transolver", "geotransolver")`` or a single sequence. An unknown name fails here, with the names
        that exist and the rows that are on the table but blocked by policy, instead of training nothing."""
        flat: list[str] = []
        for name in names:
            if isinstance(name, (list, tuple)):
                flat.extend(str(n) for n in name)
            else:
                flat.append(str(name))
        clean = [n.strip() for n in flat if str(n).strip()]
        if not clean:
            raise FactoryError("choose at least one architecture (see `pp.surrogates.catalog()`)")
        if len(set(clean)) != len(clean):
            raise FactoryError(f"architectures must be distinct, got {clean}")
        from .fieldbench.library import resolve

        try:
            resolve(clean)                     # validates the names and the policy without building a model
        except KeyError as exc:
            raise FactoryError(str(exc).strip()) from None
        except ValueError as exc:
            raise FactoryError(str(exc)) from None
        self._architectures = clean
        return self

    def training(self, **kwargs: Any) -> SurrogateFactory:
        """The training budget: ``epochs``, ``budget_seconds``, ``seeds``, ``lr``, ``patience``, ``max_nodes``… —
        every knob of the experiment, and nothing else (an unknown keyword is an error)."""
        unknown = sorted(set(kwargs) - set(TRAINING_KNOBS))
        if unknown:
            raise FactoryError(f"unknown training option(s) {unknown}; the ones that exist are "
                               f"{', '.join(sorted(TRAINING_KNOBS))}")
        if "seeds" in kwargs and isinstance(kwargs["seeds"], int):
            kwargs["seeds"] = (kwargs["seeds"],)
        self._training.update(kwargs)
        return self

    def physics(self, *, pde: str | None = None, bcs: dict[str, Any] | None = None,
                notes: str = "") -> SurrogateFactory:
        """Declare the physical standards — the PDE and its boundary conditions — for the studies that need them.

        On this path (a corpus of simulations) the fields are learned from data; declaring the physics does not add a
        residual term to the loss, and the factory does not pretend otherwise. What it does is (a) record the standards
        with the run, so the report says which physics the result is claimed for, and (b) make the ``residual`` gate
        askable in the verification, when the gates include it."""
        if pde is None and not bcs:
            raise FactoryError("declare at least the PDE (pde=...) or its boundary conditions (bcs=...)")
        self._physics = {"pde": pde, "bcs": dict(bcs or {}), "notes": str(notes),
                         "summary": f"{pde or 'PDE not named'}"
                                    + (f" with {len(bcs)} boundary condition(s)" if bcs else "")}
        return self

    def verification(self, *, tolerance: float = 0.05, gates: tuple[str, ...] | list[str] | str = ("accuracy",),
                     ) -> SurrogateFactory:
        """The gates and their tolerance. ``accuracy``, ``boundary``, ``residual``, ``conservation`` — the Portuguese
        names the older reports used still work."""
        from .fieldbench.verify import gate_ids

        resolved = gate_ids(gates)
        if not (0 < float(tolerance) <= 1):
            raise FactoryError(f"tolerance is a fraction of the field, so 0 < tolerance ≤ 1; got {tolerance}")
        if "residual" in resolved and not self._physics:
            raise FactoryError("the residual gate needs the physics declared: call .physics(pde=..., bcs=...) first, "
                               "or drop 'residual' from the gates (a residual that cannot be asked is not a pass)")
        self._verification = {"tolerance": float(tolerance), "gates": resolved}
        return self

    # -- reading it before running -----------------------------------------------------------------------------
    def plan(self) -> dict[str, Any]:
        """What this study would do, in order, with the blockers — the dry run behind ``.run()``."""
        stages: list[dict[str, Any]] = []
        blockers: list[str] = []
        if self._data is not None:
            manifest = self._spec.manifest()
            stages.append({"stage": "data", "status": "ready",
                           "detail": f"{manifest['name']}: {manifest['n_cases']} cases, {len(manifest['geometry_ids'])} "
                                     f"geometries, split {manifest['splits']}"})
        elif self._simulation is not None:
            stages.append({"stage": "simulate", "status": "not implemented on this path",
                           "detail": self._simulation})
            blockers.append("running the simulations needs a solver wired to this factory: the config-driven "
                            "pipeline (pp.pipeline / pinneapple_pipeline.SurrogatePipeline) owns the "
                            "geometry → mesh → solver stage today; run it for the cases, then give the folder to "
                            ".data()")
        else:
            stages.append({"stage": "data", "status": "missing", "detail": "call .data(path) or .simulate(...)"})
            blockers.append("no data: a study without a corpus has nothing to train on")
        stages.append({"stage": "architectures", "status": "ready" if self._architectures else "missing",
                       "detail": self._architectures or "call .architectures(...) — the table is "
                                                         "pp.surrogates.catalog()"})
        if not self._architectures:
            blockers.append("no architecture chosen")
        stages.append({"stage": "training", "status": "ready", "detail": self._training or "defaults"})
        stages.append({"stage": "verification", "status": "ready", "detail": self._verification})
        if self._physics:
            stages.append({"stage": "physics", "status": "declared", "detail": self._physics["summary"]})
        return {"name": self.name, "stages": stages, "blockers": blockers,
                "ready": not blockers}

    # -- running it --------------------------------------------------------------------------------------------
    def run(self, *, out_dir: str | Path | None = None, save_predictions: bool = True,
            keep_models: bool = True) -> StudyResult:
        """Train every architecture, ask the gates on the saved prediction, and give back the record and the model."""
        plan = self.plan()
        if not plan["ready"]:
            raise FactoryError("this study cannot run yet:\n  " + "\n  ".join(plan["blockers"]))
        from .fieldbench import ExperimentSettings, run_experiment
        from .fieldbench.protocol import subsample_nodes
        from .fieldbench.verify import verify_saved_run

        settings = ExperimentSettings(**self._training) if self._training else ExperimentSettings()
        settings.validate()
        dataset = self._spec.build()
        if settings.max_nodes:
            dataset = subsample_nodes(dataset, int(settings.max_nodes))
        target = Path(out_dir) if out_dir is not None else Path.cwd() / f"{self.name}-run"
        result = run_experiment(self._spec, architectures=self._architectures, settings=settings, out_dir=target,
                                save_predictions=save_predictions, keep_models=keep_models)
        verification = verify_saved_run(self._spec, dataset, result, tolerance=self._verification["tolerance"],
                                        gates=self._verification["gates"])
        verification["gates_requested"] = list(self._verification["gates"])
        return StudyResult(
            name=self.name, manifest=result["dataset"], settings=result["settings"], rows=result["rows"],
            trials=result["trials"], table=result["table"], paths=result["paths"], seconds=result["seconds"],
            verification=verification, physics=dict(self._physics), architectures=list(self._architectures),
            dataset=dataset, models=result.get("models") or {}, spec=self._spec)


def catalog() -> list[dict[str, Any]]:
    """The architecture table: every row, its source (``pinneapple`` / ``physicsnemo``) and whether it runs here."""
    from .fieldbench import catalog_architectures

    return catalog_architectures()


def factories() -> dict[str, Any]:
    """What this module offers, for ``pp.surrogates`` to be discoverable in one call."""
    return {"SurrogateFactory": SurrogateFactory, "StudyResult": StudyResult, "FieldPredictor": FieldPredictor,
            "FactoryError": FactoryError, "catalog": catalog}
