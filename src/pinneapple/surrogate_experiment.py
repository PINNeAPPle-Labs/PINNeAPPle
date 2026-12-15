"""One-call orchestration over the existing case workflow."""

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class ExperimentResult:
    models: dict = field(default_factory=dict)
    records: list = field(default_factory=list)
    fields: dict = field(default_factory=dict)

    def report(self):
        return list(self.records)

    def show(self):
        import matplotlib.pyplot as plt

        successful = [r for r in self.records if r["status"] == "COMPLETED"]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        names = [r["architecture"] for r in successful]
        axes[0].bar(names, [r["rmse"] for r in successful])
        axes[0].set_ylabel("RMSE (physical units)")
        axes[1].bar(names, [r["seconds"] for r in successful])
        axes[1].set_ylabel("Wall time (s)")
        for ax in axes:
            ax.tick_params(axis="x", rotation=30)
        fig.tight_layout()
        return fig

    def show_fields(self, architecture):
        import matplotlib.pyplot as plt

        ref, pred = self.fields[architecture]
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        lo, hi = min(ref.min(), pred.min()), max(ref.max(), pred.max())
        for ax, values, title in zip(
            axes,
            (ref, pred, abs(pred - ref)),
            ("Reference", "Prediction", "Absolute error"),
            strict=True,
        ):
            limits = {} if title == "Absolute error" else dict(vmin=lo, vmax=hi)
            im = ax.imshow(values.T, origin="lower", **limits)
            ax.set_title(title)
            fig.colorbar(im, ax=ax)
        fig.suptitle(architecture.upper())
        fig.tight_layout()
        return fig

    def export_video(self, destination, **kwargs):
        from .surrogate_video import export_video

        return export_video(self, destination, **kwargs)

    def save_models(self, destination):
        path = Path(destination)
        path.mkdir(parents=True, exist_ok=True)
        statuses = {}
        for name, model in self.models.items():
            try:
                model.save(path / name)
                statuses[name] = {"status": "SAVED"}
            except Exception as exc:
                statuses[name] = {"status": "FAILED", "error": str(exc)}
        (path / "persistence.json").write_text(json.dumps(statuses, indent=2))
        return statuses

    def save(self, destination):
        path = Path(destination)
        path.mkdir(parents=True, exist_ok=True)
        self.show().savefig(path / "benchmark.png", dpi=180)
        for name in self.fields:
            self.show_fields(name).savefig(path / f"{name}_fields.png", dpi=180)
        (path / "report.json").write_text(json.dumps(self.records, indent=2, allow_nan=False))
        return path


def run(
    data,
    *,
    workflows,
    models=("mlp", "fno", "unet", "gnn", "deeponet"),
    budget=120,
    seed=0,
    reference=None,
    verification_builder=None,
    reference_grid=False,
    physical_checks=None,
):
    """Train candidates on identical held-out case IDs, with explicit representations.

    reference(row) returns the independent physical reference in prediction shape.
    Without verification_builder no physical approval is claimed.
    """
    from .surrogate import fit

    if isinstance(models, str) or not models or len(set(models)) != len(models):
        raise ValueError("Provide distinct architecture names")
    if not np.isfinite(budget) or budget <= 0:
        raise ValueError("Positive finite budget required")
    result = ExperimentResult()
    expected = None
    for name in models:
        start = time.monotonic()
        try:
            dataset = data[name] if isinstance(data, dict) else data
            workflow = workflows[name]
            model = fit(
                dataset, architecture=name, workflow=workflow, seed=seed, budget_seconds=budget
            )
            partitions = {
                k: {r["case_id"] for r in rows} for k, rows in model.dataset.partitions.items()
            }
            if expected is not None and partitions != expected:
                raise ValueError("Candidate partitions differ")
            expected = partitions
            errors = []
            example = None
            checks = []
            for row in model.dataset.partitions["test"]:
                pred = np.asarray(model.predict(row), dtype=float)
                if reference is None:
                    raise ValueError("Explicit physical reference callback required")
                ref = np.asarray(reference(row), dtype=float)
                if reference_grid and pred.size == ref.size:
                    if example is None and ref.ndim == 2:
                        example = (ref.copy(), pred.reshape(ref.shape).copy())
                    ref = ref.reshape(pred.shape)
                if (
                    pred.shape != ref.shape
                    or not np.isfinite(pred).all()
                    or not np.isfinite(ref).all()
                ):
                    raise ValueError("Invalid prediction/reference contract")
                if physical_checks is not None:
                    checks.append(physical_checks(row, pred, ref))
                errors.append(np.mean((pred - ref) ** 2))
            rmse = float(np.sqrt(np.mean(errors)))
            if not np.isfinite(rmse):
                raise ValueError("Nonfinite RMSE")
            if verification_builder is not None:
                model.verify(builder=verification_builder)
            result.models[name] = model
            if example is not None:
                result.fields[name] = example
            result.records.append(
                dict(
                    architecture=name,
                    status="COMPLETED",
                    rmse=rmse,
                    seconds=time.monotonic() - start,
                    verification=model.verification_status,
                    physical_checks=checks,
                    physical_status=(
                        "REJECTED"
                        if any(c["status"] == "REJECTED" for c in checks)
                        else "CHECKS_PASSED"
                        if checks and all(c["status"] == "CHECKS_PASSED" for c in checks)
                        else "NOT_EVALUATED"
                    ),
                )
            )
        except Exception as exc:
            result.records.append(
                dict(
                    architecture=name,
                    status="FAILED",
                    error=f"{type(exc).__name__}: {exc}",
                    seconds=time.monotonic() - start,
                )
            )
    return result
