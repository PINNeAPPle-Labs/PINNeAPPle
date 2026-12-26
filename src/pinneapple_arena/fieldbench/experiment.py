"""An experiment: several architectures, the same data, the same budget, several seeds, one report.

This is the piece the benchmark itself does not own. ``protocol.run_benchmark`` trains and scores one table for one
seed; a study someone can defend needs three things it does not do — **repeats** (a single seed ranks noise as often
as architecture), a **wall-clock budget** (an equal-epoch table compares architectures of different cost, not
architectures), and a **record on disk** (what was read, what was trained, what came out, so the number survives the
session).

    from pinneapple_arena.fieldbench import OpenDatasetSpec, run_experiment, ExperimentSettings
    spec = OpenDatasetSpec.load("bench/pump/dataset.json")               # doctest: +SKIP
    result = run_experiment(spec, architectures=["geotransolver", "transolver", "pointnet"],
                            settings=ExperimentSettings(seeds=(0, 1, 2), epochs=60, budget_seconds=900),
                            out_dir="runs/pump")                          # doctest: +SKIP
    print(result["table"])                                                # doctest: +SKIP

What lands in ``out_dir``: ``config.json`` (the settings and the dataset's manifest — the fingerprint, the split sizes
and the units), ``metrics.json`` (every trial, seed by seed), ``leaderboard.md`` (the aggregated table) and
``report.md`` (the table plus what each row is, so the file stands on its own). A row that cannot be built — an
optional dependency missing, a width that does not fit — is recorded as ``unavailable`` with the reason and does not
take the rest of the table down with it.
"""
from __future__ import annotations

import json
import math
import os
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["ExperimentSettings", "run_experiment", "aggregate"]


@dataclass(frozen=True)
class ExperimentSettings:
    """Everything a run is allowed to depend on besides the data, written down before it starts."""

    epochs: int = 60
    batch_size: int = 1
    lr: float = 1e-3
    patience: int = 15
    seeds: tuple[int, ...] = (0, 1, 2)
    budget_seconds: float | None = None
    scale: str = "small"
    device: str | None = None
    n_boot: int = 2000
    standardize: bool = True
    max_nodes: int | None = None

    def validate(self) -> None:
        if self.epochs < 1:
            raise ValueError("epochs must be at least 1")
        if self.batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        if not (self.lr > 0 and math.isfinite(self.lr)):
            raise ValueError("lr must be finite and positive")
        if not self.seeds or len(set(self.seeds)) != len(self.seeds) or any(int(s) < 0 for s in self.seeds):
            raise ValueError("seeds must be distinct non-negative integers, and not empty")
        if self.budget_seconds is not None and not (math.isfinite(self.budget_seconds) and self.budget_seconds > 0):
            raise ValueError("budget_seconds must be a finite positive number, or None")
        if self.scale not in ("small", "paper"):
            raise ValueError("scale must be 'small' or 'paper'")

    def as_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["seeds"] = list(self.seeds)
        return out


STALL_SPREAD = 0.05


def _prediction_spread(predictions: Sequence[Any], truths: Sequence[Any]) -> float:
    """How much the prediction moves, next to how much the truth moves: the median over cases and channels of
    ``std(predicted) / std(reference)``.

    ``1`` is a prediction that varies as much as the field; a value near ``0`` is a model that predicts a constant —
    the mean — whatever its error is. This is a diagnosis, not a score: a wrong prediction that varies as much as the
    truth also scores near ``1``, and a field that is nearly flat per case is a bad place to measure it. It exists
    because a model that stalls on the mean reports a *small* relative L2 on easy cases and a large one on hard cases,
    and neither number says, on its own, that the model learned nothing."""
    ratios: list[float] = []
    for predicted, truth in zip(predictions, truths, strict=True):
        p = np.asarray(predicted, dtype=np.float64)
        t = np.asarray(truth, dtype=np.float64)
        if p.ndim == 1:
            p, t = p[:, None], t[:, None]
        if p.shape != t.shape:
            continue
        with np.errstate(invalid="ignore", divide="ignore"):
            usable = t.std(axis=0) > 0
            ratios += list(p.std(axis=0)[usable] / t.std(axis=0)[usable])
    finite = [r for r in ratios if math.isfinite(r)]
    return float(np.median(finite)) if finite else float("nan")


def _dataset_of(source: Any) -> tuple[Any, dict[str, Any]]:
    """Accept a ``FieldDataset`` or an ``OpenDatasetSpec`` (which is read) and return the dataset and its record."""
    from .dataset import OpenDatasetSpec
    from .protocol import FieldDataset

    if isinstance(source, OpenDatasetSpec):
        manifest = source.manifest()
        return source.build(), manifest
    if isinstance(source, FieldDataset):
        manifest = {"name": source.name, "n_cases": len(source),
                    "splits": {k: len(v) for k, v in source.splits.items()}, "fingerprint": None}
        return source, manifest
    raise TypeError("run_experiment takes a FieldDataset or an OpenDatasetSpec")


def aggregate(trials: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """One row per architecture: the mean and the spread of the per-geometry Rel L2 across seeds.

    A row with a failed trial is not aggregated away: it keeps ``failed`` and the error, and sorts after every row
    whose trials all completed. The mean is over the seeds, the spread is the standard deviation of those means — the
    quantity that says whether the ranking survives a different initialisation."""
    by_name: dict[str, list[dict[str, Any]]] = {}
    for trial in trials:
        by_name.setdefault(str(trial["architecture"]), []).append(trial)
    rows = []
    for name, runs in by_name.items():
        ok = [r for r in runs if r.get("status") == "ok"]
        rel = [float(r["rel_l2"]) for r in ok]
        r2 = [float(r["r2"]) for r in ok]
        spreads = [float(r["pred_spread"]) for r in ok if r.get("pred_spread") is not None
                   and math.isfinite(float(r["pred_spread"]))]
        rows.append({
            "architecture": name,
            "source": ok[0].get("source", "") if ok else runs[0].get("source", ""),
            "family": ok[0].get("family", "") if ok else runs[0].get("family", ""),
            "seeds_completed": len(ok),
            "seeds_attempted": len(runs),
            "rel_l2_mean": float(np.mean(rel)) if rel else None,
            "rel_l2_std": float(np.std(rel)) if len(rel) > 1 else 0.0 if rel else None,
            "r2_mean": float(np.mean(r2)) if r2 else None,
            "pred_spread": float(np.min(spreads)) if spreads else None,
            "stalled": any(r.get("stalled") for r in ok),
            "params_m": ok[0].get("params_m") if ok else None,
            "train_seconds": float(np.mean([r.get("train_seconds") or 0.0 for r in ok])) if ok else None,
            "latency_ms": _mean(ok, "latency_ms"),
            "bytes_parameters": _mean(ok, "bytes_parameters"),
            "bytes_training": _mean(ok, "bytes_training"),
            "rss_delta_bytes": _mean(ok, "rss_delta_bytes"),
            "budget_hit": any(r.get("budget_hit") for r in ok),
            "failed": len(runs) - len(ok),
            "errors": [r.get("error") for r in runs if r.get("status") != "ok"],
        })
    rows.sort(key=lambda r: (r["rel_l2_mean"] is None, r["failed"] > 0,
                             r["rel_l2_mean"] if r["rel_l2_mean"] is not None else math.inf))
    return rows


def _mean(rows: Sequence[dict[str, Any]], key: str) -> float | None:
    """The mean of a numeric field over the completed trials, or ``None`` when none of them recorded it."""
    values = [float(row[key]) for row in rows if row.get(key) is not None]
    return float(np.mean(values)) if values else None


def _table(rows: Sequence[dict[str, Any]], *, digits: int = 4) -> str:
    """The aggregated leaderboard as markdown."""

    def fmt(v: Any, suffix: str = "") -> str:
        if v is None:
            return "—"
        if isinstance(v, float):
            return f"{v:.{digits}g}{suffix}"
        return f"{v}{suffix}"

    lines = ["| rank | architecture | source | family | Rel L2 (mean ± std over seeds) | R² | spread "
             "| params (M) | train (s) | latency (ms) | memory (MB) | seeds |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for i, row in enumerate(rows, 1):
        rel = "—" if row["rel_l2_mean"] is None else f"{row['rel_l2_mean']:.{digits}g} ± {row['rel_l2_std']:.2g}"
        seeds = f"{row['seeds_completed']}/{row['seeds_attempted']}"
        spread = fmt(row.get("pred_spread"), "") if row.get("pred_spread") is not None else "—"
        if row.get("stalled"):
            spread = f"{spread} ⚠"
        memory = row.get("bytes_training")
        memory_mb = "—" if memory is None else f"{memory / 1e6:.{digits}g}"
        lines.append(f"| {i} | {row['architecture']} | {row['source']} | {row['family']} | {rel} "
                     f"| {fmt(row['r2_mean'])} | {spread} | {fmt(row['params_m'])} | {fmt(row['train_seconds'])} "
                     f"| {fmt(row.get('latency_ms'))} | {memory_mb} | {seeds} |")
    stalled = [r for r in rows if r.get("stalled")]
    if stalled:
        lines += ["", f"⚠ **Spread**: the predicted field moves this fraction as much as the reference (median over "
                      "cases and channels). Below "
                      f"{STALL_SPREAD:g} the model is predicting a constant — the mean — whatever the Rel L2 says:", ""]
        for row in stalled:
            lines.append(f"- **{row['architecture']}**: spread {row['pred_spread']:.3g} against a Rel L2 of "
                         f"{row['rel_l2_mean']:.3g}. That number is a statement about the data, not a model that can "
                         "be used: longer training, a different scale, or a target this architecture can represent.")
    failed = [r for r in rows if r["failed"]]
    if failed:
        lines += ["", "Rows with a failed seed (not ranked):", ""]
        for row in failed:
            reason = (row["errors"] or ["unknown"])[0]
            lines.append(f"- **{row['architecture']}**: {row['failed']} of {row['seeds_attempted']} seed(s) failed — "
                         f"{reason}")
    return "\n".join(lines)


def run_experiment(source: Any, *, architectures: Sequence[str] | None = None,
                   settings: ExperimentSettings | None = None, out_dir: str | os.PathLike[str] | None = None,
                   save_predictions: bool = False, keep_models: bool = False) -> dict[str, Any]:
    """Train every requested architecture on the same data under the same budget, for every seed, and file it.

    Returns ``{"rows", "trials", "table", "dataset", "settings", "paths", "models"}`` — the aggregate, the raw trials,
    the markdown table, the dataset's manifest, the settings, where the artifacts were written (empty when ``out_dir``
    is None) and, with ``keep_models``, the trained module of every trial under ``"{architecture}__{seed}"`` (empty
    otherwise: a model is not JSON, so the filed artifacts never carry one).

    In the dataset's manifest, ``n_cases`` is every case the dataset holds and ``n_scored_cases`` is the number of
    distinct cases in the ``train``, ``val`` and ``test`` splits, the three this run uses. A case in no split, or only
    in another one (such as ``physics_corpus.build_family``'s ``test_extrapolation``), is not counted."""
    from .library import resolve
    from .protocol import run_benchmark

    settings = settings or ExperimentSettings()
    settings.validate()
    dataset, manifest = _dataset_of(source)
    used = {i for k in ("train", "val", "test") for i in dataset.splits.get(k, ())}
    manifest = {**manifest, "n_scored_cases": len(used)}
    if settings.max_nodes:
        from .protocol import subsample_nodes
        dataset = subsample_nodes(dataset, int(settings.max_nodes))
    out = Path(out_dir) if out_dir is not None else None
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)

    extra_dim = int(np.asarray(dataset[dataset.splits["train"][0]].extra).shape[-1]) \
        if dataset[dataset.splits["train"][0]].extra is not None else 0
    transient = dataset[dataset.splits["train"][0]].transient
    out_dim = int(np.asarray(dataset[dataset.splits["train"][0]].values).shape[-1])
    specs = resolve(architectures, in_dim=3, out_dim=out_dim, extra_dim=extra_dim, transient=transient,
                    scale=settings.scale)
    started = time.time()
    trials: list[dict[str, Any]] = []
    predictions: dict[str, list[np.ndarray]] = {}
    models: dict[str, Any] = {}
    truths = [dataset[i].target() for i in dataset.splits["test"]]
    for spec in specs:
        name = str(spec["name"])
        for seed in settings.seeds:
            trial: dict[str, Any] = {"architecture": name, "source": spec.get("source", "custom"),
                                     "family": spec.get("family", ""), "seed": int(seed)}
            try:
                result = run_benchmark([spec], dataset, epochs=settings.epochs, batch_size=settings.batch_size,
                                       lr=settings.lr, device=settings.device, patience=settings.patience,
                                       seed=int(seed), standardize=settings.standardize, n_boot=settings.n_boot,
                                       budget_seconds=settings.budget_seconds, keep_models=keep_models)
                score = result["scores"][0]
                hist = result["histories"][name]
                spread = _prediction_spread(result["predictions"][name], truths)
                trial.update(status="ok", rel_l2=score.rel_l2, r2=score.r2, mae=score.mae, rmse=score.rmse,
                             ci95=score.extra.get("ci95"), per_geometry=score.scores.tolist(),
                             params_m=hist.get("params_m"), train_seconds=hist.get("train_seconds"),
                             epochs_run=hist.get("epochs_run"), budget_hit=hist.get("budget_hit"),
                             latency_ms=hist.get("latency_ms"), pred_spread=spread,
                             bytes_parameters=hist.get("bytes_parameters"),
                             bytes_training=hist.get("bytes_training"),
                             rss_delta_bytes=hist.get("rss_delta_bytes"),
                             stalled=bool(math.isfinite(spread) and spread < STALL_SPREAD),
                             uses_parts=bool(spec.get("uses_parts", True)),
                             uses_extra=bool(spec.get("uses_extra", True)))
                if save_predictions:
                    predictions.setdefault(name, []).extend(result["predictions"][name])
                if keep_models and name in result["models"]:
                    models[f"{name}__{seed}"] = result["models"][name]
            except Exception as exc:                    # a row that cannot run must not take the table down
                trial.update(status="unavailable" if not _built(spec) else "failed",
                             error=f"{type(exc).__name__}: {exc}")
            trials.append(trial)

    rows = aggregate(trials)
    table = _table(rows)
    paths: dict[str, str] = {}
    if out is not None:
        config = {"dataset": manifest, "settings": settings.as_dict(),
                  "architectures": [{"name": s["name"], "source": s.get("source", "custom"),
                                     "family": s.get("family", ""), "notes": s.get("notes", ""),
                                     "paper": s.get("paper", "")} for s in specs],
                  "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "seconds": time.time() - started}
        paths["config"] = str(_write_json(out / "config.json", config))
        paths["metrics"] = str(_write_json(out / "metrics.json", {"trials": trials, "rows": rows}))
        paths["leaderboard"] = str(_write(out / "leaderboard.md", f"# {dataset.name}\n\n{table}\n"))
        paths["report"] = str(_write(out / "report.md", _report_text(dataset.name, manifest, settings, specs,
                                                                    rows, table)))
        if save_predictions and predictions:
            np.savez_compressed(out / "predictions.npz",
                                **{f"{k}__{i}": v for k, arrays in predictions.items()
                                   for i, v in enumerate(arrays)})
            paths["predictions"] = str(out / "predictions.npz")
    return {"rows": rows, "trials": trials, "table": table, "dataset": manifest, "settings": settings.as_dict(),
            "paths": paths, "models": models, "seconds": time.time() - started}


def _built(spec: dict[str, Any]) -> bool:
    """Did the architecture itself build? It separates "missing package" from "trained and blew up"."""
    try:
        spec["build"]()
        return True
    except Exception:
        return False


def _report_text(name: str, manifest: dict[str, Any], settings: ExperimentSettings, specs: Sequence[dict[str, Any]],
                 rows: Sequence[dict[str, Any]], table: str) -> str:
    split = manifest.get("splits") or {}
    lines = [f"# Surrogate experiment — {name}", ""]
    if manifest.get("description"):
        lines += [str(manifest["description"]), ""]
    lines += [f"- cases: {manifest.get('n_cases')} ({manifest.get('n_scored_cases', '?')} in train/val/test) — "
              f"train {split.get('train', '?')}, "
              f"validation {split.get('val', '?')}, test {split.get('test', '?')}",
              f"- design parameters: {', '.join(manifest.get('design') or []) or 'none (geometry-only study)'}",
              f"- outputs: {', '.join((manifest.get('fields') or {}).keys())}",
              f"- units: {json.dumps(manifest.get('units') or {})}",
              f"- dataset fingerprint: `{manifest.get('fingerprint')}`", "",
              "## Budget", "",
              f"{settings.epochs} epochs at most, batch {settings.batch_size}, lr {settings.lr}, "
              f"early stop after {settings.patience} epochs, "
              + (f"wall-clock budget {settings.budget_seconds:g} s per model and seed"
                 if settings.budget_seconds else "no wall-clock cap"),
              f"seeds {list(settings.seeds)}, scale {settings.scale!r}.", "",
              "## Result", "", table, "", "## What each row is", ""]
    for spec in specs:
        lines.append(f"- **{spec['name']}** ({spec.get('source', 'custom')}, {spec.get('family', '')}) — "
                     f"{spec.get('notes', '')}")
        if spec.get("paper"):
            lines.append(f"  - {spec['paper']}")
    headline = rows[0] if rows else None
    if headline and headline["rel_l2_mean"] is not None:
        notes: list[str] = []
        if headline.get("stalled"):
            notes.append(f"Read it with the ⚠ spread of {headline['pred_spread']:.2g}: the prediction barely moves, so "
                         "the model is reproducing the mean of the data and not the field.")
        if headline["seeds_completed"] < 2:
            notes.append("One seed only: that is a number, not a ranking — repeat with `--seeds 0,1,2` before "
                         "choosing an architecture on it.")
        elif len(rows) > 1 and rows[1]["rel_l2_mean"] is not None:
            gap = rows[1]["rel_l2_mean"] - headline["rel_l2_mean"]
            if gap < headline["rel_l2_std"]:
                notes.append("The spread across seeds is larger than the gap to the runner-up, so this ranking does "
                             "not survive a different initialisation yet — more seeds, or a longer budget, before it "
                             "is a claim.")
            else:
                notes.append("The gap to the runner-up is larger than the seed spread.")
        lines += ["", "## Reading it", "",
                  f"`{headline['architecture']}` leads on the held-out geometries with a mean relative L2 of "
                  f"{headline['rel_l2_mean']:.4g} (spread {headline['rel_l2_std']:.2g} across seeds). "
                  + " ".join(notes)]
    stalled = [r for r in rows if r.get("stalled")]
    if stalled:
        lines += ["", "## Warnings", "",
                  f"A prediction whose spread is under {STALL_SPREAD:g} of the reference's is a constant: the model "
                  "learned the mean of the training data and nothing else. Its relative L2 is then a statement about "
                  "how easy the field is to guess, not a capability — a small one is the most misleading case of all.",
                  ""]
        for row in stalled:
            lines.append(f"- **{row['architecture']}**: spread {row['pred_spread']:.3g}, Rel L2 "
                         f"{row['rel_l2_mean']:.3g}")
    return "\n".join(lines) + "\n"


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def _write_json(path: Path, payload: Any) -> Path:
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return path
