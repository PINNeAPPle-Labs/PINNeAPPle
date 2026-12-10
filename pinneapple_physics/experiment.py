"""``Experiment``: one reproducible run of a method on a problem, with its metrics and provenance.

>>> import pinneapple as pp
>>> exp = pp.Experiment("burgers_1d", method="pinn", options={"epochs": 3000}, reference="analytic", seed=1)
>>> result = exp.run()
>>> result.metrics["relative_l2"]["u"], result.wall_time_s
>>> result.save("runs/burgers_pinn")          # JSON record (+ model weights when there is a model)
>>> exp.save("runs/burgers_pinn")             # experiment.json: the definition, reloadable
>>> same = pp.Experiment.load("runs/burgers_pinn")   # runs again, same predictions

A run fixes every random source it controls (Python, NumPy, PyTorch, and PyTorch's deterministic-algorithms mode
while it runs), records the problem fingerprint, the library and dependency versions and the machine, and scores
the solution against ``reference`` when one is given. Running the same experiment twice on the same machine gives
the same predictions (``tests/test_solve_compare_experiment.py`` checks it bit for bit on CPU).
"""
from __future__ import annotations

import contextlib
import json
import os
import platform
import random
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np

from . import metrics as _metrics
from .physical_problem import PhysicalProblem
from .solving import Solution, as_problem, solve

__all__ = ["Experiment", "ExperimentResult"]


def _as_active(active: Any) -> Any:
    """``False``, ``True`` or a mapping of :class:`~pinneapple_physics.active_design.ActivePolicy` keywords.

    A mapping is checked here, when the experiment is built, and not in the middle of a study: an unknown keyword or
    a budget smaller than its initial design is a mistake about the run, and it is cheaper to hear about it before the
    first solve.
    """
    if active is None or active is False:
        return False
    if active is True:
        return True
    if isinstance(active, Mapping):
        from .active_design import ActivePolicy
        ActivePolicy(**dict(active))
        return dict(active)
    raise TypeError("active must be False, True or a mapping of ActivePolicy keywords "
                    f"(budget, n_initial, batch, signals, quantity, space, target, seed); got {type(active).__name__}")


@contextlib.contextmanager
def _seeded(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:  # pragma: no cover
        yield
        return
    torch.manual_seed(seed)
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(previous)


def _environment() -> dict[str, Any]:
    env = {"python": platform.python_version(), "platform": platform.platform(), "machine": platform.machine(),
           "cpu_count": os.cpu_count(), "numpy": np.__version__}
    try:
        import torch
        env["torch"] = torch.__version__
        env["cuda"] = torch.version.cuda if torch.cuda.is_available() else None
    except ImportError:  # pragma: no cover
        pass
    # which code ran, not only which version: a released version pins the library, a commit pins the checkout (#39)
    try:
        from pinneapple_data.provenance import git_commit
        env["commit"] = git_commit()
    except Exception:  # pragma: no cover - pinneapple_data absent in a slim install
        env["commit"] = ""
    try:
        import pinneapple
        env["pinneapple"] = pinneapple.__version__
    except Exception:  # pragma: no cover
        pass
    return env


def _metric_rows(metrics: dict[str, Any] | None) -> list[tuple[str, float, str]]:
    """One row per (metric, field): a relative L2 is dimensionless, an rmse carries the field's own unit.

    The metrics arrive nested by field(``{"relative_l2": {"u": 0.65}}``); a report is read one number at a time, and a
    reader cannot tell from the name whether the number is a ratio or a quantity.
    """
    rows: list[tuple[str, float, str]] = []
    for name, value in (metrics or {}).items():
        pairs = value.items() if isinstance(value, dict) else ((None, value),)
        for field_name, number in pairs:
            if not isinstance(number, (int, float)):
                continue
            label = name if field_name is None else f"{name}[{field_name}]"
            if "relative" in name or "r2" in name.lower() or "coverage" in name.lower():
                unit = "1"
            else:
                unit = f"unit of {field_name}" if field_name else "field unit"
            rows.append((label, float(number), unit))
    return rows


@dataclass
class ExperimentResult:
    config: dict[str, Any]
    problem_fingerprint: str
    solution: Solution
    metrics: dict[str, dict[str, float]] | None
    wall_time_s: float
    started_at: str
    environment: dict[str, Any]
    n_eval_points: int = 0
    tracker_run_id: Any | None = None
    #: the record of an active run (``Experiment(active=...)``): the design, its rounds, the simulations it cost and
    #: the error against the reference. ``None`` for a run that solved the problem once.
    active: dict[str, Any] | None = None
    #: where :meth:`save` wrote, so :meth:`card` can read the record back without being told again
    _saved_to: str | None = field(default=None, init=False, repr=False, compare=False)

    def to_dict(self) -> dict[str, Any]:
        out = {"config": self.config, "problem_fingerprint": self.problem_fingerprint, "metrics": self.metrics,
               "wall_time_s": self.wall_time_s, "started_at": self.started_at, "environment": self.environment,
               "n_eval_points": self.n_eval_points, "method_info": self.solution.info,
               "problem": self.solution.problem.to_dict()}
        if self.active is not None:
            out["active"] = self.active
        return out

    # ------------------------------------------------------------------ card and report (#74)
    def write_card(self, directory: str, **kwargs: Any) -> Any:
        """Generate the card from the record on disk and write ``card.json`` next to it. Returns the card.

        The record has to be there already -- ``card_from_record`` reads ``experiment.json`` and ``result.json`` and
        refuses a run with no metric -- so this is called after :meth:`save`, never instead of it.
        """
        import json as _json

        card = self.card(directory, **kwargs)
        with open(os.path.join(directory, "card.json"), "w", encoding="utf-8") as handle:
            _json.dump(card.to_dict() if hasattr(card, "to_dict") else dict(card), handle, indent=2, default=str)
        return card

    def card(self, directory: str | None = None, **kwargs: Any) -> Any:
        """The model card, generated by the hub's own generator from what :meth:`save` wrote.

        It is not rebuilt here on purpose. ``pinneapple_hub.experiment_card.card_from_record`` already refuses a
        record with no metric and already carries the licence, the citation and the validity domain; a second
        implementation would drift from it, and two cards that disagree about one run are worse than one.

        Needs ``directory`` (the folder :meth:`save` wrote), or nothing when the result was saved in place, because
        the card is read back from the record rather than from this object.
        """
        from pinneapple_hub.experiment_card import card_from_record

        target = directory or getattr(self, "_saved_to", None)
        if target is None:
            raise ValueError("card() reads the record back from disk: call save(directory) first, or pass the "
                             "directory save() wrote")
        return card_from_record(target, **kwargs)

    def report(self) -> str:
        """The run as Markdown: what it is, what it measured, what it does not claim, and where it came from.

        The section that matters is the one that says the numbers are the method's own and that nothing graded them:
        a report that presents a metric as a verification is the failure this whole file is arranged against.
        """
        problem = self.solution.problem
        fields = list(getattr(problem, "fields", ()) or ())
        lines = [f"# {self.solution.method} on {problem.name}", "",
                 f"- problem fingerprint `{self.problem_fingerprint[:16]}`",
                 f"- method `{self.solution.method}` ({self.solution.kind}), seed {self.config.get('seed')}",
                 f"- {self.n_eval_points} evaluation points, {self.wall_time_s:.3g} s wall",
                 f"- started {self.started_at}", ""]
        lines += ["## Verification", "",
                  "**NOT_EVALUATED.** No trust report was produced for this run. The metrics below are the method's "
                  "own measurements against the reference it was given; nothing here says the model was verified.", ""]
        lines += ["## Metrics", ""]
        rows = _metric_rows(self.metrics)
        if rows:
            lines += ["| metric | value | unit |", "|---|---|---|"]
            lines += [f"| {label} | {value:.6g} | {unit} |" for label, value, unit in rows]
        else:
            lines.append("_No metric was computed: this run produced a solution and nothing that scores it._")
        lines += ["", "## Limitations", ""]
        reference = self.config.get("reference")
        if reference:
            lines.append(f"- scored against `{reference}`, which is a method, not a measurement")
        lines.append("- the metrics are the method's own; no independent dataset was used")
        lines.append("- nothing here says the model is valid outside the domain it was fitted on: applicability is "
                     "a question for pinneapple_veriphysics, not for this report")
        lines += ["", "## Provenance", ""]
        for key, value in sorted(dict(self.environment).items()):
            if value not in (None, ""):
                lines.append(f"- {key}: `{value}`")
        lines += ["", "## Fields", "", ", ".join(fields) if fields else "(none declared)"]
        return "\n".join(lines) + "\n"

    def _has_model(self) -> bool:
        model = self.solution.model
        return model is not None and hasattr(model, "state_dict")

    def save(self, directory: str) -> str:
        """Write ``result.json`` and ``report.md`` (and ``model.pt`` when there is a model).

        The card is generated from the record by :meth:`card`, which delegates to the hub's generator: it needs the
        record on disk and refuses one without a metric, so it is a separate step rather than a fourth file written
        unconditionally.
        """
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, "result.json")
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2, default=str)
        if self._has_model():
            import torch
            torch.save(self.solution.model.state_dict(), os.path.join(directory, "model.pt"))
        with open(os.path.join(directory, "report.md"), "w", encoding="utf-8") as f:
            f.write(self.report())
        self._saved_to = directory
        return path

    @staticmethod
    def load_record(directory: str) -> dict[str, Any]:
        """The saved JSON record (the solution object itself is not rebuilt; reload weights with ``torch.load``)."""
        with open(os.path.join(directory, "result.json")) as f:
            return json.load(f)


@dataclass
class Experiment:
    """A method applied to a problem, with a seed, options and an optional reference to score against.

    ``active`` turns the single solve into a **study over the problem's design box** (#34, #153): instead of one solve
    the run spends ``budget`` simulations on the points that
    :func:`~pinneapple_data.adaptive_sampling.adapt` picks, and the answer is the retrained surrogate over the box.
    Its fields are the keywords of :class:`~pinneapple_physics.active_design.ActivePolicy`
    (``budget``, ``n_initial``, ``batch``, ``signals``, ``quantity``, ``space``, ``target``, ``seed``); the axes are
    the parameters whose role is ``"design"`` or ``"uncertain"`` and that carry bounds. ``active=True`` uses the
    defaults, and the measured cost of that choice is in :func:`~pinneapple_physics.active_design.benchmark_active_design`.
    """

    problem: PhysicalProblem | Any | str
    method: str = "pinn"
    options: dict[str, Any] = field(default_factory=dict)
    seed: int = 0
    reference: str | None = None
    reference_options: dict[str, Any] = field(default_factory=dict)
    n_eval: int = 4096
    metric_names: Sequence[str] = ("relative_l2", "rmse", "max_abs")
    name: str = ""
    # experiment tracker: "mlflow", "wandb" or a callable f(result) (see pinneapple_physics.tracking)
    tracker: Any | None = None
    tracker_options: dict[str, Any] = field(default_factory=dict)
    # active design over the problem's design parameters (#34, #153): False, True, or ActivePolicy keywords
    active: bool | dict[str, Any] = False
    #: passed as ``ctx`` to every solve of an active run (a source function the problem does not carry, the design
    #: point); also the only sane place for a coefficient the PDE reads from the context
    active_context: dict[str, Any] = field(default_factory=dict)
    # the preset the problem was built from, when it was one: what makes a saved experiment runnable again
    _preset: str | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self):
        self._preset = self.problem if isinstance(self.problem, str) else None
        self.problem = as_problem(self.problem)
        if not self.name:
            self.name = f"{self.problem.name}/{self.method}/seed{self.seed}"
        self.active = _as_active(self.active)

    def config(self) -> dict[str, Any]:
        return {"name": self.name, "problem": self.problem.name, "method": self.method, "options": dict(self.options),
                "seed": self.seed, "reference": self.reference, "reference_options": dict(self.reference_options),
                "n_eval": self.n_eval, "metric_names": list(self.metric_names), "active": self.active}

    # ------------------------------------------------------------------ persistence
    def to_dict(self) -> dict[str, Any]:
        """The run's definition, JSON-ready: what :meth:`from_dict` rebuilds and :meth:`save` writes.

        ``problem`` is ``PhysicalProblem.to_dict()``, so a Python function inside a condition is stored as its name
        only (the caveat ``PhysicalProblem.from_dict`` documents). ``problem_source`` is what makes a reload
        runnable again: it names the preset and the current parameter values, and ``from_dict`` rebuilds through
        the preset first, falling back to decoding the description. ``resumable`` says which of the two happened,
        and ``detached`` lists the condition functions a reload cannot restore. The tracker is not saved (it may
        be a callable).
        """
        detached = [f"{c.name}.{k}" for c in self.problem.conditions for k in ("selector", "value_fn")
                    if callable(getattr(c, k, None))]
        active = self.active
        if isinstance(active, Mapping):
            detached += [f"active.{k}" for k, v in active.items() if callable(v)]
            active = {k: (getattr(v, "__name__", "__callable__") if callable(v) else v) for k, v in active.items()}
        d: dict[str, Any] = {
            "name": self.name, "method": self.method, "options": dict(self.options), "seed": self.seed,
            "reference": self.reference, "reference_options": dict(self.reference_options), "n_eval": self.n_eval,
            "metric_names": list(self.metric_names), "problem": self.problem.to_dict(), "active": active,
            "problem_fingerprint": self.problem.fingerprint(),
            "resumable": bool(self._preset) or (not detached and self.problem.geometry is None),
        }
        if self._preset:
            d["problem_source"] = {"preset": self._preset, "parameters": self.problem.parameter_values()}
        if detached:
            d["detached"] = detached
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Experiment:
        """Rebuild from :meth:`to_dict`. A problem that came from a preset comes back with its functions attached,
        so a reloaded experiment runs and reproduces; one that did not keeps its described-only conditions and
        fails loudly if it is solved."""
        expected = d.get("problem_fingerprint")
        source = d.get("problem_source") or {}
        problem = None
        if source.get("preset"):
            try:
                candidate = (PhysicalProblem.from_preset(source["preset"])
                             .with_parameters(**(source.get("parameters") or {})))
            except (KeyError, TypeError, ValueError):
                candidate = None
            if candidate is not None and candidate.fingerprint() == expected:
                problem = candidate
        if problem is None:
            problem = PhysicalProblem.from_dict(d["problem"])
        if expected and problem.fingerprint() != expected:
            raise ValueError(f"the problem in this record does not match its fingerprint {expected[:12]}: it was "
                             "edited after the save, or it needs Python functions this record only names")
        experiment = cls(problem, method=d.get("method", "pinn"), options=dict(d.get("options") or {}),
                         seed=int(d.get("seed", 0)), reference=d.get("reference"),
                         reference_options=dict(d.get("reference_options") or {}), n_eval=int(d.get("n_eval", 4096)),
                         metric_names=tuple(d.get("metric_names") or ("relative_l2", "rmse", "max_abs")),
                         name=d.get("name", ""), active=d.get("active", False))
        experiment._preset = source.get("preset")
        return experiment

    def save(self, directory: str) -> str:
        """Write ``experiment.json`` to ``directory``; pair it with ``run().save(directory)``'s ``result.json``."""
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, "experiment.json")
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2, default=str)
        return path

    @classmethod
    def load(cls, path: str) -> Experiment:
        """Read a saved experiment: ``path`` is the directory :meth:`save` wrote, or the file itself."""
        if os.path.isdir(path):
            path = os.path.join(path, "experiment.json")
        with open(path) as f:
            return cls.from_dict(json.load(f))

    def evaluation_points(self, reference: Solution | None) -> np.ndarray | None:
        rng = np.random.default_rng(self.seed + 1_000_003)
        grid = reference.grid_points() if reference is not None else None
        if grid is not None:
            return grid if len(grid) <= self.n_eval else grid[rng.choice(len(grid), self.n_eval, replace=False)]
        b = self.problem.domain_bounds
        if not b or set(b) != set(self.problem.coords):
            return None
        lo = np.array([b[c][0] for c in self.problem.coords])
        hi = np.array([b[c][1] for c in self.problem.coords])
        return lo + (hi - lo) * rng.random((self.n_eval, len(self.problem.coords)))

    def run(self, directory: str | None = None) -> ExperimentResult:
        """Run the experiment. With ``directory``, the whole delivery is written there in one call.

        #74 asks an experiment to deliver the model, the report and the card. Doing that took three calls --
        ``experiment.save(d)``, then ``run().save(d)``, then the card generator -- and forgetting the first one made
        the card refuse. ``run(d)`` performs all three; ``run()`` alone still returns the result and writes nothing.
        """
        result = self._run()
        if directory is not None:
            self.save(directory)
            result.save(directory)
            result.write_card(directory)
        return result

    def _run(self) -> ExperimentResult:
        if self.active:
            return self.run_active()
        started = datetime.now(timezone.utc).isoformat(timespec="seconds")
        opts = dict(self.options)
        opts.setdefault("seed", self.seed)
        t0 = time.perf_counter()
        with _seeded(self.seed):
            sol = solve(self.problem, self.method, **opts)
        elapsed = time.perf_counter() - t0
        scores, n_pts = None, 0
        if self.reference is not None:
            ref = solve(self.problem, self.reference, **dict(self.reference_options))
            pts = self.evaluation_points(ref)
            if pts is None:
                raise ValueError("cannot choose evaluation points: the reference is not a grid solution and the "
                                 "problem has no box bounds for every coordinate")
            scores = _metrics.summary(sol.predict(pts), ref.predict(pts), self.problem.fields, self.metric_names)
            n_pts = len(pts)
        result = ExperimentResult(config=self.config(), problem_fingerprint=self.problem.fingerprint(), solution=sol,
                                  metrics=scores, wall_time_s=elapsed, started_at=started, environment=_environment(),
                                  n_eval_points=n_pts)
        if self.tracker is not None:
            from .tracking import log_result
            result.tracker_run_id = log_result(result, self.tracker, **self.tracker_options)
        return result

    def run_active(self) -> ExperimentResult:
        """Spend the budget over the problem's design box instead of solving once (``active=...``, #34 and #153).

        The loop, its signals and its surrogate are :mod:`pinneapple_physics.active_design`'s; this method only turns
        the experiment into the call it needs and wraps the answer in the same :class:`ExperimentResult` every other
        run returns, so a tracker, a metric list and ``save`` keep working. ``solution`` is the solve at the **best
        measured design** (a real solution, with the same ``predict`` contract as any other), and ``active`` is the
        record of the study: the design, its rounds, the number of simulations it cost, and -- when ``reference``
        names a method -- the surrogate's relative error against it over the box.
        """
        from .active_design import ActivePolicy, active_design

        started = datetime.now(timezone.utc).isoformat(timespec="seconds")
        policy = ActivePolicy(**self.active) if isinstance(self.active, Mapping) else ActivePolicy()
        opts = dict(self.options)
        opts.setdefault("seed", self.seed)
        t0 = time.perf_counter()
        run = active_design(self.problem, method=self.method, options={k: v for k, v in opts.items() if k != "seed"},
                            policy=ActivePolicy(**{**policy.__dict__, "seed": self.seed}), reference=self.reference,
                            reference_options=dict(self.reference_options), context=dict(self.active_context))
        elapsed = time.perf_counter() - t0
        best = int(np.argmax(np.abs(run.y)))
        params = {n: float(v) for n, v in zip(run.names, run.X[best], strict=True)}
        point = self.problem.with_parameters(**params) if params else self.problem
        call = {k: v for k, v in opts.items() if k != "seed"}
        if self.active_context:
            call["ctx"] = {**dict(self.active_context), **params}
        with _seeded(self.seed):
            solution = solve(point, self.method, **call)
        result = ExperimentResult(config=self.config(), problem_fingerprint=point.fingerprint(), solution=solution,
                                 metrics=None, wall_time_s=elapsed, started_at=started, environment=_environment(),
                                 n_eval_points=0, active=run.to_dict())
        result.active["best_design"] = params
        if self.tracker is not None:
            from .tracking import log_result
            result.tracker_run_id = log_result(result, self.tracker, **self.tracker_options)
        return result


def run_all(experiments: Sequence[Experiment]) -> dict[str, ExperimentResult]:
    """Run several experiments; keyed by experiment name."""
    return {e.name: e.run() for e in experiments}
