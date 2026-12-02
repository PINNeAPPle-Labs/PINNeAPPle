"""The measurement behind #640: does a physics residual screen poisoned training data, and does it matter?

For each problem (Darcy 2-D, heat 2-D), each corruption mode of :data:`~.screening.POISONING_MODES` and each
poisoned fraction, one trial is:

1. draw a clean population (the reference) and a dataset (train + test) from the problem's verified solver;
2. poison a fraction of the *training* split with :func:`~.screening.poison_dataset`;
3. score every sample with the physics score (:func:`~.screening.physics_score`) and with the two data-only
   detectors (:class:`~.screening.DataOnlyDetector`, PCA and moments), each calibrated on the reference population
   at the same false-quarantine budget;
4. report the ROC AUC of the poisoned samples against the clean ones for each score -- a per-sample property, so the
   fraction of poisoning does not enter it except through which samples were picked;
5. train the surrogate three times on the same test split: on the clean data, on the poisoned data, and on the data
   left after the physics screen, and report the relative L2 test error of each.

The surrogate is a small MLP on the flattened inputs (torch, seeded, fixed budget): the point is a model that a
practitioner would train on such a dataset and that is sensitive enough to show a poisoned sample, not the best model
of the problem. ``steps=0`` falls back to a deterministic ridge map, which is fast enough for the test suite.

Nothing here picks a seed, a threshold or a magnitude after seeing a number: the magnitude of the corruption is the
fault library's documented magnitude for the problem, the threshold is the reference population's quantile at
``alpha``, and the fractions are those of the acceptance test.
"""
from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .matrix import auc
from .problems import BenchmarkProblem, Case, Dataset, get_problem
from .screening import (
    POISONING_MODES,
    DataOnlyDetector,
    calibrate,
    physics_scores,
    poison_dataset,
    screen_dataset,
)

__all__ = ["surrogate_error", "surrogate_spread", "BenchRow", "ScreeningBenchmark", "run_screening_benchmark"]


# ====================================================================== the surrogate
def _x(cases: list[Case]) -> np.ndarray:
    return np.stack([np.concatenate([np.ravel(v) for _, v in sorted(c.inputs.items())]) for c in cases])


def _y(cases: list[Case]) -> np.ndarray:
    return np.stack([np.ravel(c.field) for c in cases])


def _relative_errors(pred: np.ndarray, truth: np.ndarray) -> float:
    return float(np.mean(np.linalg.norm(pred - truth, axis=1) / np.maximum(np.linalg.norm(truth, axis=1), 1e-300)))


def _ridge(Xtr, Ytr, Xte, ridge: float = 1e-2) -> np.ndarray:
    """The fallback surrogate: a linear map on the standardised inputs and outputs (closed form, deterministic)."""
    mx, sx = Xtr.mean(axis=0), Xtr.std(axis=0) + 1e-8
    my, sy = Ytr.mean(axis=0), Ytr.std(axis=0) + 1e-8
    A = (Xtr - mx) / sx
    B = (Ytr - my) / sy
    W = np.linalg.solve(A.T @ A + ridge * len(A) * np.eye(A.shape[1]), A.T @ B)
    return ((Xte - mx) / sx) @ W * sy + my


def surrogate_error(problem: str | BenchmarkProblem, train: list[Case], test: list[Case], *, seed: int = 0,
                    hidden: int = 64, depth: int = 2, steps: int = 800, batch: int = 32, lr: float = 3e-3) -> float:
    """The mean relative L2 test error of a surrogate trained on ``train`` and scored on ``test``.

    Inputs and outputs are the flattened sample; both are standardised on the training split. The model is a
    ``depth``-hidden-layer MLP of width ``hidden`` trained with Adam for ``steps`` full-... minibatch steps, all
    seeded, so the same call returns the same number. ``steps=0`` fits the deterministic ridge map instead.
    """
    Xtr, Ytr, Xte, Yte = _x(train), _y(train), _x(test), _y(test)
    if not steps:
        return _relative_errors(_ridge(Xtr, Ytr, Xte), Yte)
    import torch
    import torch.nn as nn

    torch.manual_seed(int(seed))
    mx, sx = Xtr.mean(axis=0), Xtr.std(axis=0) + 1e-8
    my, sy = Ytr.mean(axis=0), Ytr.std(axis=0) + 1e-8
    xt = torch.as_tensor((Xtr - mx) / sx, dtype=torch.float32)
    yt = torch.as_tensor((Ytr - my) / sy, dtype=torch.float32)
    layers, width = [], Xtr.shape[1]
    for _ in range(int(depth)):
        layers += [nn.Linear(width, int(hidden)), nn.SiLU()]
        width = int(hidden)
    net = nn.Sequential(*layers, nn.Linear(width, Ytr.shape[1]))
    opt = torch.optim.Adam(net.parameters(), lr=float(lr))
    generator = torch.Generator().manual_seed(int(seed))
    for _ in range(int(steps)):
        i = torch.randint(0, len(xt), (min(int(batch), len(xt)),), generator=generator)
        loss = ((net(xt[i]) - yt[i]) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        pred = net(torch.as_tensor((Xte - mx) / sx, dtype=torch.float32)).cpu().numpy() * sy + my
    return _relative_errors(pred, Yte)


def surrogate_spread(problem: str | BenchmarkProblem, train: list[Case], test: list[Case],
                     seeds: Sequence[int] = (0, 1, 2), **kw: Any) -> dict[str, Any]:
    """The same surrogate trained with several seeds: the run-to-run spread of one test error.

    A comparison between two training sets (poisoned against clean, screened against clean) has to clear this: a
    ratio of test errors smaller than the spread of the model on one fixed training set is not a measurement of the
    training data.
    """
    errors = [surrogate_error(problem, train, test, seed=int(s), **kw) for s in seeds]
    return {"seeds": [int(s) for s in seeds], "errors": errors, "mean": float(np.mean(errors)),
            "std": float(np.std(errors)), "relative_std": float(np.std(errors) / max(np.mean(errors), 1e-300))}


def control_error(problem: str | BenchmarkProblem, train: list[Case], test: list[Case], size: int, *,
                  seed: int = 0, draws: int = 2, **kw: Any) -> float:
    """The surrogate trained on ``size`` clean samples, drawn at random from the clean training split, averaged over
    ``draws`` draws: what a smaller training set costs when none of it is wrong.

    This is the control the third criterion of #640 needs. The screened set is the clean set minus the samples that
    were quarantined, so its test error differs from the clean model's for two reasons at once -- the poisoning is
    gone, and there are fewer samples -- and only this number separates them.
    """
    if int(draws) <= 0:
        return math.nan
    rng = np.random.default_rng(seed)
    size = min(int(size), len(train))
    errors = []
    for _ in range(int(draws)):
        keep = np.sort(rng.choice(len(train), size=size, replace=False))
        errors.append(surrogate_error(problem, [train[i] for i in keep], test, seed=seed, **kw))
    return float(np.mean(errors))


# ====================================================================== the benchmark
@dataclass
class BenchRow:
    """One trial: a problem, a corruption mode, a poisoned fraction and every number measured on it."""
    problem: str
    mode: str
    fraction: float
    magnitude: float | None
    auc_physics: float
    auc_pca: float
    auc_zscore: float
    threshold: float
    recall: float                     # fraction of the poisoned training samples quarantined
    precision: float                  # fraction of the quarantined training samples that were poisoned
    false_quarantine: float           # fraction of the clean samples quarantined
    pca_recall: float
    pca_false_quarantine: float
    error_clean: float
    error_poisoned: float
    error_screened: float
    error_control: float = math.nan     # clean data, as many samples as the screened set: the sample-count control

    @property
    def auc_data(self) -> float:
        """The stronger of the two data-only detectors (the comparison the acceptance test asks for)."""
        return max(self.auc_pca, self.auc_zscore)

    @property
    def error_ratio(self) -> float:
        """Test error after the screen, relative to the model trained on clean data (the acceptance criterion)."""
        return self.error_screened / max(self.error_clean, 1e-300)

    @property
    def control_ratio(self) -> float:
        """The same ratio for clean data with as many samples as the screened set: what removing that many samples
        costs when nothing was wrong with them. A screen is measured against this, not against a bigger budget."""
        return self.error_control / max(self.error_clean, 1e-300)

    def to_dict(self) -> dict[str, Any]:
        d = dict(self.__dict__)
        d.update({"auc_data": self.auc_data, "error_ratio": self.error_ratio,
                  "control_ratio": self.control_ratio})
        return d


@dataclass
class ScreeningBenchmark:
    rows: list[BenchRow]
    settings: dict[str, Any] = field(default_factory=dict)
    thresholds: dict[str, float] = field(default_factory=dict)

    # ---- the acceptance test of #640
    def failures(self, min_physics_auc: float = 0.95, max_data_auc: float = 0.80,
                 max_error_ratio: float = 1.10) -> list[str]:
        out = []
        for r in self.rows:
            tag = f"{r.problem} / {r.mode} / {r.fraction:.0%}"
            if not (r.auc_physics >= min_physics_auc):
                out.append(f"{tag}: physics AUC {r.auc_physics:.3f} < {min_physics_auc:.2f}")
            if r.auc_data > max_data_auc:
                out.append(f"{tag}: the data-only detector reaches AUC {r.auc_data:.3f} > {max_data_auc:.2f} "
                           f"(PCA {r.auc_pca:.3f}, moments {r.auc_zscore:.3f}): the mode is visible without physics")
            if r.error_ratio > max_error_ratio:
                out.append(f"{tag}: test error after the screen {r.error_ratio:.3f} x the clean model "
                           f"> {max_error_ratio:.2f} (the same number of clean samples costs "
                           f"{r.control_ratio:.3f} x)")
        return out

    def passed(self, **kw: Any) -> bool:
        return not self.failures(**kw)

    def table(self) -> list[dict[str, Any]]:
        return [r.to_dict() for r in self.rows]

    def to_markdown(self) -> str:
        head = ("| problem | mode | poisoned | magnitude | AUC physics | AUC data-only (PCA / moments) | "
                "quarantined: recall / precision / false | test error clean | poisoned | screened | ratio | "
                "clean subset of the same size |")
        lines = [head, "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in self.rows:
            mag = "—" if r.magnitude is None else f"{r.magnitude:g}"
            lines.append(f"| {r.problem} | {r.mode} | {r.fraction:.0%} | {mag} | {r.auc_physics:.3f} | "
                         f"**{r.auc_data:.3f}** ({r.auc_pca:.2f} / {r.auc_zscore:.2f}) | "
                         f"{r.recall:.0%} / {r.precision:.0%} / {r.false_quarantine:.1%} | "
                         f"{r.error_clean:.4f} | {r.error_poisoned:.4f} | {r.error_screened:.4f} | "
                         f"{r.error_ratio:.3f} | {r.control_ratio:.3f} |")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {"settings": self.settings, "thresholds": self.thresholds, "rows": self.table(),
                "failures": self.failures(), "passed": self.passed()}

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_markdown() if path.suffix == ".md" else json.dumps(self.to_dict(), indent=1,
                                                                                    default=float), encoding="utf-8")
        return path


def run_screening_benchmark(problems: tuple[str, ...] = ("darcy_2d", "heat_2d"),
                            modes: tuple[str, ...] = tuple(POISONING_MODES),
                            fractions: tuple[float, ...] = (0.01, 0.02, 0.05, 0.10), *, n_train: int = 96,
                            n_test: int = 32, n_reference: int = 128, alpha: float = 0.01, seed: int = 0,
                            steps: int = 800, control_draws: int = 2,
                            progress: Any = None) -> ScreeningBenchmark:
    """Run the measurement: one trial per (problem, mode, fraction).

    ``n_reference`` clean samples calibrate the threshold of every score and are never screened; the dataset is
    drawn with another stream. ``control_draws``: how many random clean subsets of the screened set's size are
    trained for the sample-count control (0 skips it). ``progress(row)`` is called after each trial.
    """
    rows: list[BenchRow] = []
    thresholds: dict[str, float] = {}
    spreads: dict[str, dict[str, Any]] = {}
    for name in problems:
        p = get_problem(name)
        reference = p.sample_varied(n_reference, seed=seed + 1)
        pool = p.sample_varied(n_train + n_test, seed=seed)
        dataset = Dataset(pool[:n_train], pool[n_train:])
        pca = DataOnlyDetector("pca").fit(reference)
        zscore = DataOnlyDetector("zscore").fit(reference)
        thresholds[name] = calibrate(physics_scores(p, reference), alpha)
        thr_pca = calibrate(pca.scores(reference), alpha)
        error_clean = surrogate_error(p, dataset.train, dataset.test, seed=seed, steps=steps)
        spread = surrogate_spread(p, dataset.train, dataset.test, steps=steps)
        spreads[name] = spread
        clean_physics = physics_scores(p, reference)
        for mode in modes:
            for fraction in fractions:
                poisoned, mask = poison_dataset(p, dataset, mode, fraction, seed=seed)
                record = screen_dataset(p, poisoned, reference, alpha=alpha)
                screened = record.apply(poisoned)
                control = control_error(p, dataset.train, dataset.test, len(screened.train), seed=seed, steps=steps,
                                        draws=control_draws)
                test = dataset.test
                n = len(poisoned.train)
                flagged = np.array([s["decision"] == "quarantine" for s in record.samples[:n]])
                phys = physics_scores(p, poisoned.train)
                pca_scores, z_scores = pca.scores(poisoned.train), zscore.scores(poisoned.train)
                pca_flagged = pca_scores > thr_pca
                row = BenchRow(
                    problem=p.name, mode=mode, fraction=float(fraction),
                    magnitude=None if POISONING_MODES[mode] is None else _magnitude(p, mode),
                    auc_physics=auc(phys[~mask], phys[mask]), auc_pca=auc(pca_scores[~mask], pca_scores[mask]),
                    auc_zscore=auc(z_scores[~mask], z_scores[mask]), threshold=record.threshold,
                    recall=float(flagged[mask].mean()), precision=float(mask[flagged].mean()) if flagged.any() else 0.0,
                    false_quarantine=float(flagged[~mask].mean()),
                    pca_recall=float(pca_flagged[mask].mean()),
                    pca_false_quarantine=float(pca_flagged[~mask].mean()),
                    error_clean=error_clean,
                    error_poisoned=surrogate_error(p, poisoned.train, test, seed=seed, steps=steps),
                    error_screened=surrogate_error(p, screened.train, test, seed=seed, steps=steps),
                    error_control=control)
                rows.append(row)
                if progress is not None:
                    progress(row)
    return ScreeningBenchmark(rows, {"n_train": n_train, "n_test": n_test, "n_reference": n_reference, "alpha": alpha,
                                     "seed": seed, "steps": steps, "problems": list(problems),
                                     "modes": list(modes), "fractions": list(fractions),
                                     "clean_reference_score_p99": float(np.quantile(clean_physics, 0.99)),
                                     "clean_model_spread": spreads},
                               thresholds)


def _magnitude(p: BenchmarkProblem, mode: str) -> float | None:
    from .faults import get_fault
    name = POISONING_MODES[mode]
    return None if name is None else float(get_fault(name).documented_for(p.name))
