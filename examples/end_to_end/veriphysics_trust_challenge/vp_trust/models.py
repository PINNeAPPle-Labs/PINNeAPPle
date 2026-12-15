"""Two models of the same flow, trained on the same solver, and the evidence that separates them.

The library already compares surrogate families on equal data and budget (``pinneapple_autolab.study.benchmark``);
this module uses the same building blocks -- :class:`~pinneapple_autolab.study.dataset.StudyDataset`,
:class:`~pinneapple_autolab.surrogates.FieldSurrogate`, :class:`~pinneapple_autolab.surrogates.GPModel` -- for the
question this example asks, which is not "which family wins" but "what can this particular answer be trusted for".

Two models answer the same query:

``A``
    POD-GP trained on every design the campaign solved: the model with the most evidence behind it.
``B``
    the same machinery trained on the designs that were available before the high-slant part of the campaign -- the
    data-coverage failure a surrogate actually has in service, not a perturbation applied afterwards.

The volume and the skin field are modelled separately (one POD basis over the velocity's three components, one over
the pressure, one over the skin Cp) because they live on different point sets: the lattice has no point on the body,
and the skin has no point in the fluid.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from pinneapple_autolab.study.dataset import StudyDataset
from pinneapple_autolab.surrogates import FieldSurrogate, GPModel

from . import campaign, config, volume
from .checks import FieldCase

__all__ = ["build_dataset", "fit", "Pipeline", "query", "reference_case", "load_pipeline"]

INPUTS = ("slant_deg", "clearance", "speed")
OUTPUTS = ("CD", "CL", "CD_pressure", "CD_friction")


def build_dataset(folder: str | None = None, *, ids: list[str] | None = None,
                  include_verification: bool = False) -> StudyDataset:
    """The campaign as a dataset: design -> volume (velocity, pressure), skin Cp and the force coefficients.

    Fields are flattened to one row per design (``U`` is the three components end to end) so the POD sees one basis
    over the vector field rather than three independent ones. Cells inside the body are zeroed: the sampler reads them
    from the nearest fluid cells, which is a number but not a flow, and letting it into the basis would make every mode
    depend on how the body is meshed.

    Designs solved *because* a model was asked about them (``purpose == "verification"``, the fallback stage) stay out
    of the dataset unless ``include_verification`` asks for them: those designs were not sampled from the campaign, they
    were chosen by the question, and fitting on them would quietly put the answer inside the training data of the very
    accuracy numbers this file is used to measure.
    """
    cases = campaign.load_cases(folder, ids)
    if not cases:
        raise RuntimeError("no reference case on disk: run 01_reference_campaign.py first")
    # "baseline" repeats the design of val_25.0 on purpose (the repeatability probe): it is evidence about the
    # reference, not a design the models learn from
    use = sorted(k for k in cases if k != "baseline"
                 and (include_verification or cases[k].get("purpose") != "verification"))
    lat = volume.lattice()
    X, Y, U, P, CP, INSIDE = [], [], [], [], [], []
    for rid in use:
        c = cases[rid]
        inside = np.asarray(c["inside"], bool)
        u = np.where(inside[:, None], 0.0, np.asarray(c["U"], float))
        p = np.where(inside, 0.0, np.asarray(c["p"], float))
        U.append(u.reshape(-1))
        P.append(p)
        CP.append(np.asarray(c["template_cp"], float))
        INSIDE.append(inside)
        X.append([c["params"][k] for k in INPUTS])
        Y.append([c["outputs"].get(k, np.nan) for k in OUTPUTS])
    fields = {"U": np.array(U), "p": np.array(P), "cp": np.array(CP), "inside": np.array(INSIDE)}
    bounds = {k: tuple(config.load()["design_space"][k]) for k in INPUTS}
    ds = StudyDataset(ids=use, inputs=list(INPUTS), outputs=list(OUTPUTS), X=np.array(X), Y=np.array(Y),
                      fields=fields, points=lat.points, regions={}, split={}, units={"CD": "1", "CL": "1", "cp": "1",
                                                                                     "p": "m2/s2", "U": "m/s"},
                      bounds=bounds, provenance={"campaign": folder or config.RUNS,
                                                 "solver": config.load()["case"]["solver"]},
                      purpose=[cases[i]["purpose"] for i in use])
    return ds


def split(ds: StudyDataset, *, seed: int | None = None, val_fraction: float = 0.2) -> dict[str, list[str]]:
    """train / val / test, with the measured slant sweep held in ``test`` exactly once.

    The sweep is not a random holdout: those are the designs the wind tunnel also measured, so they are held back as a
    block and the report can say what the model does on the only points with an experimental reference. The validation
    designs are drawn from the remaining campaign designs with a seeded permutation, so the split is reproducible and
    does not depend on which subset of the plan was solved first.
    """
    seed = config.load()["seeds"]["split"] if seed is None else seed
    sweep = [i for i in ds.ids if i.startswith("val_")]
    pool = [i for i in ds.ids if i not in sweep]
    order = [pool[i] for i in np.random.default_rng(seed).permutation(len(pool))]
    # without the measured sweep (a campaign that stopped early) a block of the campaign designs is the test set,
    # so the study still has designs neither model saw
    n_test = 0 if sweep else (max(2, int(round(val_fraction * len(pool)))) if len(pool) > 4 else 0)
    n_val = max(2, int(round(val_fraction * len(pool)))) if len(pool) > 4 else 0
    test_ids = sorted(sweep) or sorted(order[:n_test])
    rest = [i for i in order[n_test:] if not i.startswith("reinf_")]
    # The reinforcement designs exist to be evidence *for* the query design, so they are always trained on; the query
    # design is always held out of training, whichever side of the permutation it fell on.
    reinforce = [i for i in ds.ids if i.startswith("reinf_")]
    holdout = str(config.load()["campaign"].get("holdout", ""))
    val = [i for i in rest[:n_val] if i != holdout]
    if holdout in ds.ids:
        val = sorted(set(val) | {holdout})
    return {"train": sorted(set(rest[n_val:]) | set(reinforce)), "val": sorted(val), "test": test_ids,
            "extrapolation": []}


@dataclass
class Pipeline:
    """One model: three field surrogates and the scalar ones, fitted on one set of designs."""

    name: str
    family: str
    fields: dict[str, FieldSurrogate]
    scalars: dict[str, GPModel]
    fit_s: dict[str, float]
    train_ids: list[str]
    n_modes: dict[str, int]

    def query(self, params: dict[str, float], *, rid: str = "query",
              inside: np.ndarray | None = None) -> FieldCase:
        u = config.load()["design_space"]
        unit = np.array([[(params[k] - u[k][0]) / (u[k][1] - u[k][0]) for k in INPUTS]])
        Uf, _ = self.fields["U"].predict(unit)
        pf, _ = self.fields["p"].predict(unit)
        cpf, _ = self.fields["cp"].predict(unit)
        U = np.asarray(Uf, float).reshape(-1, 3)
        p = np.asarray(pf, float).ravel()
        mask = np.zeros(len(U), bool) if inside is None else np.asarray(inside, bool)
        return FieldCase(id=rid, params=dict(params), U=U, p=p, inside=mask, cp=np.asarray(cpf, float).ravel(),
                         cd=float(self.scalars["CD"].predict(unit)[0][0]),
                         cl=float(self.scalars["CL"].predict(unit)[0][0]),
                         cd_pressure=float(self.scalars["CD_pressure"].predict(unit)[0][0]),
                         source="prediction")

    def query_std(self, params: dict[str, float]) -> dict[str, np.ndarray]:
        u = config.load()["design_space"]
        unit = np.array([[(params[k] - u[k][0]) / (u[k][1] - u[k][0]) for k in INPUTS]])
        out = {}
        for k in ("U", "p", "cp"):
            _, s = self.fields[k].predict(unit)
            out[k] = np.asarray(s, float).ravel()
        return out


def fit(ds: StudyDataset, ids: list[str], *, name: str, family: str = "pod_gp", energy: float = 0.999,
        max_modes: int = 14, seed: int | None = None) -> Pipeline:
    """Fit the three field surrogates and the scalar ones on ``ids`` (all inputs scaled to the design cube)."""
    seed = config.load()["seeds"]["models"] if seed is None else seed
    idx = np.array([ds.ids.index(i) for i in ids], int)
    U = ds.unit_x()[idx]
    fields, scalars, fit_s, modes = {}, {}, {}, {}
    base = {"pod_gp": "gp", "pod_mlp": "mlp_ensemble"}.get(family, family)   # the names ``make_field`` uses
    for key in ("U", "p", "cp"):
        m = FieldSurrogate(family=base, energy=energy, max_modes=max_modes).fit(U, ds.fields[key][idx])
        fields[key] = m
        fit_s[key] = m.fit_s
        modes[key] = int(m.n_modes)
    for out in OUTPUTS:
        y = ds.Y[idx, ds.outputs.index(out)]
        m = GPModel(seed=seed).fit(U, y)
        scalars[out] = m
        fit_s[out] = m.fit_s
    return Pipeline(name=name, family=family, fields=fields, scalars=scalars, fit_s=fit_s,
                    train_ids=list(ids), n_modes=modes)


def query(pipeline: Pipeline, params: dict[str, float], *, rid: str = "query",
          inside: np.ndarray | None = None) -> FieldCase:
    return pipeline.query(params, rid=rid, inside=inside)


def body_mask(ds: StudyDataset, params: dict[str, float]) -> np.ndarray:
    """The body mask of a design: the campaign's own mask when the design was solved, otherwise the mask of the
    nearest measured design.

    The mask is geometry, not a prediction -- no model produces it -- and the residual operators need it to know which
    lattice points are fluid. The nearest-design fallback is what makes an unmeasured query (scenario C) checkable at
    all; where the body's slant differs from that neighbour's, the mask is wrong by the cells the slant adds or
    removes, and the report says so.
    """
    space = config.load()["design_space"]
    target = np.array([(params[k] - space[k][0]) / (space[k][1] - space[k][0]) for k in INPUTS])
    best, best_d = None, np.inf
    for i, _rid in enumerate(ds.ids):
        p = {k: float(ds.X[i, j]) for j, k in enumerate(INPUTS)}
        if all(abs(p[k] - params[k]) < 1e-12 for k in INPUTS):
            return np.asarray(ds.fields["inside"][i], bool)
        d = float(np.linalg.norm(np.array([(p[k] - space[k][0]) / (space[k][1] - space[k][0]) for k in INPUTS])
                                 - target))
        if d < best_d:
            best, best_d = i, d
    return np.asarray(ds.fields["inside"][best], bool) if best is not None else np.zeros(len(volume.lattice().points), bool)


def reference_case(ds: StudyDataset, rid: str) -> FieldCase:
    """The campaign's own answer for a design, as a :class:`~vp_trust.checks.FieldCase`."""
    i = ds.ids.index(rid)
    p = {k: float(ds.X[i, j]) for j, k in enumerate(INPUTS)}
    return FieldCase(id=rid, params=p, U=np.asarray(ds.fields["U"][i], float).reshape(-1, 3),
                     p=np.asarray(ds.fields["p"][i], float),
                     inside=(np.asarray(ds.fields["inside"][i], bool)
                             if "inside" in ds.fields else np.zeros(len(volume.lattice().points), bool)),
                     cp=np.asarray(ds.fields["cp"][i], float), cd=float(ds.Y[i, 0]), cl=float(ds.Y[i, 1]),
                     cd_pressure=float(ds.Y[i, 2]), source="reference")


def load_pipeline(name: str) -> Pipeline:
    """A pipeline stage 2 wrote to ``_runs/models/<name>.pkl``."""
    import pickle
    with open(os.path.join(config.RUNS, "models", f"{name}.pkl"), "rb") as f:
        return pickle.load(f)
