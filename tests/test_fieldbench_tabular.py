"""The tabular half of a campaign: seven design variables in, the quantities out, every family on the same split."""
import csv
import json
import os
import sys
import time

import numpy as np
import pytest

sklearn = pytest.importorskip("sklearn")

from pinneapple_arena.fieldbench import tabular as tab  # noqa: E402

INPUTS = ["velocity", "wp1", "wp2", "e1", "e2", "r1", "r2"]
TARGETS = ["peak_wall_force", "peak_deceleration"]


def _table(n: int = 90, seed: int = 0) -> dict:
    """A campaign whose quantities are a known function of two of the seven variables, with noise on the rest."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1.0, 1.0, size=(n, len(INPUTS)))
    force = 3.0 * x[:, 0] - 2.0 * x[:, 1] + 0.05 * rng.normal(size=n)
    decel = 1.0 + 0.5 * x[:, 0] * x[:, 0] + 0.05 * rng.normal(size=n)
    y = np.c_[force, decel]
    rows = [dict(zip(INPUTS, map(float, xi), strict=True)) for xi in x]
    return {"x": x, "y": y, "inputs": list(INPUTS), "targets": list(TARGETS), "rows": rows,
            "dropped_out_of_envelope": 0}


# --------------------------------------------------------------------------------------------- the table on disk
def test_load_table_reads_the_design_vector_and_reports_the_rows_it_drops(tmp_path):
    path = tmp_path / "quantities.csv"
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(INPUTS + TARGETS + ["out_of_envelope"])
        for i in range(4):
            w.writerow([i] * len(INPUTS) + [10.0 * i, 1.0 * i] + [i == 3])
    kept = tab.load_table(str(path), inputs=INPUTS, targets=TARGETS)
    assert kept["x"].shape == (3, len(INPUTS)) and kept["y"].shape == (3, len(TARGETS))
    assert kept["dropped_out_of_envelope"] == 1                     # reported, never silently
    everything = tab.load_table(str(path), inputs=INPUTS, targets=TARGETS, filter_ok=False)
    assert everything["x"].shape[0] == 4 and everything["dropped_out_of_envelope"] == 0
    assert float(everything["y"][3, 0]) == 30.0


# --------------------------------------------------------------------------------------------- the comparison
def test_every_family_is_scored_on_the_same_split_and_a_linear_target_is_recovered():
    table = _table()
    result = tab.benchmark_tabular(table, seed=42)
    assert result["n_train"] + result["n_test"] <= len(table["x"])
    assert {"ridge", "knn", "extra_trees"} <= set(result["scores"])       # the families scikit-learn provides
    for name, score in result["scores"].items():
        assert set(score["targets"]) == set(TARGETS), name
        assert set(score["mean"]) == {"r2", "mae", "rmse", "mape"}
    # peak wall force is linear in two variables: the linear and the tree families both have to find it
    assert result["scores"]["ridge"]["targets"]["peak_wall_force"]["r2"] > 0.9
    assert result["scores"]["extra_trees"]["targets"]["peak_wall_force"]["r2"] > 0.8
    # ranked by the mean R^2 over the targets, best first
    means = [result["scores"][n]["mean"]["r2"] for n in result["ranked"]]
    assert means == sorted(means, reverse=True)
    # the markdown table carries one row per scored family (plus a header and the separator)
    assert len(result["table"].splitlines()) == len(result["scores"]) + 2


def test_the_split_is_frozen_by_the_seed():
    table = _table()
    first = tab.benchmark_tabular(table, seed=7)
    second = tab.benchmark_tabular(table, seed=7)
    assert first["n_train"] == second["n_train"] and first["n_test"] == second["n_test"]
    for target in TARGETS:
        assert np.allclose(first["predictions"]["ridge"][target], second["predictions"]["ridge"][target])
    other = tab.benchmark_tabular(table, seed=8)
    assert not np.allclose(first["predictions"]["ridge"]["peak_wall_force"],
                           other["predictions"]["ridge"]["peak_wall_force"])


def test_a_family_that_crashes_is_reported_as_unavailable_not_dropped(monkeypatch):
    """A wheel compiled against another NumPy takes the interpreter down: the row has to say why it is missing."""
    def boom():
        raise RuntimeError("the booster is not usable here")

    factories = tab._factories(42)
    monkeypatch.setattr(tab, "_factories", lambda seed: {**factories, "broken": boom})
    result = tab.benchmark_tabular(_table(), seed=42)
    assert "broken" in result["unavailable"]
    assert "the booster is not usable here" in result["unavailable"]["broken"]
    assert "broken" not in result["scores"]
    assert "ridge" in result["scores"]                                   # the rest of the table survives


# --------------------------------------------------------------------------------------------- the probe
class _Model:
    """A model whose fit does what the test needs."""
    def __init__(self, action):
        self.action = action

    def fit(self, x, y):
        self.action()


def _fail():
    raise ValueError("bad rows")


def _probe(action, timeout_s=60.0):
    return tab.probe_family(lambda: _Model(action), np.zeros((4, 2)), np.zeros(4), timeout_s=timeout_s)


def test_the_probe_accepts_a_family_that_fits():
    assert _probe(lambda: None) is None
    x = np.random.default_rng(0).normal(size=(8, 2))
    assert tab.probe_family(tab._factories(42)["ridge"], x, x[:, 0]) is None


def test_the_probe_reports_a_fit_error():
    assert _probe(_fail) == "ValueError: bad rows"


def test_the_probe_stops_a_fit_that_hangs(tmp_path):
    """The benchmark must neither wait for the fit nor leave it running behind."""
    finished = tmp_path / "finished"

    def hang():
        time.sleep(12.0)
        finished.write_text("the fit was not stopped")

    start = time.monotonic()
    assert _probe(hang, timeout_s=0.5) == "the fit did not answer in time"
    assert time.monotonic() - start < 11.8
    time.sleep(max(0.0, 14.0 - (time.monotonic() - start)))
    assert not finished.exists()


def test_the_probe_survives_a_crash_of_the_interpreter():
    """``os._exit`` skips every handler, as a segmentation fault does: only another process can survive it."""
    assert "died with exit code 3" in _probe(lambda: os._exit(3))


def test_without_cloudpickle_the_family_is_unavailable_and_the_benchmark_goes_on(monkeypatch):
    """Neither the package nor the copy inside joblib: the reason goes to the table, no import error escapes."""
    import joblib.externals

    monkeypatch.setitem(sys.modules, "cloudpickle", None)               # makes the import raise ImportError
    monkeypatch.setitem(sys.modules, "joblib.externals.cloudpickle", None)
    monkeypatch.delattr(joblib.externals, "cloudpickle", raising=False)
    ridge = tab._factories(42)["ridge"]
    monkeypatch.setattr(tab, "_factories", lambda seed: {"ridge": ridge, "catboost": ridge})

    result = tab.benchmark_tabular(_table(), seed=42)
    assert "needs cloudpickle" in result["unavailable"]["catboost"]      # the optional families are the probed ones
    assert set(result["scores"]) == {"ridge"}


# --------------------------------------------------------------------------------------------- early stopping
class _NeedsValidation:
    """Refuses to fit without validation rows, as XGBoost does with ``early_stopping_rounds``; records every fit."""
    fits: list = []

    def fit(self, x, y, eval_set=None, verbose=True):
        if not eval_set:
            raise ValueError("Must have at least 1 validation dataset for early stopping.")
        self.fits.append((x, y, eval_set))

    def predict(self, x):
        return np.zeros(len(x))


def test_the_probe_passes_the_validation_rows_to_the_fit():
    x, y = np.zeros((4, 2)), np.zeros(4)
    assert "validation dataset" in tab.probe_family(lambda: _NeedsValidation(), x, y)
    assert tab.probe_family(lambda: _NeedsValidation(), x, y, fit_kwargs={"eval_set": [(x, y)]}) is None


def test_early_stopping_watches_the_validation_rows_and_never_the_test_rows(monkeypatch):
    from sklearn.model_selection import train_test_split

    probed = []
    monkeypatch.setattr(_NeedsValidation, "fits", [])
    monkeypatch.setattr(tab, "_factories", lambda seed: {"xgboost": _NeedsValidation})
    monkeypatch.setattr(tab, "probe_family",
                        lambda factory, x, y, fit_kwargs: probed.append((x, y, fit_kwargs["eval_set"])))
    table = _table()
    result = tab.benchmark_tabular(table, seed=42)
    assert result["unavailable"] == {} and set(result["scores"]) == {"xgboost"}

    rest, x_te, y_rest, _ = train_test_split(table["x"], table["y"], test_size=0.15, random_state=42)
    x_tr, x_va, y_tr, y_va = train_test_split(rest, y_rest, test_size=0.15 / 0.85, random_state=42)
    assert len(_NeedsValidation.fits) == len(TARGETS)
    for j, (x, y, [(x_eval, y_eval)]) in enumerate(_NeedsValidation.fits):
        mu, sd = y_tr[:, j].mean(), y_tr[:, j].std()                    # scaled with the training rows only
        assert np.array_equal(x, x_tr) and np.array_equal(x_eval, x_va)
        assert np.allclose(y, (y_tr[:, j] - mu) / sd) and np.allclose(y_eval, (y_va[:, j] - mu) / sd)
    [(x, _, [(x_eval, _)])] = probed
    assert np.array_equal(x, x_tr[:8]) and np.array_equal(x_eval, x_va[:8])
    test_rows = set(map(tuple, x_te))
    assert not test_rows & set(map(tuple, np.r_[x_tr, x_va]))


def test_xgboost_is_scored_and_gives_a_sensitivity():
    pytest.importorskip("xgboost")
    result = tab.benchmark_tabular(_table(), seed=42)
    assert "xgboost" not in result["unavailable"]
    assert result["scores"]["xgboost"]["targets"]["peak_wall_force"]["r2"] > 0.8
    sens = tab.feature_sensitivity(_table(n=120), seed=42, models=("xgboost",))
    assert sens["peak_wall_force"]["velocity"] > 0.4


@pytest.mark.parametrize("name", ["xgboost", "lightgbm"])
def test_the_probe_answers_after_a_booster_was_fitted_in_this_process(name):
    """A fork made after an OpenMP library has run hangs in its next fit: the family was reported as unavailable."""
    pytest.importorskip(name)
    rng = np.random.default_rng(0)
    x = rng.normal(size=(60, 3))
    factory, kwargs = tab._factories(42)[name], tab._booster_fit_kwargs(name, x[40:], x[40:, 0])
    factory().fit(x[:40], x[:40, 0], **kwargs)
    assert tab.probe_family(factory, x[:8], x[:8, 0], fit_kwargs=kwargs) is None


# --------------------------------------------------------------------------------------------- sensitivity and report
def test_the_sensitivity_names_the_variable_the_target_depends_on():
    table = _table(n=120)
    sens = tab.feature_sensitivity(table, seed=42, models=("extra_trees",))
    for target in TARGETS:
        importance = sens[target]
        assert set(importance) == set(INPUTS)
        assert sum(importance.values()) == pytest.approx(1.0, abs=1e-6)
        assert importance["velocity"] > 0.4, (target, importance)


def test_the_report_writes_the_markdown_and_the_same_numbers_as_json(tmp_path):
    result = tab.benchmark_tabular(_table(), seed=42)
    sens = tab.feature_sensitivity(_table(n=60), seed=42, models=("extra_trees",))
    path = tmp_path / "leaderboard.md"
    tab.write_table_report(result, str(path), sens)
    text = path.read_text()
    assert "| rank | model |" in text
    for name in result["scores"]:
        assert name in text
    payload = json.loads((tmp_path / "leaderboard.json").read_text())
    assert set(payload["scores"]) == set(result["scores"])
    for name, score in result["scores"].items():
        assert payload["scores"][name]["mean"]["r2"] == pytest.approx(score["mean"]["r2"], rel=1e-9)
    assert set(payload["sensitivity"]) == set(TARGETS)


def test_available_regressors_reports_what_this_machine_can_build():
    have = tab.available_regressors()
    assert have["sklearn"] is True
    assert set(have) >= {"sklearn", "xgboost", "lightgbm", "catboost"}
