"""Uncertainty for a model PINNeAPPle did not train: the same answers from a plain torch module or callable.

Every model in this file is defined here and trained nowhere -- no ``pp`` model, no wrapper, no training record. What
the adapter is asked for is what the framework answers for a library model: a value, a width per case, an interval,
and -- when the ingredient is not there -- a refusal that names it.
"""
import numpy as np
import pytest
import torch
from torch import nn

from pinneapple_analysis.uncertainty.external import (
    EXTERNAL_METHODS,
    ExternalModel,
    ExternalUQ,
    MissingIngredient,
    OutputSpec,
    external_uq,
)
from pinneapple_analysis.uncertainty.framework import UQAssessment, UQPrediction
from pinneapple_analysis.uncertainty.prediction import OutsideEnvelope


# ==================================================================================================== models
class Net(nn.Module):
    """A model trained somewhere else: two hidden layers and a dropout layer, no library base class."""

    def __init__(self, seed: int = 0, dropout: float = 0.3) -> None:
        super().__init__()
        git = torch.Generator().manual_seed(seed)
        self.fc1 = nn.Linear(3, 16)
        self.fc2 = nn.Linear(16, 16)
        self.fc3 = nn.Linear(16, 1)
        self.drop = nn.Dropout(dropout)
        with torch.no_grad():
            for layer in (self.fc1, self.fc2, self.fc3):
                layer.weight.copy_(torch.randn(layer.weight.shape, generator=git) * 0.5)
                layer.bias.copy_(torch.randn(layer.bias.shape, generator=git) * 0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(self.fc1(x))
        h = self.drop(torch.tanh(self.fc2(h)))
        return self.fc3(h)


class Wrapped(nn.Module):
    """A model whose forward returns a wrapper dataclass rather than a tensor -- common in third-party code."""

    def __init__(self, net: nn.Module) -> None:
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor):
        return Output(self.net(x))


class Output:
    def __init__(self, y: torch.Tensor) -> None:
        self.y = y
        self.extras = {"note": "carried by the wrapper, not the prediction"}


class Heteroscedastic(nn.Module):
    """A model with its own variance head: two columns, a mean and a log-variance."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(3, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


def target(X: np.ndarray, seed: int = 0) -> np.ndarray:
    """What the models are approximating, with noise: the residuals are what conformal is calibrated on."""
    rng = np.random.default_rng(seed)
    base = np.sin(X[:, 0:1]) + 0.5 * X[:, 1:2] ** 2 - 0.3 * X[:, 2:3]
    return base + rng.normal(0.0, 0.15, base.shape)


def train_here(net: nn.Module, X: np.ndarray, y: np.ndarray, steps: int = 400) -> nn.Module:
    """Fit it the way its owner would have: this is the training the package never sees, only the weights."""
    opt = torch.optim.Adam(net.parameters(), lr=0.02)
    Xt, yt = torch.as_tensor(X, dtype=torch.float32), torch.as_tensor(y, dtype=torch.float32)
    net.train()
    torch.manual_seed(0)                                  # the dropout masks of the training, so the run repeats
    for _ in range(steps):
        opt.zero_grad()
        loss = torch.mean((net(Xt) - yt) ** 2)
        loss.backward()
        opt.step()
    return net.eval()


@pytest.fixture(scope="module")
def split():
    rng = np.random.default_rng(7)
    out = {}
    for name in ("train", "cal", "test"):
        out[f"X_{name}"] = rng.uniform(-1.0, 1.0, (200, 3))
        out[f"y_{name}"] = target(out[f"X_{name}"], seed={"train": 1, "cal": 2, "test": 3}[name])
    return out


@pytest.fixture(scope="module")
def trained(split):
    return train_here(Net(seed=6), split["X_train"], split["y_train"])


# ======================================================================================== per-sample width
def test_ensemble_of_external_models_gives_one_width_per_case(split):
    """Three separately trained modules, no library artefacts: the spread of the members is the width."""
    members = [train_here(Net(seed=s), split["X_train"], split["y_train"]) for s in (1, 2, 3)]
    uq = external_uq(members=members, method="ensemble", X_ref=split["X_train"], level=0.9)
    out = uq.predict(split["X_test"])
    assert isinstance(out, UQPrediction)
    assert out.value.shape == (200, 1) and out.std.shape == (200, 1)
    assert out.lower.shape == out.upper.shape == (200, 1)
    assert np.all(out.std > 0), "separately trained members disagree somewhere"
    assert np.allclose(out.lower, out.value - 1.6449 * out.std, rtol=1e-3)
    assert out.note is None and out.status is not None            # the domain fitted on X_ref labels every case


def test_mc_dropout_on_one_external_module_gives_per_sample_uncertainty(split):
    """One module, dropout in train mode, nothing else: the passes are the model's own."""
    net = train_here(Net(seed=4, dropout=0.4), split["X_train"], split["y_train"]).train()
    uq = external_uq(net, method="mc_dropout", n_samples=64, seed=0)
    out = uq.predict(split["X_test"])
    assert out.std.shape == (200, 1)
    assert np.all(out.std > 0), "dropout in train mode must vary"
    assert uq.diagnostics["n_samples"] == 64 and uq.diagnostics["zero_width_reason"] is None
    # the point prediction is the deterministic one: eval, restored to the mode the caller had it in
    assert net.training and np.allclose(uq.framework.head.model.predict(split["X_test"]),
                                        np.asarray(net.eval()(torch.as_tensor(split["X_test"],
                                                                              dtype=torch.float32)).detach()),
                                        rtol=1e-5)
    net.train()


def test_an_output_wrapper_is_read_as_declared_and_defaulted(split):
    """A forward that returns a dataclass with ``.y`` needs no declaration; a mapping needs its key declared."""
    net = Wrapped(Net(seed=5))
    auto = ExternalModel(net)
    direct = np.asarray(Net(seed=5).eval()(torch.as_tensor(split["X_test"], dtype=torch.float32)).detach())
    assert np.allclose(auto.predict(split["X_test"]), direct, rtol=1e-5)
    dict_out = ExternalModel(lambda X: {"prediction": np.asarray(X)[:, :1] * 2.0},
                             OutputSpec(kind="mapping", key="prediction"))
    assert np.allclose(dict_out.predict(split["X_test"]), split["X_test"][:, :1] * 2.0)
    with pytest.raises(ValueError, match="needs a mapping with a 'y' key"):
        ExternalModel(lambda X: {"prediction": np.zeros((len(X), 1))}).predict(split["X_test"])


def test_a_model_that_returns_the_wrong_number_of_rows_is_refused(split):
    with pytest.raises(ValueError, match="the leading axis must be the case"):
        ExternalModel(lambda X: np.zeros((1, 1))).predict(split["X_test"])


# ============================================================================================ conformal
def test_conformal_on_a_bare_model_without_residuals_is_refused(split):
    """The quantile is an order statistic of held-out residuals; the model alone cannot supply it."""
    with pytest.raises(MissingIngredient) as err:
        external_uq(Net(seed=6), method="conformal")
    assert err.value.missing == "held-out residuals"
    assert err.value.method == "conformal"
    assert "X_cal" in str(err.value) and "not trained on" in str(err.value)


def test_conformal_on_a_bare_model_returns_a_calibrated_interval_and_measures_it(trained, split, capsys):
    """Calibrated on held-out residuals, measured on a third split: the coverage is printed, not claimed."""
    uq = external_uq(trained, method="conformal", X_cal=split["X_cal"], y_cal=split["y_cal"], level=0.9)
    out = uq.predict(split["X_test"])
    assert out.std.shape == (200, 1) and np.all(out.std > 0)
    q = uq.diagnostics["conformal"]["quantile"]
    assert np.allclose(out.upper - out.value, q, rtol=1e-5)       # the interval IS the conformal half-width

    report = uq.assess(split["X_test"], split["y_test"])
    assert isinstance(report, UQAssessment)
    cov = report.coverage["empirical_case"]
    with capsys.disabled():
        print(f"\n  conformal on an external model: nominal {report.level:.2f}, "
              f"empirical coverage {cov:.3f} over {report.n_cases} held-out cases "
              f"(element-wise {report.coverage['empirical']:.3f}, "
              f"Wilson {report.coverage['wilson_ci'][0]:.3f}-{report.coverage['wilson_ci'][1]:.3f}), "
              f"half-width {q:.4f}, exact lower bound {report.coverage['lower_bound']:.3f}")
    # a distribution-free interval at 0.9 on 200 cases: the bound of the measurement, not a claim about the future
    assert 0.80 <= cov <= 0.99, f"coverage {cov:.3f} is not what a 0.9 split-conformal interval measures"


def test_the_adapter_keeps_one_vocabulary_for_a_model_it_did_not_train(split):
    """Whatever the method, the answer is the framework's own objects and record."""
    uq = external_uq(Net(seed=8).eval(), method="mc_dropout", X_ref=split["X_train"])
    record = uq.to_dict()
    assert record["schema"] == "pinneapple-uq-framework/v1"
    assert record["method"] == "mc_dropout" and record["external"]["method"] == "mc_dropout"
    assert record["external"]["diagnostics"]["adapters"][0]["kind"] == "torch.nn.Module"
    assert record["domain"] is not None
    guarded = uq.guarded()
    with pytest.raises(OutsideEnvelope):
        guarded.predict(split["X_test"] * 10.0)                  # outside the envelope: refused, not extrapolated


# =================================================================================== what is missing, and why
def test_a_deterministic_model_reports_zero_variance_and_says_why(split):
    """A model with dropout kept in eval: the width is exactly zero, which is a fact about the model, not a failure."""
    net = train_here(Net(seed=9, dropout=0.5), split["X_train"], split["y_train"])   # dropout present, but inert
    uq = external_uq(net, method="mc_dropout", n_samples=20)
    out = uq.predict(split["X_test"])
    assert np.all(out.std == 0.0)
    assert out.lower.shape == out.upper.shape == (200, 1) and np.allclose(out.lower, out.value)
    assert out.note is not None and "eval" in out.note and "exactly zero" in out.note
    drops = uq.diagnostics["adapters"][0]["dropout_layers"]
    assert drops["total"] >= 1 and drops["in_train_mode"] == 0
    # the same model with its dropout in train mode does vary: the zero was the mode, not the adapter
    net.train()
    assert np.all(external_uq(net, method="mc_dropout", n_samples=20).predict(split["X_test"]).std > 0)
    net.eval()


def test_mc_dropout_on_a_model_with_no_dropout_is_refused(split):
    """Nothing to ever switch: the ingredient is named, not silently returned as a zero width."""
    plain = nn.Sequential(nn.Linear(3, 8), nn.Tanh(), nn.Linear(8, 1))
    with pytest.raises(MissingIngredient) as err:
        external_uq(plain, method="mc_dropout")
    assert err.value.missing == "dropout layers in train mode"
    assert "declared_stochastic" in str(err.value)


def test_an_ensemble_of_one_model_is_refused(split):
    with pytest.raises(MissingIngredient) as err:
        external_uq(Net(seed=10), method="ensemble")
    assert err.value.missing == "a second independently trained model"
    with pytest.raises(MissingIngredient) as err:
        external_uq(members=[Net(seed=10)], method="ensemble")
    assert err.value.missing == "a second independently trained model"
    with pytest.raises(ValueError, match="fits one model"):
        external_uq(members=[Net(seed=10), Net(seed=11)], method="mc_dropout")   # members, but not an ensemble


def test_a_method_that_needs_the_models_own_artefacts_is_refused_with_a_pointer(split):
    with pytest.raises(MissingIngredient) as err:
        external_uq(Net(seed=11), method="residual")
    assert err.value.missing == "the model's PDE residual" and "residual_fn" in str(err.value)
    with pytest.raises(MissingIngredient):
        external_uq(Net(seed=11), method="magic")


def test_a_declared_internal_sampler_is_accepted_and_measured(split):
    """A value that varies on its own is sampled; the declaration only gets it past the inspection."""
    calls = {"n": 0}

    def noisy(X: np.ndarray) -> np.ndarray:
        calls["n"] += 1
        rng = np.random.default_rng(calls["n"])
        return np.asarray(X)[:, :1] + rng.normal(0.0, 0.05, (len(X), 1))

    out = external_uq(noisy, method="mc_dropout", n_samples=30, declared_stochastic=True).predict(split["X_test"])
    assert out.std.shape == (200, 1) and np.all(out.std > 0)


def test_aleatoric_reads_the_models_own_variance_head(split):
    uq = external_uq(Heteroscedastic(), method="aleatoric", output=OutputSpec(log_space=True))
    out = uq.predict(split["X_test"])
    assert out.std.shape == (200, 1) and np.all(out.std > 0)
    assert uq.framework.method == "aleatoric"


def test_the_public_path_is_pp_uq():
    import pinneapple as pp
    assert pp.uq.external_uq is external_uq and pp.uq.ExternalUQ is ExternalUQ
    assert set(EXTERNAL_METHODS) == {"mc_dropout", "ensemble", "conformal", "aleatoric"}
