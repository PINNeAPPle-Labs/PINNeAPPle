"""A model from any of seven sources validates the same way, and an unsafe artifact is refused."""
from __future__ import annotations

import pickle

import numpy as np
import pytest

from pinneapple_veriphysics.model_adapter import (
    FRAMEWORKS,
    PhysicsModel,
    UnsafeArtifact,
    check_model,
    from_callable,
    from_jax,
    from_keras,
    from_onnx,
    from_onnx_file,
    from_sklearn,
    from_torch,
    from_xgboost,
    require_safe_artifact,
)

X = np.linspace(0.1, 1.0, 60).reshape(-1, 2)
Y = 2.0 * X[:, 0] + X[:, 1]
NAMES = {"input_names": ("a", "b"), "output_names": ("y",), "units": {"a": "-", "b": "-", "y": "-"}}


def _statuses(report) -> dict[str, str]:
    return {r.name: r.status for r in report.results}


def _passes(report) -> bool:
    return report.status == "pass"


# ---------------------------------------------------------------------------
# seven sources, one contract
# ---------------------------------------------------------------------------

def test_a_plain_callable_validates():
    model = from_callable(lambda p: (2.0 * p[:, 0] + p[:, 1])[:, None], **NAMES)
    assert model.contract.framework == "callable"
    assert _passes(check_model(model, X)), _statuses(check_model(model, X))


def test_a_scikit_learn_estimator_validates():
    pytest.importorskip("sklearn")
    from sklearn.linear_model import LinearRegression

    estimator = LinearRegression().fit(X, Y)
    model = from_sklearn(estimator, **NAMES)
    assert model.contract.framework == "sklearn"
    assert np.allclose(model.predict(X[:3]).ravel(), estimator.predict(X[:3]))
    assert _passes(check_model(model, X)), _statuses(check_model(model, X))


def test_an_xgboost_model_validates_and_does_not_claim_a_gradient():
    """Run in a fresh interpreter: xgboost's native library segfaults inside this pytest process."""
    pytest.importorskip("xgboost")
    import json
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    script = """
import json, numpy as np
from pinneapple_veriphysics.model_adapter import from_xgboost, check_model
X = np.linspace(0.1, 1.0, 60).reshape(-1, 2); Y = 2.0 * X[:, 0] + X[:, 1]
import xgboost as xgb
booster = xgb.XGBRegressor(n_estimators=12, max_depth=3).fit(X, Y)
model = from_xgboost(booster, input_names=("a", "b"), output_names=("y",),
                     units={"a": "-", "b": "-", "y": "-"})
report = check_model(model, X)
print(json.dumps({"framework": model.contract.framework,
                  "gradient": model.contract.gradient_source,
                  "shape": list(model.predict(X[:4]).shape),
                  "status": report.status,
                  "checks": {r.name: r.status for r in report.results}}))
"""
    done = subprocess.run([sys.executable, "-c", script], cwd=root, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-400:]
    out = json.loads(done.stdout.strip().splitlines()[-1])
    assert out["framework"] == "xgboost"
    assert out["gradient"] == "finite differences"          # a tree ensemble has no useful tangent
    assert out["shape"] == [4, 1]
    assert out["status"] == "pass", out["checks"]


def test_a_keras_model_validates_and_its_analytic_jacobian_survives_the_check():
    tf = pytest.importorskip("tensorflow")
    tf.random.set_seed(0)
    net = tf.keras.Sequential([tf.keras.layers.Input(shape=(2,)), tf.keras.layers.Dense(1)])
    model = from_keras(net, **NAMES)
    assert model.contract.gradient_source == "analytic"
    jac = model.jacobian(X[:2])
    assert jac.shape == (2, 1, 2)
    # float32: a 1e-6 probe is below what the format resolves, so the finite-difference side needs 1e-3
    report = check_model(model, X, step=1e-3)
    assert _passes(report), _statuses(report)


def test_a_jax_function_validates_through_vmap_and_jacfwd():
    pytest.importorskip("jax")
    import jax.numpy as jnp

    model = from_jax(lambda p: jnp.array([2.0 * p[0] + p[1]]), **NAMES)
    assert model.contract.framework == "jax"
    assert np.allclose(model.predict(X[:3]).ravel(), Y[:3], atol=1e-5)
    assert model.jacobian(X[:2]).shape == (2, 1, 2)
    report = check_model(model, X, step=1e-3)          # JAX is float32 here, as the Keras adapter notes
    assert _passes(report), _statuses(report)


def test_an_onnx_graph_validates_through_onnxruntime():
    pytest.importorskip("onnxruntime")
    pytest.importorskip("skl2onnx")
    from skl2onnx import to_onnx
    from sklearn.linear_model import LinearRegression

    estimator = LinearRegression().fit(X, Y)
    blob = to_onnx(estimator, X[:1].astype(np.float32)).SerializeToString()
    model = from_onnx(blob, **NAMES)
    assert model.contract.framework == "onnx"
    assert np.allclose(model.predict(X[:3]).ravel(), estimator.predict(X[:3]), atol=1e-4)
    assert _passes(check_model(model, X)), _statuses(check_model(model, X))


def test_a_torch_module_validates_with_its_autograd_jacobian():
    torch = pytest.importorskip("torch")
    module = torch.nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        module.weight.copy_(torch.tensor([[2.0, 1.0]]))
    model = from_torch(module, **NAMES)
    assert model.contract.framework == "torch" and model.contract.gradient_source == "analytic"
    assert np.allclose(model.predict(X[:3]).ravel(), Y[:3], atol=1e-5)
    assert _passes(check_model(model, X)), _statuses(check_model(model, X))


def test_every_framework_the_program_names_has_a_constructor():
    assert set(FRAMEWORKS) >= {"callable", "torch", "sklearn", "xgboost", "tensorflow", "jax", "onnx"}
    for name, factory in (("from_callable", from_callable), ("from_torch", from_torch),
                          ("from_sklearn", from_sklearn), ("from_xgboost", from_xgboost),
                          ("from_keras", from_keras), ("from_jax", from_jax), ("from_onnx", from_onnx)):
        assert callable(factory), name


def test_a_model_that_claims_an_analytic_gradient_it_does_not_have_is_caught():
    """The claim is the adapter's; the check tests it, and a wrong one fails rather than passing quietly."""
    pytest.importorskip("torch")
    import torch

    good = from_torch(torch.nn.Linear(2, 1, bias=False), **NAMES)
    contract = good.contract
    broken = PhysicsModel(good.predict, contract=contract, jacobian=lambda x: np.zeros((len(x), 1, 2)))
    report = check_model(broken, X)
    assert not _passes(report)
    assert any(r.status == "fail" for r in report.results)


# ---------------------------------------------------------------------------
# unsafe artifacts
# ---------------------------------------------------------------------------

def _hostile_pickle(path):
    class Boom:
        def __reduce__(self):
            return (eval, ("1 + 1",))

    path.write_bytes(pickle.dumps(Boom()))
    return path


def test_a_pickle_that_would_run_code_is_refused_and_the_refusal_is_raised(tmp_path):
    pytest.importorskip("torch")
    path = _hostile_pickle(tmp_path / "evil.pt")
    with pytest.raises(UnsafeArtifact, match="weights_only=False"):
        require_safe_artifact(path)


def test_a_plain_state_dict_is_read_without_running_anything(tmp_path):
    torch = pytest.importorskip("torch")
    module = torch.nn.Linear(2, 1, bias=False)
    path = tmp_path / "weights.pt"
    torch.save(module.state_dict(), path)
    facts = require_safe_artifact(path)
    assert facts["format"] == "torch" and facts["tensors"] == 1 and facts["parameters"] == 2


def test_an_unknown_suffix_is_not_treated_as_a_safe_one(tmp_path):
    path = tmp_path / "model.pkl"
    path.write_bytes(b"anything")
    with pytest.raises(UnsafeArtifact, match="not a model format"):
        require_safe_artifact(path)


def test_an_onxx_file_is_checked_before_it_is_loaded(tmp_path):
    pytest.importorskip("onnx")
    good = tmp_path / "model.onnx"
    good.write_bytes(b"not a protobuf at all")
    with pytest.raises(UnsafeArtifact, match="onnx.checker refused"):
        require_safe_artifact(good)


def test_a_valid_onnx_file_reports_its_graph_and_loads_through_the_safe_path(tmp_path):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("skl2onnx")
    from skl2onnx import to_onnx
    from sklearn.linear_model import LinearRegression

    estimator = LinearRegression().fit(X, Y)
    path = tmp_path / "lr.onnx"
    path.write_bytes(to_onnx(estimator, X[:1].astype(np.float32)).SerializeToString())
    facts = require_safe_artifact(path)
    assert facts["format"] == "onnx" and facts["nodes"] >= 1 and facts["outputs"]
    model = from_onnx_file(path, **NAMES)
    assert np.allclose(model.predict(X[:3]).ravel(), estimator.predict(X[:3]), atol=1e-4)


def test_a_file_over_the_size_limit_is_refused_before_it_is_opened(tmp_path):
    path = tmp_path / "big.onnx"
    path.write_bytes(b"0" * 2048)
    with pytest.raises(UnsafeArtifact, match="MB this loader will open"):
        require_safe_artifact(path, max_mb=0.001)
